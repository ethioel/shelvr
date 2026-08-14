"""Main Textual TUI application for shelvr — Pro Edition."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Container, Grid, Horizontal, Vertical
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    Rule,
    Static,
    Switch,
    TextArea,
)
from textual.worker import Worker, get_current_worker

from shelvr.categorizer import MLEngine
from shelvr.config import Config
from shelvr.downloader import ModelDownloader
from shelvr.scanner import FileScanner, FileInfo, ScanResult
from shelvr.utils import format_size, setup_logging, truncate_name


# ────────────────────────────────
# Math / ML Helpers
# ────────────────────────────────

def _entropy(counter: Counter) -> float:
    """Shannon entropy of a frequency counter (normalized 0–1)."""
    total = sum(counter.values())
    if total <= 1:
        return 0.0
    ent = 0.0
    for count in counter.values():
        p = count / total
        ent -= p * math.log2(p)
    max_ent = math.log2(len(counter))
    return ent / max_ent if max_ent > 0 else 0.0


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_path_features(path: str) -> list[float]:
    """Extract a simple feature vector from a file path for similarity."""
    p = Path(path)
    name = p.name
    stem = p.stem
    ext = p.suffix.lower()
    features = [
        len(name) / 100.0,
        len(stem) / 100.0,
        len(ext) / 10.0,
        len(p.parts) / 10.0,
        sum(c.isdigit() for c in name) / max(len(name), 1),
        sum(c.isupper() for c in name) / max(len(name), 1),
        name.count("_") / 5.0,
        name.count("-") / 5.0,
        name.count(".") / 3.0,
        hash(ext) % 1000 / 1000.0,
    ]
    return features


# ────────────────────────────────
# Persistence
# ────────────────────────────────

class HistoryManager:
    def __init__(self, history_file: Path) -> None:
        self.history_file = history_file
        self.entries: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if self.history_file.exists():
            return json.loads(self.history_file.read_text())
        return []

    def save(self) -> None:
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        self.history_file.write_text(json.dumps(self.entries, indent=2, default=str))

    def add(self, action: str, sources: list[str], dests: list[str] | None = None, metadata: dict | None = None) -> str:
        entry_id = str(uuid.uuid4())[:8]
        self.entries.append({
            "id": entry_id, "timestamp": datetime.now().isoformat(),
            "action": action, "sources": sources, "dests": dests or [],
            "metadata": metadata or {}, "undone": False,
        })
        self.save()
        return entry_id

    def get_undoable(self) -> list[dict]:
        return [e for e in reversed(self.entries) if not e.get("undone")]

    def mark_undone(self, entry_id: str) -> None:
        for e in self.entries:
            if e["id"] == entry_id:
                e["undone"] = True
        self.save()

    def to_report(self) -> str:
        lines = ["timestamp,action,source,dest,status"]
        for e in self.entries:
            status = "undone" if e.get("undone") else "completed"
            for s, d in zip(e["sources"], e.get("dests", []) or [""] * len(e["sources"])):
                lines.append(f"{e['timestamp']},{e['action']},{s},{d},{status}")
        return "\n".join(lines)

    def get_last_histogram(self) -> dict[str, int] | None:
        for e in reversed(self.entries):
            hist = e.get("metadata", {}).get("cluster_histogram")
            if hist:
                return hist
        return None


class AppSettings:
    def __init__(self, settings_file: Path) -> None:
        self.settings_file = settings_file
        data = self._load()
        self.ignore_patterns: list[str] = data.get("ignore_patterns", [])
        self.custom_rules: list[dict] = data.get("custom_rules", [])
        self.quarantine_path: str = data.get("quarantine_path", str(Path.home() / "shelvr_quarantine"))
        self.archive_path: str = data.get("archive_path", str(Path.home() / "shelvr_archive"))
        self.archive_days: int = data.get("archive_days", 90)
        self.cluster_labels: dict[str, str] = data.get("cluster_labels", {})

    def _load(self) -> dict:
        if self.settings_file.exists():
            return json.loads(self.settings_file.read_text())
        return {}

    def save(self) -> None:
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        self.settings_file.write_text(json.dumps({
            "ignore_patterns": self.ignore_patterns, "custom_rules": self.custom_rules,
            "quarantine_path": self.quarantine_path, "archive_path": self.archive_path,
            "archive_days": self.archive_days, "cluster_labels": self.cluster_labels,
        }, indent=2))

    def is_ignored(self, path: str) -> bool:
        p = Path(path)
        for pattern in self.ignore_patterns:
            if fnmatch.fnmatch(str(p), pattern) or fnmatch.fnmatch(p.name, pattern):
                return True
        return False

    def get_cluster_label(self, category: str, cid: int) -> str:
        return self.cluster_labels.get(f"{category}:{cid}", f"Cluster-{cid}")

    def set_cluster_label(self, category: str, cid: int, label: str) -> None:
        self.cluster_labels[f"{category}:{cid}"] = label
        self.save()


# ────────────────────────────────
# Modals
# ────────────────────────────────

class ConfirmDeleteScreen(ModalScreen[bool]):
    CSS = """
    ConfirmDeleteScreen { align: center middle; }
    #dialog { grid-size: 2; grid-gutter: 1 2; grid-rows: 1fr 3; padding: 0 1; width: 60; height: 11;
              border: thick $background 80%; background: $surface; }
    #question { column-span: 2; height: 1fr; width: 1fr; content-align: center middle; }
    #dialog Button { width: 100%; }
    """
    def __init__(self, count: int, total_size: float, safe_mode: bool) -> None:
        super().__init__()
        self.count, self.total_size, self.safe_mode = count, total_size, safe_mode
    def compose(self) -> ComposeResult:
        mode = "Recycle Bin" if self.safe_mode else "PERMANENTLY"
        with Container(id="dialog"):
            yield Static(f"Delete {self.count} files ({format_size(self.total_size)})?\nMode: {mode}", id="question")
            yield Button("Cancel", variant="primary", id="cancel")
            yield Button("Delete", variant="error", id="delete")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "delete")


class BrowseScreen(ModalScreen[Path]):
    CSS = """
    BrowseScreen { align: center middle; }
    #browser-dialog { width: 70; height: 35; border: thick $background 80%; background: $surface; padding: 1; }
    #browser-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #current-path { color: #a6adc8; text-style: italic; text-align: center; margin-bottom: 1; }
    DirectoryTree { height: 1fr; background: #1e1e2e; border: solid #313244; margin-bottom: 1; }
    #browser-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; }
    #browser-btn-row Button { width: 100%; }
    """
    def __init__(self, start_path: Path) -> None:
        super().__init__()
        self.start_path = start_path.expanduser().resolve()
        self._selected_path = self.start_path
    def compose(self) -> ComposeResult:
        with Container(id="browser-dialog"):
            yield Label("📂 Select Folder to Scan", id="browser-title")
            yield Static(str(self.start_path), id="current-path")
            yield DirectoryTree(self.start_path)
            with Grid(id="browser-btn-row"):
                yield Button("Cancel", variant="primary", id="browser-cancel")
                yield Button("✅ Select Folder", variant="success", id="browser-select")
    def on_mount(self) -> None:
        self.query_one(DirectoryTree).focus()
    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._selected_path = event.path
        self.query_one("#current-path", Static).update(str(event.path))
    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(self._selected_path if event.button.id == "browser-select" else self.start_path)


class DryRunScreen(ModalScreen[bool]):
    CSS = """
    DryRunScreen { align: center middle; }
    #dry-dialog { width: 90; height: 40; border: thick $background 80%; background: $surface; padding: 1; }
    #dry-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #dry-list { height: 1fr; background: #1e1e2e; border: solid #313244; padding: 0 1; overflow-y: auto; }
    #dry-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; margin-top: 1; }
    #dry-btn-row Button { width: 100%; }
    .dry-move { color: #89b4fa; } .dry-delete { color: #f38ba8; } .dry-archive { color: #f9e2af; }
    """
    def __init__(self, plans: list[dict], title: str = "Dry Run Preview") -> None:
        super().__init__()
        self.plans, self.title = plans, title
    def compose(self) -> ComposeResult:
        with Container(id="dry-dialog"):
            yield Label(self.title, id="dry-title")
            lines = []
            for p in self.plans[:100]:
                src = Path(p["source"]).name
                dest = Path(p.get("dest", "")).name
                if p["action"] == "move": lines.append(f"[dry-move]📁 MOVE[/] {src} → {dest}")
                elif p["action"] == "delete": lines.append(f"[dry-delete]🗑️ DELETE[/] {src}")
                elif p["action"] == "archive": lines.append(f"[dry-archive]📦 ARCHIVE[/] {src} → {dest}")
            if len(self.plans) > 100: lines.append(f"\n... and {len(self.plans) - 100} more")
            yield Static("\n".join(lines) if lines else "No actions planned.", id="dry-list")
            with Grid(id="dry-btn-row"):
                yield Button("❌ Cancel", variant="primary", id="dry-cancel")
                yield Button("✅ Execute", variant="success", id="dry-execute")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "dry-execute")


class RenameScreen(ModalScreen[str | None]):
    CSS = """
    RenameScreen { align: center middle; }
    #ren-dialog { width: 60; height: 10; border: thick $background 80%; background: $surface; padding: 1; }
    #ren-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #ren-input { margin-bottom: 1; }
    #ren-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; }
    #ren-btn-row Button { width: 100%; }
    """
    def __init__(self, current_name: str) -> None:
        super().__init__()
        self.current_name = current_name
    def compose(self) -> ComposeResult:
        with Container(id="ren-dialog"):
            yield Label("✏️ Rename File", id="ren-title")
            yield Input(value=self.current_name, id="ren-input")
            with Grid(id="ren-btn-row"):
                yield Button("Cancel", variant="primary", id="ren-cancel")
                yield Button("Rename", variant="success", id="ren-confirm")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "ren-confirm":
            self.dismiss(self.query_one("#ren-input", Input).value)
        else:
            self.dismiss(None)


class RelatedFilesScreen(ModalScreen[None]):
    CSS = """
    RelatedFilesScreen { align: center middle; }
    #rel-dialog { width: 80; height: 40; border: thick $background 80%; background: $surface; padding: 1; }
    #rel-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #rel-list { height: 1fr; background: #1e1e2e; border: solid #313244; padding: 0 1; overflow-y: auto; }
    #rel-close { width: 100%; margin-top: 1; }
    .rel-high { color: #a6e3a1; }
    .rel-mid { color: #f9e2af; }
    .rel-low { color: #fab387; }
    """
    def __init__(self, target_path: str, related: list[tuple[str, float]]) -> None:
        super().__init__()
        self.target_path = target_path
        self.related = related
    def compose(self) -> ComposeResult:
        with Container(id="rel-dialog"):
            yield Label(f"🔍 Related to: {Path(self.target_path).name}", id="rel-title")
            lines = []
            for path, sim in self.related[:20]:
                pct = int(sim * 100)
                cls = "rel-high" if pct >= 80 else "rel-mid" if pct >= 50 else "rel-low"
                bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
                lines.append(f"[{cls}]{bar} {pct}%  {Path(path).name}[/]")
            yield Static("\n".join(lines) if lines else "No related files found.", id="rel-list")
            yield Button("Close", id="rel-close")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None)


class CommandPaletteScreen(ModalScreen[str | None]):
    CSS = """
    CommandPaletteScreen { align: center middle; }
    #cp-dialog { width: 70; height: 30; border: thick $background 80%; background: $surface; padding: 1; }
    #cp-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #cp-input { margin-bottom: 1; }
    #cp-list { height: 1fr; background: #1e1e2e; border: solid #313244; padding: 0 1; overflow-y: auto; }
    """
    COMMANDS = [
        ("scan", "🔄 Standard Scan", "Run a standard file scan"),
        ("scan_ml", "🧠 ML Scan", "Run ML-powered categorization scan"),
        ("show_anomalies", "⚠️ Show Anomalies Only", "Filter table to anomalous files"),
        ("show_uncertain", "❓ Show Uncertain Predictions", "Filter low-confidence files"),
        ("toggle_recursive", "🔍 Toggle Recursive Scan", "Switch deep / flat scan mode"),
        ("toggle_cluster", "🔀 Toggle Cluster View", "Switch category / cluster grouping"),
        ("tools", "🔧 Open Tools", "Open advanced tools panel"),
        ("settings", "⚙️ Open Settings", "Open settings panel"),
        ("history", "📜 Open History", "View action history"),
        ("browse", "📁 Browse Folder", "Select a different target folder"),
        ("archive_old", "📦 Preview Archive Old", "Preview archiving files >90 days"),
        ("smart_cleanup", "🧹 Smart Cleanup Preview", "Preview predictive cleanup"),
        ("quarantine_anomalies", "🛡️ Quarantine Anomalies", "Move all anomalies to quarantine"),
    ]
    def compose(self) -> ComposeResult:
        with Container(id="cp-dialog"):
            yield Label("⌘ Command Palette", id="cp-title")
            yield Input(placeholder="Type a command...", id="cp-input")
            yield Static("\n".join(f"  {icon}  {name}" for _, icon, name in self.COMMANDS), id="cp-list")
    def on_mount(self) -> None:
        self.query_one("#cp-input", Input).focus()
    def on_input_changed(self, event: Input.Changed) -> None:
        q = event.value.lower()
        filtered = [(cmd, icon, name) for cmd, icon, name in self.COMMANDS if q in name.lower() or q in cmd.lower()]
        self.query_one("#cp-list", Static).update("\n".join(f"  {icon}  {name}" for _, icon, name in filtered) if filtered else "  No matches.")
    def on_input_submitted(self, event: Input.Submitted) -> None:
        q = event.value.lower().strip().replace(" ", "_")
        for cmd, _, _ in self.COMMANDS:
            if q == cmd or q in cmd:
                self.dismiss(cmd)
                return
        self.dismiss(None)
    def on_key(self, event) -> None:
        if event.key == "escape":
            self.dismiss(None)


class ToolsScreen(ModalScreen[list[dict]]):
    CSS = """
    ToolsScreen { align: center middle; }
    #tools-dialog { width: 80; height: 45; border: thick $background 80%; background: $surface; padding: 1; overflow-y: auto; }
    #tools-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    Collapsible { margin-bottom: 1; }
    Collapsible > .collapsible--content { background: #1e1e2e; padding: 1; }
    .tool-input { margin-bottom: 1; }
    #tools-close { width: 100%; margin-top: 1; }
    """
    def __init__(self, scan_result: ScanResult | None, settings: AppSettings, target_path: Path,
                 cluster_map: dict[str, int], anomaly_paths: set[str],
                 cleanup_scores: dict[str, float], file_features: dict[str, list[float]]) -> None:
        super().__init__()
        self._scan, self._settings, self._target_path = scan_result, settings, target_path
        self._cluster_map = cluster_map
        self._anomaly_paths = anomaly_paths
        self._cleanup_scores = cleanup_scores
        self._file_features = file_features
    def compose(self) -> ComposeResult:
        with Container(id="tools-dialog"):
            yield Label("🔧 Advanced Tools", id="tools-title")
            with Collapsible(title="📁 Smart Folder Mapping", collapsed=False):
                yield Static("Move files into category subfolders.")
                yield Input(value=str(self._target_path), id="smart-move-input", classes="tool-input")
                yield Button("Preview Move Plan", id="preview-move-btn")
            with Collapsible(title="🔄 Duplicate Sweeper (Hash)", collapsed=True):
                yield Static("Find and remove exact duplicates (keeps newest).")
                yield Button("Preview Duplicates", id="preview-dupes-btn")
            with Collapsible(title="🔍 ML Similarity Sweeper", collapsed=True):
                yield Static("Find similar files using ML feature vectors (catches renamed copies).")
                yield Input(value="0.85", id="sim-threshold-input", classes="tool-input")
                yield Button("Preview Similar Files", id="preview-sim-btn")
            with Collapsible(title="📦 Smart Archiving", collapsed=True):
                yield Static(f"Move files older than {self._settings.archive_days} days to archive.")
                yield Input(value=self._settings.archive_path, id="archive-path-input", classes="tool-input")
                yield Button("Preview Archive Plan", id="preview-archive-btn")
            with Collapsible(title="🧹 Smart Cleanup", collapsed=True):
                yield Static("Auto-mark safest files for cleanup based on ML score.")
                yield Input(value="10", id="cleanup-count-input", classes="tool-input")
                yield Button("Preview Cleanup Plan", id="preview-cleanup-btn")
            yield Button("Close", id="tools-close")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
        if btn == "tools-close":
            self.dismiss([])
            return
        if not self._scan:
            self.app.notify("No scan data. Run a scan first.", severity="warning")
            return
        plans: list[dict] = []
        if btn == "preview-move-btn":
            base = Path(self.query_one("#smart-move-input", Input).value.strip() or self._target_path)
            for f in self._scan.files:
                if self._settings.is_ignored(f.path): continue
                plans.append({"action": "move", "source": f.path, "dest": str(base / f.category / f.name)})
        elif btn == "preview-dupes-btn":
            hash_map: dict[str, list[FileInfo]] = {}
            for f in self._scan.files:
                h = f.hash
                if h is None:
                    try:
                        with open(f.path, "rb") as fh: h = hashlib.md5(fh.read(1024 * 1024)).hexdigest()
                    except Exception: continue
                if h: hash_map.setdefault(h, []).append(f)
            for group in hash_map.values():
                if len(group) > 1:
                    for old in sorted(group, key=lambda x: x.modified)[:-1]:
                        plans.append({"action": "delete", "source": old.path})
        elif btn == "preview-sim-btn":
            try:
                threshold = float(self.query_one("#sim-threshold-input", Input).value or 0.85)
            except ValueError:
                threshold = 0.85
            seen = set()
            files = self._scan.files
            for i, a in enumerate(files):
                if a.path in seen or self._settings.is_ignored(a.path): continue
                feat_a = self._file_features.get(a.path)
                if feat_a is None: continue
                for b in files[i + 1:]:
                    if b.path in seen or self._settings.is_ignored(b.path): continue
                    feat_b = self._file_features.get(b.path)
                    if feat_b is None: continue
                    if _cosine_similarity(feat_a, feat_b) >= threshold:
                        plans.append({"action": "delete", "source": b.path, "metadata": {"reason": f"ML similar to {Path(a.path).name}"}})
                        seen.add(b.path)
                        break
        elif btn == "preview-archive-btn":
            archive_root = Path(self.query_one("#archive-path-input", Input).value)
            cutoff = datetime.now() - timedelta(days=self._settings.archive_days)
            for f in self._scan.files:
                if f.modified < cutoff and not self._settings.is_ignored(f.path):
                    plans.append({"action": "archive", "source": f.path, "dest": str(archive_root / f.category / f.name)})
        elif btn == "preview-cleanup-btn":
            try:
                top_n = int(self.query_one("#cleanup-count-input", Input).value or 10)
            except ValueError:
                top_n = 10
            scored = [(p, s) for p, s in self._cleanup_scores.items() if not self._settings.is_ignored(p)]
            scored.sort(key=lambda x: x[1], reverse=True)
            for path, _ in scored[:top_n]:
                plans.append({"action": "delete", "source": path, "metadata": {"reason": "Smart Cleanup candidate"}})
        self.dismiss(plans)


class SettingsScreen(ModalScreen[None]):
    CSS = """
    SettingsScreen { align: center middle; }
    #settings-dialog { width: 80; height: 45; border: thick $background 80%; background: $surface; padding: 1; overflow-y: auto; }
    #settings-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    TextArea { height: 6; margin-bottom: 1; }
    #settings-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; margin-top: 1; }
    #settings-btn-row Button { width: 100%; }
    """
    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self._settings = settings
    def compose(self) -> ComposeResult:
        with Container(id="settings-dialog"):
            yield Label("⚙️ Settings", id="settings-title")
            yield Label("🚫 Ignore Patterns (one per line):")
            yield TextArea("\n".join(self._settings.ignore_patterns), id="ignore-text")
            yield Label("🎯 Custom Rules (JSON):")
            yield TextArea(json.dumps(self._settings.custom_rules, indent=2), id="rules-text")
            yield Label("📦 Archive Path:")
            yield Input(value=self._settings.archive_path, id="archive-path")
            yield Label("📦 Archive After (days):")
            yield Input(value=str(self._settings.archive_days), id="archive-days")
            yield Label("🛡️ Quarantine Path:")
            yield Input(value=self._settings.quarantine_path, id="quarantine-path")
            yield Label("🏷️ Cluster Labels (JSON: {\"cat:cid\": \"label\"}):")
            yield TextArea(json.dumps(self._settings.cluster_labels, indent=2), id="cluster-labels-text")
            with Grid(id="settings-btn-row"):
                yield Button("❌ Cancel", variant="primary", id="settings-cancel")
                yield Button("💾 Save", variant="success", id="settings-save")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            self._settings.ignore_patterns = [l for l in self.query_one("#ignore-text", TextArea).text.splitlines() if l.strip()]
            try: self._settings.custom_rules = json.loads(self.query_one("#rules-text", TextArea).text)
            except json.JSONDecodeError: self.app.notify("Invalid JSON in rules.", severity="warning")
            self._settings.archive_path = self.query_one("#archive-path", Input).value
            self._settings.archive_days = int(self.query_one("#archive-days", Input).value or 90)
            self._settings.quarantine_path = self.query_one("#quarantine-path", Input).value
            try: self._settings.cluster_labels = json.loads(self.query_one("#cluster-labels-text", TextArea).text)
            except json.JSONDecodeError: self.app.notify("Invalid JSON in cluster labels.", severity="warning")
            self._settings.save()
            self.app.notify("Settings saved!", severity="information")
            self.dismiss(None)
        else:
            self.app.notify("Changes discarded.", severity="information")
            self.dismiss(None)


class HistoryScreen(ModalScreen[None]):
    CSS = """
    HistoryScreen { align: center middle; }
    #history-dialog { width: 90; height: 45; border: thick $background 80%; background: $surface; padding: 1; }
    #history-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #history-table { height: 1fr; background: #1e1e2e; border: solid #313244; }
    #history-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; margin-top: 1; }
    #history-btn-row Button { width: 100%; }
    """
    def __init__(self, history: HistoryManager) -> None:
        super().__init__()
        self._history = history
        self._row_keys: list[str] = []
    def compose(self) -> ComposeResult:
        with Container(id="history-dialog"):
            yield Label("📜 History & Undo", id="history-title")
            table = DataTable(id="history-table")
            table.add_columns("Time", "Action", "Files", "Status")
            table.cursor_type = "row"
            self._row_keys = []
            for entry in self._history.get_undoable()[:50]:
                t = entry["timestamp"][:16].replace("T", " ")
                self._row_keys.append(entry["id"])
                table.add_row(t, entry["action"], str(len(entry["sources"])), "✅ Done", key=entry["id"])
            yield table
            with Grid(id="history-btn-row"):
                yield Button("↩️ Undo Selected", id="undo-btn")
                yield Button("📤 Export Report", id="export-report-btn")
            yield Button("Close", id="history-close")
    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
        if btn == "history-close":
            self.dismiss(None)
        elif btn == "undo-btn":
            table = self.query_one("#history-table", DataTable)
            if table.cursor_row is not None and 0 <= table.cursor_row < len(self._row_keys):
                self._history.mark_undone(self._row_keys[table.cursor_row])
                self.app.notify("Marked for undo.", severity="information")
                self.dismiss(None)
        elif btn == "export-report-btn":
            dest = Path.home() / f"shelvr_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
            dest.write_text(self._history.to_report())
            self.app.notify(f"Report saved to {dest.name}", severity="information")


# ────────────────────────────────
# Main App
# ────────────────────────────────

class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #11111b; }

    /* ── Toolbar ── */
    #toolbar {
        height: auto; padding: 0 1; background: #181825; border-bottom: solid #313244;
    }
    #toolbar Button { width: auto; min-width: 12; margin: 0 1 0 0; height: 3; }

    /* ── Bento Grid ── */
    #bento-grid { height: 1fr; }

    /* ── Left: File Table (40%) ── */
    #file-pane {
        width: 40%; min-width: 32; border-right: solid #313244;
        background: #181825; padding: 1;
    }
    #file-pane Label { color: #cdd6f4; text-style: bold; margin-bottom: 1; }
    #filter-input { margin-bottom: 1; }
    DataTable {
        height: 1fr; background: #11111b; color: #cdd6f4; border: none;
    }
    DataTable > .datatable--header {
        background: #313244; color: #cdd6f4; text-style: bold;
    }
    DataTable > .datatable--cursor { background: #45475a; text-style: bold; }
    DataTable > .datatable--hover { background: #313244; }
    .anomaly-row { color: #f38ba8; }
    .rare-row { color: #fab387; }

    /* ── Center: Inspector (35%) ── */
    #inspector-pane {
        width: 35%; min-width: 30; border-right: solid #313244;
        background: #1e1e2e; padding: 1; overflow-y: auto;
    }
    #brand-label { color: #f9e2af; text-style: bold; text-align: left; padding: 0 1; }
    #path-breadcrumbs { height: auto; margin-bottom: 1; }
    #path-breadcrumbs Button { width: auto; min-width: 6; margin: 0; height: 1; background: transparent; color: #6c7086; border: none; }
    #path-breadcrumbs Button:hover { color: #cdd6f4; }
    #profile-badge { color: #a6e3a1; text-style: bold; margin: 0 1 1 1; }
    #profile-badge.chaotic { color: #f38ba8; }
    #profile-badge.mixed { color: #f9e2af; }

    .inspector-section { margin-bottom: 1; }
    .inspector-section-title { color: #cba6f7; text-style: bold; margin-bottom: 0; }
    .inspector-content { color: #a6adc8; padding: 0 1; }
    .preview-box { background: #181825; padding: 0 1; max-height: 10; overflow-y: auto; color: #a6adc8; border: solid #313244; }
    .anomaly-badge { color: #f38ba8; text-style: bold; }
    .confidence-high { color: #a6e3a1; }
    .confidence-mid { color: #f9e2af; }
    .confidence-low { color: #f38ba8; }
    .cluster-tag { color: #cba6f7; }
    .cleanup-score { color: #fab387; text-style: bold; }
    .action-link { color: #89b4fa; }
    .action-link:hover { color: #b4befe; text-style: underline; }

    #anomaly-map { color: #6c7086; background: #181825; padding: 0 1; border: solid #313244; }
    #anomaly-map .map-you { color: #f38ba8; text-style: bold; }
    #anomaly-map .map-cluster { color: #89b4fa; }

    /* ── Right: Context Rail (25%) ── */
    #context-rail {
        width: 25%; min-width: 24; background: #181825; padding: 1; overflow-y: auto;
    }
    #context-rail .rail-title { color: #cba6f7; text-style: bold; margin-bottom: 1; }
    #context-rail .rail-card {
        background: #1e1e2e; border: solid #313244; padding: 0 1; margin-bottom: 1;
    }
    #context-rail .rail-card-title { color: #f9e2af; text-style: bold; }
    #context-rail .rail-card-desc { color: #a6adc8; }
    #context-rail .rail-card-actions { height: auto; margin-top: 1; }
    #context-rail .rail-card-actions Button { width: auto; min-width: 10; height: 2; margin: 0 1 0 0; }

    #stats-grid { grid-size: 3; grid-gutter: 1; margin-bottom: 1; }
    .stat-tile { background: #1e1e2e; border: solid #313244; padding: 0 1; height: auto; }
    .stat-tile-value { color: #cdd6f4; text-style: bold; text-align: center; }
    .stat-tile-label { color: #6c7086; text-align: center; }
    .bar-fill { background: #89b4fa; }
    .bar-bg { background: #313244; }

    #action-rail { margin-top: 1; }
    #action-rail Button { width: 100%; margin-bottom: 1; height: 2; }

    #progress { margin-top: 1; display: none; }
    #progress.visible { display: block; }

    Button { background: #89b4fa; color: #1e1e2e; }
    Button:hover { background: #74c7ec; }
    .danger { background: #f38ba8; } .danger:hover { background: #eba0ac; }
    .ml-btn { background: #cba6f7; color: #1e1e2e; } .ml-btn:hover { background: #b4befe; }
    .success { background: #a6e3a1; color: #1e1e2e; }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("ctrl+k", "command_palette", "Command"),
        ("r", "scan", "Rescan"),
        ("R", "scan_ml", "ML Scan"),
        ("f", "focus_filter", "Filter"),
        ("/", "focus_filter", ""),
        ("b", "browse", "Browse"),
        ("t", "tools", "Tools"),
        ("s", "settings", "Settings"),
        ("h", "history", "History"),
        ("o", "open_selected", "Open"),
        ("e", "reveal_selected", "Reveal"),
        ("d", "delete_selected", "Delete"),
        ("m", "move_selected_to_category", "Move"),
        ("x", "toggle_mark", "Mark"),
        ("c", "toggle_cluster_view", "Clusters"),
        ("a", "show_anomalies_only", "Anomalies"),
        ("u", "show_uncertain_only", "Uncertain"),
    ]

    scan_result: reactive[ScanResult | None] = reactive(None)
    marked_for_deletion: reactive[list[str]] = reactive([])
    recursive_scan: reactive[bool] = reactive(False)
    view_mode: reactive[str] = reactive("category")
    show_only_anomalies: reactive[bool] = reactive(False)
    show_only_uncertain: reactive[bool] = reactive(False)

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self.config = config or Config.from_env()
        self.logger = setup_logging(self.config.log_level)
        data_dir = self.config.models_dir.parent
        self.history = HistoryManager(data_dir / "history.json")
        self.settings = AppSettings(data_dir / "settings.json")
        self.scanner: FileScanner | None = None
        self.ml_engine: MLEngine | None = None

        self._current_filter: str = ""
        self._sort_column: int = 2
        self._sort_reverse: bool = True
        self._highlighted_path: str | None = None

        self._cluster_map: dict[str, int] = {}
        self._anomaly_paths: set[str] = set()
        self._anomaly_scores: dict[str, float] = {}
        self._confidence_map: dict[str, float] = {}
        self._cleanup_scores: dict[str, float] = {}
        self._anomaly_reasons: dict[str, list[str]] = {}
        self._file_features: dict[str, list[float]] = {}
        self._folder_entropy: float = 0.0
        self._folder_profile: str = ""
        self._drift_delta: float | None = None
        self._cluster_histogram: dict[str, int] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Horizontal(
            Button("🔄 Scan", variant="primary", id="scan-btn"),
            Button("🧠 ML Scan", id="ml-btn", classes="ml-btn"),
            Button("🔧 Tools", id="tools-btn"),
            Button("⚙️ Settings", id="settings-btn"),
            Button("📜 History", id="history-btn"),
            Button("📁 Browse", id="browse-btn"),
            Button("🔀 Clusters", id="cluster-toggle-btn"),
            Button("⌘ Cmd", id="cmd-btn"),
            id="toolbar",
        )
        yield Horizontal(
            Vertical(
                Label("📂 Files"),
                Input(placeholder="Filter files...", id="filter-input"),
                Horizontal(
                    Label("🔍 Deep Scan"),
                    Switch(value=False, id="recursive-switch"),
                    id="recursive-row",
                ),
                DataTable(id="file-table"),
                id="file-pane",
            ),
            Vertical(
                Label("📦 shelvr v3.0  |  The Intelligent File Butler", id="brand-label"),
                Horizontal(id="path-breadcrumbs"),
                Static("", id="profile-badge"),
                Static("Select a file to inspect.", id="inspector-content"),
                id="inspector-pane",
            ),
            Vertical(
                Label("📊 Dashboard", classes="rail-title"),
                Static("", id="stats-content"),
                Rule(),
                Label("💡 Smart Suggestions", classes="rail-title"),
                Static("", id="suggestions-content"),
                Rule(),
                Label("⚡ Quick Actions", classes="rail-title"),
                Vertical(id="action-rail"),
                ProgressBar(total=100, id="progress"),
                id="context-rail",
            ),
            id="bento-grid",
        )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.add_columns("Name", "Size", "Modified", "Category", "Conf")
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.fixed_columns = 1
        table.focus()
        model_path = self.config.models_dir / "shelvr_stacker.joblib"
        if model_path.exists():
            self.ml_engine = MLEngine(model_path, self.logger)
        self._update_breadcrumbs()
        self._update_action_rail()

    # ── Actions ──

    def action_command_palette(self) -> None:
        self.push_screen(CommandPaletteScreen(), self._handle_command)

    def _handle_command(self, cmd: str | None) -> None:
        if not cmd:
            return
        dispatch = {
            "scan": lambda: self.run_scan(use_ml=False),
            "scan_ml": lambda: self.run_scan(use_ml=True),
            "show_anomalies": lambda: setattr(self, "show_only_anomalies", not self.show_only_anomalies),
            "show_uncertain": lambda: setattr(self, "show_only_uncertain", not self.show_only_uncertain),
            "toggle_recursive": lambda: setattr(self, "recursive_scan", not self.recursive_scan),
            "toggle_cluster": self.action_toggle_cluster_view,
            "tools": self.action_tools,
            "settings": self.action_settings,
            "history": self.action_history,
            "browse": self.action_browse,
            "archive_old": self._preview_archive_old,
            "smart_cleanup": self._preview_smart_cleanup,
            "quarantine_anomalies": self._quarantine_anomalies,
        }
        fn = dispatch.get(cmd)
        if fn:
            fn()

    def action_scan(self) -> None:
        self.run_scan(use_ml=False)

    def action_scan_ml(self) -> None:
        self.run_scan(use_ml=True)

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        self.open_browse_screen()

    def action_tools(self) -> None:
        self.push_screen(ToolsScreen(
            self.scan_result, self.settings, self.config.target_path,
            self._cluster_map, self._anomaly_paths, self._cleanup_scores, self._file_features,
        ), self._handle_tool_plan)

    def action_settings(self) -> None:
        self.push_screen(SettingsScreen(self.settings))

    def action_history(self) -> None:
        self.push_screen(HistoryScreen(self.history))

    def action_open_selected(self) -> None:
        if self._highlighted_path:
            self._open_file(self._highlighted_path)

    def action_reveal_selected(self) -> None:
        if self._highlighted_path:
            self._reveal_file(self._highlighted_path)

    def action_delete_selected(self) -> None:
        self.delete_selected()

    def action_move_selected_to_category(self) -> None:
        self.move_selected_to_category()

    def action_toggle_mark(self) -> None:
        if self._highlighted_path:
            path = self._highlighted_path
            if path in self.marked_for_deletion:
                self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
            else:
                self.marked_for_deletion = [*self.marked_for_deletion, path]

    def action_toggle_cluster_view(self) -> None:
        self.view_mode = "cluster" if self.view_mode == "category" else "category"

    def action_show_anomalies_only(self) -> None:
        self.show_only_anomalies = not self.show_only_anomalies

    def action_show_uncertain_only(self) -> None:
        self.show_only_uncertain = not self.show_only_uncertain

    def scroll_to_output(self) -> None:
        try:
            self.query_one("#inspector-pane", Container).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self) -> None:
        def on_select(new_path: Path) -> None:
            if new_path != self.config.target_path:
                object.__setattr__(self.config, "target_path", new_path)
                self._update_breadcrumbs()
                self.notify(f"Target: {new_path.name}", title="Folder Changed")
                self.run_scan(use_ml=False)
        self.push_screen(BrowseScreen(self.config.target_path), on_select)

    def _update_breadcrumbs(self) -> None:
        container = self.query_one("#path-breadcrumbs", Horizontal)
        container.remove_children()
        parts = list(self.config.target_path.parts)
        for i, part in enumerate(parts):
            path_so_far = Path(*parts[:i + 1])
            btn = Button(part, id=f"bc-{i}")
            btn.styles.width = "auto"
            btn.styles.min_width = 3
            btn.styles.height = 1
            btn.styles.background = "transparent"
            btn.styles.color = "#6c7086"
            btn.styles.border = "none"
            btn.styles.margin = (0, 0, 0, 0)
            container.mount(btn)
            if i < len(parts) - 1:
                container.mount(Static(" / ", classes="breadcrumb-sep"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
        if btn and btn.startswith("bc-"):
            idx = int(btn.split("-")[1])
            parts = list(self.config.target_path.parts)
            new_path = Path(*parts[:idx + 1])
            object.__setattr__(self.config, "target_path", new_path)
            self._update_breadcrumbs()
            self.notify(f"Navigated to: {new_path.name}", title="Browse")
            self.run_scan(use_ml=False)
            return
        if btn == "scan-btn":
            self.run_scan(use_ml=False)
        elif btn == "ml-btn":
            self.run_scan(use_ml=True)
        elif btn == "tools-btn":
            self.action_tools()
        elif btn == "settings-btn":
            self.action_settings()
        elif btn == "history-btn":
            self.action_history()
        elif btn == "browse-btn":
            self.open_browse_screen()
        elif btn == "cluster-toggle-btn":
            self.action_toggle_cluster_view()
        elif btn == "cmd-btn":
            self.action_command_palette()
        elif btn == "rail-open":
            self.action_open_selected()
        elif btn == "rail-reveal":
            self.action_reveal_selected()
        elif btn == "rail-rename":
            self.rename_selected()
        elif btn == "rail-delete":
            self.delete_selected()
        elif btn == "rail-move":
            self.move_selected_to_category()
        elif btn == "rail-similar":
            self._show_related_files()
        elif btn == "rail-mark":
            self.action_toggle_mark()
        elif btn == "rail-cleanup":
            self._preview_smart_cleanup()
        elif btn == "rail-archive":
            self._preview_archive_old()
        elif btn and btn.startswith("suggest-"):
            self._handle_suggestion_click(btn)

    def _update_action_rail(self) -> None:
        rail = self.query_one("#action-rail", Vertical)
        rail.remove_children()
        has_sel = self._highlighted_path is not None
        if has_sel:
            rail.mount(Button("🚀 Open", id="rail-open", variant="primary"))
            rail.mount(Button("📂 Reveal", id="rail-reveal"))
            rail.mount(Button("✏️ Rename", id="rail-rename"))
            rail.mount(Button("🗑️ Delete", id="rail-delete", classes="danger"))
            rail.mount(Button("📁 Move to Cat", id="rail-move"))
            rail.mount(Button("🔍 Find Similar", id="rail-similar", classes="ml-btn"))
            is_marked = self._highlighted_path in self.marked_for_deletion
            rail.mount(Button("✓ Unmark" if is_marked else "✗ Mark", id="rail-mark"))
        else:
            rail.mount(Button("🧹 Smart Cleanup", id="rail-cleanup", classes="ml-btn"))
            rail.mount(Button("📦 Archive Old", id="rail-archive"))

    def _handle_tool_plan(self, plans: list[dict]) -> None:
        if not plans:
            return
        self.push_screen(DryRunScreen(plans), lambda c: self._execute_plans(plans, c))

    def _execute_plans(self, plans: list[dict], confirmed: bool) -> None:
        if not confirmed:
            self.notify("Cancelled.", severity="information")
            return
        def do_work() -> None:
            worker = get_current_worker()
            success = 0
            for plan in plans:
                if worker.is_cancelled:
                    break
                try:
                    src = Path(plan["source"])
                    if plan["action"] in ("move", "archive"):
                        dest = Path(plan["dest"])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dest))
                        self.history.add(plan["action"], [str(src)], [str(dest)])
                    elif plan["action"] == "delete":
                        quarantine = Path(self.settings.quarantine_path)
                        quarantine.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), quarantine / src.name)
                        self.history.add("delete", [str(src)], metadata={"quarantine": str(quarantine)})
                    success += 1
                except Exception as exc:
                    self.logger.warning("Plan failed: %s", exc)
            self.call_from_thread(lambda: (self.notify(f"✅ {success}/{len(plans)} done", title="Done"), self.run_scan(use_ml=False)))
        self.run_worker(do_work, name="execute_plans", thread=True)


# ────────────────────────────────
# Main App
# ────────────────────────────────

class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #11111b; }

    /* ── Toolbar ── */
    #toolbar {
        height: auto; padding: 0 1; background: #181825; border-bottom: solid #313244;
    }
    #toolbar Button { width: auto; min-width: 12; margin: 0 1 0 0; height: 3; }

    /* ── Bento Grid ── */
    #bento-grid { height: 1fr; }

    /* ── Left: File Table (40%) ── */
    #file-pane {
        width: 40%; min-width: 32; border-right: solid #313244;
        background: #181825; padding: 1;
    }
    #file-pane Label { color: #cdd6f4; text-style: bold; margin-bottom: 1; }
    #filter-input { margin-bottom: 1; }
    DataTable {
        height: 1fr; background: #11111b; color: #cdd6f4; border: none;
    }
    DataTable > .datatable--header {
        background: #313244; color: #cdd6f4; text-style: bold;
    }
    DataTable > .datatable--cursor { background: #45475a; text-style: bold; }
    DataTable > .datatable--hover { background: #313244; }
    .anomaly-row { color: #f38ba8; }
    .rare-row { color: #fab387; }

    /* ── Center: Inspector (35%) ── */
    #inspector-pane {
        width: 35%; min-width: 30; border-right: solid #313244;
        background: #1e1e2e; padding: 1; overflow-y: auto;
    }
    #brand-label { color: #f9e2af; text-style: bold; text-align: left; padding: 0 1; }
    #path-breadcrumbs { height: auto; margin-bottom: 1; }
    #path-breadcrumbs Button { width: auto; min-width: 6; margin: 0; height: 1; background: transparent; color: #6c7086; border: none; }
    #path-breadcrumbs Button:hover { color: #cdd6f4; }
    #profile-badge { color: #a6e3a1; text-style: bold; margin: 0 1 1 1; }
    #profile-badge.chaotic { color: #f38ba8; }
    #profile-badge.mixed { color: #f9e2af; }

    .inspector-section { margin-bottom: 1; }
    .inspector-section-title { color: #cba6f7; text-style: bold; margin-bottom: 0; }
    .inspector-content { color: #a6adc8; padding: 0 1; }
    .preview-box { background: #181825; padding: 0 1; max-height: 10; overflow-y: auto; color: #a6adc8; border: solid #313244; }
    .anomaly-badge { color: #f38ba8; text-style: bold; }
    .confidence-high { color: #a6e3a1; }
    .confidence-mid { color: #f9e2af; }
    .confidence-low { color: #f38ba8; }
    .cluster-tag { color: #cba6f7; }
    .cleanup-score { color: #fab387; text-style: bold; }
    .action-link { color: #89b4fa; }
    .action-link:hover { color: #b4befe; text-style: underline; }

    #anomaly-map { color: #6c7086; background: #181825; padding: 0 1; border: solid #313244; }
    #anomaly-map .map-you { color: #f38ba8; text-style: bold; }
    #anomaly-map .map-cluster { color: #89b4fa; }

    /* ── Right: Context Rail (25%) ── */
    #context-rail {
        width: 25%; min-width: 24; background: #181825; padding: 1; overflow-y: auto;
    }
    #context-rail .rail-title { color: #cba6f7; text-style: bold; margin-bottom: 1; }
    #context-rail .rail-card {
        background: #1e1e2e; border: solid #313244; padding: 0 1; margin-bottom: 1;
    }
    #context-rail .rail-card-title { color: #f9e2af; text-style: bold; }
    #context-rail .rail-card-desc { color: #a6adc8; }
    #context-rail .rail-card-actions { height: auto; margin-top: 1; }
    #context-rail .rail-card-actions Button { width: auto; min-width: 10; height: 2; margin: 0 1 0 0; }

    #stats-grid { grid-size: 3; grid-gutter: 1; margin-bottom: 1; }
    .stat-tile { background: #1e1e2e; border: solid #313244; padding: 0 1; height: auto; }
    .stat-tile-value { color: #cdd6f4; text-style: bold; text-align: center; }
    .stat-tile-label { color: #6c7086; text-align: center; }
    .bar-fill { background: #89b4fa; }
    .bar-bg { background: #313244; }

    #action-rail { margin-top: 1; }
    #action-rail Button { width: 100%; margin-bottom: 1; height: 2; }

    #progress { margin-top: 1; display: none; }
    #progress.visible { display: block; }

    Button { background: #89b4fa; color: #1e1e2e; }
    Button:hover { background: #74c7ec; }
    .danger { background: #f38ba8; } .danger:hover { background: #eba0ac; }
    .ml-btn { background: #cba6f7; color: #1e1e2e; } .ml-btn:hover { background: #b4befe; }
    .success { background: #a6e3a1; color: #1e1e2e; }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("ctrl+k", "command_palette", "Command"),
        ("r", "scan", "Rescan"),
        ("R", "scan_ml", "ML Scan"),
        ("f", "focus_filter", "Filter"),
        ("/", "focus_filter", ""),
        ("b", "browse", "Browse"),
        ("t", "tools", "Tools"),
        ("s", "settings", "Settings"),
        ("h", "history", "History"),
        ("o", "open_selected", "Open"),
        ("e", "reveal_selected", "Reveal"),
        ("d", "delete_selected", "Delete"),
        ("m", "move_selected_to_category", "Move"),
        ("x", "toggle_mark", "Mark"),
        ("c", "toggle_cluster_view", "Clusters"),
        ("a", "show_anomalies_only", "Anomalies"),
        ("u", "show_uncertain_only", "Uncertain"),
    ]

    scan_result: reactive[ScanResult | None] = reactive(None)
    marked_for_deletion: reactive[list[str]] = reactive([])
    recursive_scan: reactive[bool] = reactive(False)
    view_mode: reactive[str] = reactive("category")
    show_only_anomalies: reactive[bool] = reactive(False)
    show_only_uncertain: reactive[bool] = reactive(False)

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self.config = config or Config.from_env()
        self.logger = setup_logging(self.config.log_level)
        data_dir = self.config.models_dir.parent
        self.history = HistoryManager(data_dir / "history.json")
        self.settings = AppSettings(data_dir / "settings.json")
        self.scanner: FileScanner | None = None
        self.ml_engine: MLEngine | None = None

        self._current_filter: str = ""
        self._sort_column: int = 2
        self._sort_reverse: bool = True
        self._highlighted_path: str | None = None

        self._cluster_map: dict[str, int] = {}
        self._anomaly_paths: set[str] = set()
        self._anomaly_scores: dict[str, float] = {}
        self._confidence_map: dict[str, float] = {}
        self._cleanup_scores: dict[str, float] = {}
        self._anomaly_reasons: dict[str, list[str]] = {}
        self._file_features: dict[str, list[float]] = {}
        self._folder_entropy: float = 0.0
        self._folder_profile: str = ""
        self._drift_delta: float | None = None
        self._cluster_histogram: dict[str, int] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Horizontal(
            Button("🔄 Scan", variant="primary", id="scan-btn"),
            Button("🧠 ML Scan", id="ml-btn", classes="ml-btn"),
            Button("🔧 Tools", id="tools-btn"),
            Button("⚙️ Settings", id="settings-btn"),
            Button("📜 History", id="history-btn"),
            Button("📁 Browse", id="browse-btn"),
            Button("🔀 Clusters", id="cluster-toggle-btn"),
            Button("⌘ Cmd", id="cmd-btn"),
            id="toolbar",
        )
        yield Horizontal(
            Vertical(
                Label("📂 Files"),
                Input(placeholder="Filter files...", id="filter-input"),
                Horizontal(
                    Label("🔍 Deep Scan"),
                    Switch(value=False, id="recursive-switch"),
                    id="recursive-row",
                ),
                DataTable(id="file-table"),
                id="file-pane",
            ),
            Vertical(
                Label("📦 shelvr v3.0  |  The Intelligent File Butler", id="brand-label"),
                Horizontal(id="path-breadcrumbs"),
                Static("", id="profile-badge"),
                Static("Select a file to inspect.", id="inspector-content"),
                id="inspector-pane",
            ),
            Vertical(
                Label("📊 Dashboard", classes="rail-title"),
                Static("", id="stats-content"),
                Rule(),
                Label("💡 Smart Suggestions", classes="rail-title"),
                Static("", id="suggestions-content"),
                Rule(),
                Label("⚡ Quick Actions", classes="rail-title"),
                Vertical(id="action-rail"),
                ProgressBar(total=100, id="progress"),
                id="context-rail",
            ),
            id="bento-grid",
        )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.add_columns("Name", "Size", "Modified", "Category", "Conf")
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.fixed_columns = 1
        table.focus()
        model_path = self.config.models_dir / "shelvr_stacker.joblib"
        if model_path.exists():
            self.ml_engine = MLEngine(model_path, self.logger)
        self._update_breadcrumbs()
        self._update_action_rail()

    # ── Actions ──

    def action_command_palette(self) -> None:
        self.push_screen(CommandPaletteScreen(), self._handle_command)

    def _handle_command(self, cmd: str | None) -> None:
        if not cmd:
            return
        dispatch = {
            "scan": lambda: self.run_scan(use_ml=False),
            "scan_ml": lambda: self.run_scan(use_ml=True),
            "show_anomalies": lambda: setattr(self, "show_only_anomalies", not self.show_only_anomalies),
            "show_uncertain": lambda: setattr(self, "show_only_uncertain", not self.show_only_uncertain),
            "toggle_recursive": lambda: setattr(self, "recursive_scan", not self.recursive_scan),
            "toggle_cluster": self.action_toggle_cluster_view,
            "tools": self.action_tools,
            "settings": self.action_settings,
            "history": self.action_history,
            "browse": self.action_browse,
            "archive_old": self._preview_archive_old,
            "smart_cleanup": self._preview_smart_cleanup,
            "quarantine_anomalies": self._quarantine_anomalies,
        }
        fn = dispatch.get(cmd)
        if fn:
            fn()

    def action_scan(self) -> None:
        self.run_scan(use_ml=False)

    def action_scan_ml(self) -> None:
        self.run_scan(use_ml=True)

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        self.open_browse_screen()

    def action_tools(self) -> None:
        self.push_screen(ToolsScreen(
            self.scan_result, self.settings, self.config.target_path,
            self._cluster_map, self._anomaly_paths, self._cleanup_scores, self._file_features,
        ), self._handle_tool_plan)

    def action_settings(self) -> None:
        self.push_screen(SettingsScreen(self.settings))

    def action_history(self) -> None:
        self.push_screen(HistoryScreen(self.history))

    def action_open_selected(self) -> None:
        if self._highlighted_path:
            self._open_file(self._highlighted_path)

    def action_reveal_selected(self) -> None:
        if self._highlighted_path:
            self._reveal_file(self._highlighted_path)

    def action_delete_selected(self) -> None:
        self.delete_selected()

    def action_move_selected_to_category(self) -> None:
        self.move_selected_to_category()

    def action_toggle_mark(self) -> None:
        if self._highlighted_path:
            path = self._highlighted_path
            if path in self.marked_for_deletion:
                self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
            else:
                self.marked_for_deletion = [*self.marked_for_deletion, path]

    def action_toggle_cluster_view(self) -> None:
        self.view_mode = "cluster" if self.view_mode == "category" else "category"

    def action_show_anomalies_only(self) -> None:
        self.show_only_anomalies = not self.show_only_anomalies

    def action_show_uncertain_only(self) -> None:
        self.show_only_uncertain = not self.show_only_uncertain

    def scroll_to_output(self) -> None:
        try:
            self.query_one("#inspector-pane", Container).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self) -> None:
        def on_select(new_path: Path) -> None:
            if new_path != self.config.target_path:
                object.__setattr__(self.config, "target_path", new_path)
                self._update_breadcrumbs()
                self.notify(f"Target: {new_path.name}", title="Folder Changed")
                self.run_scan(use_ml=False)
        self.push_screen(BrowseScreen(self.config.target_path), on_select)

    def _update_breadcrumbs(self) -> None:
        container = self.query_one("#path-breadcrumbs", Horizontal)
        container.remove_children()
        parts = list(self.config.target_path.parts)
        for i, part in enumerate(parts):
            path_so_far = Path(*parts[:i + 1])
            btn = Button(part, id=f"bc-{i}")
            btn.styles.width = "auto"
            btn.styles.min_width = 3
            btn.styles.height = 1
            btn.styles.background = "transparent"
            btn.styles.color = "#6c7086"
            btn.styles.border = "none"
            btn.styles.margin = (0, 0, 0, 0)
            container.mount(btn)
            if i < len(parts) - 1:
                container.mount(Static(" / ", classes="breadcrumb-sep"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
        if btn and btn.startswith("bc-"):
            idx = int(btn.split("-")[1])
            parts = list(self.config.target_path.parts)
            new_path = Path(*parts[:idx + 1])
            object.__setattr__(self.config, "target_path", new_path)
            self._update_breadcrumbs()
            self.notify(f"Navigated to: {new_path.name}", title="Browse")
            self.run_scan(use_ml=False)
            return
        if btn == "scan-btn":
            self.run_scan(use_ml=False)
        elif btn == "ml-btn":
            self.run_scan(use_ml=True)
        elif btn == "tools-btn":
            self.action_tools()
        elif btn == "settings-btn":
            self.action_settings()
        elif btn == "history-btn":
            self.action_history()
        elif btn == "browse-btn":
            self.open_browse_screen()
        elif btn == "cluster-toggle-btn":
            self.action_toggle_cluster_view()
        elif btn == "cmd-btn":
            self.action_command_palette()
        elif btn == "rail-open":
            self.action_open_selected()
        elif btn == "rail-reveal":
            self.action_reveal_selected()
        elif btn == "rail-rename":
            self.rename_selected()
        elif btn == "rail-delete":
            self.delete_selected()
        elif btn == "rail-move":
            self.move_selected_to_category()
        elif btn == "rail-similar":
            self._show_related_files()
        elif btn == "rail-mark":
            self.action_toggle_mark()
        elif btn == "rail-cleanup":
            self._preview_smart_cleanup()
        elif btn == "rail-archive":
            self._preview_archive_old()
        elif btn and btn.startswith("suggest-"):
            self._handle_suggestion_click(btn)

    def _update_action_rail(self) -> None:
        rail = self.query_one("#action-rail", Vertical)
        rail.remove_children()
        has_sel = self._highlighted_path is not None
        if has_sel:
            rail.mount(Button("🚀 Open", id="rail-open", variant="primary"))
            rail.mount(Button("📂 Reveal", id="rail-reveal"))
            rail.mount(Button("✏️ Rename", id="rail-rename"))
            rail.mount(Button("🗑️ Delete", id="rail-delete", classes="danger"))
            rail.mount(Button("📁 Move to Cat", id="rail-move"))
            rail.mount(Button("🔍 Find Similar", id="rail-similar", classes="ml-btn"))
            is_marked = self._highlighted_path in self.marked_for_deletion
            rail.mount(Button("✓ Unmark" if is_marked else "✗ Mark", id="rail-mark"))
        else:
            rail.mount(Button("🧹 Smart Cleanup", id="rail-cleanup", classes="ml-btn"))
            rail.mount(Button("📦 Archive Old", id="rail-archive"))

    def _handle_tool_plan(self, plans: list[dict]) -> None:
        if not plans:
            return
        self.push_screen(DryRunScreen(plans), lambda c: self._execute_plans(plans, c))

    def _execute_plans(self, plans: list[dict], confirmed: bool) -> None:
        if not confirmed:
            self.notify("Cancelled.", severity="information")
            return
        def do_work() -> None:
            worker = get_current_worker()
            success = 0
            for plan in plans:
                if worker.is_cancelled:
                    break
                try:
                    src = Path(plan["source"])
                    if plan["action"] in ("move", "archive"):
                        dest = Path(plan["dest"])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dest))
                        self.history.add(plan["action"], [str(src)], [str(dest)])
                    elif plan["action"] == "delete":
                        quarantine = Path(self.settings.quarantine_path)
                        quarantine.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), quarantine / src.name)
                        self.history.add("delete", [str(src)], metadata={"quarantine": str(quarantine)})
                    success += 1
                except Exception as exc:
                    self.logger.warning("Plan failed: %s", exc)
            self.call_from_thread(lambda: (self.notify(f"✅ {success}/{len(plans)} done", title="Done"), self.run_scan(use_ml=False)))
        self.run_worker(do_work, name="execute_plans", thread=True)

    # ── Scanning ──

    def run_scan(self, use_ml: bool = False) -> Worker[None]:
        self.scan_result = None
        self._cluster_map = {}
        self._anomaly_paths = set()
        self._anomaly_scores = {}
        self._confidence_map = {}
        self._cleanup_scores = {}
        self._anomaly_reasons = {}
        self._file_features = {}
        self._folder_entropy = 0.0
        self._folder_profile = ""
        self._drift_delta = None
        self._cluster_histogram = {}
        self.refresh_table()

        progress = self.query_one("#progress", ProgressBar)
        progress.remove_class("visible")
        progress.update(total=100, progress=0)
        progress.add_class("visible")
        self.query_one("#stats-content", Static).update("⏳ Scanning...")

        return self.run_worker(
            partial(self._scan_folder, use_ml=use_ml, recursive=self.recursive_scan),
            name="scan_folder",
            thread=True,
        )

    def _scan_folder(self, use_ml: bool = False, recursive: bool = False) -> None:
        worker = get_current_worker()

        def update_progress(val: float) -> None:
            if not worker.is_cancelled:
                self.call_from_thread(lambda v=val: self.query_one("#progress", ProgressBar).update(progress=v))

        def set_status(msg: str) -> None:
            self.call_from_thread(lambda: self.query_one("#stats-content", Static).update(msg))

        def hide_progress() -> None:
            self.call_from_thread(lambda: self.query_one("#progress", ProgressBar).remove_class("visible"))

        try:
            # ── FIX: Path validation for "Scan failed: 3" (ERROR_PATH_NOT_FOUND) ──
            target = self.config.target_path
            if not target.exists():
                self.call_from_thread(lambda: self.notify(f"❌ Folder not found: {target}", severity="error"))
                set_status(f"❌ Folder not found: {target}")
                hide_progress()
                return
            if not target.is_dir():
                self.call_from_thread(lambda: self.notify(f"❌ Not a folder: {target}", severity="error"))
                set_status(f"❌ Not a folder: {target}")
                hide_progress()
                return

            if self.ml_engine is None and use_ml:
                set_status("⚠️ ML models not found. Run: shelvr --download-models [--kaggle]")
                hide_progress()
                return

            scanner = FileScanner(
                target_path=self.config.target_path,
                logger=self.logger,
                ml_engine=self.ml_engine if use_ml else None,
                enable_hashing=self.config.enable_hashing,
            )
            result = scanner.scan(use_ml=use_ml, progress_callback=update_progress, recursive=recursive)

            # ── ML Post-Processing ──
            clusters: dict[str, int] = {}
            anomalies: set[str] = set()
            anomaly_scores: dict[str, float] = {}
            confidence: dict[str, float] = {}
            cleanup_scores: dict[str, float] = {}
            anomaly_reasons: dict[str, list[str]] = {}
            file_features: dict[str, list[float]] = {}
            cluster_histogram: Counter = Counter()

            category_counts: dict[str, int] = Counter()
            for f in result.files:
                category_counts[f.category] = category_counts.get(f.category, 0) + 1
            total = len(result.files) or 1

            avg_depth = sum(len(Path(f.path).parts) for f in result.files) / total
            avg_name_len = sum(len(f.name) for f in result.files) / total
            ext_counts = Counter(f.extension.lower() for f in result.files)

            for f in result.files:
                feat = _extract_path_features(f.path)
                file_features[f.path] = feat

                cid = -1
                score = 0.0
                if self.ml_engine and self.ml_engine.is_available:
                    cid = self.ml_engine.get_cluster(f.path)
                    score = self.ml_engine.get_anomaly_score(f.path)

                clusters[f.path] = cid
                anomaly_scores[f.path] = score
                cluster_histogram[cid] += 1

                cat_ratio = category_counts.get(f.category, 0) / total
                conf = max(0.0, min(1.0, 1.0 - (score / 3.0) + (cat_ratio * 0.3)))
                confidence[f.path] = conf

                age_days = (datetime.now() - f.modified).days
                rarity = 1.0 - cat_ratio
                cleanup = min(100.0, (score * 20) + (age_days / 10) + (rarity * 30))
                cleanup_scores[f.path] = cleanup

                reasons: list[str] = []
                p = Path(f.path)
                if score > 1.5:
                    if len(p.parts) > avg_depth + 2:
                        reasons.append(f"Unusual depth ({len(p.parts)} vs avg {avg_depth:.0f})")
                    if len(f.name) > avg_name_len * 2:
                        reasons.append(f"Very long filename ({len(f.name)} chars)")
                    ext_ratio = ext_counts.get(f.extension.lower(), 0) / total
                    if ext_ratio < 0.02:
                        reasons.append(f"Rare extension ({f.extension or 'none'})")
                    if f.category in ("executable", "config"):
                        reasons.append(f"Risky category ({f.category})")
                    if not reasons:
                        reasons.append("Statistical outlier in latent space")
                anomaly_reasons[f.path] = reasons

                if score > 1.5 or (category_counts.get(f.category, 0) / total) < 0.05:
                    anomalies.add(f.path)

            entropy = _entropy(cluster_histogram)
            self._folder_entropy = entropy
            if entropy < 0.3:
                profile = "Focused Workspace"
            elif entropy < 0.7:
                profile = "Mixed Content"
            else:
                profile = "Chaotic Dump"
            if len(anomalies) / total > 0.15:
                profile += " | High Anomaly Rate"

            last_hist = self.history.get_last_histogram()
            drift = None
            if last_hist:
                all_keys = set(last_hist.keys()) | set(cluster_histogram.keys())
                total_last = sum(last_hist.values()) or 1
                total_curr = sum(cluster_histogram.values()) or 1
                js_div = 0.0
                for k in all_keys:
                    p_last = last_hist.get(k, 0) / total_last
                    p_curr = cluster_histogram.get(k, 0) / total_curr
                    m = (p_last + p_curr) / 2
                    if m > 0:
                        if p_last > 0:
                            js_div += p_last * math.log2(p_last / m)
                        if p_curr > 0:
                            js_div += p_curr * math.log2(p_curr / m)
                drift = js_div / 2

            def apply_result() -> None:
                self.scan_result = result
                self.marked_for_deletion = []
                self._cluster_map = clusters
                self._anomaly_paths = anomalies
                self._anomaly_scores = anomaly_scores
                self._confidence_map = confidence
                self._cleanup_scores = cleanup_scores
                self._anomaly_reasons = anomaly_reasons
                self._file_features = file_features
                self._folder_profile = profile
                self._drift_delta = drift
                self._cluster_histogram = dict(cluster_histogram)
                self.scroll_to_output()
                self._update_breadcrumbs()
                self._update_action_rail()

            self.call_from_thread(apply_result)

            status = "🧠 ML scan complete!" if use_ml else "✅ Standard scan complete!"
            set_status(status)
            self.call_from_thread(lambda msg=status: self.notify(msg, title="Scan Complete", severity="information", timeout=3))

            self.history.add("scan", [], metadata={
                "cluster_histogram": dict(cluster_histogram),
                "profile": profile,
                "entropy": entropy,
            })
        except Exception as exc:
            self.logger.exception("Scan failed")
            set_status(f"❌ Scan failed: {exc}")
            self.call_from_thread(self.scroll_to_output)
        finally:
            hide_progress()

    # ── Watchers ──

    def watch_scan_result(self, result: ScanResult | None) -> None:
        if result is not None:
            self.refresh_table()
            self.update_stats()
            self.update_suggestions()

    def watch_recursive_scan(self, recursive: bool) -> None:
        self.notify(f"{'🔍 Recursive' if recursive else '📂 Flat'} scan mode", severity="information", timeout=2)

    def watch_view_mode(self, mode: str) -> None:
        self.refresh_table()
        self.notify(f"View: {mode.title()}", severity="information", timeout=2)

    def watch_show_only_anomalies(self, val: bool) -> None:
        self.refresh_table()
        self.notify(f"{'⚠️ Anomalies only' if val else 'All files'}", severity="information", timeout=2)

    def watch_show_only_uncertain(self, val: bool) -> None:
        self.refresh_table()
        self.notify(f"{'❓ Uncertain only' if val else 'All files'}", severity="information", timeout=2)

    def watch_marked_for_deletion(self, paths: list[str]) -> None:
        self.refresh_table()
        self._update_action_rail()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter-input":
            self._current_filter = event.value
            self.refresh_table()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.switch.id == "recursive-switch":
            self.recursive_scan = event.value

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        if self._sort_column == event.column_index:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = event.column_index
            self._sort_reverse = False
        self.refresh_table()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None:
            self._highlighted_path = None
            self.query_one("#inspector-content", Static).update("Select a file to inspect.")
            self._update_action_rail()
            return

        path_str = str(event.row_key.value)
        self._highlighted_path = path_str
        self._update_action_rail()
        if self.scan_result is None:
            return

        file_info = next((f for f in self.scan_result.files if f.path == path_str), None)
        if file_info is None:
            return

        self._render_inspector(file_info)

    def _render_inspector(self, file_info: FileInfo) -> None:
        size_bytes, created_str, perms = "?", "N/A", "???"
        try:
            p = Path(file_info.path)
            st = p.stat()
            size_bytes = f"{st.st_size:,}"
            created = datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime))
            created_str = created.strftime("%Y-%m-%d %H:%M:%S")
            perms = oct(st.st_mode)[-3:]
        except Exception:
            pass

        cluster_id = self._cluster_map.get(file_info.path, -1)
        anomaly = file_info.path in self._anomaly_paths
        conf = self._confidence_map.get(file_info.path, 0.0)
        cleanup = self._cleanup_scores.get(file_info.path, 0.0)
        reasons = self._anomaly_reasons.get(file_info.path, [])

        cluster_label = self.settings.get_cluster_label(file_info.category, cluster_id) if cluster_id >= 0 else "—"
        cluster_str = f"  [cluster-tag]{cluster_label} (ID:{cluster_id})[/]" if cluster_id >= 0 else ""
        anomaly_str = "  [anomaly-badge]⚠️ ANOMALY[/]" if anomaly else ""
        conf_cls = "confidence-high" if conf >= 0.7 else "confidence-mid" if conf >= 0.4 else "confidence-low"
        conf_bar = "█" * int(conf * 10) + "░" * (10 - int(conf * 10))

        lines = [
            f"[b]Name:[/b]        {file_info.name}",
            f"[b]Path:[/b]        {file_info.path}",
            f"[b]Size:[/b]        {file_info.size_human} ({size_bytes} bytes)",
            f"[b]Modified:[/b]    {file_info.modified.strftime('%Y-%m-%d %H:%M:%S')}",
            f"[b]Created:[/b]     {created_str}",
            f"[b]Extension:[/b]   {file_info.extension or 'none'}",
            f"[b]Category:[/b]    {file_info.category}{cluster_str}{anomaly_str}",
            f"[b]Permissions:[/b] {perms}",
            f"[b]Confidence:[/b]  [{conf_cls}]{conf_bar} {conf:.0%}[/]",
            f"[b]Clean Score:[/b] [cleanup-score]{cleanup:.0f}/100[/]",
        ]
        if file_info.hash:
            lines.append(f"[b]Hash:[/b]        {file_info.hash}")

        if reasons:
            lines.append("")
            lines.append("[b]Why anomalous?[/b]")
            for r in reasons[:3]:
                lines.append(f"  • {r}")

        preview = self._get_text_preview(file_info.path)
        if preview:
            lines.append("")
            lines.append("[b]Preview:[/b]")
            lines.append(f"[preview-box]{preview}[/preview-box]")

        # Anomaly Map ASCII
        if self._cluster_histogram and cluster_id >= 0:
            lines.append("")
            lines.append("[b]Cluster Map:[/b]")
            map_lines = ["[anomaly-map]"]
            for cid in sorted(self._cluster_histogram.keys())[:5]:
                marker = "✦" if cid == cluster_id else "·"
                label = self.settings.get_cluster_label(file_info.category, cid)
                map_lines.append(f"  {marker}  [{label}]")
            if len(self._cluster_histogram) > 5:
                map_lines.append(f"  ... and {len(self._cluster_histogram) - 5} more clusters")
            map_lines.append("[/anomaly-map]")
            lines.extend(map_lines)

        self.query_one("#inspector-content", Static).update("\n".join(lines))

    def _get_text_preview(self, path: str, max_lines: int = 12) -> str | None:
        ext = Path(path).suffix.lower()
        if ext not in (".txt", ".md", ".py", ".js", ".json", ".yaml", ".yml", ".csv", ".log", ".ini", ".cfg", ".html", ".css", ".ts", ".rs", ".go", ".java", ".c", ".cpp", ".h"):
            return None
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                lines = []
                for i, line in enumerate(f):
                    if i >= max_lines:
                        lines.append("...")
                        break
                    stripped = line.rstrip()
                    if len(stripped) > 80:
                        stripped = stripped[:77] + "..."
                    lines.append(stripped)
                return "\n".join(lines) if lines else None
        except Exception:
            return None

    def _show_related_files(self) -> None:
        if not self._highlighted_path or not self._file_features:
            return
        target_feat = self._file_features.get(self._highlighted_path)
        if target_feat is None:
            return
        related: list[tuple[str, float]] = []
        for path, feat in self._file_features.items():
            if path == self._highlighted_path:
                continue
            sim = _cosine_similarity(target_feat, feat)
            if sim > 0.5:
                related.append((path, sim))
        related.sort(key=lambda x: x[1], reverse=True)
        self.push_screen(RelatedFilesScreen(self._highlighted_path, related))

    def refresh_table(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.clear()
        if self.scan_result is None or not self.scan_result.files:
            return

        files = list(self.scan_result.files)
        if self._current_filter:
            q = self._current_filter.lower()
            files = [f for f in files if q in f.name.lower() or q in f.extension.lower() or q in f.category.lower()]

        if self.show_only_anomalies:
            files = [f for f in files if f.path in self._anomaly_paths]
        if self.show_only_uncertain:
            files = [f for f in files if self._confidence_map.get(f.path, 1.0) < 0.5]

        if self.view_mode == "cluster":
            files = sorted(files, key=lambda f: (self._cluster_map.get(f.path, 999), f.name.lower()))
            if table.columns:
                table.columns[3].label = "Cluster"
        else:
            sort_keys = {
                0: lambda f: f.name.lower(), 1: lambda f: f.size_mb,
                2: lambda f: f.modified, 3: lambda f: f.category.lower(),
                4: lambda f: self._confidence_map.get(f.path, 0.0),
            }
            files = sorted(files, key=sort_keys.get(self._sort_column, lambda f: f.modified), reverse=self._sort_reverse)
            if table.columns:
                table.columns[3].label = "Category"

        for fi in files[:300]:
            is_marked = fi.path in self.marked_for_deletion
            is_anomaly = fi.path in self._anomaly_paths
            prefix = "✓ " if is_marked else ""
            prefix += "⚠️ " if is_anomaly else "  " if not is_marked else ""

            if self.view_mode == "cluster":
                cid = self._cluster_map.get(fi.path, -1)
                col_val = self.settings.get_cluster_label(fi.category, cid) if cid >= 0 else "—"
            else:
                col_val = fi.category

            conf = self._confidence_map.get(fi.path, 0.0)
            conf_bar = "█" * int(conf * 5) + "░" * (5 - int(conf * 5))

            table.add_row(
                prefix + truncate_name(fi.name, 26),
                fi.size_human,
                fi.modified.strftime("%Y-%m-%d %H:%M"),
                col_val,
                conf_bar,
                key=fi.path,
            )

    def update_stats(self) -> None:
        if self.scan_result is None or not self.scan_result.files:
            self.query_one("#stats-content", Static).update("No files found.")
            return

        total_files = self.scan_result.total_files
        total_size = self.scan_result.total_size_mb
        categories: dict[str, int] = {}
        for f in self.scan_result.files:
            categories[f.category] = categories.get(f.category, 0) + 1

        lines = [
            f"📁 {total_files} files | 💾 {format_size(total_size)}",
            "",
        ]

        # Profile badge
        profile_cls = "chaotic" if "Chaotic" in self._folder_profile else "mixed" if "Mixed" in self._folder_profile else ""
        self.query_one("#profile-badge", Static).update(f"📊 Profile: {self._folder_profile}")
        self.query_one("#profile-badge", Static).set_classes(profile_cls)

        # Drift indicator
        if self._drift_delta is not None:
            arrow = "↑" if self._drift_delta > 0.1 else "→" if self._drift_delta > 0.02 else "↓"
            lines.append(f"📈 Drift: {arrow} {self._drift_delta:.2f} vs last scan")

        lines.append("📂 Top Categories:")
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True)[:6]:
            bar_len = int((count / total_files) * 10)
            bar = "█" * bar_len + "░" * (10 - bar_len)
            lines.append(f"  {bar} {cat}: {count}")

        if self._anomaly_paths:
            lines.append(""); lines.append(f"⚠️ {len(self._anomaly_paths)} anomalies detected")

        if self.scan_result.errors:
            lines.append(""); lines.append(f"⚠️ {len(self.scan_result.errors)} errors (see log)")

        self.query_one("#stats-content", Static).update("\n".join(lines))

    def update_suggestions(self) -> None:
        if self.scan_result is None or not self.scan_result.files:
            self.query_one("#suggestions-content", Static).update("Run a scan to see smart suggestions.")
            return

        suggestions: list[str] = []
        files = self.scan_result.files

        risky = [f for f in files if f.category in ("executable", "config") and f.extension in (".exe", ".bat", ".cmd", ".msi", ".sh", ".bin", ".appimage")]
        if risky:
            suggestions.append(f"🛡️ [b]{len(risky)} risky files[/b] detected.")
            suggestions.append("   → Review in Details or use Tools → Sweeper.")

        categories = {f.category for f in files}
        if len(categories) >= 4 and len(files) > 20:
            suggestions.append(f"📁 [b]{len(files)} files[/b] across [b]{len(categories)} categories[/b].")
            suggestions.append("   → Tools → Smart Folder Mapping can organize this.")

        cutoff = datetime.now() - timedelta(days=90)
        old = [f for f in files if f.modified < cutoff]
        if old:
            suggestions.append(f"📦 [b]{len(old)} files[/b] older than 90 days ({format_size(sum(f.size_mb for f in old))}).")
            suggestions.append("   → Tools → Smart Archiving.")

        hashes: dict[str, int] = {}
        for f in files:
            if f.hash: hashes[f.hash] = hashes.get(f.hash, 0) + 1
        dupes = sum(1 for c in hashes.values() if c > 1)
        if dupes:
            suggestions.append(f"🔄 [b]{dupes} duplicate groups[/b] found.")
            suggestions.append("   → Tools → Duplicate Sweeper.")

        if self._anomaly_paths:
            suggestions.append(f"🧠 [b]{len(self._anomaly_paths)} anomalies[/b] detected by ML model.")
            suggestions.append("   → These files are unusual for this folder. Review them.")

        top_cleanup = sorted(self._cleanup_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        if top_cleanup and top_cleanup[0][1] > 50:
            suggestions.append(f"🧹 [b]Smart Cleanup:[/b] {len([s for s in top_cleanup if s[1] > 50])} high-score candidates.")
            suggestions.append("   → Quick Actions → Smart Cleanup.")

        self.query_one("#suggestions-content", Static).update(
            "\n".join(suggestions) if suggestions else "✅ Folder looks clean!"
        )

    def _preview_archive_old(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        cutoff = datetime.now() - timedelta(days=self.settings.archive_days)
        plans = []
        archive_root = Path(self.settings.archive_path)
        for f in self.scan_result.files:
            if f.modified < cutoff and not self.settings.is_ignored(f.path):
                plans.append({"action": "archive", "source": f.path, "dest": str(archive_root / f.category / f.name)})
        if plans:
            self.push_screen(DryRunScreen(plans, title="📦 Archive Old Files"), lambda c: self._execute_plans(plans, c))
        else:
            self.notify("No old files to archive.", severity="information")

    def _preview_smart_cleanup(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        scored = [(p, s) for p, s in self._cleanup_scores.items() if not self.settings.is_ignored(p)]
        scored.sort(key=lambda x: x[1], reverse=True)
        plans = [{"action": "delete", "source": path, "metadata": {"reason": "Smart Cleanup candidate"}} for path, _ in scored[:10]]
        if plans:
            self.push_screen(DryRunScreen(plans, title="🧹 Smart Cleanup Preview"), lambda c: self._execute_plans(plans, c))
        else:
            self.notify("No cleanup candidates found.", severity="information")

    def _quarantine_anomalies(self) -> None:
        if not self._anomaly_paths:
            self.notify("No anomalies to quarantine.", severity="information")
            return
        quarantine = Path(self.settings.quarantine_path)
        plans = []
        for path in self._anomaly_paths:
            plans.append({"action": "move", "source": path, "dest": str(quarantine / Path(path).name)})
        self.push_screen(DryRunScreen(plans, title="🛡️ Quarantine Anomalies"), lambda c: self._execute_plans(plans, c))

    def _handle_suggestion_click(self, btn_id: str) -> None:
        if btn_id == "suggest-archive":
            self._preview_archive_old()
        elif btn_id == "suggest-cleanup":
            self._preview_smart_cleanup()
        elif btn_id == "suggest-quarantine":
            self._quarantine_anomalies()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key is None:
            return
        path = str(event.row_key.value)
        if path in self.marked_for_deletion:
            self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
        else:
            self.marked_for_deletion = [*self.marked_for_deletion, path]

    # ── Single File Actions ──

    def open_selected(self) -> None:
        if self._highlighted_path:
            self._open_file(self._highlighted_path)

    def reveal_selected(self) -> None:
        if self._highlighted_path:
            self._reveal_file(self._highlighted_path)

    def rename_selected(self) -> None:
        if not self._highlighted_path:
            return
        current = Path(self._highlighted_path).name
        def on_rename(new_name: str | None) -> None:
            if new_name and new_name != current:
                src = Path(self._highlighted_path)
                dest = src.parent / new_name
                try:
                    shutil.move(str(src), str(dest))
                    self.history.add("rename", [str(src)], [str(dest)])
                    self.notify(f"Renamed to {new_name}", title="Done")
                    self.run_scan(use_ml=False)
                except Exception as exc:
                    self.notify(f"Rename failed: {exc}", severity="error")
        self.push_screen(RenameScreen(current), on_rename)

    def delete_selected(self) -> None:
        if not self._highlighted_path:
            return
        safe_mode = True
        total_size = 0.0
        if self.scan_result:
            for f in self.scan_result.files:
                if f.path == self._highlighted_path:
                    total_size = f.size_mb
                    break
        def handle_confirm(confirmed: bool | None) -> None:
            if confirmed:
                try:
                    from send2trash import send2trash
                    send2trash(self._highlighted_path)
                    self.history.add("delete", [self._highlighted_path])
                    self.notify("Deleted.", severity="information")
                except ImportError:
                    os.remove(self._highlighted_path)
                    self.notify("Deleted (permanent).", severity="warning")
                self.run_scan(use_ml=False)
        self.push_screen(ConfirmDeleteScreen(1, total_size, safe_mode), handle_confirm)

    def move_selected_to_category(self) -> None:
        if not self._highlighted_path or not self.scan_result:
            return
        file_info = next((f for f in self.scan_result.files if f.path == self._highlighted_path), None)
        if not file_info:
            return
        dest = self.config.target_path / file_info.category / file_info.name
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(self._highlighted_path, dest)
            self.history.add("move", [self._highlighted_path], [str(dest)])
            self.notify(f"Moved to {file_info.category}/", title="Done")
            self.run_scan(use_ml=False)
        except Exception as exc:
            self.notify(f"Move failed: {exc}", severity="error")

    def _open_file(self, path: str) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except Exception as exc:
            self.notify(f"Cannot open: {exc}", severity="error")

    def _reveal_file(self, path: str) -> None:
        try:
            p = Path(path)
            if sys.platform == "win32":
                subprocess.run(["explorer", "/select,", str(p.resolve())], check=False)
            elif sys.platform == "darwin":
                subprocess.run(["open", "-R", str(p)], check=False)
            else:
                subprocess.run(["xdg-open", str(p.parent)], check=False)
        except Exception as exc:
            self.notify(f"Cannot reveal: {exc}", severity="error")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="shelvr",
        description="The Intelligent File Butler — AI-powered file organizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Environment Variables:
  SHELVR_PATH         Target directory to scan (default: ~/Downloads)
  SHELVR_SAFE_MODE    Default safe mode (default: true)
  SHELVR_LOG_LEVEL    Logging level (default: INFO)
  SHELVR_HASHING      Enable file hashing (default: false)
        """,
    )
    parser.add_argument("--kaggle", action="store_true", help="Prefer Kaggle for model download")
    parser.add_argument("--path", type=Path, help="Directory to scan (overrides SHELVR_PATH)")
    parser.add_argument("--download-models", action="store_true", help="Download ML models and exit")
    parser.add_argument("--ml", action="store_true", help="Use ML categorization on startup")
    parser.add_argument("--version", action="version", version="%(prog)s 3.2.0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.from_env()
    if args.path:
        object.__setattr__(config, "target_path", args.path.expanduser())

    logger = setup_logging(config.log_level)
    logger.info("shelvr v3.0 starting...")
    logger.info("Target: %s", config.target_path)

    if args.download_models:
        logger.info("Downloading ML models...")
        downloader = ModelDownloader(
            base_url=config.github_release_url,
            models_dir=config.models_dir,
            logger=logger,
            kaggle_dataset=config.kaggle_dataset,
        )
        if downloader.ensure_models(prefer_kaggle=args.kaggle):
            logger.info("All models ready in %s", config.models_dir)
            return 0
        logger.error("Some models could not be downloaded")
        return 1

    app = ShelvrApp(config=config)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
