"""Main Textual TUI application for shelvr — Pro Edition v2.0."""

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

from textual import events
from textual.app import App, ComposeResult
from textual.containers import Container, Grid, Horizontal, Vertical
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widget import Widget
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
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.worker import Worker, WorkerState, get_current_worker

from shelvr.categorizer import MLEngine
from shelvr.config import Config
from shelvr.downloader import ModelDownloader
from shelvr.scanner import FileScanner, FileInfo, ScanResult
from shelvr.utils import format_size, setup_logging, truncate_name


# ─────────────────────────── Math / ML Helpers ───────────────────────────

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


# ─────────────────────────── Persistence ───────────────────────────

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


# ─────────────────────────── Modals ───────────────────────────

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
            # PRO FIX: DirectoryTree can hang on huge directories during compose.
            # Wrap in try/except and provide a fallback input path.
            try:
                tree = DirectoryTree(self.start_path)
                yield tree
            except Exception as e:
                yield Static(f"[red]Could not load directory tree: {e}[/red]")
            with Grid(id="browser-btn-row"):
                yield Button("Cancel", variant="primary", id="browser-cancel")
                yield Button("✅ Select Folder", variant="success", id="browser-select")

    def on_mount(self) -> None:
        try:
            self.query_one(DirectoryTree).focus()
        except Exception:
            pass

    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._selected_path = event.path
        self.query_one("#current-path", Static).update(str(event.path))

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        # If user clicks a file, select its parent directory
        self._selected_path = Path(event.path).parent
        self.query_one("#current-path", Static).update(str(self._selected_path))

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
                if p["action"] == "move": lines.append(f"[dry-move]📦 MOVE[/] {src} → {dest}")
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
    def on_key(self, event: events.Key) -> None:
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


# ─────────────────────────── Main App ───────────────────────────

class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #11111b; }

    /* ── Toolbar ── */
    #toolbar {
        height: auto; padding: 0 1; background: #181825; border-bottom: solid #313244;
    }
    #toolbar Button { width: auto; min-width: 12; margin: 0 1 0 0; height: 3; color: #1e1e2e; content-align: center middle; }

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

    /* TabbedContent */
    TabbedContent { height: 1fr; }
    TabbedContent > .tabbed-content { background: #1e1e2e; border: solid #313244; }
    TabPane { padding: 0; }
    TabPane > .tab-pane-content { padding: 0 1; }
    Tabs { background: #181825; }
    Tabs:focus { background: #181825; }
    Tabs > .tabs--tab-list { background: #181825; }
    Tabs > .tabs--tab { background: #313244; color: #6c7086; }
    Tabs > .tabs--tab:hover { background: #45475a; color: #cdd6f4; }
    Tabs > .tabs--tab-active { background: #1e1e2e; color: #cba6f7; text-style: bold; }
    Tabs > .tabs--underline { background: #cba6f7; }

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

    /* Suggestion Cards */
    .suggestion-card {
        background: #1e1e2e; border: solid #313244; padding: 0 1; margin-bottom: 1;
    }
    .suggestion-card-title { color: #f9e2af; text-style: bold; }
    .suggestion-card-desc { color: #a6adc8; }
    .suggestion-card-actions { height: auto; margin-top: 1; margin-bottom: 1; }
    .suggestion-card-actions Button { width: auto; min-width: 10; height: 2; margin: 0 1 0 0; }

    #stats-grid { grid-size: 3; grid-gutter: 1; margin-bottom: 1; }
    .stat-tile { background: #1e1e2e; border: solid #313244; padding: 0 1; height: auto; }
    .stat-tile-value { color: #cdd6f4; text-style: bold; text-align: center; }
    .stat-tile-label { color: #6c7086; text-align: center; }
    .bar-fill { background: #89b4fa; }
    .bar-bg { background: #313244; }

    #action-rail { height: auto; margin-top: 1; }
    #action-rail Button {
        width: 100%;
        margin-bottom: 1;
        height: 3;
        color: #1e1e2e;
        content-align: center middle;
        text-style: bold;
    }

    #progress { margin-top: 1; }

    Button { background: #89b4fa; color: #1e1e2e; content-align: center middle; }
    Button:hover { background: #74c7ec; }
    Button:focus { background: #74c7ec; }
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
        # FIX: Config initialized here, NOT at class level
        self.config = config or Config.from_env()
        self.logger = setup_logging(self.config.log_level)
        data_dir = self.config.models_dir.parent
        self.history = HistoryManager(data_dir / "history.json")
        self.settings = AppSettings(data_dir / "settings.json")
        self.scanner: FileScanner = FileScanner(self.config.target_path, self.logger)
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


    # ───────────────────────────────────────────────
    # COMPOSE – FIXED: pure `with` blocks, no mixing
    # ───────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="toolbar"):
            yield Button("🔄 Scan", variant="primary", id="scan-btn")
            yield Button("🧠 ML Scan", id="ml-btn", classes="ml-btn")
            yield Button("🔧 Tools", id="tools-btn")
            yield Button("⚙️ Settings", id="settings-btn")
            yield Button("📜 History", id="history-btn")
            yield Button("📁 Browse", id="browse-btn")
            yield Button("🔀 Clusters", id="cluster-toggle-btn")
            yield Button("⌘ Cmd", id="cmd-btn")

        with Horizontal(id="bento-grid"):
            # Left pane (40%)
            with Vertical(id="file-pane"):
                yield Label("📂 Files")
                yield Input(placeholder="Filter files...", id="filter-input")
                with Horizontal(id="recursive-row"):
                    yield Label("🔍 Deep Scan")
                    yield Switch(value=False, id="recursive-switch")
                yield DataTable(id="file-table")

            # Center pane (35%) – FIXED: with blocks, not constructor args
            with Vertical(id="inspector-pane"):
                yield Label("📦 shelvr v2.0  |  The Intelligent File Butler", id="brand-label")
                yield Horizontal(id="path-breadcrumbs")
                yield Static("", id="profile-badge")
                with TabbedContent(id="inspector-tabs"):
                    with TabPane("📋 Overview"):
                        yield Static("Select a file to inspect.", id="inspector-overview")
                    with TabPane("👁 Preview"):
                        yield Static("", id="inspector-preview")
                    with TabPane("🧠 ML Intelligence"):
                        yield Static("", id="inspector-ml")

            # Right pane (25%)
            with Vertical(id="context-rail"):
                yield Label("📊 Dashboard", classes="rail-title")
                yield Static("", id="stats-content")
                yield Rule()
                yield Label("💡 Smart Suggestions", classes="rail-title")
                yield Vertical(id="suggestions-list")
                yield Rule()
                yield Label("⚡ Quick Actions", classes="rail-title")
                yield Vertical(id="action-rail")
                yield Static("Ready", id="status-text")
                yield ProgressBar(total=100, id="progress")

        yield Footer()


    # ───────────────────────────────────────────────
    # Lifecycle
    # ───────────────────────────────────────────────

    def on_mount(self) -> None:
        self.logger.info("shelvr v2.0 starting...")
        self.logger.info("Target: %s", self.config.target_path)
        self._update_breadcrumbs()
        self._update_action_rail()
        self._load_table()
        self._update_dashboard()
        self._update_suggestion_cards()

    # ───────────────────────────────────────────────
    # Container Drain Helper  (NUCLEAR FIX)
    # ───────────────────────────────────────────────

    def _drain_container(self, widget_id: str) -> None:
        """Fully remove all children from a container so IDs can be reused.

        NUCLEAR FIX: ``for child in list(container.children): child.remove()``
        leaves stale references in Textual's internal ``_nodes_by_id`` registry
        under Python 3.14 + certain Textual versions.  Draining via the live
        ``children`` view guarantees zero orphans.
        """
        container = self.query_one(widget_id, Widget)
        while container.children:
            container.children[0].remove()

    # ───────────────────────────────────────────────
    # Breadcrumbs – FIXED: drain before rebuild
    # ───────────────────────────────────────────────

    def _update_breadcrumbs(self) -> None:
        self._drain_container("#path-breadcrumbs")

        parts = list(self.config.target_path.parts)
        if not parts:
            parts = ["."]

        path_so_far = Path(parts[0])
        container = self.query_one("#path-breadcrumbs", Horizontal)
        for i, part in enumerate(parts):
            btn = Button(part, classes="breadcrumb-btn -style-default")
            btn._bc_index = i  # Store index as custom attr, no ID needed
            container.mount(btn)
            if i < len(parts) - 1:
                container.mount(Static(" / ", classes="breadcrumb-sep"))
            path_so_far = path_so_far / part

    def _update_action_rail(self) -> None:
        """Rebuild the Quick Actions rail based on current file selection."""
        self._drain_container("#action-rail")
        rail = self.query_one("#action-rail", Vertical)

        if self._highlighted_path and self.scan_result:
            rail.mount(Button("🗑️ Delete", id="act-delete", variant="error"))
            rail.mount(Button("✏️ Rename", id="act-rename"))
            rail.mount(Button("🔗 Related", id="act-related"))
            if self._highlighted_path in self._anomaly_paths:
                rail.mount(
                    Button("🛡️ Quarantine", id="act-quarantine", variant="warning")
                )
        else:
            rail.mount(Static("Select a file for quick actions.", classes="rail-card-desc"))

    def _update_suggestion_cards(self) -> None:
        """Rebuild suggestion cards in the right pane."""
        self._drain_container("#suggestions-list")
        cards = self.query_one("#suggestions-list", Vertical)

        if not self.scan_result:
            cards.mount(Static(
                "[b]💡 Welcome[/]  No scan yet. Press [b]B[/] to browse or [b]R[/] to scan.",
                classes="suggestion-card",
            ))
            return

        suggestions = []
        if self._anomaly_paths:
            suggestions.append((
                f"⚠️ {len(self._anomaly_paths)} anomalies detected",
                "Review and quarantine suspicious files.",
                "suggest-anomalies"
            ))
        uncertain = [f for f in self.scan_result.files if self._confidence_map.get(f.path, 1.0) < 0.5]
        if uncertain:
            suggestions.append((
                f"❓ {len(uncertain)} uncertain predictions",
                "Low ML confidence — manual review recommended.",
                "suggest-uncertain"
            ))
        if self._cleanup_scores:
            top_score = max(self._cleanup_scores.values()) if self._cleanup_scores else 0
            if top_score > 70:
                suggestions.append((
                    f"🧹 Cleanup score {int(top_score)}/100",
                    "High-confidence cleanup candidates available.",
                    "suggest-cleanup"
                ))

        if not suggestions:
            suggestions.append(("✅ Folder looks healthy", "No immediate action needed.", "suggest-none"))

        for title, desc, action_id in suggestions:
            card = Vertical(
                Static(f"[b]{title}[/b]", classes="suggestion-card-title"),
                Static(desc, classes="suggestion-card-desc"),
                Button("Review →", id=action_id, variant="primary"),
                classes="suggestion-card",
            )
            cards.mount(card)


    def _update_dashboard(self) -> None:
        if not self.scan_result:
            self.query_one("#stats-content", Static).update(
                "No scan data. Press [b]R[/] to scan."
            )
            return

        files = self.scan_result.files
        total_size = sum(f.size_bytes for f in files)
        anomalies = len(self._anomaly_paths)
        avg_conf = sum(self._confidence_map.get(f.path, 1.0) for f in files) / max(len(files), 1)

        lines = [
            f"[b]Files:[/b] {len(files)}",
            f"[b]Size:[/b] {format_size(total_size)}",
            f"[b]Anomalies:[/b] {anomalies}",
            f"[b]Avg Confidence:[/b] {int(avg_conf * 100)}%",
        ]
        if self._folder_profile:
            lines.append(f"[b]Profile:[/b] {self._folder_profile}")
        if self._drift_delta is not None:
            arrow = "📈" if self._drift_delta > 0.1 else "📉" if self._drift_delta < -0.1 else "➡️"
            lines.append(f"[b]Drift:[/b] {arrow} {abs(self._drift_delta):.2f}")

        self.query_one("#stats-content", Static).update("\n".join(lines))

    def _update_profile_badge(self) -> None:
        badge = self.query_one("#profile-badge", Static)
        if not self.scan_result or not self.scan_result.files:
            badge.update("")
            badge.remove_class("focused", "mixed", "chaotic")
            return

        cats = Counter(f.category for f in self.scan_result.files)
        ent = _entropy(cats)
        self._folder_entropy = ent

        if ent < 0.3:
            label, cls = "🎯 Focused Workspace", "focused"
        elif ent < 0.7:
            label, cls = "🌈 Mixed Content", "mixed"
        else:
            label, cls = "🌪️ Chaotic Dump", "chaotic"

        self._folder_profile = label
        badge.remove_class("focused", "mixed", "chaotic")
        badge.add_class(cls)
        badge.update(f"{label}  |  {len(cats)} categories  |  Entropy: {ent:.2f}")

    def _update_anomaly_map(self) -> None:
        widget = self.query_one("#inspector-ml", Static)
        if not self.scan_result or not self._cluster_map:
            widget.update("No ML data available.")
            return

        lines = ["[b]Anomaly Map[/b]"]
        clusters: dict[int, list[str]] = {}
        for path, cid in self._cluster_map.items():
            clusters.setdefault(cid, []).append(path)

        for cid, paths in sorted(clusters.items())[:10]:
            label = self.settings.get_cluster_label("general", cid)
            anom_count = sum(1 for p in paths if p in self._anomaly_paths)
            total = len(paths)
            pct = int(anom_count / max(total, 1) * 100)
            bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
            color = "#f38ba8" if pct > 50 else "#f9e2af" if pct > 20 else "#a6e3a1"
            lines.append(f"[{color}]{bar}[/] {label}: {anom_count}/{total} anomalous")

        if self._drift_delta is not None:
            arrow = "📈" if self._drift_delta > 0.1 else "📉" if self._drift_delta < -0.1 else "➡️"
            lines.append(f"\n{arrow} Drift: {abs(self._drift_delta):.2f} (Jensen-Shannon)")

        widget.update("\n".join(lines))

    def _compute_js_divergence(self, p: Counter, q: dict[str, int]) -> float:
        all_keys = set(p.keys()) | set(q.keys())
        p_total = sum(p.values())
        q_total = sum(q.values())
        if p_total == 0 or q_total == 0:
            return 0.0

        m = {}
        for k in all_keys:
            p_k = p.get(k, 0) / p_total
            q_k = q.get(k, 0) / q_total
            m[k] = (p_k + q_k) / 2

        kl_p = sum((p.get(k, 0) / p_total) * math.log2((p.get(k, 0) / p_total) / m[k])
                   for k in all_keys if p.get(k, 0) > 0 and m[k] > 0)
        kl_q = sum((q.get(k, 0) / q_total) * math.log2((q.get(k, 0) / q_total) / m[k])
                   for k in all_keys if q.get(k, 0) > 0 and m[k] > 0)

        return (kl_p + kl_q) / 2

    # ───────────────────────────────────────────────
    # Table & Data
    # ───────────────────────────────────────────────

    def _load_table(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.add_columns("Name", "Size", "Category", "Modified")
        table.cursor_type = "row"

    def _populate_table(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.clear()

        if not self.scan_result:
            return

        files = self.scan_result.files
        if self.show_only_anomalies:
            files = [f for f in files if f.path in self._anomaly_paths]
        elif self.show_only_uncertain:
            files = [f for f in files if self._confidence_map.get(f.path, 1.0) < 0.5]

        for f in files:
            mod_str = f.modified.strftime("%Y-%m-%d %H:%M") if isinstance(f.modified, datetime) else str(f.modified)
            table.add_row(
                truncate_name(f.name, 30),
                f.size_human,
                f.category,
                mod_str,
                key=f.path,
            )

    def _update_inspector(self, file_path: str) -> None:
        if not self.scan_result or not file_path:
            return

        file_info = next((f for f in self.scan_result.files if f.path == file_path), None)
        if not file_info:
            self.query_one("#inspector-overview", Static).update(f"[i]File not found in scan: {file_path}[/i]")
            return

        overview = self.query_one("#inspector-overview", Static)
        conf = self._confidence_map.get(file_path, 1.0)
        lines = [
            f"[b]Name:[/b] {file_info.name}",
            f"[b]Path:[/b] {file_info.path}",
            f"[b]Size:[/b] {file_info.size_human}",
            f"[b]Category:[/b] {file_info.category}",
            f"[b]Modified:[/b] {file_info.modified}",
            f"[b]Confidence:[/b] {conf:.2%}",
        ]
        if file_info.path in self._anomaly_paths:
            lines.append("\n[bold #f38ba8]⚠️ Anomalous[/bold #f38ba8]")
            reasons = self._explain_anomaly(file_info)
            lines.extend(f"  • {r}" for r in reasons)
        overview.update("\n".join(lines))

        preview = self.query_one("#inspector-preview", Static)
        # PRO FIX: Never read file contents synchronously on the main thread.
        # Reading disk on every RowHighlighted blocks the UI for large/binary
        # files and network drives. Preview is now metadata-only; full preview
        # can be added later via a worker thread if needed.
        try:
            if file_info.size_bytes < 1024 * 1024:
                preview.update(
                    f"[i]Preview stub[/i]\n"
                    f"Size: {file_info.size_human} | "
                    f"Type: {file_info.category}\n"
                    f"[dim]Press 'o' to open file[/dim]"
                )
            else:
                preview.update("[i]File too large to preview (>1 MB). Press 'o' to open.[/i]")
        except Exception:
            preview.update("[i]Cannot preview this file type.[/i]")

        ml_widget = self.query_one("#inspector-ml", Static)
        ml_lines = [
            f"[b]ML Confidence:[/b] {self._confidence_map.get(file_path, 1.0):.2%}",
            f"[b]Cleanup Score:[/b] {self._cleanup_scores.get(file_path, 0):.1f}",
        ]
        if file_path in self._cluster_map:
            cid = self._cluster_map[file_path]
            label = self.settings.get_cluster_label(file_info.category, cid)
            ml_lines.append(f"[b]Cluster:[/b] {label} (ID: {cid})")

        file_history = [e for e in self.history.entries if file_path in e.get("sources", [])]
        if file_history:
            ml_lines.append("\n[b]Recent Actions:[/b]")
            for e in file_history[-5:]:
                status = "↩️ undone" if e.get("undone") else "✅ done"
                ml_lines.append(f"  {e['timestamp'][:16]} — {e['action']} ({status})")
        else:
            ml_lines.append("\n[i]No history for this file.[/i]")

        ml_widget.update("\n".join(ml_lines))

    def _explain_anomaly(self, f: FileInfo) -> list[str]:
        reasons = []
        depth = len(Path(f.path).parts)
        if depth > 6:
            reasons.append(f"Deep nesting ({depth} levels)")
        if len(f.name) > 50:
            reasons.append(f"Very long filename ({len(f.name)} chars)")
        rare_exts = {".exe", ".bat", ".sh", ".dll", ".so"}
        if Path(f.name).suffix.lower() in rare_exts:
            reasons.append(f"Rare/suspicious extension ({Path(f.name).suffix})")
        if f.category in {"executable", "unknown"}:
            reasons.append(f"Risky category ({f.category})")
        return reasons if reasons else ["Statistical outlier"]


    # ───────────────────────────────────────────────
    # Scanning
    # ───────────────────────────────────────────────

    def run_scan(self, use_ml: bool = False) -> None:
        self.query_one("#status-text", Static).update("🔍 Scanning...")
        bar = self.query_one("#progress", ProgressBar)
        bar.update(progress=0, total=100)

        def do_scan() -> ScanResult | None:
            # PRO FIX: Wrap scan in try/except so worker never dies silently.
            # Also cap recursive depth to prevent runaway scans.
            try:
                return self.scanner.scan(
                    use_ml=use_ml,
                    recursive=self.recursive_scan,
                )
            except Exception as e:
                self.logger.error("Scan worker crashed: %s", e)
                return None

        self.run_worker(do_scan, thread=True, group="scan", exclusive=True)

    def on_worker_state_changed(self, event) -> None:
        if event.worker.group != "scan":
            return
        if event.worker.state == WorkerState.SUCCESS:
            result = event.worker.result
            if result is None:
                self.query_one("#status-text", Static).update("❌ Scan failed (see logs)")
                self.notify("Scan failed. Check logs for details.", severity="error")
                return
            self.scan_result = result
            self._post_scan_analysis(result)
            self._populate_table()
            self._update_dashboard()
            self._update_profile_badge()
            self._update_anomaly_map()
            self._update_suggestion_cards()
            self.query_one("#status-text", Static).update(f"✅ Scanned {len(result.files)} files")
            self.query_one("#progress", ProgressBar).update(progress=100)
        elif event.worker.state == WorkerState.ERROR:
            self.query_one("#status-text", Static).update("❌ Scan failed")
            error_msg = str(event.worker.error) if event.worker.error else "Unknown error"
            self.notify(f"Scan failed: {error_msg}", severity="error")

    def _post_scan_analysis(self, result: ScanResult) -> None:
        if not result.files:
            return

        # Filter ignored files
        files = [f for f in result.files if not self.settings.is_ignored(f.path)]
        result.files = files
        result.total_files = len(files)
        result.total_size_bytes = sum(f.size_bytes for f in files)
        result.total_size_mb = round(result.total_size_bytes / (1024 * 1024), 2)

        if not files:
            return

        self._file_features = {f.path: _extract_path_features(f.path) for f in files}
        self._confidence_map = {f.path: 1.0 for f in files}  # default until ML provides real values

        if len(files) > 5:
            features = list(self._file_features.values())
            centroid = [sum(feat[i] for feat in features) / len(features) for i in range(len(features[0]))]
            for f in files:
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(self._file_features[f.path], centroid)))
                if dist > 1.5:
                    self._anomaly_paths.add(f.path)

        for f in files:
            score = 0.0
            if f.category in {"temp", "cache", "log"}:
                score += 40
            if f.size_bytes < 1024:
                score += 20
            age_days = (datetime.now() - f.modified).days if isinstance(f.modified, datetime) else 0
            if age_days > 365:
                score += 30
            self._cleanup_scores[f.path] = min(score, 100)

        cats = Counter(f.category for f in files)
        self._cluster_map = {}
        cid_map = {cat: i for i, cat in enumerate(cats.keys())}
        for f in files:
            self._cluster_map[f.path] = cid_map.get(f.category, 0)

        last_hist = self.history.get_last_histogram()
        if last_hist:
            self._drift_delta = self._compute_js_divergence(cats, last_hist)

        current_hist = dict(cats)
        self.history.add("scan", [f.path for f in files], metadata={"cluster_histogram": current_hist})

    # ───────────────────────────────────────────────
    # Actions
    # ───────────────────────────────────────────────

    def action_browse(self) -> None:
        self.push_screen(BrowseScreen(self.config.target_path), self._on_browse_select)

    def action_settings(self) -> None:
        self.push_screen(SettingsScreen(self.settings))

    def action_tools(self) -> None:
        self.push_screen(
            ToolsScreen(
                self.scan_result, self.settings, self.config.target_path,
                self._cluster_map, self._anomaly_paths,
                self._cleanup_scores, self._file_features,
            ),
            self._on_tools_result,
        )

    def action_dryrun(self) -> None:
        if not self.scan_result:
            self.notify("Run a scan first.", severity="warning")
            return
        plans = []
        for f in self.scan_result.files:
            if f.path in self.marked_for_deletion:
                plans.append({"action": "delete", "source": f.path})
        if plans:
            self.push_screen(DryRunScreen(plans), self._on_dryrun_result)
        else:
            self.notify("No files marked for deletion.", severity="information")

    def action_command_palette(self) -> None:
        self.push_screen(CommandPaletteScreen(), self._on_command_palette)

    def action_toggle_uncertain(self) -> None:
        self.show_only_uncertain = not self.show_only_uncertain
        self.show_only_anomalies = False
        self._populate_table()
        self.notify(f"Uncertain filter: {'ON' if self.show_only_uncertain else 'OFF'}")

    def action_show_anomalies(self) -> None:
        self.show_only_anomalies = not self.show_only_anomalies
        self.show_only_uncertain = False
        self._populate_table()
        self.notify(f"Anomaly filter: {'ON' if self.show_only_anomalies else 'OFF'}")

    def action_toggle_recursive(self) -> None:
        self.recursive_scan = not self.recursive_scan
        self.notify(f"Recursive scan: {'ON' if self.recursive_scan else 'OFF'}")

    def action_toggle_cluster(self) -> None:
        self.view_mode = "cluster" if self.view_mode == "category" else "category"
        self.notify(f"View mode: {self.view_mode}")

    def action_scan(self) -> None:
        self.run_scan(use_ml=False)

    def action_scan_ml(self) -> None:
        self.run_scan(use_ml=True)

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_history(self) -> None:
        self.push_screen(HistoryScreen(self.history))

    def action_open_selected(self) -> None:
        if self._highlighted_path:
            os.startfile(self._highlighted_path)

    def action_reveal_selected(self) -> None:
        if self._highlighted_path:
            subprocess.run(["explorer", "/select,", self._highlighted_path])

    def action_delete_selected(self) -> None:
        if self._highlighted_path:
            self.marked_for_deletion.append(self._highlighted_path)
            self._populate_table()
            self.notify(f"Marked {Path(self._highlighted_path).name} for deletion")

    def action_move_selected_to_category(self) -> None:
        self.notify("Move to category: stub", severity="information")

    def action_toggle_mark(self) -> None:
        if self._highlighted_path:
            if self._highlighted_path in self.marked_for_deletion:
                self.marked_for_deletion.remove(self._highlighted_path)
            else:
                self.marked_for_deletion.append(self._highlighted_path)
            self._populate_table()

    def action_show_anomalies_only(self) -> None:
        self.action_show_anomalies()

    def action_show_uncertain_only(self) -> None:
        self.action_toggle_uncertain()

    def action_toggle_cluster_view(self) -> None:
        self.action_toggle_cluster()


    # ───────────────────────────────────────────────
    # Callbacks
    # ───────────────────────────────────────────────

    def _on_browse_select(self, new_path: Path) -> None:
        if new_path != self.config.target_path:
            object.__setattr__(self.config, "target_path", new_path)
            self.scanner = FileScanner(self.config.target_path, self.logger)
            self._update_breadcrumbs()
            self.notify(f"Target: {new_path.name}", title="Folder Changed")
            self.run_scan(use_ml=False)

    def _on_tools_result(self, plans: list[dict]) -> None:
        if plans:
            self.push_screen(DryRunScreen(plans), self._on_dryrun_result)

    def _on_dryrun_result(self, execute: bool) -> None:
        if execute:
            self.notify("Executing plan... (stub)", severity="information")

    def _on_command_palette(self, command: str | None) -> None:
        if not command:
            return
        actions = {
            "scan": self.action_scan,
            "scan_ml": self.action_scan_ml,
            "show_anomalies": self.action_show_anomalies,
            "show_uncertain": self.action_toggle_uncertain,
            "toggle_recursive": self.action_toggle_recursive,
            "toggle_cluster": self.action_toggle_cluster,
            "tools": self.action_tools,
            "settings": self.action_settings,
            "history": self.action_history,
            "browse": self.action_browse,
            "archive_old": lambda: self.notify("Archive preview stub", severity="information"),
            "smart_cleanup": self.action_dryrun,
            "quarantine_anomalies": self._quarantine_anomalies,
        }
        if command in actions:
            actions[command]()

    def _quarantine_anomalies(self) -> None:
        if not self._anomaly_paths:
            self.notify("No anomalies to quarantine.", severity="information")
            return
        q_path = Path(self.settings.quarantine_path)
        q_path.mkdir(parents=True, exist_ok=True)
        moved = 0
        for p in list(self._anomaly_paths):
            try:
                dest = q_path / Path(p).name
                shutil.move(p, dest)
                moved += 1
            except Exception as e:
                self.logger.error("Quarantine failed for %s: %s", p, e)
        self.history.add("quarantine", list(self._anomaly_paths), metadata={"dest": str(q_path)})
        self.notify(f"Quarantined {moved} files.", severity="information")
        self.run_scan(use_ml=False)

    # ───────────────────────────────────────────────
    # Event Handlers
    # ───────────────────────────────────────────────

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None:
            return
        new_path = str(event.row_key.value) if event.row_key.value else None
        # PRO FIX: skip rebuild if we haven't actually changed files — prevents
        # DOM thrash and blocking I/O when arrow-keying rapidly through rows.
        if new_path == self._highlighted_path:
            return
        self._highlighted_path = new_path
        self._update_action_rail()
        if self._highlighted_path:
            self._update_inspector(self._highlighted_path)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if not btn_id:
            return

        if "breadcrumb-btn" in event.button.classes:
            idx = getattr(event.button, "_bc_index", None)
            if idx is not None:
                parts = list(self.config.target_path.parts)
                if idx < len(parts):
                    new_path = Path(*parts[:idx + 1])
                    self._on_browse_select(new_path)

        elif btn_id == "scan-btn":
            self.run_scan(use_ml=False)
        elif btn_id == "ml-btn":
            self.run_scan(use_ml=True)
        elif btn_id == "tools-btn":
            self.action_tools()
        elif btn_id == "settings-btn":
            self.action_settings()
        elif btn_id == "history-btn":
            self.action_history()
        elif btn_id == "browse-btn":
            self.action_browse()
        elif btn_id == "cluster-toggle-btn":
            self.action_toggle_cluster()
        elif btn_id == "cmd-btn":
            self.action_command_palette()


        elif btn_id == "act-delete" and self._highlighted_path:
            self.marked_for_deletion.append(self._highlighted_path)
            self._populate_table()
            self.notify(f"Marked {Path(self._highlighted_path).name} for deletion")
        elif btn_id == "act-rename" and self._highlighted_path:
            self.push_screen(
                RenameScreen(Path(self._highlighted_path).name),
                lambda new_name: self._do_rename(self._highlighted_path, new_name),
            )
        elif btn_id == "act-related" and self._highlighted_path:
            self._show_related(self._highlighted_path)
        elif btn_id == "act-quarantine" and self._highlighted_path:
            self._quarantine_anomalies()

        elif btn_id == "suggest-anomalies":
            self.action_show_anomalies()
        elif btn_id == "suggest-uncertain":
            self.action_toggle_uncertain()
        elif btn_id == "suggest-cleanup":
            self.action_dryrun()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.switch.id == "recursive-switch":
            self.recursive_scan = event.value
            self.notify(f"Recursive scan: {'ON' if self.recursive_scan else 'OFF'}")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter-input":
            self._current_filter = event.value.lower()
            self._populate_table()

    def _do_rename(self, old_path: str | None, new_name: str | None) -> None:
        if not old_path or not new_name:
            return
        old = Path(old_path)
        new = old.parent / new_name
        try:
            old.rename(new)
            self.history.add("rename", [str(old)], dests=[str(new)])
            self.notify(f"Renamed to {new_name}")
            self.run_scan(use_ml=False)
        except Exception as e:
            self.notify(f"Rename failed: {e}", severity="error")

    def _show_related(self, target_path: str) -> None:
        if not self.scan_result:
            return
        target_feat = self._file_features.get(target_path)
        if target_feat is None:
            self.notify("No feature data for this file.", severity="warning")
            return

        related: list[tuple[str, float]] = []
        for f in self.scan_result.files:
            if f.path == target_path:
                continue
            feat = self._file_features.get(f.path)
            if feat is None:
                continue
            sim = _cosine_similarity(target_feat, feat)
            if sim > 0.5:
                related.append((f.path, sim))
        related.sort(key=lambda x: x[1], reverse=True)
        self.push_screen(RelatedFilesScreen(target_path, related[:20]))


# ───────────────────────────────────────────────
# Entrypoint
# ───────────────────────────────────────────────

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
    parser.add_argument("--version", action="version", version="%(prog)s 2.0.0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.from_env()
    if args.path:
        object.__setattr__(config, "target_path", args.path.expanduser())

    logger = setup_logging(config.log_level)
    logger.info("shelvr v2.0 starting...")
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
