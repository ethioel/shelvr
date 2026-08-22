"""Main Textual TUI application for shelvr — v2.0."""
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
import threading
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
    TabbedContent,
    TabPane,
    TextArea,
)
from rich.syntax import Syntax
from textual.worker import Worker, get_current_worker

from shelvr.categorizer import MLEngine
from shelvr.config import Config
from shelvr.downloader import ModelDownloader
from shelvr.scanner import FileScanner, FileInfo, ScanResult
from shelvr.utils import format_size, setup_logging, truncate_name


# ────────────────────────────────
# Category presentation
# ────────────────────────────────

CATEGORY_EMOJIS = {
    "image": "📸",
    "document": "📄",
    "video": "🎬",
    "audio": "🎵",
    "archive": "📦",
    "executable": "⚙️",
    "code": "💻",
    "spreadsheet": "📊",
    "presentation": "📽️",
    "font": "🔤",
    "config": "🛠️",
    "database": "🗄️",
    "3d": "🧊",
    "design": "🎨",
    "unknown": "❓",
}


def format_category(category: str) -> str:
    cat = (category or "unknown").lower()
    emoji = CATEGORY_EMOJIS.get(cat, "📁")
    return f"{emoji} {cat.capitalize()}"


# ────────────────────────────────
# Math / ML helpers
# ────────────────────────────────

def _entropy(counter: Counter) -> float:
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
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_path_features(path: str) -> list[float]:
    p = Path(path)
    name = p.name
    stem = p.stem
    ext = p.suffix.lower()

    return [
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


def _time_period_label(dt: datetime) -> str:
    today = datetime.now().date()
    entry_date = dt.date()

    if entry_date == today:
        return "Today"
    if entry_date == today - timedelta(days=1):
        return "Yesterday"
    if entry_date >= today - timedelta(days=7):
        return "Last Week"
    if entry_date >= today - timedelta(days=30):
        return "Last Month"
    return "Older"


def _time_period_order(label: str) -> int:
    return {
        "Today": 0,
        "Yesterday": 1,
        "Last Week": 2,
        "Last Month": 3,
        "Older": 4,
    }.get(label, 5)


# ────────────────────────────────
# Persistence
# ────────────────────────────────

class HistoryManager:
    def __init__(self, history_file: Path) -> None:
        self.history_file = history_file
        self.entries: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if self.history_file.exists():
            try:
                return json.loads(self.history_file.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def save(self) -> None:
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        self.history_file.write_text(
            json.dumps(self.entries, indent=2, default=str),
            encoding="utf-8",
        )

    def add(
        self,
        action: str,
        sources: list[str],
        dests: list[str] | None = None,
        metadata: dict | None = None,
    ) -> str:
        entry_id = str(uuid.uuid4())[:8]
        self.entries.append(
            {
                "id": entry_id,
                "timestamp": datetime.now().isoformat(),
                "action": action,
                "sources": sources,
                "dests": dests or [],
                "metadata": metadata or {},
                "undone": False,
            }
        )
        self.save()
        return entry_id

    def get_undoable(self) -> list[dict]:
        return [e for e in reversed(self.entries) if not e.get("undone")]

    def get_all(self) -> list[dict]:
        return list(reversed(self.entries))

    def mark_undone(self, entry_id: str) -> None:
        for e in self.entries:
            if e["id"] == entry_id:
                e["undone"] = True
        self.save()

    def clear_all(self) -> None:
        self.entries = []
        self.save()

    def perform_undo(self, entry: dict) -> tuple[bool, str]:
        action = entry.get("action", "")
        sources = entry.get("sources", [])
        dests = entry.get("dests", [])
        metadata = entry.get("metadata", {})

        if action == "scan":
            return True, "Scan entries don't need undo."

        if metadata.get("permanent"):
            return False, "Permanent deletions cannot be undone."

        if action in ("move", "archive", "rename"):
            if not sources or not dests:
                return False, "Missing source/destination info."

            results = []
            for src, dst in zip(sources, dests):
                current_path = Path(dst)
                original_path = Path(src)

                if not current_path.exists():
                    results.append(f"⚠️ {current_path.name} not found")
                    continue

                try:
                    original_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(current_path), str(original_path))
                    results.append(f"✅ {current_path.name} → {original_path.name}")
                except Exception as exc:
                    results.append(f"❌ {current_path.name}: {exc}")

            return True, "\n".join(results)

        if action == "delete":
            quarantine_file = metadata.get("quarantine_file", "")
            quarantine_dir = metadata.get("quarantine", "")

            results = []
            for src in sources:
                original_path = Path(src)

                if quarantine_file:
                    quarantine_path = Path(quarantine_file)
                elif quarantine_dir:
                    quarantine_path = Path(quarantine_dir) / original_path.name
                else:
                    return False, "No quarantine path recorded."

                if not quarantine_path.exists():
                    results.append(f"⚠️ {original_path.name} not in quarantine")
                    continue

                try:
                    original_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(quarantine_path), str(original_path))
                    results.append(f"✅ {original_path.name} restored")
                except Exception as exc:
                    results.append(f"❌ {original_path.name}: {exc}")

            return True, "\n".join(results)

        return False, f"Cannot undo action: {action}"

    def to_report(self) -> str:
        lines = ["timestamp,action,source,dest,status"]

        for e in self.entries:
            status = "undone" if e.get("undone") else "completed"
            sources = e.get("sources", [])
            dests = e.get("dests", []) or [""] * len(sources)

            for s, d in zip(sources, dests):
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
        self.quarantine_path: str = data.get(
            "quarantine_path",
            str(Path.home() / "shelvr_quarantine"),
        )
        self.archive_path: str = data.get(
            "archive_path",
            str(Path.home() / "shelvr_archive"),
        )
        self.archive_days: int = int(data.get("archive_days", 90))
        self.cluster_labels: dict[str, str] = data.get("cluster_labels", {})

    def _load(self) -> dict:
        if self.settings_file.exists():
            try:
                return json.loads(self.settings_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save(self) -> None:
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        self.settings_file.write_text(
            json.dumps(
                {
                    "ignore_patterns": self.ignore_patterns,
                    "custom_rules": self.custom_rules,
                    "quarantine_path": self.quarantine_path,
                    "archive_path": self.archive_path,
                    "archive_days": self.archive_days,
                    "cluster_labels": self.cluster_labels,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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
# Shared modal CSS
# ────────────────────────────────

_MODAL_BASE_CSS = """
.modal-dialog {
    border: thick #313244;
    background: #1e1e2e;
    padding: 0;
    overflow-y: auto;
}
.modal-header {
    height: 3;
    background: #313244;
    padding: 0 1;
}
.modal-title {
    width: 1fr;
    content-align: left middle;
    color: #cdd6f4;
    text-style: bold;
}
.modal-close {
    width: 3;
    min-width: 3;
    max-width: 3;
    height: 3;
    padding: 0;
    margin: 0;
    border: none;
    background: #f38ba8;
    color: #1e1e2e;
    text-style: bold;
}
.modal-close:hover {
    background: #eba0ac;
    border: none;
}
.modal-body {
    padding: 1;
}
.modal-actions {
    height: auto;
    margin-top: 1;
    grid-size: 1;
    grid-gutter: 0;
}
.modal-actions Button {
    width: 100%;
}
"""


# ────────────────────────────────
# Modals
# ────────────────────────────────

class ConfirmDeleteScreen(ModalScreen[bool]):
    CSS = _MODAL_BASE_CSS + """
    ConfirmDeleteScreen { align: center middle; }
    .modal-dialog { width: 66; height: 12; }
    .question {
        height: 1fr;
        width: 1fr;
        content-align: center middle;
        margin-bottom: 1;
    }
    """

    def __init__(self, count: int, total_size: float, safe_mode: bool) -> None:
        super().__init__()
        self.count = count
        self.total_size = total_size
        self.safe_mode = safe_mode

    def compose(self) -> ComposeResult:
        mode = "Safe Quarantine" if self.safe_mode else "PERMANENT"

        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("Confirm Delete", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Static(
                    f"Delete {self.count} file(s) ({format_size(self.total_size)})?\nMode: {mode}",
                    classes="question",
                )
                with Grid(classes="modal-actions"):
                    yield Button("🗑️ Delete", variant="error", classes="confirm-delete")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(False)
        elif "confirm-delete" in event.button.classes:
            self.dismiss(True)


class ConfirmClearHistoryScreen(ModalScreen[bool]):
    CSS = _MODAL_BASE_CSS + """
    ConfirmClearHistoryScreen { align: center middle; }
    .modal-dialog { width: 62; height: 11; }
    .question {
        height: 1fr;
        content-align: center middle;
        margin-bottom: 1;
    }
    """

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("Clear History", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Static(
                    "Are you sure you want to clear ALL history?\nThis cannot be undone.",
                    classes="question",
                )
                with Grid(classes="modal-actions"):
                    yield Button("🗑️ Clear All", variant="error", classes="confirm-clear")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(False)
        elif "confirm-clear" in event.button.classes:
            self.dismiss(True)


class BrowseScreen(ModalScreen[Path]):
    CSS = _MODAL_BASE_CSS + """
    BrowseScreen { align: center middle; }
    .modal-dialog { width: 82; height: 40; }
    .current-path { margin-bottom: 1; }
    DirectoryTree {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        margin-bottom: 1;
    }
    """

    def __init__(self, start_path: Path) -> None:
        super().__init__()

        start_path = start_path.expanduser()
        if start_path.is_file():
            start_path = start_path.parent
        if not start_path.exists() or not start_path.is_dir():
            start_path = Path.home()

        self.start_path = start_path.resolve()
        self._selected_path = self.start_path

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("📂 Select Folder to Scan", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Input(
                    value=str(self.start_path),
                    placeholder="Enter folder path...",
                    classes="current-path",
                )
                yield DirectoryTree(self.start_path)

                with Grid(classes="modal-actions"):
                    yield Button(
                        "✅ Select Folder",
                        variant="success",
                        classes="confirm-browse",
                    )

    def on_mount(self) -> None:
        try:
            self.query_one(DirectoryTree).focus()
        except Exception:
            pass

    def on_directory_tree_directory_selected(
        self,
        event: DirectoryTree.DirectorySelected,
    ) -> None:
        self._selected_path = event.path
        try:
            self.query_one(".current-path", Input).value = str(event.path)
        except Exception:
            pass

    def on_input_submitted(self, event: Input.Submitted) -> None:
        candidate = Path(event.value).expanduser()
        if candidate.exists() and candidate.is_dir():
            self._selected_path = candidate.resolve()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(self.start_path)
            return

        if "confirm-browse" in event.button.classes:
            try:
                candidate = Path(self.query_one(".current-path", Input).value).expanduser()
            except Exception:
                candidate = self._selected_path

            if candidate.exists() and candidate.is_dir():
                self.dismiss(candidate.resolve())
            else:
                self.dismiss(self._selected_path)


class DryRunScreen(ModalScreen[bool]):
    CSS = _MODAL_BASE_CSS + """
    DryRunScreen { align: center middle; }
    .modal-dialog { width: 94; height: 42; }
    .dry-list {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        padding: 0 1;
        overflow-y: auto;
        margin-bottom: 1;
    }
    .dry-move { color: #89b4fa; }
    .dry-delete { color: #f38ba8; }
    .dry-archive { color: #f9e2af; }
    """

    def __init__(self, plans: list[dict], title: str = "Dry Run Preview") -> None:
        super().__init__()
        self.plans = plans
        self.title = title

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static(self.title, classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                lines = []

                for p in self.plans[:100]:
                    src = Path(p.get("source", "")).name
                    dest_path = Path(p.get("dest", ""))
                    dest_dir = p.get("dest_dir") or dest_path.parent.name or str(dest_path.parent)
                    exists = " ✅" if p.get("dest_exists") else ""

                    if p.get("action") == "move":
                        lines.append(f"[dry-move]📁 MOVE[/] {src} → 📂 {dest_dir}/{exists}")
                    elif p.get("action") == "delete":
                        lines.append(f"[dry-delete]🗑️ DELETE[/] {src}")
                    elif p.get("action") == "archive":
                        lines.append(f"[dry-archive]📦 ARCHIVE[/] {src} → 📂 {dest_dir}/{exists}")

                if len(self.plans) > 100:
                    lines.append(f"\n... and {len(self.plans) - 100} more")

                yield Static(
                    "\n".join(lines) if lines else "No actions planned.",
                    classes="dry-list",
                )

                with Grid(classes="modal-actions"):
                    yield Button("✅ Execute", variant="success", classes="confirm-dry-run")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(False)
        elif "confirm-dry-run" in event.button.classes:
            self.dismiss(True)


class RenameScreen(ModalScreen[str | None]):
    CSS = _MODAL_BASE_CSS + """
    RenameScreen { align: center middle; }
    .modal-dialog { width: 66; height: 12; }
    .rename-input { margin-bottom: 1; }
    """

    def __init__(self, current_name: str) -> None:
        super().__init__()
        self.current_name = current_name

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("✏️ Rename File", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Input(value=self.current_name, classes="rename-input")
                with Grid(classes="modal-actions"):
                    yield Button("Rename", variant="success", classes="confirm-rename")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(None)
        elif "confirm-rename" in event.button.classes:
            self.dismiss(self.query_one(".rename-input", Input).value)


class RelatedFilesScreen(ModalScreen[None]):
    CSS = _MODAL_BASE_CSS + """
    RelatedFilesScreen { align: center middle; }
    .modal-dialog { width: 86; height: 42; }
    .rel-list {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        padding: 0 1;
        overflow-y: auto;
    }
    .rel-high { color: #a6e3a1; }
    .rel-mid { color: #f9e2af; }
    .rel-low { color: #fab387; }
    """

    def __init__(self, target_path: str, related: list[tuple[str, float]]) -> None:
        super().__init__()
        self.target_path = target_path
        self.related = related

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static(
                    f"🔍 Related to: {Path(self.target_path).name}",
                    classes="modal-title",
                )
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                lines = []

                for path, sim in self.related[:20]:
                    pct = int(sim * 100)
                    cls = "rel-high" if pct >= 80 else "rel-mid" if pct >= 50 else "rel-low"
                    bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
                    lines.append(f"[{cls}]{bar} {pct}%  {Path(path).name}[/]")

                yield Static(
                    "\n".join(lines) if lines else "No related files found.",
                    classes="rel-list",
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None)


class CommandPaletteScreen(ModalScreen[str | None]):
    CSS = _MODAL_BASE_CSS + """
    CommandPaletteScreen { align: center middle; }
    .modal-dialog { width: 78; height: 32; }
    .cp-input { margin-bottom: 1; }
    .cp-list {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        padding: 0 1;
        overflow-y: auto;
    }
    """

    COMMANDS = [
        ("scan", "🔄 Standard Scan", "Run a standard file scan"),
        ("scan_ml", "🧠 ML Scan", "Run ML-powered categorization scan"),
        ("cancel_scan", "⏹️ Cancel Scan", "Stop the current scan"),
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
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("⌘ Command Palette", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Input(placeholder="Type a command...", classes="cp-input")
                yield Static(
                    "\n".join(f"  {icon}  {name}" for _, icon, name in self.COMMANDS),
                    classes="cp-list",
                )

    def on_mount(self) -> None:
        self.query_one(".cp-input", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        q = event.value.lower()
        filtered = [
            (cmd, icon, name)
            for cmd, icon, name in self.COMMANDS
            if q in name.lower() or q in cmd.lower()
        ]

        self.query_one(".cp-list", Static).update(
            "\n".join(f"  {icon}  {name}" for _, icon, name in filtered)
            if filtered
            else "  No matches."
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        q = event.value.lower().strip().replace(" ", "_")

        for cmd, _, _ in self.COMMANDS:
            if q == cmd or q in cmd:
                self.dismiss(cmd)
                return

        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None)

    def on_key(self, event) -> None:
        if event.key == "escape":
            self.dismiss(None)


class ToolsScreen(ModalScreen[list[dict]]):
    CSS = _MODAL_BASE_CSS + """
    ToolsScreen { align: center middle; }
    .modal-dialog { width: 88; height: 46; overflow-y: auto; }
    Collapsible { margin-bottom: 1; }
    Collapsible > .collapsible--content { background: #1e1e2e; padding: 1; }
    .tool-input { margin-bottom: 1; }
    """

    def __init__(
        self,
        scan_result: ScanResult | None,
        settings: AppSettings,
        target_path: Path,
        cluster_map: dict[str, int],
        anomaly_paths: set[str],
        cleanup_scores: dict[str, float],
        file_features: dict[str, list[float]],
    ) -> None:
        super().__init__()

        self._scan = scan_result
        self._settings = settings
        self._target_path = target_path
        self._cluster_map = cluster_map
        self._anomaly_paths = anomaly_paths
        self._cleanup_scores = cleanup_scores
        self._file_features = file_features

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("🔧 Advanced Tools", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                with Collapsible(title="📁 Smart Folder Mapping", collapsed=False):
                    yield Static("Move files into emoji category subfolders.")
                    yield Input(
                        value=str(self._target_path),
                        classes="tool-input smart-move-input",
                    )
                    yield Button("Preview Move Plan", classes="preview-move-btn")

                with Collapsible(title="🔄 Duplicate Sweeper (Hash)", collapsed=True):
                    yield Static("Find and remove exact duplicates (keeps newest).")
                    yield Button("Preview Duplicates", classes="preview-dupes-btn")

                with Collapsible(title="🔍 ML Similarity Sweeper", collapsed=True):
                    yield Static("Find similar files using ML feature vectors.")
                    yield Input(
                        value="0.85",
                        classes="tool-input sim-threshold-input",
                    )
                    yield Button("Preview Similar Files", classes="preview-sim-btn")

                with Collapsible(title="📦 Smart Archiving", collapsed=True):
                    yield Static(
                        f"Move files older than {self._settings.archive_days} days to archive."
                    )
                    yield Input(
                        value=self._settings.archive_path,
                        classes="tool-input archive-path-input",
                    )
                    yield Button("Preview Archive Plan", classes="preview-archive-btn")

                with Collapsible(title="🧹 Smart Cleanup", collapsed=True):
                    yield Static("Auto-mark safest files for cleanup based on ML score.")
                    yield Input(
                        value="10",
                        classes="tool-input cleanup-count-input",
                    )
                    yield Button("Preview Cleanup Plan", classes="preview-cleanup-btn")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        classes = event.button.classes

        if "modal-close" in classes:
            self.dismiss([])
            return

        if not self._scan:
            self.app.notify("No scan data. Run a scan first.", severity="warning")
            return

        plans: list[dict] = []

        if "preview-move-btn" in classes:
            base = Path(
                self.query_one(".smart-move-input", Input).value.strip()
                or self._target_path
            ).expanduser()

            for f in self._scan.files:
                if self._settings.is_ignored(f.path):
                    continue

                cat_dir = base / format_category(f.category)
                dest = cat_dir / f.name

                try:
                    if Path(f.path).resolve().parent == cat_dir.resolve():
                        continue
                except Exception:
                    pass

                plans.append(
                    {
                        "action": "move",
                        "source": f.path,
                        "dest": str(dest),
                        "dest_dir": cat_dir.name,
                        "dest_exists": cat_dir.exists(),
                    }
                )

        elif "preview-dupes-btn" in classes:
            hash_map: dict[str, list[FileInfo]] = {}

            for f in self._scan.files:
                h = f.hash
                if h is None:
                    try:
                        with open(f.path, "rb") as fh:
                            h = hashlib.md5(fh.read(1024 * 1024)).hexdigest()
                    except Exception:
                        continue

                if h:
                    hash_map.setdefault(h, []).append(f)

            for group in hash_map.values():
                if len(group) > 1:
                    for old in sorted(group, key=lambda x: x.modified)[:-1]:
                        plans.append({"action": "delete", "source": old.path})

        elif "preview-sim-btn" in classes:
            try:
                threshold = float(
                    self.query_one(".sim-threshold-input", Input).value or 0.85
                )
            except ValueError:
                threshold = 0.85

            seen = set()
            files = self._scan.files

            for i, a in enumerate(files):
                if a.path in seen or self._settings.is_ignored(a.path):
                    continue

                feat_a = self._file_features.get(a.path)
                if feat_a is None:
                    continue

                for b in files[i + 1:]:
                    if b.path in seen or self._settings.is_ignored(b.path):
                        continue

                    feat_b = self._file_features.get(b.path)
                    if feat_b is None:
                        continue

                    if _cosine_similarity(feat_a, feat_b) >= threshold:
                        plans.append(
                            {
                                "action": "delete",
                                "source": b.path,
                                "metadata": {
                                    "reason": f"ML similar to {Path(a.path).name}"
                                },
                            }
                        )
                        seen.add(b.path)
                        break

        elif "preview-archive-btn" in classes:
            archive_root = Path(
                self.query_one(".archive-path-input", Input).value
            ).expanduser()

            cutoff = datetime.now() - timedelta(days=self._settings.archive_days)

            for f in self._scan.files:
                if f.modified < cutoff and not self._settings.is_ignored(f.path):
                    cat_dir = archive_root / format_category(f.category)
                    plans.append(
                        {
                            "action": "archive",
                            "source": f.path,
                            "dest": str(cat_dir / f.name),
                            "dest_dir": cat_dir.name,
                            "dest_exists": cat_dir.exists(),
                        }
                    )

        elif "preview-cleanup-btn" in classes:
            try:
                top_n = int(self.query_one(".cleanup-count-input", Input).value or 10)
            except ValueError:
                top_n = 10

            scored = [
                (p, s)
                for p, s in self._cleanup_scores.items()
                if not self._settings.is_ignored(p)
            ]
            scored.sort(key=lambda x: x[1], reverse=True)

            for path, _ in scored[:top_n]:
                plans.append(
                    {
                        "action": "delete",
                        "source": path,
                        "metadata": {"reason": "Smart Cleanup candidate"},
                    }
                )

        self.dismiss(plans)


class SettingsScreen(ModalScreen[None]):
    CSS = _MODAL_BASE_CSS + """
    SettingsScreen { align: center middle; }
    .modal-dialog { width: 88; height: 46; overflow-y: auto; }
    TextArea { height: 6; margin-bottom: 1; }
    """

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self._settings = settings

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("⚙️ Settings", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                yield Label("🚫 Ignore Patterns (one per line):")
                yield TextArea(
                    "\n".join(self._settings.ignore_patterns),
                    classes="ignore-text",
                )

                yield Label("🎯 Custom Rules (JSON):")
                yield TextArea(
                    json.dumps(self._settings.custom_rules, indent=2),
                    classes="rules-text",
                )

                yield Label("📦 Archive Path:")
                yield Input(value=self._settings.archive_path, classes="archive-path")

                yield Label("📦 Archive After (days):")
                yield Input(value=str(self._settings.archive_days), classes="archive-days")

                yield Label("🛡️ Quarantine Path:")
                yield Input(value=self._settings.quarantine_path, classes="quarantine-path")

                yield Label('🏷️ Cluster Labels (JSON: {"cat:cid": "label"}):')
                yield TextArea(
                    json.dumps(self._settings.cluster_labels, indent=2),
                    classes="cluster-labels-text",
                )

                with Grid(classes="modal-actions"):
                    yield Button("💾 Save", variant="success", classes="settings-save")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(None)
            return

        if "settings-save" in event.button.classes:
            self._settings.ignore_patterns = [
                line.strip()
                for line in self.query_one(".ignore-text", TextArea).text.splitlines()
                if line.strip()
            ]

            try:
                self._settings.custom_rules = json.loads(
                    self.query_one(".rules-text", TextArea).text
                )
            except json.JSONDecodeError:
                self.app.notify("Invalid JSON in rules.", severity="warning")

            self._settings.archive_path = self.query_one(".archive-path", Input).value

            try:
                self._settings.archive_days = int(
                    self.query_one(".archive-days", Input).value or 90
                )
            except ValueError:
                self._settings.archive_days = 90

            self._settings.quarantine_path = self.query_one(
                ".quarantine-path",
                Input,
            ).value

            try:
                self._settings.cluster_labels = json.loads(
                    self.query_one(".cluster-labels-text", TextArea).text
                )
            except json.JSONDecodeError:
                self.app.notify("Invalid JSON in cluster labels.", severity="warning")

            self._settings.save()
            self.app.notify("Settings saved!", severity="information")
            self.dismiss(None)


class HistoryScreen(ModalScreen[None]):
    CSS = _MODAL_BASE_CSS + """
    HistoryScreen { align: center middle; }
    .modal-dialog { width: 102; height: 50; }
    .history-filters { height: 3; margin-bottom: 1; }
    .history-filters Button { min-width: 12; margin-right: 1; height: 3; }
    #history-table {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        margin-bottom: 1;
    }
    .modal-actions {
        grid-size: 4;
        grid-gutter: 0 1;
    }
    """

    def __init__(self, history: HistoryManager) -> None:
        super().__init__()
        self._history = history
        self._row_keys: list[str] = []
        self._selected: set[str] = set()
        self._filter: str = "All"

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Horizontal(classes="modal-header"):
                yield Static("📜 History & Undo", classes="modal-title")
                yield Button("✕", classes="modal-close")

            with Vertical(classes="modal-body"):
                with Horizontal(classes="history-filters"):
                    yield Button("All", classes="filter-btn filter-all")
                    yield Button("Today", classes="filter-btn filter-today")
                    yield Button("Yesterday", classes="filter-btn filter-yesterday")
                    yield Button("Last Week", classes="filter-btn filter-week")
                    yield Button("Last Month", classes="filter-btn filter-month")

                table = DataTable(id="history-table")
                table.cursor_type = "row"

                table.add_column("✓", key="sel")
                table.add_column("Date", key="date")
                table.add_column("Time", key="time")
                table.add_column("Action", key="action")
                table.add_column("Files", key="files")
                table.add_column("Status", key="status")

                yield table

                with Grid(classes="modal-actions"):
                    yield Button("☑ Select All", classes="select-all-btn")
                    yield Button("↩️ Undo Selected", variant="primary", classes="undo-btn")
                    yield Button("🗑️ Clear History", variant="error", classes="clear-btn")
                    yield Button("📤 Export", classes="export-btn")

    def on_mount(self) -> None:
        self._populate_table()

    def _populate_table(self) -> None:
        table = self.query_one("#history-table", DataTable)
        table.clear()

        self._row_keys = []
        self._selected = set()

        entries = self._history.get_all()

        if self._filter != "All":
            filtered = []
            for e in entries:
                try:
                    dt = datetime.fromisoformat(e["timestamp"])
                    if _time_period_label(dt) == self._filter:
                        filtered.append(e)
                except Exception:
                    continue
            entries = filtered

        groups: dict[str, list[dict]] = {}
        for entry in entries:
            try:
                dt = datetime.fromisoformat(entry["timestamp"])
            except Exception:
                dt = datetime.now()

            label = _time_period_label(dt)
            groups.setdefault(label, []).append(entry)

        sorted_labels = sorted(groups.keys(), key=_time_period_order)

        for label in sorted_labels:
            table.add_row(
                "",
                f"[bold #cba6f7]── {label} ──[/]",
                "",
                "",
                "",
                "",
                key=f"__header_{label}",
            )

            for entry in groups[label]:
                dt = datetime.fromisoformat(entry["timestamp"])
                date_str = dt.strftime("%Y-%m-%d")
                time_str = dt.strftime("%H:%M")

                status = "↩️ Undone" if entry.get("undone") else "✅ Done"
                action_display = entry["action"].upper()
                file_count = str(len(entry.get("sources", [])))

                self._row_keys.append(entry["id"])
                table.add_row(
                    "",
                    date_str,
                    time_str,
                    action_display,
                    file_count,
                    status,
                    key=entry["id"],
                )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "history-table":
            return

        row_key = str(event.row_key.value)
        if row_key.startswith("__header_"):
            return

        table = event.data_table

        if row_key in self._selected:
            self._selected.remove(row_key)
            table.update_cell(row_key, "sel", "")
        else:
            self._selected.add(row_key)
            table.update_cell(row_key, "sel", "✓")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        classes = event.button.classes

        if "modal-close" in classes:
            self.dismiss(None)
            return

        if "filter-btn" in classes:
            if "filter-all" in classes:
                self._filter = "All"
            elif "filter-today" in classes:
                self._filter = "Today"
            elif "filter-yesterday" in classes:
                self._filter = "Yesterday"
            elif "filter-week" in classes:
                self._filter = "Last Week"
            elif "filter-month" in classes:
                self._filter = "Last Month"

            self._populate_table()
            return

        if "select-all-btn" in classes:
            table = self.query_one("#history-table", DataTable)
            all_selected = len(self._selected) == len(self._row_keys) and self._row_keys

            if all_selected:
                self._selected.clear()
                for key in self._row_keys:
                    table.update_cell(key, "sel", "")
            else:
                self._selected = set(self._row_keys)
                for key in self._row_keys:
                    table.update_cell(key, "sel", "✓")
            return

        if "undo-btn" in classes:
            if not self._selected:
                self.app.notify("Select entries to undo first.", severity="warning")
                return

            self._perform_undo_selected()
            return

        if "clear-btn" in classes:
            self.app.push_screen(ConfirmClearHistoryScreen(), self._on_clear_confirmed)
            return

        if "export-btn" in classes:
            dest = Path.home() / f"shelvr_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
            dest.write_text(self._history.to_report(), encoding="utf-8")
            self.app.notify(f"Report saved to {dest.name}", severity="information")
            return

    def _perform_undo_selected(self) -> None:
        results = []

        for entry_id in list(self._selected):
            entry = next(
                (e for e in self._history.entries if e["id"] == entry_id),
                None,
            )

            if entry is None:
                continue

            if entry.get("undone"):
                results.append(f"⏭️ {entry_id}: already undone")
                continue

            if entry["action"] == "scan":
                results.append(f"⏭️ {entry_id}: scan (no undo needed)")
                self._history.mark_undone(entry_id)
                continue

            success, msg = self._history.perform_undo(entry)

            if success:
                self._history.mark_undone(entry_id)
                results.append(f"✅ {entry_id}:\n{msg}")
            else:
                results.append(f"❌ {entry_id}: {msg}")

        summary = "\n".join(results[:10])
        if len(results) > 10:
            summary += f"\n... and {len(results) - 10} more"

        self.app.notify(
            summary,
            title="Undo Results",
            severity="information",
            timeout=10,
        )

        self._populate_table()

        if hasattr(self.app, "run_scan"):
            self.app.run_scan(use_ml=False)

    def _on_clear_confirmed(self, confirmed: bool | None) -> None:
        if confirmed:
            self._history.clear_all()
            self.app.notify("History cleared.", severity="information")
            self._populate_table()


# ────────────────────────────────
# Main App
# ────────────────────────────────

class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #11111b; }

    #toolbar {
        height: auto;
        padding: 0 1;
        background: #181825;
        border-bottom: solid #313244;
    }
    #toolbar Button {
        min-width: 12;
        margin-right: 1;
    }

    #bento-grid { height: 1fr; }

    #file-pane {
        width: 40%;
        min-width: 32;
        border-right: solid #313244;
        background: #181825;
        padding: 1;
    }
    #file-pane Label {
        color: #cdd6f4;
        text-style: bold;
        margin-bottom: 1;
    }
    #filter-input { margin-bottom: 1; }
    #recursive-row, #safe-mode-row {
        height: 3;
        margin-bottom: 1;
    }
    #recursive-row Label, #safe-mode-row Label {
        width: 1fr;
        margin: 0;
    }
    #recursive-row Switch, #safe-mode-switch {
        width: 6;
    }

    DataTable {
        height: 1fr;
        background: #11111b;
        color: #cdd6f4;
        border: none;
    }
    DataTable > .datatable--header {
        background: #313244;
        color: #cdd6f4;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #45475a;
        text-style: bold;
    }
    DataTable > .datatable--hover {
        background: #313244;
    }

    #inspector-pane {
        width: 35%;
        min-width: 30;
        border-right: solid #313244;
        background: #1e1e2e;
        padding: 1;
        overflow-y: auto;
    }
    #brand-label {
        color: #f9e2af;
        text-style: bold;
        text-align: left;
        padding: 0 1;
    }
    #path-breadcrumbs {
        height: 3;
        margin-bottom: 1;
    }
    .breadcrumb-btn {
        width: auto;
        min-width: 3;
        height: 3;
        background: transparent;
        border: none;
        padding: 0 1;
        margin: 0;
    }
    .breadcrumb-sep {
        color: #6c7086;
        height: 3;
        margin: 0;
        content-align: center middle;
    }
    #profile-badge {
        color: #a6e3a1;
        text-style: bold;
        margin: 0 1 1 1;
    }
    #profile-badge.chaotic { color: #f38ba8; }
    #profile-badge.mixed { color: #f9e2af; }

    TabbedContent { height: 1fr; }
    TabbedContent > .tabbed-content {
        background: #1e1e2e;
        border: solid #313244;
    }
    TabPane { padding: 0; }
    TabPane > .tab-pane-content { padding: 0 1; }
    Tabs { background: #181825; }
    Tabs > .tabs--tab {
        background: #313244;
        color: #6c7086;
    }
    Tabs > .tabs--tab-active {
        background: #1e1e2e;
        color: #cba6f7;
        text-style: bold;
    }

    #context-rail {
        width: 25%;
        min-width: 24;
        background: #181825;
        padding: 1;
        overflow-y: auto;
    }
    #context-rail .rail-title {
        color: #cba6f7;
        text-style: bold;
        margin-bottom: 1;
    }

    #action-rail {
        grid-size: 2;
        grid-gutter: 1 1;
        margin-top: 1;
        height: auto;
    }
    #action-rail Button {
        width: 100%;
        min-width: 8;
        margin-bottom: 0;
        height: 3;
    }

    .suggestion-card {
        background: #1e1e2e;
        border: solid #313244;
        padding: 0 1;
        margin-bottom: 1;
    }
    .suggestion-card-title {
        color: #f9e2af;
        text-style: bold;
    }
    .suggestion-card-desc {
        color: #a6adc8;
    }
    .suggestion-card-actions {
        height: 3;
        margin-top: 1;
        margin-bottom: 1;
    }
    .suggestion-card-actions Button {
        width: 100%;
        height: 3;
        min-width: 12;
        margin-right: 1;
    }

    #progress-row {
        height: 3;
        margin-top: 1;
        display: none;
    }
    #progress {
        width: 1fr;
        height: 1;
        margin-top: 1;
    }
    #cancel-scan-btn {
        margin-left: 1;
    }

    Button {
        height: 3;
        min-width: 10;
        padding: 0 1;
        margin: 0;
        border: none;
        background: #89b4fa;
        color: #1e1e2e;
        text-style: bold;
    }
    Button:hover {
        background: #74c7ec;
        border: none;
    }
    Button:focus {
        background: #74c7ec;
        border: none;
    }

    .modal-close,
    #cancel-scan-btn {
        width: 3;
        min-width: 3;
        max-width: 3;
        height: 3;
        padding: 0;
        margin: 0;
        border: none;
        background: #f38ba8;
        color: #1e1e2e;
        text-style: bold;
    }
    .modal-close:hover,
    #cancel-scan-btn:hover {
        background: #eba0ac;
        border: none;
    }
    .modal-close:focus,
    #cancel-scan-btn:focus {
        background: #eba0ac;
        border: none;
    }

    .danger {
        background: #f38ba8;
        color: #1e1e2e;
        text-style: bold;
    }
    .danger:hover { background: #eba0ac; }

    .ml-btn {
        background: #cba6f7;
        color: #1e1e2e;
        text-style: bold;
    }
    .ml-btn:hover { background: #b4befe; }

    .success {
        background: #a6e3a1;
        color: #1e1e2e;
        text-style: bold;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("ctrl+k", "command_palette", "Command"),
        ("ctrl+x", "cancel_scan", "Cancel Scan"),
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
    safe_mode: reactive[bool] = reactive(True)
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

        self._scan_worker: Worker | None = None
        self._scan_cancel_event = threading.Event()
        self._scan_cache: dict[str, tuple[float, int, str]] = {}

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
            with Vertical(id="file-pane"):
                yield Label("📂 Files")
                yield Input(placeholder="Filter files...", id="filter-input")

                with Horizontal(id="recursive-row"):
                    yield Label("🔍 Deep Scan")
                    yield Switch(value=False, id="recursive-switch")

                with Horizontal(id="safe-mode-row"):
                    yield Label("🛡️ Safe Delete")
                    yield Switch(value=True, id="safe-mode-switch")

                yield DataTable(id="file-table")

            with Vertical(id="inspector-pane"):
                yield Label(
                    "📦 shelvr v2.0  |  The Intelligent File Butler",
                    id="brand-label",
                )
                yield Horizontal(id="path-breadcrumbs")
                yield Static("", id="profile-badge")

                with TabbedContent(id="inspector-tabs"):
                    with TabPane("📋 Overview"):
                        yield Static(
                            "Select a file to inspect.",
                            id="inspector-overview",
                        )
                    with TabPane("👁 Preview"):
                        yield Static("", id="inspector-preview")
                    with TabPane("🧠 ML Intelligence"):
                        yield Static("", id="inspector-ml")

            with Vertical(id="context-rail"):
                yield Label("📊 Dashboard", classes="rail-title")
                yield Static("", id="stats-content")
                yield Rule()

                yield Label("💡 Smart Suggestions", classes="rail-title")
                yield Vertical(id="suggestions-list")
                yield Rule()

                yield Label("⚡ Quick Actions", classes="rail-title")
                yield Grid(id="action-rail")

                with Horizontal(id="progress-row"):
                    yield ProgressBar(total=100, id="progress")
                    yield Button("✕", id="cancel-scan-btn", variant="error")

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

        self.query_one("#suggestions-list", Vertical).mount(
            Static("Run a scan to see smart suggestions.")
        )

    # ── Actions ──────────────────────────────

    def action_command_palette(self) -> None:
        self.push_screen(CommandPaletteScreen(), self._handle_command)

    def _handle_command(self, cmd: str | None) -> None:
        if not cmd:
            return

        dispatch = {
            "scan": lambda: self.run_scan(use_ml=False),
            "scan_ml": lambda: self.run_scan(use_ml=True),
            "cancel_scan": self.action_cancel_scan,
            "show_anomalies": lambda: setattr(
                self,
                "show_only_anomalies",
                not self.show_only_anomalies,
            ),
            "show_uncertain": lambda: setattr(
                self,
                "show_only_uncertain",
                not self.show_only_uncertain,
            ),
            "toggle_recursive": lambda: setattr(
                self,
                "recursive_scan",
                not self.recursive_scan,
            ),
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

    def action_cancel_scan(self) -> None:
        self._cancel_scan()

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        self.open_browse_screen()

    def action_tools(self) -> None:
        self.push_screen(
            ToolsScreen(
                self.scan_result,
                self.settings,
                self.config.target_path,
                self._cluster_map,
                self._anomaly_paths,
                self._cleanup_scores,
                self._file_features,
            ),
            self._handle_tool_plan,
        )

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
        if not self._highlighted_path:
            return

        path = self._highlighted_path

        if path in self.marked_for_deletion:
            self.marked_for_deletion = [
                p for p in self.marked_for_deletion if p != path
            ]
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
            self.query_one("#inspector-pane", Vertical).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self, start_path: Path | None = None) -> None:
        initial = Path(start_path or self.config.target_path).expanduser()

        if initial.is_file():
            initial = initial.parent
        if not initial.exists() or not initial.is_dir():
            initial = Path.home()

        def on_select(new_path: Path) -> None:
            new_path = new_path.expanduser().resolve()

            if new_path == self.config.target_path:
                return

            if not new_path.exists() or not new_path.is_dir():
                self.notify("Selected path is not a valid folder.", severity="error")
                return

            object.__setattr__(self.config, "target_path", new_path)
            self._update_breadcrumbs()
            self.notify(f"Target: {new_path.name}", title="Folder Changed")
            self.run_scan(use_ml=False)

        self.push_screen(BrowseScreen(initial), on_select)

    def _cancel_scan(self) -> None:
        self._scan_cancel_event.set()

        if self._scan_worker:
            try:
                self._scan_worker.cancel()
            except Exception:
                pass

        self.notify("Cancelling scan...", severity="warning", timeout=3)

    # ── UI builders ──────────────────────────

    def _update_breadcrumbs(self) -> None:
        container = self.query_one("#path-breadcrumbs", Horizontal)
        container.remove_children()
        container.styles.height = 3

        parts = list(self.config.target_path.parts)
        if not parts:
            return

        for i, part in enumerate(parts):
            btn = Button(part, classes="breadcrumb-btn")
            btn.path_index = i

            btn.styles.width = "auto"
            btn.styles.min_width = 3
            btn.styles.height = 3
            btn.styles.background = "transparent"
            btn.styles.border = "none"
            btn.styles.padding = (0, 1)
            btn.styles.margin = (0, 0, 0, 0)

            if i == len(parts) - 1:
                btn.styles.color = "#cba6f7"
                btn.styles.text_style = "bold"
            else:
                btn.styles.color = "#89b4fa"

            container.mount(btn)

            if i < len(parts) - 1:
                sep = Static(">", classes="breadcrumb-sep")
                sep.styles.color = "#6c7086"
                sep.styles.margin = (0, 0, 0, 0)
                sep.styles.height = 3
                container.mount(sep)

    def _update_action_rail(self) -> None:
        rail = self.query_one("#action-rail", Grid)
        rail.remove_children()

        has_sel = self._highlighted_path is not None

        if has_sel:
            rail.mount(Button("🚀 Open", classes="rail-btn rail-open", variant="primary"))
            rail.mount(Button("📂 Reveal", classes="rail-btn rail-reveal"))
            rail.mount(Button("✏️ Rename", classes="rail-btn rail-rename"))
            rail.mount(Button("🗑️ Delete", classes="rail-btn rail-delete danger"))
            rail.mount(Button("📁 Move", classes="rail-btn rail-move"))
            rail.mount(Button("🔍 Similar", classes="rail-btn rail-similar ml-btn"))

            is_marked = self._highlighted_path in self.marked_for_deletion
            rail.mount(
                Button(
                    "✓ Unmark" if is_marked else "✗ Mark",
                    classes="rail-btn rail-mark",
                )
            )
        else:
            rail.mount(Button("🧹 Cleanup", classes="rail-btn rail-cleanup ml-btn"))
            rail.mount(Button("📦 Archive", classes="rail-btn rail-archive"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if isinstance(self.screen, ModalScreen):
            return

        classes = event.button.classes

        if "breadcrumb-btn" in classes:
            idx = getattr(event.button, "path_index", None)
            if idx is not None:
                parts = list(self.config.target_path.parts)
                path = Path(*parts[: idx + 1])

                if path.exists():
                    self.open_browse_screen(path)
                else:
                    self.notify("Path no longer exists.", severity="error")
            return

        btn = event.button.id

        if btn == "cancel-scan-btn":
            self._cancel_scan()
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

        elif "rail-open" in classes:
            self.action_open_selected()
        elif "rail-reveal" in classes:
            self.action_reveal_selected()
        elif "rail-rename" in classes:
            self.rename_selected()
        elif "rail-delete" in classes:
            self.delete_selected()
        elif "rail-move" in classes:
            self.move_selected_to_category()
        elif "rail-similar" in classes:
            self._show_related_files()
        elif "rail-mark" in classes:
            self.action_toggle_mark()
        elif "rail-cleanup" in classes:
            self._preview_smart_cleanup()
        elif "rail-archive" in classes:
            self._preview_archive_old()

        elif "suggest-archive" in classes:
            self._preview_archive_old()
        elif "suggest-cleanup" in classes:
            self._preview_smart_cleanup()
        elif "suggest-quarantine" in classes:
            self._quarantine_anomalies()
        elif "suggest-mapping" in classes:
            self.action_tools()
        elif "suggest-sweeper" in classes:
            self.action_tools()
        elif "suggest-anomalies" in classes:
            self.show_only_anomalies = True

    def _handle_tool_plan(self, plans: list[dict]) -> None:
        if not plans:
            return

        self.push_screen(
            DryRunScreen(plans),
            lambda confirmed: self._execute_plans(plans, confirmed),
        )

    @staticmethod
    def _unique_dest(dest: Path) -> Path:
        if not dest.exists():
            return dest

        stem = dest.stem
        suffix = dest.suffix
        counter = 1

        while True:
            candidate = dest.with_name(f"{stem} ({counter}){suffix}")
            if not candidate.exists():
                return candidate
            counter += 1

    def _execute_plans(self, plans: list[dict], confirmed: bool) -> None:
        if not confirmed:
            self.notify("Cancelled.", severity="information")
            return

        def do_work() -> None:
            worker = get_current_worker()
            success = 0

            for plan in plans:
                if worker.is_cancelled or self._scan_cancel_event.is_set():
                    break

                try:
                    src = Path(plan["source"])
                    if not src.exists():
                        continue

                    if plan["action"] in ("move", "archive"):
                        dest = self._unique_dest(Path(plan["dest"]))
                        dest.parent.mkdir(parents=True, exist_ok=True)

                        if src.resolve() == dest.resolve():
                            success += 1
                            continue

                        shutil.move(str(src), str(dest))
                        self.history.add(plan["action"], [str(src)], [str(dest)])

                    elif plan["action"] == "delete":
                        if self.safe_mode:
                            quarantine = Path(self.settings.quarantine_path)
                            quarantine.mkdir(parents=True, exist_ok=True)

                            dest = self._unique_dest(quarantine / src.name)
                            shutil.move(str(src), str(dest))

                            self.history.add(
                                "delete",
                                [str(src)],
                                metadata={
                                    "safe_mode": True,
                                    "quarantine": str(quarantine),
                                    "quarantine_file": str(dest),
                                },
                            )
                        else:
                            src.unlink(missing_ok=True)
                            self.history.add(
                                "delete",
                                [str(src)],
                                metadata={"safe_mode": False, "permanent": True},
                            )

                    success += 1

                except Exception as exc:
                    self.logger.warning("Plan failed: %s", exc)

            def _finish() -> None:
                try:
                    self.notify(f"✅ {success}/{len(plans)} done", title="Done")
                    self.run_scan(use_ml=False)
                except Exception:
                    pass

            self.call_from_thread(_finish)

        self.run_worker(do_work, name="execute_plans", thread=True)

    # ── Scanning ─────────────────────────────

    def run_scan(self, use_ml: bool = False) -> Worker[None]:
        if self._scan_worker:
            self._scan_cancel_event.set()
            try:
                self._scan_worker.cancel()
            except Exception:
                pass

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

        self._scan_cancel_event.clear()
        self.refresh_table()

        progress_row = self.query_one("#progress-row", Horizontal)
        progress_row.styles.display = "block"

        progress = self.query_one("#progress", ProgressBar)
        progress.update(total=100, progress=0)

        self.query_one("#stats-content", Static).update("⏳ Scanning...")

        self._scan_worker = self.run_worker(
            partial(
                self._scan_folder,
                use_ml=use_ml,
                recursive=self.recursive_scan,
            ),
            name="scan_folder",
            thread=True,
        )

        return self._scan_worker

    def _scan_folder(self, use_ml: bool = False, recursive: bool = False) -> None:
        worker = get_current_worker()

        def update_progress(val: float) -> None:
            if worker.is_cancelled or self._scan_cancel_event.is_set():
                return

            def _u() -> None:
                try:
                    self.query_one("#progress", ProgressBar).update(progress=val)
                except Exception:
                    pass

            self.call_from_thread(_u)

        def set_status(msg: str) -> None:
            def _u() -> None:
                try:
                    self.query_one("#stats-content", Static).update(msg)
                except Exception:
                    pass

            self.call_from_thread(_u)

        def hide_progress() -> None:
            def _u() -> None:
                try:
                    self.query_one("#progress-row", Horizontal).styles.display = "none"
                except Exception:
                    pass

            self.call_from_thread(_u)

        try:
            target = self.config.target_path

            if worker.is_cancelled or self._scan_cancel_event.is_set():
                set_status("⏹️ Scan cancelled.")
                return

            if not target.exists():
                def _n() -> None:
                    try:
                        self.notify(f"❌ Folder not found: {target}", severity="error")
                    except Exception:
                        pass

                self.call_from_thread(_n)
                set_status(f"❌ Folder not found: {target}")
                return

            if not target.is_dir():
                def _n() -> None:
                    try:
                        self.notify(f"❌ Not a folder: {target}", severity="error")
                    except Exception:
                        pass

                self.call_from_thread(_n)
                set_status(f"❌ Not a folder: {target}")
                return

            if self.ml_engine is None and use_ml:
                set_status("⚠️ ML models not found. Run: shelvr --download-models [--kaggle]")
                return

            scanner_kwargs = dict(
                target_path=self.config.target_path,
                logger=self.logger,
                ml_engine=self.ml_engine if use_ml else None,
                enable_hashing=self.config.enable_hashing,
            )

            try:
                scanner = FileScanner(
                    **scanner_kwargs,
                    extra_ignore_patterns=self.settings.ignore_patterns,
                    incremental_cache=self._scan_cache,
                    profile="standard" if use_ml else "quick",
                )
            except TypeError:
                scanner = FileScanner(**scanner_kwargs)

            scan_kwargs = dict(
                use_ml=use_ml,
                progress_callback=update_progress,
                recursive=recursive,
            )

            try:
                result = scanner.scan(
                    **scan_kwargs,
                    cancel_event=self._scan_cancel_event,
                    is_cancelled=lambda: worker.is_cancelled
                    or self._scan_cancel_event.is_set(),
                )
            except TypeError:
                result = scanner.scan(**scan_kwargs)

            if result is None:
                set_status("❌ Scan failed: scanner returned no result.")
                return

            if (
                worker.is_cancelled
                or self._scan_cancel_event.is_set()
                or getattr(result, "cancelled", False)
            ):
                set_status("⏹️ Scan cancelled.")
                return

            clusters: dict[str, int] = {}
            anomalies: set[str] = set()
            anomaly_scores: dict[str, float] = {}
            confidence: dict[str, float] = {}
            cleanup_scores: dict[str, float] = {}
            anomaly_reasons: dict[str, list[str]] = {}
            file_features: dict[str, list[float]] = {}
            cluster_histogram: Counter = Counter()

            if result.files:
                category_counts = getattr(result, "category_counts", None)
                if not category_counts:
                    category_counts = Counter(f.category for f in result.files)

                total = len(result.files) or 1
                avg_depth = sum(len(Path(f.path).parts) for f in result.files) / total
                avg_name_len = sum(len(f.name) for f in result.files) / total
                ext_counts = Counter(f.extension.lower() for f in result.files)

                impl = getattr(self.ml_engine, "_impl", self.ml_engine) if self.ml_engine else None
                has_detailed = impl is not None and hasattr(impl, "predict_detailed")

                for f in result.files:
                    feat = _extract_path_features(f.path)
                    file_features[f.path] = feat

                    cid = -1
                    score = 0.0
                    conf = 0.5

                    if self.ml_engine and getattr(self.ml_engine, "is_available", False):
                        if has_detailed:
                            try:
                                res = impl.predict_detailed(f.path)
                                cid = getattr(res, "cluster_id", -1)
                                score = getattr(res, "anomaly_score", 0.0)
                                conf = getattr(res, "confidence", 0.5)

                                ml_category = getattr(res, "category", None)
                                if ml_category and f.category == "unknown":
                                    f.category = ml_category
                            except Exception:
                                cid = -1
                                score = 0.0
                                conf = 0.5
                        else:
                            try:
                                cid = self.ml_engine.get_cluster(f.path)
                                score = self.ml_engine.get_anomaly_score(f.path)
                            except Exception:
                                cid = -1
                                score = 0.0

                    cat_ratio = category_counts.get(f.category, 0) / total
                    if conf <= 0.0:
                        conf = max(0.0, min(1.0, 1.0 - (score / 3.0) + (cat_ratio * 0.3)))

                    clusters[f.path] = cid
                    anomaly_scores[f.path] = score
                    confidence[f.path] = conf
                    cluster_histogram[cid] += 1

                    age_days = getattr(f, "age_days", (datetime.now() - f.modified).days)
                    rarity = 1.0 - cat_ratio
                    cleanup = min(100.0, (score * 20) + (age_days / 10) + (rarity * 30))
                    cleanup_scores[f.path] = cleanup

                    reasons = []
                    p = Path(f.path)

                    if score > 1.5:
                        if len(p.parts) > avg_depth + 2:
                            reasons.append(
                                f"Unusual depth ({len(p.parts)} vs avg {avg_depth:.0f})"
                            )
                        if len(f.name) > avg_name_len * 2:
                            reasons.append(
                                f"Very long filename ({len(f.name)} chars)"
                            )

                        ext_ratio = ext_counts.get(f.extension.lower(), 0) / total
                        if ext_ratio < 0.02:
                            reasons.append(
                                f"Rare extension ({f.extension or 'none'})"
                            )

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

                raw_hist = self.history.get_last_histogram()
                last_hist = None

                if raw_hist:
                    last_hist = {}
                    for k, v in raw_hist.items():
                        try:
                            last_hist[int(k)] = int(v)
                        except Exception:
                            pass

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
            else:
                entropy = 0.0
                profile = "Empty Folder"
                drift = None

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

            elapsed = getattr(result, "elapsed", None)
            skipped = getattr(result, "skipped_files", 0)

            details = [f"{len(result.files)} files"]
            if skipped:
                details.append(f"{skipped} skipped")
            if isinstance(elapsed, (int, float)):
                details.append(f"{elapsed:.1f}s")

            status = "🧠 ML scan complete" if use_ml else "✅ Standard scan complete"

            def _n(msg=status) -> None:
                try:
                    self.notify(
                        f"{msg} | " + " | ".join(details),
                        title="Scan Complete",
                        severity="information",
                        timeout=3,
                    )
                except Exception:
                    pass

            set_status(f"{status} | " + " | ".join(details))
            self.call_from_thread(_n)

            self.history.add(
                "scan",
                [],
                metadata={
                    "cluster_histogram": dict(cluster_histogram),
                    "profile": profile,
                    "entropy": entropy,
                    "elapsed": elapsed,
                    "skipped_files": skipped,
                },
            )

        except Exception as exc:
            self.logger.exception("Scan failed")
            set_status(f"❌ Scan failed: {exc}")

            def _n(e=exc) -> None:
                try:
                    self.notify(f"Scan failed: {e}", severity="error", timeout=8)
                except Exception:
                    pass

            self.call_from_thread(_n)
            self.call_from_thread(self.scroll_to_output)

        finally:
            hide_progress()

            def _c() -> None:
                try:
                    self._scan_worker = None
                except Exception:
                    pass

            self.call_from_thread(_c)

    # ── Watchers ─────────────────────────────

    def watch_scan_result(self, result: ScanResult | None) -> None:
        if result is not None:
            self.refresh_table()
            self.update_stats()
            self.update_suggestions()

    def watch_recursive_scan(self, recursive: bool) -> None:
        self.notify(
            f"{'🔍 Recursive' if recursive else '📂 Flat'} scan mode",
            severity="information",
            timeout=2,
        )

    def watch_safe_mode(self, safe: bool) -> None:
        self.notify(
            f"{'🛡️ Safe delete enabled' if safe else '⚠️ Permanent delete enabled'}",
            severity="information",
            timeout=2,
        )

    def watch_view_mode(self, mode: str) -> None:
        self.refresh_table()
        self.notify(f"View: {mode.title()}", severity="information", timeout=2)

    def watch_show_only_anomalies(self, val: bool) -> None:
        self.refresh_table()
        self.notify(
            f"{'⚠️ Anomalies only' if val else 'All files'}",
            severity="information",
            timeout=2,
        )

    def watch_show_only_uncertain(self, val: bool) -> None:
        self.refresh_table()
        self.notify(
            f"{'❓ Uncertain only' if val else 'All files'}",
            severity="information",
            timeout=2,
        )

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
        elif event.switch.id == "safe-mode-switch":
            self.safe_mode = event.value

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        if event.data_table.id != "file-table":
            return

        if self._sort_column == event.column_index:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = event.column_index
            self._sort_reverse = False

        self.refresh_table()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "file-table":
            return

        if event.row_key is None:
            self._highlighted_path = None

            self.query_one("#inspector-overview", Static).update(
                "Select a file to inspect."
            )
            self.query_one("#inspector-preview", Static).update("")
            self.query_one("#inspector-ml", Static).update("")

            self._update_action_rail()
            return

        path_str = str(event.row_key.value)
        self._highlighted_path = path_str
        self._update_action_rail()

        if self.scan_result is None:
            return

        file_info = next(
            (f for f in self.scan_result.files if f.path == path_str),
            None,
        )

        if file_info is None:
            return

        self._render_inspector(file_info)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "file-table":
            return

        if event.row_key is None:
            return

        path = str(event.row_key.value)

        if path in self.marked_for_deletion:
            self.marked_for_deletion = [
                p for p in self.marked_for_deletion if p != path
            ]
        else:
            self.marked_for_deletion = [*self.marked_for_deletion, path]

    # ── Rendering ────────────────────────────

    def _render_inspector(self, file_info: FileInfo) -> None:
        size_bytes, created_str, perms = "?", "N/A", "???"

        try:
            p = Path(file_info.path)
            st = p.stat()

            size_bytes = f"{st.st_size:,}"

            created = datetime.fromtimestamp(
                getattr(st, "st_birthtime", st.st_ctime)
            )
            created_str = created.strftime("%Y-%m-%d %H:%M:%S")

            perms = oct(st.st_mode)[-3:]
        except Exception:
            pass

        cluster_id = self._cluster_map.get(file_info.path, -1)
        anomaly = file_info.path in self._anomaly_paths
        conf = self._confidence_map.get(file_info.path, 0.0)
        cleanup = self._cleanup_scores.get(file_info.path, 0.0)
        reasons = self._anomaly_reasons.get(file_info.path, [])

        cluster_label = (
            self.settings.get_cluster_label(file_info.category, cluster_id)
            if cluster_id >= 0
            else "—"
        )

        cluster_str = (
            f"  [cluster-tag]{cluster_label} (ID:{cluster_id})[/]"
            if cluster_id >= 0
            else ""
        )
        anomaly_str = "  [anomaly-badge]⚠️ ANOMALY[/]" if anomaly else ""

        conf_cls = (
            "confidence-high"
            if conf >= 0.7
            else "confidence-mid"
            if conf >= 0.4
            else "confidence-low"
        )
        conf_bar = "█" * int(conf * 10) + "░" * (10 - int(conf * 10))

        flags = []
        if getattr(file_info, "is_hidden", False):
            flags.append("Hidden")
        if getattr(file_info, "is_system", False):
            flags.append("System")
        if getattr(file_info, "is_symlink", False):
            flags.append("Symlink")
        if getattr(file_info, "is_empty", False):
            flags.append("[red]EMPTY[/red]")

        detected_type = getattr(file_info, "detected_type", "unknown")
        age_days = getattr(file_info, "age_days", 0)

        overview_lines = [
            f"[b]Name:[/b]        {file_info.name}",
            f"[b]Path:[/b]        {file_info.path}",
            f"[b]Size:[/b]        {file_info.size_human} ({size_bytes} bytes)",
            f"[b]Modified:[/b]    {file_info.modified.strftime('%Y-%m-%d %H:%M:%S')}",
            f"[b]Created:[/b]     {created_str}",
            f"[b]Age:[/b]         {age_days} days",
            f"[b]Extension:[/b]   {file_info.extension or 'none'}",
            f"[b]Category:[/b]    {format_category(file_info.category)}{cluster_str}{anomaly_str}",
        ]

        if detected_type != "unknown" and detected_type != file_info.category:
            overview_lines.append(f"[b]Signature:[/b]  {detected_type} (magic-byte)")

        overview_lines.extend(
            [
                f"[b]Permissions:[/b] {perms}",
                f"[b]Confidence:[/b]  [{conf_cls}]{conf_bar} {conf:.0%}[/]",
                f"[b]Clean Score:[/b] [cleanup-score]{cleanup:.0f}/100[/]",
            ]
        )

        if flags:
            overview_lines.append(f"[b]Flags:[/b]       {', '.join(flags)}")

        if file_info.hash:
            overview_lines.append(f"[b]Hash:[/b]        {file_info.hash}")

        self.query_one("#inspector-overview", Static).update(
            "\n".join(overview_lines)
        )

        preview_text = self._get_text_preview(file_info.path, max_lines=50)

        if preview_text:
            ext = file_info.extension.lower().lstrip(".")

            lang_map = {
                "py": "python",
                "js": "javascript",
                "ts": "typescript",
                "rs": "rust",
                "go": "go",
                "yml": "yaml",
                "sh": "bash",
                "h": "c",
                "cpp": "cpp",
                "c": "c",
                "java": "java",
                "html": "html",
                "css": "css",
                "json": "json",
                "md": "markdown",
                "csv": "csv",
                "ini": "ini",
                "cfg": "ini",
                "log": "log",
            }

            lang = lang_map.get(ext, ext) if ext else "text"

            try:
                syntax = Syntax(
                    preview_text,
                    lang,
                    theme="monokai",
                    line_numbers=True,
                    background_color="#181825",
                )
                self.query_one("#inspector-preview", Static).update(syntax)
            except Exception:
                self.query_one("#inspector-preview", Static).update(
                    f"[preview-box]{preview_text}[/preview-box]"
                )
        else:
            self.query_one("#inspector-preview", Static).update(
                "[dim]No text preview available for this file type.[/dim]"
            )

        ml_lines = []

        if reasons:
            ml_lines.append("[b]🚨 Anomaly Explanation[/b]")
            for r in reasons[:3]:
                ml_lines.append(f"  • {r}")
            ml_lines.append("")

        ml_lines.append(
            f"[b]Cluster:[/b]       {cluster_label} (ID {cluster_id})"
            if cluster_id >= 0
            else "[b]Cluster:[/b]       —"
        )
        ml_lines.append(f"[b]Confidence:[/b]    {conf:.1%}")
        ml_lines.append(f"[b]Clean Score:[/b]   {cleanup:.0f}/100")
        ml_lines.append("")

        if self._cluster_histogram and cluster_id >= 0:
            ml_lines.append("[b]Cluster Map[/b]")

            for cid in sorted(self._cluster_histogram.keys())[:5]:
                marker = "✦" if cid == cluster_id else "·"
                label = self.settings.get_cluster_label(file_info.category, cid)
                ml_lines.append(f"  {marker}  [{label}]")

            if len(self._cluster_histogram) > 5:
                ml_lines.append(
                    f"  ... and {len(self._cluster_histogram) - 5} more clusters"
                )

            ml_lines.append("")

        file_history = [
            e
            for e in self.history.entries
            if any(file_info.path in s for s in e.get("sources", []))
            or any(file_info.path in d for d in e.get("dests", []))
        ]

        if file_history:
            ml_lines.append("[b]📜 Recent Actions[/b]")
            for e in file_history[-3:]:
                t = e["timestamp"][:16].replace("T", " ")
                ml_lines.append(f"  {t} — {e['action']}")
        else:
            ml_lines.append("[dim]No history for this file.[/dim]")

        self.query_one("#inspector-ml", Static).update("\n".join(ml_lines))

    def _get_text_preview(self, path: str, max_lines: int = 12) -> str | None:
        ext = Path(path).suffix.lower()

        if ext not in (
            ".txt",
            ".md",
            ".py",
            ".js",
            ".json",
            ".yaml",
            ".yml",
            ".csv",
            ".log",
            ".ini",
            ".cfg",
            ".html",
            ".css",
            ".ts",
            ".rs",
            ".go",
            ".java",
            ".c",
            ".cpp",
            ".h",
        ):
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

        related = []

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
            files = [
                f
                for f in files
                if q in f.name.lower()
                or q in f.extension.lower()
                or q in f.category.lower()
            ]

        if self.show_only_anomalies:
            files = [f for f in files if f.path in self._anomaly_paths]

        if self.show_only_uncertain:
            files = [
                f
                for f in files
                if self._confidence_map.get(f.path, 1.0) < 0.5
            ]

        if self.view_mode == "cluster":
            files = sorted(
                files,
                key=lambda f: (self._cluster_map.get(f.path, 999), f.name.lower()),
            )
        else:
            sort_keys = {
                0: lambda f: f.name.lower(),
                1: lambda f: f.size_mb,
                2: lambda f: f.modified,
                3: lambda f: f.category.lower(),
                4: lambda f: self._confidence_map.get(f.path, 0.0),
            }

            files = sorted(
                files,
                key=sort_keys.get(self._sort_column, lambda f: f.modified),
                reverse=self._sort_reverse,
            )

        for fi in files[:300]:
            is_marked = fi.path in self.marked_for_deletion
            is_anomaly = fi.path in self._anomaly_paths

            prefix = "✓ " if is_marked else ""
            prefix += "⚠️ " if is_anomaly else "  " if not is_marked else ""

            if self.view_mode == "cluster":
                cid = self._cluster_map.get(fi.path, -1)
                col_val = (
                    self.settings.get_cluster_label(fi.category, cid)
                    if cid >= 0
                    else "—"
                )
            else:
                col_val = format_category(fi.category)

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

        categories = getattr(self.scan_result, "category_counts", None)
        if not categories:
            categories = {}
            for f in self.scan_result.files:
                categories[f.category] = categories.get(f.category, 0) + 1

        lines = [f"📁 {total_files} files | 💾 {format_size(total_size)}"]

        meta_bits = []

        elapsed = getattr(self.scan_result, "elapsed", None)
        skipped = getattr(self.scan_result, "skipped_files", 0)
        dirs = getattr(self.scan_result, "scanned_dirs", 0)
        dupes = getattr(self.scan_result, "duplicate_groups", 0)

        if isinstance(elapsed, (int, float)):
            meta_bits.append(f"⏱️ {elapsed:.1f}s")
        if skipped:
            meta_bits.append(f"⏭️ {skipped} skipped")
        if dirs and self.recursive_scan:
            meta_bits.append(f"📁 {dirs} dirs")
        if dupes:
            meta_bits.append(f"🔄 {dupes} duplicate groups")

        if meta_bits:
            lines.append(" | ".join(meta_bits))

        lines.append("")

        profile_cls = (
            "chaotic"
            if "Chaotic" in self._folder_profile
            else "mixed"
            if "Mixed" in self._folder_profile
            else ""
        )

        self.query_one("#profile-badge", Static).update(
            f"📊 Profile: {self._folder_profile}"
        )

        badge = self.query_one("#profile-badge", Static)
        badge.remove_class("chaotic", "mixed")

        if profile_cls:
            badge.add_class(profile_cls)

        if self._drift_delta is not None:
            arrow = (
                "↑"
                if self._drift_delta > 0.1
                else "→"
                if self._drift_delta > 0.02
                else "↓"
            )
            lines.append(
                f"📈 Drift: {arrow} {self._drift_delta:.2f} vs last scan"
            )

        lines.append("📂 Top Categories:")

        for cat, count in sorted(
            categories.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:6]:
            bar_len = int((count / total_files) * 10)
            bar = "█" * bar_len + "░" * (10 - bar_len)
            lines.append(f"  {bar} {format_category(cat)}: {count}")

        largest = getattr(self.scan_result, "largest_files", [])
        if largest:
            lines.append("")
            lines.append("🏆 Largest Files:")
            for f in largest[:3]:
                lines.append(f"  • {f.size_human} - {truncate_name(f.name, 20)}")

        if self._anomaly_paths:
            lines.append("")
            lines.append(f"⚠️ {len(self._anomaly_paths)} anomalies detected")

        if self.scan_result.errors:
            lines.append("")
            lines.append(f"⚠️ {len(self.scan_result.errors)} errors (see log)")

        self.query_one("#stats-content", Static).update("\n".join(lines))

    def update_suggestions(self) -> None:
        suggestions_list = self.query_one("#suggestions-list", Vertical)
        suggestions_list.remove_children()

        if self.scan_result is None or not self.scan_result.files:
            suggestions_list.mount(Static("Run a scan to see smart suggestions."))
            return

        files = self.scan_result.files
        cards = []

        risky = [
            f
            for f in files
            if f.category in ("executable", "config")
            and f.extension
            in (".exe", ".bat", ".cmd", ".msi", ".sh", ".bin", ".appimage")
        ]

        if risky:
            cards.append(
                (
                    "🛡️ Risky Files",
                    f"{len(risky)} potentially dangerous files detected.",
                    "suggest-quarantine",
                    "Quarantine All",
                )
            )

        categories = {f.category for f in files}

        if len(categories) >= 4 and len(files) > 20:
            cards.append(
                (
                    "📁 Disorganized Folder",
                    f"{len(files)} files across {len(categories)} categories.",
                    "suggest-mapping",
                    "Auto-Organize",
                )
            )

        cutoff = datetime.now() - timedelta(days=90)
        old = [f for f in files if f.modified < cutoff]

        if old:
            cards.append(
                (
                    "📦 Archive Opportunity",
                    f"{len(old)} files older than 90 days "
                    f"({format_size(sum(f.size_mb for f in old))}).",
                    "suggest-archive",
                    "Preview Archive",
                )
            )

        hashes = {}
        for f in files:
            if f.hash:
                hashes[f.hash] = hashes.get(f.hash, 0) + 1

        dupes = sum(1 for c in hashes.values() if c > 1)

        if dupes:
            cards.append(
                (
                    "🔄 Duplicates Found",
                    f"{dupes} groups of identical files.",
                    "suggest-sweeper",
                    "Preview Duplicates",
                )
            )

        if self._anomaly_paths:
            cards.append(
                (
                    "🧠 ML Anomalies",
                    f"{len(self._anomaly_paths)} unusual files detected.",
                    "suggest-anomalies",
                    "Review Anomalies",
                )
            )

        top_cleanup = sorted(
            self._cleanup_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:5]

        if top_cleanup and top_cleanup[0][1] > 50:
            count = len([s for s in top_cleanup if s[1] > 50])
            cards.append(
                (
                    "🧹 Smart Cleanup",
                    f"{count} high-score cleanup candidates ready.",
                    "suggest-cleanup",
                    "Preview Cleanup",
                )
            )

        if not cards:
            suggestions_list.mount(Static("✅ Folder looks clean!"))
            return

        for title, desc, btn_class, btn_text in cards:
            card = Container(
                Static(title, classes="suggestion-card-title"),
                Static(desc, classes="suggestion-card-desc"),
                Horizontal(
                    Button(
                        btn_text,
                        classes=f"suggest-btn {btn_class}",
                        variant="primary",
                    ),
                    classes="suggestion-card-actions",
                ),
                classes="suggestion-card",
            )
            suggestions_list.mount(card)

    # ── Smart actions ────────────────────────

    def _preview_archive_old(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return

        cutoff = datetime.now() - timedelta(days=self.settings.archive_days)
        plans = []

        archive_root = Path(self.settings.archive_path).expanduser()

        for f in self.scan_result.files:
            if f.modified < cutoff and not self.settings.is_ignored(f.path):
                cat_dir = archive_root / format_category(f.category)
                plans.append(
                    {
                        "action": "archive",
                        "source": f.path,
                        "dest": str(cat_dir / f.name),
                        "dest_dir": cat_dir.name,
                        "dest_exists": cat_dir.exists(),
                    }
                )

        if plans:
            self.push_screen(
                DryRunScreen(plans, title="📦 Archive Old Files"),
                lambda c: self._execute_plans(plans, c),
            )
        else:
            self.notify("No old files to archive.", severity="information")

    def _preview_smart_cleanup(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return

        scored = [
            (p, s)
            for p, s in self._cleanup_scores.items()
            if not self.settings.is_ignored(p)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        plans = [
            {
                "action": "delete",
                "source": path,
                "metadata": {"reason": "Smart Cleanup candidate"},
            }
            for path, _ in scored[:10]
        ]

        if plans:
            self.push_screen(
                DryRunScreen(plans, title="🧹 Smart Cleanup Preview"),
                lambda c: self._execute_plans(plans, c),
            )
        else:
            self.notify("No cleanup candidates found.", severity="information")

    def _quarantine_anomalies(self) -> None:
        if not self._anomaly_paths:
            self.notify("No anomalies to quarantine.", severity="information")
            return

        quarantine = Path(self.settings.quarantine_path).expanduser()
        plans = []

        for path in self._anomaly_paths:
            plans.append(
                {
                    "action": "move",
                    "source": path,
                    "dest": str(quarantine / Path(path).name),
                    "dest_dir": quarantine.name,
                    "dest_exists": quarantine.exists(),
                }
            )

        self.push_screen(
            DryRunScreen(plans, title="🛡️ Quarantine Anomalies"),
            lambda c: self._execute_plans(plans, c),
        )

    # ── Single file actions ──────────────────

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
                    dest = self._unique_dest(dest)
                    shutil.move(str(src), str(dest))

                    self.history.add("rename", [str(src)], [str(dest)])
                    self.notify(f"Renamed to {dest.name}", title="Done")

                    self.run_scan(use_ml=False)
                except Exception as exc:
                    self.notify(f"Rename failed: {exc}", severity="error")

        self.push_screen(RenameScreen(current), on_rename)

    def delete_selected(self) -> None:
        if not self._highlighted_path:
            return

        total_size = 0.0

        if self.scan_result:
            for f in self.scan_result.files:
                if f.path == self._highlighted_path:
                    total_size = f.size_mb
                    break

        def handle_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                return

            src = Path(self._highlighted_path)

            try:
                if self.safe_mode:
                    quarantine = Path(self.settings.quarantine_path)
                    quarantine.mkdir(parents=True, exist_ok=True)

                    dest = self._unique_dest(quarantine / src.name)
                    shutil.move(str(src), str(dest))

                    self.history.add(
                        "delete",
                        [str(src)],
                        metadata={
                            "safe_mode": True,
                            "quarantine": str(quarantine),
                            "quarantine_file": str(dest),
                        },
                    )
                    self.notify("Moved to quarantine.", severity="information")
                else:
                    src.unlink(missing_ok=True)
                    self.history.add(
                        "delete",
                        [str(src)],
                        metadata={"safe_mode": False, "permanent": True},
                    )
                    self.notify("Deleted permanently.", severity="warning")

                self.run_scan(use_ml=False)

            except Exception as exc:
                self.notify(f"Delete failed: {exc}", severity="error")

        self.push_screen(
            ConfirmDeleteScreen(1, total_size, self.safe_mode),
            handle_confirm,
        )

    def move_selected_to_category(self) -> None:
        if not self._highlighted_path or not self.scan_result:
            return

        file_info = next(
            (f for f in self.scan_result.files if f.path == self._highlighted_path),
            None,
        )

        if not file_info:
            return

        cat_name = format_category(file_info.category)
        dest_dir = self.config.target_path / cat_name
        dest = dest_dir / file_info.name

        try:
            src = Path(self._highlighted_path)

            if src.resolve().parent == dest_dir.resolve():
                self.notify(
                    "File is already in the correct category folder.",
                    severity="information",
                )
                return

            dest = self._unique_dest(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)

            shutil.move(self._highlighted_path, dest)

            self.history.add("move", [self._highlighted_path], [str(dest)])
            self.notify(f"Moved to {cat_name}/", title="Done")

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
                subprocess.run(
                    ["explorer", "/select,", str(p.resolve())],
                    check=False,
                )
            elif sys.platform == "darwin":
                subprocess.run(["open", "-R", str(p)], check=False)
            else:
                subprocess.run(["xdg-open", str(p.parent)], check=False)
        except Exception as exc:
            self.notify(f"Cannot reveal: {exc}", severity="error")


# ────────────────────────────────
# CLI
# ────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="shelvr",
        description="The Intelligent File Butler — AI-powered file organizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Environment Variables:\n"
            "SHELVR_PATH         Target directory to scan (default: ~/Downloads)\n"
            "SHELVR_SAFE_MODE    Default safe mode (default: true)\n"
            "SHELVR_LOG_LEVEL    Logging level (default: INFO)\n"
            "SHELVR_HASHING      Enable file hashing (default: false)\n"
        ),
    )

    parser.add_argument(
        "--kaggle",
        action="store_true",
        help="Prefer Kaggle for model download",
    )
    parser.add_argument(
        "--path",
        type=Path,
        help="Directory to scan (overrides SHELVR_PATH)",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download ML models and exit",
    )
    parser.add_argument(
        "--ml",
        action="store_true",
        help="Use ML categorization on startup",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 2.0.0",
    )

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
