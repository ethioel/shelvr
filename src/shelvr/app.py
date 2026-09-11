"""Main Textual TUI application for shelvr — v2.0"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from rich.syntax import Syntax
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
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.worker import Worker, get_current_worker

from shelvr.categorizer import MLEngine
from shelvr.config import Config
from shelvr.downloader import ModelDownloader
from shelvr.scanner import FileInfo, FileScanner, ScanResult
from shelvr.utils import format_size, setup_logging, truncate_name

try:
    from shelvr.librarian import (
        build_librarian_plans,
        folder_health_score,
        habit_to_rule,
        mine_habits,
    )
except ImportError:

    def build_librarian_plans(*a, **k):
        return []

    def folder_health_score(files):
        return 100, {}

    def mine_habits(*a, **k):
        return []

    def habit_to_rule(h):
        return {}


TABLE_CAP = 250
FEATURE_CAP = 5000
SIM_CAP = 400
LIB_CAP = 300
PROGRESS_HZ = 0.12
FILTER_DEBOUNCE = 0.15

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
    return f"{CATEGORY_EMOJIS.get(cat, '📁')} {cat.capitalize()}"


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


def _bar(score: int, width: int = 10) -> str:
    filled = max(0, min(width, int(score / 100 * width)))
    return "▓" * filled + "░" * (width - filled)


def _health_breakdown(files) -> dict[str, int]:
    """Pro health sub-scores (0-100, higher = healthier)."""
    if not files:
        return {"overall": 100, "dupes": 100, "age": 100, "risk": 100, "chaos": 100}
    total = len(files)
    now = datetime.now()
    hashes: dict[str, int] = {}
    for f in files:
        if f.hash:
            hashes[f.hash] = hashes.get(f.hash, 0) + 1
    dup_count = sum(c - 1 for c in hashes.values() if c > 1)
    zero = sum(1 for f in files if f.size_bytes == 0)
    old = sum(1 for f in files if (now - f.modified).days > 90)
    risky = sum(
        1
        for f in files
        if f.category in ("executable", "config")
        and f.extension in (".exe", ".bat", ".cmd", ".msi", ".sh", ".bin", ".appimage")
    )
    chaos_ent = _entropy(Counter(f.category for f in files))
    dup_score = max(0, 100 - int(min(100, (dup_count + zero) / total * 300)))
    age_score = max(0, 100 - int(min(100, old / total * 150)))
    risk_score = max(0, 100 - int(min(100, risky / total * 600)))
    chaos_score = max(0, 100 - int(chaos_ent * 100))
    overall = int(dup_score * 0.3 + age_score * 0.25 + risk_score * 0.25 + chaos_score * 0.2)
    return {
        "overall": overall,
        "dupes": dup_score,
        "age": age_score,
        "risk": risk_score,
        "chaos": chaos_score,
    }


def _time_period_label(dt: datetime) -> str:
    today = datetime.now().date()
    d = dt.date()
    if d == today:
        return "Today"
    if d == today - timedelta(days=1):
        return "Yesterday"
    if d >= today - timedelta(days=7):
        return "Last Week"
    if d >= today - timedelta(days=30):
        return "Last Month"
    return "Older"


def _time_period_order(label: str) -> int:
    return {"Today": 0, "Yesterday": 1, "Last Week": 2, "Last Month": 3, "Older": 4}.get(label, 5)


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
            json.dumps(self.entries, indent=2, default=str), encoding="utf-8"
        )

    def add(self, action, sources, dests=None, metadata=None) -> str:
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
                cur, orig = Path(dst), Path(src)
                if not cur.exists():
                    results.append(f"⚠️ {cur.name} not found")
                    continue
                try:
                    orig.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(cur), str(orig))
                    results.append(f"✅ {cur.name} → {orig.name}")
                except Exception as exc:
                    results.append(f"❌ {cur.name}: {exc}")
            return True, "\n".join(results)
        if action == "delete":
            qfile = metadata.get("quarantine_file", "")
            qdir = metadata.get("quarantine", "")
            results = []
            for src in sources:
                orig = Path(src)
                qpath = Path(qfile) if qfile else (Path(qdir) / orig.name if qdir else None)
                if qpath is None:
                    return False, "No quarantine path recorded."
                if not qpath.exists():
                    results.append(f"⚠️ {orig.name} not in quarantine")
                    continue
                try:
                    orig.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(qpath), str(orig))
                    results.append(f"✅ {orig.name} restored")
                except Exception as exc:
                    results.append(f"❌ {orig.name}: {exc}")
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
        self.dismissed_suggestions: list[str] = data.get("dismissed_suggestions", [])
        self.quarantine_path: str = data.get(
            "quarantine_path", str(Path.home() / "shelvr_quarantine")
        )
        self.archive_path: str = data.get("archive_path", str(Path.home() / "shelvr_archive"))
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
                    "dismissed_suggestions": self.dismissed_suggestions,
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


_MODAL_BASE_CSS = """
.modal-dialog { border: tall #e58e8e; background: #12121b; padding: 0; overflow: hidden; }
.modal-header { grid-size: 2; grid-columns: 1fr 3; height: 3; background: #14141f; border-bottom: solid #34344a; padding: 0; }
.modal-title { height: 3; content-align: left middle; color: #b3f0b3; text-style: bold; padding: 0 1; }
.modal-close { width: 3; min-width: 3; max-width: 3; height: 3; padding: 0; margin: 0; border: none; outline: none; background: #e58e8e; color: #0f0f16; text-style: bold; content-align: center middle; }
.modal-close:hover, .modal-close:focus { background: #f2b0b0; border: none; outline: none; }
.modal-body { padding: 1; height: 1fr; overflow-y: auto; }
.modal-actions { height: auto; margin-top: 1; grid-size: 1; grid-gutter: 0; }
.modal-actions Button { width: 100%; }
"""


class ConfirmDeleteScreen(ModalScreen[bool]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    ConfirmDeleteScreen { align: center middle; }
    .modal-dialog { width: 66; height: 12; }
    .question { height: 1fr; content-align: center middle; margin-bottom: 1; }
    """
    )

    def __init__(self, count, total_size, safe_mode) -> None:
        super().__init__()
        self.count, self.total_size, self.safe_mode = count, total_size, safe_mode

    def compose(self) -> ComposeResult:
        mode = "Safe Quarantine" if self.safe_mode else "PERMANENT"
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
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
    CSS = (
        _MODAL_BASE_CSS
        + """
    ConfirmClearHistoryScreen { align: center middle; }
    .modal-dialog { width: 62; height: 11; }
    .question { height: 1fr; content-align: center middle; margin-bottom: 1; }
    """
    )

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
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


class TeachCategoryScreen(ModalScreen[str | None]):
    """Active learning: user picks the correct category for a file."""

    CSS = (
        _MODAL_BASE_CSS
        + """
    TeachCategoryScreen { align: center middle; }
    .modal-dialog { width: 64; height: 22; }
    .teach-file { color: #e5c07b; margin-bottom: 1; }
    .teach-grid { grid-size: 3; grid-gutter: 1 1; }
    .teach-grid Button { width: 100%; }
    """
    )

    def __init__(self, path: str, current: str, conf: float) -> None:
        super().__init__()
        self.path, self.current, self.conf = path, current, conf

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
                yield Static("🎓 Teach the ML", classes="modal-title")
                yield Button("✕", classes="modal-close")
            with Vertical(classes="modal-body"):
                yield Static(
                    f"{Path(self.path).name}\nML says: {self.current} ({self.conf:.0%}) — pick the correct category:",
                    classes="teach-file",
                )
                with Grid(classes="teach-grid"):
                    for cat, emo in CATEGORY_EMOJIS.items():
                        b = Button(f"{emo} {cat.capitalize()}", classes="teach-cat")
                        b.category = cat
                        yield b

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(None)
        elif "teach-cat" in event.button.classes:
            self.dismiss(getattr(event.button, "category", None))


class BrowseScreen(ModalScreen[Path]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    BrowseScreen { align: center middle; }
    .modal-dialog { width: 82; height: 40; }
    .current-path { margin-bottom: 1; }
    DirectoryTree { height: 1fr; background: #101016; border: solid #34344a; margin-bottom: 1; }
    """
    )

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
            with Grid(classes="modal-header"):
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
                    yield Button("✅ Select Folder", variant="success", classes="confirm-browse")

    def on_mount(self) -> None:
        try:
            self.query_one(DirectoryTree).focus()
        except Exception:
            pass

    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._selected_path = event.path
        try:
            self.query_one(".current-path", Input).value = str(event.path)
        except Exception:
            pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(self.start_path)
        elif "confirm-browse" in event.button.classes:
            try:
                candidate = Path(self.query_one(".current-path", Input).value).expanduser()
            except Exception:
                candidate = self._selected_path
            self.dismiss(
                candidate.resolve()
                if candidate.exists() and candidate.is_dir()
                else self._selected_path
            )


class DryRunScreen(ModalScreen[bool]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    DryRunScreen { align: center middle; }
    .modal-dialog { width: 94; height: 42; }
    .dry-list { height: 1fr; background: #101016; border: solid #34344a; padding: 0 1; overflow-y: auto; margin-bottom: 1; }
    .dry-move { color: #b3f0b3; } .dry-delete { color: #e58e8e; } .dry-archive { color: #e5c07b; }
    """
    )

    def __init__(self, plans, title="Dry Run Preview") -> None:
        super().__init__()
        self.plans, self.title = plans, title

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
                yield Static(self.title, classes="modal-title")
                yield Button("✕", classes="modal-close")
            with Vertical(classes="modal-body"):
                lines = []
                for p in self.plans[:100]:
                    src = Path(p.get("source", "")).name
                    dest_path = Path(p.get("dest", ""))
                    dest_dir = p.get("dest_dir") or dest_path.parent.name or str(dest_path.parent)
                    exists = " ✅" if p.get("dest_exists") else ""
                    via = " (ml)" if p.get("via") == "ml" else ""
                    if p.get("action") == "move":
                        lines.append(f"[dry-move]📁 MOVE[/] {src} → 📂 {dest_dir}/{exists}{via}")
                    elif p.get("action") == "delete":
                        lines.append(f"[dry-delete]🗑️ DELETE[/] {src}")
                    elif p.get("action") == "archive":
                        lines.append(f"[dry-archive]📦 ARCHIVE[/] {src} → 📂 {dest_dir}/{exists}")
                if len(self.plans) > 100:
                    lines.append(f"\n... and {len(self.plans) - 100} more")
                yield Static(
                    "\n".join(lines) if lines else "No actions planned.", classes="dry-list"
                )
                with Grid(classes="modal-actions"):
                    yield Button("✅ Execute", variant="success", classes="confirm-dry-run")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if "modal-close" in event.button.classes:
            self.dismiss(False)
        elif "confirm-dry-run" in event.button.classes:
            self.dismiss(True)


class RenameScreen(ModalScreen[str | None]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    RenameScreen { align: center middle; }
    .modal-dialog { width: 66; height: 12; }
    .rename-input { margin-bottom: 1; }
    """
    )

    def __init__(self, current_name: str) -> None:
        super().__init__()
        self.current_name = current_name

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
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
    CSS = (
        _MODAL_BASE_CSS
        + """
    RelatedFilesScreen { align: center middle; }
    .modal-dialog { width: 86; height: 42; }
    .rel-list { height: 1fr; background: #101016; border: solid #34344a; padding: 0 1; overflow-y: auto; }
    .rel-high { color: #b3f0b3; } .rel-mid { color: #e5c07b; } .rel-low { color: #e58e8e; }
    """
    )

    def __init__(self, target_path, related) -> None:
        super().__init__()
        self.target_path, self.related = target_path, related

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
                yield Static(f"🔍 Related to: {Path(self.target_path).name}", classes="modal-title")
                yield Button("✕", classes="modal-close")
            with Vertical(classes="modal-body"):
                lines = []
                for path, sim in self.related[:20]:
                    pct = int(sim * 100)
                    cls = "rel-high" if pct >= 80 else "rel-mid" if pct >= 50 else "rel-low"
                    bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
                    lines.append(f"[{cls}]{bar} {pct}%  {Path(path).name}[/]")
                yield Static(
                    "\n".join(lines) if lines else "No related files found.", classes="rel-list"
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None)


class CommandPaletteScreen(ModalScreen[str | None]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    CommandPaletteScreen { align: center middle; }
    .modal-dialog { width: 78; height: 32; }
    .cp-input { margin-bottom: 1; }
    .cp-list { height: 1fr; background: #101016; border: solid #34344a; padding: 0 1; overflow-y: auto; }
    """
    )
    COMMANDS = [
        ("scan", "🔄 Standard Scan", "Run a standard file scan"),
        ("scan_ml", "🧠 ML Scan", "Run ML-powered categorization scan"),
        ("cancel_scan", "⏹️ Cancel Scan", "Stop the current scan"),
        ("librarian", "🎵 Media Librarian", "Regroup albums/series/books by metadata + ML"),
        ("teach_ml", "🎓 Teach the ML", "Correct the category of the highlighted file"),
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
            with Grid(classes="modal-header"):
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
        filtered = [(c, i, n) for c, i, n in self.COMMANDS if q in n.lower() or q in c.lower()]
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


class ToolsScreen(ModalScreen[dict]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    ToolsScreen { align: center middle; }
    .modal-dialog { width: 88; height: 46; }
    Collapsible { margin-bottom: 1; }
    Collapsible > .collapsible--content { background: #101016; padding: 1; }
    .tool-input { margin-bottom: 1; }
    """
    )

    def __init__(self, settings, target_path) -> None:
        super().__init__()
        self._settings, self._target_path = settings, target_path

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
                yield Static("🔧 Advanced Tools", classes="modal-title")
                yield Button("✕", classes="modal-close")
            with Vertical(classes="modal-body"):
                with Collapsible(title="📁 Smart Folder Mapping", collapsed=False):
                    yield Static("Move files into category subfolders (learned rules first).")
                    yield Input(value=str(self._target_path), classes="tool-input smart-move-input")
                    yield Button("Preview Move Plan", id="preview-move-btn")
                with Collapsible(title="🎵 Media Librarian (metadata + ML)", collapsed=True):
                    yield Static("Regroup scattered albums/series/books; ML clusters fill gaps.")
                    yield Input(value=str(self._target_path), classes="tool-input librarian-input")
                    yield Button("Preview Collection Plan", id="preview-librarian-btn")
                with Collapsible(title="🔄 Duplicate Sweeper (Hash)", collapsed=True):
                    yield Static("Find and remove exact duplicates (keeps newest).")
                    yield Button("Preview Duplicates", id="preview-dupes-btn")
                with Collapsible(title="🔍 Near-Duplicate / Similarity Sweeper", collapsed=True):
                    yield Static("Find files with matching extension, size, and name tokens.")
                    yield Button("Preview Similar Files", id="preview-sim-btn")
                with Collapsible(title="📦 Smart Archiving", collapsed=True):
                    yield Static(
                        f"Move files older than {self._settings.archive_days} days to archive."
                    )
                    yield Input(
                        value=self._settings.archive_path, classes="tool-input archive-path-input"
                    )
                    yield Button("Preview Archive Plan", id="preview-archive-btn")
                with Collapsible(title="🧹 Smart Cleanup", collapsed=True):
                    yield Static("Auto-mark safest files for cleanup based on ML score.")
                    yield Input(value="10", classes="tool-input cleanup-count-input")
                    yield Button("Preview Cleanup Plan", id="preview-cleanup-btn")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
        if "modal-close" in event.button.classes:
            self.dismiss({})
        elif btn == "preview-move-btn":
            self.dismiss(
                {"tool": "move", "base": self.query_one(".smart-move-input", Input).value.strip()}
            )
        elif btn == "preview-librarian-btn":
            self.dismiss(
                {
                    "tool": "librarian",
                    "base": self.query_one(".librarian-input", Input).value.strip(),
                }
            )
        elif btn == "preview-dupes-btn":
            self.dismiss({"tool": "dupes"})
        elif btn == "preview-sim-btn":
            self.dismiss({"tool": "sim"})
        elif btn == "preview-archive-btn":
            self.dismiss(
                {"tool": "archive", "base": self.query_one(".archive-path-input", Input).value}
            )
        elif btn == "preview-cleanup-btn":
            self.dismiss(
                {"tool": "cleanup", "top_n": self.query_one(".cleanup-count-input", Input).value}
            )


class SettingsScreen(ModalScreen[None]):
    CSS = (
        _MODAL_BASE_CSS
        + """
    SettingsScreen { align: center middle; }
    .modal-dialog { width: 88; height: 46; }
    TextArea { height: 6; margin-bottom: 1; }
    """
    )

    def __init__(self, settings) -> None:
        super().__init__()
        self._settings = settings

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
                yield Static("⚙️ Settings", classes="modal-title")
                yield Button("✕", classes="modal-close")
            with Vertical(classes="modal-body"):
                yield Label("🚫 Ignore Patterns (one per line):")
                yield TextArea("\n".join(self._settings.ignore_patterns), classes="ignore-text")
                yield Label("🎯 Custom Rules (JSON):")
                yield TextArea(
                    json.dumps(self._settings.custom_rules, indent=2), classes="rules-text"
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
        elif "settings-save" in event.button.classes:
            self._settings.ignore_patterns = [
                l.strip()
                for l in self.query_one(".ignore-text", TextArea).text.splitlines()
                if l.strip()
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
            self._settings.quarantine_path = self.query_one(".quarantine-path", Input).value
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
    CSS = (
        _MODAL_BASE_CSS
        + """
    HistoryScreen { align: center middle; }
    .modal-dialog { width: 102; height: 50; }
    .history-filters { height: 3; margin-bottom: 1; }
    .history-filters Button { min-width: 12; margin-right: 1; height: 3; }
    #history-table { height: 1fr; background: #101016; border: solid #34344a; margin-bottom: 1; }
    .modal-actions { grid-size: 4; grid-gutter: 0 1; }
    """
    )

    def __init__(self, history) -> None:
        super().__init__()
        self._history = history
        self._row_keys: list[str] = []
        self._selected: set[str] = set()
        self._filter = "All"

    def compose(self) -> ComposeResult:
        with Container(classes="modal-dialog"):
            with Grid(classes="modal-header"):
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
            entries = [
                e
                for e in entries
                if _time_period_label(datetime.fromisoformat(e["timestamp"])) == self._filter
            ]
        groups: dict[str, list[dict]] = {}
        for entry in entries:
            try:
                dt = datetime.fromisoformat(entry["timestamp"])
            except Exception:
                dt = datetime.now()
            groups.setdefault(_time_period_label(dt), []).append(entry)
        for label in sorted(groups.keys(), key=_time_period_order):
            table.add_row(
                "", f"[bold #b3f0b3]── {label} ──[/]", "", "", "", "", key=f"__header_{label}"
            )
            for entry in groups[label]:
                dt = datetime.fromisoformat(entry["timestamp"])
                self._row_keys.append(entry["id"])
                table.add_row(
                    "",
                    dt.strftime("%Y-%m-%d"),
                    dt.strftime("%H:%M"),
                    entry["action"].upper(),
                    str(len(entry.get("sources", []))),
                    "↩️ Undone" if entry.get("undone") else "✅ Done",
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
        elif "filter-btn" in classes:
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
        elif "select-all-btn" in classes:
            table = self.query_one("#history-table", DataTable)
            if len(self._selected) == len(self._row_keys) and self._row_keys:
                self._selected.clear()
                for key in self._row_keys:
                    table.update_cell(key, "sel", "")
            else:
                self._selected = set(self._row_keys)
                for key in self._row_keys:
                    table.update_cell(key, "sel", "✓")
        elif "undo-btn" in classes:
            if not self._selected:
                self.app.notify("Select entries to undo first.", severity="warning")
            else:
                self.app.run_undo_worker(list(self._selected))
        elif "clear-btn" in classes:
            self.app.push_screen(ConfirmClearHistoryScreen(), self._on_clear_confirmed)
        elif "export-btn" in classes:
            dest = Path.home() / f"shelvr_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
            dest.write_text(self._history.to_report(), encoding="utf-8")
            self.app.notify(f"Report saved to {dest.name}", severity="information")

    def _on_clear_confirmed(self, confirmed) -> None:
        if confirmed:
            self._history.clear_all()
            self.app.notify("History cleared.", severity="information")
            self._populate_table()


class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #0f0f16; }
    Header { background: #0f0f16; border-bottom: solid #e58e8e; color: #c6c6d8; }
    HeaderTitle { color: #c6c6d8; text-style: bold; }
    HeaderClock { color: #e58e8e; }
    Footer { background: #0f0f16; color: #8a8aa3; }
    Footer .key--key { background: #b3f0b3; color: #0f0f16; text-style: bold; padding: 0 1; }
    Footer .key--description { color: #8a8aa3; }
    #toolbar { height: auto; padding: 0 1; background: #0f0f16; border-bottom: solid #34344a; }
    #toolbar Button { min-width: 12; margin-right: 1; background: #14141f; color: #c6c6d8; border: solid #34344a; }
    #toolbar Button:hover { background: #1a1a26; border: solid #e58e8e; color: #e58e8e; }
    #bento-grid { height: 1fr; }
    #file-pane { width: 40%; min-width: 32; background: #12121b; border-right: solid #34344a; padding: 1; }
    #file-pane:focus-within { border-right: solid #e58e8e; }
    #file-pane Label { color: #b3f0b3; text-style: bold; margin-bottom: 1; }
    #filter-input { margin-bottom: 1; background: #101016; border: solid #34344a; color: #c6c6d8; }
    #filter-input:focus { border: solid #e58e8e; }
    #toggle-row { height: 3; margin-bottom: 1; }
    .toggle-btn { width: 1fr; height: 3; margin-right: 1; background: #14141f; color: #8a8aa3; border: solid #34344a; }
    .toggle-btn:hover { border: solid #e58e8e; color: #c6c6d8; }
    .toggle-on { background: #b3f0b3; color: #0f0f16; border: none; text-style: bold; }
    .toggle-on:hover { background: #c8f7c8; color: #0f0f16; }
    DataTable { height: 1fr; background: #101016; color: #c6c6d8; border: none; }
    DataTable > .datatable--header { background: #1a1a24; color: #b3f0b3; text-style: bold; }
    DataTable > .datatable--cursor { background: #b3f0b3; color: #0f0f16; text-style: bold; }
    DataTable > .datatable--hover { background: #22222e; }
    #inspector-pane { width: 35%; min-width: 30; background: #12121b; border-right: solid #34344a; padding: 1; overflow-y: auto; }
    #inspector-pane:focus-within { border-right: solid #e58e8e; }
    #brand-label { color: #b3f0b3; text-style: bold; text-align: left; padding: 0 1; }
    #path-breadcrumbs { height: 3; margin-bottom: 1; }
    .breadcrumb-btn { width: auto; min-width: 3; height: 3; background: transparent; border: none; padding: 0 1; margin: 0; color: #8a8aa3; }
    .breadcrumb-btn:hover { color: #e58e8e; }
    .breadcrumb-sep { color: #34344a; height: 3; margin: 0; content-align: center middle; }
    #profile-badge { color: #b3f0b3; text-style: bold; margin: 0 1 1 1; }
    #profile-badge.chaotic { color: #e58e8e; }
    #profile-badge.mixed { color: #e5c07b; }
    TabbedContent { height: 1fr; }
    TabbedContent > .tabbed-content { background: #12121b; border: solid #313244; }
    TabPane { padding: 0; }
    TabPane > .tab-pane-content { padding: 0 1; }
    Tabs { background: #0f0f16; }
    Tabs > .tabs--tab { background: #14141f; color: #8a8aa3; border: solid #34344a; }
    Tabs > .tabs--tab:hover { color: #c6c6d8; border: solid #e58e8e; }
    Tabs > .tabs--tab-active { background: #b3f0b3; color: #0f0f16; text-style: bold; border: none; }
    #context-rail { width: 25%; min-width: 24; background: #12121b; padding: 1; overflow-y: auto; }
    #context-rail .rail-title { color: #b3f0b3; text-style: bold; margin-bottom: 1; }
    #action-rail { grid-size: 2; grid-gutter: 1 1; margin-top: 1; height: auto; }
    #action-rail Button { width: 100%; min-width: 8; margin-bottom: 0; height: 3; background: #14141f; color: #c6c6d8; border: solid #34344a; }
    #action-rail Button:hover { border: solid #e58e8e; color: #e58e8e; background: #1a1a26; }
    .suggestion-card { background: #12121b; border: solid #34344a; padding: 0 1; margin-bottom: 1; }
    .suggestion-card-title { color: #b3f0b3; text-style: bold; }
    .suggestion-card-desc { color: #8a8aa3; }
    .suggestion-card-actions { height: 3; margin-top: 1; margin-bottom: 1; }
    .suggestion-card-actions Button { height: 3; min-width: 10; margin-right: 1; background: #14141f; color: #c6c6d8; border: solid #34344a; }
    .suggestion-card-actions Button:hover { border: solid #b3f0b3; color: #b3f0b3; }
    .sdis-btn { width: 3; min-width: 3; max-width: 3; background: #34344a; color: #8a8aa3; }
    .sdis-btn:hover { background: #e58e8e; color: #0f0f16; }
    #progress-row { height: 3; margin-top: 1; display: none; padding: 0; }
    #progress { width: 1fr; height: 1; margin-top: 1; }
    #progress-label { width: auto; min-width: 26; color: #b3f0b3; padding: 0 1; }
    #cancel-scan-btn { margin-left: 1; }
    Button { height: 3; min-width: 10; padding: 0 1; margin: 0; background: #14141f; color: #c6c6d8; border: solid #34344a; }
    Button:hover { background: #1a1a26; border: solid #e58e8e; color: #e58e8e; }
    Button:focus { background: #1a1a26; border: solid #e58e8e; }
    .modal-close, #cancel-scan-btn { width: 3; min-width: 3; max-width: 3; height: 3; padding: 0; margin: 0; border: none; outline: none; background: #e58e8e; color: #0f0f16; text-style: bold; }
    .modal-close:hover, #cancel-scan-btn:hover { background: #f2b0b0; }
    .danger { border: solid #e58e8e; color: #e58e8e; background: #14141f; }
    .danger:hover { background: #e58e8e; color: #0f0f16; }
    .ml-btn { border: solid #b3f0b3; color: #b3f0b3; background: #14141f; }
    .ml-btn:hover { background: #b3f0b3; color: #0f0f16; }
    .success { background: #b3f0b3; color: #0f0f16; border: none; text-style: bold; }
    .success:hover { background: #c8f7c8; color: #0f0f16; }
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
        ("L", "librarian", "Librarian"),
        ("T", "teach_ml", "Teach"),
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

    def __init__(self, config=None) -> None:
        super().__init__()
        self.config = config or Config.from_env()
        self.logger = setup_logging(self.config.log_level)
        data_dir = self.config.models_dir.parent
        self.history = HistoryManager(data_dir / "history.json")
        self.settings = AppSettings(data_dir / "settings.json")
        self.scanner = None
        self.ml_engine = None
        self._busy_worker = None
        self._scan_cancel_event = threading.Event()
        self._scan_cache: dict[str, tuple[float, int, str]] = {}
        self._habits: list[dict] = []
        self._teach_targets: list[str] = []
        self._current_filter = ""
        self._sort_column = 2
        self._sort_reverse = True
        self._highlighted_path = None
        self._debounce = None
        self._last_prog = 0.0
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
                with Horizontal(id="toggle-row"):
                    yield Button("🔍 Deep Scan  ◯ OFF", id="recursive-toggle", classes="toggle-btn")
                    yield Button(
                        "🛡 Safe Delete  ● ON", id="safe-toggle", classes="toggle-btn toggle-on"
                    )
                yield DataTable(id="file-table")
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
                    yield ProgressBar(total=100, id="progress", show_eta=False)
                    yield Static("", id="progress-label")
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
        self._update_toggles()
        self.query_one("#suggestions-list", Vertical).mount(
            Static("Run a scan to see smart suggestions.")
        )

    def _ui(self, fn) -> None:
        try:
            if threading.current_thread() is threading.main_thread():
                fn()
            else:
                self.call_from_thread(fn)
        except Exception:
            pass

    def progress_show(self, label="⏳ Working…") -> None:
        def _u():
            self.query_one("#progress-row", Horizontal).styles.display = "block"
            self.query_one("#progress", ProgressBar).update(total=100, progress=0)
            self.query_one("#progress-label", Static).update(label)

        self._last_prog = time.perf_counter()
        self._ui(_u)

    def progress_update(self, pct, label=None) -> None:
        now = time.perf_counter()
        if now - self._last_prog < PROGRESS_HZ:
            return
        self._last_prog = now

        def _u():
            self.query_one("#progress", ProgressBar).update(progress=max(0.0, min(100.0, pct)))
            if label is not None:
                self.query_one("#progress-label", Static).update(label)

        self._ui(_u)

    def progress_hide(self) -> None:
        def _u():
            self.query_one("#progress-row", Horizontal).styles.display = "none"

        self._ui(_u)

    def _update_toggles(self) -> None:
        try:
            rec = self.query_one("#recursive-toggle", Button)
            rec.label = f"🔍 Deep Scan  {'● ON' if self.recursive_scan else '◯ OFF'}"
            rec.set_class(self.recursive_scan, "toggle-on")
            safe = self.query_one("#safe-toggle", Button)
            safe.label = f"🛡 Safe Delete  {'● ON' if self.safe_mode else '◯ OFF'}"
            safe.set_class(self.safe_mode, "toggle-on")
        except Exception:
            pass

    def action_command_palette(self) -> None:
        self.push_screen(CommandPaletteScreen(), self._handle_command)

    def _handle_command(self, cmd) -> None:
        if not cmd:
            return
        dispatch = {
            "scan": lambda: self.run_scan(use_ml=False),
            "scan_ml": lambda: self.run_scan(use_ml=True),
            "cancel_scan": self.action_cancel_scan,
            "librarian": self.action_librarian,
            "teach_ml": self.action_teach_ml,
            "show_anomalies": lambda: setattr(
                self, "show_only_anomalies", not self.show_only_anomalies
            ),
            "show_uncertain": lambda: setattr(
                self, "show_only_uncertain", not self.show_only_uncertain
            ),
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

    def action_cancel_scan(self) -> None:
        self._cancel_scan()

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        self.open_browse_screen()

    def action_librarian(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        self._build_plans_worker({"tool": "librarian", "base": str(self.config.target_path)})

    def action_teach_ml(self) -> None:
        target = self._highlighted_path or (self._teach_targets[0] if self._teach_targets else None)
        if not target:
            self.notify("No uncertain file selected.", severity="warning")
            return
        f = next(
            (f for f in (self.scan_result.files if self.scan_result else []) if f.path == target),
            None,
        )
        conf = self._confidence_map.get(target, 0.0)
        cur = f.category if f else "unknown"
        self.push_screen(
            TeachCategoryScreen(target, cur, conf), lambda chosen: self._apply_teach(target, chosen)
        )

    def action_tools(self) -> None:
        self.push_screen(
            ToolsScreen(self.settings, self.config.target_path), self._handle_tool_request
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
            self.query_one("#inspector-pane", Vertical).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self, start_path=None) -> None:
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
        if self._busy_worker:
            try:
                self._busy_worker.cancel()
            except Exception:
                pass
        self.notify("Cancelling…", severity="warning", timeout=3)

    def _update_breadcrumbs(self) -> None:
        container = self.query_one("#path-breadcrumbs", Horizontal)
        container.remove_children()
        parts = list(self.config.target_path.parts)
        for i, part in enumerate(parts):
            btn = Button(part, classes="breadcrumb-btn")
            btn.path_index = i
            if i == len(parts) - 1:
                btn.styles.color = "#b3f0b3"
                btn.styles.text_style = "bold"
            container.mount(btn)
            if i < len(parts) - 1:
                container.mount(Static(">", classes="breadcrumb-sep"))

    def _update_action_rail(self) -> None:
        rail = self.query_one("#action-rail", Grid)
        rail.remove_children()
        if self._highlighted_path is not None:
            rail.mount(Button("🚀 Open", classes="rail-btn rail-open", variant="primary"))
            rail.mount(Button("📂 Reveal", classes="rail-btn rail-reveal"))
            rail.mount(Button("✏️ Rename", classes="rail-btn rail-rename"))
            rail.mount(Button("🗑️ Delete", classes="rail-btn rail-delete danger"))
            rail.mount(Button("📁 Move", classes="rail-btn rail-move"))
            rail.mount(Button("🔍 Similar", classes="rail-btn rail-similar ml-btn"))
            is_marked = self._highlighted_path in self.marked_for_deletion
            rail.mount(Button("✓ Unmark" if is_marked else "✗ Mark", classes="rail-btn rail-mark"))
        else:
            rail.mount(Button("🧹 Cleanup", classes="rail-btn rail-cleanup ml-btn"))
            rail.mount(Button("📦 Archive", classes="rail-btn rail-archive"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        classes = event.button.classes
        for c in classes:
            if c.startswith("sdis-"):
                key = c[len("sdis-") :]
                if key not in self.settings.dismissed_suggestions:
                    self.settings.dismissed_suggestions.append(key)
                    self.settings.save()
                    self.update_suggestions()
                return
            if c.startswith("suggest-adopt-"):
                idx = int(c.rsplit("-", 1)[1])
                if idx < len(self._habits):
                    self.settings.custom_rules.append(habit_to_rule(self._habits[idx]))
                    self.settings.save()
                    self.notify(
                        "Rule adopted — Smart Folder Mapping will use it.", severity="information"
                    )
                return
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
        if btn == "recursive-toggle":
            self.recursive_scan = not self.recursive_scan
        elif btn == "safe-toggle":
            self.safe_mode = not self.safe_mode
        elif btn == "cancel-scan-btn":
            self._cancel_scan()
        elif btn == "scan-btn":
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
        elif "rail-archive" in classes or "suggest-archive" in classes:
            self._preview_archive_old()
        elif "suggest-cleanup" in classes:
            self._preview_smart_cleanup()
        elif "suggest-quarantine" in classes:
            self._quarantine_anomalies()
        elif "suggest-mapping" in classes:
            self._preview_smart_mapping()
        elif "suggest-sweeper" in classes or "suggest-dupes" in classes:
            self._preview_duplicates()
        elif "suggest-librarian" in classes:
            self.action_librarian()
        elif "suggest-anomalies" in classes:
            self._review_anomalies()
        elif "suggest-teach" in classes:
            self.action_teach_ml()

    def _handle_tool_request(self, request: dict) -> None:
        if not request:
            return
        if not self.scan_result:
            self.notify("No scan data. Run a scan first.", severity="warning")
            return
        self._build_plans_worker(request)

    def _build_plans_worker(self, request: dict) -> None:
        def work() -> None:
            worker = get_current_worker()
            tool = request.get("tool")
            plans: list[dict] = []
            titles = {
                "move": "📁 Auto-Organize Preview",
                "librarian": "🎵 Media Librarian",
                "dupes": "🔄 Duplicate Sweeper",
                "sim": "🔍 Similar Files",
                "archive": "📦 Archive Old Files",
                "cleanup": "🧹 Smart Cleanup Preview",
            }
            try:
                files = self.scan_result.files if self.scan_result else []
                n = max(len(files), 1)
                if tool == "move":
                    base = Path(request.get("base") or self.config.target_path).expanduser()
                    for i, f in enumerate(files):
                        if worker.is_cancelled:
                            break
                        if i % 25 == 0:
                            self.progress_update(i / n * 100, f"📁 Mapping {i}/{n}")
                        if self.settings.is_ignored(f.path):
                            continue
                        dest_dir = None
                        for rule in self.settings.custom_rules:
                            m = rule.get("match", {})
                            if (
                                m.get("ext")
                                and f.extension.lower() == m["ext"]
                                or m.get("token")
                                and m["token"] in f.name.lower()
                            ):
                                dest_dir = base / rule["dest"]
                            if dest_dir:
                                break
                        if dest_dir is None:
                            dest_dir = base / format_category(f.category)
                        try:
                            if Path(f.path).resolve().parent == dest_dir.resolve():
                                continue
                        except Exception:
                            pass
                        plans.append(
                            {
                                "action": "move",
                                "source": f.path,
                                "dest": str(dest_dir / f.name),
                                "dest_dir": dest_dir.name,
                                "dest_exists": dest_dir.exists(),
                            }
                        )
                elif tool == "librarian":
                    base = Path(request.get("base") or self.config.target_path).expanduser()
                    self.progress_show("🎵 Reading metadata…")
                    plans = build_librarian_plans(
                        files[:LIB_CAP], base, self.settings.is_ignored, ml_engine=self.ml_engine
                    )
                elif tool == "dupes":
                    hash_map: dict[str, list[FileInfo]] = {}
                    for i, f in enumerate(files):
                        if worker.is_cancelled:
                            break
                        if i % 25 == 0:
                            self.progress_update(i / n * 100, f"🔄 Hashing {i}/{n}")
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
                            keep = max(group, key=lambda x: x.modified)
                            for old in group:
                                if old is not keep:
                                    plans.append(
                                        {
                                            "action": "delete",
                                            "source": old.path,
                                            "metadata": {"reason": f"duplicate of {keep.name}"},
                                        }
                                    )
                elif tool == "sim":
                    seen = set()
                    candidates = [f for f in files if not self.settings.is_ignored(f.path)][
                        :SIM_CAP
                    ]
                    m = max(len(candidates), 1)
                    for i, a in enumerate(candidates):
                        if worker.is_cancelled:
                            break
                        if i % 25 == 0:
                            self.progress_update(i / m * 100, f"🔍 Comparing {i}/{m}")
                        if a.path in seen:
                            continue
                        for b in candidates[i + 1 :]:
                            if b.path in seen:
                                continue
                            if a.extension.lower() != b.extension.lower():
                                continue
                            size_a = getattr(a, "size_bytes", a.size_mb * 1048576)
                            size_b = getattr(b, "size_bytes", b.size_mb * 1048576)
                            size_diff = abs(size_a - size_b)
                            if size_diff > 1024 and size_diff > (size_a * 0.05):
                                continue
                            tokens_a = set(re.findall(r"\w+", a.stem.lower()))
                            tokens_b = set(re.findall(r"\w+", b.stem.lower()))
                            if tokens_a and tokens_b:
                                union = len(tokens_a | tokens_b)
                                if union > 0 and (len(tokens_a & tokens_b) / union) < 0.5:
                                    continue
                            plans.append(
                                {
                                    "action": "delete",
                                    "source": b.path,
                                    "metadata": {
                                        "reason": f"Near-duplicate of {Path(a.path).name}"
                                    },
                                }
                            )
                            seen.add(b.path)
                            break
                elif tool == "archive":
                    archive_root = Path(
                        request.get("base") or self.settings.archive_path
                    ).expanduser()
                    cutoff = datetime.now() - timedelta(days=self.settings.archive_days)
                    for i, f in enumerate(files):
                        if worker.is_cancelled:
                            break
                        if i % 25 == 0:
                            self.progress_update(i / n * 100, f"📦 Checking {i}/{n}")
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
                elif tool == "cleanup":
                    try:
                        top_n = int(request.get("top_n") or 10)
                    except (TypeError, ValueError):
                        top_n = 10
                    scored = [
                        (p, s)
                        for p, s in self._cleanup_scores.items()
                        if not self.settings.is_ignored(p)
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
            except Exception as exc:
                self.logger.exception("Plan build failed")
                self.call_from_thread(
                    lambda e=exc: self.notify(f"Plan build failed: {e}", severity="error")
                )

            def _done():
                self.progress_hide()
                if plans:
                    self.push_screen(
                        DryRunScreen(plans, title=titles.get(tool, "Dry Run Preview")),
                        lambda c: self._execute_plans(plans, c),
                    )
                else:
                    self.notify("No actions planned.", severity="information")

            self.call_from_thread(_done)

        self._busy_worker = self.run_worker(work, name="build_plans", thread=True)

    def _execute_plans(self, plans, confirmed) -> None:
        if not confirmed:
            self.notify("Cancelled.", severity="information")
            return

        def do_work() -> None:
            worker = get_current_worker()
            success = 0
            n = max(len(plans), 1)
            for i, plan in enumerate(plans):
                if worker.is_cancelled or self._scan_cancel_event.is_set():
                    break
                self.progress_update(i / n * 100, f"⚙️ Executing {i + 1}/{n}")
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

            def _finish():
                self.progress_hide()
                self.notify(f"✅ {success}/{len(plans)} done", title="Done")
                self.run_scan(use_ml=False)

            self.call_from_thread(_finish)

        self._busy_worker = self.run_worker(do_work, name="execute_plans", thread=True)

    def run_undo_worker(self, ids) -> None:
        def work() -> None:
            worker = get_current_worker()
            results = []
            n = max(len(ids), 1)
            for i, entry_id in enumerate(ids):
                if worker.is_cancelled:
                    break
                self.progress_update(i / n * 100, f"↩️ Undo {i + 1}/{n}")
                entry = next((e for e in self.history.entries if e["id"] == entry_id), None)
                if entry is None:
                    continue
                if entry.get("undone"):
                    results.append(f"⏭️ {entry_id}: already undone")
                    continue
                if entry["action"] == "scan":
                    results.append(f"⏭️ {entry_id}: scan (no undo needed)")
                    self.history.mark_undone(entry_id)
                    continue
                success, msg = self.history.perform_undo(entry)
                if success:
                    self.history.mark_undone(entry_id)
                    results.append(f"✅ {entry_id}")
                else:
                    results.append(f"❌ {entry_id}: {msg}")

            def _done():
                self.progress_hide()
                ok = sum(1 for r in results if r.startswith("✅"))
                self.notify(f"↩️ Undo finished: {ok}/{len(ids)} restored", title="Undo", timeout=6)
                if isinstance(self.screen, HistoryScreen):
                    self.screen._populate_table()
                self.run_scan(use_ml=False)

            self.call_from_thread(_done)

        self._busy_worker = self.run_worker(work, name="undo_worker", thread=True)

    def run_scan(self, use_ml=False) -> Worker[None]:
        if self._busy_worker:
            self._scan_cancel_event.set()
            try:
                self._busy_worker.cancel()
            except Exception:
                pass
        self.scan_result = None
        self._cluster_map, self._anomaly_paths = {}, set()
        self._anomaly_scores, self._confidence_map = {}, {}
        self._cleanup_scores, self._anomaly_reasons = {}, {}
        self._file_features = {}
        self._folder_entropy, self._folder_profile = 0.0, ""
        self._drift_delta, self._cluster_histogram = None, {}
        self._scan_cancel_event.clear()
        self.refresh_table()
        self.progress_show("⏳ Scanning… 0%")
        self.query_one("#stats-content", Static).update("⏳ Scanning...")
        self._busy_worker = self.run_worker(
            partial(self._scan_folder, use_ml=use_ml, recursive=self.recursive_scan),
            name="scan_folder",
            thread=True,
        )
        return self._busy_worker

    def _scan_folder(self, use_ml=False, recursive=False) -> None:
        worker = get_current_worker()

        def update_progress(val) -> None:
            if worker.is_cancelled or self._scan_cancel_event.is_set():
                return
            self.progress_update(val, f"⏳ Scanning… {int(val)}%")

        def set_status(msg) -> None:
            self._ui(lambda: self.query_one("#stats-content", Static).update(msg))

        try:
            target = self.config.target_path
            if worker.is_cancelled or self._scan_cancel_event.is_set():
                set_status("⏹️ Scan cancelled.")
                return
            if not target.exists():
                set_status(f"❌ Folder not found: {target}")
                return
            if not target.is_dir():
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
                use_ml=use_ml, progress_callback=update_progress, recursive=recursive
            )
            try:
                result = scanner.scan(
                    **scan_kwargs,
                    cancel_event=self._scan_cancel_event,
                    is_cancelled=lambda: worker.is_cancelled or self._scan_cancel_event.is_set(),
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
            clusters, anomalies, anomaly_scores, confidence = {}, set(), {}, {}
            cleanup_scores, anomaly_reasons, file_features = {}, {}, {}
            cluster_histogram: Counter = Counter()
            category_counts: Counter = Counter(f.category for f in result.files)
            if result.files:
                total = len(result.files) or 1
                avg_depth = sum(len(Path(f.path).parts) for f in result.files) / total
                avg_name_len = sum(len(f.name) for f in result.files) / total
                ext_counts = Counter(f.extension.lower() for f in result.files)
                impl = getattr(self.ml_engine, "_impl", self.ml_engine) if self.ml_engine else None
                has_detailed = impl is not None and hasattr(impl, "predict_detailed")
                for idx, f in enumerate(result.files):
                    if idx < FEATURE_CAP:
                        p = Path(f.path)
                        name, stem, ext = p.name, p.stem, p.suffix.lower()
                        file_features[f.path] = [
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
                    cid, score, conf = -1, 0.0, 0.5
                    if self.ml_engine and getattr(self.ml_engine, "is_available", False):
                        if has_detailed:
                            try:
                                res = impl.predict_detailed(f.path)
                                cid = getattr(res, "cluster_id", -1)
                                score = getattr(res, "anomaly_score", 0.0)
                                conf = getattr(res, "confidence", 0.5)
                                ml_cat = getattr(res, "category", None)
                                if ml_cat and f.category == "unknown":
                                    f.category = ml_cat
                            except Exception:
                                cid, score, conf = -1, 0.0, 0.5
                        else:
                            try:
                                cid = self.ml_engine.get_cluster(f.path)
                                score = self.ml_engine.get_anomaly_score(f.path)
                            except Exception:
                                cid, score = -1, 0.0
                    cat_ratio = category_counts.get(f.category, 0) / total
                    if conf <= 0.0:
                        conf = max(0.0, min(1.0, 1.0 - (score / 3.0) + (cat_ratio * 0.3)))
                    clusters[f.path] = cid
                    anomaly_scores[f.path] = score
                    confidence[f.path] = conf
                    cluster_histogram[cid] += 1
                    age_days = getattr(f, "age_days", (datetime.now() - f.modified).days)
                    rarity = 1.0 - cat_ratio
                    cleanup_scores[f.path] = min(
                        100.0, (score * 20) + (age_days / 10) + (rarity * 30)
                    )
                    reasons = []
                    p = Path(f.path)
                    if score > 1.5:
                        if len(p.parts) > avg_depth + 2:
                            reasons.append(f"Unusual depth ({len(p.parts)} vs avg {avg_depth:.0f})")
                        if len(f.name) > avg_name_len * 2:
                            reasons.append(f"Very long filename ({len(f.name)} chars)")
                        if ext_counts.get(f.extension.lower(), 0) / total < 0.02:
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
                profile = (
                    "Focused Workspace"
                    if entropy < 0.3
                    else "Mixed Content"
                    if entropy < 0.7
                    else "Chaotic Dump"
                )
                if len(anomalies) / total > 0.15:
                    profile += " | High Anomaly Rate"
                last_hist = None
                raw_hist = self.history.get_last_histogram()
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
                entropy, profile, drift = 0.0, "Empty Folder", None

            def apply_result() -> None:
                self.scan_result = result
                self.marked_for_deletion = []
                self._cluster_map, self._anomaly_paths = clusters, anomalies
                self._anomaly_scores, self._confidence_map = anomaly_scores, confidence
                self._cleanup_scores, self._anomaly_reasons = cleanup_scores, anomaly_reasons
                self._file_features = file_features
                self._folder_profile, self._drift_delta = profile, drift
                self._cluster_histogram = dict(cluster_histogram)
                self._apply_custom_categories()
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
            set_status(f"{status} | " + " | ".join(details))
            self.call_from_thread(
                lambda msg=status: self.notify(
                    f"{msg} | " + " | ".join(details),
                    title="Scan Complete",
                    severity="information",
                    timeout=3,
                )
            )
            self.history.add(
                "scan",
                [],
                metadata={
                    "cluster_histogram": dict(cluster_histogram),
                    "profile": profile,
                    "entropy": entropy,
                    "elapsed": elapsed,
                    "skipped_files": skipped,
                    "total_files": len(result.files),
                    "total_size_mb": result.total_size_mb,
                },
            )
        except Exception as exc:
            self.logger.exception("Scan failed")
            set_status(f"❌ Scan failed: {exc}")
            self.call_from_thread(self.scroll_to_output)
        finally:
            self.progress_hide()

            def _c():
                try:
                    self._busy_worker = None
                except Exception:
                    pass

            self.call_from_thread(_c)

    def _apply_custom_categories(self) -> None:
        """Apply taught category rules (ext/token → category) after every scan."""
        if not self.scan_result:
            return
        for f in self.scan_result.files:
            for rule in self.settings.custom_rules:
                cat = rule.get("category")
                if not cat:
                    continue
                m = rule.get("match", {})
                if (
                    m.get("ext")
                    and f.extension.lower() == m["ext"]
                    or m.get("token")
                    and m["token"] in f.name.lower()
                ):
                    f.category = cat

    def _apply_teach(self, path, chosen) -> None:
        if not chosen:
            return
        ext = Path(path).suffix.lower()
        rule = {
            "match": ({"ext": ext} if ext else {"token": Path(path).stem.lower()[:6]}),
            "category": chosen,
        }
        self.settings.custom_rules.append(rule)
        self.settings.save()
        self._apply_custom_categories()
        self.refresh_table()
        self.update_stats()
        self.update_suggestions()
        self.notify(
            f"Taught: {ext or 'token'} → {chosen}", title="🎓 Taught", severity="information"
        )

    def watch_scan_result(self, result) -> None:
        if result is None:
            return
        for step in (self.refresh_table, self.update_stats, self.update_suggestions):
            try:
                step()
            except Exception as exc:
                self.logger.exception("Dashboard update failed: %s", exc)

    def watch_recursive_scan(self, recursive) -> None:
        self._update_toggles()
        self.notify(
            f"{'🔍 Recursive' if recursive else '📂 Flat'} scan mode",
            severity="information",
            timeout=2,
        )

    def watch_safe_mode(self, safe) -> None:
        self._update_toggles()
        self.notify(
            f"{'🛡️ Safe delete enabled' if safe else '⚠️ Permanent delete enabled'}",
            severity="information",
            timeout=2,
        )

    def watch_view_mode(self, mode) -> None:
        self.refresh_table()
        self.notify(f"View: {mode.title()}", severity="information", timeout=2)

    def watch_show_only_anomalies(self, val) -> None:
        self.refresh_table()

    def watch_show_only_uncertain(self, val) -> None:
        self.refresh_table()

    def watch_marked_for_deletion(self, paths) -> None:
        self.refresh_table()
        self._update_action_rail()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter-input":
            self._current_filter = event.value
            if self._debounce is not None:
                try:
                    self._debounce.stop()
                except Exception:
                    pass
            self._debounce = self.set_timer(FILTER_DEBOUNCE, self.refresh_table)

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
            self.query_one("#inspector-overview", Static).update("Select a file to inspect.")
            self.query_one("#inspector-preview", Static).update("")
            self.query_one("#inspector-ml", Static).update("")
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

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "file-table":
            return
        if event.row_key is None:
            return
        path = str(event.row_key.value)
        if path in self.marked_for_deletion:
            self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
        else:
            self.marked_for_deletion = [*self.marked_for_deletion, path]

    def _render_inspector(self, file_info) -> None:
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
        cluster_label = (
            self.settings.get_cluster_label(file_info.category, cluster_id)
            if cluster_id >= 0
            else "—"
        )
        cluster_str = (
            f"  [cluster-tag]{cluster_label} (ID:{cluster_id})[/]" if cluster_id >= 0 else ""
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
        overview_lines = [
            f"[b]Name:[/b]        {file_info.name}",
            f"[b]Path:[/b]        {file_info.path}",
            f"[b]Size:[/b]        {file_info.size_human} ({size_bytes} bytes)",
            f"[b]Modified:[/b]    {file_info.modified.strftime('%Y-%m-%d %H:%M:%S')}",
            f"[b]Created:[/b]     {created_str}",
            f"[b]Extension:[/b]   {file_info.extension or 'none'}",
            f"[b]Category:[/b]    {format_category(file_info.category)}{cluster_str}{anomaly_str}",
            f"[b]Permissions:[/b] {perms}",
            f"[b]Confidence:[/b]  [{conf_cls}]{conf_bar} {conf:.0%}[/]",
            f"[b]Clean Score:[/b] [cleanup-score]{cleanup:.0f}/100[/]",
        ]
        if file_info.hash:
            overview_lines.append(f"[b]Hash:[/b]        {file_info.hash}")
        self.query_one("#inspector-overview", Static).update("\n".join(overview_lines))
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
                    background_color="#101016",
                )
                self.query_one("#inspector-preview", Static).update(syntax)
            except Exception:
                self.query_one("#inspector-preview", Static).update(preview_text)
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
        if conf < 0.5:
            ml_lines.append("[b #e5c07b]🎓 Press T to teach the ML the correct category.[/]")
        if self._cluster_histogram and cluster_id >= 0:
            ml_lines.append("[b]Cluster Map[/b]")
            for cid in sorted(self._cluster_histogram.keys())[:5]:
                marker = "✦" if cid == cluster_id else "·"
                label = self.settings.get_cluster_label(file_info.category, cid)
                ml_lines.append(f"  {marker}  [{label}]")
            if len(self._cluster_histogram) > 5:
                ml_lines.append(f"  ... and {len(self._cluster_histogram) - 5} more clusters")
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

    def _get_text_preview(self, path, max_lines=12):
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
            with open(path, encoding="utf-8", errors="ignore") as f:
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
            dot = sum(x * y for x, y in zip(target_feat, feat))
            na = math.sqrt(sum(x * x for x in target_feat))
            nb = math.sqrt(sum(x * x for x in feat))
            if na > 0 and nb > 0:
                sim = dot / (na * nb)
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
                if q in f.name.lower() or q in f.extension.lower() or q in f.category.lower()
            ]
        if self.show_only_anomalies:
            files = [f for f in files if f.path in self._anomaly_paths]
        if self.show_only_uncertain:
            files = [f for f in files if self._confidence_map.get(f.path, 1.0) < 0.5]
        if self.view_mode == "cluster":
            files = sorted(
                files, key=lambda f: (self._cluster_map.get(f.path, 999), f.name.lower())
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
        for fi in files[:TABLE_CAP]:
            is_marked = fi.path in self.marked_for_deletion
            is_anomaly = fi.path in self._anomaly_paths
            prefix = "✓ " if is_marked else ""
            prefix += "⚠️ " if is_anomaly else "  " if not is_marked else ""
            if self.view_mode == "cluster":
                cid = self._cluster_map.get(fi.path, -1)
                col_val = self.settings.get_cluster_label(fi.category, cid) if cid >= 0 else "—"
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
        files = self.scan_result.files
        total_files = self.scan_result.total_files
        total_size = self.scan_result.total_size_mb
        hb = _health_breakdown(files)
        grade = (
            "Healthy"
            if hb["overall"] >= 80
            else "Fair"
            if hb["overall"] >= 60
            else "Cluttered"
            if hb["overall"] >= 40
            else "Chaotic"
        )
        lines = [
            f"📁 {total_files} files | 💾 {format_size(total_size)}",
            f"❤️ Health: {hb['overall']}/100 ({grade})",
            f"  🧹 Dupes  {_bar(hb['dupes'])} {hb['dupes']}",
            f"  📅 Age    {_bar(hb['age'])} {hb['age']}",
            f"  🛡️ Risk   {_bar(hb['risk'])} {hb['risk']}",
            f"  🌀 Chaos  {_bar(hb['chaos'])} {hb['chaos']}",
        ]
        # Recoverable space (duplicates + empty files)
        hash_sizes: dict[str, float] = {}
        dup_wasted = 0.0
        for f in files:
            if f.hash:
                if f.hash in hash_sizes:
                    dup_wasted += f.size_mb
                else:
                    hash_sizes[f.hash] = f.size_mb
        zero_mb = sum(f.size_mb for f in files if f.size_bytes == 0)
        recoverable = dup_wasted + zero_mb
        if recoverable > 1:
            lines.append(f"🗑️ {format_size(recoverable * 1048576)} recoverable")
        # Delta vs last scan
        scan_entries = [e for e in self.history.entries if e["action"] == "scan"]
        if len(scan_entries) >= 2:
            prev = scan_entries[-2].get("metadata", {})
            pf, ps = prev.get("total_files"), prev.get("total_size_mb")
            if pf is not None:
                d_f = total_files - pf
                d_s = total_size - (ps or 0)
                lines.append(f"📈 vs last: {d_f:+d} files · {d_s:+.0f} MB")
        lines.append("")
        profile_cls = (
            "chaotic"
            if "Chaotic" in self._folder_profile
            else "mixed"
            if "Mixed" in self._folder_profile
            else ""
        )
        self.query_one("#profile-badge", Static).update(f"📊 Profile: {self._folder_profile}")
        badge = self.query_one("#profile-badge", Static)
        badge.remove_class("chaotic", "mixed")
        if profile_cls:
            badge.add_class(profile_cls)
        if self._drift_delta is not None:
            arrow = "↑" if self._drift_delta > 0.1 else "→" if self._drift_delta > 0.02 else "↓"
            lines.append(f"📈 Drift: {arrow} {self._drift_delta:.2f} vs last scan")
        categories = self.scan_result.category_counts or {}
        if not categories:
            for f in files:
                categories[f.category] = categories.get(f.category, 0) + 1
        lines.append("📂 Top Categories:")
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True)[:6]:
            bar_len = int((count / total_files) * 10)
            bar = "█" * bar_len + "░" * (10 - bar_len)
            lines.append(f"  {bar} {format_category(cat)}: {count}")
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
        dismissed = set(self.settings.dismissed_suggestions)
        cards: list[tuple[str, str, str, str]] = []

        def add(key, title, desc, btn):
            if key not in dismissed:
                cards.append((key, title, desc, btn))

        risky = [
            f
            for f in files
            if f.category in ("executable", "config")
            and f.extension in (".exe", ".bat", ".cmd", ".msi", ".sh", ".bin", ".appimage")
        ]
        if risky:
            add(
                "quarantine",
                "🛡️ Risky Files",
                f"{len(risky)} potentially dangerous files detected.",
                "Quarantine All",
            )
        categories = {f.category for f in files}
        if len(categories) >= 4 and len(files) > 20:
            add(
                "mapping",
                "📁 Disorganized Folder",
                f"{len(files)} files across {len(categories)} categories.",
                "Auto-Organize",
            )
        cutoff = datetime.now() - timedelta(days=90)
        old = [f for f in files if f.modified < cutoff]
        if old:
            add(
                "archive",
                "📦 Archive Opportunity",
                f"{len(old)} files older than 90 days.",
                "Preview Archive",
            )
        hashes: dict[str, int] = {}
        for f in files:
            if f.hash:
                hashes[f.hash] = hashes.get(f.hash, 0) + 1
        dupes = sum(1 for c in hashes.values() if c > 1)
        if dupes:
            add(
                "dupes",
                "🔄 Duplicates Found",
                f"{dupes} groups of identical files.",
                "Preview Duplicates",
            )
        if self._anomaly_paths:
            add(
                "anomalies",
                "🧠 ML Anomalies",
                f"{len(self._anomaly_paths)} unusual files detected.",
                "Review Anomalies",
            )
        try:
            lib_plans = build_librarian_plans(
                files[:LIB_CAP],
                self.config.target_path,
                self.settings.is_ignored,
                ml_engine=self.ml_engine,
            )
        except Exception:
            lib_plans = []
        if lib_plans:
            add(
                "librarian",
                "🎵 Media Librarian",
                f"{len(lib_plans)} files can be regrouped into collections.",
                "Preview",
            )
        # Teach-the-ML: surface the most uncertain files
        uncertain = sorted(
            [f for f in files if self._confidence_map.get(f.path, 1.0) < 0.5],
            key=lambda f: self._confidence_map.get(f.path, 0.0),
        )[:2]
        self._teach_targets = [f.path for f in uncertain]
        if uncertain:
            f0 = uncertain[0]
            add(
                "teach",
                "🎓 Teach the ML",
                f"Unsure about {f0.name} ({self._confidence_map.get(f0.path, 0.0):.0%}) — teach it.",
                "Teach",
            )
        self._habits = mine_habits(self.history.entries)
        for i, h in enumerate(self._habits[:2]):
            add(
                f"adopt-{i}",
                f"📚 Learned Habit ×{h['count']}",
                f"'{h['pattern'].split(':', 1)[1]}' files usually go to {h['dest']}.",
                "Adopt Rule",
            )
        top_cleanup = sorted(self._cleanup_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        if top_cleanup and top_cleanup[0][1] > 50:
            count = len([s for s in top_cleanup if s[1] > 50])
            add(
                "cleanup",
                "🧹 Smart Cleanup",
                f"{count} high-score cleanup candidates ready.",
                "Preview Cleanup",
            )
        if not cards:
            suggestions_list.mount(Static("✅ Folder looks clean! No work needed."))
            return
        for key, title, desc, btn_text in cards:
            card = Container(
                Static(title, classes="suggestion-card-title"),
                Static(desc, classes="suggestion-card-desc"),
                Horizontal(
                    Button(btn_text, classes=f"suggest-btn suggest-{key}", variant="primary"),
                    Button("✕", classes=f"sdis-btn sdis-{key}"),
                    classes="suggestion-card-actions",
                ),
                classes="suggestion-card",
            )
            suggestions_list.mount(card)

    def _preview_smart_mapping(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        base = self.config.target_path
        plans = []
        for f in self.scan_result.files:
            if self.settings.is_ignored(f.path):
                continue
            dest_dir = None
            for rule in self.settings.custom_rules:
                m = rule.get("match", {})
                if (
                    m.get("ext")
                    and f.extension.lower() == m["ext"]
                    or m.get("token")
                    and m["token"] in f.name.lower()
                ):
                    dest_dir = base / rule["dest"]
                    break
            if dest_dir is None:
                dest_dir = base / format_category(f.category)
            try:
                if Path(f.path).resolve().parent == dest_dir.resolve():
                    continue
            except Exception:
                pass
            plans.append(
                {
                    "action": "move",
                    "source": f.path,
                    "dest": str(dest_dir / f.name),
                    "dest_dir": dest_dir.name,
                    "dest_exists": dest_dir.exists(),
                }
            )
        if plans:
            self.push_screen(
                DryRunScreen(plans, title="📁 Auto-Organize Preview"),
                lambda c: self._execute_plans(plans, c),
            )
        else:
            self.notify("Folder is already organized.", severity="information")

    def _preview_duplicates(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        hash_map: dict[str, list[FileInfo]] = {}
        for f in self.scan_result.files:
            h = f.hash
            if h is None:
                try:
                    with open(f.path, "rb") as fh:
                        h = hashlib.md5(fh.read(1024 * 1024)).hexdigest()
                except Exception:
                    continue
            if h:
                hash_map.setdefault(h, []).append(f)
        plans = []
        for group in hash_map.values():
            if len(group) > 1:
                keep = max(group, key=lambda x: x.modified)
                for old in group:
                    if old is not keep:
                        plans.append(
                            {
                                "action": "delete",
                                "source": old.path,
                                "metadata": {"reason": f"duplicate of {keep.name}"},
                            }
                        )
        if plans:
            self.push_screen(
                DryRunScreen(plans, title="🔄 Duplicate Sweeper"),
                lambda c: self._execute_plans(plans, c),
            )
        else:
            self.notify("No duplicates found.", severity="information")

    def _preview_archive_old(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        self._build_plans_worker({"tool": "archive", "base": self.settings.archive_path})

    def _preview_smart_cleanup(self) -> None:
        if not self.scan_result:
            self.notify("No scan data.", severity="warning")
            return
        self._build_plans_worker({"tool": "cleanup", "top_n": "10"})

    def _quarantine_anomalies(self) -> None:
        if not self._anomaly_paths:
            self.notify("No anomalies to quarantine.", severity="information")
            return
        quarantine = Path(self.settings.quarantine_path).expanduser()
        plans = [
            {
                "action": "move",
                "source": path,
                "dest": str(quarantine / Path(path).name),
                "dest_dir": quarantine.name,
                "dest_exists": quarantine.exists(),
            }
            for path in self._anomaly_paths
        ]
        self.push_screen(
            DryRunScreen(plans, title="🛡️ Quarantine Anomalies"),
            lambda c: self._execute_plans(plans, c),
        )

    def _review_anomalies(self) -> None:
        if not self._anomaly_paths:
            self.notify("No anomalies detected.", severity="information")
            return
        self.show_only_anomalies = True
        self.notify(f"Showing {len(self._anomaly_paths)} anomalous files.", severity="information")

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

        def on_rename(new_name):
            if new_name and new_name != current:
                src = Path(self._highlighted_path)
                dest = self._unique_dest(src.parent / new_name)
                try:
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

        def handle_confirm(confirmed):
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
                        "delete", [str(src)], metadata={"safe_mode": False, "permanent": True}
                    )
                    self.notify("Deleted permanently.", severity="warning")
                self.run_scan(use_ml=False)
            except Exception as exc:
                self.notify(f"Delete failed: {exc}", severity="error")

        self.push_screen(ConfirmDeleteScreen(1, total_size, self.safe_mode), handle_confirm)

    def move_selected_to_category(self) -> None:
        if not self._highlighted_path or not self.scan_result:
            return
        file_info = next(
            (f for f in self.scan_result.files if f.path == self._highlighted_path), None
        )
        if not file_info:
            return
        cat_name = format_category(file_info.category)
        dest_dir = self.config.target_path / cat_name
        try:
            src = Path(self._highlighted_path)
            if src.resolve().parent == dest_dir.resolve():
                self.notify(
                    "File is already in the correct category folder.", severity="information"
                )
                return
            dest = self._unique_dest(dest_dir / file_info.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(self._highlighted_path, dest)
            self.history.add("move", [self._highlighted_path], [str(dest)])
            self.notify(f"Moved to {cat_name}/", title="Done")
            self.run_scan(use_ml=False)
        except Exception as exc:
            self.notify(f"Move failed: {exc}", severity="error")

    @staticmethod
    def _unique_dest(dest: Path) -> Path:
        if not dest.exists():
            return dest
        stem, suffix, counter = dest.stem, dest.suffix, 1
        while True:
            candidate = dest.with_name(f"{stem} ({counter}){suffix}")
            if not candidate.exists():
                return candidate
            counter += 1

    def _open_file(self, path) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except Exception as exc:
            self.notify(f"Cannot open: {exc}", severity="error")

    def _reveal_file(self, path) -> None:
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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="shelvr",
        description="The Intelligent File Butler — AI-powered file organizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Environment Variables:\nSHELVR_PATH         Target directory to scan (default: ~/Downloads)\nSHELVR_SAFE_MODE    Default safe mode (default: true)\nSHELVR_LOG_LEVEL    Logging level (default: INFO)\nSHELVR_HASHING      Enable file hashing (default: false)\n"
        ),
    )
    parser.add_argument("--kaggle", action="store_true", help="Prefer Kaggle for model download")
    parser.add_argument("--path", type=Path, help="Directory to scan (overrides SHELVR_PATH)")
    parser.add_argument(
        "--download-models", action="store_true", help="Download ML models and exit"
    )
    parser.add_argument("--ml", action="store_true", help="Use ML categorization on startup")
    parser.add_argument("--version", action="version", version="%(prog)s 2.0.0")
    return parser.parse_args(argv)


def main(argv=None) -> int:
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
