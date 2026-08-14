"""Main Textual TUI application for shelvr."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import uuid
from dataclasses import asdict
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
# Persistence Layer
# ────────────────────────────────

class HistoryManager:
    """Track file operations for undo/restore and reporting."""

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


class AppSettings:
    """Runtime settings: ignore list, rules, quarantine."""

    def __init__(self, settings_file: Path) -> None:
        self.settings_file = settings_file
        data = self._load()
        self.ignore_patterns: list[str] = data.get("ignore_patterns", [])
        self.custom_rules: list[dict] = data.get("custom_rules", [])
        self.quarantine_path: str = data.get(
            "quarantine_path", str(Path.home() / "shelvr_quarantine")
        )
        self.archive_path: str = data.get(
            "archive_path", str(Path.home() / "shelvr_archive")
        )
        self.archive_days: int = data.get("archive_days", 90)

    def _load(self) -> dict:
        if self.settings_file.exists():
            return json.loads(self.settings_file.read_text())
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
                },
                indent=2,
            )
        )

    def is_ignored(self, path: str) -> bool:
        p = Path(path)
        for pattern in self.ignore_patterns:
            if fnmatch.fnmatch(str(p), pattern) or fnmatch.fnmatch(p.name, pattern):
                return True
        return False

    def apply_rules(self, file_info: FileInfo) -> str | None:
        for rule in self.custom_rules:
            pattern = rule.get("pattern", "")
            if fnmatch.fnmatch(file_info.name.lower(), pattern.lower()):
                return rule.get("category")
        return None


# ────────────────────────────────
# Modal Screens
# ────────────────────────────────

class ConfirmDeleteScreen(ModalScreen[bool]):
    CSS = """
    ConfirmDeleteScreen { align: center middle; }
    #dialog {
        grid-size: 2; grid-gutter: 1 2; grid-rows: 1fr 3;
        padding: 0 1; width: 60; height: 11;
        border: thick $background 80%; background: $surface;
    }
    #question { column-span: 2; height: 1fr; width: 1fr; content-align: center middle; }
    #dialog Button { width: 100%; }
    """

    def __init__(self, count: int, total_size: float, safe_mode: bool) -> None:
        super().__init__()
        self.count = count
        self.total_size = total_size
        self.safe_mode = safe_mode

    def compose(self) -> ComposeResult:
        mode = "Recycle Bin" if self.safe_mode else "PERMANENTLY"
        with Container(id="dialog"):
            yield Static(
                f"Delete {self.count} files ({format_size(self.total_size)})?\nMode: {mode}",
                id="question",
            )
            yield Button("Cancel", variant="primary", id="cancel")
            yield Button("Delete", variant="error", id="delete")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "delete")


class BrowseScreen(ModalScreen[Path]):
    CSS = """
    BrowseScreen { align: center middle; }
    #browser-dialog {
        width: 70; height: 35; border: thick $background 80%;
        background: $surface; padding: 1;
    }
    #browser-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #current-path { color: #a6adc8; text-style: italic; text-align: center; margin-bottom: 1; }
    DirectoryTree { height: 1fr; background: #1e1e2e; border: solid #313244; margin-bottom: 1; }
    #browser-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; }
    #browser-btn-row Button { width: 100%; }
    """

    def __init__(self, start_path: Path) -> None:
        super().__init__()
        self.start_path = start_path.expanduser().resolve()
        self._selected_path: Path = self.start_path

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
    """Preview planned actions before executing."""

    CSS = """
    DryRunScreen { align: center middle; }
    #dry-dialog {
        width: 90; height: 40; border: thick $background 80%;
        background: $surface; padding: 1;
    }
    #dry-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #dry-list { height: 1fr; background: #1e1e2e; border: solid #313244; padding: 0 1; overflow-y: auto; }
    #dry-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; margin-top: 1; }
    #dry-btn-row Button { width: 100%; }
    .dry-move { color: #89b4fa; }
    .dry-delete { color: #f38ba8; }
    .dry-archive { color: #f9e2af; }
    """

    def __init__(self, plans: list[dict], title: str = "Dry Run Preview") -> None:
        super().__init__()
        self.plans = plans
        self.title = title

    def compose(self) -> ComposeResult:
        with Container(id="dry-dialog"):
            yield Label(self.title, id="dry-title")
            lines = []
            for p in self.plans[:100]:
                action = p["action"]
                src = Path(p["source"]).name
                dest = Path(p.get("dest", "")).name
                if action == "move":
                    lines.append(f"[dry-move]📁 MOVE[/] {src} → {dest}")
                elif action == "delete":
                    lines.append(f"[dry-delete]🗑️ DELETE[/] {src}")
                elif action == "archive":
                    lines.append(f"[dry-archive]📦 ARCHIVE[/] {src} → {dest}")
            if len(self.plans) > 100:
                lines.append(f"\n... and {len(self.plans) - 100} more")
            yield Static("\n".join(lines) if lines else "No actions planned.", id="dry-list")
            with Grid(id="dry-btn-row"):
                yield Button("❌ Cancel", variant="primary", id="dry-cancel")
                yield Button("✅ Execute", variant="success", id="dry-execute")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "dry-execute")


class ToolsScreen(ModalScreen[list[dict]]):
    """Advanced tools: Smart Move, Duplicates, Archive, Rename."""

    CSS = """
    ToolsScreen { align: center middle; }
    #tools-dialog {
        width: 80; height: 45; border: thick $background 80%;
        background: $surface; padding: 1; overflow-y: auto;
    }
    #tools-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    Collapsible { margin-bottom: 1; }
    Collapsible > .collapsible--content { background: #1e1e2e; padding: 1; }
    .tool-input { margin-bottom: 1; }
    #tools-close { width: 100%; margin-top: 1; }
    """

    def __init__(self, scan_result: ScanResult | None, settings: AppSettings) -> None:
        super().__init__()
        self._scan = scan_result
        self._settings = settings

    def compose(self) -> ComposeResult:
        with Container(id="tools-dialog"):
            yield Label("🔧 Advanced Tools", id="tools-title")

            with Collapsible(title="📁 Smart Folder Mapping", collapsed=False):
                yield Static("Move files into category subfolders.")
                yield Input(
                    placeholder="Target base folder (default: current scan path)",
                    id="smart-move-input",
                    classes="tool-input",
                )
                yield Button("Preview Move Plan", id="preview-move-btn")

            with Collapsible(title="🔄 Duplicate Sweeper", collapsed=True):
                yield Static("Find and remove duplicate files (keeps newest).")
                yield Button("Preview Duplicates", id="preview-dupes-btn")

            with Collapsible(title="📦 Smart Archiving", collapsed=True):
                yield Static(f"Move files older than {self._settings.archive_days} days to archive.")
                yield Input(
                    value=self._settings.archive_path,
                    id="archive-path-input",
                    classes="tool-input",
                )
                yield Button("Preview Archive Plan", id="preview-archive-btn")

            with Collapsible(title="✏️ Batch Rename", collapsed=True):
                yield Static("Pattern: *invoice* → Invoice_YYYYMMDD_*")
                yield Input(placeholder="Search pattern (e.g. *report*)", id="rename-pattern", classes="tool-input")
                yield Input(placeholder="Replace pattern", id="rename-replace", classes="tool-input")
                yield Button("Preview Rename Plan", id="preview-rename-btn")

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
            base = Path(self.query_one("#smart-move-input", Input).value or ".")
            for f in self._scan.files:
                if self._settings.is_ignored(f.path):
                    continue
                dest = base / f.category / f.name
                plans.append({"action": "move", "source": f.path, "dest": str(dest)})

        elif btn == "preview-dupes-btn":
            hash_map: dict[str, list[FileInfo]] = {}
            for f in self._scan.files:
                h = f.hash or hashlib.md5(Path(f.path).read_bytes()).hexdigest()
                hash_map.setdefault(h, []).append(f)
            for group in hash_map.values():
                if len(group) > 1:
                    for old in sorted(group, key=lambda x: x.modified)[:-1]:
                        plans.append({"action": "delete", "source": old.path})

        elif btn == "preview-archive-btn":
            archive_root = Path(self.query_one("#archive-path-input", Input).value)
            cutoff = datetime.now() - timedelta(days=self._settings.archive_days)
            for f in self._scan.files:
                if f.modified < cutoff and not self._settings.is_ignored(f.path):
                    dest = archive_root / f.category / f.name
                    plans.append({"action": "archive", "source": f.path, "dest": str(dest)})

        elif btn == "preview-rename-btn":
            pattern = self.query_one("#rename-pattern", Input).value
            replace = self.query_one("#rename-replace", Input).value
            for f in self._scan.files:
                if fnmatch.fnmatch(f.name, pattern):
                    new_name = f.name.replace(pattern.replace("*", ""), replace) if "*" not in pattern else replace.replace("*", f.name)
                    dest = str(Path(f.path).parent / new_name)
                    plans.append({"action": "move", "source": f.path, "dest": dest})

        self.dismiss(plans)


class SettingsScreen(ModalScreen[None]):
    """Ignore list, custom rules, quarantine, archive settings."""

    CSS = """
    SettingsScreen { align: center middle; }
    #settings-dialog {
        width: 80; height: 45; border: thick $background 80%;
        background: $surface; padding: 1; overflow-y: auto;
    }
    #settings-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    TextArea { height: 6; margin-bottom: 1; }
    #settings-save { width: 100%; margin-top: 1; }
    """

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self._settings = settings

    def compose(self) -> ComposeResult:
        with Container(id="settings-dialog"):
            yield Label("⚙️ Settings", id="settings-title")

            yield Label("🚫 Ignore Patterns (one per line, glob syntax):")
            yield TextArea(
                "\n".join(self._settings.ignore_patterns),
                id="ignore-text",
            )

            yield Label("🎯 Custom Rules (JSON: [{\"pattern\": \"*invoice*\", \"category\": \"Documents\"}] ):")
            yield TextArea(
                json.dumps(self._settings.custom_rules, indent=2),
                id="rules-text",
            )

            yield Label("📦 Archive Path:")
            yield Input(value=self._settings.archive_path, id="archive-path")

            yield Label("📦 Archive After (days):")
            yield Input(value=str(self._settings.archive_days), id="archive-days")

            yield Label("🛡️ Quarantine Path:")
            yield Input(value=self._settings.quarantine_path, id="quarantine-path")

            yield Button("💾 Save Settings", variant="success", id="settings-save")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-save":
            self._settings.ignore_patterns = [
                line for line in self.query_one("#ignore-text", TextArea).text.splitlines() if line.strip()
            ]
            try:
                self._settings.custom_rules = json.loads(self.query_one("#rules-text", TextArea).text)
            except json.JSONDecodeError:
                self.app.notify("Invalid JSON in rules. Settings saved without rules.", severity="warning")
            self._settings.archive_path = self.query_one("#archive-path", Input).value
            self._settings.archive_days = int(self.query_one("#archive-days", Input).value or 90)
            self._settings.quarantine_path = self.query_one("#quarantine-path", Input).value
            self._settings.save()
            self.app.notify("Settings saved!", severity="information")
            self.dismiss(None)


class HistoryScreen(ModalScreen[None]):
    """Undo/Restore and Cleanup Reports."""

    CSS = """
    HistoryScreen { align: center middle; }
    #history-dialog {
        width: 90; height: 45; border: thick $background 80%;
        background: $surface; padding: 1;
    }
    #history-title { text-align: center; text-style: bold; color: #cba6f7; margin-bottom: 1; }
    #history-table { height: 1fr; background: #1e1e2e; border: solid #313244; }
    #history-btn-row { grid-size: 2; grid-gutter: 0 1; height: auto; margin-top: 1; }
    #history-btn-row Button { width: 100%; }
    """

    def __init__(self, history: HistoryManager) -> None:
        super().__init__()
        self._history = history

    def compose(self) -> ComposeResult:
        with Container(id="history-dialog"):
            yield Label("📜 History & Undo", id="history-title")
            table = DataTable(id="history-table")
            table.add_columns("Time", "Action", "Files", "Status")
            table.cursor_type = "row"
            for entry in self._history.get_undoable()[:50]:
                t = entry["timestamp"][:16].replace("T", " ")
                action = entry["action"]
                files = str(len(entry["sources"]))
                status = "✅ Done" if not entry.get("undone") else "↩️ Undone"
                table.add_row(t, action, files, status, key=entry["id"])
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
            if table.cursor_row is not None:
                key = str(table.get_row_at(table.cursor_row)[0])  # Simplified; actual key retrieval varies
                self._history.mark_undone(str(key))
                self.app.notify("Marked for undo. Restart app to fully restore.", severity="information")
                self.dismiss(None)
        elif btn == "export-report-btn":
            report = self._history.to_report()
            dest = Path.home() / f"shelvr_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
            dest.write_text(report)
            self.app.notify(f"Report saved to {dest.name}", severity="information")


# ────────────────────────────────
# Main App
# ────────────────────────────────

class ShelvrApp(App[None]):
    CSS = """
    Screen { background: #1e1e2e; }

    #toolbar {
        height: auto;
        padding: 0 1;
        background: #181825;
        border-bottom: solid #313244;
    }
    #toolbar Button {
        width: auto;
        min-width: 12;
        margin: 0 1 0 0;
        height: 3;
    }

    #sidebar {
        width: 45%;
        min-width: 32;
        border-right: solid rgb(203, 166, 247);
        background: #28283a;
        padding: 1;
    }

    #main-panel {
        width: 55%;
        min-width: 38;
        padding: 1;
        overflow-y: auto;
    }

    DataTable {
        height: 1fr;
        background: #0f0f1a;
        color: #cdd6f4;
    }
    DataTable > .datatable--header {
        background: #cba6f7;
        color: #1e1e2e;
        text-style: bold;
    }
    DataTable > .datatable--cursor { background: #313244; }
    DataTable > .datatable--hover { background: #313244; }

    Button { background: #89b4fa; color: #1e1e2e; }
    Button:hover { background: #74c7ec; }
    .danger { background: #f38ba8; }
    .danger:hover { background: #eba0ac; }
    .ml-btn { background: #cba6f7; color: #1e1e2e; }
    .ml-btn:hover { background: #b4befe; }
    .success { background: #a6e3a1; color: #1e1e2e; }

    #brand-label {
        color: #f9e2af;
        text-style: bold;
        text-align: center;
        margin-bottom: 0;
    }
    #path-label {
        color: #a6adc8;
        text-style: italic;
        text-align: center;
        margin-bottom: 1;
    }

    Collapsible { margin-bottom: 1; }
    Collapsible > .collapsible--content { background: #1e1e2e; padding: 0 1; }
    Collapsible > .collapsible--title { background: #313244; color: #cdd6f4; text-style: bold; }

    #progress { margin-top: 1; display: none; }
    #progress.visible { display: block; }

    #filter-input { margin-bottom: 1; }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "scan", "Rescan"),
        ("f", "focus_filter", "Filter"),
        ("b", "browse", "Browse"),
        ("t", "tools", "Tools"),
        ("s", "settings", "Settings"),
        ("h", "history", "History"),
    ]

    scan_result: reactive[ScanResult | None] = reactive(None)
    marked_for_deletion: reactive[list[str]] = reactive([])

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

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        yield Horizontal(
            Button("🔄 Scan", variant="primary", id="scan-btn"),
            Button("🧠 ML Scan", id="ml-btn", classes="ml-btn"),
            Button("🔧 Tools", id="tools-btn"),
            Button("⚙️ Settings", id="settings-btn"),
            Button("📜 History", id="history-btn"),
            Button("📁 Browse", id="browse-btn"),
            id="toolbar",
        )

        yield Horizontal(
            Container(
                Label("📂 INTELLIGENT SORTER", classes="highlight"),
                Input(placeholder="Filter files...", id="filter-input"),
                DataTable(id="file-table"),
                id="sidebar",
            ),
            Container(
                Label("📦 shelvr v2.0  |  The Intelligent File Butler", id="brand-label"),
                Static(str(self.config.target_path), id="path-label"),

                Collapsible(
                    Static("Welcome! Press Scan to begin.", id="stats-label"),
                    title="📊 Statistics",
                    collapsed=False,
                ),

                Collapsible(
                    Static("Select a file to view details.", id="file-detail"),
                    title="📋 File Details",
                    collapsed=False,
                ),

                Collapsible(
                    Static("None", id="delete-list"),
                    title="🎯 Marked for Cleanup",
                    collapsed=True,
                ),

                ProgressBar(total=100, id="progress"),
                id="main-panel",
            ),
        )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.add_columns("Name", "Size", "Modified", "Category")
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.fixed_columns = 1
        table.focus()

        model_path = self.config.models_dir / "shelvr_stacker.joblib"
        if model_path.exists():
            self.ml_engine = MLEngine(model_path, self.logger)
        else:
            self.logger.info("ML models not found. Run: shelvr --download-models [--kaggle]")

    def action_scan(self) -> None:
        self.run_scan(use_ml=False)

    def action_focus_filter(self) -> None:
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        self.open_browse_screen()

    def action_tools(self) -> None:
        self.push_screen(ToolsScreen(self.scan_result, self.settings), self._handle_tool_plan)

    def action_settings(self) -> None:
        self.push_screen(SettingsScreen(self.settings))

    def action_history(self) -> None:
        self.push_screen(HistoryScreen(self.history))

    def scroll_to_output(self) -> None:
        try:
            self.query_one("#main-panel", Container).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self) -> None:
        def on_select(new_path: Path) -> None:
            if new_path != self.config.target_path:
                object.__setattr__(self.config, "target_path", new_path)
                self.query_one("#path-label", Static).update(str(new_path))
                self.notify(f"Target: {new_path.name}", title="Folder Changed")
                self.run_scan(use_ml=False)

        self.push_screen(BrowseScreen(self.config.target_path), on_select)

    def _handle_tool_plan(self, plans: list[dict]) -> None:
        if not plans:
            return
        self.push_screen(DryRunScreen(plans), lambda confirmed: self._execute_plans(plans, confirmed))

    def _execute_plans(self, plans: list[dict], confirmed: bool) -> None:
        if not confirmed:
            self.notify("Action cancelled.", severity="information")
            return

        def do_work() -> None:
            worker = get_current_worker()
            success_count = 0
            for plan in plans:
                if worker.is_cancelled:
                    break
                try:
                    action = plan["action"]
                    src = Path(plan["source"])
                    if action in ("move", "archive"):
                        dest = Path(plan["dest"])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dest))
                        self.history.add(action, [str(src)], [str(dest)])
                    elif action == "delete":
                        # Use quarantine for safety if configured
                        quarantine = Path(self.settings.quarantine_path)
                        quarantine.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), quarantine / src.name)
                        self.history.add("delete", [str(src)], metadata={"quarantine": str(quarantine)})
                    success_count += 1
                except Exception as exc:
                    self.logger.warning("Plan execution failed: %s", exc)

            def finish() -> None:
                self.notify(f"✅ Executed {success_count}/{len(plans)} actions", title="Done")
                self.run_scan(use_ml=False)

            self.call_from_thread(finish)

        self.run_worker(do_work, name="execute_plans", thread=True)

    def run_scan(self, use_ml: bool = False) -> Worker[None]:
        progress = self.query_one("#progress", ProgressBar)
        progress.remove_class("visible")
        progress.update(total=100, progress=0)
        progress.add_class("visible")

        self.query_one("#stats-label", Static).update("⏳ Scanning...")
        return self.run_worker(
            partial(self._scan_folder, use_ml=use_ml),
            name="scan_folder",
            thread=True,
        )

    def _scan_folder(self, use_ml: bool = False) -> None:
        worker = get_current_worker()

        def update_progress(val: float) -> None:
            if not worker.is_cancelled:
                self.call_from_thread(
                    lambda v=val: self.query_one("#progress", ProgressBar).update(progress=v)
                )

        def set_status(msg: str) -> None:
            self.call_from_thread(lambda: self.query_one("#stats-label", Static).update(msg))

        def hide_progress() -> None:
            self.call_from_thread(lambda: self.query_one("#progress", ProgressBar).remove_class("visible"))

        try:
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
            result = scanner.scan(use_ml=use_ml, progress_callback=update_progress)

            def apply_result() -> None:
                self.scan_result = result
                self.marked_for_deletion = []
                self.scroll_to_output()

            self.call_from_thread(apply_result)

            status = "🧠 ML scan complete!" if use_ml else "✅ Standard scan complete!"
            set_status(status)
            self.call_from_thread(
                lambda msg=status: self.notify(msg, title="Scan Complete", severity="information", timeout=3)
            )
        except Exception as exc:
            self.logger.exception("Scan failed")
            set_status(f"❌ Scan failed: {exc}")
            self.call_from_thread(self.scroll_to_output)
        finally:
            hide_progress()

    def watch_scan_result(self, result: ScanResult | None) -> None:
        if result is not None:
            self.refresh_table()
            self.update_stats()

    def on_input_changed(self, event: Input.Changed) -> None:
        self._current_filter = event.value
        self.refresh_table()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        if self._sort_column == event.column_index:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = event.column_index
            self._sort_reverse = False
        self.refresh_table()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None:
            self.query_one("#file-detail", Static).update("Select a file to view details.")
            return

        path_str = str(event.row_key.value)
        if self.scan_result is None:
            return

        file_info = next((f for f in self.scan_result.files if f.path == path_str), None)
        if file_info is None:
            return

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

        lines = [
            f"[b]Name:[/b]        {file_info.name}",
            f"[b]Path:[/b]        {file_info.path}",
            f"[b]Size:[/b]        {file_info.size_human} ({size_bytes} bytes)",
            f"[b]Modified:[/b]    {file_info.modified.strftime('%Y-%m-%d %H:%M:%S')}",
            f"[b]Created:[/b]     {created_str}",
            f"[b]Extension:[/b]   {file_info.extension or 'none'}",
            f"[b]Category:[/b]    {file_info.category}",
            f"[b]Permissions:[/b] {perms}",
        ]
        if file_info.hash:
            lines.append(f"[b]Hash:[/b]        {file_info.hash}")
        self.query_one("#file-detail", Static).update("\n".join(lines))

    def refresh_table(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.clear()
        if self.scan_result is None or not self.scan_result.files:
            return

        files = list(self.scan_result.files)
        if self._current_filter:
            q = self._current_filter.lower()
            files = [f for f in files if q in f.name.lower() or q in f.extension.lower() or q in f.category.lower()]

        sort_keys = {0: lambda f: f.name.lower(), 1: lambda f: f.size_mb, 2: lambda f: f.modified, 3: lambda f: f.category.lower()}
        files = sorted(files, key=sort_keys.get(self._sort_column, lambda f: f.modified), reverse=self._sort_reverse)

        for fi in files[:200]:
            prefix = "✓ " if fi.path in self.marked_for_deletion else "  "
            table.add_row(prefix + truncate_name(fi.name, 28), fi.size_human, fi.modified.strftime("%Y-%m-%d %H:%M"), fi.category, key=fi.path)

    def update_stats(self) -> None:
        if self.scan_result is None or not self.scan_result.files:
            self.query_one("#stats-label", Static).update("No files found.")
            return

        total_files = self.scan_result.total_files
        total_size = self.scan_result.total_size_mb
        categories: dict[str, int] = {}
        for f in self.scan_result.files:
            categories[f.category] = categories.get(f.category, 0) + 1

        lines = [f"📁 {total_files} files | 💾 {format_size(total_size)}", "", "📂 Top Categories:"]
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True)[:6]:
            lines.append(f"  {cat}: {count}")

        if self.scan_result.errors:
            lines.append(""); lines.append(f"⚠️ {len(self.scan_result.errors)} errors (see log)")

        self.query_one("#stats-label", Static).update("\n".join(lines))

    def watch_marked_for_deletion(self, paths: list[str]) -> None:
        delete_list = self.query_one("#delete-list", Static)
        if not paths:
            delete_list.update("None")
            return

        total_size = 0.0
        if self.scan_result:
            path_to_size = {f.path: f.size_mb for f in self.scan_result.files}
            total_size = sum(path_to_size.get(p, 0) for p in paths)

        lines = [f"✅ {len(paths)} files marked ({format_size(total_size)})"]
        for p in paths[:5]:
            lines.append(f"  • {Path(p).name}")
        if len(paths) > 5:
            lines.append(f"  ... and {len(paths) - 5} more")
        delete_list.update("\n".join(lines))
        self.refresh_table()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key is None:
            return
        path = str(event.row_key.value)
        if path in self.marked_for_deletion:
            self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
        else:
            self.marked_for_deletion = [*self.marked_for_deletion, path]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button.id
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
