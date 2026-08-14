"""Main Textual TUI application for shelvr."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Container, Grid, Horizontal
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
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
)
from textual.worker import Worker, get_current_worker

from shelvr.categorizer import MLEngine
from shelvr.config import Config
from shelvr.downloader import ModelDownloader
from shelvr.scanner import FileScanner, ScanResult
from shelvr.utils import format_size, setup_logging, truncate_name


class ConfirmDeleteScreen(ModalScreen[bool]):
    """Modal confirmation screen before deleting files."""

    CSS = """
    ConfirmDeleteScreen {
        align: center middle;
    }
    #dialog {
        grid-size: 2;
        grid-gutter: 1 2;
        grid-rows: 1fr 3;
        padding: 0 1;
        width: 60;
        height: 11;
        border: thick $background 80%;
        background: $surface;
    }
    #question {
        column-span: 2;
        height: 1fr;
        width: 1fr;
        content-align: center middle;
    }
    #dialog Button {
        width: 100%;
    }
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
        if event.button.id == "delete":
            self.dismiss(True)
        else:
            self.dismiss(False)


class BrowseScreen(ModalScreen[Path]):
    """Modal folder browser to select a new scan target."""

    CSS = """
    BrowseScreen {
        align: center middle;
    }
    #browser-dialog {
        width: 70;
        height: 35;
        border: thick $background 80%;
        background: $surface;
        padding: 1;
    }
    #browser-title {
        text-align: center;
        text-style: bold;
        color: #cba6f7;
        margin-bottom: 1;
    }
    #current-path {
        color: #a6adc8;
        text-style: italic;
        text-align: center;
        margin-bottom: 1;
    }
    DirectoryTree {
        height: 1fr;
        background: #1e1e2e;
        border: solid #313244;
        margin-bottom: 1;
    }
    #browser-btn-row {
        grid-size: 2;
        grid-gutter: 0 1;
        height: auto;
    }
    #browser-btn-row Button {
        width: 100%;
    }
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
        tree = self.query_one(DirectoryTree)
        tree.focus()

    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._selected_path = event.path
        self.query_one("#current-path", Static).update(str(event.path))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "browser-select":
            self.dismiss(self._selected_path)
        else:
            self.dismiss(self.start_path)


class ShelvrApp(App[None]):
    """The main shelvr TUI application."""

    CSS = """
    Screen { background: #1e1e2e; }

    #sidebar {
        width: 40%;
        min-width: 30;
        border: solid rgb(203, 166, 247);
        background: #28283a;
        padding: 1;
    }

    #main-panel {
        width: 60%;
        min-width: 35;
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

    DataTable > .datatable--cursor {
        background: #313244;
    }

    DataTable > .datatable--hover {
        background: #313244;
    }

    Button {
        background: #89b4fa;
        color: #1e1e2e;
        width: 100%;
        min-width: 0;
        margin: 0;
        height: 3;
    }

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

    .highlight {
        color: #89b4fa;
        text-style: bold underline;
        margin-bottom: 1;
    }

    .footer-brand {
        color: #a6adc8;
        text-style: italic;
        text-align: center;
        margin-top: 1;
    }

    #stats-label {
        color: #cdd6f4;
        height: auto;
    }

    #file-detail {
        color: #cdd6f4;
        height: auto;
        max-height: 9;
        overflow-y: auto;
        padding: 0 1;
        margin: 1 0;
        background: #181825;
    }

    #delete-list {
        color: #f38ba8;
        height: auto;
    }

    #progress {
        margin-top: 1;
        display: none;
    }

    #progress.visible {
        display: block;
    }

    #filter-input {
        margin-bottom: 1;
    }

    Switch {
        margin: 1 0;
    }

    .button-row {
        grid-size: 2;
        grid-gutter: 0 1;
        height: auto;
        margin: 0 0 1 0;
    }

    .scan-row {
        grid-size: 2;
        grid-gutter: 0 1;
        height: auto;
        margin: 0 0 1 0;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "scan", "Rescan"),
        ("f", "focus_filter", "Filter"),
        ("b", "browse", "Browse Folder"),
    ]

    scan_result: reactive[ScanResult | None] = reactive(None)
    marked_for_deletion: reactive[list[str]] = reactive([])

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self.config = config or Config.from_env()
        self.logger = setup_logging(self.config.log_level)
        self.scanner: FileScanner | None = None
        self.ml_engine: MLEngine | None = None
        self._current_filter: str = ""
        self._sort_column: int = 2
        self._sort_reverse: bool = True

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Container(
            Label("📦 shelvr v2.0  |  The Intelligent File Butler", id="brand-label"),
            Static(str(self.config.target_path), id="path-label"),
            Horizontal(
                Container(
                    Label("📂 INTELLIGENT SORTER", classes="highlight"),
                    Input(
                        placeholder="Filter files (name, ext, category)...",
                        id="filter-input",
                    ),
                    Label("🔒 Safe Mode (Recycle Bin)"),
                    Switch(
                        value=self.config.safe_mode_default,
                        id="safe-mode",
                    ),
                    Grid(
                        Button("🔄 Scan", variant="primary", id="scan-btn"),
                        Button("🧠 ML Auto-Sort", id="ml-btn", classes="ml-btn"),
                        classes="scan-row",
                    ),
                    DataTable(id="file-table"),
                    id="sidebar",
                ),
                Container(
                    Label("📊 DASHBOARD", classes="highlight"),
                    Static(
                        "Welcome to shelvr! Press [b]Scan[/b] to begin.",
                        id="stats-label",
                    ),
                    Rule(),
                    Label("📋 File Details", classes="highlight"),
                    Static("Select a file to view details.", id="file-detail"),
                    Rule(),
                    Label("🎯 Marked for Cleanup:", classes="highlight"),
                    Static("None", id="delete-list"),
                    Rule(),
                    Grid(
                        Button("📋 Select Old (>30d)", id="select-old-btn"),
                        Button(
                            "🗑️ Delete Marked", variant="error", id="delete-btn", classes="danger"
                        ),
                        classes="button-row",
                    ),
                    Grid(
                        Button("📤 Export CSV", id="export-btn", classes="success"),
                        Button("🔍 Find Duplicates", id="dupes-btn", classes="ml-btn"),
                        classes="button-row",
                    ),
                    Grid(
                        Button("📁 Browse Folder", id="browse-btn"),
                        classes="button-row",
                    ),
                    ProgressBar(total=100, id="progress"),
                    Label("🏷️ shelvr · Built with ❤️ by Samuel.K", classes="footer-brand"),
                    id="main-panel",
                ),
            ),
        )
        yield Footer()

    def on_mount(self) -> None:
        """Initialize UI components and ML engine if models exist."""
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
        """Keyboard shortcut to scan."""
        self.run_scan(use_ml=False)

    def action_focus_filter(self) -> None:
        """Keyboard shortcut to focus filter input."""
        self.query_one("#filter-input", Input).focus()

    def action_browse(self) -> None:
        """Keyboard shortcut to open folder browser."""
        self.open_browse_screen()

    def scroll_to_output(self) -> None:
        """Snap the main panel scroll to the top so dashboard output is visible."""
        try:
            self.query_one("#main-panel", Container).scroll_home(animate=False)
        except Exception:
            pass

    def open_browse_screen(self) -> None:
        """Open the folder browser modal."""
        def on_folder_selected(new_path: Path) -> None:
            if new_path != self.config.target_path:
                object.__setattr__(self.config, "target_path", new_path)
                self.query_one("#path-label", Static).update(str(new_path))
                self.notify(
                    f"Target set to [b]{new_path.name}[/b]",
                    title="Folder Changed",
                    severity="information",
                )
                self.run_scan(use_ml=False)

        self.push_screen(
            BrowseScreen(self.config.target_path),
            on_folder_selected,
        )

    def run_scan(self, use_ml: bool = False) -> Worker[None]:
        """Trigger an asynchronous scan."""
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
        """Perform the actual scan in a background worker thread."""
        worker = get_current_worker()

        def update_progress(val: float) -> None:
            if not worker.is_cancelled:
                self.call_from_thread(
                    lambda v=val: self.query_one("#progress", ProgressBar).update(progress=v)
                )

        def set_status(msg: str) -> None:
            self.call_from_thread(
                lambda: self.query_one("#stats-label", Static).update(msg)
            )

        def hide_progress() -> None:
            self.call_from_thread(
                lambda: self.query_one("#progress", ProgressBar).remove_class("visible")
            )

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
            result = scanner.scan(
                use_ml=use_ml,
                progress_callback=update_progress,
            )

            def apply_result() -> None:
                self.scan_result = result
                self.marked_for_deletion = []
                self.scroll_to_output()

            self.call_from_thread(apply_result)

            status = "🧠 ML scan complete!" if use_ml else "✅ Standard scan complete!"
            set_status(status)
            self.call_from_thread(
                lambda msg=status: self.notify(
                    msg, title="Scan Complete", severity="information", timeout=3
                )
            )
        except FileNotFoundError as exc:
            set_status(f"❌ {exc}")
            self.call_from_thread(self.scroll_to_output)
        except PermissionError as exc:
            set_status(f"❌ Permission denied: {exc}")
            self.call_from_thread(self.scroll_to_output)
        except Exception as exc:
            self.logger.exception("Scan failed")
            set_status(f"❌ Scan failed: {exc}")
            self.call_from_thread(self.scroll_to_output)
        finally:
            hide_progress()

    def watch_scan_result(self, result: ScanResult | None) -> None:
        """React to scan result changes."""
        if result is not None:
            self.refresh_table()
            self.update_stats()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Real-time fuzzy filter across name, extension, and category."""
        self._current_filter = event.value
        self.refresh_table()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        """Sort table by clicked column."""
        if self._sort_column == event.column_index:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = event.column_index
            self._sort_reverse = False
        self.refresh_table()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Display file metadata in the detail panel on cursor movement."""
        if event.row_key is None:
            self.query_one("#file-detail", Static).update("Select a file to view details.")
            return

        path_str = str(event.row_key.value)
        if self.scan_result is None:
            return

        file_info = next((f for f in self.scan_result.files if f.path == path_str), None)
        if file_info is None:
            return

        size_bytes = "?"
        created_str = "N/A"
        perms = "???"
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
        """Refresh the DataTable with current scan results, filter, and sort."""
        table = self.query_one("#file-table", DataTable)
        table.clear()

        if self.scan_result is None or not self.scan_result.files:
            return

        files = list(self.scan_result.files)

        if self._current_filter:
            query = self._current_filter.lower()
            files = [
                f for f in files
                if query in f.name.lower()
                or query in f.extension.lower()
                or query in f.category.lower()
            ]

        sort_keys = {
            0: lambda f: f.name.lower(),
            1: lambda f: f.size_mb,
            2: lambda f: f.modified,
            3: lambda f: f.category.lower(),
        }
        key_func = sort_keys.get(self._sort_column, lambda f: f.modified)
        files = sorted(files, key=key_func, reverse=self._sort_reverse)

        for file_info in files[:200]:
            is_marked = file_info.path in self.marked_for_deletion
            prefix = "✓ " if is_marked else "  "
            table.add_row(
                prefix + truncate_name(file_info.name, 28),
                file_info.size_human,
                file_info.modified.strftime("%Y-%m-%d %H:%M"),
                file_info.category,
                key=file_info.path,
            )

    def update_stats(self) -> None:
        """Update the statistics panel."""
        if self.scan_result is None or not self.scan_result.files:
            self.query_one("#stats-label", Static).update("No files found.")
            return

        total_files = self.scan_result.total_files
        total_size = self.scan_result.total_size_mb
        categories: dict[str, int] = {}
        for f in self.scan_result.files:
            categories[f.category] = categories.get(f.category, 0) + 1

        lines = [
            f"📁 {total_files} files | 💾 {format_size(total_size)}",
            "",
            "📂 Top Categories:",
        ]
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True)[:6]:
            lines.append(f"  {cat}: {count}")

        if self.scan_result.errors:
            lines.append("")
            lines.append(f"⚠️ {len(self.scan_result.errors)} errors (see log)")

        self.query_one("#stats-label", Static).update("\n".join(lines))

    def watch_marked_for_deletion(self, paths: list[str]) -> None:
        """React to deletion list changes."""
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
        """Toggle row selection for deletion."""
        if event.row_key is None:
            return
        path = str(event.row_key.value)
        if path in self.marked_for_deletion:
            self.marked_for_deletion = [p for p in self.marked_for_deletion if p != path]
        else:
            self.marked_for_deletion = [*self.marked_for_deletion, path]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses."""
        btn_id = event.button.id
        if btn_id == "scan-btn":
            self.run_scan(use_ml=False)
        elif btn_id == "ml-btn":
            self.run_scan(use_ml=True)
        elif btn_id == "select-old-btn":
            self.select_old_files()
        elif btn_id == "delete-btn":
            self.confirm_delete()
        elif btn_id == "export-btn":
            self.export_csv()
        elif btn_id == "dupes-btn":
            self.run_duplicate_finder()
        elif btn_id == "browse-btn":
            self.open_browse_screen()

    def export_csv(self) -> None:
        """Export the current scan result to a timestamped CSV."""
        if self.scan_result is None or not self.scan_result.files:
            self.notify("No data to export. Run a scan first.", severity="warning")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"shelvr_export_{timestamp}.csv"
        export_path = self.config.target_path / filename

        try:
            self.scan_result.to_dataframe().to_csv(export_path, index=False)
            self.scroll_to_output()
            self.notify(
                f"Exported [b]{len(self.scan_result.files)}[/b] rows to [b]{filename}[/b]",
                title="Export Complete",
                severity="information",
            )
        except Exception as exc:
            self.notify(f"Export failed: {exc}", severity="error", timeout=5)

    def run_duplicate_finder(self) -> Worker[None]:
        """Trigger duplicate detection in a background thread."""
        self.query_one("#stats-label", Static).update("🔍 Analyzing for duplicates...")
        return self.run_worker(
            self._find_duplicates,
            name="find_duplicates",
            thread=True,
        )

    def _find_duplicates(self) -> None:
        """Find duplicate files by hash (computes on-the-fly if needed)."""
        worker = get_current_worker()
        result = self.scan_result

        if result is None or not result.files:
            self.call_from_thread(
                lambda: self.notify("No scan data. Run a scan first.", severity="warning")
            )
            return

        files = list(result.files)
        hash_map: dict[str, list] = {}

        for f in files:
            if worker.is_cancelled:
                return
            h = f.hash
            if h is None:
                try:
                    with open(f.path, "rb") as fh:
                        h = hashlib.md5(fh.read(1024 * 1024)).hexdigest()
                except Exception:
                    continue
            if h:
                hash_map.setdefault(h, []).append(f)

        duplicates: list[str] = []
        for file_list in hash_map.values():
            if len(file_list) > 1:
                sorted_files = sorted(file_list, key=lambda x: x.modified)
                duplicates.extend([f.path for f in sorted_files[1:]])

        def apply() -> None:
            self.marked_for_deletion = duplicates
            self.scroll_to_output()
            if duplicates:
                self.notify(
                    f"Found [b]{len(duplicates)}[/b] duplicates (kept oldest in each group)",
                    title="Duplicates Found",
                    severity="information",
                )
            else:
                self.notify("No duplicates found.", severity="information")
            self.update_stats()

        self.call_from_thread(apply)

    def select_old_files(self) -> None:
        """Mark files older than 30 days for deletion."""
        if self.scan_result is None:
            self.query_one("#delete-list", Static).update("⚠️ No scan data. Run Scan first.")
            self.scroll_to_output()
            return

        cutoff = datetime.now() - timedelta(days=30)
        old_paths = [f.path for f in self.scan_result.files if f.modified < cutoff]
        self.marked_for_deletion = old_paths
        self.scroll_to_output()

    def confirm_delete(self) -> None:
        """Show confirmation modal before deleting."""
        if not self.marked_for_deletion:
            self.query_one("#delete-list", Static).update("⚠️ No files selected.")
            self.scroll_to_output()
            return

        safe_mode = self.query_one("#safe-mode", Switch).value
        total_size = 0.0
        if self.scan_result:
            path_to_size = {f.path: f.size_mb for f in self.scan_result.files}
            total_size = sum(path_to_size.get(p, 0) for p in self.marked_for_deletion)

        def handle_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self.execute_delete(safe_mode)

        self.push_screen(
            ConfirmDeleteScreen(len(self.marked_for_deletion), total_size, safe_mode),
            handle_confirm,
        )

    def execute_delete(self, safe_mode: bool) -> None:
        """Execute the actual file deletion."""
        try:
            from send2trash import send2trash
        except ImportError:
            self.query_one("#delete-list", Static).update(
                "❌ send2trash not installed. Run: pip install send2trash"
            )
            self.scroll_to_output()
            return

        success = 0
        failed = 0
        failed_names: list[str] = []

        for path in self.marked_for_deletion:
            try:
                if safe_mode:
                    send2trash(path)
                else:
                    os.remove(path)
                success += 1
            except OSError as exc:
                self.logger.warning("Failed to delete %s: %s", path, exc)
                failed += 1
                failed_names.append(Path(path).name)

        status = f"✅ {success} deleted"
        if failed:
            status += f" | ❌ {failed} failed"
            if failed <= 3:
                status += f" ({', '.join(failed_names)})"

        self.query_one("#delete-list", Static).update(status)
        self.scroll_to_output()
        self.notify(
            status,
            title="Cleanup Complete",
            severity="error" if failed else "information",
            timeout=4,
        )
        self.marked_for_deletion = []
        self.run_scan(use_ml=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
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

    parser.add_argument(
        "--kaggle",
        action="store_true",
        help="Prefer Kaggle over GitHub Releases for model download",
    )
    parser.add_argument(
        "--path",
        type=Path,
        help="Directory to scan (overrides SHELVR_PATH)",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download ML models from GitHub Releases and exit",
    )
    parser.add_argument(
        "--ml",
        action="store_true",
        help="Use ML categorization on startup",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 3.2.0",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Application entry point."""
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
