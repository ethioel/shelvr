# shelvr_app.py
# shelvr - The Intelligent File Butler
# Made by Samuel.K
# This file is OPEN SOURCE. Enjoy contributing to the UI!

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal
from textual.widgets import Header, Footer, DataTable, Button, Static, Label, Input, ProgressBar, Switch, Rule
from textual import work
from pathlib import Path
import pandas as pd
from datetime import datetime, timedelta
from send2trash import send2trash
import os
import hashlib
import sys
import shutil

# ---- AUTO-DOWNLOADER for Kaggle Models ----
def ensure_models_downloaded():
    """Downloads the ML models from Kaggle if they don't exist locally."""
    model_dir = Path("./models")
    if not model_dir.exists():
        model_dir.mkdir()
    
    required_files = [
        "shelvr_stacker.joblib",
        "shelvr_scaler.joblib",
        "shelvr_kmeans.joblib",
        "shelvr_label_encoder.joblib"
    ]
    
    missing = [f for f in required_files if not (model_dir / f).exists()]
    
    if missing:
        print("📦 shelvr: Downloading ML models from Kaggle...")
        try:
            import kagglehub
            dataset_path = kagglehub.dataset_download("https://www.kaggle.com/datasets/ethioel/shelvr-ensemble-model)
            src_path = Path(dataset_path)
            
            for file in required_files:
                src_file = src_path / file
                if src_file.exists():
                    shutil.copy(str(src_file), model_dir / file)
                    print(f"  ✅ Downloaded {file}")
                else:
                    print(f"  ⚠️ Warning: {file} not found in Kaggle dataset.")
            print("✅ Models ready in ./models/")
        except ImportError:
            print("❌ kagglehub not installed. Please run: pip install kagglehub")
            print("   Or manually download the .joblib files from Kaggle and place them in ./models/")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Failed to download models: {e}")
            print("   Please manually download the .joblib files from Kaggle and place them in ./models/")
            sys.exit(1)

# Run the auto-downloader before loading the app
ensure_models_downloaded()

# ---- Import the OBFUSCATED inference engine ----
sys.path.insert(0, str(Path(__file__).parent / "core"))
from shelvr_inference import shelvrEngine

# ---- EMOJI MAP FOR 12 CATEGORIES ----
CATEGORY_EMOJI = {
    'code': '💻 Code',
    'document': '📄 Docs',
    'image': '📸 Image',
    'video': '🎬 Video',
    'audio': '🎵 Audio',
    'archive': '📦 Archive',
    'log': '📜 Logs',
    'config': '⚙️ Config',
    'executable': '⚡ Executable',
    'spreadsheet': '📊 Spreadsheet',
    'presentation': '📽️ Presentation',
    'ebook': '📚 Ebook'
}

# ---- THE INTELLIGENT SCANNER ----
class shelvrScanner:
    def __init__(self, downloads_path: str):
        self.path = Path(downloads_path)
        self.df = None
        # Load the ML engine from local models
        model_dir = Path("./models")
        self.ml_engine = shelvrEngine(
            model_path=str(model_dir / "shelvr_stacker.joblib")
        )

    def scan(self, use_ml=False, progress_callback=None):
        data = []
        files = list(self.path.iterdir())
        total = len(files)

        for idx, file in enumerate(files):
            if file.is_file():
                stat = file.stat()
                # Calculate fast hash for duplicate detection (optional)
                hash_md5 = None
                try:
                    with open(file, "rb") as f:
                        hash_md5 = hashlib.md5(f.read(1024*1024)).hexdigest()
                except:
                    pass

                row = {
                    "name": file.name,
                    "path": str(file),
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "modified": datetime.fromtimestamp(stat.st_mtime),
                    "ext": file.suffix.lower(),
                    "hash": hash_md5,
                }

                if use_ml:
                    try:
                        pred = self.ml_engine.predict(str(file))
                        row['category'] = CATEGORY_EMOJI.get(pred, '📁 ' + pred.title())
                    except Exception as e:
                        row['category'] = "⚠️ Error"
                else:
                    # Fallback: extension-based sorting
                    def categorize(ext):
                        ext_map = {
                            '.py': '💻 Code', '.js': '💻 Code', '.html': '💻 Code',
                            '.css': '💻 Code', '.cpp': '💻 Code', '.java': '💻 Code',
                            '.pdf': '📄 Docs', '.docx': '📄 Docs', '.txt': '📄 Docs',
                            '.md': '📄 Docs', '.rtf': '📄 Docs', '.odt': '📄 Docs',
                            '.jpg': '📸 Image', '.png': '📸 Image', '.gif': '📸 Image',
                            '.bmp': '📸 Image', '.webp': '📸 Image', '.svg': '📸 Image',
                            '.mp4': '🎬 Video', '.mkv': '🎬 Video', '.avi': '🎬 Video',
                            '.mov': '🎬 Video', '.wmv': '🎬 Video', '.flv': '🎬 Video',
                            '.mp3': '🎵 Audio', '.wav': '🎵 Audio', '.wma': '🎵 Audio',
                            '.aac': '🎵 Audio', '.flac': '🎵 Audio', '.ogg': '🎵 Audio',
                            '.zip': '📦 Archive', '.rar': '📦 Archive', '.7z': '📦 Archive',
                            '.tar.gz': '📦 Archive', '.tgz': '📦 Archive', '.bz2': '📦 Archive',
                            '.log': '📜 Logs', '.out': '📜 Logs', '.err': '📜 Logs',
                            '.json': '⚙️ Config', '.yaml': '⚙️ Config', '.yml': '⚙️ Config',
                            '.xml': '⚙️ Config', '.ini': '⚙️ Config', '.toml': '⚙️ Config',
                            '.exe': '⚡ Executable', '.msi': '⚡ Executable', '.dmg': '⚡ Executable',
                            '.sh': '⚡ Executable', '.bat': '⚡ Executable', '.bin': '⚡ Executable',
                            '.xls': '📊 Spreadsheet', '.xlsx': '📊 Spreadsheet', 
                            '.ods': '📊 Spreadsheet', '.csv': '📊 Spreadsheet',
                            '.ppt': '📽️ Presentation', '.pptx': '📽️ Presentation',
                            '.odp': '📽️ Presentation', '.key': '📽️ Presentation',
                            '.epub': '📚 Ebook', '.mobi': '📚 Ebook', '.azw': '📚 Ebook',
                        }
                        return ext_map.get(ext, '📁 Other')
                    row['category'] = categorize(row['ext'])

                data.append(row)

            if progress_callback and idx % 10 == 0:
                progress_callback(idx / total * 100)

        self.df = pd.DataFrame(data)
        return self.df

# ---- THE TEXTUAL APP ----
class shelvrApp(App):
    CSS = """
    Screen { background: #1e1e2e; }
    #sidebar { width: 35%; border: solid rgb(203, 166, 247); background: #28283a; padding: 1; }
    #main-panel { width: 65%; padding: 1; }
    DataTable { height: 60%; background: #0f0f1a; color: #cdd6f4; }
    DataTable > .datatable--header { background: #cba6f7; color: #1e1e2e; text-style: bold; }
    Button { background: #89b4fa; color: #1e1e2e; width: 22; margin: 1; }
    Button:hover { background: #74c7ec; }
    .danger { background: #f38ba8; }
    .danger:hover { background: #eba0ac; }
    .ml-btn { background: #cba6f7; color: #1e1e2e; }
    .ml-btn:hover { background: #b4befe; }
    #brand-label { color: #f9e2af; text-style: bold; text-align: center; margin-bottom: 1; }
    .footer-brand { color: #a6adc8; text-style: italic; }
    """

    def __init__(self):
        super().__init__()
        self.scanner = shelvrScanner(str(Path.home() / "Downloads"))
        self.df = None
        self.to_delete = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Container(
            Label("📦 shelvr v3.2  |  Made by Samuel.K", id="brand-label"),
            Horizontal(
                Container(
                    Label("📂 INTELLIGENT SORTER", classes="highlight"),
                    Input(placeholder="Filter by ext (e.g. .png)", id="filter-input"),
                    Switch(value=False, label="🔒 Safe Mode (Recycle Bin)", id="safe-mode"),
                    Horizontal(
                        Button("🔄 Scan", variant="primary", id="scan-btn"),
                        Button("🧠 ML Auto-Sort", id="ml-btn", classes="ml-btn"),
                    ),
                    DataTable(id="file-table"),
                    id="sidebar"
                ),
                Container(
                    Label("📊 DASHBOARD", classes="highlight"),
                    Static(id="stats-label", renderable="Welcome to shelvr! Hit Scan."),
                    Rule(),
                    Label("🎯 Marked for Cleanup:"),
                    Static(id="delete-list", renderable="None"),
                    Rule(),
                    Horizontal(
                        Button("🗑️ Delete Marked", variant="error", id="delete-btn", classes="danger"),
                        Button("📋 Select Old (>30d)", id="select-old-btn"),
                    ),
                    ProgressBar(total=100, id="progress"),
                    Label("🏷️ shelvr · Built with ❤️ by Samuel.K", classes="footer-brand"),
                    id="main-panel"
                )
            )
        )
        yield Footer()

    def on_mount(self):
        table = self.query_one("#file-table")
        table.add_columns("Name", "Size", "Modified", "Category", "Select")

    @work(exclusive=True)
    async def scan_folder(self, use_ml=False):
        progress = self.query_one("#progress")
        progress.update(total=100, progress=0)
        def update_prog(val): 
            progress.update(progress=val)
        
        self.df = self.scanner.scan(use_ml=use_ml, progress_callback=update_prog)
        self.refresh_table()
        self.update_stats()
        progress.update(progress=100)
        self.query_one("#stats-label").update("✅ shelvr scan complete!" if use_ml else "✅ Standard scan complete!")

    def refresh_table(self, filter_ext=None):
        table = self.query_one("#file-table")
        table.clear()
        table.add_columns("Name", "Size", "Modified", "Category", "Select")
        if self.df is not None:
            data = self.df
            if filter_ext:
                data = data[data['ext'].str.contains(filter_ext, case=False)]
            for _, row in data.sort_values('modified', ascending=False).head(50).iterrows():
                table.add_row(
                    row['name'][:25], 
                    f"{row['size_mb']:.1f}MB", 
                    row['modified'].strftime("%Y-%m-%d"), 
                    row['category'], 
                    "[ ]"
                )

    def update_stats(self):
        if self.df is None or self.df.empty:
            self.query_one("#stats-label").update("No files found.")
            return
        total_files = len(self.df)
        total_size = self.df['size_mb'].sum()
        cats = self.df['category'].value_counts()
        stats_text = f"📁 {total_files} files | 💾 {total_size:.0f} MB\n"
        stats_text += "📂 Categories:\n" + "\n".join([f"  {k}: {v}" for k, v in cats.head(5).items()])
        self.query_one("#stats-label").update(stats_text)

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "scan-btn":
            self.scan_folder(use_ml=False)
        elif event.button.id == "ml-btn":
            self.scan_folder(use_ml=True)
        elif event.button.id == "select-old-btn":
            if self.df is not None:
                cutoff = datetime.now() - timedelta(days=30)
                old_files = self.df[self.df['modified'] < cutoff]
                self.to_delete = old_files['path'].tolist()
                self.query_one("#delete-list").update(f"✅ {len(self.to_delete)} files marked (older than 30d)")
        elif event.button.id == "delete-btn":
            if not self.to_delete:
                self.query_one("#delete-list").update("⚠️ No files selected.")
                return
            safe_mode = self.query_one("#safe-mode").value
            count = len(self.to_delete)
            self.query_one("#delete-list").update(f"⏳ Deleting {count} files...")
            for path in self.to_delete:
                try: 
                    if safe_mode:
                        send2trash(path)
                    else:
                        os.remove(path)
                except Exception as e:
                    pass  # log error if needed
            self.query_one("#delete-list").update(f"✅ Deleted {count} files (Safe: {safe_mode})!")
            self.to_delete = []
            self.scan_folder(use_ml=False)

    def on_input_submitted(self, event: Input.Submitted):
        self.refresh_table(filter_ext=event.value)

if __name__ == "__main__":
    app = shelvrApp()
    app.run()
