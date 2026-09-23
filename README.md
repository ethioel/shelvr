<div align="center">

# 📦 shelvr

**The Intelligent File Butler**

[![CI](https://github.com/ethioel/shelvr/actions/workflows/ci.yml/badge.svg)](https://github.com/ethioel/shelvr/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

*AI-powered file organization and cleanup, right in your terminal.*

[Features](#features) · [Installation](#installation) · [Usage](#usage) · [Configuration](#configuration) · [Contributing](#contributing)

</div>

---

## 🖼️ Screenshot

> <img width="1920" height="1014" alt="Image" src="https://github.com/user-attachments/assets/be9a1869-ef7c-42b4-9d71-426a596f5473" />
>

---

## ✨ Features

- 🤖 **ML-Powered Categorization** — Automatically sorts files into 12 categories using ensemble machine learning
- 🛡️ **Safe Mode** — Move files to trash instead of permanent deletion (default: ON)
- 📊 **Real-time Dashboard** — Visual stats on file distribution, sizes, and age
- ⚡ **Fast Scanning** — Handles thousands of files with live progress tracking
- 🎯 **Smart Selection** — One-click selection of files older than 30 days
- 🔍 **Extension Filtering** — Quickly filter by file type
- ⌨️ **Keyboard Driven** — Vim-like shortcuts for power users
- 🎨 **Beautiful TUI** — Built with [Textual](https://github.com/Textualize/textual) and Catppuccin-inspired theming

---

## 🚀 Installation

### From PyPI (Recommended)

```bash
pip install shelvr
```

### From Source

```bash
git clone https://github.com/ethioel/shelvr.git
cd shelvr
pip install -e ".[dev]"
```

### Download ML Models

```bash
# Download models from GitHub Releases
shelvr --download-models
```

Or manually download the `.joblib` files from the [kaggle dataset](https://www.kaggle.com/datasets/ethioel/shelvr-ensemble-model) and place them in:
- **Linux/macOS**: `~/.local/share/shelvr/models/`
- **Windows**: `%LOCALAPPDATA%\shelvr/models/`

---

## 🎮 Usage

### Quick Start

```bash
# Scan your Downloads folder
shelvr

# Scan a specific directory
shelvr --path ~/Desktop

# Start with ML categorization
shelvr --ml
```

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `r` | Rescan directory |
| `f` | Focus filter input |
| `q` / `Ctrl+C` | Quit |
| `↑/↓` | Navigate files |
| `Enter` | Toggle file selection |

### Buttons

| Button | Description |
|--------|-------------|
| **🔄 Scan** | Standard extension-based scan |
| **🧠 ML Auto-Sort** | AI-powered categorization (requires models) |
| **📋 Select Old (>30d)** | Mark all files older than 30 days |
| **🗑️ Delete Marked** | Execute cleanup with confirmation |

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SHELVR_PATH` | `~/Downloads` | Target directory to scan |
| `SHELVR_SAFE_MODE` | `true` | Default safe mode (recycle bin) |
| `SHELVR_LOG_LEVEL` | `INFO` | Logging verbosity |
| `SHELVR_HASHING` | `false` | Enable file hashing for deduplication |
| `SHELVR_RELEASE_URL` | GitHub latest | Base URL for model downloads |

### Example

```bash
export SHELVR_PATH="/mnt/data"
export SHELVR_SAFE_MODE="true"
export SHELVR_LOG_LEVEL="DEBUG"
shelvr
```


---

## 🧪 Development

```bash
# Clone and setup
git clone https://github.com/ethioel/shelvr.git
cd shelvr
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Run linting
ruff check src tests
ruff format src tests
mypy src

# Run tests
pytest

# Run the app in dev mode
 textual run --dev src/shelvr/app.py
```

### Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with tests
4. Run the test suite (`pytest`)
5. Commit with clear messages
6. Open a Pull Request

Please read our [Code of Conduct](CODE_OF_CONDUCT.md) and ensure your changes pass CI.

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.

---

<div align="center">

Made with ❤️ by **Samuel.K**

⭐ Star me on GitHub — it motivates me to keep improving!

</div>
