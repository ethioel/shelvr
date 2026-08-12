"""Utility functions for shelvr."""

from __future__ import annotations

import logging

from rich.console import Console
from rich.logging import RichHandler

console = Console()


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured logging with Rich formatting."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    return logging.getLogger("shelvr")


def format_size(size_mb: float) -> str:
    """Format size in human-readable form."""
    if size_mb <= 0:
        return "0 KB"
    if size_mb < 1.0:
        return f"{max(1, round(size_mb * 1024)):.0f} KB"
    if size_mb < 1024.0:
        return f"{size_mb:.1f} MB"
    return f"{size_mb / 1024:.1f} GB"


def truncate_name(name: str, max_len: int = 30) -> str:
    """Truncate a filename with ellipsis."""
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."
