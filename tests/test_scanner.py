"""Tests for the scanner module."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pytest

from shelvr.scanner import FileScanner, ScanResult


class TestFileScanner:
    """Test file scanning functionality."""

    @pytest.fixture
    def logger(self) -> logging.Logger:
        return logging.getLogger("test")

    @pytest.fixture
    def temp_dir(self, tmp_path: Path) -> Path:
        # Create sample files
        (tmp_path / "test.txt").write_text("hello")
        (tmp_path / "test.py").write_text("print('hello')")
        (tmp_path / "test.jpg").write_bytes(b"\x89PNG\r\n\x1a\n")
        return tmp_path

    def test_scan_directory(self, temp_dir: Path, logger: logging.Logger) -> None:
        scanner = FileScanner(temp_dir, logger)
        result = scanner.scan()

        assert isinstance(result, ScanResult)
        assert result.total_files == 3
        assert len(result.errors) == 0

        names = {f.name for f in result.files}
        assert names == {"test.txt", "test.py", "test.jpg"}

    def test_scan_empty_directory(self, tmp_path: Path, logger: logging.Logger) -> None:
        scanner = FileScanner(tmp_path, logger)
        result = scanner.scan()
        assert result.total_files == 0

    def test_scan_nonexistent_directory(self, logger: logging.Logger) -> None:
        scanner = FileScanner(Path("/does/not/exist"), logger)
        with pytest.raises(FileNotFoundError):
            scanner.scan()

    def test_scan_result_dataframe(self, temp_dir: Path, logger: logging.Logger) -> None:
        scanner = FileScanner(temp_dir, logger)
        result = scanner.scan()
        df = result.to_dataframe()

        assert len(df) == 3
        assert list(df.columns) == [
            "name",
            "path",
            "size_mb",
            "modified",
            "extension",
            "category",
            "hash",
        ]

    def test_file_info_properties(self, temp_dir: Path, logger: logging.Logger) -> None:
        scanner = FileScanner(temp_dir, logger)
        result = scanner.scan()

        txt_file = next(f for f in result.files if f.name == "test.txt")
        assert txt_file.extension == ".txt"
        assert txt_file.category == "📄 Docs"
        assert txt_file.size_human == "1 KB"
        assert isinstance(txt_file.modified, datetime)
