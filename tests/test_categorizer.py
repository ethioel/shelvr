"""Tests for the categorizer module."""

from __future__ import annotations

import pytest

from shelvr.categorizer import Category, categorize_by_extension


class TestCategorizeByExtension:
    """Test extension-based categorization."""

    @pytest.mark.parametrize(
        ("ext", "expected"),
        [
            (".py", Category.CODE),
            (".PY", Category.CODE),
            (".js", Category.CODE),
            (".pdf", Category.DOCUMENT),
            (".png", Category.IMAGE),
            (".mp4", Category.VIDEO),
            (".mp3", Category.AUDIO),
            (".zip", Category.ARCHIVE),
            (".log", Category.LOG),
            (".json", Category.CONFIG),
            (".exe", Category.EXECUTABLE),
            (".xlsx", Category.SPREADSHEET),
            (".pptx", Category.PRESENTATION),
            (".epub", Category.EBOOK),
            (".unknown", Category.OTHER),
            ("", Category.OTHER),
        ],
    )
    def test_known_extensions(self, ext: str, expected: Category) -> None:
        assert categorize_by_extension(ext) == expected

    def test_case_insensitive(self) -> None:
        assert categorize_by_extension(".PNG") == Category.IMAGE
        assert categorize_by_extension(".png") == Category.IMAGE
