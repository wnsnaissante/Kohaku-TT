"""Collect the hardware suite when KTT_HW=1."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

collect_ignore_glob = [] if os.environ.get("KTT_HW") == "1" else ["hardware/*"]


def pytest_collection_modifyitems(config, items):
    """Skips hardware tests unless KTT_HW=1."""
    if os.environ.get("KTT_HW") == "1":
        return
    skip = pytest.mark.skip(reason="needs Tenstorrent cards (KTT_HW=1)")
    for item in items:
        if "hw" in item.keywords or "dual" in item.keywords:
            item.add_marker(skip)
