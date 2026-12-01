# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""pytest run from the repository root collects the suites in tests/ only.

pytest does not read .gitignore, so a copy of the tree kept under an
ignored directory (a scratch sandbox) would otherwise be collected, and
its duplicate module names break the import of the real suites.
"""
from __future__ import annotations

import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_pytest_collects_tests_only():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert cfg["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
