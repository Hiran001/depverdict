# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The check modules.

A check registers itself when its module is imported, so a consumer that
reads the registry sees only the modules it has imported. With a
hand-written import list, a module added to this package would be absent
from every count that consumer prints and nothing would fail.

`load_all` imports the modules by discovery, so the registry is complete
without a list to maintain. `depverdict/run.py` keeps an explicit import
list, which states what the package ships, and
`tests/test_cohort_coverage.py` asserts that the two agree.
"""
from __future__ import annotations

import importlib
import pkgutil

#: Modules in this package that define no checks of their own.
_NOT_A_CHECK_MODULE = frozenset({"registry"})


def check_modules() -> tuple[str, ...]:
    """Every check module in this package, by name, sorted.

    Discovered from the package directory, so a new module needs no edit
    here.
    """
    return tuple(sorted(
        m.name for m in pkgutil.iter_modules(__path__)
        if not m.name.startswith("_") and m.name not in _NOT_A_CHECK_MODULE))


def load_all() -> tuple[str, ...]:
    """Import every check module, so the registry is complete.

    Returns the module names imported, so a caller can report what its
    registry count was computed over.
    """
    names = check_modules()
    for name in names:
        importlib.import_module(f"{__name__}.{name}")
    return names
