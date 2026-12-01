# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Skip where the CCP4 monomer library is not on this machine.

Several controls compare a flagged geometry against the restraint
library's ideal value. Without the library there is no ideal value, so
the comparison has no second term and the control establishes nothing.
Failing in that case would report the machine rather than the code, on
every runner that has no CCP4.

The probe is shared because the locator's search roots are absolute
paths compiled into `depverdict.geometry.library`, so no environment
variable hides an installed copy, and one probe gives every suite the
same answer.

The probe asks for a real component, ALA. A call that raises, or that
returns nothing for it, shows the library is absent. An invented code
would not serve, because a library that is present also returns nothing
for a code it does not hold.

    from library_guard import need_library
    def test_...():
        need_library()
"""
from __future__ import annotations


class LibraryAbsent(Exception):
    """This control cannot run on this machine."""


def available() -> bool:
    """Whether the monomer library answers for a standard residue."""
    try:
        from depverdict.geometry import library
    except ImportError:
        return False
    try:
        return bool(library.restraints({"ALA"}))
    except Exception:
        return False


def need_library(what: str = "the restraint library's ideal values"):
    """Skip, naming what is missing and what it was needed for.

    Understood by pytest and by this project's standalone runner, which
    reads the exception where pytest is not installed.
    """
    if available():
        return
    reason = ("NOT A PASS: no CCP4 monomer library on this machine, so "
              + what + " cannot be read and nothing was compared")
    try:
        import pytest
    except ImportError:
        raise LibraryAbsent(reason)
    pytest.skip(reason)
