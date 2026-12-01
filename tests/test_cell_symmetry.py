#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.data.cell_and_symmetry.

The check compares the space group of the model with that of the
reflection file, not the spelling of its name. "H 3 2" and "R 3 2" are the
same space group, number 155, written in two conventions, and the same
holds for C 1 2 1 against C 2, P 1 21 1 against P 21 and I 1 2 1 against
I 2. Comparing the Hermann-Mauguin names as strings would report each of
those pairs as a disagreement and block a correct pair of files.

Names are resolved through the space-group table and compared by their
extended Hermann-Mauguin symbol, which equates genuine aliases while
keeping genuine settings apart: C 1 2 1 and I 1 2 1 are both number 5 and
stay distinct.

Run: ./.venv/bin/python -I tests/test_cell_symmetry.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.checks import data as D  # noqa: E402
from depverdict.checks.registry import BLOCKER, INFO, WARNING, Context  # noqa: E402

CELL = (80.0, 80.0, 120.0, 90.0, 90.0, 120.0)


def make(model_sg: str, data_sg: str, data_cell=None):
    """A Context carrying only what this check reads: a structure and an MTZ."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(*CELL)
    st.spacegroup_hm = model_sg

    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*(data_cell or CELL))
    mtz.spacegroup = gemmi.find_spacegroup_by_name(data_sg)
    return Context(model_path="test.cif", st=st, mtz=mtz)


def main() -> int:
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    def sev(model_sg, data_sg, data_cell=None):
        out = D.cell_and_symmetry(make(model_sg, data_sg, data_cell))
        return {f.severity for f in out}, out

    # 1 to 4. Alias pairs. None may block.
    for a, b in (("H 3 2", "R 3 2"), ("C 1 2 1", "C 2"),
                 ("P 1 21 1", "P 21"), ("I 1 2 1", "I 2")):
        s, out = sev(a, b)
        check(f"{a!r} against {b!r} is not a BLOCKER",
              BLOCKER not in s, f"got {s}: {[x.summary for x in out]}")

    # 5. Genuinely different symmetry blocks, so the check can still fire.
    s, out = sev("P 21 21 21", "P 1 21 1")
    check("genuinely different space groups still BLOCK", BLOCKER in s,
          f"got {s}")

    # 6. Same number, different setting, is a warning rather than a block,
    #    because the cell is what settles it and that is reported beside.
    s, out = sev("C 1 2 1", "I 1 2 1")
    check("different settings of one group warn rather than block",
          WARNING in s and BLOCKER not in s, f"got {s}")

    # 7. A difference in spelling alone is still reported, at INFO, so the
    #    depositor knows the two files are not written the same way.
    s, out = sev("H 3 2", "R 3 2")
    check("an alias difference is reported at INFO, not hidden",
          INFO in s, f"got {s}")

    # 8. Identical names produce only INFO, and no finding of a difference.
    s, out = sev("P 21 21 21", "P 21 21 21")
    check("identical space groups produce no symmetry finding",
          s == {INFO} and all("differ" not in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 9. The cell comparison fires independently of the symmetry one.
    s, out = sev("P 21 21 21", "P 21 21 21",
                 data_cell=(90.0, 80.0, 120.0, 90.0, 90.0, 120.0))
    check("a genuine cell mismatch is still reported",
          any("unit cell differs" in x.summary for x in out), f"got {s}")

    print(f"\n  {checks - len(fails)} of {checks} cell/symmetry controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether the space group is the RIGHT "
          "one for the data. It checks that the model and the reflection file "
          "agree, and that two spellings of one group are not reported as a "
          "disagreement.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
