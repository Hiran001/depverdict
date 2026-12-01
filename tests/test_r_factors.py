#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.numbers.r_factors.

Each branch of the check has a case: R-free not greater than R-work, a
gap under 0.010, a gap over 0.080, ordinary values, and absent values.

The check applies no expectation of R-free against resolution, and case 5
holds that property. A linear expectation of that kind,
`0.0588 * res + 0.122` warning below `expected - 0.06`, has no published
source and warns on well-determined structures: on 20 of 67 PDB-REDO
re-refined entries, and, against 24 wwPDB validation reports for
atomic-resolution structures, on 3 of the 18 below 1.2 Angstrom, including
2VB1 at 0.65 Angstrom with R-free 0.0952. An atomic-resolution structure
is therefore not reported as having an implausible R-free.

Run: ./.venv/bin/python -I tests/test_r_factors.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import numbers  # noqa: E402
from depverdict.checks.registry import BLOCKER, INFO, WARNING, Context  # noqa: E402

ATOMS = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 1.000 1.000 1.000 1.00 20.00 1 A N 1
"""


def build(path: pathlib.Path, rw=None, rf=None, res=None) -> None:
    lines = ["data_TEST", "_entry.id TEST"]
    if rw is not None:
        lines.append(f"_refine.ls_R_factor_R_work {rw}")
    if rf is not None:
        lines.append(f"_refine.ls_R_factor_R_free {rf}")
    if res is not None:
        lines.append(f"_refine.ls_d_res_high {res}")
    path.write_text("\n".join(lines) + "\n#\n" + ATOMS)


def run(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return numbers.r_factors(
        Context(model_path=str(path), st=st, cif=Cif(str(path))))


def main() -> int:
    fails, checks = [], 0
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        def case(name, expect, **kw):
            nonlocal checks
            checks += 1
            f = d / (name + ".cif")
            build(f, **kw)
            out = run(f)
            ok = expect(out)
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
            if not ok:
                fails.append(f"{name}: {[(x.severity, x.summary[:60]) for x in out]}")

        # 1. R-free computed on withheld reflections is almost always the
        #    larger, so the reverse ordering is reported. It is a WARNING
        #    and not a BLOCKER: no deposition policy rejects on it, and a
        #    small free set can reverse the two by sampling variation
        #    alone. BLOCKER is kept for a rule with a published source.
        case("R-free not greater than R-work is reported, as a WARNING",
             lambda o: any(x.severity == WARNING and "not greater than"
                           in x.summary for x in o),
             rw=0.210, rf=0.195, res=2.0)
        case("and not as a BLOCKER",
             lambda o: not any(x.severity == BLOCKER for x in o),
             rw=0.210, rf=0.195, res=2.0)
        case("and the finding names what it cannot distinguish",
             lambda o: any("sampling variation" in x.evidence for x in o),
             rw=0.210, rf=0.195, res=2.0)

        # 2. A gap too small to be consistent with a genuinely withheld set.
        case("a gap under 0.010 is a WARNING",
             lambda o: any(x.severity == WARNING and "only" in x.summary for x in o),
             rw=0.2100, rf=0.2150, res=2.0)

        # 3. A gap wide enough to suggest overfitting.
        case("a gap over 0.080 is a WARNING",
             lambda o: any(x.severity == WARNING and "exceeds" in x.summary for x in o),
             rw=0.180, rf=0.300, res=2.0)

        # 4. Ordinary values produce no warning at all.
        case("ordinary values produce no warning",
             lambda o: o and all(x.severity == INFO for x in o),
             rw=0.185, rf=0.221, res=2.0)

        # 5. No expectation against resolution. 2VB1, lysozyme at 0.65
        #    Angstrom, R-free 0.0952, taken from its own wwPDB validation
        #    report. The linear expectation in the module docstring warns
        #    below 0.100 at this resolution, so it would flag one of the
        #    best-determined structures in the archive. This case fails if
        #    an expectation of R-free against resolution is applied.
        case("LIMIT: an atomic-resolution R-free is not called implausible",
             lambda o: o and all(x.severity == INFO for x in o),
             rw=0.0820, rf=0.0952, res=0.65)

        # 6. Absent R factors are reported, not passed over.
        case("absent R factors are reported",
             lambda o: any(x.severity == WARNING and "not stated" in x.summary
                           for x in o),
             res=2.0)

    print(f"\n  {checks - len(fails)} of {checks} r-factor controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether an R-free is plausible for "
          "the data. No expectation against resolution is applied, because "
          "none with a source is available offline. The checks that remain "
          "are relations between two numbers in the same file.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
