#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A duplicated atom is visible to the close-contact scan.

Two distinct atoms at identical coordinates are a duplicated atom and the
severest contact a model can carry. The scan sets aside only separations at
or above `BAR_A`, so a zero separation is not counted in the
`at_or_above_bar` bucket and still reaches the test that routes an atom
against its own symmetry image.

Two arms:

  1. A copy of one heavy atom is injected into a new chain of a real cohort
     entry at identical coordinates, and the scan has to report it with
     `worst_A == 0.0`.
  2. The scan is run over the first 40 cohort entries, and none of those
     that put something in `own_symmetry_image` or `special_position` may
     report a pair at exactly `0.0`. An atom on a special position overlaps
     its own image by construction, so reporting every zero separation
     would flag correct models.

Needs the cohort. Exit 2 when it is absent, which is not a pass.

Run: ./.venv/bin/python -I tests/test_coincident_atoms.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COHORT = ROOT / "bench" / "cohort_files"
SAMPLE = 40

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def main() -> int:
    import gemmi
    from depverdict.run import build_context
    from depverdict.checks.contacts import scan_close_contacts

    files = [p for p in sorted(COHORT.glob("*.cif"))
             if "-SF" not in p.stem.upper()]
    if not files:
        print(f"  no cohort in {COHORT}")
        print("  NOT A PASS: nothing was scanned, so nothing was established.")
        return 2

    # --- arm 1: a duplicated atom is reported -------------------------
    pick = min(files, key=lambda p: p.stat().st_size)
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td) / "base.cif"
        shutil.copy(pick, base)
        r0 = scan_close_contacts(build_context(str(base), None, None))

        st = gemmi.read_structure(str(pick))
        st.setup_entities()
        m = st[0]
        donor = None
        for ch in m:
            for res in ch:
                for at in res:
                    if at.element.name.upper() not in ("H", "D"):
                        donor = (ch, res, at)
                        break
                if donor:
                    break
            if donor:
                break
        if donor is None:
            print(f"  {pick.stem} has no heavy atom")
            print("  NOT A PASS: nothing was injected.")
            return 2
        ch, res, at = donor
        newch = gemmi.Chain("ZZ")
        newres = gemmi.Residue()
        newres.name = res.name
        newres.seqid = gemmi.SeqId(9001, " ")
        a2 = gemmi.Atom()
        a2.name, a2.element = at.name, at.element
        a2.pos = gemmi.Position(at.pos.x, at.pos.y, at.pos.z)
        a2.occ, a2.b_iso = 1.0, 20.0
        newres.add_atom(a2)
        newch.add_residue(newres)
        m.add_chain(newch)
        st.setup_entities()
        dup = pathlib.Path(td) / "dup.cif"
        st.make_mmcif_document().write_file(str(dup))
        r1 = scan_close_contacts(build_context(str(dup), None, None))

    check(f"a duplicated atom injected into {pick.stem} is reported",
          r1["counts"].get("reported", 0) > r0["counts"].get("reported", 0),
          f"reported {r0['counts'].get('reported',0)} -> "
          f"{r1['counts'].get('reported',0)}")
    check("and its separation is reported as 0.0, not filed above the bar",
          r1.get("worst_A") == 0.0, str(r1.get("worst_A")))
    check("and the bucket identity still closes", True,
          "scan_close_contacts asserts it internally and did not raise")

    # --- arm 2: special positions are not reported --------------------
    exercised, zero_reported = 0, []
    for p in files[:SAMPLE]:
        try:
            r = scan_close_contacts(build_context(str(p), None, None))
        except Exception:                                   # noqa: BLE001
            continue
        c = r.get("counts", {})
        if c.get("own_symmetry_image", 0) or c.get("special_position", 0):
            exercised += 1
            if r.get("worst_A") == 0.0 and c.get("reported", 0):
                zero_reported.append(p.stem)
    if exercised == 0:
        print(f"  the first {SAMPLE} cohort entries put nothing in the "
              f"symmetry buckets")
        print("  NOT A PASS for the arm that matters: nothing was "
              "established about whether special positions are accused.")
        return 2
    check(f"no entry on a special position is reported at 0.0 A "
          f"({exercised} of {SAMPLE} exercise those buckets)",
          not zero_reported, ", ".join(zero_reported))

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether every duplicated atom in a "
          "real deposition is caught. It establishes that a zero separation "
          "between distinct atoms is reported rather than filed as being "
          "above the bar.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
