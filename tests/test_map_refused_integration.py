#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A map the code has refused is not sampled by anything downstream.

`Maps.assert_matches_model` raises when the coefficients belong to another
crystal. `diagnose.run` binds a map only after that comparison has passed, so
a report that names a refusal carries no density verdict sampled from the
refused map.

This is an integration control: it runs `diagnose` end to end.
`tests/test_map_frame.py` tests `assert_matches_model` alone and does not
cover what the caller does with a refused map.

Both directions are tested. With a mismatched map: nothing is sampled, no
residue carries a density verdict, the refusal is reported, and the advice
refers to the map that was supplied rather than asking for one. With the
matching map: every residue is assessed, which shows that the refusal is
specific to a mismatched map.

Run: ./.venv/bin/python -I tests/test_map_refused_integration.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                               # noqa: E402
from depverdict.diagnose.run import diagnose                 # noqa: E402

results = []

DENSITY_VERDICTS = {"well_ordered", "partially_ordered", "sidechain_absent",
                    "sidechain_partly_unsupported", "backbone_not_in_density",
                    "no_atoms"}


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def perturbed(src: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    """The same coefficients with one cell edge moved to 90 Angstrom."""
    m = gemmi.read_mtz_file(str(src))
    c = m.cell
    m.set_cell_for_all(gemmi.UnitCell(90.0, c.b, c.c, c.alpha, c.beta,
                                      c.gamma))
    m.write_to_file(str(out))
    return out


def main() -> int:
    syn = HERE / "synthetic"
    cif, mtz = syn / "synthetic.cif", syn / "synthetic_maps.mtz"
    if not cif.exists() or not mtz.exists():
        print(f"the synthetic fixture is absent under {syn}. NOT A PASS: "
              f"this control did not run, which is not a pass.")
        return 2

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_refused_"))
    try:
        bad = perturbed(mtz, tmp / "wrong_cell.mtz")
        d = diagnose(str(cif), maps_mtz=str(bad), only_flagged=False)
        rows = d["residues"]
        check("the refusal is reported", bool(d.get("map_error")),
              (d.get("map_error") or "")[:60])
        check("some residue was examined, so the case is not vacuous",
              bool(rows), f"{len(rows)} residue(s)")
        graded = [r for r in rows
                  if r.get("density_verdict") in DENSITY_VERDICTS]
        check("no residue carries a density verdict from the refused map",
              not graded,
              f"{len(graded)} of {len(rows)} graded, first "
              f"{graded[0].get('density_verdict') if graded else ''}")
        sampled = [r for r in rows
                   if r.get("mainchain_min_sigma") is not None
                   or r.get("sidechain_min_sigma") is not None]
        check("and nothing was sampled from it", not sampled,
              f"{len(sampled)} residue(s) carry a sampled value")
        check("every residue says the map was refused",
              all(r.get("density_verdict") == "map_refused" for r in rows),
              f"verdicts {sorted({r.get('density_verdict') for r in rows})}")
        advice = {r.get("recommendation", "") for r in rows}
        check("the advice does not ask for a map that was supplied",
              all("Supply map coefficients (--maps)" not in a
                  for a in advice))
        check("and it names the refusal",
              all("refused" in a for a in advice))

        # The other direction: the matching map is used and every residue
        # is assessed, so the refusal is specific to a mismatched map.
        d2 = diagnose(str(cif), maps_mtz=str(mtz), only_flagged=False)
        rows2 = d2["residues"]
        graded2 = [r for r in rows2
                   if r.get("density_verdict") in DENSITY_VERDICTS]
        check("the matching map is used and every residue is assessed",
              d2.get("map_error") is None and len(graded2) == len(rows2),
              f"{len(graded2)} of {len(rows2)} graded, "
              f"map_error {d2.get('map_error')}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a map with a matching cell and "
          "space group is of this crystal. Two crystals of the same form "
          "share a frame, and nothing here distinguishes them.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
