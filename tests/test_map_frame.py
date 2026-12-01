#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A map is sampled only after it is shown to be of this crystal.

A map path carries no connection to a model. Sampling one crystal's
coefficients at another crystal's coordinates returns a value at every
atom and raises nothing, so every number downstream looks ordinary and
is meaningless. The unit cell and space group are compared first.

Both directions are tested, because a rule that refuses everything would
pass a one-sided control: the matching map must be accepted in the same
run.

Run: ./.venv/bin/python -I tests/test_map_frame.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                        # noqa: E402
from depverdict.diagnose.density import Maps          # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def perturbed(src: pathlib.Path, out: pathlib.Path, **kw) -> pathlib.Path:
    m = gemmi.read_mtz_file(str(src))
    c = m.cell
    m.set_cell_for_all(gemmi.UnitCell(
        kw.get("a", c.a), kw.get("b", c.b), kw.get("c", c.c),
        kw.get("alpha", c.alpha), kw.get("beta", c.beta),
        kw.get("gamma", c.gamma)))
    m.write_to_file(str(out))
    return out


def main() -> int:
    syn = HERE / "synthetic"
    # The map fixture is named explicitly. The directory also holds the
    # structure-factor MTZ, which Maps() refuses for having no 2mFo-DFc
    # coefficients, a refusal unrelated to the frame.
    mtz = syn / "synthetic_maps.mtz"
    cif = syn / "synthetic.cif"
    if mtz is None or not cif.exists():
        print(f"the synthetic fixture is absent under {syn}. NOT A PASS: "
              f"this control did not run, which is not a pass.")
        return 2
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_frame_"))
    try:
        for label, kw in (("a cell edge 50% too long", {"a": st.cell.a * 1.5}),
                          ("a cell angle 10 degrees out",
                           {"beta": st.cell.beta + 10.0})):
            bad = perturbed(mtz, tmp / "bad.mtz", **kw)
            try:
                Maps(str(bad)).assert_matches_model(st)
                check(label + " is refused", False, "it was accepted")
            except ValueError as exc:
                # The refusal must be the frame refusal. Any other
                # ValueError would record a pass for the wrong reason.
                frame = "is not of this crystal" in str(exc)
                check(label + " is refused by the frame check", frame,
                      str(exc)[:54] if frame
                      else f"refused for another reason: {str(exc)[:46]}")
        # A fractional difference inside the tolerance must not refuse,
        # because a model header and its MTZ differ by rounding.
        near = perturbed(mtz, tmp / "near.mtz", a=st.cell.a * 1.005)
        try:
            Maps(str(near)).assert_matches_model(st)
            check("a 0.5% rounding difference is accepted", True)
        except ValueError as exc:
            check("a 0.5% rounding difference is accepted", False,
                  str(exc)[:54])
        try:
            rec = Maps(str(mtz)).assert_matches_model(st)
            check("the matching map is accepted", True,
                  f"tolerance {rec['tolerance_fractional']}")
        except ValueError as exc:
            check("the matching map is accepted", False, str(exc)[:54])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a map with a matching cell "
          "and space group is of this crystal. Two crystals of the same "
          "form share a frame, and nothing here distinguishes them.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
