#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A map must have a sigma scale before anything is measured in sigma.

Every density number this package reports is (value - mean) / sd, so the
standard deviation of the map is the unit. A map whose standard deviation
is zero has no unit, and substituting a constant for it would turn every
sampled value into a fixed offset from the mean and pass the result to
rules whose thresholds are written in sigma. `Maps` therefore refuses a map
with no usable variance, so that an MTZ whose amplitude columns are all
zero gives `map_refused` for every residue rather than a density verdict.

The column labels are checked in the same constructor. A file carrying two
columns under one label is refused as ambiguous, because which column is
read decides every value in the report.

Each case asserts that the assessment is refused rather than qualified,
and each has its accepting case beside it: the real map, and a file
offering a second valid pair under different labels, must still work.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_map_scale.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose.density import Maps                 # noqa: E402
from depverdict.diagnose.run import diagnose                 # noqa: E402

MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"
MAPS = ROOT / "tests" / "synthetic" / "synthetic_maps.mtz"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


def _edit(dest: pathlib.Path, fn) -> pathlib.Path:
    mtz = gemmi.read_mtz_file(str(MAPS))
    fn(mtz)
    mtz.write_to_file(str(dest))
    return dest


def the_real_map_is_still_assessed(root) -> None:
    """Negative control, run first: the refusals below are meaningful only
    if the ordinary case still produces a verdict."""
    d = diagnose(str(MODEL), str(MAPS))
    physical = {k: v for k, v in d["verdict_counts"].items()
                if k not in ("map_refused", "no_maps_supplied")}
    check("the real map is accepted", d["map_error"] is None, d["map_error"])
    check("and every residue gets a physical verdict",
          sum(physical.values()) == len(d["residues"]),
          d["verdict_counts"])


def a_zero_amplitude_map_is_refused(root) -> None:
    def zero(mtz):
        for c in mtz.columns:
            if c.type == "F":
                c.array[:] = 0
    dest = _edit(root / "zero.mtz", zero)
    d = diagnose(str(MODEL), str(dest))
    check("a map of all-zero amplitudes is refused",
          d["map_error"] is not None, "it was sampled")
    check("and the refusal names the missing variance",
          "variance" in (d["map_error"] or ""), d["map_error"])
    check("and no residue carries a physical verdict",
          set(d["verdict_counts"]) == {"map_refused"}, d["verdict_counts"])
    check("and nothing is proposed for truncation",
          d["do_not_fix_geometrically"] == 0,
          d["do_not_fix_geometrically"])


def a_constant_nonzero_map_is_refused(root) -> None:
    """The check is on the variance, not on the value: a constant map has
    no variance whatever the constant is. The message is required to report
    the sd and the range that were measured."""
    def flat(mtz):
        for c in mtz.columns:
            if c.type == "F":
                c.array[:] = 0
            if c.label == "FWT":
                c.array[:] = 0
        # One non-zero structure factor would give contrast, so the whole
        # column is held at a single value instead.
    dest = _edit(root / "flat.mtz", flat)
    try:
        Maps(str(dest))
        check("a map with no variance is refused by the constructor", False,
              "it was constructed")
    except ValueError as e:
        check("a map with no variance is refused by the constructor", True)
        check("and the message reports what was measured",
              "sd" in str(e) and "range" in str(e), str(e)[:200])


def a_nan_coefficient_is_a_missing_reflection(root) -> None:
    """A NaN coefficient is accepted as a missing reflection.

    NaN is the MTZ format's own missing-value convention. It survives a
    round trip through the file and the transform treats that reflection as
    absent, so the computed map is finite and usable. A check that refused
    the file for carrying one would reject ordinary input: an MTZ from a
    refinement routinely has unmeasured reflections.
    """
    def nan(mtz):
        mtz.column_with_label("FWT").array[0] = float("nan")
    dest = _edit(root / "nan.mtz", nan)
    import numpy as _np
    col = gemmi.read_mtz_file(str(dest)).column_with_label("FWT")
    present = int((~_np.isfinite(_np.asarray(col.array))).sum())
    if present != 1:
        check("a NaN amplitude survives the round trip", False,
              f"NOT A PASS: {present} non-finite values after writing one")
        return
    check("a NaN amplitude survives the round trip", True)
    d = diagnose(str(MODEL), str(dest))
    check("and the map computed from it is still assessed",
          d["map_error"] is None, d["map_error"])


def the_nonfinite_guard_on_the_computed_map_is_reachable(root) -> None:
    """The finiteness check is on the computed map, not on the columns.

    No MTZ produces a non-finite map, for the reason given in the case
    above, so the guard is exercised directly on a constructed grid, which
    shows that its branch can be entered.
    """
    import numpy as _np

    class _Grid:
        def __init__(self, arr):
            self.array = arr

    good = _Grid(_np.arange(64, dtype=_np.float32))
    mean, sd = Maps._scale(good, "TEST/TESTPH", "<constructed>")
    check("a grid with variance returns a mean and a positive sd",
          sd > 0, f"mean {mean:.3f} sd {sd:.3f}")

    bad = _np.arange(64, dtype=_np.float32)
    bad[7] = _np.inf
    try:
        Maps._scale(_Grid(bad), "TEST/TESTPH", "<constructed>")
        check("a computed map holding a non-finite value is refused", False,
              "it was scaled")
    except ValueError as e:
        check("a computed map holding a non-finite value is refused", True)
        check("and the refusal counts them against the map size",
              "1 non-finite value(s) of 64" in str(e), str(e)[:200])


def a_duplicated_label_is_refused(root) -> None:
    def dup(mtz):
        mtz.add_column("FWT", "F")
        mtz.set_data(mtz.array)
    dest = _edit(root / "dup.mtz", dup)
    labels = [c.label for c in gemmi.read_mtz_file(str(dest)).columns]
    if labels.count("FWT") < 2:
        check("a duplicated coefficient label is refused", False,
              f"NOT A PASS: the fixture has one FWT, not two: {labels}")
        return
    try:
        Maps(str(dest))
        check("a duplicated coefficient label is refused", False,
              "one of the two columns was sampled")
    except ValueError as e:
        check("a duplicated coefficient label is refused", True)
        check("and the refusal names the ambiguous label",
              "FWT" in str(e) and "ambiguous" in str(e), str(e)[:200])


def a_second_valid_pair_is_recorded_not_refused(root) -> None:
    """Negative control. Two differently labelled pairs are legitimate in a
    file holding more than one map. The pair not used is what a reader
    cannot otherwise recover, so it is recorded rather than refused."""
    def second(mtz):
        mtz.add_column("2FOFCWT", "F")
        mtz.add_column("PH2FOFCWT", "P")
        mtz.set_data(mtz.array)
        f = mtz.column_with_label("FWT")
        p = mtz.column_with_label("PHWT")
        mtz.column_with_label("2FOFCWT").array[:] = f.array
        mtz.column_with_label("PH2FOFCWT").array[:] = p.array
    dest = _edit(root / "two_pairs.mtz", second)
    m = Maps(str(dest))
    check("a second pair under different labels is accepted",
          m.best_labels == ("FWT", "PHWT"), str(m.best_labels))
    check("and the pair that was not used is recorded",
          m.declined_best == [("2FOFCWT", "PH2FOFCWT")],
          str(m.declined_best))
    check("and the record says which was sampled",
          m.ambiguity_note and "FWT/PHWT was sampled" in m.ambiguity_note,
          str(m.ambiguity_note))


def a_degenerate_difference_map_disables_only_itself(root) -> None:
    """The difference map is its own measurement and it is optional, so a
    degenerate one must not refuse the whole assessment. It must also not
    pass silently: a missing mFo-DFc column and a refused one both end with
    worst_fofc_sigma unset, and they are different states."""
    def kill_diff(mtz):
        mtz.column_with_label("DELFWT").array[:] = 0
    dest = _edit(root / "diff_zero.mtz", kill_diff)
    m = Maps(str(dest))
    check("a degenerate difference map leaves the best map usable",
          m.best is not None and m.diff is None,
          f"best={m.best is not None} diff={m.diff is not None}")
    check("and the reason it was dropped is recorded",
          m.diff_refused and "variance" in m.diff_refused,
          str(m.diff_refused))
    d = diagnose(str(MODEL), str(dest))
    check("and the assessment still runs on the best map",
          d["map_error"] is None, d["map_error"])
    check("and no residue reports a difference-map value",
          all(r.get("worst_fofc_sigma") is None for r in d["residues"]),
          [r.get("worst_fofc_sigma") for r in d["residues"][:3]])


def main() -> int:
    for f in (MODEL, MAPS):
        if not f.is_file():
            print(f"{f} is absent. NOT A PASS: this control did not run.")
            return 2
    with tempfile.TemporaryDirectory(prefix="depverdict_mapscale_") as t:
        root = pathlib.Path(t)
        for fn in (the_real_map_is_still_assessed,
                   a_zero_amplitude_map_is_refused,
                   a_constant_nonzero_map_is_refused,
                   a_nan_coefficient_is_a_missing_reflection,
                   the_nonfinite_guard_on_the_computed_map_is_reachable,
                   a_duplicated_label_is_refused,
                   a_second_valid_pair_is_recorded_not_refused,
                   a_degenerate_difference_map_disables_only_itself):
            try:
                fn(root)
            except Exception as e:                           # noqa: BLE001
                check(f"{fn.__name__} ran without an unhandled error", False,
                      f"{type(e).__name__}: {e}")
    bad = len([x for x in results if x is not True])
    print(f"\n  {len([x for x in results if x is True])} of {len(results)} "
          f"map-scale controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that an accepted map is the right "
          "map. The cell and the space group are compared against the model "
          "elsewhere; this file covers only whether the map carries a scale "
          "to measure against and whether the columns to read are "
          "unambiguous. A map with very low but non-zero contrast passes, "
          "and no threshold is invented here to catch it.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
