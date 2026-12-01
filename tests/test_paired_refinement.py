#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the paired-refinement module compare the right thing?

The refinements themselves need REFMAC and minutes, so they are exercised
by `scripts/verify_refinement.sh` and not here. This file holds the
properties the comparison rests on. Each is checked in milliseconds, and
each is a property whose absence yields a number and not an error:

  * the free set is carried through a truncation and is not regenerated;
  * the arms are scored over the same reflections. `run` raises on a
    mismatch, after both refinements. The control here states the
    condition and does not reach the raise;
  * the reading is derived from the interval on the measured difference,
    with four readings that each say something different. The helpers
    here mirror the branch structure of `run`;
  * the coarse limit is the lower resolution, and the other order
    raises, since it would invert the verdict;
  * both arms of the criterion are stated in the module, and the second
    yields no interval where there are no working reflections;
  * the cut files sit outside the refinement directories, so the input
    guard admits every arm.

Usage: ./.venv/bin/python -m pytest tests/test_paired_refinement.py
"""
from __future__ import annotations

import pathlib

import gemmi
import numpy as np
import pytest

from depverdict.refine import paired

CELL = (80.0, 80.0, 120.0, 90.0, 90.0, 120.0)


def _mtz(path, n_index=22):
    """A reflection file with a free-R flag that is not uniform."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    for lab, typ in (("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")):
        mtz.add_column(lab, typ)
    cell = gemmi.UnitCell(*CELL)
    rng = np.random.default_rng(20261110)
    rows = []
    for h in range(n_index):
        for k in range(n_index):
            for l in range(n_index):
                if h == k == l == 0:
                    continue
                d = cell.calculate_d([h, k, l])
                if not np.isfinite(d) or d < 2.0 or d > 20.0:
                    continue
                rows.append((h, k, l, int(rng.integers(0, 20)), 100.0, 5.0))
    arr = np.array(rows, dtype="float32")
    mtz.set_data(arr)
    mtz.update_reso()
    mtz.write_to_file(str(path))
    return mtz


# ------------------------------------------------------- the truncation

def test_truncation_keeps_the_free_flag_with_its_own_reflections(tmp_path):
    """The free flag travels with its own reflections, which the whole
    comparison rests on. A free set regenerated per arm puts reflections
    refined in one arm into the other arm's test set, and every R-free
    is then meaningless."""
    src = tmp_path / "all.mtz"
    full = _mtz(src)
    out = tmp_path / "cut.mtz"
    rec = paired.truncate(str(src), 2.5, str(out))
    assert rec["reflections_after"] < rec["reflections_before"]

    cut = gemmi.read_mtz_file(str(out))
    assert [c.label for c in cut.columns] == [c.label for c in full.columns]

    def flags(m):
        d = m.make_d_array()
        f = m.column_with_label("FreeR_flag").array
        return {(round(float(x), 4), int(y)) for x, y in zip(d, f)}

    kept = flags(cut)
    assert kept, "the truncated file carries no reflections"
    # Every surviving reflection keeps the flag it had. That is stronger
    # than "a flag column exists", which a regenerated set would also
    # satisfy.
    assert kept <= flags(full), "a flag changed across the truncation"


def test_a_limit_beyond_the_data_raises(tmp_path):
    """An arm refining against nothing would return R factors for an
    empty set, which REFMAC reports without complaint.

    The cut keeps reflections with d >= d_min, so the empty case is a
    limit coarser than every reflection in the file, not a finer one. A
    limit finer than the data keeps everything, and that is asserted
    here so the two cases are told apart.
    """
    src = tmp_path / "all.mtz"
    full = _mtz(src)
    with pytest.raises(ValueError, match="reaches"):
        paired.truncate(str(src), 50.0, str(tmp_path / "empty.mtz"))
    noop = paired.truncate(str(src), 0.5, str(tmp_path / "all_again.mtz"))
    assert noop["reflections_after"] == full.nreflections


# ------------------------------------------------------ the comparison

def _rec(coarse_rfree, fine_rfree, n=1000, m=None):
    """The record `run` builds, with the refinements stubbed out."""
    return {"coarse": {"d_min": 2.3, "r": 0.24, "rfree": coarse_rfree,
                       "reflections": n, "log": ""},
            "fine": {"d_min": 2.3, "r": 0.25, "rfree": fine_rfree,
                     "reflections": n if m is None else m, "log": ""}}


def _reading(lo, hi):
    """`run`'s verdict for a 95 per cent interval of [lo, hi].

    The verdict is a function of the interval, not of the point estimate
    against a fixed bar. `RFREE_BAR` is the precision REFMAC prints: on
    the one real pair measured, the interval is 6.7 times wider than
    that bar, and the bar falls inside the spread across
    calculated-amplitude definitions, so the side of the bar a result
    lands on would be decided by a choice of column. The branch
    structure below mirrors `run`.
    """
    if lo is None:
        return "undecided"
    if hi < 0:
        return "the finer limit is supported"
    if lo > 0:
        return "the coarser limit is preferred"
    return "not resolved"


def test_all_four_readings_are_reachable_and_differ():
    """Each of the four readings is reached, and each is a different
    sentence. The fourth is `undecided`, returned where the interval
    could not be computed, because an absent interval is not a
    separation."""
    got = {
        _reading(-0.0050, -0.0010),
        _reading(+0.0010, +0.0050),
        _reading(-0.0025, +0.0042),
        _reading(None, None),
    }
    assert got == {"the finer limit is supported",
                   "the coarser limit is preferred",
                   "not resolved",
                   "undecided"}, got


def test_an_interval_spanning_zero_is_NOT_RESOLVED_whatever_the_point_is():
    """An interval that spans zero reads `not resolved`, whatever the
    point estimate. The measured pair has a point estimate of
    `+0.00079`, which a `0.001` bar would read as "not separated", a
    statement about the two limits. Its 95 per cent interval over the
    `1605` free reflections is `[-0.00253, +0.00420]`, so what the
    comparison supports is that it does not resolve the question. The
    two readings differ in what a depositor would do next."""
    assert _reading(-0.00253, +0.00420) == "not resolved"
    # A point estimate ten times larger, with an interval that still
    # spans zero, reads the same way: the point estimate does not decide.
    assert _reading(-0.0040, +0.0200) == "not resolved"


def test_the_retired_bar_is_narrower_than_the_measured_interval():
    """The bar is kept in the record as retired. The interval measured
    on one real pair is `6.7` times wider, so the bar states a precision
    the measurement does not have."""
    width = 0.00420 - (-0.00253)
    assert width > 6 * paired.RFREE_BAR, (
        f"interval width {width} against a bar of {paired.RFREE_BAR}")


def test_the_definition_is_chosen_by_reproducing_the_printed_value():
    """The calculated-amplitude column is chosen by which reproduces the
    printed R-free, not by name. On the measured pair `FC_ALL` is
    `0.0074` away from the R-free REFMAC printed and `FC_ALL_LS` is
    `0.00004` away. A choice by name would put the comparison on a
    quantity that is not the one reported, and moves the difference
    from `+0.0008` to `+0.0018`, across the retired bar."""
    assert paired.FC_CANDIDATES[0] == "FC_ALL_LS"
    assert paired.REPRODUCES_WITHIN < 0.0074, (
        "the tolerance must exclude FC_ALL on the measured pair, or the "
        "choice is not being made by reproduction at all")


def test_a_definition_that_reproduces_nothing_yields_no_interval(tmp_path):
    """An interval around the wrong quantity is worse than none, so the
    record says which definitions were tried and how far each was."""
    import gemmi

    # A file whose only Fc column disagrees wildly with the printed value.
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    for lab, typ in (("FreeR_flag", "I"), ("F", "F"), ("FC_ALL", "F")):
        mtz.add_column(lab, typ)
    # A minority of the reflections flagged free (0), as a free set is.
    rows = [(h, 1, 1, 0 if h % 10 == 0 else 1, 100.0, 1.0)
            for h in range(1, 40)]
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    f = tmp_path / "bad.mtz"
    mtz.write_to_file(str(f))

    iv = paired.free_set_interval(str(f), str(f), 0.20, 0.20, resamples=50,
                                  free_flag=0)
    assert iv["interval"] is None
    assert "undecided_because" in iv
    assert "FC_ALL" in iv["by_definition"]
    assert iv["by_definition"]["FC_ALL"][
        "reproduces_the_printed_value"] is False


def test_the_limits_must_be_given_coarse_first(tmp_path):
    """Limits given in the other order would invert every verdict, so
    `run` raises on them, and on equal limits."""
    with pytest.raises(ValueError, match="lower resolution"):
        paired.run("m.cif", "d.mtz", str(tmp_path), coarse=2.0, fine=2.3)
    with pytest.raises(ValueError, match="lower resolution"):
        paired.run("m.cif", "d.mtz", str(tmp_path), coarse=2.0, fine=2.0)


def test_a_mismatched_common_set_is_not_a_difference():
    """Two arms scored over different numbers of reflections produce a
    difference in R-free that measures the reflections. `run` raises on
    that condition after both refinements. This control states the
    condition on a stubbed record and does not call `run`."""
    s = _rec(0.30, 0.31, n=1000, m=990)
    assert s["coarse"]["reflections"] != s["fine"]["reflections"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ------------------------------------- the second criterion arm

def test_both_criterion_arms_are_stated_in_the_module():
    """Both arms of the criterion are in the module. Karplus &
    Diederichs state the criterion with two arms: "Improvement is
    indicated by drops in Rfree OR increases in Rwork at the same Rfree
    (meaning the model is less overfit)." On one real structure the
    second is the arm that moves: extending 2.00 to 1.64 A left R-free
    at `+0.0002` and raised R-work by `+0.0026`, narrowing the
    overfitting gap by `0.0021`, which the first arm reads as no change.
    """
    src = pathlib.Path(paired.__file__).read_text()
    assert "overfit_gap_interval" in src
    assert "increases in Rwork at the same Rfree" in src, (
        "the module does not quote the source's own wording, so a "
        "reader cannot check the implementation against it")
    assert hasattr(paired, "overfit_gap_interval")


def _gap_reading(lo, hi, point):
    """`run`'s second-arm sentence, by branch."""
    if lo is None:
        return "not measured"
    if hi < 0:
        return "less overfit"
    if lo > 0:
        return "more overfit"
    return "does not resolve"


def test_the_second_arms_branches_are_reachable_and_differ():
    got = {_gap_reading(-0.0060, -0.0010, -0.0035),
           _gap_reading(+0.0010, +0.0060, +0.0035),
           _gap_reading(-0.0058, +0.0015, -0.0021),
           _gap_reading(None, None, None)}
    assert got == {"less overfit", "more overfit", "does not resolve",
                   "not measured"}, got


def test_a_narrowing_gap_whose_interval_spans_zero_does_not_resolve():
    """The measured case. The point estimate `-0.00213` has the sign the
    second arm looks for, and its interval `[-0.00578, +0.00150]` spans
    zero over `801` free reflections, so the reading is that the pair
    does not resolve the question."""
    assert _gap_reading(-0.00578, +0.00150, -0.00213) == "does not resolve"


def test_the_gap_needs_both_sets_and_says_so_when_one_is_absent(tmp_path):
    """R-free minus R-work is not defined from the free set alone, and a
    file with no working reflections must yield no interval with a
    reason, not an interval computed from half the quantity."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    for lab, typ in (("FreeR_flag", "I"), ("F", "F"), ("FC_ALL_LS", "F")):
        mtz.add_column(lab, typ)
    # Every reflection is flagged free, so the working set is empty.
    rows = [(h, 1, 1, 0, 100.0, 90.0) for h in range(1, 40)]
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    f = tmp_path / "all_free.mtz"
    mtz.write_to_file(str(f))

    # A class holding every reflection is not a free set, so the gap is
    # refused before anything is computed, whatever the log would say.
    with pytest.raises(paired.FreeFlagUnread, match="not a minority"):
        paired.overfit_gap_interval(str(f), str(f), resamples=20, free_flag=0)


# --------------------------------------------- the directory layout
#
# The refinement directories must not sit inside a tree holding a cut
# file. `refmac.run` registers its inputs and refuses an output directory
# that is inside, or contains, the directory holding one of them. A cut
# file written beside the refinement directories would therefore make
# the module raise `WouldModifyInput` on its first arm. That is a
# failure at call time, which importing the module and the other
# controls here do not reach.
#
# The control calls `paired.run` with REFMAC replaced by a stub that
# applies the same guard and records the paths. It therefore exercises
# the real path construction and the real guard with no refinement.


def _guarding_stub(record):
    """Stand in for `refmac.run`, applying the guard it applies."""
    from depverdict import safety

    def stub(model, mtz, out_dir, **kw):
        guard = safety.ReadOnlyGuard()
        for i in (model, mtz):
            guard.register(i)
        out = guard.assert_outside_inputs(out_dir)   # raises as REFMAC does
        out.mkdir(parents=True, exist_ok=True)
        record.append({"mtz": str(mtz), "out": str(out)})
        xyz = out / "refined.pdb"
        xyz.write_text("END\n")
        (out / "refined.mtz").write_text("")
        return {"xyzout": str(xyz), "log": str(out / "refmac.log"),
                "r_final": 0.20, "rfree_final": 0.25}
    return stub


def test_the_cut_files_do_not_sit_in_the_refinement_tree(tmp_path,
                                                         monkeypatch):
    """Every output directory survives the guard the real caller applies."""
    # The inputs live in their own directory. A model or a reflection
    # file sitting in a parent of the output directory is refused by the
    # same guard for a different and legitimate reason, and the control
    # would then pass for the wrong cause.
    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    src = src_dir / "in.mtz"
    _mtz(src)
    model = src_dir / "model.pdb"
    model.write_text("END\n")
    seen = []
    monkeypatch.setattr(paired.refmac, "run", _guarding_stub(seen))
    # The scoring step compares reflection counts, which the stub cannot
    # supply, so the run is expected to get that far and no further. What
    # is under test is that no call was refused before then.
    try:
        paired.run(str(model), str(src), str(tmp_path / "out"),
                   coarse=4.0, fine=2.5, ncyc=1)
    except Exception as exc:                    # noqa: BLE001
        assert "WouldModifyInput" not in type(exc).__name__, exc
    assert len(seen) >= 2, f"only {len(seen)} arms were attempted: {seen}"
    for call in seen:
        data_dir = pathlib.Path(call["mtz"]).parent
        out = pathlib.Path(call["out"])
        assert data_dir != out
        assert data_dir not in out.parents
        assert out not in data_dir.parents


def test_the_layout_control_fails_when_the_cut_file_moves_beside_the_output(
        tmp_path, monkeypatch):
    """The negative control: a cut file beside the output is refused.

    Without this, the test above would pass on any layout in which the
    guard did not fire, and could not distinguish a correct directory
    tree from a guard that had been removed.
    """
    from depverdict import safety

    src = tmp_path / "in.mtz"
    _mtz(src)
    out = tmp_path / "old"
    out.mkdir()
    # The refused layout: the cut file written directly into `out`.
    cut = paired.truncate(str(src), 4.0, str(out / "data_4.00.mtz"))
    guard = safety.ReadOnlyGuard()
    for i in (str(src), cut["path"]):
        guard.register(i)
    with pytest.raises(safety.WouldModifyInput):
        guard.assert_outside_inputs(str(out / "refine_coarse"))
