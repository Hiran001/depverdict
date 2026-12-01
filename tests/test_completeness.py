#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on the completeness check: what it measures and that it can fail.

The check's output is an actionable limit, and each way it can be wrong
produces a plausible number rather than an error. The controls cover:

  * a complete dataset is not flagged;
  * an incomplete one is flagged and is given a limit that reaches the
    target, computed from the shells;
  * the limit is the coarsest that works, since the question is how
    little has to be given up;
  * a caller's override changes the verdict and is visible in it;
  * a file with no cell or symmetry reports NOT MEASURED rather than a
    completeness computed against an assumed expectation;
  * the journal figures stay a separate claim from the target.

Usage: ./.venv/bin/python -m pytest tests/test_completeness.py
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest

from depverdict.checks import data as D
from depverdict.checks.registry import Context, INFO, UPSTREAM

CELL = (60.0, 70.0, 80.0, 90.0, 90.0, 90.0)
SG = "P 21 21 21"
D_LOW, D_HIGH = 20.0, 2.0


def _mtz(keep=lambda d: True, cell=CELL, sg=SG):
    """A reflection file holding the reflections `keep` admits."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*cell)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(sg)
    mtz.add_dataset("d")
    for lab, typ in (("IMEAN", "J"), ("SIGIMEAN", "Q")):
        mtz.add_column(lab, typ)
    c = gemmi.UnitCell(*cell)
    rows = []
    for h in gemmi.make_miller_array(c, mtz.spacegroup, D_HIGH, D_LOW):
        d = c.calculate_d(tuple(int(x) for x in h))
        if keep(d):
            rows.append((*[int(x) for x in h], 100.0, 5.0))
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    return mtz


def _only(findings):
    assert len(findings) == 1, findings
    return findings[0]


# ------------------------------------------- a complete dataset passes


def test_a_complete_dataset_is_not_flagged():
    """The first requirement: a complete dataset raises no flag."""
    f = _only(D.completeness(Context(mtz=_mtz())))
    assert f.severity == INFO
    assert "at or above the target" in f.summary
    assert f.fix == ""


def test_the_passing_finding_still_states_the_figures():
    """A silent pass is indistinguishable from a check that declined."""
    f = _only(D.completeness(Context(mtz=_mtz())))
    assert "per cent overall" in f.summary
    assert "the package default" in f.evidence
    assert f.basis


# -------------------------------- an incomplete dataset is flagged and
#                                  given a limit that actually works


def _thin_outer(frac=0.15, edge=2.2):
    """Keep only `frac` of the reflections beyond `edge`."""
    rng = np.random.default_rng(20261112)

    def keep(d):
        return d > edge or rng.random() < frac
    return _mtz(keep)


def test_a_thin_outer_shell_is_flagged_upstream():
    f = _only(D.completeness(Context(mtz=_thin_outer())))
    assert f.severity == UPSTREAM, f.severity
    assert "below the" in f.summary and "target" in f.summary


def test_the_suggested_limit_actually_reaches_the_target():
    """The central control. A limit that does not reach the target is
    worse than no suggestion, because a depositor would act on it."""
    mtz = _thin_outer()
    f = _only(D.completeness(Context(mtz=mtz)))
    assert "restating the limit at about" in f.fix
    limit = float(f.fix.split("at about")[1].split("A")[0])
    rows = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS)["shells"]
    keep = [r for r in rows if r["d_high"] >= limit - 1e-6]
    o = sum(r["observed"] for r in keep)
    e = sum(r["expected"] for r in keep)
    assert 100 * o / e >= D.COMPLETENESS_TARGET_PCT, (100 * o / e, limit)
    assert keep[-1]["percent"] >= D.COMPLETENESS_TARGET_PCT


def test_the_suggested_limit_is_the_coarsest_that_works():
    """Giving up more data than the target needs is a real cost."""
    mtz = _thin_outer()
    rows = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS)["shells"]
    got = D._limit_reaching(rows, D.COMPLETENESS_TARGET_PCT)
    assert got is not None
    finer = [r for r in rows if r["d_high"] < got["limit_A"] - 1e-9]
    for r in finer:
        keep = [x for x in rows if x["d_high"] >= r["d_high"] - 1e-9]
        o = sum(x["observed"] for x in keep)
        e = sum(x["expected"] for x in keep)
        assert not (100 * o / e >= D.COMPLETENESS_TARGET_PCT
                    and r["percent"] >= D.COMPLETENESS_TARGET_PCT), (
            f"{r['d_high']} also reaches the target and is finer than "
            f"{got['limit_A']}")


def test_a_dataset_no_limit_can_rescue_says_so():
    """Where the shortfall is in the collection, not the cut."""
    rng = np.random.default_rng(7)
    mtz = _mtz(lambda d: rng.random() < 0.5)
    f = _only(D.completeness(Context(mtz=mtz)))
    assert f.severity == UPSTREAM
    assert "cannot be met by restating the limit" in f.fix
    assert "collection rather than in the cut" in f.fix


# ------------------------------------------------------ the override


def test_a_callers_target_changes_the_verdict():
    mtz = _thin_outer(frac=0.95, edge=2.2)
    strict = _only(D.completeness(Context(mtz=mtz)))
    loose = _only(D.completeness(Context(
        mtz=mtz, standards={"completeness_target_percent": 50.0})))
    assert strict.severity == UPSTREAM
    assert loose.severity == INFO


def test_an_override_is_visible_in_the_finding():
    """A reader must be able to tell which standard produced a verdict."""
    f = _only(D.completeness(Context(
        mtz=_thin_outer(), standards={"completeness_target_percent": 80.0})))
    assert "80.0 per cent" in f.summary
    assert "overriding the package default" in f.evidence
    assert str(D.COMPLETENESS_TARGET_PCT) in f.evidence


def test_the_default_is_stated_as_the_default():
    f = _only(D.completeness(Context(mtz=_thin_outer())))
    assert "the package default" in f.evidence
    assert "overriding" not in f.evidence


# --------------------------------------------- it cannot invent a figure


def test_a_file_without_symmetry_reports_not_measured():
    """An observed count alone is not a completeness."""
    mtz = _mtz()
    mtz.spacegroup = None
    f = _only(D.completeness(Context(mtz=mtz)))
    assert f.measured is False
    assert "NOT measured" in f.summary
    assert "assume what is being" in f.evidence


def test_no_reflection_file_is_silent():
    """Nothing to compare, and firing would accuse correct work."""
    assert D.completeness(Context(mtz=None)) == []


# ------------------------------ the journal figures are a separate claim


def test_the_journal_figures_are_reported_as_a_separate_claim():
    """Both thresholds appear, the page is named, and the sentence says
    which quantity the footnote applies to.

    The footnote is on the Evaluation criteria page and not in Notes for
    Authors, and it asks for an explanation rather than requiring one.
    Table 3 is the data collection and processing table, so the figure
    the footnote applies to is the processing completeness a depositor
    states and not the one computed here from the reflections. The
    journal condition and the target are therefore different quantities,
    not one quantity at two levels.
    """
    f = _only(D.completeness(Context(mtz=_thin_outer())))
    assert str(D.ACTA_OVERALL_TRIGGER_PCT) in f.evidence
    assert str(D.ACTA_OUTER_SHELL_TRIGGER_PCT) in f.evidence
    assert "Evaluation criteria" in f.evidence
    assert "asks for a written explanation" in f.evidence
    assert "requires a written explanation" not in f.evidence
    assert "processing" in f.evidence


def test_the_journal_figures_are_stated_as_not_applying_when_they_do_not():
    """Absence of a trigger is said, not left to be inferred."""
    f = _only(D.completeness(Context(
        mtz=_thin_outer(frac=0.8, edge=2.2))))
    assert "Neither applies to the figures computed here." in f.evidence


def test_the_target_and_the_journal_figures_are_different_numbers():
    """If they were equal the separation above could not be tested."""
    assert D.COMPLETENESS_TARGET_PCT != D.ACTA_OVERALL_TRIGGER_PCT
    assert D.COMPLETENESS_TARGET_PCT != D.ACTA_OUTER_SHELL_TRIGGER_PCT


# ----------------------------------------- the expectation is generated


def test_the_expectation_is_not_taken_from_the_inner_shells():
    """A dataset thinned everywhere still reads as incomplete.

    An expected count estimated from the inner shells would make a
    uniformly thinned dataset read as complete, because every shell
    would match the average of the others. The expected set is generated
    from the cell and symmetry instead.
    """
    rng = np.random.default_rng(11)
    mtz = _mtz(lambda d: rng.random() < 0.6)
    rows = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS)["shells"]
    pct = [r["percent"] for r in rows]
    assert all(p is not None and 40 < p < 80 for p in pct), pct
    f = _only(D.completeness(Context(mtz=mtz)))
    assert f.severity == UPSTREAM


# ------------------------- the archive's definition, and the other one
#
# The archive's figure is the wwPDB's DataCompleteness. It counts a
# reflection only where its intensity is positive, against a denominator
# generated from infinity. That definition reproduces DataCompleteness
# exactly on two reports of one structure, and these controls pin both
# parts of it: the numerator and the denominator.


def _mtz_with_negatives(frac=0.25):
    """Intensities where a known fraction are non-positive."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(SG)
    mtz.add_dataset("d")
    for lab, typ in (("IMEAN", "J"), ("SIGIMEAN", "Q")):
        mtz.add_column(lab, typ)
    c = gemmi.UnitCell(*CELL)
    rng = np.random.default_rng(20261112)
    rows, neg = [], 0
    for h in gemmi.make_miller_array(c, mtz.spacegroup, D_HIGH, D_LOW):
        i = [int(x) for x in h]
        if rng.random() < frac:
            rows.append((*i, -50.0, 5.0))
            neg += 1
        else:
            rows.append((*i, 100.0, 5.0))
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    return mtz, neg, len(rows)


def test_a_non_positive_intensity_does_not_count():
    mtz, neg, total = _mtz_with_negatives()
    arch = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS,
                                  archive_rule=True)
    own = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS,
                                 archive_rule=False)
    assert arch["archive_rule_applied"] is True
    assert arch["rows_dropped_as_non_positive"] == neg
    # Compared on the totals, not the shell sums: a reflection at
    # exactly the low-resolution edge falls outside every shell, so a
    # shell-sum comparison is off by that one row and would be a test of
    # the binning rather than of the filter.
    assert own["total_observed"] - arch["total_observed"] == neg, (
        own["total_observed"], arch["total_observed"], neg)


def test_the_two_definitions_are_both_reported():
    """Both legitimate definitions are reported, and the finding says
    which one carries the verdict, so a figure under one definition is
    not compared with a figure under the other unannounced."""
    mtz, neg, _ = _mtz_with_negatives()
    f = _only(D.completeness(Context(mtz=mtz)))
    assert "COUNTED THE ARCHIVE'S WAY" in f.evidence
    assert f"{neg} row(s) were dropped as non-positive" in f.evidence
    assert "Counting every usable row instead gives" in f.evidence
    assert "the archive's carries the verdict" in f.evidence


def _mtz_amplitudes():
    """An F/SIGF file. `_mtz` builds IMEAN, so it cannot test this."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(SG)
    mtz.add_dataset("d")
    for lab, typ in (("F", "F"), ("SIGF", "Q")):
        mtz.add_column(lab, typ)
    c = gemmi.UnitCell(*CELL)
    rows = [(*[int(x) for x in h], 100.0, 5.0)
            for h in gemmi.make_miller_array(c, mtz.spacegroup,
                                             D_HIGH, D_LOW)]
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    return mtz


def test_an_amplitude_file_is_counted_on_its_amplitudes():
    """An F deposit is counted on positive amplitudes, and the finding
    names that numerator.

    The positive filter applies to amplitudes as well as to intensities.
    The two definitions agree only for a file whose amplitudes are all
    positive, where the filter removes nothing.

    Measured over the 17 entries of `bench/cohort_files` carrying both
    quantities, against each entry's own `DataCompleteness`: the
    positive-amplitude count matches for 13 and every usable row for 4,
    at a mean absolute error of 0.803 against 2.769. On `1ZZM` the two
    read 99.23 and 100.00 against a report of 99.16, so the filter has
    an effect and the archive follows it.

    `bench/measure_completeness_numerator.py` is the measurement.
    """
    f = _only(D.completeness(Context(mtz=_mtz_amplitudes())))
    assert "its amplitude is POSITIVE" in f.evidence
    assert "COUNTED THE ARCHIVE'S WAY" in f.evidence
    # Not on its intensities: a file carrying amplitudes is counted on
    # them whatever else it holds.
    assert "its intensity is POSITIVE" not in f.evidence


def test_the_expected_set_is_generated_from_infinity():
    """The archive's denominator includes the lowest-resolution indices,
    which sit behind the beamstop and are routinely unmeasured. Taking
    the file's own low-resolution limit silently omits them."""
    mtz = _mtz()
    e = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS)["total_expected"]
    from_file_low = len(gemmi.make_miller_array(
        mtz.cell, mtz.spacegroup, mtz.resolution_high(),
        mtz.resolution_low()))
    from_infinity = len(gemmi.make_miller_array(
        mtz.cell, mtz.spacegroup, mtz.resolution_high(), 0.0))
    assert e == from_infinity, (e, from_infinity)
    assert from_infinity >= from_file_low


def test_dropping_every_row_does_not_read_as_complete():
    """The negative control for the filter: if it dropped everything the
    completeness must go to zero, not to a pass."""
    mtz, _, _ = _mtz_with_negatives(frac=1.0)
    arch = D._completeness_shells(mtz, D.COMPLETENESS_SHELLS,
                                  archive_rule=True)
    assert sum(r["observed"] for r in arch["shells"]) == 0
    f = _only(D.completeness(Context(mtz=mtz)))
    assert f.severity == UPSTREAM
    assert "0.0 per cent overall" in f.summary
