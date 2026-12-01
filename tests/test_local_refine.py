# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the anchored local refinement.

The controls cover what the operation claims: that the correction
happened, that it stayed local, and that a run whose anchoring was not
verified is recorded as unverified. Whether a correction is right is
outside that claim.

None of these runs REFMAC: where a run is needed, it is replaced by a
stub that supplies a log. The controls that need the case model are
marked and skip with a reason, so that a control that did not run is
distinguishable from one that passed.
"""
import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import json
import pathlib

import pytest

from depverdict.refine import local

CASE = pathlib.Path(
    case_fixtures.path("full_round5_model"))
#: The residue the controls free, from the local fixture map.
E = case_fixtures.expected("local_refine")
T = tuple(E["target"]) if E else None
needs_case = pytest.mark.skipif(
    not CASE.exists() or not E,
    reason=f"needs local unpublished case data at {CASE}, and its "
           f"expected values in the local fixture map; not copied "
           f"here")


@needs_case
def test_a_missing_target_is_reported_not_skipped():
    """A target that is not in the model is reported, not skipped.

    It is listed under `missing_targets`, so that a free set smaller than
    the caller asked for is visible and a result is not attributed to
    residues that were never freed.
    """
    sel = local.free_set(str(CASE), [T, ("Z", 9999)])
    assert sel["missing_targets"] == ["Z/9999"]
    assert T in sel["free"]


@needs_case
def test_neighbours_are_freed_with_the_target_and_can_be_turned_off():
    """A link angle belongs to two residues; holding one pins it."""
    with_n = local.free_set(str(CASE), [T], neighbours=1)
    c, s = T
    assert sorted(with_n["free"]) == [(c, s - 1), (c, s), (c, s + 1)]
    alone = local.free_set(str(CASE), [T], neighbours=0)
    assert alone["free"] == [T]
    assert alone["n_hold"] > with_n["n_hold"]


@needs_case
def test_the_two_sets_partition_the_model():
    """Every residue is either held or freed, and none is both."""
    sel = local.free_set(str(CASE), [T])
    free, hold = set(sel["free"]), set(sel["hold"])
    assert not (free & hold)
    assert len(free) + len(hold) == sel["n_free"] + sel["n_hold"]


@needs_case
def test_nothing_freed_raises_rather_than_holding_everything():
    """Negative control on the selection.

    With no target in the model the hold set would be the whole
    structure, and the run would be a plain refinement recorded as a
    local one. The call raises instead.
    """
    with pytest.raises(local.NothingFreed):
        local.refine_locally(str(CASE), "ignored.mtz", "/tmp/never",
                             targets=[("Z", 9999)])


def test_an_imposed_count_of_zero_is_refused(monkeypatch, tmp_path):
    """REFMAC accepts four of five harmonic forms and imposes nothing.

    Exit status 0 therefore does not show that the anchoring was applied.
    The count of harmonic restraints in the log does, and a count of zero
    raises, so that a plain refinement is not read as an anchored one.
    """
    from depverdict.refine import anchor, refmac

    log = tmp_path / "refmac.log"
    log.write_text("Number of harmonic restraints =        0\n")
    monkeypatch.setattr(local, "free_set", lambda *a, **k: {
        "free": [("A", 1)], "hold": [("A", 2)], "n_free": 1, "n_hold": 1,
        "missing_targets": []})
    monkeypatch.setattr(anchor, "keywords",
                        lambda *a, **k: ["exte harmonic first chain A "
                                         "residue 2 atom CA sigma 0.02"])
    monkeypatch.setattr(refmac, "run",
                        lambda *a, **k: {"log": str(log), "xyzout": "x.cif"})
    with pytest.raises(local.NotLocal) as exc:
        local.refine_locally("m.cif", "d.mtz", str(tmp_path / "out"),
                             targets=[("A", 1)])
    assert "imposing 0" in str(exc.value)


def test_an_absent_count_is_refused_too(monkeypatch, tmp_path):
    """A log that reports no count establishes nothing either way."""
    from depverdict.refine import anchor, refmac

    log = tmp_path / "refmac.log"
    log.write_text("Refinement complete.\n")
    monkeypatch.setattr(local, "free_set", lambda *a, **k: {
        "free": [("A", 1)], "hold": [("A", 2)], "n_free": 1, "n_hold": 1,
        "missing_targets": []})
    monkeypatch.setattr(anchor, "keywords", lambda *a, **k: ["exte harmonic x"])
    monkeypatch.setattr(refmac, "run",
                        lambda *a, **k: {"log": str(log), "xyzout": "x.cif"})
    with pytest.raises(local.NotLocal) as exc:
        local.refine_locally("m.cif", "d.mtz", str(tmp_path / "out"),
                             targets=[("A", 1)])
    assert "cannot be established" in str(exc.value)


def test_without_a_baseline_the_anchoring_is_unverified_not_effective(
        monkeypatch, tmp_path):
    """Without the unrestrained baseline, the anchoring is not assessed.

    Held and free residues move by different amounts whether or not
    anything is restrained: in one measured case the free set moved
    about a fifth more than the held set with no restraint, a ratio
    that an absolute threshold would read as anchoring. Without
    the unrestrained baseline the displacements are therefore not
    evidence of anchoring, and the record gives `anchoring_effective` as
    None with the reason.
    """
    from depverdict.refine import anchor, refmac

    log = tmp_path / "refmac.log"
    log.write_text("Number of harmonic restraints =      571\n")
    monkeypatch.setattr(local, "free_set", lambda *a, **k: {
        "free": [("A", 1)], "hold": [("A", 2)], "n_free": 1, "n_hold": 1,
        "missing_targets": []})
    monkeypatch.setattr(anchor, "keywords", lambda *a, **k: ["exte harmonic x"])
    monkeypatch.setattr(refmac, "run",
                        lambda *a, **k: {"log": str(log), "xyzout": "x.cif"})
    monkeypatch.setattr(anchor, "displacement",
                        lambda *a, **k: {"hold_mean": 0.05, "free_mean": 0.20})

    rec = local.refine_locally("m.cif", "d.mtz", str(tmp_path / "out"),
                               targets=[("A", 1)], baseline=False)
    assert rec["anchoring_effective"] is None
    assert rec["baseline"] is None
    assert "cannot be read as evidence" in rec["anchoring_evidence"]
    # The displacements are still reported: the measurements stand, and
    # only the inference from them is unavailable.
    assert rec["displacement"]["hold_mean"] == 0.05


def test_the_record_names_what_it_cannot_establish():
    assert "cannot establish that a correction is right" in local.__doc__
