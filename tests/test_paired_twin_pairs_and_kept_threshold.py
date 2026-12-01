# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Three properties of the criteria version 10 twin measurement and the
kept-correction question, each with a control that fails when it breaks:
each paired interval is computed for its own pair (twin against corrected,
input against twin); the contacts added are counted against the twin's own
contact list, not the cycle input's; and a kept correction whose model
carries one more contact than its twin is put to the depositor.

Invented atoms and values; the measurements are stubbed, so no program
runs.
"""
from __future__ import annotations

import pytest

from depverdict.orchestrate import driver


def _meas(pairs):
    return {"clashscore": 3.17, "r_free": 0.31,
            "secondary_detail": {"molprobity_clashes": {
                "n": len(pairs), "rows_unparsed": 0, "pairs": pairs,
                "molprobity_copy": "a copy"}}}


SHARED = ["A/9 LEU CD1", "A/12 VAL CG2", 0.45]
ON_INPUT_ONLY = ["A/40 ARG NH1", "A/44 GLU OE2", 0.57]
ON_TWIN_ONLY = ["A/3 THR OG1", "A/30 TYR OH", 0.43]
NEW = ["A/7 VAL CG1", "A/30 TYR CE1", 0.47]


@pytest.fixture
def twin_call(monkeypatch, tmp_path):
    xyz = tmp_path / "pb" / "refined.mmcif"
    xyz.parent.mkdir()
    xyz.write_text("data_x\n")
    calls = []
    st_twin, st_before, st_after = ({"tag": "twin"}, {"tag": "input"},
                                    {"tag": "corrected"})
    monkeypatch.setattr(driver, "one_block_model",
                        lambda p, m, out: (str(p), None))
    monkeypatch.setattr(driver, "state_of", lambda *a, **k: st_twin)
    monkeypatch.setattr(driver, "measurement",
                        lambda st, one, secondary=True: _meas(
                            [SHARED, ON_TWIN_ONLY]))
    monkeypatch.setattr(driver, "_summary", lambda st: {})

    def pair(a, b):
        calls.append((a["tag"], b["tag"]))
        return {("twin", "corrected"): 0.0017,
                ("input", "twin"): 0.0099}.get((a["tag"], b["tag"]),
                                                0.9), {"from": "a test"}
    monkeypatch.setattr(driver, "pair_interval", pair)
    rec = {"paired_baseline": {"ran": True, "xyzout": str(xyz),
                               "same_keywords": True},
           "moved_atoms": {"chain": "A", "seqid": 7, "atoms": ["CG1"]}}
    got = driver.paired_twin(
        rec, str(xyz), tmp_path / "cycle", state_before=st_before,
        state_after=st_after, before=_meas([SHARED, ON_INPUT_ONLY]),
        after=_meas([SHARED, ON_TWIN_ONLY, NEW]), secondary=True,
        r_free_interval=None)
    return got, calls


def test_each_interval_is_computed_for_its_own_pair(twin_call):
    got, calls = twin_call
    assert sorted(calls) == [("input", "twin"), ("twin", "corrected")], calls
    assert got["interval_against_corrected"] == 0.0017, got
    assert got["interval_against_input"] == 0.0099, got


def test_the_contacts_added_are_against_the_twin_not_the_input(twin_call):
    got, _ = twin_call
    ct = got["contacts"]
    assert ct["listed"] is True, ct
    assert [c["atoms"] for c in ct["added_against_twin"]] == [
        sorted(NEW[:2])], ct
    assert ct["net_against_twin"] == 1, ct


def test_a_kept_correction_one_net_contact_up_is_asked():
    from depverdict.orchestrate import questions
    row = {"iteration": 3, "outcome": driver.ACCEPTED,
           "decision": {"operation_id": "protein.fix_ca_hand",
                        "where": "A/7"},
           "why": "kept",
           "density_reported": {"ran": True, "definition": "a test",
                                "per_atom": {"CB": {"original": 1.07,
                                                    "corrected": 1.27}}},
           "paired_twin": {"measured": True, "contacts": {
               "listed": True,
               "added_against_twin": [{"atoms": sorted(NEW[:2]),
                                       "overlap_A": 0.47}],
               "gone_against_twin": [], "net_against_twin": 1}}}
    got = questions.kept_correction_density_questions([row])
    assert len(got) == 1 and "A/7 VAL CG1" in str(got[0]), got
