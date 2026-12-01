# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the depositor is told about a KEPT hand correction that carries more
clash contacts at the atoms it moved than its paired twin (criteria version
10, `local_contacts`): it is asked about whatever MolProbity's whole contact
list did elsewhere, the question carries the two counts the judge compared,
and every member on both models is listed with its overlap. A kept
correction that added no contact at its atoms and none net, and whose
density reads higher, asks nothing.

The rows are built here with invented atoms and readings; nothing is read
from outside the repository.
"""
from __future__ import annotations

import pytest

from depverdict.orchestrate import driver

LOCAL = [{"atoms": ["A/30 LEU HD12", "A/7 VAL HG11"], "overlap_A": 0.47},
         {"atoms": ["A/30 LEU CD1", "A/7 VAL CG1"], "overlap_A": 0.44}]
ON_TWIN = [{"atoms": ["A/7 VAL HG21", "A/9 THR OG1"], "overlap_A": 0.39}]
GONE = [{"atoms": ["A/50 ARG HH11", "A/61 GLU OE1"], "overlap_A": 0.45},
        {"atoms": ["A/52 LYS HZ1", "A/63 ASP OD2"], "overlap_A": 0.43}]


def _row(net, *, local=LOCAL, twin=ON_TWIN):
    return {"iteration": 4, "outcome": driver.ACCEPTED,
            "decision": {"operation_id": "protein.fix_ca_hand",
                         "where": "A/7"},
            "why": "kept under the rule for a correction toward the "
                   "declared component",
            "at_the_bar": ["local_contacts_against_twin"],
            "density_reported": {"ran": True, "definition": "a test",
                                 "per_atom": {"CB": {"original": 1.07,
                                                     "corrected": 1.27}}},
            "local_contacts": {"counted": True, "bar": 2,
                               "difference": len(local) - len(twin),
                               "what_this_is": "the contacts at the atoms "
                                               "the correction moved",
                               "corrected": {"n": len(local),
                                             "pairs": list(local)},
                               "twin": {"n": len(twin),
                                        "pairs": list(twin)}},
            "paired_twin": {"measured": True, "contacts": {
                "listed": True, "added_against_twin": list(LOCAL),
                "gone_against_twin": list(GONE)[:2 - net] if net <= 0
                else [], "net_against_twin": net}}}


def _text(ch):
    from depverdict.advise import present
    return present.render(ch)


@pytest.mark.parametrize("net", [0, -1])
def test_a_kept_correction_with_contacts_added_at_its_atoms_is_asked(net):
    """One more contact at the moved atoms than on the twin, while the
    whole list did not grow: the question is raised and names every local
    member on both models."""
    from depverdict.orchestrate import questions
    got = questions.kept_correction_density_questions([_row(net)])
    assert len(got) == 1, got
    text = _text(got[0])
    assert "adds clash contacts at the atoms it moved" in text, text
    assert "A/30 LEU HD12 - A/7 VAL HG11 0.47" in text, text
    assert "A/30 LEU CD1 - A/7 VAL CG1 0.44" in text, text
    assert "A/7 VAL HG21 - A/9 THR OG1 0.39" in text, text


def test_the_kept_question_carries_the_two_counts_the_judge_compared():
    """The facts carry the count on the corrected model and on the twin,
    as the question for a correction that was not kept does."""
    from depverdict.orchestrate import questions
    got = questions.kept_correction_density_questions([_row(1)])
    assert len(got) == 1, got
    facts = {f.get("label"): f.get("value") for f in got[0]["facts"]}
    assert facts.get("clash contacts at the atoms the correction moved, "
                     "corrected model, cycle 4") == 2, facts
    assert facts.get("clash contacts at the atoms the correction moved, "
                     "paired twin, cycle 4") == 1, facts


def test_none_added_at_the_moved_atoms_and_none_net_asks_nothing():
    from depverdict.orchestrate import questions
    r = _row(0, local=[], twin=[])
    r["paired_twin"]["contacts"].update({"added_against_twin": [],
                                         "gone_against_twin": [],
                                         "net_against_twin": 0})
    r["at_the_bar"] = []
    assert questions.kept_correction_density_questions([r]) == []


def test_fewer_contacts_at_the_moved_atoms_raise_nothing_by_themselves():
    """A correction that removed a contact at its atoms (the twin carries
    it) and added none net asks nothing on that account."""
    from depverdict.orchestrate import questions
    r = _row(0, local=[], twin=ON_TWIN)
    r["paired_twin"]["contacts"].update({"added_against_twin": [],
                                         "gone_against_twin": [],
                                         "net_against_twin": 0})
    r["at_the_bar"] = []
    assert questions.kept_correction_density_questions([r]) == []
