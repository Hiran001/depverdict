# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the depositor is told about a hand correction under criteria
version 10: a kept correction whose model carries more contacts than its
paired twin is asked about, with each added contact; a reading that is not
a finite number is named and not read; the C-alpha question names the
contacts each attempt added; and an `--improve` status for a run whose
model changed does not read as unchanged.

The rows are built here with invented readings; nothing is read from
outside the repository.
"""
from __future__ import annotations

import importlib.util
import math
import pathlib

import pytest

from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent


def _row(per, *, contacts=None, op="ligand.rebuild_hand", where="B/1",
         outcome=None):
    from depverdict.refine import local
    r = {"iteration": 3, "outcome": outcome or driver.ACCEPTED,
         "why": "kept under the rule for a correction toward the declared "
                "component",
         "decision": {"operation_id": op, "where": where},
         "density_reported": {"ran": True, "decides": False,
                              "definition": local.REFINED_OMIT_DEFINITION,
                              "per_atom": per}}
    if contacts is not None:
        r["paired_twin"] = {"measured": True, "contacts": contacts}
    return r


ADDED = {"listed": True, "net_against_twin": 2,
         "added_against_twin": [
             {"atoms": ["A/3 THR OG1", "B/1 LIG C7"], "overlap_A": 0.471},
             {"atoms": ["A/7 LYS NZ", "B/1 LIG O5"], "overlap_A": 0.445}],
         "gone_against_twin": []}
HIGHER = {"C1": {"original": 0.43, "corrected": 1.17}}


def test_a_kept_correction_that_added_contacts_is_put_to_the_depositor():
    """The density reads higher at the corrected atoms, so the density
    alone raises nothing; the corrected model carries two more contacts
    than its twin, and that raises the question, naming both."""
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    got = questions.kept_correction_density_questions(
        [_row(HIGHER, contacts=ADDED)])
    assert len(got) == 1, got
    text = present.render(got[0])
    assert "adds contacts its paired twin does not have" in text, text
    assert "A/3 THR OG1 - B/1 LIG C7 0.471" in text, text
    assert "A/7 LYS NZ - B/1 LIG O5 0.445" in text, text
    assert "cycle 3 (ACCEPTED)" in text, text
    labels = {f["label"]: f["value"] for f in got[0]["facts"]}
    assert labels["contacts added against the paired twin, cycle 3"] == 2
    assert labels["refined omit density at C1, corrected position, cycle 3 "
                  "(sigma)"] == 1.17


def test_a_kept_correction_that_added_no_contact_asks_nothing():
    from depverdict.orchestrate import questions
    none = dict(ADDED, net_against_twin=0, added_against_twin=[])
    assert questions.kept_correction_density_questions(
        [_row(HIGHER, contacts=none)]) == []


def test_a_contact_list_not_recorded_is_named_and_not_read_as_none():
    from depverdict.orchestrate import questions
    got = questions.kept_correction_density_questions(
        [_row(HIGHER, contacts={"listed": False,
                                "why_not": "rows could not be parsed"})])
    assert len(got) == 1, got
    assert "rows could not be parsed" in str(
        got[0]["not_measured_but_bears_on_it"])


def test_a_reading_that_is_not_a_finite_number_is_named_and_not_read():
    """A NaN reading passes `isinstance(..., float)` and would make the
    mean NaN, which compares as not lower; the falling atom would then go
    unreported. It is left out of the mean and named."""
    from depverdict.orchestrate import questions
    per = {"C1": {"original": 2.0, "corrected": 0.1},
           "C2": {"original": 1.0, "corrected": math.nan},
           "C3": {"original": 1.0, "corrected": None}}
    got = questions.kept_correction_density_questions([_row(per)])
    assert len(got) == 1, got
    gaps = str(got[0]["not_measured_but_bears_on_it"])
    assert "C2" in gaps and "C3" in gaps, gaps
    assert "weaker density" in got[0]["question"], got[0]["question"]


def test_the_c_alpha_question_names_the_contacts_each_attempt_added(
        tmp_path):
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        fx = m.residue(tmp_path / "fx", "VAL", 5, turn_deg=120.0)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: the fixture could not be built "
                    f"here ({type(exc).__name__}: {exc})")
    row = _row({"CB": {"original": 1.0, "corrected": 0.5}}, contacts=ADDED,
               op="protein.fix_ca_hand", where="A/5",
               outcome=driver.ROLLED_BACK)
    got = questions.ca_hand_questions(fx["model"], [row])
    assert got, "the D residue raised no question"
    text = present.render(got[0])
    assert "A/3 THR OG1 - B/1 LIG C7 0.471" in text, text


def test_a_changed_model_does_not_report_model_unchanged():
    from depverdict import endtoend
    base = {"stop_reason": "routes_exhausted", "cycles_run": 12,
            "cycles_accepted": 4, "operations_failed": []}
    changed = endtoend.loop_status(dict(base, model_changed=True))
    assert changed["stop_means"] != endtoend.UNCHANGED, changed
    assert changed.get("model_changed") is True
    same = endtoend.loop_status(dict(base, model_changed=False))
    assert same["stop_means"] == endtoend.UNCHANGED
    assert changed["exit"] == same["exit"]
