# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The driver builds the `operations` argument, which the policy leaves out."""
from __future__ import annotations

from depverdict.orchestrate import driver as D


def _state(**over):
    """A state carrying report outlier rows in the shape `state_of` emits.

    The state is built here rather than read from a file, so the test
    carries its own input and runs on any machine.
    """
    st = {
        "validation_flags": {
            "angle": {"status": "MEASURED", "outliers": [
                {"where": "A/126", "atoms": ["CA", "CB", "CG"],
                 "observed": 118.14, "z": 5.54,
                 "report_mean": 112.6, "report_stdev": 1.0},
                {"where": "B/27", "atoms": ["N", "CA", "C"],
                 "observed": 125.459, "z": 6.88,
                 "report_mean": 110.8, "report_stdev": 2.13},
            ]},
            "bond": {"status": "MEASURED", "outliers": [
                {"where": "A/238", "atoms": ["CB", "CG"],
                 "observed": 1.419, "z": -5.53,
                 "report_mean": 1.53, "report_stdev": 0.02},
            ]},
        },
    }
    st.update(over)
    return st


def test_an_angle_row_becomes_an_angle_operation() -> None:
    """An angle row in the state becomes an angle operation.

    `R15` recommends `geometry.apply` and supplies no `operations`,
    because that list is built by `geometry.fix.propose` and `policy`
    imports nothing from the package. The driver builds the list from
    the state's outlier rows, so the recommendation is driven with its
    required argument and the cycle does not fall through to a
    refinement.
    """
    ops, why = D._operations_from_state(
        _state(), {"required": ["operations"], "sub_operation": "angle"})
    assert ops, why
    assert all(o["op"] == "angle" for o in ops), ops
    one = next(o for o in ops if o["seqid"] == 126)
    assert one["chain"] == "A"
    assert one["atoms"] == ["CA", "CB", "CG"]
    # The report's own figures travel with the operation. A
    # recommendation justified by the report's bar is driven with the
    # report's target rather than the library's, so that it corrects
    # toward the number it was justified by.
    assert one["report_mean"] == 112.6
    assert one["report_stdev"] == 1.0


def test_an_n_ca_c_angle_becomes_a_tau_operation() -> None:
    """An N-CA-C angle row becomes a `tau` operation.

    An N-CA-C angle asserts something different from a side-chain
    branch angle, and `propose` selects `geometry.tau` for it. The
    driver calls `propose` rather than restating the rule, so the
    selection holds with one definition of it.
    """
    ops, _ = D._operations_from_state(
        _state(), {"required": ["operations"], "sub_operation": "tau"})
    assert ops, "no tau operation was proposed for an N-CA-C angle"
    assert all(o["op"] == "tau" for o in ops), ops
    assert ops[0]["seqid"] == 27


def test_the_sub_operation_filters_the_list() -> None:
    """One function implements four sub-operations.

    The catalogue carries a row per sub-operation, so driving the
    whole list under one row would log edits under a claim that row
    does not make.
    """
    bonds, _ = D._operations_from_state(
        _state(), {"required": ["operations"], "sub_operation": "bond"})
    assert [o["op"] for o in bonds] == ["bond"], bonds
    assert bonds[0]["atoms"] == ["CB", "CG"]


def test_a_state_with_no_rows_is_not_an_error() -> None:
    """Nothing to propose is not a failure.

    A state with no outlier rows returns an empty list and a reason
    that says there is nothing to propose. A structure with no covalent
    outliers is a valid input, and the reason lets a caller tell that
    case from a run that could not proceed.
    """
    ops, why = D._operations_from_state(
        {"validation_flags": {}},
        {"required": ["operations"], "sub_operation": "angle"})
    assert ops == []
    assert "nothing to propose" in why


def test_no_state_at_all_is_refused_with_a_reason() -> None:
    """With no state record the builder refuses and gives the reason, so
    a missing state is distinguishable from a state with nothing to do."""
    ops, why = D._operations_from_state(
        None, {"required": ["operations"], "sub_operation": "angle"})
    assert ops == []
    assert "no state record" in why


def test_an_unmeasured_class_contributes_no_rows() -> None:
    """A class the report did not assess is not a class it found clean."""
    st = _state()
    st["validation_flags"]["angle"]["status"] = "NOT MEASURED"
    ops, _ = D._operations_from_state(
        st, {"required": ["operations"], "sub_operation": "angle"})
    assert ops == [], ops


def _four_rows():
    """Four rows that separate the four behaviours.

    A/126 passes both conditions. A/200 is no longer past the report's
    bar. A/300 has no applicable library correction. B/900 is a ligand
    row that passes both.
    """
    return [
        {"where": "A/126", "atoms": ["CA", "CB"], "kind": "bond",
         "observed": 1.42, "library_ideal": 1.53,
         "library_sigma": 0.02, "z": 5.5,
         "still_past_the_report_s_bar": True,
         "library_correction_applicable": True},
        {"where": "A/200", "atoms": ["CA", "CB"], "kind": "bond",
         "observed": 1.41, "library_ideal": 1.53,
         "library_sigma": 0.02, "z": 6.0,
         "still_past_the_report_s_bar": False,
         "library_correction_applicable": True},
        {"where": "A/300", "atoms": ["CA", "CB"], "kind": "bond",
         "observed": 1.40, "library_ideal": 1.53,
         "library_sigma": 0.02, "z": 6.5,
         "still_past_the_report_s_bar": True,
         "library_correction_applicable": False},
        {"where": "B/900", "atoms": ["C1", "C2"], "kind": "bond",
         "observed": 1.38, "library_ideal": 1.53,
         "library_sigma": 0.02, "z": 7.0,
         "still_past_the_report_s_bar": True,
         "library_correction_applicable": True, "comp": "PNM"},
    ]


def _state_with(rows):
    return {"validation_flags": {
        "bond": {"status": "MEASURED", "outliers": rows}}}


def _at(ops):
    return sorted({f"{o.get('chain')}/{o.get('seqid')}" for o in ops})


def test_a_decision_on_one_residue_builds_only_that_residue():
    """A decision that names a residue builds operations for it alone.

    `_operations_from_state` receives the decision as well as `state`
    and `call`, and keeps only the outlier rows at the residue the
    decision names. A decision the phase gate admits as a protein
    correction therefore cannot edit a ligand in the same call, which
    preserves the ordering the gate enforces.
    """
    st = _state_with(_four_rows())
    ops, why = D._operations_from_state(
        st, {"sub_operation": "bond"}, decision={"where": "A/126"})
    assert _at(ops) == ["A/126"], (_at(ops), why)

    # A ligand decision builds only the ligand, so the scoping follows
    # the named residue and is not a protein-only filter.
    ops2, _ = D._operations_from_state(
        st, {"sub_operation": "bond"}, decision={"where": "B/900"})
    assert _at(ops2) == ["B/900"], _at(ops2)


def test_the_builder_applies_the_conditions_the_BRANCH_applies():
    """The builder drops the rows the deciding branch declines.

    `R15` declines a row that is no longer past the report's bar and a
    row with no applicable library correction. The builder reads both
    conditions from the row, so the list it builds carries only the
    rows the branch accepted.
    """
    st = _state_with(_four_rows())
    ops, _ = D._operations_from_state(st, {"sub_operation": "bond"})
    got = _at(ops)
    assert "A/200" not in got, (
        f"a row no longer past the report's bar was built: {got}")
    assert "A/300" not in got, (
        f"a row with no applicable library correction was built: {got}")
    assert got == ["A/126", "B/900"], got


def test_the_refusal_SAYS_a_condition_dropped_the_row():
    """A row dropped silently is indistinguishable from one absent.

    The count of condition-dropped rows is reported in the refusal, so
    a caller can tell "there was no such row" from "the branch's own
    conditions removed it".
    """
    st = _state_with(_four_rows())
    ops, why = D._operations_from_state(
        st, {"sub_operation": "bond"}, decision={"where": "A/200"})
    assert ops == [], ops
    assert "dropped by the branch" in why, why


def test_an_unscoped_decision_still_builds_the_whole_set():
    """A decision that names no target builds the whole set.

    A state-scope branch proposes over the whole model, so the scoped
    and unscoped cases are distinguished by whether the decision names
    a target.
    """
    st = _state_with(_four_rows())
    for dec in (None, {}, {"where": ""}, {"where": None}):
        ops, why = D._operations_from_state(
            st, {"sub_operation": "bond"}, decision=dec)
        assert _at(ops) == ["A/126", "B/900"], (dec, _at(ops), why)
