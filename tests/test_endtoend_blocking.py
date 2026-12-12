# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What stops the chain before editing, and what does not."""
from __future__ import annotations

import ast
import inspect
import pathlib

from depverdict import endtoend as E


def _chain_source() -> str:
    return pathlib.Path(inspect.getsourcefile(E)).read_text()


def test_a_missing_annotation_is_not_counted_as_a_blocker() -> None:
    """A mandatory annotation that is missing is a request, not a defect.

    The chain's blocker count reads `BLOCKER` alone. A `REQUIRED`
    finding, such as "source organism is not recorded", is an input the
    depositor supplies at deposition. It says nothing about whether
    moving an atom is safe, so it does not stop the chain before
    editing.
    """
    src = _chain_source()
    assert '"blockers": _counts.get("BLOCKER", 0),' in src, (
        "the blocker count must read BLOCKER alone")
    assert 'sum(_counts.get(k, 0) for k in ("BLOCKER", "REQUIRED"))' \
        not in src, (
            "REQUIRED is counted as blocking again")


def test_what_is_owed_is_still_counted_and_reported() -> None:
    """Proceeding past a missing annotation is recorded.

    The count of `REQUIRED` findings is kept under its own name,
    `annotations_still_owed`, and the step line reports it, so a chain
    that goes on to edit still states that the file is not yet
    depositable.
    """
    src = _chain_source()
    assert '"annotations_still_owed": _counts.get("REQUIRED", 0),' in src
    assert "still owed by the" in src


def test_a_real_blocker_still_stops_the_chain() -> None:
    """A blocking finding stops the chain before editing.

    The stop is read from the parsed source, because the branch is
    reached only on a package carrying a blocker, and a run-time check
    would cover only the packages a suite holds.
    """
    src = _chain_source()
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        seg = ast.get_source_segment(src, node) or ""
        # The arm keys on the blockers that make editing unsafe: a
        # zero-occupancy finding is a readiness item and does not stop the
        # chain (`endtoend.READINESS_BLOCKERS`), every other BLOCKER does.
        if 'out["deposition_check"]["blockers_that_stop_editing"]' \
                not in seg:
            continue
        # The arm must set the blocked verdict and return.
        assert "BLOCKED" in seg, seg[:200]
        assert "return" in seg, seg[:200]
        found = True
    assert found, (
        "no arm stops the chain on a blocking finding any more")


def test_a_stopped_chain_names_the_findings_that_stopped_it(
        tmp_path, monkeypatch) -> None:
    """A run stopped before editing names the blocking check, in the
    structured record, in the step line and in `why`, so the record of a
    stopped run says what stopped it.

    The deposition check is replaced by one that reports a single blocking
    finding and a readiness item, and every route to the validation service
    raises, so nothing is sent whatever the chain does.
    """
    import pathlib as _p

    from depverdict import endtoend as E
    from depverdict import fetch_report
    from depverdict.checks.occupancy import ZERO_OCCUPANCY_SUMMARY
    synth = _p.Path(__file__).resolve().parent / "synthetic"
    if not (synth / "synthetic.cif").is_file():
        import pytest
        pytest.skip("NOT RUN, not a pass: tests/synthetic is absent; "
                    "tests/make_synthetic.py builds it")

    def checked(*a, **k):
        return {"inputs_intact": True,
                "counts": {"BLOCKER": 2},
                "findings": [
                    {"check": "entity.chain_connectivity",
                     "severity": "BLOCKER",
                     "summary": "13 adjacent pairs are not bonded",
                     "fix": "rebuild the chain or declare the gaps"},
                    {"check": "format.occupancy",
                     "severity": "BLOCKER",
                     "summary": "4 atom(s) " + ZERO_OCCUPANCY_SUMMARY,
                     "fix": "decide on them"}]}

    def no_transfer(*a, **k):
        raise AssertionError("the chain reached the validation service")
    monkeypatch.setattr(E.run_mod, "run", checked)
    for name in ("fetch", "request", "submit"):
        if hasattr(fetch_report, name):
            monkeypatch.setattr(fetch_report, name, no_transfer)
    out = E.chain(str(synth / "synthetic.cif"), str(tmp_path / "out"),
                  structure_factors=str(synth / "synthetic.mtz"),
                  **{fetch_report.CONSENT_ARG: True})
    assert out["verdict"] == E.BLOCKED, out.get("why")
    dc = out["deposition_check"]
    assert [b["check"] for b in dc["blocking_findings"]] == [
        "entity.chain_connectivity"], dc["blocking_findings"]
    assert "entity.chain_connectivity" in out["why"]
    assert "entity.chain_connectivity" in out["steps"][-1]
    # A readiness item is not a reason the chain stopped.
    assert "format.occupancy" not in out["steps"][-1]
    assert [r["check"] for r in dc["readiness_items_for_the_depositor"]] \
        == ["format.occupancy"]
