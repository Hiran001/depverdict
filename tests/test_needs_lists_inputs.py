# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The shopping list names every input a depositor must still provide.

`ABSENCE_CLOSED_BY` classifies a set of checks by name. A finding of a
listed severity from any other check is placed in its own bucket,
`not_classified`, whose rows state that who closes them is not
recorded. A table extended per check would omit the next check added,
and the bucket keeps such a finding in the list. Absent merged
observations and an absent free-set flag are listed as files to supply.

The list is scoped to findings that ask for something. An INFO finding
states something and asks for nothing, so it does not enter a list of
what to supply.

ON NOTHING: with no findings the list is empty, which is correct and
is not a pass about the model: `n` is zero and the caller is told what
that means.

Not assessed: whether each item is attributed to the right party. The
controls establish that no finding of a listed severity is absent from
the list.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import needs as N                           # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _f(check, severity, summary=""):
    return {"check": check, "severity": severity,
            "summary": summary or check}


def test_no_listed_severity_finding_disappears() -> None:
    """Every finding of a listed severity reaches some bucket."""
    findings = [
        _f("data.structure_factors_supplied", "BLOCKER"),
        _f("data.free_set", "BLOCKER"),
        _f("data.cell_and_symmetry", "WARNING"),
        _f("entity.tag_declared", "WARNING"),
        _f("some.check_nobody_classified", "REQUIRED"),
        _f("another.unclassified_one", "UNCHECKED"),
    ]
    d = N.needs(findings)
    buckets = ("supply_a_file", "answer_a_question", "find_a_file",
               "not_classified")
    placed = {x["raised_by"] for k in buckets for x in (d.get(k) or [])}
    missing = sorted({f["check"] for f in findings} - placed)
    assert not missing, (
        f"these findings reached no bucket and are invisible on the one "
        f"surface a depositor asks for a shopping list: {missing}")
    assert d["n"] == sum(len(d.get(k) or []) for k in buckets), (
        "the reported total does not count every bucket")
    print(f"  ok   {len(findings)} findings, {d['n']} items, none lost")


def test_the_reflection_inputs_are_named() -> None:
    """The merged observations and the free-set flag appear, both as
    files to supply."""
    d = N.needs([_f("data.structure_factors_supplied", "BLOCKER"),
                 _f("data.free_set", "BLOCKER")])
    supplied = " ".join(x["item"] for x in d["supply_a_file"]).lower()
    assert "reflection" in supplied or "merged" in supplied, supplied
    assert "free-set" in supplied or "free set" in supplied, supplied
    assert len(d["supply_a_file"]) == 2, d["supply_a_file"]
    print("  ok   the merged observations and the free-set flag are "
          "listed as files to supply")


def test_an_info_finding_does_not_enter_the_list() -> None:
    """The scoping arm: an INFO finding asks for nothing and is not
    listed, which keeps the list distinct from the report."""
    d = N.needs([_f("some.unclassified_info", "INFO"),
                 _f("another.one", "INFO")])
    assert d["n"] == 0, (
        f"an INFO finding entered a list of what to supply: {d}")
    print("  ok   an INFO finding asks for nothing and is not listed")


def test_an_unclassified_finding_says_so() -> None:
    """An unclassified finding is listed, and its row states that who
    closes it is not recorded."""
    d = N.needs([_f("brand.new_check", "REQUIRED", "something is absent")])
    rows = d["not_classified"]
    assert len(rows) == 1, rows
    assert "not record" in rows[0]["why"] or "does not record" in rows[0]["why"]
    assert rows[0]["raised_by"] == "brand.new_check"
    print("  ok   an unclassified finding is listed and says who closes "
          "it is unrecorded")


def test_nothing_in_gives_an_empty_list_that_claims_nothing() -> None:
    d = N.needs([])
    assert d["n"] == 0
    assert d.get("what_this_is_not"), (
        "an empty list must still say what it is not, or a reader takes "
        "it as a clean bill")
    print("  ok   no findings gives an empty list that claims nothing")


if __name__ == "__main__":
    test_no_listed_severity_finding_disappears()
    test_the_reflection_inputs_are_named()
    test_an_info_finding_does_not_enter_the_list()
    test_an_unclassified_finding_says_so()
    test_nothing_in_gives_an_empty_list_that_claims_nothing()
    print("no finding a depositor must act on disappears from the list")
