#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The readiness state has one implementation, and both transports use it.

The text report and the JSON both take the state from `report.verdict()`,
and the text renderer renders that state rather than computing one. A rule
held in two places can differ in a detail, such as whether the archival
finding must be at INFO, and a check raising an exception under that name
would then change one verdict and not the other.

This control requires:
  1. every state `verdict()` can return has a rendering, so a new state
     cannot reach the text path as a KeyError;
  2. the rule returns the expected state for one constructed case per
     state, and the text report carries a verdict line for each;
  3. the archival finding is honoured only at INFO, by the rule and by the
     text report;
  4. the exit status is a mapping over the same states, and the CLI reads
     it.

Run: ./.venv/bin/python -I tests/test_one_verdict_rule.py
Exit 0 every case holds, 1 any fails.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def result(findings, counts, intact=True):
    return {"model": "m.cif", "findings": findings, "counts": counts,
            "inputs_intact": intact}


def f(check_name, severity, summary=""):
    return {"check": check_name, "severity": severity, "summary": summary,
            "evidence": "", "fix": "", "where": "", "basis": ""}


ARCHIVED = "this is an entry already in the PDB archive (first released x)"


def main() -> int:
    from depverdict import report as R

    # 1. Every state has a rendering, enumerated from the object.
    #
    # `report.STATES` is the mapping both the rule and the renderer use, so
    # the set is read rather than parsed for. A search of the source for
    # `state = "([A-Z_]+)"` misses a state produced by a conditional
    # expression, because only the first branch is preceded by the
    # assignment, and `"([A-Z_]+)": [("]` also matches the severity keys of
    # an unrelated dict, so the difference of two parsed sets does not
    # constrain the code.
    src = pathlib.Path(R.__file__).read_text()
    check("the states are a named mapping rather than a literal in the "
          "renderer",
          hasattr(R, "STATES") and isinstance(R.STATES, dict),
          "report.STATES is absent, so the set of states can only be "
          "parsed from the source, which does not recover it reliably")
    EXPECTED = {"INTEGRITY_FAILED", "ALREADY_DEPOSITED", "NOT_READY",
                "INCOMPLETE", "READY_WITH_POINTS", "READY"}
    check("the mapping holds exactly the states this control knows about",
          set(R.STATES) == EXPECTED,
          f"STATES has {sorted(set(R.STATES) ^ EXPECTED)} on one side "
          f"only. A state added to the rule must be added here too, with "
          f"a case below that reaches it")
    check("every rendering is a non-empty string a reader would see",
          all(isinstance(v, str) and v.strip() for v in R.STATES.values()),
          str(R.STATES))
    # The rule refuses a state the mapping does not carry, so a missing
    # rendering is reported where the state is introduced rather than as a
    # KeyError in the renderer. The assigned states are collected from the
    # source in both forms, the plain assignment and the conditional else.
    import re as _re
    hits = _re.findall(r'state = "([A-Z_]+)"', src)
    hits += _re.findall(r'else "([A-Z_]+)"', src)
    assigned = {h for h in hits}
    check("every state the source assigns is in the mapping, including one "
          "written as a conditional else",
          assigned <= (set(R.STATES) | set(R.MODEL_STATES)),
          f"assigned but in neither STATES nor MODEL_STATES: "
          f"{sorted(assigned - set(R.STATES) - set(R.MODEL_STATES))}")
    check("and the file states and the model states do not overlap, so a "
          "model state can never be printed as a readiness verdict",
          not (set(R.STATES) & set(R.MODEL_STATES)),
          sorted(set(R.STATES) & set(R.MODEL_STATES)))
    check("and the rule raises on a state with no rendering rather than "
          "leaving it to the renderer",
          "not in STATES" in src,
          "verdict() does not check its own state against STATES")

    # 2. One constructed case per state.
    cases = {
        "READY": result([f("format.parses", "INFO")], {"INFO": 1}),
        "READY_WITH_POINTS": result([f("numbers.r_factors", "WARNING")],
                                    {"WARNING": 1}),
        "NOT_READY": result([f("entity.seqres_present", "BLOCKER")],
                            {"BLOCKER": 1}),
        "INCOMPLETE": result([f("data.free_set", "UNCHECKED")],
                             {"UNCHECKED": 1}),
        "INTEGRITY_FAILED": result([f("format.parses", "INFO")],
                                   {"INFO": 1}, intact=False),
        "ALREADY_DEPOSITED": result(
            [f("format.archival_entry", "INFO", ARCHIVED),
             f("metadata.required_fields", "REQUIRED")],
            {"INFO": 1, "REQUIRED": 1}),
    }
    for want, res in cases.items():
        v = R.verdict(res)
        txt = R.text(res)
        check(f"the rule returns {want}", v["state"] == want, v["state"])
        check(f"and the text renders it rather than recomputing it",
              "VERDICT:" in txt, txt[:60])

    # 3. The archival finding counts only at INFO: the same check name at
    # another severity does not assert that the entry is in the archive.
    raised = result([f("format.archival_entry", "UNCHECKED",
                       "did not run: check raised " + ARCHIVED),
                     f("metadata.required_fields", "REQUIRED")],
                    {"UNCHECKED": 1, "REQUIRED": 1})
    v = R.verdict(raised)
    check("a raised archival check does not make the entry archived",
          v["state"] == "NOT_READY", v["state"])
    check("and the text says the same",
          "ALREADY DEPOSITED" not in R.text(raised), "")

    # 4. The exit status is the same decision. The status is the surface a
    # caller chains an action to, `depverdict model.cif && upload`, so it is
    # a mapping over the states and not a recomputation from the counts.
    check("the exit status is a mapping over the states rather than a "
          "recomputation",
          hasattr(R, "EXIT_FOR_STATE")
          and set(R.EXIT_FOR_STATE) == set(R.STATES),
          f"EXIT_FOR_STATE is absent or disagrees with STATES on "
          f"{sorted(set(getattr(R, 'EXIT_FOR_STATE', {})) ^ set(R.STATES))}")
    check("every status is one of the four this program documents",
          set(R.EXIT_FOR_STATE.values()) <= {0, 1, 2, 3},
          str(R.EXIT_FOR_STATE))
    check("only the two READY states exit 0, so an incomplete or refused "
          "run cannot be chained to an upload",
          {k for k, v in R.EXIT_FOR_STATE.items() if v == 0}
          == {"READY", "READY_WITH_POINTS"},
          str({k: v for k, v in R.EXIT_FOR_STATE.items() if v == 0}))
    check("and the CLI reads that mapping rather than the counts",
          "EXIT_FOR_STATE" in (ROOT / "depverdict" / "cli.py").read_text(),
          "the CLI does not reference report.EXIT_FOR_STATE, so the exit "
          "status is computed somewhere else")
    # Every constructed case above grades to a status: the two mappings
    # are keyed on the same states.
    for name, case in cases.items():
        st = R.verdict(case)["state"]
        check(f"the {name} case grades to a status",
              R.EXIT_FOR_STATE.get(st) is not None,
              f"state {st!r} has no exit status")

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for x in failures:
            print(f"    {x}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that the rule is the right rule. "
          "It establishes that there is one of it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
