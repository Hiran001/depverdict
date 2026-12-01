#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Both interfaces return the same object for the same input.

The command line serialises the result through `report.as_json`, which adds
the computed verdict, and the server returns the same object. A JSON that
carried findings and counts without the verdict would leave a programmatic
consumer to infer readiness from the counts. That would be a second
implementation of the decision this package computes, and two
implementations can disagree: the word a reader sees would not be the word a
script acts on.

The two are compared field by field, not by whether both parse. A control
asserting only that each produces valid JSON would pass while they describe
different things.

Run: ./.venv/bin/python -I tests/test_one_schema.py
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from depverdict.report import as_json, verdict                 # noqa: E402
from depverdict.run import run as dcrun                        # noqa: E402

FIXTURE = HERE / "synthetic" / "synthetic.cif"
NOTES = HERE / "synthetic" / "synthetic_notes.md"
results = []

# The fields a consumer of either interface is entitled to find.
REQUIRED = ("model", "findings", "counts", "verdict", "inputs_intact")


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def server_json(model: str, notes: str = "") -> dict:
    import depverdict.server as S
    fn = getattr(S.check_deposition_json, "fn", S.check_deposition_json)
    return json.loads(fn(model, "", notes))


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    # The second interface is an optional dependency. This control
    # compares the two routes against one schema, so without the server
    # module there is one route and nothing to compare. An installation
    # carrying only the command line is supported, so that case is
    # reported as could not run rather than as a failure.
    try:
        import depverdict.server                          # noqa: F401
    except Exception as e:                              # noqa: BLE001
        print(f"the orchestration interface is not installed "
              f"({type(e).__name__}: {e}). NOT A PASS: one interface "
              f"cannot be compared against itself, so nothing about schema "
              f"agreement was established. Install the optional "
              f"dependencies to run this control.")
        return 2

    for label, notes in (("without notes", ""), ("with notes", str(NOTES))):
        n = [s for s in notes.split(",") if s]
        cli = json.loads(as_json(dcrun(str(FIXTURE), "", n)))
        srv = server_json(str(FIXTURE), notes)

        missing = [k for k in REQUIRED if k not in srv]
        check(f"the server JSON carries every required field, {label}",
              not missing, f"missing {missing}")
        check(f"both carry the same verdict state, {label}",
              (cli.get("verdict") or {}).get("state")
              == (srv.get("verdict") or {}).get("state"),
              f"{(cli.get('verdict') or {}).get('state')} against "
              f"{(srv.get('verdict') or {}).get('state')}")
        check(f"both carry the same readiness, {label}",
              (cli.get("verdict") or {}).get("ready")
              == (srv.get("verdict") or {}).get("ready"))
        check(f"both carry the same counts, {label}",
              cli.get("counts") == srv.get("counts"),
              f"{cli.get('counts')} against {srv.get('counts')}")
        check(f"both carry the same findings, {label}",
              [(f["check"], f["severity"], f["summary"])
               for f in cli.get("findings", [])]
              == [(f["check"], f["severity"], f["summary"])
                  for f in srv.get("findings", [])],
              f"{len(cli.get('findings', []))} against "
              f"{len(srv.get('findings', []))}")
        check(f"and the same coverage, {label}",
              (cli.get("verdict") or {}).get(
                  "checks_that_could_not_run_named")
              == (srv.get("verdict") or {}).get(
                  "checks_that_could_not_run_named"))

    # Negative control. The comparison must be able to fail, so a
    # verdict computed over altered counts is required to differ.
    base = dcrun(str(FIXTURE))
    # The fixture already carries a blocker, so raising the blocker count
    # leaves the state where it was. The pair has to straddle the rule.
    clean = {"counts": {"INFO": 1}, "findings": [], "inputs_intact": True}
    check("the comparison can fail",
          verdict(base)["state"] != verdict(clean)["state"],
          f"{verdict(base)['state']} against {verdict(clean)['state']}")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: the MCP transport. The tool function "
          "is called directly, so a difference introduced by the server's "
          "serialisation of its return value is outside this.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
