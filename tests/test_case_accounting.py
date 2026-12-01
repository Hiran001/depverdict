#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the case series counts, and what it refuses to count.

`bench/summarise_cases.py` produces the figures a case series will be quoted
on. Every control here plants case records whose right answer is known and
checks the arithmetic against it, because the failure mode of an accounting
script is a plausible number rather than a crash.

Properties of the arithmetic, each with a case:

  A void case is not evidence. A package that changed under the run is
  counted in the flow and excluded from every accuracy denominator.

  A clean case can be adjudicated. Review completion is recorded
  separately from the judgement list, so a package that produced no
  finding and was confirmed clean is counted. Adjudication derived from
  a non-empty list would exclude the cases that bear on what is missed.

  A judgement names a finding that exists. One naming nothing, or naming
  one finding twice, makes every count below it unsafe, so the
  summariser refuses rather than reporting beside a warning.

  The rate is over decided alerts. Undecided findings in the denominator
  would shrink the false-alarm fraction the more the reviewer could not
  settle, lowering the rate for a reason unrelated to the tool.

  Sensitivity needs a reference ledger. It is computed over the in-scope
  reference defects only, and is not reported where no ledger exists.

  An empty series succeeds and reports no rate.

Exit status: 0 every control passed, 1 one or more failed.

Run: ./.venv/bin/python -I tests/test_case_accounting.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import sys
import tempfile
from contextlib import redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUMMARISER = ROOT / "bench" / "summarise_cases.py"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def _module():
    spec = importlib.util.spec_from_file_location("_sum", SUMMARISER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def case(name, findings=(), judged=(), by="a reviewer", review_complete=True,
         unchanged=True, reference=()):
    """One case record, in the shape bench/run_case.py writes."""
    emitted = [{"check": c, "severity": s, "summary": f"{c} fired",
                "finding_id": f"{i:03d}:{c}"}
               for i, (c, s) in enumerate(findings)]
    return {
        "case": name,
        "package_unchanged": unchanged,
        "verdict": {"state": "NOT READY", "coverage_complete": True},
        "counts": {},
        "findings": emitted,
        "adjudication": {
            "adjudicated_by": by,
            "adjudicated_on": "2026-11-07",
            "review_complete": review_complete,
            "per_finding": list(judged),
            "reference_defects": list(reference),
        },
    }


def run(records) -> tuple:
    """(exit status, the written record, the printed output)."""
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        (d / "cases").mkdir()
        for rec in records:
            (d / "cases" / f"{rec['case']}.json").write_text(
                json.dumps(rec, indent=1))
        mod = _module()
        mod.CASES = d / "cases"
        mod.OUT = d / "case_series.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main()
        out = json.loads(mod.OUT.read_text()) if mod.OUT.exists() else {}
        return rc, out, buf.getvalue()


# ------------------------------------------------------------ controls ----

def a_void_case_is_counted_and_not_credited() -> None:
    good = case("good", findings=[("entity.chains_grouped", "WARNING")],
                judged=[{"finding_id": "000:entity.chains_grouped",
                         "judgement": "real"}])
    void = case("void", findings=[("numbers.r_factors", "WARNING")],
                judged=[{"finding_id": "000:numbers.r_factors",
                         "judgement": "false_alarm"}],
                unchanged=False)
    rc, out, _ = run([good, void])
    check("a void case still appears in the flow count",
          out["cases_processed"] == 2, str(out["cases_processed"]))
    check("and is named as void",
          out["cases_void_package_changed"] == ["void"],
          str(out["cases_void_package_changed"]))
    check("and its findings do not reach the accuracy denominator",
          out["findings_adjudicated"] == 1 and out["judged_false_alarm"] == 0,
          f"judged {out['findings_adjudicated']}, "
          f"false {out['judged_false_alarm']}")
    check("the summariser still succeeds", rc == 0, f"exit {rc}")


def a_clean_case_can_be_adjudicated() -> None:
    rc, out, _ = run([case("clean", findings=[], judged=[])])
    check("a case with no findings and a completed review is adjudicated",
          out["cases_adjudicated"] == 1, str(out["cases_adjudicated"]))
    check("and is not listed as unadjudicated",
          out["cases_not_adjudicated"] == [],
          str(out["cases_not_adjudicated"]))
    rc, out, _ = run([case("clean", findings=[], judged=[],
                           review_complete=False)])
    check("while a case nobody has reviewed is not",
          out["cases_adjudicated"] == 0
          and out["cases_not_adjudicated"] == ["clean"],
          f"{out['cases_adjudicated']}, {out['cases_not_adjudicated']}")


def a_judgement_must_name_an_emitted_finding() -> None:
    rc, out, txt = run([case(
        "orphan", findings=[("numbers.r_factors", "WARNING")],
        judged=[{"finding_id": "999:never.emitted",
                 "judgement": "false_alarm"}])])
    check("a judgement naming no emitted finding makes the summariser "
          "refuse", rc == 1, f"exit {rc}")
    check("and the refusal names the case and the identifier",
          "orphan" in txt and "999:never.emitted" in txt)
    rc, out, txt = run([case(
        "twice", findings=[("numbers.r_factors", "WARNING")],
        judged=[{"finding_id": "000:numbers.r_factors",
                 "judgement": "real"},
                {"finding_id": "000:numbers.r_factors",
                 "judgement": "false_alarm"}])])
    check("one finding judged twice makes the summariser refuse",
          rc == 1, f"exit {rc}")


def the_rate_is_over_decided_alerts() -> None:
    judged = [{"finding_id": "000:a.check", "judgement": "real"},
              {"finding_id": "001:b.check", "judgement": "false_alarm"},
              {"finding_id": "002:c.check", "judgement": "undecided"},
              {"finding_id": "003:d.check", "judgement": "undecided"}]
    rc, out, _ = run([case("mixed",
                           findings=[("a.check", "WARNING"),
                                     ("b.check", "WARNING"),
                                     ("c.check", "WARNING"),
                                     ("d.check", "WARNING")],
                           judged=judged)])
    check("the false-alarm rate is over decided alerts, 1 of 2",
          out["false_alarm_rate_over_decided"] == 0.5,
          str(out["false_alarm_rate_over_decided"]))
    check("and the bound over every judged finding spans the undecided",
          out["false_alarm_rate_bounds_over_all_judged"] == [0.25, 0.75],
          str(out["false_alarm_rate_bounds_over_all_judged"]))
    check("undecided findings are reported separately",
          out["judged_undecided"] == 2, str(out["judged_undecided"]))


def sensitivity_needs_a_reference_ledger() -> None:
    rc, out, txt = run([case("noledger",
                             findings=[("a.check", "WARNING")],
                             judged=[{"finding_id": "000:a.check",
                                      "judgement": "real"}])])
    check("with no reference ledger no sensitivity is reported",
          out["sensitivity_over_in_scope_reference_defects"] is None,
          str(out["sensitivity_over_in_scope_reference_defects"]))
    check("and the output says a tool reporting nothing would score the "
          "same", "reporting nothing" in txt)
    ref = [{"what": "a split category", "in_scope": True,
            "reported_by_depverdict": True},
           {"what": "a wrong ligand code", "in_scope": True,
            "reported_by_depverdict": False},
           {"what": "a typo in the title", "in_scope": False,
            "reported_by_depverdict": False}]
    rc, out, _ = run([case("ledger", findings=[("a.check", "WARNING")],
                           judged=[{"finding_id": "000:a.check",
                                    "judgement": "real"}],
                           reference=ref)])
    check("sensitivity is computed over the IN-SCOPE reference defects "
          "only, 1 of 2",
          out["sensitivity_over_in_scope_reference_defects"] == 0.5,
          str(out["sensitivity_over_in_scope_reference_defects"]))
    check("and the out-of-scope defect is excluded from the denominator "
          "while still recorded",
          out["reference_defects_recorded"] == 3
          and out["reference_defects_in_scope"] == 2,
          f"{out['reference_defects_recorded']}, "
          f"{out['reference_defects_in_scope']}")


def an_empty_series_is_silent() -> None:
    rc, out, txt = run([])
    check("an empty series succeeds and claims nothing", rc == 0,
          f"exit {rc}")
    check("and says so rather than reporting a rate",
          "NOT A FAILURE" in txt or "no case records" in txt)


def main() -> int:
    for fn in (a_void_case_is_counted_and_not_credited,
               a_clean_case_can_be_adjudicated,
               a_judgement_must_name_an_emitted_finding,
               the_rate_is_over_decided_alerts,
               sensitivity_needs_a_reference_ledger,
               an_empty_series_is_silent):
        fn()
    bad = results.count(False)
    print(f"\n  {results.count(True)} of {len(results)} case-accounting "
          f"controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that any judgement in a real "
          "case is right. It establishes what the arithmetic does with "
          "judgements once they exist, which is the part that can be "
          "wrong without anybody noticing.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
