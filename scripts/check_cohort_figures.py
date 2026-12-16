# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every cohort figure the README states, checked against its artefact.

A figure typed into prose and a figure held in a record diverge when
either is edited, and prose is the copy a reader quotes. The numbers in
the cohort paragraph are therefore compared against
`bench/false_positives.json` on every run.

The gate parses the document and compares what it finds against the
record. It holds no expected values of its own, so an edit to either
side is seen. Each value from the record has to appear among the
integers of the paragraph (one to four digits). The match is by
presence, not by position in the sentence.

Checked: the blocker total, the number of checks emitting a blocker,
the checks invoked, the checks that could run, the files examined,
that a capped record is described as capped or as a lower bound, and
that every check emitting a blocker is named. Not checked: figures
outside the cohort paragraph, and the currency of the record.

Exit 0 on agreement, 1 on a disagreement, 2 when the record, the
README or the paragraph is absent and nothing was compared.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REC = ROOT / "bench" / "false_positives.json"
DOC = ROOT / "README.md"
#: The guide the README points to; the cohort paragraph moved there with
#: the scope section, so both are read.
GUIDE = ROOT / "GUIDE.md"


def main() -> int:
    if not REC.is_file():
        print(f"NOT A PASS: {REC} is absent, so nothing was compared. "
              f"This is a fact about this checkout rather than about the "
              f"figures.")
        return 2
    if not DOC.is_file():
        print(f"NOT A PASS: {DOC} is absent.")
        return 2

    rec = json.loads(REC.read_text())
    sev = rec.get("severities", {}) or {}
    blockers = {k: v["BLOCKER"] for k, v in sev.items()
                if isinstance(v, dict) and "BLOCKER" in v}
    truth = {
        "blocker findings": sum(blockers.values()),
        "checks emitting a blocker": len(blockers),
        "checks invoked": len(rec.get("checks_run", []) or []),
        "checks that could run": sum(
            1 for v in (rec.get("could_run", {}) or {}).values() if v),
        "files examined": rec.get("files_examined"),
    }

    text = DOC.read_text() + (("\n\n" + GUIDE.read_text())
                              if GUIDE.is_file() else "")
    m = re.search(r"The released-entry cohort is narrower.*?"
                  r"(?=\n\n)", text, re.S)
    if m is None:
        print("NOT A PASS: the cohort paragraph was not found in the "
              "README, so nothing was compared. The gate parses the "
              "document and cannot check a paragraph that moved.")
        return 2
    para = " ".join(m.group(0).split())

    found = [int(x) for x in re.findall(r"\b(\d{1,4})\b", para)]
    fails, checked = [], 0

    for label, want in truth.items():
        if want is None:
            continue
        checked += 1
        if want not in found:
            fails.append(f"{label}: the record says {want} and the "
                         f"paragraph's figures are {sorted(set(found))}")

    # A capped scan gives lower bounds, so the paragraph has to say so.
    if rec.get("capped"):
        if "lower bound" not in para.lower() and "capped" not in para.lower():
            fails.append(
                f"the record is capped at {rec.get('cap')}, so every "
                f"figure is a LOWER BOUND and the paragraph must say so")
        checked += 1

    # Every check that emitted a blocker has to be named. A correct
    # total does not establish a complete list: a check contributing to
    # the sum can be absent from the prose while the sum still matches.
    for name in blockers:
        checked += 1
        if name not in para:
            fails.append(f"{name} emitted {blockers[name]} blocker(s) "
                         f"and is not named in the paragraph")

    print(f"  cohort figures checked against {REC.name}: {checked}")
    for k, v in truth.items():
        print(f"    {k:28s} {v}")
    if fails:
        print(f"\n  FAIL, {len(fails)} disagreement(s):")
        for f in fails:
            print(f"    {f}")
        return 1
    print("\n  every cohort figure in the README matches the record, and "
          "every check that emitted a blocker is named")
    print("  WHAT THIS DOES NOT CHECK: figures outside this paragraph, "
          "and whether the record itself is current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
