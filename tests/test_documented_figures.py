#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every benchmark figure quoted in a document still matches its artefact.

A figure typed into a document is a copy, and a copy diverges the first
time the measurement is rerun. AGENT_BRIEF.md is the document the server
hands to a driving model, so a stale figure there is read as current by
the thing acting on it.

Each claim is assembled from the artefact and then searched for in the
documents, so no expected value is written in this file.

Two statements about instruments are held the same way. The loop's cycle
budget is stated in GUIDE.md and CAPABILITIES.md with the two figures
`depverdict/refine/cycle.py` defines, and each document is required to
carry the sentence built from them. Two descriptions of the coverage
scan that its code contradicts are refused in both documents: the scan
records exit 2 and 3 from a script suite, and 2 to 5 from a pytest suite,
as could-not-run rather than as a detection, and it undercounts wherever
a suite cannot see a mutation.

Run: ./.venv/bin/python -I tests/test_documented_figures.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RSCC = ROOT / "bench" / "ligand_rscc.json"
DOCS = {"AGENT_BRIEF.md": ROOT / "AGENT_BRIEF.md",
        "README.md": ROOT / "README.md",
        "GUIDE.md": ROOT / "GUIDE.md"}
results = []


def norm(t: str) -> str:
    return " ".join(t.split())


#: Descriptions of the coverage scan that its code contradicts, each with
#: what the code does. A document carrying one is refused.
REFUSED = (
    ("cannot undercount",
     "the scan undercounts wherever a suite cannot see a mutation, for "
     "example a suite whose children import the installed package"),
    ("any non-zero exit",
     "the scan records exit 2 and 3 from a script suite, and 2 to 5 from a "
     "pytest suite, as could-not-run and not as a detection"),
)
INSTRUMENT_DOCS = ("GUIDE.md", "CAPABILITIES.md")


def instrument_statements() -> list:
    """(passed, line) per statement about an instrument, per document."""
    from depverdict.refine import cycle as C
    phrases = (
        ("the shipped cycle budget",
         f"The shipped default is `{C.MAX_CYCLES}` cycles that write a "
         f"model"),
        ("the cycle ceiling",
         f"no run executes more than `{C.CYCLE_CEILING_FACTOR}` times its "
         f"budget in cycles of any kind"))
    out = []
    for name in INSTRUMENT_DOCS:
        p = ROOT / name
        if not p.is_file():
            out.append((None, f"{name} is absent, so its statements were "
                              f"not compared"))
            continue
        t = norm(p.read_text())
        for label, phrase in phrases:
            ok = norm(phrase) in t
            out.append((ok, f"{name} states {label}"
                            f"{'' if ok else ' as the code defines it'}"
                            f"  <- {phrase}"))
        for phrase, why in REFUSED:
            hit = phrase in t.lower()
            out.append((not hit, f"{name} does not say {phrase!r}"
                                 f"{': ' + why if hit else ''}"))
    return out


def main() -> int:
    stated = instrument_statements()
    for ok, line in stated:
        mark = "PASS" if ok else ("NOT RUN" if ok is None else "FAIL")
        print(f"  {mark}  {line}")
        if ok is not None:
            results.append(ok)
    if not RSCC.exists():
        print(f"{RSCC} is absent, so nothing was compared. NOT A PASS: "
              f"an absent artefact is not agreement.")
        return 1 if not all(results) else 2
    d = json.loads(RSCC.read_text())
    a, r = d["arm_b_displacement"], d["arm_a_rank_agreement"]
    w = a["worst_judged_bin"]
    claims = [
        ("displaced and blocked",
         f"{a['displaced_blocked']} of {a['n_displaced']} displaced "
         f"ligands were blocked"),
        ("pooled sensitivity", f"sensitivity of {a['sensitivity_pooled']}"),
        ("the weakest judged band",
         f"is {w['bin']} heavy atoms at {w['caught']} of {w['n']}"),
        ("ligands left in place",
         f"Of {a['n_in_place']} ligands left in place, "
         f"{a['in_place_called_unsupported']} was called unsupported"),
        ("the false-blocker rate",
         f"rate of {a['false_blocker_rate']}"),
        ("abandoned by re-refinement",
         f"{a['n_abandoned_by_re_refinement']} as abandoned by "
         f"re-refinement"),
        ("rank agreement", f"Spearman {r['spearman_local_vs_wwpdb']}"),
        # Every figure in the paragraph is checked rather than a sample
        # of them, so none can drift against the artefact unnoticed.
        ("ligands skipped by the cap",
         f"{d['ligands_skipped_by_cap']} ligands skipped by a cap of "
         f"{d['max_ligands_per_entry']} per entry"),
        ("entries the arm ran over", f"over {d['entries_used']} entries"),
        ("the weakest band's sensitivity",
         f"{w['sensitivity']}, 95% interval {w['ci95'][0]:.3f} to "
         f"{w['ci95'][1]:.3f}"),
        # The artefact's own value is searched for, not a reformatting of
        # it. Requiring a rate of 0.0 to appear as 0.0000 would test the
        # document's number format rather than the figure.
        ("the rate excluding abandoned ligands",
         f"excluding those gives "
         f"{a['false_blocker_rate_excluding_abandoned']}"),
        # The prose figures beside the table: how often the weakest band
        # misses, and how many displaced ligands reach the conflict
        # verdict. Both are derived from the artefact, so they follow a
        # change to the verdict rule.
        ("how often the weakest band misses",
         f"band misses about one in {round(w['n'] / (w['n'] - w['caught']))}"
         if w["n"] > w["caught"] else "band misses none"),
        ("displaced ligands reaching the conflict verdict",
         f"{a['verdict_counts_displaced'].get('evidence_conflicting', 0)} "
         f"reached `evidence_conflicting`"),
        ("rank agreement in the hard stratum",
         f"{r['spearman_excluding_well_fitted']} among the "
         f"{r['n_excluding_well_fitted']} outside the well-fitted group"),
    ]
    text = {k: norm(v.read_text()) for k, v in DOCS.items() if v.exists()}
    if not text:
        print("no document was found. NOT A PASS.")
        return 2
    for name, phrase in claims:
        where = [k for k, t in text.items() if norm(phrase) in t]
        ok = bool(where)
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: "
              f"{', '.join(where) if where else 'in no document'}"
              f"  <- {phrase[:56]}")

    # A figure the artefact does not produce is required to be absent.
    # Each string below is a density figure that no field of
    # ligand_rscc.json yields, so a document containing one is quoting
    # something else.
    not_derivable = ("108 of 112", "0 false blockers in 113",
                     "Spearman 0.44", "21 of 24")
    for s_ in not_derivable:
        hit = [k for k, t in text.items() if s_ in t]
        results.append(not hit)
        print(f"  {'PASS' if not hit else 'FAIL'}  {s_!r}, which the "
              f"artefact does not yield, is absent"
              f"{': found in ' + ', '.join(hit) if hit else ''}")

    print(f"\n  {sum(results)} of {len(results)} checks pass over "
          f"{len(text)} document(s)")
    print("  WHAT THIS DOES NOT CHECK: a figure quoted in a document and "
          "not listed here, or whether the artefact itself is right.")
    if not all(results):
        return 1
    if any(ok is None for ok, _ in stated):
        print("  NOT A PASS: a document holding statements about the "
              "instruments is absent, so they were not compared.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
