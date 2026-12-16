#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Rewrite the density figures in the documents from a benchmark record.

The figures in README.md and AGENT_BRIEF.md come from one saved record and
are checked against it by tests/test_documented_figures.py. When the record
is regenerated, each figure has to move with it.

The phrases are built from both records: the old from the record the
documents currently quote, the new from the record they should quote. Each
old phrase that changes must appear exactly once in at least one document
and more than once in none, or nothing is written. A document that has
drifted from its stated source is therefore refused rather than partly
rewritten.

    scripts/update_density_figures.py OLD_RECORD [NEW_RECORD]

NEW_RECORD defaults to bench/ligand_rscc.json.

Exit 0 the figures were rewritten, 1 a phrase is missing or ambiguous, 2 no
record was named, a record is absent, or neither document was found.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "GUIDE.md", ROOT / "AGENT_BRIEF.md"]


def phrases(rec: dict) -> list:
    """(label, phrase) for every figure the documents quote."""
    a, r = rec["arm_b_displacement"], rec["arm_a_rank_agreement"]
    w = a["worst_judged_bin"]
    return [
        ("displaced and blocked",
         f"{a['displaced_blocked']} of {a['n_displaced']} displaced"),
        ("pooled sensitivity", f"sensitivity of {a['sensitivity_pooled']}"),
        ("the weakest judged band",
         f"is {w['bin']} heavy atoms at {w['caught']} of {w['n']}"),
        ("the weakest band's sensitivity",
         f"{w['sensitivity']}, 95% interval {w['ci95'][0]:.3f} to "
         f"{w['ci95'][1]:.3f}"),
        ("ligands left in place",
         f"Of {a['n_in_place']} ligands left in place, "
         f"{a['in_place_called_unsupported']} was called unsupported"),
        ("the false-blocker rate", f"rate of {a['false_blocker_rate']}"),
        ("abandoned by re-refinement",
         f"{a['n_abandoned_by_re_refinement']} as abandoned by "
         f"re-refinement"),
        ("the rate excluding abandoned ligands",
         f"excluding those gives "
         f"{a['false_blocker_rate_excluding_abandoned']}"),
        ("ligands skipped by the cap",
         f"{rec['ligands_skipped_by_cap']} ligands skipped by a cap of "
         f"{rec['max_ligands_per_entry']} per entry"),
        ("entries the arm ran over", f"over {rec['entries_used']} entries"),
        ("rank agreement", f"Spearman {r['spearman_local_vs_wwpdb']}"),
        ("rank agreement in the hard stratum",
         f"{r['spearman_excluding_well_fitted']} among the "
         f"{r['n_excluding_well_fitted']} outside the well-fitted group"),
    ]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    old_p = pathlib.Path(sys.argv[1])
    new_p = (pathlib.Path(sys.argv[2]) if len(sys.argv) > 2
             else ROOT / "bench" / "ligand_rscc.json")
    for q in (old_p, new_p):
        if not q.is_file():
            print(f"  {q} is absent. NOT A PASS: nothing was written.")
            return 2
    old = phrases(json.loads(old_p.read_text()))
    new = phrases(json.loads(new_p.read_text()))

    texts = {d: d.read_text() for d in DOCS if d.is_file()}
    if not texts:
        print("  no document found. NOT A PASS.")
        return 2

    # The documents are hard-wrapped, so a phrase can span a line break.
    # The old phrase is therefore matched with any run of whitespace
    # between its words.
    def flexible(phrase: str):
        return re.compile(r"\s+".join(re.escape(w) for w in phrase.split()))

    plan, missing, ambiguous, unchanged = [], [], [], []
    for (label, o), (_l2, n) in zip(old, new):
        if o == n:
            unchanged.append(label)
            continue
        pat = flexible(o)
        counts = {d: len(pat.findall(t)) for d, t in texts.items()}
        found = [d for d, c in counts.items() if c == 1]
        many = [d for d, c in counts.items() if c > 1]
        if many:
            ambiguous.append(f"{label}: {o!r} appears more than once")
        if not found and not many:
            missing.append(f"{label}: {o!r} is in no document")
            continue
        for d in found:
            plan.append((d, label, o, n))

    for line in missing:
        print(f"  MISSING   {line}")
    for line in ambiguous:
        print(f"  AMBIGUOUS {line}")
    if missing or ambiguous:
        print(f"\n  {len(missing)} figure(s) not found and "
              f"{len(ambiguous)} ambiguous. NOT A PASS: nothing was written, "
              f"because a partial rewrite leaves a document quoting two "
              f"records at once.")
        return 1

    for d, label, o, n in plan:
        t = texts[d]
        pat = flexible(o)
        assert len(pat.findall(t)) == 1
        t = pat.sub(lambda _m: n, t, count=1)
        assert n in t
        texts[d] = t
        print(f"  {d.name:16} {label:36} {o!r} -> {n!r}")
    for d, t in texts.items():
        d.write_text(t)
    print(f"\n  {len(plan)} figure(s) rewritten across "
          f"{len({d for d, *_ in plan})} document(s); "
          f"{len(unchanged)} unchanged between the two records")
    print("  Run tests/test_documented_figures.py, which reads the new "
          "record and is what establishes the documents agree with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
