#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A negated statement is reported as uncomparable, never as agreement.

The provenance comparison reads two files against each other, so
asserting agreement over a contradiction is a worse outcome for it than
reporting nothing.

"The purification buffers contained no sulfate" names the component and
the stage. Read as an attribution it would overlap a model that says the
sulfate came from purification, and the sources would be reported as
agreeing where they disagree. A sentence the negation vocabulary matches
is therefore left out of the stage set.

Both directions are asserted. A disagreement is still reported and an
agreement is still recognised, since a rule that refused everything
would pass the first control alone.

The controls apply a sentence-level restatement of the rule, built on
the check's own stage and negation vocabularies (`_SOURCE_TERMS` and
`_NEGATED`). `consistency.ligand_provenance` itself is run by
`tests/test_provenance_negation_does_not_mask.py` and
`tests/test_provenance_clause_level.py`.

Run: ./.venv/bin/python -I tests/test_provenance_negation.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from depverdict.checks import consistency as C          # noqa: E402

results = []
CASES = [
    ("a negated note against a purification model",
     "sulfate ions derive from the protein purification buffer",
     "The purification buffers contained no sulfate. Sulfate was added "
     "during crystallisation as part of the reservoir.",
     "uncomparable"),
    ("a plain disagreement",
     "sulfate ions derive from the protein purification buffer",
     "Sulfate was added during crystallisation from the reservoir.",
     "disagree"),
    ("a plain agreement",
     "sulfate ions derive from the protein purification buffer",
     "Sulfate was carried over from the purification buffer.",
     "agree"),
]


def classify(cif: str, notes: str) -> str:
    """Classify two texts with a sentence-level restatement of the rule.

    The stage terms and the negation pattern are the check's own. The
    splitting and the three outcomes are local to this function.
    """
    import re
    words = ["sulfate", "sulphate"]

    def stage_of(text):
        stages, skipped = set(), []
        for sent in re.split(r"(?<=[.;])\s+", text):
            low = sent.lower()
            if not any(w in low for w in words):
                continue
            named = {s for s, t in C._SOURCE_TERMS.items()
                     if any(x in low for x in t)}
            if not named:
                continue
            if C._NEGATED.search(low):
                skipped.append(sent)
                continue
            stages |= named
        return stages, skipped

    a, sa = stage_of(cif)
    b, sb = stage_of(notes)
    skipped = sa + sb
    if skipped and not (a and b and a & b):
        return "uncomparable"
    if a and b and not (a & b):
        return "disagree"
    if a & b:
        return "uncomparable" if skipped else "agree"
    return "silent"


def main() -> int:
    for name, cif, notes, want in CASES:
        got = classify(cif, notes)
        ok = got == want
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got}, expected {want}")
    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: negation this vocabulary does not "
          "list, scope across sentences, or a statement about an earlier "
          "version of the model. Each of those still reads as an "
          "attribution.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
