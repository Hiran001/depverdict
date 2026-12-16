#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""No document promises an outcome this package cannot deliver.

The check is a list of phrase patterns matched against the documents
named in DOCS. It detects the phrasings its patterns name: a promise
worded differently is not detected, and the output states the number of
patterns checked. Matching is per line and ignores case, so a phrase
wrapped across two lines is not matched.

A promise, here, is a statement about what the wwPDB will do, or about
the program working without a person. Whether an archive accepts a
deposition is the archive's decision. Whether a model is right is a
crystallographer's.

Not a promise: a bounded claim about this package's own behaviour, such
as a registration guarantee over a file's digest, and a sentence that
states its limit alongside the claim. The patterns are written to let
those through, and the self-test plants sentences of both kinds.

Exit: 0 clean, 1 a promise found, 2 none of the documents was found. A
document that is absent is named as unscanned and does not change the
exit status while at least one other was read.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

DOCS = ("README.md", "GUIDE.md", "CAPABILITIES.md", "INSTRUCTIONS.md",
        "AGENT_BRIEF.md")

#: Each entry is (pattern, why it is a promise). A match is reported
#: with the line, so a legitimate use is visible and can be reworded
#: rather than silently exempted.
PATTERNS = [
    (r"deposition that (?:passes|will pass|succeeds)",
     "predicts the archive's decision"),
    (r"(?:will|shall) (?:be accepted|pass validation|pass the archive)",
     "predicts the archive's decision"),
    (r"guarantees? (?:a |an |your )?(?:deposition|acceptance|passing)",
     "predicts the archive's decision"),
    (r"ensures? (?:deposition|acceptance|a valid deposition)",
     "predicts the archive's decision"),
    (r"\bautonomous(?:ly)?\b(?!.{0,80}\bnot\b)",
     "claims the program works without a person"),
    (r"automatically (?:improves|fixes|corrects) (?:your |the )?(?:model|structure)",
     "claims improvement without a person judging it"),
    (r"(?:no|without) (?:human|expert|crystallographer) (?:input|judgement|review)",
     "claims the program works without a person"),
    (r"always (?:produces|yields|gives) a (?:better|valid|correct)",
     "claims an outcome for every input"),
]

#: A line carrying this marker is a deliberate quotation of a refused
#: phrase rather than a promise, and is skipped.
ALLOW = "promise-ok"


def scan(paths) -> tuple:
    hits, read, missing = [], 0, []
    for rel in paths:
        q = ROOT / rel if not isinstance(rel, pathlib.Path) else rel
        if not q.is_file():
            missing.append(str(rel))
            continue
        read += 1
        # Each line is scanned on its own, so a hit carries its line
        # number. A leading quote, bullet or list marker is stripped and
        # runs of whitespace are collapsed before matching.
        for n, ln in enumerate(q.read_text(errors="replace").splitlines(),
                               1):
            if ALLOW in ln:
                continue
            flat = " ".join(
                re.sub(r"^\s*(?:>|[-*+]|\d+\.)\s?", "", ln).split())
            for pat, why in PATTERNS:
                if re.search(pat, flat, re.I):
                    hits.append((str(rel), n, why, flat[:90]))
    return hits, read, missing


def selftest() -> int:
    """Plant one specimen per pattern and require each to fire, then
    plant sentences that must not fire."""
    import tempfile
    POSITIVE = [
        "It ends at a deposition that passes.",
        "Your entry will be accepted by the archive.",
        "This guarantees a deposition.",
        "It ensures deposition without further work.",
        "The tool runs autonomously.",
        "It automatically improves your model.",
        "No crystallographer input is needed.",
        "It always produces a better model.",
    ]
    NEGATIVE = [
        "Whether the archive accepts a deposition is the archive's "
        "decision and nothing here predicts it.",
        "The guarantee is as good as the registration: a file this "
        "package reads is registered by digest.",
        "It does not run autonomously and is not intended to: every "
        "coordinate change is a crystallographer's decision.",
        "A crystallographer judges each flagged site.",
    ]
    bad = []
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        for i, line in enumerate(POSITIVE):
            f = d / f"pos{i}.md"
            f.write_text(line + "\n")
            hits, _, _ = scan([f])
            if not hits:
                bad.append(f"NOT CAUGHT: {line!r}")
        for i, line in enumerate(NEGATIVE):
            f = d / f"neg{i}.md"
            f.write_text(line + "\n")
            hits, _, _ = scan([f])
            if hits:
                bad.append(f"FALSE POSITIVE on correct prose: {line!r} "
                           f"matched {hits[0][2]}")
    print(f"  self-test: {len(POSITIVE)} promise(s) planted, "
          f"{len(NEGATIVE)} correct sentence(s) planted")
    if bad:
        for b in bad:
            print("    " + b)
        return 1
    print("  every planted promise fires and no correct sentence does")
    return 0


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        return selftest()
    hits, read, missing = scan(DOCS)
    if read == 0:
        print(f"NOT A PASS: none of {len(DOCS)} documents was found, so "
              f"nothing was scanned.")
        return 2
    print(f"  scanned {read} of {len(DOCS)} document(s)")
    if missing:
        print(f"  not present here, so unscanned: {', '.join(missing)}")
    if hits:
        print(f"\n  {len(hits)} promise(s):")
        for f, n, why, txt in hits:
            print(f"    {f}:{n}  {why}")
            print(f"      {txt}")
        return 1
    print("  no document promises an outcome this package cannot deliver")
    print(f"  WHAT THIS DOES NOT CHECK: a promise phrased in words no "
          f"pattern here names. {len(PATTERNS)} patterns are checked, and "
          f"a promise nobody has phrased yet passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
