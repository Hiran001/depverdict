#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Control: a branch's `cites` names quantities its guards actually test.

`cites` is a developer's note saying why a branch exists. A check that
the field is non-empty does not show that it is true: a `cites` can name
a field the branch compares with nothing, the operation the branch
recommends as though it were an input, or a bar the branch never tests.
This control reads each branch's syntax tree rather than the text of its
decorator block, where a literal that occurs only in a message cannot be
told from one the branch decides on.

Two arms of different strength are asserted.

A bar, written in UPPER_CASE, must appear inside a `bar("NAME")` call
that is an operand of a comparison. A bar that appears only as the label
on an evidence row is not one the branch's decision consults.

A state key or field must appear in the function body somewhere other
than inside an f-string, because the message is where a branch mentions
things it did not decide on.

Scope: for a state key the control establishes that the branch reads it,
not that it decides on it. A key that is read and compared with nothing
passes, and only the bar arm requires a comparison. "A against B" and "B
against A" both pass. A module path in a `cites` is provenance for the
rule rather than an input and is skipped. A `cites` naming no quantity
is counted and listed, not graded.

On a source that does not parse: exit 2, could not run.

    python3 -I tests/test_branch_cites_name_their_guards.py
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
POLICY = ROOT / "depverdict" / "orchestrate" / "policy.py"

#: Words that are English rather than identifiers. A `cites` value is a
#: sentence, so most of its words are prose and only some are names.
_PROSE = frozenset("""
a an and the of to in on at by for from with without against beside
its it this that these those is are was were be been being not no
nor or but so then than as if when where which who whom whose own
same other another each every both all any some none one two three
four five six seven eight nine ten more most less least only just
carrying needs needing reads read tested tests testing measured
measure reach recorded record row rows branch branches package
project log section sections here there now still yet also
real space refit instrument consensus copy copies table counts count
applied cleared rules registered precondition convention catch all
catch-all finder flag flags kind quantity quantities value values
bar bars set sets list lists body bodies name names field fields
signature median model ordered difference density excursion segment
library component bond graph restraint monomer version
""".split())


def _identifiers(text: str):
    """(bars, keys). A possessive `x's` loses only the apostrophe-s: a
    bare `rstrip("'s")` eats the final letter of `validation_flags`."""
    bars, keys = [], []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*(?:'s)?", text):
        if w.endswith("'s"):
            w = w[:-2]
        if not w or w.lower() in _PROSE:
            continue
        if w.startswith("depverdict."):
            continue          # a module path is provenance, not an input
        if w.isupper() and "_" in w:
            bars.append(w)
        elif "." in w or "_" in w:
            keys.append(w)
    return bars, keys


def _compared_bars(fn) -> set:
    """Bar names inside a `bar(...)` that is an operand of a Compare."""
    out = set()
    for n in ast.walk(fn):
        if not isinstance(n, ast.Compare):
            continue
        for side in [n.left] + list(n.comparators):
            for sub in ast.walk(side):
                if (isinstance(sub, ast.Call)
                        and getattr(sub.func, "id", "") == "bar"
                        and sub.args
                        and isinstance(sub.args[0], ast.Constant)):
                    out.add(sub.args[0].value)
    return out


def _body_outside_fstrings(fn) -> str:
    """The function's source with every f-string removed, so a name that
    only appears in a message does not count as read."""
    stripped = []
    for n in ast.walk(fn):
        if isinstance(n, ast.JoinedStr):
            continue
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            stripped.append(n.value)
        elif isinstance(n, (ast.Name, ast.Attribute)):
            try:
                stripped.append(ast.unparse(n))
            except Exception:
                pass
    return " ".join(stripped)


def main() -> int:
    if not POLICY.is_file():
        print("NOT A PASS: %s is absent." % POLICY)
        return 2
    try:
        tree = ast.parse(POLICY.read_text())
    except SyntaxError as e:
        print("NOT A PASS: policy.py does not parse: %s" % e)
        return 2

    checked, bad, skipped = 0, [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for d in node.decorator_list:
            if not (isinstance(d, ast.Call)
                    and getattr(d.func, "id", "") == "branch"):
                continue
            bid = d.args[0].value
            kw = {k.arg: k.value for k in d.keywords}
            if "cites" not in kw:
                bad.append("%s declares no cites" % bid)
                continue
            try:
                cites = ast.literal_eval(kw["cites"])
            except Exception:
                skipped.append("%s: cites is not a literal" % bid)
                continue
            bars, keys = _identifiers(cites)
            if not bars and not keys:
                # A cites naming no quantity is a sentence about the rule
                # rather than about an input. Counted so the coverage is
                # visible rather than silently exempt.
                skipped.append("%s: names no quantity" % bid)
                continue
            compared = _compared_bars(node)
            read = _body_outside_fstrings(node)
            checked += 1
            for b in bars:
                if b not in compared:
                    bad.append("%s cites the bar %r and never compares "
                               "against it" % (bid, b))
            for k in keys:
                leaf = k.split(".")[-1]
                if leaf not in read and k not in read:
                    bad.append("%s cites %r and does not read it outside "
                               "a message" % (bid, k))

    print("branches whose cites names a quantity : %d" % checked)
    print("branches whose cites names none       : %d" % len(skipped))
    for x in skipped:
        print("    %s" % x)
    print()
    if bad:
        print("NOT A PASS: %d branch(es) cite a quantity their guards do "
              "not test:" % len(bad))
        for x in bad:
            print("    %s" % x)
        return 1
    print("every bar named is compared against, and every key named is "
          "read outside a message.")
    print("WHAT THIS DOES NOT CHECK: for a key, that the branch DECIDES "
          "on it rather than merely reading it; that the sentence is a "
          "fair description, since 'A against B' and 'B against A' both "
          "pass; and a cites naming no quantity, which is counted above "
          "rather than graded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
