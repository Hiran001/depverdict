#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which judged metrics the selection targets, derived from the policy.

`depverdict/endtoend.py` issues a verdict about overall improvement, and
that verdict is meaningful only over the metrics the decision loop's
target selection does not read. The first validation report is passed
into the policy, so a metric the policy reads is one whose targets the
policy chose: the instrument that picked the work would also grade it.
`SELECTED_FROM_FIRST_REPORT` records which is which, and
`PRIMARY_METRICS` is derived from it.

A hand-maintained map goes out of date when the policy starts or stops
reading a flag class. This script derives the map from
`depverdict/orchestrate/policy.py` and fails when the two disagree.

The classes are collected by parsing the source rather than by
searching for names, because a substring search for `rsrz` matches
prose, a route table and this file's own output as well as a read.
Every shape in which the policy reads a flag class is resolved from the
syntax tree:

  * a literal path, `_try(state, "validation_flags.rsrz.outliers")`
  * an f-string over a loop variable, `f"validation_flags.{cls}"`,
    with the loop's own literal tuple
  * the same f-string over `ctx["flag_classes"]`, with the literal
    tuple that key is assigned
  * a comprehension rather than a `for` statement, which is the same
    shape in a different grammar

A read whose class cannot be resolved statically, such as one keyed on
a row's own field, is named in the output, and the resolved set is then
reported as a lower bound with respect to those reads.

The mapping from a flag class to an archive metric is a rule: remove
the archive's affixes from the metric's name and ask whether the result
prefixes the class name. A result shorter than four characters has to
equal the class name. No metric name and no class name is written in
this file. Both sets come from the two sources, so a rename in either
is seen. The self-test's fixtures do contain names, and they are never
used as the gate's expectation.

ON NOTHING. A source from which no flag-class read can be resolved
gives exit 2, COULD NOT RUN: nothing was compared. The same holds for a
declaration that cannot be read from `endtoend.py`. `--selftest`
exercises both on planted inputs.

Exit: 0 the derived set equals the declared set, 1 they disagree,
2 could not run.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
POLICY = ROOT / "depverdict" / "orchestrate" / "policy.py"
ENDTOEND = ROOT / "depverdict" / "endtoend.py"

#: The state path a flag class is read under. The one string this file
#: needs, and it is the path's own prefix rather than any class name.
PREFIX = "validation_flags."

#: Stripped from a metric name before it is matched against a flag
#: class. The archive spells a percentage `percent-<thing>-outliers`
#: and a rate `<thing>score`, and the policy spells the class `<thing>`
#: or a longer word beginning with it.
METRIC_AFFIXES = (("percent-",), ("-outliers", "score"))

#: A token shorter than this is not matched as a prefix, so a
#: two-letter coincidence cannot map a metric onto an unrelated class.
MIN_TOKEN = 4


# --------------------------------------------------------------- parsing
def _dict_tuple_values(tree: ast.AST, key: str) -> list:
    """Every string in a literal tuple or list assigned to `key` in a dict.

    `ctx = {"flag_classes": ("ramachandran", ...), ...}` is the shape
    the policy builds its route context in, and a loop over
    `ctx["flag_classes"]` is one of the ways a class is read.
    """
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for k, v in zip(node.keys, node.values):
            if not (isinstance(k, ast.Constant) and k.value == key):
                continue
            if isinstance(v, (ast.Tuple, ast.List)):
                out += [e.value for e in v.elts
                        if isinstance(e, ast.Constant)
                        and isinstance(e.value, str)]
    return out


def _literal_iter(node: ast.AST, tree: ast.AST) -> list | None:
    """The string members of an iterable, where they can be resolved.

    Returns None when the iterable is something this cannot read, which
    is reported rather than treated as empty.
    """
    if isinstance(node, (ast.Tuple, ast.List)):
        got = [e.value for e in node.elts
               if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return got or None
    if (isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)):
        return _dict_tuple_values(tree, node.slice.value) or None
    return None


def _formatted_name(node: ast.JoinedStr) -> tuple:
    """(literal prefix, the name interpolated first) for an f-string."""
    prefix, name = "", None
    for part in node.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            if name is None:
                prefix += part.value
        elif isinstance(part, ast.FormattedValue) and name is None:
            v = part.value
            if isinstance(v, ast.Name):
                name = v.id
            else:
                # Named by its source text, so an unresolved read is
                # legible in the output.
                name = f"the expression `{ast.unparse(v)}`"
    return prefix, name


def flag_classes(source: str) -> dict:
    """Every flag class the source reads, with the shape it read it in.

    Returns `{"classes": sorted set, "by_shape": {...},
    "unresolved": [...]}`. `unresolved` holds the reads whose class is
    computed at run time, each with the expression that produced it, so
    the coverage of this parse is visible in its own output.
    """
    tree = ast.parse(source)
    classes, by_shape, unresolved = set(), {}, []

    # The loop and comprehension variables, with what they can hold.
    held: dict = {}
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, (ast.For, ast.AsyncFor)):
            targets = [(node.target, node.iter)]
        elif isinstance(node, ast.comprehension):
            targets = [(node.target, node.iter)]
        for target, iterable in targets:
            if not isinstance(target, ast.Name):
                continue
            got = _literal_iter(iterable, tree)
            if got:
                held.setdefault(target.id, set()).update(got)

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not node.value.startswith(PREFIX):
                continue
            cls = node.value[len(PREFIX):].split(".")[0].split("[")[0]
            if cls.isidentifier():
                classes.add(cls)
                by_shape.setdefault("a literal path", set()).add(cls)
            continue
        if not isinstance(node, ast.JoinedStr):
            continue
        prefix, name = _formatted_name(node)
        if not prefix.startswith(PREFIX) or prefix != PREFIX:
            continue
        got = held.get(name)
        if got:
            classes |= got
            by_shape.setdefault(
                "an f-string over a resolved iterable", set()).update(got)
        else:
            unresolved.append(name or "an expression with no name")

    return {"classes": sorted(classes),
            "by_shape": {k: sorted(v) for k, v in sorted(by_shape.items())},
            "unresolved": sorted(set(unresolved))}


def declared(source: str) -> dict:
    """`ARCHIVE_METRICS` and `SELECTED_FROM_FIRST_REPORT`, read as literals.

    Parsed rather than imported, so a copy of the module with one
    value changed can be checked without importing a package from it.
    """
    tree = ast.parse(source)
    want = {"ARCHIVE_METRICS": None, "SELECTED_FROM_FIRST_REPORT": None}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        t = node.targets[0]
        if not isinstance(t, ast.Name) or t.id not in want:
            continue
        try:
            want[t.id] = ast.literal_eval(node.value)
        except ValueError:
            want[t.id] = None
    return want


# ----------------------------------------------------------------- rule
def token(metric: str) -> str:
    """The metric's name with the archive's own affixes removed."""
    t = metric.lower()
    for pre in METRIC_AFFIXES[0]:
        if t.startswith(pre):
            t = t[len(pre):]
    for suf in METRIC_AFFIXES[1]:
        if t.endswith(suf):
            t = t[:-len(suf)]
    return t.strip("-_")


def targeted(metrics, classes) -> dict:
    """metric -> the flag classes that read it, by the prefix rule."""
    out = {}
    for m in metrics:
        tok = token(m)
        hits = [c for c in classes
                if c == tok or (len(tok) >= MIN_TOKEN and c.startswith(tok))]
        out[m] = sorted(hits)
    return out


# ------------------------------------------------------------------ gate
def check(policy_source: str, endtoend_source: str, out=sys.stdout) -> int:
    read = flag_classes(policy_source)
    decl = declared(endtoend_source)
    metrics = decl["ARCHIVE_METRICS"]
    selected = decl["SELECTED_FROM_FIRST_REPORT"]

    if not read["classes"]:
        print("COULD NOT RUN: no flag-class read could be resolved from "
              "the policy source, so nothing was compared and nothing "
              "is established.", file=out)
        if read["unresolved"]:
            print(f"  reads whose class is computed at run time: "
                  f"{', '.join(read['unresolved'])}", file=out)
        return 2
    if not metrics or not selected:
        print("COULD NOT RUN: ARCHIVE_METRICS or "
              "SELECTED_FROM_FIRST_REPORT could not be read as a "
              "literal from the endtoend source.", file=out)
        return 2

    print(f"flag classes the policy reads ({len(read['classes'])}): "
          f"{', '.join(read['classes'])}", file=out)
    for shape, got in read["by_shape"].items():
        print(f"  from {shape}: {', '.join(got)}", file=out)
    if read["unresolved"]:
        # Coverage rather than a failure. A class keyed on a row's own
        # field cannot be resolved here, and the classes those rows hold
        # come from the literal tuples above. It is printed so that the
        # resolved set is read as a lower bound.
        print(f"  NOT RESOLVED STATICALLY, so the set above is a lower "
              f"bound with respect to these: "
              f"{', '.join(read['unresolved'])}", file=out)

    hits = targeted(metrics, read["classes"])
    derived = {m for m, cs in hits.items() if cs}
    held = {m for m, cs in hits.items() if not cs}
    print("", file=out)
    for m in sorted(metrics):
        print(f"  {m:24s} token={token(m):10s} read by: "
              f"{', '.join(hits[m]) or 'NOTHING in the policy'}",
              file=out)

    unmapped = [c for c in read["classes"]
                if not any(c in cs for cs in hits.values())]
    if unmapped:
        print(f"\nflag classes the policy reads that are not among the "
              f"judged metrics: {', '.join(unmapped)}", file=out)

    bad = []
    if set(selected) != set(metrics):
        bad.append(
            f"SELECTED_FROM_FIRST_REPORT covers "
            f"{sorted(set(selected))} and the judged metrics are "
            f"{sorted(set(metrics))}; every judged metric needs an entry "
            f"or the verdict reads a missing key as held out")
    declared_true = {m for m, v in selected.items() if v}
    if declared_true != derived:
        bad.append(
            f"declared target-selected {sorted(declared_true)} against "
            f"derived {sorted(derived)}")
        for m in sorted(derived - declared_true):
            bad.append(
                f"  {m} is read by the policy ({', '.join(hits[m])}) and "
                f"is declared held out, so a movement in it would carry "
                f"the verdict while the selection chose its targets")
        for m in sorted(declared_true - derived):
            bad.append(
                f"  {m} is declared target-selected and no read of it "
                f"was found in the policy, so a real endpoint is being "
                f"discarded")

    print("", file=out)
    if bad:
        print("FAIL: the declared map and the policy's own reads "
              "disagree.", file=out)
        for line in bad:
            print(f"  {line}", file=out)
        print(f"\n  declared: "
              f"{ {m: selected[m] for m in sorted(selected)} }", file=out)
        print(f"  derived : "
              f"{ {m: (m in derived) for m in sorted(metrics)} }", file=out)
        return 1
    print(f"OK: {len(derived)} of {len(metrics)} judged metric(s) are "
          f"target-selected ({', '.join(sorted(derived))}) and "
          f"{len(held)} held out ({', '.join(sorted(held))}), which is "
          f"what endtoend.py declares.", file=out)
    print("  WHAT THIS DOES NOT ESTABLISH: that the held-out metrics are "
          "outside what an applied OPERATION optimises. That is a "
          "different axis, it depends on what ran, and "
          "endtoend.primary_endpoints decides it per run.", file=out)
    return 0


# -------------------------------------------------------------- selftest
_SYNTH_HEAD = '''"""A synthetic policy, built by the self-test."""
def _rows(state, ctx):
    for cls in {classes}:
        node = _at(state, f"validation_flags.{{cls}}", raw=True)
    rows = _try(state, "validation_flags.{literal}.outliers")
    for row in rows:
        _try(state, f"validation_flags.{{row['kind']}}.outliers")
'''


def _synthetic(classes, literal) -> str:
    return _SYNTH_HEAD.format(classes=repr(tuple(classes)), literal=literal)


def selftest(out=sys.stdout) -> int:
    """Each arm plants a condition and requires the gate to answer it.

    The fixtures here carry class names, which is what makes them
    fixtures. The gate's expectation is never one of them: it is
    always the declared map read from `endtoend.py`.
    """
    e2e = ENDTOEND.read_text()
    decl = declared(e2e)
    if not decl["SELECTED_FROM_FIRST_REPORT"]:
        print("COULD NOT RUN: the declaration could not be read from "
              f"{ENDTOEND}", file=out)
        return 2
    true_classes = sorted(
        {c for m, v in decl["SELECTED_FROM_FIRST_REPORT"].items() if v
         for c in targeted([m], _all_real_classes())[m]})
    if not true_classes:
        print("COULD NOT RUN: no class in the real policy maps to a "
              "declared target-selected metric, so no arm below can be "
              "built", file=out)
        return 2

    import io
    fails = []

    def arm(label, policy_src, e2e_src, want):
        buf = io.StringIO()
        got = check(policy_src, e2e_src, out=buf)
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'} {label}: exit {got}, "
              f"wanted {want}", file=out)
        if not ok:
            fails.append(label)
            print("\n".join("      " + x
                            for x in buf.getvalue().splitlines()), file=out)

    # Positive: a synthetic policy reading exactly the classes the real
    # one does agrees with the declaration.
    arm("a policy reading the same classes agrees with the declaration",
        _synthetic(true_classes + ["bond", "angle", "plane"],
                   true_classes[0]), e2e, 0)

    # Negative, one class dropped from every read shape. A drop from the
    # tuple alone is not enough, because the literal path below still
    # reads it. That is the intended behaviour: the gate sees every read
    # shape.
    dropped = true_classes[-1]
    arm(f"a policy that stops reading {dropped!r} is caught",
        _synthetic([c for c in true_classes if c != dropped]
                   + ["bond", "angle", "plane"], true_classes[0]), e2e, 1)

    # Negative, the declaration flipped instead of the policy. A
    # held-out metric declared target-selected is a real endpoint being
    # discarded, and the gate refuses that direction too.
    held = sorted(m for m, v in decl["SELECTED_FROM_FIRST_REPORT"].items()
                  if not v)
    flipped = e2e.replace(f'"{held[0]}": False', f'"{held[0]}": True', 1)
    if flipped == e2e:
        print(f"  FAIL could not build the flipped declaration for "
              f"{held[0]}", file=out)
        fails.append("flip")
    else:
        arm(f"{held[0]} flipped to target-selected in the declaration "
            f"is caught",
            _synthetic(true_classes + ["bond", "angle", "plane"],
                       true_classes[0]), flipped, 1)

    # Negative, a class read by the policy and declared held out. This
    # direction would let a target-selected movement carry a claim of
    # improvement.
    sneaked = _synthetic(true_classes + [token(held[0])], true_classes[0])
    arm(f"a policy that starts reading {held[0]}'s class is caught",
        sneaked, e2e, 1)

    # ON NOTHING: a source with no resolvable read is COULD NOT RUN.
    arm("a policy with no flag-class read at all is exit 2, not a pass",
        '"""nothing here reads a flag class."""\nX = 1\n', e2e, 2)

    # ON NOTHING, the other input: a declaration that cannot be read.
    arm("an endtoend source with no declaration is exit 2, not a pass",
        _synthetic(true_classes, true_classes[0]), "X = 1\n", 2)

    # The real sources, through a temporary copy, so the self-test
    # exercises the same entry point a run uses.
    with tempfile.TemporaryDirectory() as td:
        pol = pathlib.Path(td) / "policy_copy.py"
        pol.write_text(POLICY.read_text())
        arm("the real policy against the real declaration",
            pol.read_text(), e2e, 0)

    if fails:
        print(f"\nSELFTEST FAILED: {len(fails)} arm(s): "
              f"{', '.join(fails)}", file=out)
        return 1
    print("\nSELFTEST PASSED: the gate still fails on a dropped read, on "
          "a flipped declaration, on a new read of a held-out metric's "
          "class, and reports COULD NOT RUN on either input being empty.",
          file=out)
    return 0


def _all_real_classes() -> list:
    """The real policy's classes, for building the self-test's fixtures."""
    try:
        return flag_classes(POLICY.read_text())["classes"]
    except (OSError, SyntaxError):
        return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", default=str(POLICY))
    ap.add_argument("--endtoend", default=str(ENDTOEND))
    ap.add_argument("--selftest", action="store_true",
                    help="plant each condition and require it to be caught")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    try:
        pol = pathlib.Path(a.policy).read_text()
        e2e = pathlib.Path(a.endtoend).read_text()
    except OSError as exc:
        print(f"COULD NOT RUN: {exc}", file=sys.stderr)
        return 2
    try:
        return check(pol, e2e)
    except SyntaxError as exc:
        print(f"COULD NOT RUN: a source could not be parsed: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
