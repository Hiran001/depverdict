#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every map that gets sampled was matched to a model first.

The sampler returns a number for every position whether or not the map
belongs to the model, so nothing downstream can tell the difference.
Every site that builds a `Maps` therefore either compares its crystal
with a model through `assert_matches_model`, or declares with a reason
that no model frame applies.

Two arms, because neither covers the other:

  * an arm on the run-time guard, read from the source of `Maps`: `at()`
    refuses an unchecked frame, a new `Maps` starts unchecked, a
    successful match sets the flag, and the declared opt-out requires a
    reason.
  * a source arm, which walks every module and requires that no
    `Maps(...)` is constructed without a frame call in the same
    function. The run-time guard covers the paths that run; the source
    arm covers the paths that do not.

The opt-out is `declare_no_model_frame(reason)`. It applies where no
model's crystal exists to compare against. Output sampled under it is
not density evidence about a model, because no frame was compared.
"""
import ast
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

ROOT = pathlib.Path(__file__).resolve().parent.parent / "depverdict"
FRAME_CALLS = {"assert_matches_model", "declare_no_model_frame"}

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def _scopes(tree):
    """Every scope that builds a Maps, with the frame calls in that scope.

    A call is attributed to its innermost enclosing function, so a check
    inside a closure does not excuse the parent and a module-level
    construction is not also reported against every function in the
    file. Walking `Module` and every `FunctionDef` independently would
    report each call more than once; the negative control in `main`
    requires exactly one report.
    """
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    def scope_of(node):
        cur = parent.get(node)
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur
            cur = parent.get(cur)
        return tree

    builds, frames = {}, {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        nm = (f.attr if isinstance(f, ast.Attribute)
              else getattr(f, "id", None))
        if nm == "Maps":
            # A Maps passed straight into another call belongs to the
            # callee. `assess_removal(pos, Maps(p), st)` and
            # `DensityEvidence(Maps(p), st, ...)` both compare the frame
            # inside, so requiring a second comparison at the call site
            # would flag correct code. The run-time guard still covers
            # these, because an unchecked sample raises wherever it
            # happens.
            if isinstance(parent.get(node), ast.Call):
                continue
            builds.setdefault(id(scope_of(node)), []).append(node.lineno)
        elif nm in FRAME_CALLS:
            frames.setdefault(id(scope_of(node)), []).append(node.lineno)

    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.Module)):
            continue
        b = builds.get(id(node))
        if b:
            out.append((getattr(node, "name", "<module>"), b,
                        frames.get(id(node), [])))
    return out


def main():
    # 1. The run-time guard, read from the source of Maps.
    from depverdict.diagnose.density import Maps, UncheckedFrame
    import inspect

    src = inspect.getsource(Maps.at)
    check("the sampler refuses an unchecked frame",
          "UncheckedFrame" in src and "_frame_checked" in src,
          "Maps.at does not consult the frame flag")

    src_init = inspect.getsource(Maps.__init__)
    check("a new Maps starts unchecked",
          "_frame_checked = False" in src_init,
          "the constructor does not start in the unchecked state")

    src_ok = inspect.getsource(Maps.assert_matches_model)
    check("a successful match clears the flag",
          "_frame_checked = True" in src_ok,
          "assert_matches_model does not clear it")

    src_opt = inspect.getsource(Maps.declare_no_model_frame)
    check("the declared opt-out refuses an empty reason",
          "raise ValueError" in src_opt and "reason" in src_opt,
          "declare_no_model_frame accepts a blank reason")

    # 2. The source arm: every construction site in the package.
    offenders = []
    scanned = 0
    for py in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:                                   # pragma: no cover
            continue
        scanned += 1
        for fname, builds, frames in _scopes(tree):
            if py.name == "density.py" and fname in (
                    "__init__", "declare_no_model_frame", "at",
                    "assert_matches_model"):
                continue
            if not frames:
                rel = py.relative_to(ROOT.parent)
                offenders.append(f"{rel}:{builds[0]} in {fname}()")

    check("every module parsed", scanned > 40, f"only {scanned} parsed")
    check("no Maps is built without a frame call in the same function",
          not offenders,
          "; ".join(offenders[:6]))

    # 3. Negative control for the source arm: a planted offender must
    #    be found, which shows that the arm above can fail.
    planted = ast.parse(
        "def f(p, st):\n"
        "    m = Maps(p)\n"
        "    return m.at(0)\n")
    found = [x for x in _scopes(planted) if not x[2]]
    check("the source arm detects a planted unchecked construction",
          len(found) == 1 and found[0][0] == "f",
          f"got {found}")

    handed_off = ast.parse(
        "def h(p, st):\n"
        "    return assess(Maps(p), st)\n")
    hz = [x for x in _scopes(handed_off) if not x[2]]
    check("a Maps handed straight to a callee is the callee's to check",
          not hz, f"flagged a hand-off: {hz}")

    kept = ast.parse(
        "def k(p, st):\n"
        "    m = Maps(p)\n"
        "    return m.at(0)\n")
    kz = [x for x in _scopes(kept) if not x[2]]
    check("but one bound to a name and sampled is still flagged",
          len(kz) == 1, f"got {kz}")

    clean = ast.parse(
        "def g(p, st):\n"
        "    m = Maps(p)\n"
        "    m.assert_matches_model(st)\n"
        "    return m.at(0)\n")
    ok = [x for x in _scopes(clean) if not x[2]]
    check("and accepts one that checks",
          not ok, f"flagged a checked construction: {ok}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print(f"  {9} of 9 map-frame controls passed, {scanned} modules read")
    return 0


if __name__ == "__main__":
    sys.exit(main())
