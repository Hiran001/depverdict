#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""No function may bind a name that a module-level import already binds.

Python decides scope per function, not per statement: a single
assignment anywhere in a function makes that name local for the whole
function, including lines above the assignment. So a module-level
`from .report import text` and a local `text = ...` in one branch turn
every other use of `text` in that function into `UnboundLocalError` at
run time, on every path, whether or not the branch executes.

The case in `depverdict/cli.py` shows why the scan reads source. `main()`
ends with `print(as_json(result) if a.json else text(result, ...))`, so
a local `text` bound anywhere in `main` makes every run without `--json`
raise, while a run with `--json`, where that expression is not
evaluated, still passes.

Checked: two bindings, over every module under `depverdict/`.

  Assignment. `x = ...`, `x += ...`, `x: T = ...`, `for x in ...`,
  `with ... as x`, and `(x := ...)`, where `x` is bound by a
  module-level `import` or `from ... import` in the same file.

  Parameter. A positional, keyword-only, `*args` or `**kwargs`
  parameter with the same name as a module-level import.

Not checked, by design:

  A local `import` of the same module inside a function. It rebinds the
  name to the same object, so no use can observe a difference. Flagging
  it would be a false positive against a common and correct idiom.

  A name inside a subscript index on the left of an assignment, as in
  `written_b[gemmi.cif.as_string(k)] = v`. That is a Load, not a
  binding, and the precision arm below requires that it is not
  reported.

  Class attributes and module-level rebinding, which are not function
  scope and do not produce this failure.

Exit 0 clean, 1 a shadow or a failing arm, 2 could not run.

Run: ./.venv/bin/python -I tests/test_no_shadowed_imports.py
"""
from __future__ import annotations

import ast
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent / "depverdict"

results: list[tuple[bool, str]] = []


def check(label: str, got, want) -> None:
    ok = got == want
    results.append((ok, label))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{'' if ok else f': got {got!r}, expected {want!r}'}")


def _module_imports(tree: ast.Module) -> set:
    """Names bound by an import at module level only."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                names.add(al.asname or al.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name != "*":
                    names.add(al.asname or al.name)
    return names


def _locally_imported(fn) -> set:
    """Names a function imports itself, which rebind the same object."""
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                if al.name != "*":
                    names.add(al.asname or al.name.split(".")[0])
    return names


def _bound_by_assignment(fn) -> dict:
    """name -> first line, for every Store binding in this function body.

    Only a Store context binds. A Name in the index of a subscript target
    is a Load and is not collected.
    """
    out: dict = {}
    for node in ast.walk(fn):
        targets = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For,
                               ast.AsyncFor, ast.NamedExpr)):
            targets = [node.target]
        elif isinstance(node, ast.withitem):
            targets = [node.optional_vars] if node.optional_vars else []
        for t in targets:
            if t is None:
                continue
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    line = getattr(sub, "lineno", -1)
                    if sub.id not in out or line < out[sub.id]:
                        out[sub.id] = line
    return out


def _parameters(fn) -> dict:
    a = fn.args
    everything = (list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)
                  + ([a.vararg] if a.vararg else [])
                  + ([a.kwarg] if a.kwarg else []))
    return {p.arg: p.lineno for p in everything}


def scan(paths) -> list:
    """Every shadow in `paths`. One function, used by every arm below.

    The arms must not re-implement this: a control whose expectation comes
    from a second copy of the rule stops testing the rule that ships.
    """
    found = []
    for path in sorted(paths):
        try:
            tree = ast.parse(pathlib.Path(path).read_text())
        except SyntaxError as e:
            found.append((str(path), "<file>", "<unparseable>", -1,
                          f"SyntaxError: {e}"))
            continue
        imported = _module_imports(tree)
        if not imported:
            continue
        for fn in [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            exempt = _locally_imported(fn)
            for name, line in sorted(_bound_by_assignment(fn).items()):
                if name in imported and name not in exempt:
                    found.append((str(path), fn.name, name, line,
                                  "assignment"))
            for name, line in sorted(_parameters(fn).items()):
                if name in imported:
                    found.append((str(path), fn.name, name, line,
                                  "parameter"))
    return found


def _plant(source: str) -> list:
    """Run the scan over one planted module and return its findings."""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "planted.py"
        p.write_text(source)
        return scan([p])


# The assignment form: the local binding is inside a nested branch and the
# module-level name is called at the end of the function.
DEFECT = '''
from .report import text, as_json

def main(a):
    result = compute()
    if a.needs_report:
        try:
            pass
        except Exception:
            text = _report_text(a.path)
            if text is None:
                return 2
    return print(as_json(result) if a.json else text(result))
'''

# Correct code: a name in a subscript index is a Load and must not be
# flagged.
SUBSCRIPT_INDEX = '''
import gemmi

def collect(block):
    written = {}
    for k in block:
        written[gemmi.cif.as_string(k).strip()] = 1.0
    return written
'''

# Correct code: a local import rebinds the same object.
LOCAL_IMPORT = '''
import gemmi

def read(path):
    import gemmi
    return gemmi.read_structure(path)
'''

PARAMETER = '''
from .report import text

def render(text):
    return text.upper()
'''


def main() -> int:
    if not PKG.is_dir():
        print(f"{PKG} is not a directory.\nNOT A PASS: nothing was "
              f"scanned, so nothing was established.")
        return 2

    modules = sorted(PKG.rglob("*.py"))
    if not modules:
        print(f"no modules found under {PKG}.\nNOT A PASS: an empty scan "
              f"establishes nothing.")
        return 2

    # Arms 1 and 2: the package itself, with the denominator printed.
    found = scan(modules)
    by_kind = {}
    for *_, kind in found:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    print(f"  scanned {len(modules)} module(s) under {PKG.name}/")
    for f in found:
        print(f"    SHADOW  {f[0]}::{f[1]}  {f[3]}: {f[2]} ({f[4]})")
    check("no function binds a module-level import by assignment",
          by_kind.get("assignment", 0), 0)
    check("no function binds a module-level import as a parameter",
          by_kind.get("parameter", 0), 0)

    # Arm 3: sensitivity. The scan must catch a planted shadow of the
    # assignment form. Without this arm the two above would be satisfied
    # by a scan that finds nothing anywhere.
    hits = _plant(DEFECT)
    check("a planted shadow is caught: a local `text` over an imported one",
          [(h[1], h[2], h[4]) for h in hits],
          [("main", "text", "assignment")])

    # Arm 4: sensitivity for the parameter form.
    hits = _plant(PARAMETER)
    check("a parameter shadowing an imported name is caught",
          [(h[1], h[2], h[4]) for h in hits],
          [("render", "text", "parameter")])

    # Arm 5: precision. A name in a subscript index is a Load.
    check("a name inside a subscript index is NOT reported",
          _plant(SUBSCRIPT_INDEX), [])

    # Arm 6: precision. A local import of the same module is not a shadow.
    check("a local import of the same module is NOT reported",
          _plant(LOCAL_IMPORT), [])

    passed = sum(1 for ok, _ in results if ok)
    print(f"\n  {passed} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that any shadow it finds actually "
          "breaks at run time, which depends on whether the shadowed name "
          "is read on a reachable path. It reports the binding, which is "
          "the property a reader can act on; the run-time consequence is "
          "what tests/test_exit_status.py measures.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
