#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every name a server tool reads is one it can see.

A server tool that passes a name its signature never declared reads a
name that resolves to nothing. Each call site sits inside a broad
`except Exception`, so the `NameError` does not reach the caller. A step
is then skipped, or the tool fails on every call, and the capability is
absent from this transport while the command line still has it.

The transport-parity control does not cover this. It compares which
capabilities each transport exposes, a question about the flag table.
Whether a function's body reads only names it can see is a question
about the body, and this file asks it.

The rule is narrow: a top-level function in `server.py` may read its
parameters, anything it binds, anything the module binds, and the
builtins. Server tools are flat by construction, so an enclosing-scope
chain is not modelled, and an arm below asserts that assumption.

These controls run when the file is run as a script, and
`tests/test_standalone_controls.py` runs it that way under pytest.
"""
import ast
import builtins
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

SERVER = pathlib.Path(__file__).resolve().parent.parent / "depverdict" / "server.py"
BUILTINS = set(dir(builtins))

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def _module_names(tree):
    out = {"__name__", "__file__", "__doc__"}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for x in ast.walk(n):
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                    out.add(x.id)
        elif isinstance(n, (ast.If, ast.Try, ast.With)):
            for sub in ast.walk(n):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for a in sub.names:
                        out.add((a.asname or a.name).split(".")[0])
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    out.add(sub.id)
    return out


def _visible_in(fn):
    a = fn.args
    out = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs}
    if a.vararg:
        out.add(a.vararg.arg)
    if a.kwarg:
        out.add(a.kwarg.arg)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                out.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
        elif isinstance(n, ast.comprehension):
            for x in ast.walk(n.target):
                if isinstance(x, ast.Name):
                    out.add(x.id)
        elif isinstance(n, ast.withitem) and n.optional_vars is not None:
            for x in ast.walk(n.optional_vars):
                if isinstance(x, ast.Name):
                    out.add(x.id)
    return out


def undefined_in(fn, module_names):
    vis = _visible_in(fn) | module_names | BUILTINS
    return sorted({n.id for n in ast.walk(fn)
                   if isinstance(n, ast.Name)
                   and isinstance(n.ctx, ast.Load)
                   and n.id not in vis})


def main():
    tree = ast.parse(SERVER.read_text())
    mod = _module_names(tree)
    tools = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    check("the server was parsed and has functions", bool(tools),
          "no top-level function found, so this control proves nothing")

    # The assumption this control rests on: at most two nested definitions.
    nested = sum(1 for f in tools for x in ast.walk(f)
                 if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and x is not f)
    check("server tools are flat enough for a one-level scope model",
          nested <= 2,
          f"{nested} nested definitions; the scope model would need to "
          f"chain enclosing functions")

    bad = []
    for fn in tools:
        u = undefined_in(fn, mod)
        if u:
            bad.append(f"{fn.name}(): {', '.join(u)}")
    check("no server tool reads a name it cannot see",
          not bad, "; ".join(bad[:5]))

    # The negative arm. A scope model that saw every name would pass the
    # check above, so an undeclared name is planted and required to be
    # found.
    planted = ast.parse(
        "def t(model):\n"
        "    return helper(model, flavour=flavour)\n")
    got = undefined_in(planted.body[0], {"helper"})
    check("a planted undeclared name is detected",
          got == ["flavour"], f"got {got}")

    clean = ast.parse(
        "def t(model, flavour='x'):\n"
        "    import os\n"
        "    out = os.path.join(model, flavour)\n"
        "    return out\n")
    got2 = undefined_in(clean.body[0], set())
    check("and a function that declares everything is not flagged",
          not got2, f"flagged {got2}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print(f"  all name controls passed over {len(tools)} server functions")
    print("  WHAT THIS DOES NOT ESTABLISH: that a declared parameter is "
          "USED, or that its value is right. It establishes that no body "
          "reads a name that resolves to nothing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

