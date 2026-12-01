#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every public definition in the package, from the AST, with its signature.

A reading aid, not a measurement. For each module under depverdict/ that has
a docstring or a public definition it prints the first docstring line and
the line count, each public function with its signature and decorators,
each public class with its bases, and each public method with its
signature. The first docstring line follows each function and class, and
--full adds it for each method. Reachability is a separate question and is
reported by scripts/surface_inventory.py.

Run: ./.venv/bin/python -I scripts/capability_map.py [--full]
"""
from __future__ import annotations

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def first_line(node) -> str:
    d = ast.get_docstring(node) or ""
    for ln in d.splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def sig(fn) -> str:
    a = fn.args
    parts = []
    defaults = [None] * (len(a.args) - len(a.defaults)) + list(a.defaults)
    for arg, dflt in zip(a.args, defaults):
        if arg.arg == "self":
            continue
        t = f"{arg.arg}"
        if dflt is not None:
            try:
                t += f"={ast.unparse(dflt)}"
            except Exception:
                t += "=..."
        parts.append(t)
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    for arg, dflt in zip(a.kwonlyargs, a.kw_defaults):
        t = arg.arg + ("=" + ast.unparse(dflt) if dflt is not None else "")
        parts.append(t)
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    return f"{fn.name}({', '.join(parts)})"


def main() -> int:
    full = "--full" in sys.argv
    files = sorted(p for p in (ROOT / "depverdict").rglob("*.py")
                   if "__pycache__" not in str(p))
    n_mod = n_def = 0
    for f in files:
        tree = ast.parse(f.read_text())
        pub = [n for n in tree.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef))
               and not n.name.startswith("_")]
        if not pub and not ast.get_docstring(tree):
            continue
        n_mod += 1
        rel = f.relative_to(ROOT)
        print(f"\n{'=' * 78}\n{rel}  ({len(f.read_text().splitlines())} lines)")
        doc = first_line(tree)
        if doc:
            print(f"  | {doc}")
        for n in pub:
            n_def += 1
            if isinstance(n, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in n.bases)
                print(f"  class {n.name}({bases})")
                if first_line(n):
                    print(f"      {first_line(n)}")
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and not m.name.startswith("_"):
                        n_def += 1
                        print(f"      .{sig(m)}")
                        if full and first_line(m):
                            print(f"          {first_line(m)}")
            else:
                deco = [ast.unparse(d) for d in n.decorator_list]
                tag = f"  [{', '.join(deco)}]" if deco else ""
                print(f"  def {sig(n)}{tag}")
                if first_line(n):
                    print(f"      {first_line(n)}")
    print(f"\n{'=' * 78}\n{n_def} public definitions in {n_mod} modules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
