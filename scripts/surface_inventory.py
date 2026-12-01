#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What does this package contain, and what can a user reach?

A capability that is built and wired to nothing is not something a user
can run, so each public definition is reported with the routes that reach
it.

Reachability is resolved through imports and through the check registry,
never by matching a bare name. Two properties of this package make
bare-name matching unsafe in opposite directions, and each is handled
explicitly:

  * `run(` occurs in almost every file. A call therefore counts only when
    the name is imported in that file from that module, or is written
    `module.name(`. Matching the bare name would report a module reachable
    because an unrelated function shares its name.
  * every check is registered by an `@check(...)` decorator and invoked
    through `_REGISTRY`, never by name. A decorated definition is resolved
    as reachable through the registry.

Resolution is also transitive: a definition called by a module the command
line calls is reachable from the command line. It is static: a call made
through getattr, a string lookup or a dispatch table other than the check
registry is not followed, so a definition reached only that way reads as
unreached.

Recorded per public function or class at module level, outside cli.py and
server.py. Methods are not listed. --json prints every row. The text
output gives the counts and the modules with no reachable public
definition:

  CLI    reachable from depverdict/cli.py
  MCP    reachable from depverdict/server.py
  REG    registered as a check and run through the registry
  TEST   called by anything under tests/
  BENCH  called by anything under bench/

Usage: python3 -I scripts/surface_inventory.py [--json]
Exit 0 the inventory was reported, 2 a module could not be parsed or a
known answer in MUST_REACH or MUST_NOT_REACH is misclassified.
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "depverdict"


def modname(p: pathlib.Path) -> str:
    """The name other modules use for this file.

    For `ligand/__init__.py` that is `ligand`, not `__init__`, because
    `from depverdict import ligand as L; L.assess(...)` is how the ligand
    tools are reached and the chain resolves only under the directory
    name."""
    return p.parent.name if p.stem == "__init__" else p.stem


def _header(tree) -> str:
    """The module's import statements, so a definition unparsed on its own
    still resolves the names it uses."""
    out = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out.append(ast.unparse(n))
    return "\n".join(out)


class Defs(ast.NodeVisitor):
    """Public definitions, and which are registered checks."""

    def __init__(self):
        self.items = []

    def visit_FunctionDef(self, n):
        self._one(n)

    def visit_AsyncFunctionDef(self, n):
        self._one(n)

    def visit_ClassDef(self, n):
        if not n.name.startswith("_"):
            self.items.append({"name": n.name, "kind": "class",
                               "registered": False})

    def _one(self, n):
        if n.name.startswith("_"):
            return
        reg = any("check" == ast.unparse(d).split("(")[0].strip()
                  or ast.unparse(d).startswith("check(")
                  for d in n.decorator_list)
        self.items.append({"name": n.name, "kind": "function",
                           "registered": reg})


modpaths: set = set()


def calls_in(path_or_src, modname_of: dict, own=None) -> set:
    """(module, name) pairs this source calls or references.

    Resolved three ways, and only these three:
      1. `from depverdict.x import name` then `name(...)`  ->  (x, name)
      2. `import depverdict.x as x` or `from . import x` then `x.name(...)`
      3. with `own=(module, {names defined in it})`, a bare `name(...)` that
         names a definition in that module  ->  (module, name)

    Route 3 resolves a helper called by a function in the same file. A
    bare call carries no import to resolve, so without it a helper such as
    `detect_columns`, which `refmac.run` calls in its own module, would
    read as reached by nothing.

    A bare `name(` matching neither an import nor a local definition
    resolves to nothing.
    """
    src = (path_or_src if isinstance(path_or_src, str)
           else path_or_src.read_text(errors="replace"))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    imported = {}        # local name -> (module, original name)
    modules = {}         # local alias -> module
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            base = (n.module or "").split(".")[-1]
            for a in n.names:
                local = a.asname or a.name
                # Whether the imported thing is a submodule or a name
                # inside one is decided by whether the path
                # `<n.module>/<a.name>.py` exists, not by whether a module
                # with that stem exists anywhere: a module and a function
                # may share a name, as `from .run import run` does, and
                # only the path distinguishes them.
                path = (n.module.replace(".", "/") + "/" if n.module
                        else "") + a.name
                is_submodule = any(
                    k.endswith(path + ".py") or k.endswith("/" + a.name + ".py")
                    and (not n.module or n.module.split(".")[-1]
                         in k.split("/"))
                    for k in modpaths)
                if is_submodule:
                    modules[local] = a.name
                else:
                    imported[local] = (base, a.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                modules[a.asname or a.name.split(".")[-1]] = \
                    a.name.split(".")[-1]
    own_mod, own_names = own if own else ("", frozenset())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            v = n.value
            if isinstance(v, ast.Name) and v.id in modules:
                out.add((modules[v.id], n.attr))
        elif isinstance(n, ast.Name):
            if n.id in imported:
                out.add(imported[n.id])
            elif own_mod and n.id in own_names:
                out.add((own_mod, n.id))
    return out


# Known answers, asserted on every run, so the classifier reports a result
# only while it agrees with cases whose answer is known independently. A
# wrong reachability analysis still emits a plausible list, and these cases
# are what tells the two apart.
MUST_REACH = [("run", "run"), ("report", "text"), ("cif", "Cif"),
              ("safety", "ReadOnlyGuard"), ("ligand", "assess"),
              # Refinement reaches both transports: a CLI --refine and an
              # MCP `refine` tool. detect_columns and parse_r_factors are
              # reached transitively through run().
              ("refmac", "run"), ("refmac", "detect_columns"),
              ("components", "describe"),
              # Water triage and pruning reach both transports: a CLI
              # --waters / --prune-waters and an MCP `review_waters` tool,
              # through depverdict/refine/run.py.
              ("waters", "triage"), ("waters", "prune"),
              ("waters", "summarise"), ("contacts", "water_clashes"),
              ("contacts", "as_report_residues"),
              ("density", "room_for")]
# Deliberately internal, so a count of unreachable definitions is not read as
# a count of gaps. `text_report` is a renderer no transport prints.
# `graph_from_residue` takes a gemmi Residue; both callers hold an
# `inventory.Instance` and use `graph_from_residue_like`.
MUST_NOT_REACH = [("inventory", "text_report"),
                  ("graph", "graph_from_residue")]


def self_test(rows) -> list:
    idx = {(r["module"].split("/")[-1].replace(".py", "")
            if not r["module"].endswith("__init__.py")
            else r["module"].split("/")[-2], r["name"]): r for r in rows}
    bad = []
    for key in MUST_REACH:
        r = idx.get(key)
        if r is None:
            bad.append(f"{key} is not in the inventory at all")
        elif not r["reachable"]:
            bad.append(f"{key[0]}.{key[1]} is reachable in fact and the "
                       f"classifier says it is not")
    for key in MUST_NOT_REACH:
        r = idx.get(key)
        if r is None:
            bad.append(f"{key} is not in the inventory at all")
        elif r["reachable"]:
            bad.append(f"{key[0]}.{key[1]} is wired to nothing and the "
                       f"classifier says it is reachable")
    return bad


def main() -> int:
    as_json = "--json" in sys.argv
    files = [p for p in sorted(PKG.rglob("*.py"))
             if "__pycache__" not in str(p)]
    modname_of = {modname(p): str(p.relative_to(ROOT)) for p in files}
    global modpaths
    modpaths = {str(p.relative_to(ROOT)) for p in files}

    defs = {}
    for p in files:
        d = Defs()
        try:
            d.visit(ast.parse(p.read_text(errors="replace")))
        except SyntaxError as e:
            print(f"  UNPARSEABLE: {p} ({e})")
            return 2
        defs[str(p.relative_to(ROOT))] = (modname(p), d.items)

    # Reachability is transitive: a function called by a module that the
    # CLI calls is reachable from the CLI. With direct calls alone,
    # depverdict/run.py:run, the function the command line exists to call,
    # would read as unreachable.
    edges = {}                       # (module, name) -> set of callees
    for p in files:
        mod = modname(p)
        try:
            tree = ast.parse(p.read_text(errors="replace"))
        except SyntaxError:
            continue
        # Every name defined at this module's top level, public or not, so a
        # bare call to a private helper is an edge too.
        local = frozenset(
            node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)))
        # Callees are recorded per definition rather than per module.
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                edges[(mod, node.name)] = calls_in(
                    ast.unparse(node) + "\n" + _header(tree), modname_of,
                    own=(mod, local - {node.name}))
        edges.setdefault((mod, "<module>"), set())
        edges[(mod, "<module>")] |= calls_in(p, modname_of, own=(mod, local))

    def closure(seeds):
        seen, stack = set(seeds), list(seeds)
        while stack:
            cur = stack.pop()
            for nxt in edges.get(cur, ()):  # callees of this definition
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
            # a module-level reference pulls in that module's own imports
            modonly = (cur[0], "<module>")
            if modonly not in seen and modonly in edges:
                seen.add(modonly)
                stack.append(modonly)
        return seen

    def reach(src_files):
        direct = set()
        for f in src_files:
            direct |= calls_in(f, modname_of)
        return closure(direct)

    cli = reach([PKG / "cli.py"])
    mcp = reach([PKG / "server.py"])
    # The registry is the third transport. A registered check is reached by
    # `run_all`, so everything that check calls is reached too, including a
    # helper that only a registered check calls.
    registry_seeds = {(mod, it["name"])
                      for rel, (mod, items) in defs.items()
                      for it in items if it["registered"]}
    registry = closure(registry_seeds)
    tests = reach(list((ROOT / "tests").rglob("*.py")))
    bench = reach(list((ROOT / "bench").rglob("*.py")))

    rows = []
    for rel, (mod, items) in defs.items():
        if rel.endswith(("cli.py", "server.py")):
            continue
        for it in items:
            key = (mod, it["name"])
            rows.append({
                "module": rel, "name": it["name"], "kind": it["kind"],
                "registered": it["registered"],
                "cli": key in cli, "mcp": key in mcp,
                "registry": key in registry,
                "test": key in tests, "bench": key in bench})
    for r in rows:
        r["reachable"] = (r["cli"] or r["mcp"] or r["registered"]
                          or r["registry"])
        r["exercised"] = r["test"] or r["bench"]

    unreach = [r for r in rows if not r["reachable"]]
    orphan = [r for r in unreach if not r["exercised"]]
    by_mod = {}
    for r in unreach:
        by_mod.setdefault(r["module"], []).append(r)
    dead = sorted(m for m, u in by_mod.items()
                  if len(u) == sum(1 for r in rows if r["module"] == m))

    st = self_test(rows)
    if st:
        print("  SELF-TEST FAILED, so no count below can be trusted:")
        for x in st:
            print(f"    {x}")
        return 2
    print(f"  self-test: {len(MUST_REACH)} known-reachable and "
          f"{len(MUST_NOT_REACH)} known-unreachable definitions are "
          f"classified correctly\n")

    if as_json:
        print(json.dumps({"rows": rows, "unreachable": len(unreach),
                          "orphan": len(orphan),
                          "fully_unreachable_modules": dead}, indent=1))
        return 0

    n_reg = sum(1 for r in rows if r["registered"])
    print(f"  public definitions scanned        : {len(rows)}")
    print(f"  registered checks (via _REGISTRY) : {n_reg}")
    print(f"  otherwise reachable from CLI/MCP  : "
          f"{sum(1 for r in rows if (r['cli'] or r['mcp']) and not r['registered'])}")
    print(f"  reachable by NO route             : {len(unreach)}")
    print(f"  of those, exercised by nothing    : {len(orphan)}")
    print()
    print(f"  MODULES WITH NO REACHABLE PUBLIC DEFINITION ({len(dead)}):")
    for m in dead:
        marks = [f"{r['name']}[{'T' if r['test'] else '-'}"
                 f"{'B' if r['bench'] else '-'}]" for r in by_mod[m]]
        print(f"    {m}\n      {', '.join(marks)}")
    print("\n  T = called by a test, B = by a benchmark")
    print("\n  LIMIT: resolution is static. A call made through getattr or "
          "a dispatch table other than the check registry still reads as "
          "unreached, and a definition kept deliberately internal is not "
          "distinguished from one that was meant to be exposed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
