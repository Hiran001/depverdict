#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whether something a user runs can reach each capability.

A capability can be present, controlled and correct while nothing is
able to invoke it. Its controls then run in a state production cannot
reach, so they establish that the function works and say nothing about
whether a user can reach it. The transport-parity suite asks one part
of this, whether a command-line action has a server counterpart. This
suite asks the rest.

Reachable is defined by the arms below:

  1. a writing operation's module and function exist and are importable
  2. its catalogue record names that module and function, which is what
     the driver's generic dispatch requires
  3. a measure selects for it, or an entry point exposes it, or it is
     declared as reachable only by naming it in a plan
  4. every check module is in the set the coverage scan mutates
  5. the rotamer consensus route's reach at two copies is computed from
     the rule in the source, and the route is closed there
  6. every public function of the package is referenced from another
     module or by code in its own, or is declared as referenced only
     from tests. A function registered by a decorator or named in the
     catalogue is taken as dispatched and is not examined

Not established here: that a reachable capability is correct, or that a
user would find it.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import ast
import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict.orchestrate.catalogue import OPERATIONS, WRITES
    from depverdict.refine import cycle as CYCLE
except Exception as exc:                                   # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


#: Source that can reach an operation. A reference in any of these is
#: a caller a user can arrive at.
ENTRY_POINTS = ("depverdict/cli.py", "depverdict/server.py",
                "depverdict/orchestrate/policy.py",
                "depverdict/orchestrate/state.py",
                "depverdict/refine/run.py", "depverdict/run.py")


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    writers = [o for o in OPERATIONS if o.kind == WRITES]

    # An empty set is not a pass. With no writing operation found, every
    # arm below would be vacuously true.
    check("writing operations were found to check",
          writers, "no operation has kind WRITES, so this suite "
                   "compared nothing and establishes nothing")
    if not writers:
        return 1
    print(f"         ({len(writers)} writing operation(s) of "
          f"{len(OPERATIONS)})")

    # 1. The code the record names exists.
    broken = []
    for o in writers:
        if not o.module or not o.function:
            broken.append(f"{o.id}: names no module/function")
            continue
        try:
            m = importlib.import_module(f"depverdict.{o.module}")
        except Exception as e:                             # noqa: BLE001
            broken.append(f"{o.id}: depverdict.{o.module} "
                          f"({type(e).__name__})")
            continue
        if not hasattr(m, o.function):
            broken.append(f"{o.id}: depverdict.{o.module} has no "
                          f"{o.function}")
    check("every writing operation's module and function import",
          not broken, "; ".join(broken))

    srcs = {}
    for rel in ENTRY_POINTS:
        q = ROOT / rel
        srcs[rel] = q.read_text() if q.is_file() else ""

    # 2. The driver can dispatch it.
    #
    #    `orchestrate/driver.py` dispatches generically,
    #    `getattr(import_module(module), function)`, so an operation
    #    present in the catalogue is invocable by id and needs no
    #    literal mention in any entry point. A search of the source for
    #    its name would report such an operation as unreachable.
    #
    #    The driver requires the module, the function and the record
    #    naming them, and that is what this arm asserts.
    named = [o.id for o in writers if not (o.module and o.function)]
    check("every writing operation names a module and function the "
          "driver can dispatch",
          not named,
          f"the driver resolves an operation through its catalogue "
          f"record, so one without these cannot be run at all: {named}")

    # 3. An operation the cycle can select. A writing operation that
    #    no measure selects for and that no surface exposes can be
    #    dispatched by id and is never chosen. Being chosen is the
    #    reachability that matters to a user who is not naming
    #    operations by hand.
    #
    #    This relation is distinct from `disturbs`: an operation may
    #    disturb a measure without that measure selecting for it. The
    #    requirement that a measure names every operation gating its own
    #    write on it is asserted in tests/test_cycle.py and is not
    #    repeated here.
    selected = set()
    for m in CYCLE.MEASURES:
        selected.update(m.get("selects_for_operations") or ())
    #    An entry point exposes an operation by a reference and not by
    #    a substring. A bare module stem searched for in the source
    #    matches ordinary words: `fix` occurs inside a `--fix-geometry`
    #    help string, `run` inside `from .run import run`, `carry`
    #    inside prose, `local` inside `compare_with_local`. A new
    #    operation whose module is named `fix.py` or `run.py` would then
    #    be admitted with nothing exposing it. The arm reads string
    #    literals and imported module paths from the parsed entry
    #    points instead. Three writing operations are exposed by
    #    neither and are declared below.
    #
    #    Reachable only by naming it in a plan. The driver resolves any
    #    catalogue id, so these three can be run, and no surface chooses
    #    them: `policy.OPERATIONS`, the curated tuple of recommendations,
    #    carries none of them, and no flag or server tool names them.
    #    Each is declared with that reason, so that a new orphan is
    #    reported rather than absorbed.
    ONLY_BY_PLAN = {
        "coot_rsr.ligand_refit": "all-atom real-space refinement through "
                                 "Coot is outside the loop by the owner's "
                                 "decision, and no flag or server tool "
                                 "names it; it is dispatched by catalogue "
                                 "id",
        "refine.carry": "no flag and no server tool reaches "
                        "refine.carry.carry; --carry-free-set is "
                        "reflections.carry_free_set, a different thing",
        "refine.local": "no flag and no server tool reaches "
                        "refine.local.refine_locally",
    }
    surfaced = set()
    for rel in ENTRY_POINTS:
        try:
            tree = ast.parse(srcs.get(rel, ""))
        except SyntaxError:
            continue
        lits, mods = set(), set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                lits.add(n.value)
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    here = pathlib.PurePosixPath(rel).with_suffix("").parts
                    base = ".".join(
                        [*here[1:len(here) - n.level], base]).strip(".")
                for al in n.names:
                    mods.add(base.strip("."))
                    mods.add(f"{base}.{al.name}".strip("."))
            elif isinstance(n, ast.Import):
                for al in n.names:
                    mods.add(al.name.removeprefix("depverdict."))
        for o in writers:
            if (o.id in lits or o.module in mods
                    or any(o.module in lit for lit in lits)):
                surfaced.add(o.id)
    orphan = sorted({o.id for o in writers} - selected - surfaced
                    - set(ONLY_BY_PLAN))
    check("every writing operation is either selected by a measure or "
          "exposed on a surface",
          not orphan,
          f"dispatchable by id and never chosen: {orphan}")
    #    A declaration cannot cover a surfaced operation. A declaration
    #    left in place after a flag is added would hide that the list is
    #    out of date.
    stale = sorted(set(ONLY_BY_PLAN) & (selected | surfaced))
    check("every plan-only declaration is still plan-only",
          not stale,
          f"declared unreachable from a surface and now reachable: "
          f"{stale}")

    # 4. Every check module is in the set the scan mutates. The scan's
    #    set is a hand-written list, so its completeness is asserted
    #    against the modules on disk.
    try:
        import importlib.util as _u
        spec = _u.spec_from_file_location(
            "_m", ROOT / "bench" / "measure_mutation_coverage.py")
        mod = _u.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scanned = set(mod.FAMILY_FILES)
    except Exception as e:                                 # noqa: BLE001
        # NOT A PASS: a set that could not be read is not evidence that
        # the set is complete.
        check("the coverage scan's module set could be read", False,
              f"{type(e).__name__}: {e}")
        scanned = None
    if scanned is not None:
        on_disk = {q.stem for q in (ROOT / "depverdict" / "checks").glob("*.py")
                   if q.stem not in {"__init__", "registry"}
                   and not q.stem.startswith("_")}
        missing = sorted(on_disk - scanned)
        check("every check module is in the set the coverage scan mutates",
              not missing,
              f"shipped and never mutated: {missing}")

    # 5. A precondition that no input of one class can satisfy is
    #    recorded. The rotamer consensus route needs a strict majority
    #    of the scored copies. At two copies that requires both to agree
    #    and be accepted, in which case neither is flagged, so the route
    #    is closed for every structure with two copies.
    #
    #    The reach is computed from the rule as it stands in the source.
    #    The rule in depverdict/geometry/rotamer.py requires an accepted
    #    conformation to be held by `g["n"] * 2 > scored` copies and by
    #    at least MIN_CONSENSUS_COPIES. At two copies, a group leaving
    #    anything flagged has n = 1, so the strict majority closes the
    #    route and the floor is not reached. Relaxing the comparison to
    #    `>=` opens the route whenever the floor is 1 or less, and this
    #    arm fails on that change. A restatement of the rule such as
    #    `max(MC, 2 // 2 + 1) < 2` reduces to `max(MC, 2) < 2`, which is
    #    False for every value of MIN_CONSENSUS_COPIES including 1, 0
    #    and -1, and so could not detect it.
    try:
        import inspect as _inspect
        from depverdict.geometry import rotamer as _rot
        MC = _rot.MIN_CONSENSUS_COPIES
        rule = _inspect.getsource(_rot)
        strict = 'g["n"] * 2 > scored' in rule
        relaxed = 'g["n"] * 2 >= scored' in rule
        # A rule that cannot be found is an error and not a skip. With
        # neither form present the reach is not computed, and both
        # checks below fail.
        check("the majority rule the reach is computed from is in the "
              "source",
              strict or relaxed,
              "neither `g[\"n\"] * 2 > scored` nor its `>=` form is in "
              "depverdict/geometry/rotamer.py, so the reach at two copies "
              "could not be computed and this arm establishes nothing")
        scored = 2
        reachable_at_2 = any(
            (n * 2 > scored if strict else n * 2 >= scored) and n >= MC
            for n in range(1, scored)) if (strict or relaxed) else None
        check("the consensus route's reach at two copies is KNOWN and "
              "recorded, not discovered by a user",
              reachable_at_2 is False,
              f"with MIN_CONSENSUS_COPIES={MC!r} and a "
              f"{'strict' if strict else 'relaxed' if relaxed else 'unreadable'} "
              f"majority the route "
              f"is reachable at two copies; update it and the guidance "
              f"that states the limit")
    except Exception as e:                                 # noqa: BLE001
        check("the consensus route's constant could be read", False,
              f"{type(e).__name__}: {e}")

    # 6. No public function is reached by nothing. The catalogue arms
    #    above cover operations. This arm covers every public function
    #    in the package.
    #
    #    Five dispatch mechanisms are invisible to a name search, and
    #    each one makes a name search over-report: a decorator
    #    registry, the catalogue's string dispatch, the driver's
    #    generic resolve, a module-local table, and a local call. Each
    #    is excluded explicitly rather than by a heuristic, so that the
    #    arm does not report reachable code as unreachable.
    #
    #    A reference from another module is found by a text search of
    #    that module's source, comments and docstrings included, so a
    #    mention there counts as a reference.
    pkg = ROOT / "depverdict"
    files = [q for q in pkg.rglob("*.py") if "__pycache__" not in q.parts]
    text = {q: q.read_text() for q in files}
    cat = text.get(pkg / "orchestrate" / "catalogue.py", "")
    tests_text = "\n".join(
        q.read_text() for q in (ROOT / "tests").glob("*.py")
        if "__pycache__" not in q.parts)

    #: Public functions whose only reference outside their own module is
    #: in tests/, with the file that holds it. Nothing a user runs
    #: reaches them. The set is declared so that the arm below compares
    #: it with what it finds, in both directions.
    REACHED_ONLY_FROM_TESTS = {
        "depverdict/diagnose/flag_evidence.py::assess_additions":
            "tests/test_flag_evidence.py",
        "depverdict/diagnose/omit_site.py::require_unoccupied":
            "tests/test_omit_site.py",
        "depverdict/diagnose/valreport_rows.py::attribute_lines":
            "tests/test_valreport_rows.py",
        "depverdict/diagnose/valreport_rows.py::triage_waters":
            "tests/test_valreport_rows.py",
        "depverdict/geometry/link.py::peptide_groups":
            "tests/test_link_angles.py",
        "depverdict/orchestrate/policy.py::declared_branch_ids":
            "tests/test_orchestrate_composition.py and "
            "tests/test_orchestrate_policy.py",
        "depverdict/orchestrate/policy.py::verify_justifications":
            "tests/test_orchestrate_policy.py",
    }

    #: Names a module uses in code: a Name, an attribute, or a string
    #: constant, which is how a module-local dispatch table names a
    #: handler. A docstring that mentions a name is not a reference,
    #: because a string constant counts only when it equals the name.
    def _refs(src: str) -> set:
        try:
            parsed = ast.parse(src)
        except SyntaxError:
            return set()
        out = set()
        for n in ast.walk(parsed):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute):
                out.add(n.attr)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                out.add(n.value)
        return out

    own_refs = {q: _refs(t) for q, t in text.items()}
    unreached, from_tests = [], []
    examined = 0
    for q, t in text.items():
        if q.name in ("__init__.py", "__main__.py"):
            continue
        try:
            tree = ast.parse(t)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = node.name
            if name.startswith("_"):
                continue
            decs = []
            for d in node.decorator_list:
                fn = d.func if isinstance(d, ast.Call) else d
                decs.append(getattr(fn, "id", "")
                            or getattr(fn, "attr", ""))
            if any(x in ("check", "tool", "mcp") for x in decs):
                continue            # registered by decorator
            if name in cat:
                continue            # dispatched by string from the catalogue
            examined += 1
            elsewhere = any(name in u for r, u in text.items() if r != q)
            # Within its own module a function counts as referenced
            # only by code. A module-local dispatch table is the
            # mechanism this exemption exists for, and a table entry is
            # a Name or a string constant, so the parsed module answers
            # the question without reading comments. A docstring that
            # names the function does not exempt it.
            own = name in own_refs[q]
            if elsewhere or own:
                continue
            # A test is not a caller. Nothing a user runs passes through
            # a test, so a reference from tests/ is recorded here rather
            # than treated as reach. Seven public functions are in that
            # state. Each is declared with the file that holds its only
            # reference, so a new one is reported, and so is a
            # declaration left in place after a caller appears.
            if name in tests_text:
                from_tests.append(f"{q.relative_to(ROOT).as_posix()}::{name}")
                continue
            unreached.append(f"{q.relative_to(ROOT).as_posix()}::{name}")

    check("no public function is reached by nothing at all",
          not unreached,
          f"built and unreachable: {sorted(unreached)[:8]}")
    new_from_tests = sorted(set(from_tests) - set(REACHED_ONLY_FROM_TESTS))
    check("no public function is newly reachable only from a test",
          not new_from_tests,
          f"referenced only from tests/, so nothing a user runs reaches "
          f"them: {new_from_tests}")
    gone_from_tests = sorted(set(REACHED_ONLY_FROM_TESTS) - set(from_tests))
    check("every test-only declaration is still test-only",
          not gone_from_tests,
          f"declared as reachable only from a test and no longer in that "
          f"state, so the declaration is stale: {gone_from_tests}")
    check("the whole-package arm examined something",
          examined > 50,
          f"only {examined} function(s) examined, so this arm compared "
          f"almost nothing and establishes almost nothing")
    print(f"         ({examined} public function(s) examined)")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a reachable capability "
          "is CORRECT, nor that a user would find it. It establishes "
          "that the code exists, that something outside its own module "
          "refers to it, that the loop can select it, and that the "
          "coverage scan mutates it.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
