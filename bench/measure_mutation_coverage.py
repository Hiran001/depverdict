#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which checks does the test suite constrain?

Each registered check is disabled in turn, by making its body `return []`,
and every control suite is run against the result. A check with no control
that fails when it is disabled is not tested, however many tests run beside
it.

SURVIVED means every suite passed with the check disabled, so nothing in the
suite depends on it. KILLED means at least one control failed.

Every mutation is applied to a temporary copy of the tree. The project tree
is written to only for the records named below.

Usage:
  ./.venv/bin/python -I bench/measure_mutation_coverage.py [--only PATTERN]
                                                           [--jobs N]
  ... --baseline-only     run every suite unmutated and stop
  ... --check-current     compare the recorded input set with the tree

Writes bench/mutation_coverage.json and, beside it, the input map
bench/mutation_coverage_inputs.json. A run narrowed with --only writes its
record to bench/mutation_coverage_partial_<PATTERN>.json instead, and the
same input map.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
# The interpreter running this scan, rather than a path to one. Every
# sandbox then runs under the interpreter taking the measurement, and the
# scan works on a checkout that has no .venv directory.
PY = sys.executable

# The suites a mutation must get past: tests/test_suite.py, then every
# tests/test_*.py file not named in EXCLUDE. A repository-wide pytest run is
# not one of them, because it collects the same deposition cases as
# test_suite.py and trebles the runtime; the per-check control files are
# where the constraint lives.
#
# test_suite.py is in EXCLUDE only so that the glob does not list it twice.
# The other files are left out of the suite set for these reasons:
#
#   test_water_sensitivity.py takes a refined model and maps as arguments
#     and prints usage without them (see scripts/verify.sh). Run bare it
#     fails on every mutation, including checks it does not exercise.
#   test_mutation_coverage_record.py and test_mutation_exit_contract.py
#     read this script's own record. Inside a sandbox that is the record of
#     the previous scan, which a re-run is replacing, so they would fail at
#     baseline and void the measurement.
#   test_standalone_controls.py runs every other control file in a
#     subprocess. Including it would run the whole suite set a second time
#     inside every mutation, and would credit one suite with a kill made by
#     another.
#   test_documented_figures.py compares documents against a saved benchmark
#     artefact. Replacing a check's body changes neither, so it can kill no
#     mutation, and including it would let a document edit void a scan of
#     the check registry.
#   test_suites_can_fail.py reads the source of other suites and runs four
#     of them with a planted failure. Its verdicts do not depend on any
#     check's body, and running other suites inside every mutation would
#     credit it with their outcomes.
EXCLUDE = {"test_suite.py", "test_water_sensitivity.py",
           "test_mutation_coverage_record.py",
           "test_standalone_controls.py",
           "test_documented_figures.py",
           "test_mutation_exit_contract.py",
           "test_suites_can_fail.py"}
SUITES = ["tests/test_suite.py"] + sorted(
    # POSIX separators on every platform. `str()` on a relative path gives
    # `tests\test_x.py` on Windows and `tests/test_x.py` elsewhere, and the
    # record is a cross-platform artefact that carries one spelling.
    p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py")
    if p.name not in EXCLUDE)


def suite_digest(path) -> str:
    """A suite's content hash, independent of how it was checked out.

    Line endings are normalised to LF before hashing. Git on Windows checks
    out text files with CRLF by default, and the record is a cross-platform
    artefact, so a suite has to hash to the same value wherever it is read.
    On a platform that already uses LF the normalisation changes nothing.
    """
    raw = pathlib.Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()[:16]


# The files a suite reads from the project root. Every top-level regular
# file is copied into a sandbox rather than a chosen list: the controls read
# several of them, README.md and AGENT_BRIEF.md among them, and a sandbox
# without one would make a suite fail for a reason unrelated to the
# mutation.
def root_files() -> list:
    return [q for q in ROOT.iterdir()
            if q.is_file() and not q.name.startswith(".")]


def _check_modules():
    """The check modules, found by discovery rather than taken from a list.

    Every module under `depverdict/checks/` is returned except `__init__`,
    `registry` and names beginning with an underscore, so a check module
    added to the package is scanned without being listed here. The result
    is sorted so that the scan's record is stable across runs.
    """
    d = ROOT / "depverdict" / "checks"
    skip = {"__init__", "registry"}
    return sorted(q.stem for q in d.glob("*.py")
                  if q.stem not in skip and not q.stem.startswith("_"))


#: The files the scan mutates. They have to cover the registry, or the
#: figure is a total over a subset, so main() compares the checks found in
#: them against the live registry and refuses to scan when the two disagree.
#:
#: A family name is the module stem under `depverdict/checks/`, and it need
#: not match the check's own prefix: `density_support.py` holds the
#: `density.*` family.
FAMILY_FILES = _check_modules()

# Reference data under bench/ that is large enough for copying it once per
# check to dominate the scan: 1.7 GB per sandbox against 5 MB of code. The
# bench directory itself is still created, because two suites write their
# record into it and a link would send those writes into the project tree.
# Omitting something a suite needs is caught by the baseline, which runs the
# same sandbox unmutated.
BULK = ("cohort_files", "downloads", "redo", "reports")

# cohort_files is the exception: the refinement fixture names entries in it
# through root-relative paths, so a sandbox without it makes both end-to-end
# suites report NOT RUN, which the baseline then reads as a failure. It is
# linked rather than copied, at 843 MB and 30 sandboxes. The two suites that
# read it assert their inputs are byte-identical afterwards, so a write
# through the link would be caught rather than silently landing in the
# project tree.
LINK = ("cohort_files",)


def live_registry() -> set:
    """Every check name the package registers at import time.

    discover() reads decorators out of the family files with a regular
    expression, so a check written in a shape the expression does not
    match, or held in a file it does not read, would be absent from the
    scan. The registry is the independent source that main() compares
    against: it is what the runner iterates, so a name in it is a check a
    user's run executes.
    """
    sys.path.insert(0, str(ROOT))
    import depverdict.run  # noqa: F401  importing registers every family
    from depverdict.checks.registry import _REGISTRY
    return {n for n, _, _ in _REGISTRY}


def discover() -> list[tuple[str, str]]:
    """(check name, family file) for every registered check, from the source."""
    out = []
    for fam in FAMILY_FILES:
        p = ROOT / "depverdict" / "checks" / f"{fam}.py"
        if not p.exists():
            continue
        for m in re.finditer(r'@check\(\s*"([a-z_]+\.[a-z_]+)"', p.read_text()):
            out.append((m.group(1), fam))
    return out


def mutate(src: str, name: str) -> str:
    """Make the named check's body `return []`, leaving everything else."""
    # The decorator may carry a tuple argument, so its own parentheses
    # nest: @check("x.y", requires=("cif",)). The pattern therefore runs to
    # the last ")" on the decorator line rather than to the first.
    m = re.search(r'@check\(\s*"' + re.escape(name) + r'"(?:[^\n]*)\)\s*\n'
                  r'(def\s+\w+\s*\([^)]*\)[^:]*:[ \t]*\n)', src)
    if not m:
        raise LookupError(f"could not locate {name}")
    insert_at = m.end(1)
    return src[:insert_at] + "    return []  # MUTATED\n" + src[insert_at:]


# The exit convention of this project's controls, applied in classify_exit()
# so that a control can test it: 0 passed, 2 could not run, 3 needs a cohort
# that is absent, anything else failed.
CANNOT_RUN = (2, 3)

#: The could-not-run codes of pytest, whose convention differs from this
#: project's: `5` is "no tests collected" and `4` a usage error. Both mean
#: the suite did not run, so neither is read as a kill.
PYTEST_CANNOT_RUN = (2, 3, 4, 5)


def executes_bare(src: str) -> bool:
    """Does running this file as a script execute anything?

    A standalone control ends in an `if __name__ == "__main__"` block that
    calls its `main`, so `python -I <file>` runs its assertions. A file
    holding only pytest test functions has no such block: run as a script
    it imports, defines them, and exits 0 without executing an assertion.
    That exit is indistinguishable from a suite that ran and caught
    nothing, so suite_invocation() hands such a file to pytest instead.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        guard = ast.dump(node.test)
        if "__name__" not in guard or "__main__" not in guard:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                return True
    return False


def _top_level(tree) -> dict:
    """Each module-level name and the statement that binds it."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target])
            for t in targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        out[x.id] = node
    return out


def tests_script_mode_misses(src: str) -> list:
    """Top-level pytest functions that running the file as a script skips.

    Script mode starts at the `if __name__ == "__main__"` block. Every
    module-level name that block reaches is followed, through function
    bodies, collections and a string equal to a module-level name. A block
    that reaches `globals()`, `vars()` or `pytest.main` runs every test
    function, so nothing is missed. A test function counts as run when its
    name is reached, or when it calls at least one public module-level
    function and every public one it calls is reached: it is then a
    wrapper around checks the script runs. A wrapper's calls to
    underscored helpers, which decide whether to skip, are not required to
    be reached.

    The reading is static. A test function reached only by a mechanism
    not listed here is reported as missed, and the scan then runs the file
    under pytest as well, which costs time and loses no kill.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    defs = _top_level(tree)
    tests = [k for k, v in defs.items() if k.startswith("test_")
             and isinstance(v, (ast.FunctionDef, ast.AsyncFunctionDef))]
    blocks = [n for n in tree.body if isinstance(n, ast.If)
              and "__name__" in ast.dump(n.test)
              and "__main__" in ast.dump(n.test)]
    if not tests or not blocks:
        return []
    seen, todo = set(), list(blocks)
    while todo:
        node = todo.pop()
        for x in ast.walk(node):
            if isinstance(x, ast.Name) and x.id in ("globals", "vars"):
                return []
            if (isinstance(x, ast.Attribute) and x.attr == "main"
                    and isinstance(x.value, ast.Name)
                    and x.value.id == "pytest"):
                return []
            name = (x.id if isinstance(x, ast.Name)
                    else x.value if isinstance(x, ast.Constant)
                    and isinstance(x.value, str) else None)
            if name in defs and name not in seen:
                seen.add(name)
                todo.append(defs[name])
    missed = []
    for t in tests:
        if t in seen:
            continue
        called = {c.func.id for c in ast.walk(defs[t])
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                  and c.func.id in defs and not c.func.id.startswith("_")}
        if called and called <= seen:
            continue
        missed.append(t)
    return missed


def invocation_of_source(src: str) -> str:
    """`script`, `pytest` or `both`, decided by a file's own shape.

    A file that executes nothing as a script is handed to pytest. A file
    whose script mode runs every one of its pytest functions, directly or
    through the checks they wrap, is run as a script. A file whose script
    mode skips some of them is run both ways, so that an assertion only
    pytest reaches can still detect a mutation.
    """
    if not executes_bare(src):
        return "pytest"
    return "both" if tests_script_mode_misses(src) else "script"


def suite_invocation(rel: str) -> str:
    """`script`, `pytest` or `both` for one suite, read from the tree.

    Read once, before any sandbox is built, so every mutation is measured
    under the same decision and the artefact can record it.
    """
    try:
        src = (ROOT / rel).read_text(encoding="utf-8")
    except OSError:
        return "script"
    return invocation_of_source(src)

#: How each suite is invoked, decided by its shape rather than by its name.
#: Built once from the tree, so that one decision covers the baseline and
#: every mutation and the record states which was used for each suite.
INVOCATION = {rel: suite_invocation(rel) for rel in SUITES}


def classify_exit(code: int, cannot_run: tuple = CANNOT_RUN) -> str:
    """What a suite's exit status says about the mutation it was run on.

    A suite that did not run did not kill anything, and both of this
    project's could-not-run codes are non-zero. Whether a suite can run
    depends on whether its fixture is present in the sandbox, so reading
    any non-zero exit as a kill would make the recorded coverage a property
    of the environment rather than of the suite.

    `cannot_run` is the invocation's own set of such codes, because pytest
    does not use this project's convention and signals an uncollected file
    with 5.
    """
    if code == 0:
        return "passed"
    if code in cannot_run:
        return "could_not_run"
    return "killed"


def combine_verdicts(*verdicts) -> str:
    """One verdict for a suite run under more than one invocation.

    A kill by any run is a kill, because the suite is killed when any of
    its assertions fails. A timeout comes next, because a run that did not
    finish reported nothing. The suite could not run only when no run
    could; a suite that ran in some form and was not killed passed.
    """
    if "killed" in verdicts:
        return "killed"
    if "timeout" in verdicts:
        return "timeout"
    if verdicts and all(v == "could_not_run" for v in verdicts):
        return "could_not_run"
    return "passed"


#: Directories the sandbox is built from. A change to any of them while
#: the scan runs means later checks were measured against different code
#: from earlier ones.
INPUT_DIRS = ("depverdict", "tests", "scripts", "bench", "refs")


#: The scan's own outputs, which sit under `bench/` and so inside
#: `INPUT_DIRS`. They are excluded from the fingerprint, because a record
#: that belongs to its own input set changes that set when it is written
#: and could never be current.
OWN_OUTPUTS = ("bench/mutation_coverage.json",
               "bench/mutation_coverage_inputs.json",
               "bench/mutation_coverage.json.partial",
               "bench/mutation_coverage_inputs.json.partial")


#: How the members of the input set were chosen. Written into the input
#: map, because two maps taken by different rules cannot agree and the
#: reader has to be able to say so rather than report a moved tree.
MEMBERS_GIT = ("the files git tracks, or would track, under the input "
               "directories (git ls-files --cached --others "
               "--exclude-standard)")
MEMBERS_WALK = ("every file under the input directories, because the tree "
                "is not a git work tree and a tracked file cannot be told "
                "from an ignored one")


def _git(root, *args):
    """stdout of `git -C root ...` as bytes, or None where it cannot run."""
    try:
        r = subprocess.run(["git", "-C", str(root), *args],
                           capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _is_git_work_tree(root) -> bool:
    """`root` is the top of a git work tree, not a directory inside one."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None:
        return False
    try:
        return (pathlib.Path(top.decode("utf-8", "replace").strip()).resolve()
                == pathlib.Path(root).resolve())
    except OSError:
        return False


def _is_input(rel: str) -> bool:
    return ("__pycache__" not in rel.split("/")
            and not rel.endswith((".pyc", ".pyo"))
            and rel not in OWN_OUTPUTS)


def input_members(root=None) -> tuple:
    """(relative POSIX paths of the input set, how they were chosen).

    In a git work tree the members are the files git tracks or would track
    under INPUT_DIRS: ignored files are left out, because they differ from
    one machine to the next (the bulk reference data, generated fixtures,
    local fixture paths) and a digest over them could never be current on
    another clone. Elsewhere every file under INPUT_DIRS is a member.
    Bytecode and the scan's own outputs are never members.
    """
    root = pathlib.Path(ROOT if root is None else root)
    if _is_git_work_tree(root):
        raw = _git(root, "ls-files", "-z", "--cached", "--others",
                   "--exclude-standard", "--", *INPUT_DIRS)
        if raw is not None:
            names = sorted({n for n in raw.decode("utf-8", "replace")
                            .split("\0") if n})
            return ([n for n in names
                     if _is_input(n) and (root / n).is_file()], MEMBERS_GIT)
    out = []
    for d in INPUT_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for q in sorted(base.rglob("*")):
            if q.is_file():
                rel = q.relative_to(root).as_posix()
                if _is_input(rel):
                    out.append(rel)
    return out, MEMBERS_WALK


def outside_the_digest(root=None):
    """The ignored files under INPUT_DIRS, which a suite may read.

    They are not members of the input set, so a change to one does not
    move the digest. They are named here, so the record says which inputs
    the digest does not cover. None where the members were taken by
    walking, because then every file is a member.
    """
    root = pathlib.Path(ROOT if root is None else root)
    if not _is_git_work_tree(root):
        return None
    raw = _git(root, "ls-files", "-z", "--others", "--ignored",
               "--exclude-standard", "--", *INPUT_DIRS)
    if raw is None:
        return None
    names = sorted(n for n in raw.decode("utf-8", "replace").split("\0")
                   if n and _is_input(n))
    from collections import Counter
    by_dir = Counter("/".join(n.split("/")[:2]) for n in names)
    bulk = tuple(f"bench/{b}/" for b in BULK)
    return {"n": len(names), "by_directory": dict(sorted(by_dir.items())),
            "outside_the_bulk_directories":
                [n for n in names if not n.startswith(bulk)]}


def input_set(root=None) -> tuple:
    """(a digest per member of the input set, how the members were chosen)."""
    root = pathlib.Path(ROOT if root is None else root)
    members, how = input_members(root)
    out = {}
    for rel in members:
        try:
            out[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()[:16]
        except OSError:
            out[rel] = "UNREADABLE"
    return out, how


def input_fingerprint(root=None) -> dict:
    """A digest per member of the input set, taken from the live tree.

    `run_one` copies the live tree once per check, so an edit made while a
    scan runs reaches every check after it and none before, and the
    per-suite digests, taken at the end, describe the final content only.
    The fingerprint is therefore taken at the start and again at the end,
    and any difference names the files that moved. A scan whose inputs
    moved did not measure one tree and is reported as NOT A PASS. The
    members are those `input_members` returns.
    """
    return input_set(root)[0]


def fingerprint_delta(before: dict, after: dict) -> dict:
    """What moved, by kind, so the record says which files and how."""
    b, a = set(before), set(after)
    return {"added": sorted(a - b),
            "removed": sorted(b - a),
            "changed": sorted(k for k in (a & b) if before[k] != after[k])}


def fingerprint_digest(fp: dict) -> str:
    """One digest over the whole input map, canonically serialised.

    Sorted keys, so two runs over one tree agree whatever order the walk
    returned, and a record can name the map it was measured against.
    """
    canon = json.dumps(fp, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


#: Where the input map is written. It is a sibling file rather than a field
#: of the record, because the map is about five times the size of the record
#: and the record is what a reader opens.
INPUTS_NAME = "mutation_coverage_inputs.json"


def write_input_map(fp: dict, beside: pathlib.Path, how: str = None,
                    outside=None) -> tuple[str, str]:
    """Write the map beside the record and return (filename, digest).

    The map is written through a temporary sibling and renamed, as the
    record is, so that a reader never finds a file that exists and does not
    parse. `--check-current` reads it to name the files that have moved.
    """
    path = beside.with_name(INPUTS_NAME)
    digest = fingerprint_digest(fp)
    payload = {
        "generator": "bench/measure_mutation_coverage.py",
        "what_this_is":
            "a digest per file of the set the coverage scan ran over, so a "
            "later run can say WHICH files moved rather than only that the "
            "count changed. A scan is invalidated by a change to its input "
            "set and not only by a change to its own code.",
        "dirs": list(INPUT_DIRS),
        "members": how or MEMBERS_WALK,
        "outside_the_digest": outside,
        "n_files": len(fp),
        "digest": digest,
        "files": fp,
    }
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)
    return path.name, digest



def _run_suite(suite: str, d) -> tuple:
    """Run one suite in one sandbox. Returns (verdict, detail).

    A timeout has its own verdict and is not a kill. `subprocess.run`
    raises on timeout and the exception carries no exit status, and a suite
    that ran out of time did not finish, so it detected nothing. The suites
    most exposed are the slowest ones, such as those that run REFMAC end to
    end, which compete for CPU when `--jobs` is high.
    """
    # The sandbox has to be the root that `import depverdict` resolves to,
    # and `-I` prevents that: it implies `-P`, so neither the working
    # directory nor a script's own directory reaches `sys.path`. With the
    # package installed editable, the editable finder would then resolve
    # the import to the project's real tree, the mutated copy would never
    # be imported, and a passing suite would read as a survivor.
    #
    # `-E -s` keeps the isolation that matters here, ignoring the
    # environment and the user site directory, while allowing the
    # sandbox to be placed first. Running without `-I` is safe because the
    # sandbox is a copy of this project's own tree and nothing else.
    #
    # PYTHONPATH is exported as well, because a suite that drives the
    # package in a subprocess gives that child a fresh interpreter whose
    # `sys.path` this process cannot reach any other way.
    env = dict(os.environ)
    env["PYTHONPATH"] = (str(d) + os.pathsep + env["PYTHONPATH"]
                         if env.get("PYTHONPATH") else str(d))
    # A file with no __main__ block runs nothing as a script, so it is
    # handed to pytest, which executes its assertions. `-x` is passed
    # because a mutation only has to be caught once.
    by_pytest = [PY, "-E", "-s", "-m", "pytest", suite, "-q", "-x",
                 "-p", "no:cacheprovider"]
    # `runpy` under an explicit path insertion rather than `PY suite`,
    # because a script's own directory is what `-P` suppresses and
    # `run_name="__main__"` is what makes its guarded block execute.
    as_script = [PY, "-E", "-s", "-c",
                 "import sys, runpy; sys.path.insert(0, '.'); "
                 f"runpy.run_path({suite!r}, run_name='__main__')"]
    how = INVOCATION.get(suite, "script")
    if how == "pytest":
        return _invoke(by_pytest, d, env, PYTEST_CANNOT_RUN)
    first = _invoke(as_script, d, env, CANNOT_RUN)
    if how != "both" or first[0] == "killed":
        return first
    # The script skips some of the file's pytest functions, so pytest
    # runs the file as well, and a kill by either run counts.
    second = _invoke(by_pytest, d, env, PYTEST_CANNOT_RUN)
    return (combine_verdicts(first[0], second[0]),
            f"script {first[1]}; pytest {second[1]}")


def run_in_own_session(argv, *, timeout, cwd=None, env=None):
    """`subprocess.run(argv, capture_output=True, text=True, timeout=...)`
    with the child started in a session of its own, and every process in
    that session's process group killed at the time limit or on any
    exception while waiting.

    `subprocess.run` kills the process it started and nothing else. A
    suite that runs REFMAC starts it as a child of the suite's
    interpreter, so killing the interpreter alone leaves REFMAC running,
    reparented, with nothing waiting for it; one that hangs keeps a core
    busy indefinitely. The package starts every CCP4 and Phenix program
    in its caller's process group (`depverdict.process_tree`), so the
    group is the suite and everything it started. Standard input is
    /dev/null: a process in a session of its own has no terminal to read.
    """
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, cwd=cwd, env=env,
                          start_new_session=True) as p:
        try:
            out, err = p.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
            raise
        return subprocess.CompletedProcess(p.args, p.poll(), out, err)


def _invoke(argv, d, env, cannot) -> tuple:
    """(verdict, detail) for one invocation of one suite. At
    `SUITE_TIMEOUT` the suite and every process it started are killed
    (`run_in_own_session`)."""
    try:
        r = run_in_own_session(argv, cwd=d, timeout=SUITE_TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return ("timeout", f"no result in {SUITE_TIMEOUT}s")
    return (classify_exit(r.returncode, cannot), f"exit {r.returncode}")


def importing_root(suite: str, d) -> tuple:
    """Does an interpreter started in sandbox `d` import the sandbox copy?

    The measurement rests on the answer. A suite that never imported the
    mutated copy passes for the same reason as a suite with no dependency
    on the check, so a false survivor could not be told from a real one.
    Returns (True, path) when `depverdict` resolves inside `d`, and (False,
    reason) when it resolves elsewhere or the probe does not complete.
    run_one() asks once per sandbox and records NOT MEASURED on False.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = (str(d) + os.pathsep + env["PYTHONPATH"]
                         if env.get("PYTHONPATH") else str(d))
    probe = ("import sys; sys.path.insert(0, '.'); import depverdict; "
             "print(depverdict.__file__)")
    try:
        r = subprocess.run([PY, "-E", "-s", "-c", probe], cwd=d,
                           capture_output=True, text=True, timeout=120,
                           env=env)
    except subprocess.TimeoutExpired:
        return (False, "the import probe did not finish")
    got = (r.stdout or "").strip().splitlines()
    if r.returncode != 0 or not got:
        return (False, f"the import probe exited {r.returncode}: "
                       f"{(r.stderr or '').strip()[:160]}")
    where = got[-1]
    return (str(d) in where, where)


#: Seconds a single suite may take inside a sandbox.
SUITE_TIMEOUT = 600

def run_one(name: str, fam: str, tmp: pathlib.Path,
            mutate_it: bool = True) -> dict:
    d = tmp / name.replace(".", "_")
    # No bytecode is copied into the sandbox. Python invalidates a cached
    # .pyc on the (mtime, size) of its source, so a copied __pycache__
    # whose recorded size and mtime matched an edited file would shadow the
    # edit, and the sandbox would run the original code while its source
    # carried the mutation. The `return []` mutation changes the file size,
    # but the baseline copy needs the exclusion as well, because bytecode
    # in the working tree can be stale against its own source.
    _no_pyc = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    shutil.copytree(ROOT / "depverdict", d / "depverdict", ignore=_no_pyc)
    shutil.copytree(ROOT / "tests", d / "tests", ignore=_no_pyc)
    # `refs` carries the tracked reference documents a control quotes
    # against. A control that cannot find its reference fails rather than
    # passing, so a sandbox without the directory would read as a mutation
    # being caught. It is read-only here: no mutation touches it.
    for extra in ("scripts", "bench", "refs"):
        if (ROOT / extra).exists():
            # One `ignore` carries both exclusions: the bulk reference
            # data and bytecode.
            shutil.copytree(
                ROOT / extra, d / extra,
                ignore=shutil.ignore_patterns(
                    *BULK, "__pycache__", "*.pyc", "*.pyo"))
    # The loop variable is not called `name`: that is this function's
    # check-name parameter, which mutate() is given below.
    for linked in LINK:
        src = ROOT / "bench" / linked
        if src.exists():
            (d / "bench" / linked).symlink_to(
                src, target_is_directory=True)
    for q in root_files():
        shutil.copy2(q, d / q.name)

    if mutate_it:
        target = d / "depverdict" / "checks" / f"{fam}.py"
        try:
            target.write_text(mutate(target.read_text(), name))
        except LookupError as e:
            return {"check": name, "status": "NOT MUTATED", "detail": str(e)}

    # The import root is established before the sandbox is used as
    # evidence. One probe serves the whole sandbox, because every suite in
    # it runs under the same interpreter flags and the same PYTHONPATH, so
    # the answer cannot differ between them. If the probe resolves the
    # package to the real tree, the mutation is not in the code under test
    # and every suite would pass, so nothing is run and the check is
    # recorded as NOT MEASURED.
    rooted, where = importing_root(SUITES[0] if SUITES else "", d)
    if not rooted:
        shutil.rmtree(d, ignore_errors=True)
        return {"check": name, "status": "NOT MEASURED",
                "killed_by": [],
                "why_not_measured":
                    f"the sandbox is not the importing root: a probe in it "
                    f"resolved depverdict to {where!r}, outside {str(d)!r}. "
                    f"Every suite would run against the UNMUTATED tree, so "
                    f"a pass would carry no information and SURVIVED would "
                    f"be false. Nothing was run.",
                "kills_that_did_not_reproduce": [],
                "suites_that_timed_out": [],
                "suites_that_could_not_run": []}

    # A suite that did not run did not kill anything. Under this project's
    # convention exit 2 means a control could not run and exit 3 means the
    # cohort it needs is absent, and both are non-zero. They are recorded
    # apart from kills, so that the figure depends on what a suite covers
    # and not on which fixtures are present in the sandbox.
    killed_by, could_not_run, timed_out = [], [], []
    for suite in SUITES:
        if not (d / suite).exists():
            continue
        verdict, detail = _run_suite(suite, d)
        if verdict == "timeout":
            timed_out.append(f"{suite} ({detail})")
        elif verdict == "could_not_run":
            could_not_run.append(f"{suite} ({detail})")
        elif verdict == "killed":
            killed_by.append(suite)

    # A kill has to reproduce on the same mutated sandbox before it counts.
    #
    # The checks in main() detect a suite that kills every check and a
    # suite that degrades during the run. Neither detects a suite that
    # fails intermittently on one mutation and passes everywhere else, and
    # such a kill would inflate the figure, because it reads as coverage.
    # Each kill is therefore re-run once here, while the sandbox still
    # exists, and one that does not repeat is discarded and reported. The
    # cost falls only on the (check, suite) pairs that killed.
    reproduced, not_reproduced = [], []
    for suite in killed_by:
        verdict2, detail2 = _run_suite(suite, d)
        if verdict2 == "killed":
            reproduced.append(suite)
        else:
            not_reproduced.append({"suite": suite, "on_rerun": verdict2,
                                   "detail": detail2})
    killed_by = reproduced

    shutil.rmtree(d, ignore_errors=True)
    return {"check": name, "status": "KILLED" if killed_by else "SURVIVED",
            "killed_by": killed_by,
            "kills_that_did_not_reproduce": not_reproduced,
            "suites_that_timed_out": timed_out,
            "suites_that_could_not_run": could_not_run,
            "import_root": where}


def _check_current() -> int:
    """Is the stored input fingerprint still what the tree gives?

    Returns 0 when the input set is unchanged, 1 when it has moved or when
    the record and its input map carry different digests, and 2 with NOT A
    PASS when the question cannot be decided: the record is absent, the
    map it names is absent, or the record carries no fingerprint. In those
    three states nothing was compared, so nothing is established.
    """
    rec_path = ROOT / "bench" / "mutation_coverage.json"
    if not rec_path.is_file():
        print(f"NOT A PASS: {rec_path} does not exist, so there is no "
              f"fingerprint to compare and nothing was established.")
        return 2
    rec = json.loads(rec_path.read_text())
    name = rec.get("input_fingerprint_artefact")
    stored = rec.get("input_fingerprint_sha256_16")
    if not name or not stored:
        print("NOT A PASS: the coverage record carries no input fingerprint, "
              "so it predates this mechanism and its input set cannot be "
              "checked. Re-run the scan to record one.")
        return 2
    side = ROOT / name
    if not side.is_file():
        print(f"NOT A PASS: the record names {name} and it does not exist, "
              f"so the pair is broken and nothing was compared.")
        return 2
    art = json.loads(side.read_text())
    if art.get("digest") != stored:
        print(f"MISMATCHED PAIR: the record quotes {stored} and "
              f"{name} carries {art.get('digest')}. One of them is from a "
              f"different run and neither can be trusted.")
        return 1

    now, how = input_set()
    then = art.get("members") or MEMBERS_WALK
    if then != how:
        print(f"THE INPUT SET WAS TAKEN BY ANOTHER RULE: the recorded map "
              f"holds {then}; this tree gives {how}. Two maps taken by "
              f"different rules cannot agree, so the record is not current "
              f"here. Re-run the scan.")
        return 1
    if fingerprint_digest(now) == stored:
        print(f"the input set is unchanged: {len(now)} file(s) under "
              f"{', '.join(INPUT_DIRS)}, digest {stored}")
        print("WHAT THIS DOES NOT ESTABLISH: that the recorded VERDICTS are "
              "right, only that they describe this tree's input set. The "
              "scan's own outputs are excluded from the set by name, so a "
              "change to them is invisible here and is meant to be.")
        return 0

    moved = fingerprint_delta(art.get("files") or {}, now)
    n = sum(len(v) for v in moved.values())
    print(f"THE INPUT SET HAS MOVED: {n} file(s) differ from the set the "
          f"recorded verdicts were measured over, so the coverage figure is "
          f"not current for this tree.")
    for kind, names in moved.items():
        for q in names[:20]:
            print(f"    {kind:<8} {q}")
        if len(names) > 20:
            print(f"    {kind:<8} ... and {len(names) - 20} more")
    print("Re-run without --check-current to refresh it.")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument(
        "--check-current", action="store_true",
        help="re-derive the input fingerprint WITHOUT running any mutation "
             "and exit 1 if it differs from the record, naming what moved. "
             "This is the record's reader: without it the stored fingerprint "
             "is a claim nothing checks.")
    ap.add_argument(
        "--baseline-only", action="store_true",
        help="run the baseline and STOP: build one sandbox, run every "
             "suite UNMUTATED, report which pass, and exit 0 only if "
             "all of them do. This is the cheap precondition of the "
             "expensive measurement: a suite that fails on an unmutated "
             "copy makes a full scan void. Chain them: "
             "`--baseline-only && <no flags>`.")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    if a.check_current:
        return _check_current()

    all_found = discover()
    live = live_registry()
    found = {n for n, _ in all_found}
    missed, extra = sorted(live - found), sorted(found - live)
    if missed or extra:
        print("THE SCAN DOES NOT COVER THE REGISTRY, so any figure from it "
              "would be a total over a subset:")
        for n in missed:
            print(f"    registered and not scanned: {n}")
        for n in extra:
            print(f"    scanned and not registered: {n}")
        print(f"\nregistry {len(live)}, discovered {len(found)}")
        print("NOT A PASS: nothing was mutated. Extend FAMILY_FILES or the "
              "decorator pattern until the two agree.")
        return 2
    print(f"registry and source scan agree: {len(live)} checks")

    checks = [c for c in all_found if a.only in c[0]]
    if not checks:
        print("no checks matched")
        print("NOT A PASS: nothing was mutated, so nothing was established.")
        return 2

    _by_pytest = sorted(k for k, v in INVOCATION.items() if v == "pytest")
    _both = sorted(k for k, v in INVOCATION.items() if v == "both")
    print(f"mutating {len(checks)} checks against {len(SUITES)} suites")
    print(f"invocation: {len(SUITES) - len(_by_pytest) - len(_both)} run "
          f"as a script, {len(_by_pytest)} handed to pytest because they "
          f"define no __main__ block and would otherwise execute nothing, "
          f"{len(_both)} run both ways because their script mode skips "
          f"some of their pytest functions")
    print(f"suites: {', '.join(SUITES)}\n")

    fp_before, fp_how = input_set()
    print(f"input set: {len(fp_before)} file(s) under "
          f"{', '.join(INPUT_DIRS)}, digested before the scan; members: "
          f"{fp_how}\n")

    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)

        # The baseline, without which the measurement is void. A suite that
        # fails in the sandbox for its own reasons fails for every mutation
        # too, and every check would then read as KILLED, including checks
        # that suite does not exercise.
        base = run_one("__baseline__", "", tmp, mutate_it=False)
        # A suite that could not run at baseline cannot run for any mutation
        # either. It constrains nothing, and it is named so that it is not
        # counted among the suites the result rests on.
        if base.get("suites_that_could_not_run"):
            print("THESE SUITES COULD NOT RUN on an unmutated copy, so no "
                  "mutation can be killed by them and they constrain "
                  "nothing in this scan:")
            for n in base["suites_that_could_not_run"]:
                print(f"    {n}")
            print()
        if base["status"] == "KILLED":
            names = [pathlib.Path(x).name for x in base["killed_by"]]
            print("BASELINE FAILED: these suites do not pass on an UNMUTATED "
                  "copy, so no mutation result from them is meaningful:")
            for n in names:
                print(f"    {n}")
            print("\nNOT A PASS: the measurement is void. Fix the sandbox or "
                  "exclude these suites explicitly and say so.")
            return 2
        print("baseline: all suites pass on an unmutated copy\n")
        if a.baseline_only:
            # The precondition held. Nothing is mutated and no coverage
            # figure is produced: the result says that a full scan of this
            # tree would not be void for this reason, and it says nothing
            # about coverage.
            n_cnr = len(base.get("suites_that_could_not_run") or ())
            print(f"BASELINE ONLY: {len(SUITES) - n_cnr} of {len(SUITES)} "
                  f"suite(s) pass unmutated"
                  + (f", {n_cnr} could not run and would constrain "
                     f"nothing" if n_cnr else ""))
            print("No mutation was run, so NO COVERAGE FIGURE is "
                  "established here. This establishes only that a full "
                  "scan would not be void for this reason.")
            return 0
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            results = list(ex.map(lambda c: run_one(c[0], c[1], tmp), checks))

    # The baseline again, at the end. A suite that passes on an unmutated
    # copy at the start and fails at the end fails for a reason unrelated to
    # any mutation, so the kills it claimed in between are discarded.
    with tempfile.TemporaryDirectory() as t2:
        end = run_one("__baseline_end__", "", pathlib.Path(t2),
                      mutate_it=False)
    end_bad = set(pathlib.Path(x).as_posix()
                  for x in (end.get("killed_by") or []))
    start_bad = set(pathlib.Path(x).as_posix()
                    for x in (base.get("killed_by") or []))
    became_unreliable = sorted(end_bad - start_bad)
    discarded = {}
    for r in results:
        lost = [k for k in r.get("killed_by", [])
                if pathlib.Path(k).as_posix() in became_unreliable]
        if lost:
            kept = [k for k in r.get("killed_by", []) if k not in lost]
            discarded[r["check"]] = lost
            r["killed_by"] = kept
            r["status"] = "KILLED" if kept else "SURVIVED"
            r["kills_discarded_as_unreliable"] = lost

    # A suite that kills every check is the signature of a suite failing
    # for its own reasons. This is checked independently of the two
    # baselines, because such a suite can pass both.
    from collections import Counter as _Counter
    _killers = _Counter()
    for r in results:
        for k in r.get("killed_by", []):
            _killers[pathlib.Path(k).name] += 1
    # This control needs several checks in scope. "This suite killed every
    # check in scope" indicates a suite failing for its own reasons,
    # because no one control legitimately constrains every check of a
    # registry whose families do not overlap. With a single check in scope,
    # as under `--only entity.reference_sequence`, the condition is also
    # met by the suite that correctly constrains that check, so the control
    # cannot discriminate and would withhold a sound result.
    #
    # Below KILLS_EVERYTHING_MIN_SCOPE checks the control reports NO
    # VERDICT, a different statement from finding nothing. A run narrowed
    # with `--only` is also labelled a PARTIAL RUN when it is written.
    KILLS_EVERYTHING_MIN_SCOPE = 3
    underpowered = len(results) < KILLS_EVERYTHING_MIN_SCOPE
    kills_everything = ([] if underpowered else
                        sorted(k for k, n in _killers.items()
                               if results and n == len(results)))
    kills_everything_verdict = (
        f"NO VERDICT: {len(results)} check(s) in scope, below the "
        f"{KILLS_EVERYTHING_MIN_SCOPE} this control needs. With one check "
        f"in scope a suite that correctly kills it satisfies the "
        f"condition, so nothing is established either way."
        if underpowered else
        f"decided over {len(results)} check(s) in scope")

    results.sort(key=lambda r: (r["status"] != "SURVIVED", r["check"]))
    survived = [r for r in results if r["status"] == "SURVIVED"]
    killed = [r for r in results if r["status"] == "KILLED"]
    broken = [r for r in results if r["status"] == "NOT MUTATED"]

    print(f"{'check':40} {'result':10} killed by")
    for r in results:
        by = ", ".join(pathlib.Path(s).name for s in r.get("killed_by", []))
        print(f"{r['check']:40} {r['status']:10} {by}")

    # A filtered run is not a measurement of the package, so it is written
    # to a path of its own and cannot replace the record of a full run.
    out_path = (HERE / "mutation_coverage.json" if not a.only
                else HERE / f"mutation_coverage_partial_{a.only.strip('.')}.json")

    # A hash per suite, because the suite list is not the suite content. A
    # control added inside an existing file changes what constrains a check
    # while leaving the list identical, so a gate comparing lists alone
    # could not tell that a recorded verdict is stale.
    suite_sha = {}
    for suite in SUITES:
        q = ROOT / suite
        if q.exists():
            suite_sha[suite] = suite_digest(q)

    # The input set again. Anything that moved while the scan ran means
    # earlier checks and later ones were measured against different code.
    fp_after = input_fingerprint()
    moved = fingerprint_delta(fp_before, fp_after)
    n_moved = sum(len(v) for v in moved.values())

    inputs_name, inputs_digest = write_input_map(
        fp_before, out_path, how=fp_how, outside=outside_the_digest())
    # Every discarded kill is in the record, so that a change in the figure
    # can be traced to the kills that were removed.
    not_reproduced = {r["check"]: r["kills_that_did_not_reproduce"]
                      for r in results
                      if r.get("kills_that_did_not_reproduce")}
    timed_out = {r["check"]: r["suites_that_timed_out"]
                 for r in results if r.get("suites_that_timed_out")}
    out = {"suites": SUITES, "suite_invocation": INVOCATION,
           "kills_that_did_not_reproduce": not_reproduced,
           "suites_that_timed_out": timed_out,
           "suite_sha256_16": suite_sha,
           "input_set_files": len(fp_before),
           "input_set_members": fp_how,
           # The set itself is in a sibling file, so that a later run can
           # name the files that moved and not only report that the count
           # changed.
           "input_fingerprint_artefact": f"bench/{inputs_name}",
           "input_fingerprint_sha256_16": inputs_digest,
           "inputs_moved_during_scan": moved,
           "baseline_rerun_at_end": {
               "suites_that_became_unreliable_during_the_scan":
                   became_unreliable,
               "kills_discarded": discarded,
               "why": "a suite that passes at the start and fails later "
                      "fails for a reason unrelated to the mutation, and "
                      "counting that failure as a kill makes coverage read "
                      "complete because a control is broken"},
           "suites_that_killed_every_check": kills_everything,
           "suites_that_killed_every_check_verdict": kills_everything_verdict,
           "suites_that_killed_every_check_note":
               "no one control legitimately constrains every check of a "
               "registry whose families do not overlap, so a suite listed "
               "here is the signature of a suite failing for its own "
               "reasons and the figure must not be quoted",
           # Named, so that the denominator the result rests on can be
           # taken from `suites`.
           "suites_that_could_not_run_at_baseline":
               base.get("suites_that_could_not_run", []),
           "scope": a.only or "ALL", "n_checks": len(checks),
           "registry_n": len(live),
           "survived": [r["check"] for r in survived],
           "killed": [r["check"] for r in killed],
           "not_mutated": [r["check"] for r in broken],
           "results": results}
    if n_moved:
        print()
        print("NOT A PASS: %d input file(s) moved while the scan ran, so "
              "earlier checks and later ones were measured against "
              "different code:" % n_moved)
        for kind, names in moved.items():
            for q in names[:12]:
                print("    %-8s %s" % (kind, q))
        print("The record is written with this recorded, and it is not a "
              "measurement of one tree. Re-run with the tree still.")

    # The record is written through a sibling and renamed, because
    # `write_text` truncates first: a reader arriving in that window would
    # find a file that exists, is not empty and does not parse, or parses
    # short. `os.replace` is atomic within a filesystem, so a reader sees
    # either the old record or the new one.
    _tmp = out_path.with_name(out_path.name + ".partial")
    _tmp.write_text(json.dumps(out, indent=1))
    os.replace(_tmp, out_path)
    print(f"\nwrote {out_path.name}"
          + ("   PARTIAL RUN: this is a subset, not a measurement "
             "of the package" if a.only else ""))

    if became_unreliable:
        print("\nTHESE SUITES PASSED AT THE START AND FAILED BY THE END, "
              "so every kill they claimed is DISCARDED:")
        for x in became_unreliable:
            print(f"    {x}")
        print(f"    {len(discarded)} check(s) lost a kill")
    if kills_everything:
        print(f"\nTHIS SUITE KILLED EVERY CHECK: "
              f"{', '.join(kills_everything)}")
        print("    No one control constrains every check of a registry "
              "whose families do not overlap, so this is a suite failing "
              "for its own reasons.")
        print("    NOT A PASS: the figure is withheld.")
        pathlib.Path(out_path).write_text(json.dumps(
            {"withheld": True,
             "suites_that_killed_every_check": kills_everything,
             "why": "a suite failing for its own reasons credited itself "
                    "with detecting every deletion, so no coverage figure "
                    "from this run is meaningful"},
            indent=1, sort_keys=True))
        return 2

    if not_reproduced:
        n = sum(len(v) for v in not_reproduced.values())
        print(f"\n{n} KILL(S) DID NOT REPRODUCE on a re-run of the same "
              f"mutation and were DISCARDED. A suite that fails on one "
              f"mutation and passes on a repeat of it detected nothing:")
        for check, rows in sorted(not_reproduced.items()):
            for row in rows:
                print(f"    {check}: {row['suite']} "
                      f"(re-run said {row['on_rerun']}, {row['detail']})")
    if timed_out:
        n = sum(len(v) for v in timed_out.values())
        print(f"\n{n} SUITE RUN(S) TIMED OUT and are counted as having "
              f"run rather than as having detected anything:")
        for check, rows in sorted(timed_out.items()):
            for row in rows:
                print(f"    {check}: {row}")
    print(f"\nKILLED    {len(killed)} of {len(checks)}")
    print(f"SURVIVED  {len(survived)} of {len(checks)}"
          + (": " + ", ".join(r["check"] for r in survived) if survived else ""))
    print("\nWHAT THIS DOES NOT ESTABLISH: that a KILLED check is CORRECT. A "
          "control that notices the check was deleted does not show the check "
          "computes the right thing. Survival is the strong result here: it "
          "proves nothing in the suite depends on that check at all.")

    # A check that could not be mutated is not a check that passed. Nothing
    # was established about it, so the two counts above describe fewer
    # checks than they are labelled with, and the scan exits 2 rather than
    # reporting them as a result.
    if broken:
        print(f"\nNOT MUTATED {len(broken)} of {len(checks)}: "
              f"{[r['check'] for r in broken]}")
        for r in broken:
            print(f"    {r['check']}: {r.get('detail', '')}")
        print("NOT A PASS: nothing was established for those checks, so "
              "KILLED and SURVIVED above are counts over a subset.")
        return 2
    # A scan whose inputs moved measured two trees, so the verdicts
    # describe neither. The record is written, carrying what moved, and
    # the exit status marks the measurement void, as it does for a
    # baseline failure.
    if n_moved:
        print("NOT A PASS: the input set moved during the scan, so this "
              "record is not a measurement of one tree.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
