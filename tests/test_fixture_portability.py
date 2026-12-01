#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The committed fixture is portable, and an absent cohort reads as NOT RUN.

tests/refine_fixture.json is tracked. The cohort it names is not: a blanket
*.cif rule keeps bench/cohort_files out of the repository. The fixture
therefore names, in a committed file, data that a clone does not have. Two
conditions make that sound.

The paths are relative to the project root. An absolute path would carry a
home directory into the repository and resolve to nothing on another
machine.

A suite that cannot find its input says so and returns a status distinct
from a failure. A missing cohort is a fact about the checkout, and a status
of 1 would report working code as failing.

Usage: ./.venv/bin/python -I tests/test_fixture_portability.py
Exit 0 all pass, 1 a failure, 3 the fixture is absent.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import fixture  # noqa: E402

SUITES = ("tests/test_refine_end_to_end.py", "tests/test_waters_end_to_end.py")
KINDS = {"tests/test_refine_end_to_end.py": "chosen",
         "tests/test_waters_end_to_end.py": "chosen_for_waters"}


def _walk_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_strings(v)
    elif isinstance(obj, str):
        yield obj


# ------------------------------------------------------------- controls ----

def check_no_path_under_the_home_directory(rec: dict) -> str:
    home = str(pathlib.Path.home())
    bad = sorted({s for s in _walk_strings(rec) if s.startswith(home + "/")})
    assert not bad, (
        f"{len(bad)} string(s) in the committed fixture are absolute paths "
        f"under the home directory, which resolve to nothing on any other "
        f"machine: {bad[:4]}")
    return ("no string in the fixture is an absolute path under the home "
            "directory")


def check_the_input_paths_are_root_relative(rec: dict) -> str:
    n = 0
    for kind in ("chosen", "chosen_for_waters"):
        entry = rec.get(kind)
        if not entry:
            continue
        for k in fixture.PATH_KEYS:
            v = entry.get(k)
            if not isinstance(v, str) or not v:
                continue
            n += 1
            assert not pathlib.Path(v).is_absolute(), (
                f"{kind}.{k} is absolute: {v}. A committed fixture states "
                f"paths relative to the project root.")
    for c in rec.get("runners_up", []):
        for k in fixture.PATH_KEYS:
            v = c.get(k)
            if isinstance(v, str) and v:
                n += 1
                assert not pathlib.Path(v).is_absolute(), \
                    f"a runner-up path is absolute: {v}"
    assert n > 0, ("no input paths were examined, so nothing was established "
                   "about them")
    return f"all {n} input path(s) in the fixture are root-relative"


def check_the_resolver_returns_absolute_paths() -> str:
    out = []
    for kind in ("chosen", "chosen_for_waters"):
        fx = fixture.load(kind)
        for k in fixture.PATH_KEYS:
            p = pathlib.Path(fx[k])
            assert p.is_absolute(), f"{kind}.{k} did not resolve: {fx[k]}"
            assert p.is_relative_to(ROOT), \
                f"{kind}.{k} resolved outside the project: {p}"
            out.append(p)
    return (f"the resolver turns {len(out)} stored path(s) into absolute "
            f"paths inside this project root")


def link_package(dest: pathlib.Path, src: pathlib.Path) -> str:
    """Put the package at `dest`, by symlink where the platform allows one.

    Creating a symlink needs a privilege Windows does not grant by default,
    and the call fails there with error 1314. The fallback is a copy. It
    costs a few megabytes and tests the same thing: the subprocess has to
    import this package and not an installed one.
    """
    try:
        dest.symlink_to(src)
        return "symlink"
    except (OSError, NotImplementedError):
        shutil.copytree(src, dest,
                        ignore=shutil.ignore_patterns("__pycache__"))
        return "copy"


def check_an_absent_cohort_reads_as_not_run() -> str:
    """The negative control.

    A tree is built whose fixture names files that do not exist, as in a
    fresh clone. Each suite returns 3 and prints NOT RUN. A status of 1
    would report working code as failing, and a status of 0 would report a
    pass for a path that never ran.
    """
    rec = json.loads((ROOT / "tests" / "refine_fixture.json").read_text())
    for kind in ("chosen", "chosen_for_waters"):
        if rec.get(kind):
            for k in fixture.PATH_KEYS:
                if rec[kind].get(k):
                    rec[kind][k] = f"bench/cohort_files/__absent__{k}.cif"

    results = {}
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t) / "clone"
        d.mkdir()
        shutil.copytree(ROOT / "tests", d / "tests")
        link_package(d / "depverdict", ROOT / "depverdict")
        (d / "bench").mkdir()
        (d / "tests" / "refine_fixture.json").write_text(
            json.dumps(rec, indent=2) + "\n")
        for suite in SUITES:
            r = subprocess.run([sys.executable, "-I", suite], cwd=d,
                               capture_output=True, text=True, timeout=900)
            results[suite] = (r.returncode, r.stdout + r.stderr)

    for suite, (rc, out) in results.items():
        assert rc == 3, (
            f"{suite} returned {rc} with its cohort absent; it must return 3. "
            f"Output:\n{out[-700:]}")
        assert "NOT RUN" in out, \
            f"{suite} returned 3 without saying NOT RUN:\n{out[-500:]}"
        assert "NOT a pass" in out, \
            f"{suite} did not state that this is not a pass:\n{out[-500:]}"
        assert "__absent__" in out, \
            f"{suite} did not name the file it could not find:\n{out[-500:]}"
    return (f"both suites return 3, print NOT RUN and name the absent file "
            f"when the cohort is missing")


def main() -> int:
    f = ROOT / "tests" / "refine_fixture.json"
    if not f.exists():
        print(f"{f.relative_to(ROOT)} is absent.")
        print("NOT A PASS: there is no fixture to check. Run "
              "tests/pick_refine_fixture.py.")
        return 3
    rec = json.loads(f.read_text())

    controls = [
        ("no path under the home directory",
         lambda: check_no_path_under_the_home_directory(rec)),
        ("the input paths are root-relative",
         lambda: check_the_input_paths_are_root_relative(rec)),
        ("the resolver returns absolute paths inside this root",
         check_the_resolver_returns_absolute_paths),
        ("an absent cohort reads as NOT RUN, not as a failure",
         check_an_absent_cohort_reads_as_not_run),
    ]

    failures = 0
    for label, fn in controls:
        try:
            print(f"  PASS  {label}: {fn()}")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL  {label}: {e}")

    print(f"\n{len(controls) - failures} of {len(controls)} controls pass")
    print("WHAT THIS DOES NOT ESTABLISH: that the cohort is fetchable, or "
          "that the selection rule chose well. It establishes that the "
          "committed fixture is portable and that its absence is reported "
          "as absence.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
