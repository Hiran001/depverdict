# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Assert that running the suites leaves no new untracked file in the tree.

The check reads the whole tree rather than applying a rule per suite, so
it covers every suite the gate runs, including one added later. A suite
that writes scratch under the package puts the product of a run inside
the mutation-coverage scan's input set, which fingerprints `depverdict`,
`tests`, `scripts`, `bench` and `refs`, and the coverage record then
reads as stale after every run of the gate. Untracked scratch would also
be taken up by a commit that stages everything.

Use: `--baseline PATH` before the suites records the untracked set, and
`--compare PATH` after them fails on any untracked path the baseline
lacks.

Scope: new paths that git reports as untracked. A suite that overwrites
a tracked file is not detected here, and neither is a file written to a
path that `.gitignore` matches.

Empty and could-not-run. Outside a git checkout, or with no git on the
path, there is no untracked set to compare: exit `2`, which the gate
counts as neither a pass nor a failure. A baseline file that does not
exist gives the same exit. An absent baseline is not read as an empty
one, because that would report every existing untracked file as scratch.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def untracked(root: pathlib.Path) -> list:
    """Every untracked path under `root`, one per line, files not directories.

    `--untracked-files=all` is required: the default collapses an untracked
    directory to its name, so a scratch directory holding many files would
    be reported as one entry.
    """
    if shutil.which("git") is None:
        raise RuntimeError("git is not on PATH, so there is no untracked set")
    p = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                        "--untracked-files=all"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git status exited {p.returncode}: "
                           f"{p.stderr.strip()[:200]}")
    out = []
    for line in p.stdout.splitlines():
        if line.startswith("?? "):
            out.append(line[3:].strip().strip('"'))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", metavar="PATH",
                    help="write the current untracked set here")
    ap.add_argument("--compare", metavar="PATH",
                    help="fail on anything untracked that this file lacks")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--selftest", action="store_true",
                    help="plant a file and require it to be caught")
    a = ap.parse_args()

    if a.selftest:
        _leave_the_calling_repository()
        return selftest()

    root = pathlib.Path(a.root).resolve()
    try:
        now = untracked(root)
    except RuntimeError as e:
        print(f"COULD NOT RUN: {e}")
        print("NOT A PASS. The tree was not compared, so nothing is "
              "established about what the suites wrote.")
        return 2

    if a.baseline:
        pathlib.Path(a.baseline).write_text(
            json.dumps({"root": str(root), "untracked": now}, indent=1))
        print(f"baseline: {len(now)} untracked path(s) before the suites ran")
        return 0

    if not a.compare:
        ap.error("one of --baseline, --compare or --selftest is required")

    bp = pathlib.Path(a.compare)
    if not bp.is_file():
        print(f"COULD NOT RUN: no baseline at {bp}")
        print("NOT A PASS. An absent baseline is not an empty one: with no "
              "'before' there is no comparison, and treating it as empty "
              "would report every pre-existing untracked file as scratch.")
        return 2
    base = json.loads(bp.read_text())
    before = set(base.get("untracked", []))
    new = [p for p in now if p not in before]

    print(f"untracked before {len(before)}, after {len(now)}, "
          f"new {len(new)}")
    if not new:
        print("The suites left no new untracked file in the tree.")
        print("NOT COVERED: a suite that overwrites a TRACKED file. This "
              "check sees new paths only.")
        return 0
    print("FAILED. These appeared while the suites ran, so a suite is "
          "writing into the tree:")
    for p in new[:40]:
        print(f"    {p}")
    if len(new) > 40:
        print(f"    ... and {len(new) - 40} more")
    print("Scratch belongs outside the tree (tempfile), because the "
          "mutation-coverage scan fingerprints these directories.")
    return 1


def selftest() -> int:
    """Plant a file in a throwaway checkout and require it to be caught.

    Both directions are exercised: a clean tree compares clean, and one
    planted file is reported. An absent baseline and a directory outside
    a checkout are each required to exit 2.
    """
    ok = True
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td) / "repo"
        d.mkdir()
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        (d / "a.txt").write_text("tracked\n")
        subprocess.run(["git", "-C", str(d), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(d), "-c", "user.email=t@t",
                        "-c", "user.name=t", "commit", "-qm", "init"],
                       check=True)
        base = pathlib.Path(td) / "base.json"

        rc = _run(["--root", str(d), "--baseline", str(base)])
        ok &= _expect("baseline on a clean tree", rc, 0)

        rc = _run(["--root", str(d), "--compare", str(base)])
        ok &= _expect("clean tree compares clean", rc, 0)

        (d / "scratch_dir").mkdir()
        (d / "scratch_dir" / "junk.tmp").write_text("x\n")
        rc = _run(["--root", str(d), "--compare", str(base)])
        ok &= _expect("a planted file is CAUGHT", rc, 1)

        rc = _run(["--root", str(d), "--compare",
                   str(pathlib.Path(td) / "absent.json")])
        ok &= _expect("an absent baseline is NOT A PASS", rc, 2)

    with tempfile.TemporaryDirectory() as td2:
        rc = _run(["--root", td2, "--baseline",
                   str(pathlib.Path(td2) / "b.json")])
        ok &= _expect("outside a checkout is NOT A PASS", rc, 2)

    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


def _run(args) -> int:
    p = subprocess.run([sys.executable, __file__] + args,
                       capture_output=True, text=True)
    return p.returncode


def _leave_the_calling_repository() -> None:
    """Remove from this process's environment every variable that names a
    git repository: GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE, GIT_PREFIX and
    the rest of git's own list (`git rev-parse --local-env-vars`). A
    pre-commit hook receives them from git, as absolute paths in a linked
    worktree, and with them set every git the selftest runs in its
    throwaway repository would act on the repository being committed."""
    names = {"GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"}
    git = shutil.which("git")
    if git is not None:
        r = subprocess.run([git, "rev-parse", "--local-env-vars"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            names |= set(r.stdout.split())
    for k in names:
        os.environ.pop(k, None)


def _expect(what: str, got: int, want: int) -> bool:
    print(f"  {'ok  ' if got == want else 'FAIL'}  {what}: "
          f"exit {got}, expected {want}")
    return got == want


if __name__ == "__main__":
    sys.exit(main())
