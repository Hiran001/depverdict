#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Refuse to commit a coordinate or reflection file that is not declared.

An ignore rule allows by default: a path is trackable until a rule
names it, and a rule that enumerates paths cannot cover a path that
does not exist yet, such as a directory created after the rule was
written or a format the rule leaves out.

This guard inverts the default. A staged file whose extension is a
coordinate, reflection or map format is refused unless its exact path
is listed in `.tracked-coordinates`. A new directory is therefore
closed from the moment it is created, and opening it takes a line in
the declaration file. The test is on the last extension of the staged
path, compared without regard to case against the set CLOSED. The
content of the file is not read.

The guard reads the index rather than the working tree. An ignore rule
keeps such a file out of `git status`, and `git add -f` overrides it.
A file staged that way is still refused here. An absent declaration
file means deny.

It complements the ignore rules and the content scanner: the ignore
rules keep such files out of `git status`, and this guard refuses them
at the commit.

It is the first step of `.githooks/pre-commit`, the tracked hook, and
`scripts/verify.sh` runs it as well, so an explicit gate run exercises
it. `--selftest` requires both to name this script, and requires the
tracked hook to refuse an undeclared file in the index.

ON NOTHING, DECLARED: SILENT. An empty index means no file was
examined. That is not evidence that the refusal works, and failing on
it would refuse correct work, so the run says it examined nothing and
exits 0. The refusal itself is established by `--selftest`.

Exit 0 nothing staged that is undeclared, 1 something is, 2 the
selftest could not run.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

#: Formats that carry coordinates, reflections or maps.
CLOSED = {".cif", ".mmcif", ".pdb", ".ent", ".mtz", ".sca", ".hkl",
          ".mrc", ".ccp4", ".map", ".geo", ".gz"}

DECL = ".tracked-coordinates"


def main() -> int:
    root = pathlib.Path(
        subprocess.run(["git", "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True,
                       check=True).stdout.strip())
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True, text=True, check=True).stdout.split()

    decl_path = root / DECL
    if decl_path.is_file():
        declared = {ln.split("#")[0].strip()
                    for ln in decl_path.read_text().splitlines()
                    if ln.split("#")[0].strip()}
    else:
        # An absent declaration file permits nothing: with no declaration,
        # no file of these formats can be committed.
        declared = set()

    bad = [p for p in staged
           if pathlib.Path(p).suffix.lower() in CLOSED and p not in declared]
    if not staged:
        # With nothing staged no file is examined. The run says so and
        # exits 0: a pass message would overstate what was compared, and
        # a non-zero exit would refuse an explicit gate run on a clean
        # index. --selftest is what establishes the refusal.
        print(f"  coordinate guard: nothing staged, so no file was "
              f"examined ({len(declared)} path(s) declared in {DECL}).")
        print(f"  This run establishes nothing about the refusal. "
              f"--selftest does.")
        return 0
    if not bad:
        print(f"  coordinate guard: {len(staged)} staged, none undeclared "
              f"({len(declared)} path(s) declared in {DECL})")
        return 0

    print(f"REFUSED: {len(bad)} staged file(s) carry a coordinate, "
          f"reflection or map extension and are not listed in {DECL}:")
    for p in bad[:20]:
        print(f"    {p}")
    if len(bad) > 20:
        print(f"    ... and {len(bad) - 20} more")
    print(f"\n  This is DENY BY DEFAULT. A new directory is closed on the "
          f"day it is created.\n"
          f"  If these belong in the repository, add their exact paths to "
          f"{DECL} with a reason.\n"
          f"  If they do not, unstage them: git restore --staged <path>")
    return 1


#: The files that must invoke this guard. `--selftest` reads each one
#: and requires it to name this script, so the statement in the module
#: docstring is checked against the tree. `.git/hooks/pre-commit` is
#: not listed: it is untracked, so a clone has none, and requiring it
#: would fail every fresh checkout.
INVOKERS = (".githooks/pre-commit", "scripts/verify.sh")


def _leave_the_calling_repository() -> None:
    """Remove from this process's environment every variable that names a
    git repository: GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE, GIT_PREFIX and
    the rest of git's own list (`git rev-parse --local-env-vars`). A
    pre-commit hook receives them from git, as absolute paths in a linked
    worktree, and with them set every git the selftest runs in its
    throwaway repository would act on the repository being committed. The
    guard's own check keeps them: it reads the index being committed."""
    names = {"GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"}
    git = shutil.which("git")
    if git is not None:
        r = subprocess.run([git, "rev-parse", "--local-env-vars"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            names |= set(r.stdout.split())
    for k in names:
        os.environ.pop(k, None)


def _run(cwd, *args):
    """This script, in a given working directory. Returns (rc, output)."""
    r = subprocess.run([sys.executable, "-I", str(pathlib.Path(__file__).resolve()),
                        *args], cwd=str(cwd), capture_output=True, text=True)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def selftest() -> int:
    """Plant what the guard must refuse, and require it to refuse.

    Each arm names what it plants and the verdict it requires.

    ON NOTHING: one arm is the empty case (an index with no staged
    file). It requires the SILENT verdict the module docstring declares,
    with the output saying that nothing was examined.
    """
    git = shutil.which("git")
    if git is None:
        print("NOT A PASS: git is not on PATH, so no arm could run.")
        return 2
    root = pathlib.Path(__file__).resolve().parents[1]
    fails = []
    ran = 0

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="guard_coords_selftest_"))
    try:
        env = dict(os.environ)
        # No user or system configuration, so an inherited
        # init.templateDir cannot put a hook into the throwaway
        # repository and make an arm's verdict depend on the machine.
        env["GIT_CONFIG_GLOBAL"] = str(tmp / "no_such_gitconfig")
        env["GIT_CONFIG_SYSTEM"] = str(tmp / "no_such_gitconfig")
        repo = tmp / "repo"
        repo.mkdir()
        subprocess.run([git, "init", "-q", "--template=", "."], cwd=str(repo),
                       env=env, check=True, capture_output=True)

        def stage(*paths):
            subprocess.run([git, "add", "-f", *paths], cwd=str(repo),
                           env=env, check=True, capture_output=True)

        def arm(label, want_rc, want_text=None):
            nonlocal ran
            ran += 1
            rc, out = _run(repo)
            bad = rc != want_rc or (want_text is not None
                                    and want_text not in out)
            print(f"    {'FAIL' if bad else 'ok  '}  {label}: "
                  f"wanted exit {want_rc}, got {rc}")
            if bad:
                fails.append(f"{label}: exit {rc}, output {out.strip()!r}")

        print("  coordinate guard selftest")

        # 1. The empty case, as the module docstring declares it.
        arm("an empty index is SILENT and says nothing was examined", 0,
            "no file was examined")

        # 2. A non-coordinate file alone must not be refused, or the
        #    guard would block every ordinary commit.
        (repo / "notes.md").write_text("prose\n")
        stage("notes.md")
        arm("a staged .md alone passes", 0, "none undeclared")

        # 3. An undeclared coordinate file is refused, here with no
        #    declaration file present at all.
        (repo / "model.cif").write_text("data_probe\n")
        stage("model.cif")
        arm("an undeclared .cif with NO declaration file is refused", 1,
            "model.cif")

        # 4. Declared by exact path: accepted.
        (repo / DECL).write_text("model.cif  # synthetic selftest fixture\n")
        arm("the same file, declared by exact path, passes", 0,
            "none undeclared")

        # 5. Deny by default on a new path. A directory created after the
        #    declaration was written is the case an ignore rule cannot
        #    cover. A declaration of one path does not open a sibling.
        later = repo / "a_directory_created_later"
        later.mkdir()
        (later / "unreleased.pdb").write_text("ATOM\n")
        stage("a_directory_created_later/unreleased.pdb")
        arm("a coordinate file in a directory created after the "
            "declaration is refused", 1, "unreleased.pdb")

        # 6. A directory prefix is not a declaration. Declaring the
        #    parent does not admit the file, because the rule is exact
        #    paths and a prefix match would restore allow-by-default
        #    one directory at a time.
        (repo / DECL).write_text(
            "model.cif  # synthetic selftest fixture\n"
            "a_directory_created_later  # a prefix, NOT a declaration\n")
        arm("declaring the parent directory does not admit the file", 1,
            "unreleased.pdb")

        # 7. Every extension in CLOSED is refused, each one exercised
        #    with its own staged probe rather than a sample of them.
        for ext in sorted(CLOSED):
            ran += 1
            (repo / DECL).write_text("model.cif  # synthetic fixture\n")
            probe = repo / f"probe_format{ext}"
            probe.write_bytes(b"\x00probe\n")
            stage(probe.name)
            rc, out = _run(repo)
            if rc != 1 or probe.name not in out:
                fails.append(f"a staged {ext} file was not refused "
                             f"(exit {rc})")
            subprocess.run([git, "rm", "-q", "--cached", probe.name],
                           cwd=str(repo), env=env, check=True,
                           capture_output=True)
            probe.unlink()
        print(f"    ok    every one of {len(CLOSED)} closed extensions is "
              f"refused when undeclared")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 8. Something invokes it. This arm reads each file in INVOKERS and
    #    requires this script's name in it, so a guard disconnected from
    #    the hook or the gate fails here.
    me = pathlib.Path(__file__).name
    for rel in INVOKERS:
        ran += 1
        q = root / rel
        if not q.is_file():
            fails.append(f"{rel} is absent, so it cannot invoke this guard")
            print(f"    FAIL  {rel} is absent")
            continue
        if me in q.read_text():
            print(f"    ok    {rel} invokes {me}")
        else:
            fails.append(f"{rel} does not name {me}, so the guard is not "
                         f"connected to it")
            print(f"    FAIL  {rel} does not name {me}")

    # 9. The hook itself refuses. Naming the script does not establish
    #    that: a hook can name a guard and not act on its exit status.
    #    This runs the tracked hook, unmodified, in a throwaway
    #    repository holding an undeclared coordinate file in the index,
    #    and requires it to exit non-zero and to name the file. This
    #    script is copied in and scripts/verify.sh is not, so the arm
    #    measures the guard step alone rather than the whole gate.
    ran += 1
    hook = root / ".githooks" / "pre-commit"
    tmp2 = pathlib.Path(tempfile.mkdtemp(prefix="guard_coords_hook_"))
    try:
        env = dict(os.environ)
        env["GIT_CONFIG_GLOBAL"] = str(tmp2 / "no_such_gitconfig")
        env["GIT_CONFIG_SYSTEM"] = str(tmp2 / "no_such_gitconfig")
        repo2 = tmp2 / "repo"
        (repo2 / "scripts").mkdir(parents=True)
        shutil.copy2(root / "scripts" / "guard_coordinates.py",
                     repo2 / "scripts" / "guard_coordinates.py")
        (repo2 / ".githooks").mkdir()
        shutil.copy2(hook, repo2 / ".githooks" / "pre-commit")
        (repo2 / "unreleased.cif").write_text("data_probe\n")
        subprocess.run([git, "init", "-q", "--template=", "."],
                       cwd=str(repo2), env=env, check=True,
                       capture_output=True)
        subprocess.run([git, "add", "-f", "unreleased.cif"], cwd=str(repo2),
                       env=env, check=True, capture_output=True)
        r = subprocess.run(["bash", str(repo2 / ".githooks" / "pre-commit")],
                           cwd=str(repo2), env=env, capture_output=True,
                           text=True)
        out = (r.stdout or "") + (r.stderr or "")
        # A hook that exits non-zero because it is broken has the same
        # exit status as one that caught the file, so the staged path
        # has to appear in the output as well.
        if r.returncode == 0:
            why = "it accepted the commit"
        elif "unreleased.cif" not in out:
            why = ("it exited non-zero without naming the staged file, so "
                   "the guard step did not run")
        else:
            why = ""
        if why:
            fails.append(f".githooks/pre-commit did not refuse a staged "
                         f"undeclared .cif: {why} (exit {r.returncode}): "
                         f"{out.strip()[:300]!r}")
            print(f"    FAIL  .githooks/pre-commit: {why}")
        else:
            print(f"    ok    .githooks/pre-commit refuses a staged "
                  f"undeclared .cif (exit {r.returncode})")
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)

    print(f"\n  {ran - len(fails)} of {ran} arm(s) hold")
    if fails:
        print("  NOT A PASS: the guard did not behave as declared:")
        for f in fails:
            print(f"    {f}")
        return 1
    print("  the guard refuses what it must refuse, is silent on an empty "
          "index, and every declared invoker still names it.")
    print("  WHAT THIS DOES NOT CHECK: whether git actually runs "
          ".githooks/pre-commit on this machine, which is "
          "scripts/check_hook_reachable.sh; and .git/hooks/pre-commit, "
          "which is untracked and so absent from a clone.")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _leave_the_calling_repository()
        sys.exit(selftest())
    sys.exit(main())
