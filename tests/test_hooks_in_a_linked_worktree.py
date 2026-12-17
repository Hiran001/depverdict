# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A commit from a linked worktree gates that worktree and nothing else.

git exports to a pre-commit hook the variables that name the repository
being committed: GIT_DIR and GIT_INDEX_FILE, as absolute paths in a linked
worktree, and in some invocations GIT_WORK_TREE and GIT_PREFIX. The gate's
selftests run `git init`, `git config` and `git commit` in throwaway
repositories, and with those variables set each of them acts on the
repository being committed instead. What each arm establishes:

  * **The hook runs the gate without the four variables**: a throwaway
    repository with a linked worktree is given this repository's own
    `.githooks/pre-commit`, reached from `.git/hooks` as it is here, and a
    stand-in `scripts/verify.sh` that does what the selftests do. A commit
    from the worktree succeeds, the stand-in sees none of the variables,
    and the repository's configuration and refs are unchanged but for the
    commit itself.
  * **The arm can fail**: with the hook's `unset` line removed, the same
    commit puts the stand-in's configuration and commit into the
    throwaway repository.
  * **The coordinate guard still reads the index being committed**: an
    undeclared coordinate file staged in the linked worktree is refused.
  * **Each selftest that runs git leaves a calling repository alone**: run
    with the four variables pointing at a sentinel repository, every one
    passes and the sentinel is unchanged.

POSIX only: the hook is a shell script reached through a symbolic link.
On another platform, or without git or bash, the arms report that they
could not run, which is not a pass.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from git_isolation import environment  # noqa: E402

HOOK = ROOT / ".githooks" / "pre-commit"
GUARD = ROOT / "scripts" / "guard_coordinates.py"

#: The line of the hook that runs the gate without git's variables.
SCRUBBED = ('( cd "$root" && unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE '
            'GIT_PREFIX \\\n    && ./scripts/verify.sh )')
#: The same line as a hook without the scrub has it.
UNSCRUBBED = '( cd "$root" && ./scripts/verify.sh )'

#: A stand-in for the gate: it records the four variables it was given,
#: then does what the gate's selftests do in a temporary directory.
STAND_IN_GATE = r"""#!/bin/sh
for v in GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_PREFIX; do
  eval "printf '%s=%s\n' $v \"\${$v-<unset>}\""
done > "$GATE_SAW"
t=$(mktemp -d)
cd "$t" && git init -q . && git config planted.by gate \
  && git -c user.name=t -c user.email=t@t commit -q --allow-empty -m planted
exit 0
"""


def _usable():
    missing = [x for x in ("git", "bash") if shutil.which(x) is None]
    if os.name == "nt" or missing:
        pytest.skip("NOT RUN, not a pass: the hook is a POSIX shell script "
                    "reached through a symbolic link"
                    + (f"; absent here: {', '.join(missing)}"
                       if missing else "; this platform is not POSIX"))
    if not HOOK.is_file() or not GUARD.is_file():
        pytest.skip("NOT RUN, not a pass: .githooks/pre-commit or "
                    "scripts/guard_coordinates.py is absent from this tree")


def _env(tmp):
    """The test's own git: no calling repository, no user or system
    configuration (so no template directory adds a hook), a fixed
    identity."""
    env = environment()
    env.update(GIT_CONFIG_GLOBAL=str(tmp / "no_global_config"),
               GIT_CONFIG_SYSTEM=str(tmp / "no_system_config"),
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    return env


def _git(cwd, env, *a, check=True):
    return subprocess.run(["git", *a], cwd=str(cwd), env=env,
                          capture_output=True, text=True, check=check)


def _state(repo, env):
    """The throwaway repository's configuration, refs and worktrees."""
    cfg = (repo / ".git" / "config").read_text()
    refs = _git(repo, env, "for-each-ref",
                "--format=%(refname) %(objectname)").stdout
    # The worktrees, without the commit each has checked out, which the
    # refs above carry.
    wts = "\n".join(ln for ln in _git(repo, env, "worktree", "list",
                                       "--porcelain").stdout.splitlines()
                    if not ln.startswith("HEAD "))
    return cfg, refs, wts


def _throwaway(tmp, hook_text):
    """A repository whose hook is `hook_text`, with a linked worktree on
    branch `side`. Returns (main checkout, linked worktree, env)."""
    env = _env(tmp)
    repo = tmp / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".githooks").mkdir()
    _git(repo, env, "init", "-q", "--template=", "-b", "main", ".")
    (repo / "scripts" / "verify.sh").write_text(STAND_IN_GATE)
    (repo / "scripts" / "verify.sh").chmod(0o755)
    shutil.copy(GUARD, repo / "scripts" / "guard_coordinates.py")
    (repo / "README").write_text("a throwaway repository\n")
    _git(repo, env, "add", "README", "scripts")
    _git(repo, env, "commit", "-q", "-m", "start")
    (repo / ".githooks" / "pre-commit").write_text(hook_text)
    (repo / ".githooks" / "pre-commit").chmod(0o755)
    (repo / ".git" / "hooks").mkdir(exist_ok=True)
    (repo / ".git" / "hooks" / "pre-commit").symlink_to(
        "../../.githooks/pre-commit")
    wt = tmp / "repo.wt"
    _git(repo, env, "worktree", "add", "-q", "-b", "side", str(wt))
    return repo, wt, env


def _commit_from_worktree(tmp, hook_text, staged):
    repo, wt, env = _throwaway(tmp, hook_text)
    before = _state(repo, env)
    side = _git(repo, env, "rev-parse", "side").stdout.strip()
    for name, text in staged.items():
        (wt / name).write_text(text)
        _git(wt, env, "add", "-f", name)
    saw = tmp / "gate_saw.txt"
    r = subprocess.run(["git", "commit", "-q", "-m", "probe"], cwd=str(wt),
                       env=dict(env, GATE_SAW=str(saw)),
                       capture_output=True, text=True)
    return repo, env, before, side, r, saw


def test_the_hook_runs_the_gate_without_gits_variables(tmp_path):
    _usable()
    text = HOOK.read_text()
    assert SCRUBBED in text, "the hook no longer carries the unset line"
    repo, env, before, side, r, saw = _commit_from_worktree(
        tmp_path, text, {"notes.md": "prose\n"})
    assert r.returncode == 0, (r.returncode, r.stderr[-1500:])
    got = dict(line.split("=", 1) for line in saw.read_text().split())
    assert got == {v: "<unset>" for v in (
        "GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX")}, got
    cfg, refs, wts = _state(repo, env)
    assert cfg == before[0] and "planted" not in cfg, cfg
    assert wts == before[2]
    # Only `side` moved, by the probe commit, onto its old tip.
    new_side = _git(repo, env, "rev-parse", "side").stdout.strip()
    was = dict(ln.split() for ln in before[1].splitlines())
    now = dict(ln.split() for ln in refs.splitlines())
    assert now == dict(was, **{"refs/heads/side": new_side}), (was, now)
    log = _git(repo, env, "log", "--format=%s", f"{side}..side").stdout
    assert log.split() == ["probe"], log


def test_without_the_unset_line_the_gate_reaches_the_repository(tmp_path):
    """The control for the arm above: the hook as it stood before the
    line was added."""
    _usable()
    text = HOOK.read_text()
    assert SCRUBBED in text
    plain = text.replace(SCRUBBED, UNSCRUBBED)
    repo, env, before, side, r, saw = _commit_from_worktree(
        tmp_path, plain, {"notes.md": "prose\n"})
    got = dict(line.split("=", 1) for line in saw.read_text().split())
    assert got["GIT_DIR"] != "<unset>" and got["GIT_INDEX_FILE"] != "<unset>"
    cfg, refs, _wts = _state(repo, env)
    reached = ("planted" in cfg or
               "planted" in _git(repo, env, "log", "--all",
                                 "--format=%s").stdout)
    assert reached, ("the stand-in gate's git did not reach the "
                     "repository, so the arm above cannot fail", cfg)


def test_the_guard_still_refuses_a_coordinate_file_staged_in_the_worktree(
        tmp_path):
    _usable()
    repo, env, before, side, r, saw = _commit_from_worktree(
        tmp_path, HOOK.read_text(), {"model.cif": "data_probe\n"})
    assert r.returncode != 0, "an undeclared coordinate file was committed"
    assert "COORDINATE GUARD REFUSED" in r.stderr, r.stderr[-1500:]
    assert "model.cif" in (r.stdout + r.stderr)
    assert _git(repo, env, "rev-parse", "side").stdout.strip() == side
    assert not saw.exists(), "the gate ran after the guard refused"


# ----------------------------------------------- each git-running selftest

def _sentinel(tmp, env):
    s = tmp / "sentinel"
    s.mkdir()
    _git(s, env, "init", "-q", "--template=", "-b", "main", ".")
    (s / "kept.txt").write_text("the calling repository\n")
    _git(s, env, "add", "kept.txt")
    _git(s, env, "commit", "-q", "-m", "sentinel")
    return s


def _snapshot(s, env):
    idx = hashlib.sha256((s / ".git" / "index").read_bytes()).hexdigest()
    return (_state(s, env), idx,
            sorted(p.name for p in (s / ".git").iterdir()),
            sorted(p.name for p in s.iterdir()))


SELFTESTS = {
    "check_hook_reachable.sh": ["bash", "scripts/check_hook_reachable.sh",
                                "--selftest"],
    "check_no_scratch.py": [sys.executable, "-I",
                            "scripts/check_no_scratch.py", "--selftest"],
    "guard_coordinates.py": [sys.executable, "-I",
                             "scripts/guard_coordinates.py", "--selftest"],
    "check_no_orphans.py": [sys.executable, "-I",
                            "scripts/check_no_orphans.py", "--selftest"],
    "test_mutation_coverage_record.py": [
        sys.executable, "-c",
        "import sys; sys.path.insert(0, 'tests'); "
        "import test_mutation_coverage_record as m; "
        "print(m.check_the_input_set_gate_can_fail())"],
    "test_series_records_its_own_code.py": [
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests/test_series_records_its_own_code.py"],
}


@pytest.mark.parametrize("name", sorted(SELFTESTS))
def test_a_git_running_selftest_leaves_the_calling_repository_alone(
        name, tmp_path):
    _usable()
    env = _env(tmp_path)
    s = _sentinel(tmp_path, env)
    before = _snapshot(s, env)
    hostile = dict(env, GIT_DIR=str(s / ".git"),
                   GIT_INDEX_FILE=str(s / ".git" / "index"),
                   GIT_WORK_TREE=str(s), GIT_PREFIX="")
    r = subprocess.run(SELFTESTS[name], cwd=str(ROOT), env=hostile,
                       capture_output=True, text=True, timeout=900)
    after = _snapshot(s, env)
    assert after == before, (
        f"{name} changed the repository named by GIT_DIR: "
        f"{before} -> {after}")
    assert r.returncode == 0, (name, r.returncode,
                               (r.stdout + r.stderr)[-1500:])
