# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Run git in a throwaway repository without reaching the one that called.

git exports to a pre-commit hook the variables that name the repository
being committed: GIT_DIR and GIT_INDEX_FILE, as absolute paths in a linked
worktree, and in some invocations GIT_WORK_TREE and GIT_PREFIX. With them
set, a `git init`, `git config` or `git commit` a test runs in a temporary
directory acts on that repository instead.

`REPOSITORY_VARIABLES` is git's own list of the variables local to a
repository (`git rev-parse --local-env-vars`, the list git itself clears
before it works in another repository), with those four always included.
`environment()` returns a copy of the environment without them, and
`outside_the_calling_repository()` removes them for the duration of a
block, so a child process started inside it inherits the scrubbed
environment as well.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess

#: Always removed, whatever the installed git reports.
NAMED = ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX")


def _local_env_vars() -> tuple:
    git = shutil.which("git")
    if git is None:
        return ()
    r = subprocess.run([git, "rev-parse", "--local-env-vars"],
                       capture_output=True, text=True)
    return tuple(r.stdout.split()) if r.returncode == 0 else ()


REPOSITORY_VARIABLES = tuple(sorted(set(NAMED) | set(_local_env_vars())))


def environment(base=None) -> dict:
    """A copy of `base` (the process environment by default) without any
    of `REPOSITORY_VARIABLES`."""
    env = dict(os.environ if base is None else base)
    for k in REPOSITORY_VARIABLES:
        env.pop(k, None)
    return env


@contextlib.contextmanager
def outside_the_calling_repository():
    """Remove `REPOSITORY_VARIABLES` from the process environment for the
    block, and put back what was there."""
    saved = {k: os.environ[k] for k in REPOSITORY_VARIABLES
             if k in os.environ}
    for k in saved:
        del os.environ[k]
    try:
        yield
    finally:
        for k in REPOSITORY_VARIABLES:
            os.environ.pop(k, None)
        os.environ.update(saved)
