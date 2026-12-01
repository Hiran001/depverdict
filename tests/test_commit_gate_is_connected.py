#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The repository's own gate is reachable from the hook git runs.

`.git/hooks/pre-commit` runs `scripts/verify.sh`, which places the check
inside the action it protects: git refuses the commit, and nothing depends
on the gate's output being read.

Setting `core.hooksPath` disables that hook without any message. git then
runs the hooks in the configured directory and ignores `.git/hooks`, so the
file is still present, executable and correct, and is not called.

If a pre-commit hook is installed, the repository's own gate has to be
reachable from it: either the active hook is the one that calls
`scripts/verify.sh`, or the active hook calls it as well. A hook that does
neither is reported, with the path git is using.

ON NOTHING: NOT RUN. A fresh clone and a continuous-integration checkout
have no hooks, and a missing hook is not a disconnected one.

Exit status: 0 connected, 1 installed and not connected, 2 could not run.

Run: ./.venv/bin/python -I tests/test_commit_gate_is_connected.py
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATE = "scripts/verify.sh"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args],
                          capture_output=True, text=True)


def hooks_dir() -> pathlib.Path:
    """Where git looks for hooks.

    `core.hooksPath` if it is set, otherwise `hooks` under the common git
    directory, which is `.git/hooks` in an ordinary checkout.
    """
    r = _git("config", "--get", "core.hooksPath")
    raw = r.stdout.strip()
    if raw:
        p = pathlib.Path(raw)
        return p if p.is_absolute() else (ROOT / p)
    common = _git("rev-parse", "--git-common-dir").stdout.strip() or ".git"
    p = pathlib.Path(common)
    return (p if p.is_absolute() else (ROOT / p)) / "hooks"


def reachable(hook: pathlib.Path, seen=None) -> bool:
    """Does this hook invoke the repository's gate, directly or by delegation?

    One level of delegation is followed: a hook that execs another script in
    this repository is read as well, because a harness-installed hook that
    hands off to the project's own is connected and should pass.
    """
    seen = seen or set()
    if hook in seen or not hook.is_file():
        return False
    seen.add(hook)
    try:
        text = hook.read_text(errors="replace")
    except OSError:
        return False
    if GATE in text:
        return True
    for line in text.splitlines():
        for tok in line.split():
            cand = tok.strip('"\'')
            if cand.startswith("./") or cand.startswith("scripts/"):
                p = (ROOT / cand.lstrip("./")).resolve()
                if p.is_file() and reachable(p, seen):
                    return True
    return False


def main() -> int:
    if not (ROOT / GATE).is_file():
        print(f"{GATE} is absent, so there is no gate to be connected to. "
              f"NOT RUN.")
        return 2
    hd = hooks_dir()
    hook = hd / "pre-commit"
    print(f"  git reads hooks from : {hd}")
    print(f"  pre-commit present   : {hook.is_file()}")
    if not hook.is_file():
        print(f"\nNOT RUN: no pre-commit hook is installed, which is the "
              f"normal state of a fresh clone and of a continuous-"
              f"integration checkout. A missing hook is not a disconnected "
              f"one, and this control says nothing about a checkout that "
              f"has none.")
        return 2

    # The harness hook may delegate through a git config value rather than
    # through a path written in its text, so that route is followed too.
    delegated = _git("config", "--get", "hv.originalHooksPath").stdout.strip()
    ok = reachable(hook)
    if not ok and delegated:
        d = pathlib.Path(delegated)
        d = d if d.is_absolute() else (ROOT / d)
        if reachable(d / "pre-commit"):
            ok = True
            print(f"  reached through hv.originalHooksPath -> {d}")
    check(f"the active pre-commit hook reaches {GATE}", ok,
          "" if ok else f"{hook} does not invoke it, directly or through a "
                        f"script in this repository")

    # A copy in `.git/hooks` that git is not running is always reported,
    # because its presence makes a disconnected gate look like one in place.
    legacy = ROOT / ".git" / "hooks" / "pre-commit"
    if legacy.is_file() and legacy.resolve() != hook.resolve():
        print(f"  NOTE: {legacy} also exists and git is NOT running it. A "
              f"correct gate sitting in an ignored directory reads as a "
              f"gate that is in place.")

    bad = [i for i, x in enumerate(results) if x is not True]
    print(f"\n  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the gate passes, or that it "
          "covers the right things. It establishes only that the hook git "
          "actually runs can reach it.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
