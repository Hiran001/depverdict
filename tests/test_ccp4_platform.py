#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Entering the CCP4 suite: the decision where its setup cannot be sourced.

The suite is entered by sourcing its POSIX setup script. The Windows
installation ships a batch file instead, so the programs are present and
unreachable, and that is a third state distinct from "installed and usable"
and from "not installed".

Scope. The decision is exercised here by planting an installation that
carries only a batch setup script: the package reports a batch-only
installation as unenterable, names the reason, and refuses to run a program
through it. Not assessed: running a CCP4 program on Windows, and whether the
suite works there through an adapter.

The same planted tree with a POSIX script reports enterable, so a pass here
is not the consequence of a planted tree being rejected whatever it
contains.

Usage: ./.venv/bin/python -I tests/test_ccp4_platform.py
"""
from __future__ import annotations

import importlib
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict import ccp4                                      # noqa: E402

fails: list = []
skipped: list = []
n = 0


def check(name: str, cond, detail: str = "") -> None:
    global n
    n += 1
    cond = bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}{(': ' + detail) if detail else ''}")


def not_exercised(name: str, why: str) -> None:
    """NOT A PASS and not a failure: the state could not be produced here.

    Counted and named, so the denominator a reader takes from the summary is
    the number of controls that actually ran rather than the number written.
    """
    skipped.append(f"{name}: {why}")
    print(f"  NOT EXERCISED  {name}: {why}")


def plant(d: pathlib.Path, setup_name: str) -> pathlib.Path:
    """A CCP4 installation carrying one setup script and one program."""
    b = d / "bin"
    b.mkdir(parents=True, exist_ok=True)
    (b / setup_name).write_text("rem nothing is executed by these controls\n")
    (b / "refmac5").write_text("#!/bin/sh\nexit 0\n")
    (b / "refmac5").chmod(0o755)
    return d


def main() -> int:
    saved = {k: os.environ.get(k) for k in ("CCP4", "CINCL", "PATH")}
    tmp = tempfile.TemporaryDirectory()
    t = pathlib.Path(tmp.name)

    try:
        # CINCL must be absent or `already_sourced()` short-circuits every
        # branch below and the controls would pass without reaching them.
        os.environ.pop("CINCL", None)

        # ---- Arm 1: batch only, which is the Windows installation's shape.
        batch_root = plant(t / "batch", "ccp4.setup.bat")
        os.environ["CCP4"] = str(batch_root)
        importlib.reload(ccp4)

        check("the planted batch-only tree is found as an installation",
              ccp4.root() == batch_root, str(ccp4.root()))
        check("no sourceable setup script is reported for it",
              ccp4.setup_script() is None,
              f"got {ccp4.setup_script()}")
        check("the batch file is reported, so the installation is not "
              "described as absent",
              (u := ccp4.unsourceable_setup_script()) is not None
              and u.name == "ccp4.setup.bat", str(u))

        d = ccp4.describe()
        check("the verdict is that CCP4 programs cannot be RUN",
              d["can_run_ccp4_programs"] is False,
              f"can_run_ccp4_programs={d['can_run_ccp4_programs']}")
        check("the reason names the batch file and what is unavailable",
              d["cannot_run_reason"]
              and "ccp4.setup.bat" in d["cannot_run_reason"]
              and "efinement" in d["cannot_run_reason"],
              (d["cannot_run_reason"] or "")[:70])
        check("the root is still reported, so a reader can see the suite "
              "is installed", d["ccp4_root"] == str(batch_root))

        # The refusal. Sourcing a batch file through `bash -c` would fail
        # with a message about the shell and not about the platform, so the
        # run is refused before a shell is started.
        try:
            ccp4.run(["refmac5", "--version"])
            check("running a CCP4 program is refused rather than attempted",
                  False, "it was attempted and returned")
        except ccp4.Ccp4NotEnterable as e:
            msg = str(e)
            check("running a CCP4 program is refused rather than attempted",
                  "cannot source" in msg and "unavailable" in msg,
                  msg[:60])
        except Exception as e:                        # noqa: BLE001
            check("running a CCP4 program is refused rather than attempted",
                  False, f"raised {type(e).__name__} instead: {e}")

        # The capability block, which is what a reader of --doctor sees.
        # A program on disk is not a program that can be run, so every
        # CCP4-routed capability reports unavailable and does not take its
        # availability from the file's existence.
        from depverdict import setup_cmd
        import importlib as _il
        _il.reload(setup_cmd)
        caps = setup_cmd.doctor_data()["capabilities"]
        routed = [k for k, v in setup_cmd.CAPABILITIES.items()
                  if v.get("ccp4")]
        check("every CCP4-routed capability is marked unavailable",
              routed and all(caps[k]["available"] is False for k in routed),
              f"{len(routed)} routed: "
              + ", ".join(f"{k}={caps[k]['available']}" for k in routed))
        check("and each says the program is installed and unreachable "
              "rather than missing",
              all(caps[k]["unreachable"] is True
                  and caps[k]["unreachable_reason"]
                  for k in routed if not caps[k]["missing"]),
              f"{sum(1 for k in routed if caps[k]['unreachable'])} of "
              f"{len(routed)} unreachable")
        check("the capability that needs no CCP4 program is unaffected",
              caps["inspect and check"]["available"] is True)

        # ---- Arm 2: the same tree with a POSIX script, which is enterable.
        posix_root = plant(t / "posix", "ccp4.setup-sh")
        os.environ["CCP4"] = str(posix_root)
        importlib.reload(ccp4)
        d2 = ccp4.describe()
        check("the same tree with a POSIX setup script reports enterable",
              d2["can_run_ccp4_programs"] is True
              and d2["cannot_run_reason"] is None,
              f"setup_script={d2['setup_script']}")
        check("and it reports no unsourceable script",
              d2["setup_script_unsourceable"] is None)

        # ---- Arm 3: nothing installed, which is told apart from arm 1 by
        #      its reason.
        empty = t / "empty"
        empty.mkdir(exist_ok=True)
        os.environ["CCP4"] = str(empty)
        os.environ["PATH"] = str(empty)
        importlib.reload(ccp4)
        d3 = ccp4.describe()
        # `root()` searches the conventional install locations after $CCP4
        # and $PATH, by design, so on a machine that has a CCP4 installation
        # the absent-installation state cannot be produced by environment
        # alone. Reporting that as a failure would fault correct discovery.
        if d3["ccp4_root"] not in (None, str(empty)):
            not_exercised(
                "an absent installation gives a different reason from an "
                "unenterable one",
                f"this machine has a real installation at "
                f"{d3['ccp4_root']}, which the conventional-location search "
                f"finds whatever $CCP4 and $PATH are set to, so the absent "
                f"state could not be produced")
        else:
            check("an absent installation gives a different reason from an "
                  "unenterable one",
                  d3["can_run_ccp4_programs"] is False
                  and d3["cannot_run_reason"] != d["cannot_run_reason"],
                  (d3["cannot_run_reason"] or "")[:60])

    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(ccp4)
        tmp.cleanup()

    print(f"\n  {n - len(fails)} of {n} controls pass"
          + (f", and {len(skipped)} could not be exercised on this machine"
             if skipped else ""))
    for line in skipped:
        print(f"    NOT EXERCISED  {line}")
    if fails:
        print("    FAILED: " + "; ".join(fails))
    print("  WHAT THIS DOES NOT ESTABLISH: that CCP4 works, or does not "
          "work, on Windows. It establishes what this package DECIDES when "
          "an installation can only be entered through a batch file, and "
          "that it refuses rather than attempting a route it has no way to "
          "take. No Windows machine was available to run the suite itself.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
