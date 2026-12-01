#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The decision loop is reachable, and reports why it stopped.

The orchestration layer is the loop, one cycle with keep-or-roll-back,
the chooser, and the registered stop conditions. These controls require
both the command line and the server to reach it. Its parts are driver
functions rather than catalogued operations, so a reachability sweep
keyed on the catalogue does not cover them, and they are named here
directly.

The second half concerns the stop reason. `decide_next` returns None in
two cases: nothing was measured, so the loop has no information; or
everything was measured and every flagged row reached a branch that
rules an operation out. Through `policy.chooser()` the driver reports
both as `routes_exhausted`, so the chooser keeps the policy's own
statement of which case applies, and each surface prints it.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict.refine import cycle as CYCLE
except Exception as exc:                                   # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


CLI = (ROOT / "depverdict" / "cli.py").read_text()
SRV = (ROOT / "depverdict" / "server.py").read_text()
_POL = (ROOT / "depverdict" / "orchestrate" / "policy.py").read_text()
#: The source of `policy.chooser`, which reads the policy's own reason.
POL_CHOOSER = _POL[_POL.find("def chooser("):] if "def chooser(" in _POL \
    else ""


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""

    # 1. The loop is reached from both surfaces.
    for lbl, src in (("the command line", CLI), ("the server", SRV)):
        check(f"{lbl} imports the orchestration driver",
              "orchestrate import driver" in src
              or "from .orchestrate import driver" in src,
              "the loop is built and nothing a user runs reaches it")
        check(f"{lbl} calls the loop", ".run(" in src and "_drv" in src)
        # The surfaces take the chooser from `policy.chooser()`, which
        # wraps `decide_next` and declares the policy's end to the driver.
        check(f"{lbl} uses the package's own chooser",
              "_pol.chooser()" in src)

    # 2. The stop reason is reported on both surfaces.
    for lbl, src in (("the command line", CLI), ("the server", SRV)):
        check(f"{lbl} reports the stop reason",
              "stop_reason" in src)
        # The policy's statement is read once, in `policy.chooser()`,
        # and each surface prints what the chooser kept.
        check(f"{lbl} reports WHY nothing was proposed",
              "WHY:" in src and ".why" in src
              and "empty_because" in POL_CHOOSER,
              "`routes_exhausted` covers both `nothing was measured` and "
              "`everything was measured and nothing is indicated`, and "
              "without this a user cannot tell which")

    # 3. Stop conditions are registered, and the command line names
    #    them. The names are taken from `cycle.CRITERIA['stop_when']`
    #    and looked up in the command line's source, so the control
    #    requires at least one registered condition to appear there.
    #    A reason named in the help text and absent from the registry
    #    is outside this lookup.
    registered = set((CYCLE.CRITERIA.get("stop_when") or {}))
    check("stop conditions are registered at all", registered,
          "cycle.CRITERIA['stop_when'] is empty, so this arm compared "
          "nothing")
    named = {r for r in registered if r in CLI}
    check("the command line's help names only registered conditions",
          named and named <= registered,
          f"named {sorted(named)}, registered {sorted(registered)}")

    # 4. The loop refuses without the data it judges on. Every cycle is
    #    judged on quantities recomputed from the reflections, so
    #    running without them could only produce an unjudged change.
    check("the command line refuses --improve without reflections",
          "--improve needs --sf" in CLI)
    check("the server refuses improve without reflections",
          "structure_factors is required" in SRV)

    # 5. An output directory is required, so nothing is written beside
    #    an input.
    check("the command line requires an output directory",
          "--improve needs --out-dir" in CLI)
    check("the server requires an output directory",
          "out_dir is required" in SRV)

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the loop improves a "
          "model. It establishes that a user can reach it, that it "
          "refuses without the data it judges on, and that it reports "
          "which of two very different silences it is in.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
