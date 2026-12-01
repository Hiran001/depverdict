#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Mutation controls: the reflection suite fails when the reader is changed.

A control that passes whatever the code does establishes nothing about it.
This script changes the reflection reader on purpose and requires the
reflection suite to fail.

Each mutation below is written over `depverdict/run.py` in turn, the controls
are run, and the original text is restored. A mutation that survives names a
line that no control depends on.

Defensive branches are declared. One postcondition cannot be reached while
the line above it runs, so removing it alone changes no result and no
control can be written for it on its own. It is listed in `DEFENSIVE` with
that reason, and the pair is mutated together to show that the two lines are
load-bearing between them. The output distinguishes a branch that cannot be
reached from one that no control checks.

Run: python3 -I tests/mutate_reflections.py
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUN = ROOT / "depverdict" / "run.py"
PYBIN = str(ROOT / ".venv" / "bin" / "python")
TEST = str(ROOT / "tests" / "test_reflections.py")

# (name, old, new) applied one at a time. Each must be caught.
MUTATIONS = [
    ("update_reso removed, so the resolution is nan",
     "        mtz.update_reso()", "        pass  # mutated"),
    ("the structure-factor mmCIF route removed",
     "        blocks = gemmi.as_refln_blocks(gemmi.cif.read(str(path)))",
     "        raise ValueError('mutated: route removed')"),
    ("the reflection-count postcondition removed",
     "        if mtz.nreflections <= 0:", "        if False:"),
    ("the unit-cell postcondition removed",
     "        if not mtz.cell.is_crystal():", "        if False:"),
    ("the MTZ attempt's error is discarded, so a failure to read looks "
     "like an absence",
     '        errors.append(f"as MTZ: {type(e).__name__}: {e}"[:200])',
     "        pass  # mutated"),
]

# Declared unreachable, with the reason. Each is paired below.
DEFENSIVE = [
    ("the resolution postcondition removed on its own",
     "        if res is None or math.isnan(res) or res <= 0:",
     "        if False:",
     "unreachable while update_reso runs: with the range populated no "
     "input produces a nan, so no control can distinguish its presence"),
]

# Mutations applied together. Each set must be caught.
PAIRS = [
    ("update_reso and the resolution postcondition, together",
     [("        mtz.update_reso()", "        pass  # mutated"),
      ("        if res is None or math.isnan(res) or res <= 0:",
       "        if False:")]),
]


def run_controls() -> bool:
    """True if the controls failed, that is, exited non-zero."""
    r = subprocess.run([PYBIN, "-I", TEST], capture_output=True, text=True)
    return r.returncode != 0


def apply(orig: str, edits) -> str:
    out = orig
    for old, new in edits:
        if old not in out:
            raise AssertionError(f"anchor not present in run.py: {old!r}")
        out = out.replace(old, new, 1)
    return out


def main() -> int:
    orig = RUN.read_text()
    problems = []
    try:
        for name, old, new in MUTATIONS:
            try:
                RUN.write_text(apply(orig, [(old, new)]))
            except AssertionError as e:
                problems.append(f"{name}: {e}")
                continue
            caught = run_controls()
            print(f"  [{'caught  ' if caught else 'SURVIVED'}] {name}")
            if not caught:
                problems.append(f"{name}: every control still passed, so "
                                f"nothing depends on that line")

        for name, edits in PAIRS:
            try:
                RUN.write_text(apply(orig, edits))
            except AssertionError as e:
                problems.append(f"{name}: {e}")
                continue
            caught = run_controls()
            print(f"  [{'caught  ' if caught else 'SURVIVED'}] {name}")
            if not caught:
                problems.append(f"{name}: a pair declared load-bearing "
                                f"between them is not")

        print()
        for name, old, new, why in DEFENSIVE:
            try:
                RUN.write_text(apply(orig, [(old, new)]))
            except AssertionError as e:
                problems.append(f"{name}: {e}")
                continue
            caught = run_controls()
            print(f"  [declared] {name}")
            print(f"             {why}")
            if caught:
                problems.append(
                    f"{name}: declared unreachable, but a control CAUGHT "
                    f"it. The declaration is wrong and should be removed, "
                    f"or the control is testing something else")
    finally:
        RUN.write_text(orig)

    print()
    if problems:
        for p in problems:
            print(f"  FAILED: {p}")
        return 1
    print(f"  {len(MUTATIONS)} single mutation(s) and {len(PAIRS)} paired "
          f"mutation(s) caught; {len(DEFENSIVE)} branch(es) declared "
          f"unreachable and verified to be so.")
    print("  WHAT THIS DOES NOT ESTABLISH: that the reader is correct. It "
          "establishes that its controls would notice these changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
