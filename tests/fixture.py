#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Read tests/refine_fixture.json and resolve its paths against this root.

The resolver is shared by every suite that reads the fixture, so that all
of them resolve its paths the same way.

Where the data is absent, `missing_inputs` names the files that are not on
disk and the caller decides, returning NOT RUN. The fixture is committed.
The cohort it names is not, because bench/cohort_files holds .cif files that
a blanket *.cif ignore rule keeps out of the repository. On a fresh clone
the paths therefore resolve and the files are absent, which is a property of
the checkout rather than of the code. A control that cannot reach its input
has established nothing and reads as neither a pass nor a failure.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "refine_fixture.json"
PATH_KEYS = ("model", "sf")


def load(kind: str = "chosen") -> dict:
    """The named fixture entry, with model and sf as absolute paths.

    `kind` is "chosen" for the refinement fixture or "chosen_for_waters" for
    the water-triage one.
    """
    if not FIXTURE.exists():
        raise SystemExit(
            f"{FIXTURE} is missing. Run tests/pick_refine_fixture.py first; "
            f"it states the selection rule and records the choice.")
    rec = json.loads(FIXTURE.read_text())
    if kind not in rec:
        raise SystemExit(
            f"{FIXTURE} carries no {kind!r} entry. Keys present: "
            f"{sorted(rec)}. Re-run tests/pick_refine_fixture.py.")
    fx = dict(rec[kind])
    for k in PATH_KEYS:
        v = fx.get(k)
        if isinstance(v, str) and v:
            q = pathlib.Path(v)
            fx[k] = str(q if q.is_absolute() else (ROOT / q))
    return fx


def missing_inputs(fx: dict) -> list[str]:
    """Which of this fixture's inputs are not on disk."""
    return [fx[k] for k in PATH_KEYS
            if isinstance(fx.get(k), str) and fx[k]
            and not pathlib.Path(fx[k]).exists()]


def not_run_lines(fx: dict, absent: list[str]) -> list[str]:
    """Lines to print when the inputs are absent: not a pass, not a failure."""
    return ([f"  NOT RUN  {fx.get('entry', '?')}: "
             f"{len(absent)} fixture input(s) are not on disk:"]
            + [f"             {a}" for a in absent]
            + ["",
               "  0 of 0 controls ran. This is NOT a pass: the path was not "
               "exercised.",
               "  The benchmark cohort is not part of the repository. Fetch "
               "it with bench/fetch_cohort.py, then re-run",
               "  tests/pick_refine_fixture.py to select against what is "
               "present."])
