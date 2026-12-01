#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Negative controls for `verify_cohort_fetch.py`.

The gate decides, from the fetch record and the files on disk, whether any
figure may be drawn from the Cohort A fetch. These controls establish that
it can refuse. The real artefact must be accepted. Each case below then
mutates a copy of the artefact, points the gate at the real download
directory, and must be refused with a message that names the fault.

Exit 0 when the real artefact is accepted and every mutation is refused, 1
otherwise. With no artefact: NOT A PASS, exit 2, because nothing was
compared.

Usage: python3 -I bench/check_cohort_gate.py
"""
from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
GATE = HERE / "verify_cohort_fetch.py"
ART = HERE / "cohort_fetch.json"
FILES = HERE / "cohort_files"

# (name, mutation, the substring the refusal must name)
CASES = [
    ("the model count disagrees with the filesystem",
     lambda d: d.update(usable=d["usable"] - 7), "usable model"),
    ("the structure-factor count disagrees with the filesystem",
     lambda d: d.update(structure_factors_usable=199), "structure "),
    ("the run was made without --with-sf",
     lambda d: d.update(structure_factors_requested=False), "--with-sf"),
    ("the run is incomplete against its own selection",
     lambda d: d.update(selected=d["selected"] + 40), "incomplete"),
    ("a structure-factor download ERROR is present, not just an absence",
     lambda d: d["structure_factors_states"].update({"http_error": 3}),
     "download error"),
    ("an entry carries no recorded outcome",
     lambda d: [d["per_entry"].pop(k) for k in list(d["per_entry"])[:5]],
     "per-entry row"),
    ("a structure-factor outcome is missing for some entry",
     lambda d: [d["structure_factors_per_entry"].pop(k)
                for k in list(d["structure_factors_per_entry"])[:3]],
     "structure-factor row"),
]


def run(artefact: pathlib.Path):
    r = subprocess.run([sys.executable, "-I", str(GATE),
                        "--artefact", str(artefact), "--files", str(FILES)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def main() -> int:
    if not ART.exists():
        print(f"  no artefact at {ART}; nothing to control.")
        print("NOT A PASS: nothing was compared.")
        return 2
    base = json.loads(ART.read_text())
    problems = []

    code, out = run(ART)
    if code != 0:
        problems.append(f"the gate refuses the real artefact (exit {code}), "
                        f"so the controls below say nothing")
        print(out)

    with tempfile.TemporaryDirectory() as td:
        for name, mutate, must_say in CASES:
            d = copy.deepcopy(base)
            mutate(d)
            p = pathlib.Path(td) / "mutated.json"
            p.write_text(json.dumps(d))
            code, out = run(p)
            ok = code != 0 and must_say in out
            print(f"  [{'refused' if ok else 'ACCEPTED'}] {name}")
            if not ok:
                why = (f"did not name {must_say!r} in its refusal"
                       if code else "was ACCEPTED")
                problems.append(f"{name!r}: exit {code}, {why}")

    print()
    if problems:
        for x in problems:
            print(f"  FAILED: {x}")
        return 1
    print(f"  the gate accepts the real artefact and refuses all "
          f"{len(CASES)} mutations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
