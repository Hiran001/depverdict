#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is one check's kill reproducible, or does the verdict move between runs?

A verdict that moves between two scans while the check and the suite are
unchanged is not a measurement of coverage, and quoting whichever scan ran
last would select the outcome. This probe repeats one (check, suite) pair
`n` times, 3 by default, and reports whether each arm gives one answer. The
default pair is `data.structure_factors_supplied` and
`tests/test_refine_end_to_end.py`.

It calls `measure_mutation_coverage.run_one`, the scan's own function, so
that the tree copy and the mutation are the scan's and not a second
implementation of them. `SUITES` is narrowed to the one suite under test,
which is the only departure from the scan and is printed.

Both arms are run, because a kill means the suite fails with the check
stubbed and passes without it. A suite that fails either way is failing
for its own reasons, and no kill credited to it is safe.

CHECK is looked up in the module named after its prefix (`data.x` in
`depverdict/checks/data.py`).

Exit 0 when both arms give one answer across the repeats, and 1 when the
baseline does not simply pass or the mutated arm varies. On a missing
input: NOT A PASS, exit 2.

    ./.venv/bin/python -I bench/probe_flipped_kill.py [n] [CHECK] [SUITE]

Writes bench/probe_flipped_kill.json.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

CHECK = "data.structure_factors_supplied"
SUITE = "tests/test_refine_end_to_end.py"


def main(argv) -> int:
    n = int(argv[0]) if argv else 3
    check = argv[1] if len(argv) > 1 else CHECK
    suite = argv[2] if len(argv) > 2 else SUITE
    if not (ROOT / suite).exists():
        print("NOT A PASS: %s is absent." % suite)
        return 2

    import measure_mutation_coverage as mmc        # noqa: E402

    fam = check.split(".", 1)[0]
    if not (ROOT / "depverdict" / "checks" / f"{fam}.py").exists():
        print("NOT A PASS: no checks module for family %r." % fam)
        return 2

    # The one departure from the scan: the suite list is narrowed to the
    # suite under test, so that a repeat runs one suite rather than the
    # whole set. Everything else is the scan's own code.
    print("narrowing SUITES from %d to [%s]" % (len(mmc.SUITES), suite))
    mmc.SUITES = [suite]

    rows = []
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="probe_flip_"))
    try:
        for i in range(n):
            for arm, mutate_it in (("baseline", False), ("mutated", True)):
                d = tmp / f"{i}_{arm}"
                d.mkdir()
                t0 = time.time()
                rec = mmc.run_one(check, fam, d, mutate_it=mutate_it)
                rows.append({"run": i + 1, "arm": arm,
                             "status": rec.get("status"),
                             "killed_by": rec.get("killed_by", []),
                             "could_not_run":
                                 rec.get("suites_that_could_not_run", []),
                             "seconds": round(time.time() - t0, 1)})
                print("  run %d %-8s %-12s killed_by=%s could_not_run=%s "
                      "%6.1fs"
                      % (i + 1, arm, rec.get("status"),
                         rec.get("killed_by"),
                         rec.get("suites_that_could_not_run"),
                         rows[-1]["seconds"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out = {"generator": str(pathlib.Path(__file__).resolve().relative_to(ROOT)),
           "check": check, "suite": suite, "repeats": n,
           "note": "SUITES narrowed to the one suite; run_one is the "
                   "scan's own function and is otherwise unmodified",
           "rows": rows}
    base = {r["status"] for r in rows if r["arm"] == "baseline"}
    mut = {r["status"] for r in rows if r["arm"] == "mutated"}
    out["baseline_statuses"] = sorted(base)
    out["mutated_statuses"] = sorted(mut)
    (HERE / "probe_flipped_kill.json").write_text(
        json.dumps(out, indent=1) + "\n")

    print()
    print("baseline: %s" % ", ".join(sorted(base)))
    print("mutated : %s" % ", ".join(sorted(mut)))
    print("wrote probe_flipped_kill.json")
    print()
    if base != {"SURVIVED"}:
        print("READING: on an UNMUTATED copy the suite does not simply "
              "pass (%s), so it cannot establish anything about the "
              "mutation. Every kill it has been credited with is unsafe, "
              "not only this one." % ", ".join(sorted(base)))
        return 1
    if len(mut) != 1:
        print("READING: the baseline is stable and the mutated arm is "
              "NOT (%s across %d repeats), so the kill is present on some "
              "runs and absent on others. This row is UNDECIDED and must "
              "not be reported as either verdict."
              % (", ".join(sorted(mut)), n))
        return 1
    print("READING: both arms give one answer across %d repeat(s), "
          "baseline %s and mutated %s. This pair is reproducible in this "
          "environment, so a verdict that differs between two scans has "
          "another cause, which this probe does not identify."
          % (n, ", ".join(sorted(base)), ", ".join(sorted(mut))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
