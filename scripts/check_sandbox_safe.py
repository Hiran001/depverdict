# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every suite passes in a copy of exactly what the scan copies.

The coverage scan runs each suite in a sandbox that holds the input
directories (`depverdict`, `tests`, `scripts`, `bench`, `refs`) and the
regular files at the repository root whose names do not start with a
dot. The bulk directories under `bench/` are left out or linked, and
everything else is absent, for example `.venv` and `paper/`. A suite
that reads something outside that set fails on an unmutated copy, the
scan's baseline refuses, and the scan yields no figure.

Running a suite from another working directory does not reproduce the
sandbox, because the whole tree is still present. This gate builds the
sandbox from the scan's own definitions and runs every standalone suite
in it, or the suites named on the command line.

A suite exit status of 0, 2 (a control could not run) or 3 (its cohort
is absent) is accepted. A suite that runs past 240 s here is reported
as slow and is not judged: the gate asks whether a suite can start in
the sandbox. The slow suite is then killed together with every process
it started. A suite named on the command line and absent from the
sandbox is printed as absent and is not counted either.

Exit: 0 every suite is sandbox-safe, 1 at least one would void the
scan.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

# Derived from this file's location rather than written out, so the
# source names no machine.
ROOT = pathlib.Path(__file__).resolve().parents[1]
#: The coverage record's own control reads the artefact the scan
#: writes, so before a scan it exits 1 here whatever the sandbox holds.
#: It is excluded for that reason: the scan rewrites the record and the
#: control then runs against it.
SELF_REFERENTIAL = {"test_mutation_coverage_record.py"}

# Every standalone suite is found by globbing `tests/`, so a suite
# added later is covered without being listed.
SUITES = sys.argv[1:] or sorted(
    q.name for q in (ROOT / "tests").glob("test_*.py")
    if q.name not in SELF_REFERENTIAL)

with tempfile.TemporaryDirectory() as td:
    box = pathlib.Path(td) / "box"
    box.mkdir()
    # The sandbox is built from the scan's own definitions (`BULK`,
    # `LINK`, `root_files`) rather than from a second description of
    # it, so this gate and the scan agree on what a suite can read: the
    # input directories, the root files and the linked bench
    # subdirectories.
    sys.path.insert(0, str(ROOT))
    from bench import measure_mutation_coverage as MC

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    for d in ("depverdict", "tests"):
        shutil.copytree(ROOT / d, box / d, ignore=ignore)
    for extra in ("scripts", "bench", "refs"):
        if (ROOT / extra).exists():
            shutil.copytree(
                ROOT / extra, box / extra,
                ignore=shutil.ignore_patterns(
                    *getattr(MC, "BULK", ()), "__pycache__", "*.pyc",
                    "*.pyo"))
    for linked in getattr(MC, "LINK", ()):
        src = ROOT / "bench" / linked
        if src.exists():
            (box / "bench" / linked).symlink_to(
                src, target_is_directory=True)
    for q in MC.root_files():
        shutil.copy2(q, box / pathlib.Path(q).name)
    print(f"  sandbox holds: {sorted(p.name for p in box.iterdir())}")

    # The suites run in parallel to shorten the gate. Several boxes are
    # used rather than one shared directory, so that suites running in
    # parallel do not all write into the same tree. The prepared box is
    # copied once per worker (at most 8, one fewer than the CPU count),
    # and a suite runs in the box selected by its position in the suite
    # list modulo the number of boxes.
    import concurrent.futures as _cf
    import os as _os
    workers = max(1, min(8, (_os.cpu_count() or 2) - 1))
    boxes = [box]
    for w in range(1, workers):
        b2 = pathlib.Path(td) / f"box{w}"
        shutil.copytree(box, b2, symlinks=True)
        boxes.append(b2)
    print(f"  {workers} worker(s), one box each")

    def _one(job):
        idx, name = job
        mybox = boxes[idx % len(boxes)]
        q = mybox / "tests" / name
        if not q.is_file():
            return name, None, "ABSENT from the sandbox", ""
        # At the time limit the suite and every process it started are
        # killed, REFMAC included (`run_in_own_session`).
        try:
            r = MC.run_in_own_session([sys.executable, "-I", str(q)],
                                      timeout=240, cwd=str(mybox))
        except subprocess.TimeoutExpired:
            # A slow suite is not an unsafe one. The scan allows each
            # suite far longer. This gate asks only whether it can start.
            return name, None, "slow here, not judged", ""
        return (name, r.returncode, None,
                ((r.stdout or "") + (r.stderr or "")).strip())

    bad = []
    results = []
    with _cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(_one, list(enumerate(SUITES))):
            results.append(out)
    # Printed in suite order rather than completion order, so two runs
    # of this gate give comparable output.
    order = {n: i for i, n in enumerate(SUITES)}
    for name, code, note, text in sorted(results, key=lambda t: order[t[0]]):
        if code is None:
            print(f"    {name:38s} {note}")
            continue
        ok = code in (0, 2, 3)
        print(f"    {name:38s} exit {code}  "
              f"{'ok' if ok else 'FAILS UNMUTATED'}")
        if not ok:
            bad.append(name)
            for ln in text.splitlines()[-3:]:
                print(f"        {ln[:92]}")
print(f"\n  {len(bad)} suite(s) would void the scan")
sys.exit(1 if bad else 0)
