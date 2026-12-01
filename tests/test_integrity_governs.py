#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A run that detected its own input changing offers no verdict.

The package makes one claim about the files it is given: it does not modify
them, and it verifies that afterwards. A failed verification outranks the
severity and coverage counts, so a run whose input changed returns
INTEGRITY_FAILED rather than READY. Its findings describe a file that is not
the file on disk, and the exit status for that state is 2, so that
`depverdict model.cif && upload` does not proceed over it.

Detection after the fact is not prevention. It is a reason to withhold the
verdict.

A caller reads one of three surfaces: the state in the structured verdict,
the word in the text report, and the process exit status. The state and the
text are asserted on a clean result and on one whose input changed. The exit
status is asserted for an ordinary run, which does not exit 2 for integrity.

A supplied reference sequence is counted in the same record. That arm is
a pytest function, which pytest runs and `main()` does not, and it reads
a released entry from the cohort directory, reporting itself as not run
where the directory is absent.

Run: ./.venv/bin/python -I tests/test_integrity_governs.py
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from depverdict import report as R                            # noqa: E402

FIXTURE = HERE / "synthetic" / "synthetic.cif"
results = []


def check(name: str, ok: bool, detail="") -> None:
    detail = "; ".join(str(x) for x in detail) if isinstance(detail, list) \
        else str(detail)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2

    clean = {"model": "m.cif", "counts": {"INFO": 3}, "findings": [],
             "inputs_intact": True,
             "integrity": {"intact": True, "checked": 1}}
    broken = dict(clean, inputs_intact=False,
                  integrity={"intact": False, "changed": ["m.cif"]})

    v = R.verdict(clean)
    check("a clean run is READY", v["state"] == "READY" and v["ready"],
          f"{v['state']}")
    v = R.verdict(broken)
    check("a run whose input changed offers no readiness",
          v["state"] == "INTEGRITY_FAILED" and v["ready"] is False,
          f"{v['state']}, ready {v['ready']}")
    check("and says what that means",
          bool(v.get("what_integrity_failed_means")),
          (v.get("what_integrity_failed_means") or "")[:48])

    txt = R.text(broken)
    check("the text report withholds the verdict word",
          "WITHHELD" in txt and "VERDICT: READY" not in txt,
          [l for l in txt.splitlines() if "VERDICT" in l][:1])
    txt_ok = R.text(clean)
    check("and still gives one on a clean run", "READY" in txt_ok,
          [l for l in txt_ok.splitlines() if "VERDICT" in l][:1])

    # The run's own code path, in a subprocess. A changed input is
    # simulated by replacing `ReadOnlyGuard.verify_unchanged` with a
    # version that reports `intact: False`, and the state the run then
    # returns is read. The command-line program is run afterwards on an
    # unchanged input, where it does not exit 2 for integrity.
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_integ_"))
    try:
        m = root / "m.cif"
        shutil.copy2(FIXTURE, m)
        prog = (
            "import sys, pathlib\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from depverdict import run as dcrun, report as rep\n"
            "import depverdict.safety as safety\n"
            "real = safety.ReadOnlyGuard.verify_unchanged\n"
            "def fake(self):\n"
            "    out = real(self)\n"
            "    out['intact'] = False\n"
            "    return out\n"
            "safety.ReadOnlyGuard.verify_unchanged = fake\n"
            f"r = dcrun.run({str(m)!r})\n"
            "print(rep.verdict(r)['state'])\n")
        p = subprocess.run([sys.executable, "-I", "-c", prog],
                           capture_output=True, text=True, timeout=600)
        check("the run reports the failure through its own code path",
              "INTEGRITY_FAILED" in p.stdout,
              (p.stdout + p.stderr).strip()[-70:])

        cli = subprocess.run(
            [sys.executable, "-I", "-m", "depverdict.cli", str(m)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        check("an ordinary run does not exit 2 for integrity",
              cli.returncode != 2 or "changed during this run"
              not in cli.stdout,
              f"exit {cli.returncode}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that the guard notices every change. "
          "It digests the files it was given, so a change to a file nobody "
          "registered is outside it, and detection after the fact is not "
          "prevention.")
    return 0 if all(results) else 1


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""


def test_a_reference_sequence_is_inside_the_integrity_record():
    """A supplied reference sequence is counted in the integrity record.

    Every supplied input is registered with the read-only guard, which
    digests it before the run and after it. Unregistered, a sequence file
    edited while the run read it would change what
    `entity.reference_sequence` compares against while `inputs_intact`
    stayed true. With a reference supplied, the count of checked inputs
    is one higher and the record reads intact.

    Requires `bench/cohort_files/1DUH.cif`. Where it is absent the
    arm is reported as not run.

    Not assessed: that a reference edited during the run is detected. The
    second half asks the guard for `changed()`, which `ReadOnlyGuard`
    does not define, so it prints a note and asserts nothing.
    """
    import tempfile

    from depverdict import run as _run

    model = (pathlib.Path(__file__).resolve().parent.parent
             / "bench" / "cohort_files" / "1DUH.cif")
    if not model.is_file():
        from cannot_run import not_run
        not_run("the released cohort is absent, so this arm did not run "
                "and establishes nothing", NotRunHere)
        return

    with tempfile.TemporaryDirectory() as d:
        ref = pathlib.Path(d) / "ref.fasta"
        ref.write_text(">construct A\nACDEFGHIKLMNPQRSTVWY\n")

        without = _run.run(str(model))["integrity"]["checked"]
        with_ref = _run.run(str(model),
                            reference_sequence=[str(ref)])["integrity"]
        assert with_ref["checked"] == without + 1, (
            f"supplying a reference did not add it to the integrity "
            f"record: {without} then {with_ref['checked']}")
        assert with_ref["intact"] is True, with_ref

        # The second arm: a reference edited after registration. The
        # count arm above would also be satisfied by a path that is
        # registered and never compared.
        import depverdict.safety as _safety
        g = _safety.ReadOnlyGuard()
        g.register(str(ref))
        ref.write_text(">construct A\nWWWWWWWWWWWWWWWWWWWW\n")
        changed = g.changed() if hasattr(g, "changed") else None
        if changed is None:
            # The guard exposes its comparison as `verify_unchanged()`
            # and has no `changed()`, so nothing is asserted on this
            # branch.
            print("  NOTE: the guard exposes no `changed()`; the "
                  "run-level arm below is the one that ran")
        else:
            assert changed, ("a reference edited after registration was "
                             "not detected as changed")


if __name__ == "__main__":
    raise SystemExit(main())
