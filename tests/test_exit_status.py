#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The exit status carries the coverage, not only the findings.

Anything downstream of the command line acts on the exit status and not
on the verdict string, so a status that ignored coverage would let
`depverdict model.cif && upload` proceed over a package whose checks could
not run: the absence of a finding would be read as a pass.

The codes:
  0  nothing to fix and coverage was complete
  1  a BLOCKER or a REQUIRED, or a WARNING under --strict
  2  the program could not run
  3  INCOMPLETE

Each is asserted in both directions. A control that only shows a failing
input fail cannot tell a working rule from a program that always returns
non-zero, so the complete package is asserted to return 0 in the same run.

Everything here uses the synthetic package that `tests/make_synthetic.py`
generates, so the control needs no experimental data.

Not assessed: the MCP server, which returns text and has no exit status,
and the WARNING paths, which the synthetic package does not exercise.

Run: ./.venv/bin/python -I tests/test_exit_status.py
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
S = HERE / "synthetic"
results = []

sys.path.insert(0, str(HERE))
# The flags under which `run` and the premise start a child, and the
# premise itself, are held in `child_interpreter`, shared with every suite
# that starts the package in a child. `-I` is not usable for them: it
# implies `-E` and `-P`, so neither the package directory nor PYTHONPATH
# reaches the child's `sys.path`, and with the package installed editable
# the child resolves `depverdict` to the installed tree rather than to the
# tree under test.
from child_interpreter import CHILD_FLAGS, premise_failure   # noqa: E402


def _premise() -> None:
    """Refuse to report a status unless the child imports this tree.

    A child that imports another copy of the package returns a status
    describing that copy, and the two cannot be told apart from the
    status. The suite then could not run, and exits 2.
    """
    why = premise_failure(PKG)
    if why:
        print(f"  {why}, so every status below would describe it.\n"
              f"NOT A PASS: this control did not run, which is not a pass.")
        raise SystemExit(2)


def run(args: list) -> int:
    """Drive the command line in a child, against the tree this file is in."""
    _premise()
    return subprocess.run(
        [sys.executable, *CHILD_FLAGS, "-m", "depverdict.cli", *args],
        capture_output=True, text=True, cwd=str(PKG)).returncode


def check(name: str, got, want) -> None:
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: exit {got}, expected {want}")


def main() -> int:
    model, sf = S / "synthetic.cif", S / "synthetic.mtz"
    notes = S / "synthetic_notes.md"
    missing = [str(f) for f in (model, sf, notes) if not f.exists()]
    ref = S / "synthetic_reference.fasta"
    maps = S / "synthetic_maps.mtz"
    for extra in (ref, maps):
        if not extra.is_file():
            missing = list(missing) + [extra.name]
    if missing:
        print(f"the synthetic fixture is incomplete: {missing}. Generate it "
              f"with tests/make_synthetic.py.\nNOT A PASS: this control did "
              f"not run, which is not a pass.")
        return 2

    # Coverage incomplete and nothing to fix: the case the status has to
    # carry, because a shell chain acts on the status alone.
    check("no accompanying text, so two checks cannot run",
          run([str(model), "--sf", str(sf)]), 3)
    check("the same, under --strict",
          run([str(model), "--sf", str(sf), "--strict"]), 3)
    # A finding to fix outranks a gap in coverage. Offered with no
    # reflection file this package reports a BLOCKER as well as UNCHECKED
    # findings, and the verdict reads NOT READY, so 1 is correct and 3
    # would understate.
    check("a BLOCKER and a coverage hole together, the BLOCKER wins",
          run([str(model)]), 1)
    # The converse. Without it the control cannot distinguish a working
    # rule from a program that refuses everything.
    #
    # A complete package includes the construct's sequence.
    # `entity.reference_sequence` declares it as a requirement, so a run
    # without one has an unmet requirement and is INCOMPLETE by the same
    # rule that makes a run without reflections incomplete: a deposition
    # whose sequence was compared against nothing has not been fully
    # checked.
    #
    # A complete package reads clean only where every requirement can be
    # met, and the Chemical Component Dictionary is one this control cannot
    # supply with a flag. Without it a check is UNCHECKED and the status
    # is 3, so the premise cannot be constructed and the arm is NOT RUN
    # rather than a failure.
    from depverdict.ligand.ccd import find_ccd
    if find_ccd() is None:
        print("  NOT RUN  the complete package, nothing to fix\n"
              "             this machine has no Chemical Component "
              "Dictionary, so no package here is complete")
    else:
        check("the complete package, nothing to fix",
              run([str(model), "--sf", str(sf), "--notes", str(notes),
                   "--reference-sequence", str(ref), "--maps", str(maps)]),
              0)
    check("and without the reference it is INCOMPLETE, not clean",
          run([str(model), "--sf", str(sf), "--notes", str(notes),
               "--maps", str(maps)]), 3)
    check("and without the maps it is INCOMPLETE too",
          run([str(model), "--sf", str(sf), "--notes", str(notes),
               "--reference-sequence", str(ref)]), 3)
    check("a model that does not exist",
          run([str(S / "no_such_file.cif")]), 2)

    # Two actions in one invocation. The branches are tried in order and
    # the first that matches returns, so without a refusal
    # `--triage --fix-geometry` would run the triage and exit 0 without
    # applying anything. A second action is refused.
    check("two actions at once are refused",
          run([str(model), "--triage", "--fix-geometry"]), 2)
    check("and so are two writing actions",
          run([str(model), "--fix-rotamers", "--fix-ligands", "ops.json"]),
          2)
    # The converse, so that the rule is not satisfied by refusing
    # everything: a reporting form and its writing form are one action,
    # the documented way to apply what was just proposed. The run fails
    # here for want of an output directory, with status 2, so the pairing
    # is asserted on the message rather than on the status.
    _premise()
    r = subprocess.run([sys.executable, *CHILD_FLAGS, "-m", "depverdict.cli",
                        str(model), "--geometry", "--fix-geometry"],
                       capture_output=True, text=True, cwd=str(PKG))
    check("a reporting form and its writing form are one action",
          "separate actions" not in (r.stderr or ""), True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: the MCP server, which returns text "
          "and has no exit status; any caller reading the verdict string "
          "instead of the status; and the WARNING paths, which the "
          "synthetic package does not exercise.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
