#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The AceDRG defect classifier, against real AceDRG output.

`depverdict/ligand/acedrg_defects.py` has its own self-test over synthetic
logs, which covers the matching logic. That self-test does not show whether
the classifier still matches what an installed AceDRG prints: a release that
words its messages differently would leave every synthetic arm passing.

This control therefore runs AceDRG on five small public molecules and
requires a verdict for each. The first two are ten-atom molecules that
differ by one atom:

    CC1(CC1)c1ccccn1             2-(1-methylcyclopropyl)pyridine: AceDRG
                                 fails, and the failure is typed as the defect
    CC1(CC1)c1ccccc1             the benzene analogue: a dictionary is
                                 written, and the classifier reports the
                                 silent form of the defect
    NC1(CC1)c1ccccn1             a dictionary is written with one torsion
                                 restraint 179.2 degrees from its own
                                 coordinates, and the success path reports it
    CS(=O)(=O)NC1(CCC1)c1ccccn1  a four-membered ring: no defect, no warning
    C1CC1                        raises the degenerate-torsion message and is
                                 unaffected: the false-positive control

The degenerate-torsion message alone is not evidence of the defect. Measured
across 15 runs, 9 of 9 molecules with a three-membered ring raise the message
and 14 of 14 still wrote a dictionary. Cyclopropane is the fixture for this:
a classifier keyed on the message would accuse it.

Exit status: 0 pass, 1 fail, 2 could not run. Without CCP4 this returns 2
rather than 0, because the synthetic arms live in the module's own self-test
and what is established here is agreement with an installed AceDRG.

Four of the five fixtures are required to build and one to fail, and whether
a fixture builds is a property of the installed AceDRG rather than of the
classifier. Where a fixture that must build produces no dictionary, the arms
that need it are recorded as NOT RUN, each named, and the exit status is 2.
Status 1 is reserved for a disagreement between the classifier and output it
was given, and 1 takes precedence over 2 when both occur. The output-file
postcondition in `depverdict/ligand/restraints.py` is what turns an AceDRG that
exits zero and writes nothing into a reported build failure. The AceDRG and
RDKit versions are read from the program and printed, so that a reading
taken on one host can be compared with another's.

Run: ./.venv/bin/python -I tests/test_acedrg_defect.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CRASHES = "CC1(CC1)c1ccccn1"
SUCCEEDS = "CC1(CC1)c1ccccc1"
#: Writes a dictionary, exits 0, and stores `const_1 C5 C4 N2 C8` restrained
#: to 180 degrees with zero esd where the coordinates in the same file
#: measure -0.8. The silent arm of the same defect.
SILENT = "NC1(CC1)c1ccccn1"
#: A four-membered ring with the same substitution. Its torsion positions
#: and serial numbers agree throughout, so it must not be warned about.
UNAFFECTED = "CS(=O)(=O)NC1(CCC1)c1ccccn1"
#: Raises the degenerate-torsion message three times and is unaffected,
#: because nothing is looked up afterwards in a shifted region. This is the
#: false-positive fixture: keying on that message alone would accuse it.
DEGENERATE_BUT_FINE = "C1CC1"

results = []
unestablished = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def not_run(what: str, why: str) -> None:
    """An arm whose fixture this AceDRG build did not produce.

    Kept apart from `check` so that a reader is not sent to the classifier
    for something the classifier was never shown. It is not a pass either:
    every entry here is named in the summary and takes the exit status to 2,
    which this project's standalone-control contract reads as could-not-run
    and reports as a skip with this output attached.
    """
    unestablished.append(what)
    print(f"  NOT RUN  {what}: {why}")


def build_state(work_dir: pathlib.Path, mon: str, exc: Exception) -> str:
    """What the installed AceDRG left behind for a fixture that did not build.

    Read from the directory rather than inferred from the exception, because
    the state the output-file postcondition exists to catch is exit zero with
    no dictionary, and only the directory distinguishes that from a non-zero
    exit. The classifier's verdict on whatever was written is reported as the
    one piece of evidence available about this build.
    """
    from depverdict.ligand import acedrg_defects
    produced = work_dir / f"{mon}.cif"
    try:
        verdict = acedrg_defects.classify(work_dir, mon)["verdict"]
    except Exception as e:                                   # noqa: BLE001
        verdict = f"unreadable ({type(e).__name__})"
    return (f"{type(exc).__name__}; {produced.name} "
            f"{'present' if produced.is_file() else 'absent'}; "
            f"classify() of what was written says {verdict}; "
            f"{str(exc)[:160]}")


def versions() -> str:
    """The AceDRG and RDKit versions, as the program states them.

    Which fixtures a build produces is the observation this control makes
    when one of them fails to build, so the reading is reported with the
    version it was taken on. Returns a reason instead of raising when the
    banner cannot be read, so a version that cannot be established is
    reported as unknown rather than left out.
    """
    try:
        from depverdict import ccp4
        proc, _ = ccp4.run(["acedrg", "--version"], timeout=300)
        wanted = ("ACEDRG version", "RDKit version")
        found = [" ".join(line.strip(" |").split())
                 for line in (proc.stdout or "").splitlines()
                 if any(w in line for w in wanted)]
        return "; ".join(found) or "the version banner named no version"
    except Exception as e:                                   # noqa: BLE001
        return f"unknown ({type(e).__name__}: {str(e)[:80]})"


def main() -> int:
    from depverdict.ligand import acedrg_defects
    from depverdict.ligand.restraints import (AceDRGDefect, AceDRGFailed,
                                            AceDRGNotFound, generate)
    try:
        from depverdict.ligand.restraints import find_acedrg
        find_acedrg()
    except AceDRGNotFound as e:
        print(f"  acedrg is not on this machine: {e}")
        print("  NOT A PASS: nothing was run against a real AceDRG, so "
              "nothing was established about whether the classifier still "
              "matches its output. The matching logic itself is covered by "
              "depverdict/ligand/acedrg_defects.py --selftest.")
        return 2
    print(f"  acedrg reports: {versions()}")

    with tempfile.TemporaryDirectory() as td:
        work = pathlib.Path(td)

        # --- the molecule that triggers it -------------------------------
        raised = None
        try:
            generate(str(work / "bad"), smiles=CRASHES, name="LIG")
        except AceDRGDefect as e:
            raised = e
        except AceDRGFailed as e:
            check("the defect is recognised, not reported as a bad ligand",
                  False, f"plain AceDRGFailed: {str(e)[:90]}")
        except Exception as e:                               # noqa: BLE001
            check("the defect molecule raises an AceDRG error",
                  False, f"{type(e).__name__}: {str(e)[:90]}")

        if raised is not None:
            check("the defect is recognised and typed", True,
                  raised.defect.get("defect", "?"))
            check("and the depositor is told whose problem it is",
                  "NOT A PROBLEM WITH THE LIGAND" in str(raised))
            check("and is given something to reproduce it with",
                  "acedrg -i" in str(raised))
            check("and an AceDRGDefect is still catchable as AceDRGFailed, "
                  "so no existing caller breaks",
                  isinstance(raised, AceDRGFailed))
        elif not results:
            check("the defect molecule failed at all", False,
                  "it produced a dictionary, so AceDRG may be fixed here")

        # --- the one-atom contrast, which builds and is affected ---------
        try:
            r = generate(str(work / "ok"), smiles=SUCCEEDS, name="LIG")
            check("the benzene analogue still produces a dictionary", True,
                  f"{r['n_heavy_atoms_defined']} heavy atoms")
            # The benzene analogue is silently affected: its torsion
            # positions and serial numbers disagree, and its restraints
            # differ by four lines from those of a build that carries
            # the upstream fix. It is therefore required to be reported
            # as DEFECT. The false-positive arm uses a molecule that
            # raises the degenerate-torsion message and is unaffected,
            # DEGENERATE_BUT_FINE below.
            v = acedrg_defects.classify(work / "ok", "LIG")
            check("this molecule is silently affected, and is reported so",
                  v["verdict"] == "DEFECT", v["verdict"])
        except AceDRGFailed as e:
            # A fixture required to build that does not is an observation
            # about the installed AceDRG. The arms under it were shown no
            # output, so they are recorded as NOT RUN rather than as
            # failures of classify(), which gave no verdict. The same
            # applies to the three other fixtures below that must build. A
            # disagreement with output that was produced is a failure and
            # returns 1.
            not_run("the one-atom contrast, classified on its dictionary",
                    f"no dictionary for {SUCCEEDS} on this build. Two arms "
                    f"not exercised: that the benzene analogue still builds, "
                    f"and that its silent effect is reported. "
                    f"{build_state(work / 'ok', 'LIG', e)}")

        # --- the false-positive arm, on a molecule that is unaffected ----
        # Unsubstituted cyclopropane raises the degenerate-torsion message
        # three times and nothing is looked up in a shifted region, so a
        # classifier keyed on that message would accuse it.
        try:
            r = generate(str(work / "degen"), smiles=DEGENERATE_BUT_FINE,
                         name="LIG")
            v = acedrg_defects.classify(work / "degen", "LIG")
            check("a molecule that raises the degenerate torsion and is "
                  "unaffected is NOT called a defect",
                  v["verdict"] == "NO_DEFECT_SIGNATURE",
                  f"{v['verdict']}, degenerate messages seen "
                  f"{v.get('degenerate_torsions_seen')}")
            check("and it carries no defect warning",
                  "acedrg_defect_warning" not in r)
        except AceDRGFailed as e:
            not_run("the false-positive arm",
                    f"no dictionary for {DEGENERATE_BUT_FINE} on this build. "
                    f"Two arms not exercised: that a molecule which raises "
                    f"the degenerate-torsion message and is unaffected is "
                    f"NOT called a defect, and that it carries no warning. "
                    f"Whether this build's classifier can be made to accuse "
                    f"a sound molecule is therefore unmeasured here. "
                    f"{build_state(work / 'degen', 'LIG', e)}")

        # --- the silent case, which gives a depositor no error to see ----
        # This molecule writes a dictionary and exits cleanly, and one of
        # its torsion restraints sits 179.2 degrees from the geometry in
        # its own file. The success path is the only place it can be
        # reported, which is why the classifier runs on success.
        try:
            r = generate(str(work / "silent"), smiles=SILENT, name="LIG")
            check("a molecule affected silently still gets a dictionary",
                  r["n_heavy_atoms_defined"] > 0,
                  f"{r['n_heavy_atoms_defined']} heavy atoms")
            check("and the success path reports the defect",
                  r.get("acedrg_defect") == "DEFECT",
                  str(r.get("acedrg_defect")))
            check("and carries its own warning key",
                  "acedrg_defect_warning" in r)
            check("without displacing the pre-existing warning, which has "
                  "another owner in that function",
                  "warning" in r)
            # What the warning claims. The log establishes that the
            # triggering condition occurred. It does not establish that
            # this build acts on it, because a build carrying the upstream
            # fix prints the same lines from inside getTorsion. The warning
            # therefore gives a probe molecule to run and does not state
            # that the dictionary was written by an affected AceDRG. These
            # two arms assert both.
            w = r.get("acedrg_defect_warning", "")
            check("the warning gives the probe rather than asserting the "
                  "build is affected",
                  "CC1(CC1)c1ncccn1" in w, w[:80])
            check("and does not claim the dictionary was written by an "
                  "affected AceDRG",
                  "written by an AceDRG affected" not in w)
        except AceDRGFailed as e:
            not_run("the success path on the silently affected molecule",
                    f"no dictionary for {SILENT} on this build. Six arms not "
                    f"exercised: that a dictionary is written at all, that "
                    f"the success path reports DEFECT, that it carries its "
                    f"own warning key, that the pre-existing warning "
                    f"survives, and the two arms pinning what the warning "
                    f"may claim. The success path is the only one on which "
                    f"the silent case is visible, so what this build does "
                    f"with it is unmeasured here. "
                    f"{build_state(work / 'silent', 'LIG', e)}")

        # --- and an unaffected molecule gets no such warning -------------
        try:
            r = generate(str(work / "unaffected"), smiles=UNAFFECTED,
                         name="LIG")
            check("an unaffected molecule is not warned about",
                  r.get("acedrg_defect") == "NO_DEFECT_SIGNATURE"
                  and "acedrg_defect_warning" not in r,
                  str(r.get("acedrg_defect")))
        except AceDRGFailed as e:
            not_run("the unaffected molecule's clean bill",
                    f"no dictionary for {UNAFFECTED} on this build. One arm "
                    f"not exercised: that a molecule whose torsion positions "
                    f"and serial numbers agree carries neither a defect "
                    f"verdict nor a warning. "
                    f"{build_state(work / 'unaffected', 'LIG', e)}")

        # --- nothing to read is not a clean bill -------------------------
        empty = work / "nothing"
        empty.mkdir()
        v = acedrg_defects.classify(empty, "LIG")
        check("a failure with no AceDRG log gives NO_LOG, not a pass",
              v["verdict"] == "NO_LOG", v["verdict"])

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether other AceDRG failure modes "
          "exist that this classifier calls NO_DEFECT_SIGNATURE. It knows "
          "one defect. An unrecognised failure is reported as the input's "
          "problem, which is the safe direction but not always the right "
          "one.")
    if not all(results):
        # A disagreement takes precedence over a missing fixture. Both can
        # occur in one run, and the status reported is the one that says
        # output was produced and the classifier read it wrongly.
        return 1
    if unestablished:
        print(f"  {len(unestablished)} arm group(s) were NOT RUN against "
              f"this AceDRG: " + "; ".join(unestablished))
        print(f"  the build that did not supply them: {versions()}")
        print("  NOT A PASS: a fixture required to succeed produced no "
              "dictionary, so the arms above were shown no output and "
              "nothing was established about them. This is a reading of "
              "the installed AceDRG and not a disagreement with the "
              "classifier, which would have printed FAIL. The arms that "
              "did run are listed above with their results.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
