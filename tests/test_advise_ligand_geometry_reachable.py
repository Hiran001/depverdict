#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The ligand-geometry decision is reachable from the command line.

This control is separate from the decision's own tests, which import its
functions directly. A decision with passing unit tests and no route from
the entry point is not available to a depositor running the tool, and only
a control that goes through the entry point distinguishes the two.

Each arm runs `python -m depverdict` as a subprocess, so nothing here passes
by importing a function the command line does not call.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_reference_disagreement import write, ATOMS, BONDS_OWN, ANGLES_OWN  # noqa: E402

PY_EXE = str(ROOT / ".venv" / "bin" / "python")
if not pathlib.Path(PY_EXE).is_file():
    PY_EXE = sys.executable

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def cli(*args, model=""):
    cmd = [PY_EXE, "-I", "-m", "depverdict"]
    if model:
        cmd.append(model)
    cmd += list(args)
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<wwPDB-validation-information>
  <Entry PDB-resolution="1.47" PDB-R="0.198" PDB-Rfree="0.234"/>
  <ModelledSubgroup chain="A" resnum="401" resname="LIG" altcode=" " icode=" ">
    <bond-outlier atom0="N1" atom1="S1" obs="1.730" z="7.59"
                  mean="1.610" stdev="0.0158"/>
    <angle-outlier atom0="C1" atom1="C2" atom2="N1" obs="111.0" z="-9.0"
                   mean="117.35" stdev="0.70"/>
  </ModelledSubgroup>
  <ModelledSubgroup chain="B" resnum="402" resname="GOL" altcode=" " icode=" ">
    <bond-outlier atom0="C1" atom1="C2" obs="1.60" z="3.2"
                  mean="1.52" stdev="0.025"/>
  </ModelledSubgroup>
</wwPDB-validation-information>
"""


def main():
    model = str(ROOT / "tests" / "synthetic" / "synthetic.cif")
    if not pathlib.Path(model).is_file():
        print(f"  COULD NOT RUN: no model fixture at {model}")
        return 2
    with tempfile.TemporaryDirectory() as td:
        rep = pathlib.Path(td) / "report.xml"
        rep.write_text(REPORT)
        own = write(td, "own.cif", ATOMS, BONDS_OWN, ANGLES_OWN)
        CAND_ATOMS = [("CA", "C"), ("CB", "C"), ("NX", "N"), ("SY", "S"),
                      ("HZ", "H")]
        CAND_BONDS = [("CA", "CB", 1.486, 0.010),
                      ("CB", "NX", 1.471, 0.009),
                      ("NX", "SY", 1.616, 0.011),
                      ("CA", "HZ", 0.970, 0.020)]
        # the full candidate: closer on the bond and on the angle
        cand = write(td, "cand.cif", CAND_ATOMS, CAND_BONDS,
                     [("CA", "CB", "NX", 117.05, 1.2)])
        # and one that declares bonds only, to prove a category it cannot
        # be compared on is declared rather than fatal
        cand_bonds_only = write(td, "cand_bonds_only.cif",
                                CAND_ATOMS, CAND_BONDS)
        ph = write(td, "placeholder.cif", ATOMS,
                   [(a, b, v, 0.2) for a, b, v, _ in BONDS_OWN])

        # 1. it refuses without its two required inputs, and says why
        rc, out = cli("--advise-ligand-geometry", model=model)
        check("refuses with neither input, exit 2",
              rc == 2 and "needs --validation-report" in out, f"rc={rc}")
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep), model=model)
        check("refuses with the report and no dictionary, exit 2",
              rc == 2 and "--ligand-dictionary" in out, f"rc={rc}")

        # 2. the delivery arm: the decision arrives through the entry point
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--component", "LIG", model=model)
        check("the decision is produced from the command line, exit 0",
              rc == 0 and "Is the model wrong, or is its dictionary?" in out,
              f"rc={rc}, {len(out)} chars")
        check("and it names whose decision it is",
              "the depositor's decision" in out or
              "This is the depositor" in out, out[:0] or "")
        check("and it offers all three options",
              all(k in out for k in ("new_dictionary", "rebuild", "explain")))
        check("and with no candidate it recommends explaining",
              "explain" in out and "unmeasured benefit" in out)

        # 3. the candidate makes the benefit measured and moves the advice
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--candidate-dictionary", str(cand),
                      "--component", "LIG", model=model)
        check("with a closer candidate it recommends the dictionary, exit 0",
              rc == 0 and "new_dictionary" in out
              and "already on their targets" in out, f"rc={rc}")

        # 3b. a category the candidate cannot be compared on is declared
        #     and is not fatal: the comparison on the other category is
        #     still made
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--candidate-dictionary", str(cand_bonds_only),
                      "--component", "LIG", model=model)
        check("a candidate declaring no angles still yields the decision, "
              "exit 0",
              rc == 0 and "Is the model wrong" in out, f"rc={rc}")
        check("and the category it could not be compared on is declared",
              "declares no angles" in out, "")
        check("and no option is recommended from a partial comparison",
              "no option is recommended" in out)

        # 4. the placeholder-esd note fires on a dictionary that restrains
        #    nothing while looking complete
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--candidate-dictionary", str(ph),
                      "--component", "LIG", model=model)
        # The assertion quotes the warning's own wording, which does not
        # include the words "too loose".
        check("a candidate too loose to restrain is WARNED about, exit 0",
              rc == 0 and "WARNING on the candidate" in out
              and "will not move the model to its targets" in out,
              f"rc={rc}")
        check("and nothing in the output claims it restrains normally",
              "restrains normally" not in out,
              "the loose-esd warning governs the uniform-esd reading")

        # 5. a component with nothing flagged is not called clean
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--component", "ZZZ", model=model)
        check("a component with no flagged rows says so without calling it "
              "clean, exit 0",
              rc == 0 and "nothing to decide" in out
              and "NOT a statement that the geometry is clean" in out,
              f"rc={rc}")
        check("and it names the categories it did not read",
              "three further categories" in out)

        # 6. a dictionary for a different molecule refuses rather than
        #    comparing the atoms whose names happen to agree
        other = write(td, "other.cif",
                      [("C1", "C"), ("C2", "C"), ("O1", "O")],
                      [("C1", "C2", 1.50, 0.01), ("C2", "O1", 1.43, 0.01)])
        rc, out = cli("--advise-ligand-geometry",
                      "--validation-report", str(rep),
                      "--ligand-dictionary", str(own),
                      "--candidate-dictionary", str(other),
                      "--component", "LIG", model=model)
        check("a candidate for a different molecule refuses, exit 2",
              rc == 2 and "COULD NOT COMPARE" in out
              and "Nothing was established" in out, f"rc={rc}")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: the torsion category. This reader "
          "does not expose torsion outliers, so the decision is told none "
          "were supplied and says so in its own gaps rather than reading "
          "silence as zero.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
