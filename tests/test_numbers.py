#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.numbers.

`atom_counts` compares `_refine_hist.pdbx_number_atoms_protein` against
the protein polymer only. Counting every polymer residue instead tells a
correct protein-nucleic entry that its header is stale, which is the
hazard these controls pin.

The fixture is generated here rather than committed, so the counts the test
asserts are derived from the same atoms the checker sees and cannot drift
apart from them.

Run: ./.venv/bin/python -I tests/test_numbers.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import numbers  # noqa: E402
from depverdict.checks.registry import Context  # noqa: E402

ALA = ["N", "CA", "C", "O", "CB"]
DA = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'",
      "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"]

HEAD = """data_TEST
_entry.id TEST
_refine_hist.pdbx_number_atoms_protein       {prot}
_refine_hist.pdbx_number_atoms_nucleic_acid  {nucl}
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
"""


def _element(name: str) -> str:
    return "O" if name.startswith("O") else name[0]


def build(path: pathlib.Path, n_ala: int, n_da: int,
          stated_protein=None, stated_nucleic=None) -> tuple[int, int]:
    """Write a fixture and return the true heavy-atom counts it contains."""
    rows, i, x = [], 0, 0.0
    for s in range(1, n_ala + 1):
        for nm in ALA:
            i += 1
            x += 1.5
            rows.append(f"ATOM {i} {_element(nm)} {nm} . ALA A 1 {s} "
                        f"{x:.3f} {x:.3f} {x:.3f} 1.00 20.00 {s} A {nm} 1")
    for s in range(1, n_da + 1):
        for nm in DA:
            i += 1
            x += 1.5
            rows.append(f"ATOM {i} {_element(nm)} \"{nm}\" . DA B 2 {s} "
                        f"{x:.3f} {x:.3f} {x:.3f} 1.00 20.00 {s} B \"{nm}\" 1")
    prot_true, nucl_true = n_ala * len(ALA), n_da * len(DA)
    path.write_text(
        HEAD.format(prot=prot_true if stated_protein is None else stated_protein,
                    nucl=nucl_true if stated_nucleic is None else stated_nucleic)
        + "\n".join(rows) + "\n")
    return prot_true, nucl_true


def run(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return numbers.atom_counts(Context(model_path=str(path), st=st,
                                       cif=Cif(str(path))))


def main() -> int:
    fails = []
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        # 1. A protein-nucleic complex whose header is correct must not be
        #    flagged. Counting every polymer atom would give 15 + 42 = 57
        #    against a stated 15 and report the header as stale.
        f = d / "complex_correct.cif"
        prot, nucl = build(f, n_ala=3, n_da=2)
        out = run(f)
        ok = len(out) == 0
        print(f"  {'PASS' if ok else 'FAIL'}  correct protein-nucleic header is "
              f"not flagged (protein {prot}, nucleic {nucl})")
        if not ok:
            fails.append("correct complex flagged: " + "; ".join(x.summary for x in out))

        # 2. The control must be able to fail. A stale protein count still
        #    fires, so case 1 does not pass through silence.
        f = d / "complex_stale_protein.cif"
        prot, nucl = build(f, n_ala=3, n_da=2, stated_protein=400)
        out = run(f)
        ok = any("protein" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  a genuinely stale PROTEIN count "
              f"still fires (stated 400, true {prot})")
        if not ok:
            fails.append("stale protein count not reported")

        # 3. The nucleic count is compared on its own, not pooled away.
        f = d / "complex_stale_nucleic.cif"
        prot, nucl = build(f, n_ala=3, n_da=2, stated_nucleic=400)
        out = run(f)
        ok = any("nucleic" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  a stale NUCLEIC count fires on its "
              f"own (stated 400, true {nucl})")
        if not ok:
            fails.append("stale nucleic count not reported")

        # 4. Protein only, correct header: not flagged.
        f = d / "protein_only.cif"
        prot, _ = build(f, n_ala=4, n_da=0)
        out = run(f)
        ok = len(out) == 0
        print(f"  {'PASS' if ok else 'FAIL'}  protein-only correct header is not "
              f"flagged (protein {prot})")
        if not ok:
            fails.append("protein-only correct header flagged")

        # 5. A header that declares no counts at all is not a pass and not a
        #    finding: there is nothing to compare, so the check says nothing.
        f = d / "no_header.cif"
        build(f, n_ala=3, n_da=2)
        txt = f.read_text()
        txt = "\n".join(l for l in txt.splitlines()
                        if not l.startswith("_refine_hist"))
        f.write_text(txt)
        out = run(f)
        ok = len(out) == 0
        print(f"  {'PASS' if ok else 'FAIL'}  absent _refine_hist is silent, "
              f"because nothing was compared")
        if not ok:
            fails.append("absent header produced a finding")

    print(f"\n  {5 - len(fails)} of 5 numbers controls passed")
    if fails:
        for x in fails:
            print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: the tolerance, which is a convention "
          "rather than a measurement, and whether _refine_hist's own "
          "conventions match this counting on every archive entry. It checks "
          "that the quantity counted is the quantity named.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
