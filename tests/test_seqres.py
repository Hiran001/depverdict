#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.entity.seqres_vs_modelled.

Two properties of the comparison are held here:

  1. `_entity_poly` is a loop, and each entity's sequence is compared with
     the chains of that entity. Reading its first row against the longest
     modelled chain in the file would compare one entity's sequence with
     another entity's chain, which in a protein-DNA complex gives a
     negative count of unmodelled residues.
  2. SEQRES equal to the modelled length is contradictory only where the
     chain has internal gaps: a residue missing from the middle must still
     appear in SEQRES. Equality alone is not warned on. Measured on 220
     released X-ray entries, of the entries with equal lengths 5 had gaps
     and 51 were modelled end to end.

Run: ./.venv/bin/python -I tests/test_seqres.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import entity  # noqa: E402
from depverdict.checks.registry import INFO, WARNING, Context  # noqa: E402

COLS = """loop_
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


def build(path: pathlib.Path, entities, with_strands: bool = True) -> None:
    """entities: list of (seqres_len, chain_name, [residue numbers modelled])."""
    poly = ["loop_", "_entity_poly.entity_id",
            "_entity_poly.pdbx_seq_one_letter_code_can"]
    if with_strands:
        poly.insert(2, "_entity_poly.pdbx_strand_id")
    rows_poly = []
    for i, (n, chain, nums) in enumerate(entities, start=1):
        seq = "A" * n
        rows_poly.append(f"{i} {chain} {seq}" if with_strands else f"{i} {seq}")

    atoms, aid = [], 0
    for _, chain, nums in entities:
        for num in nums:
            aid += 1
            atoms.append(f"ATOM {aid} C CA . ALA {chain} 1 {num} "
                         f"{aid:.3f} {aid:.3f} {aid:.3f} 1.00 20.00 {num} "
                         f"{chain} CA 1")
    path.write_text("data_TEST\n_entry.id TEST\n#\n"
                    + "\n".join(poly) + "\n" + "\n".join(rows_poly) + "\n#\n"
                    + COLS + "\n".join(atoms) + "\n")


def run(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return entity.seqres_vs_modelled(
        Context(model_path=str(path), st=st, cif=Cif(str(path))))


def main() -> int:
    fails, checks = [], 0
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        # 1. Multi-entity: a short chain and a long one. No finding may carry
        #    a negative count, and each entity is compared with its own chain.
        f = d / "multi.cif"
        build(f, [(21, "B", list(range(1, 22))),
                  (260, "A", list(range(1, 251)))])
        out = run(f)
        checks += 1
        neg = [x for x in out if "(-" in x.summary]
        ok = not neg and len(out) == 2
        print(f"  {'PASS' if ok else 'FAIL'}  a two-entity file compares each "
              f"entity with its own chain and prints no negative count")
        if not ok:
            fails.append(f"multi-entity: {[x.summary[:70] for x in out]}")

        # 2. The control must fire: SEQRES equals the modelled count but the
        #    chain is missing residues from its interior.
        f = d / "gapped.cif"
        nums = list(range(1, 21)) + list(range(31, 41))   # 30 modelled, span 40
        build(f, [(30, "A", nums)])
        out = run(f)
        checks += 1
        ok = any(x.severity == WARNING and "missing from its interior" in x.summary
                 for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  SEQRES equal to the modelled count "
              f"WITH interior gaps is a WARNING")
        if not ok:
            fails.append(f"gapped case not warned: {[x.summary[:60] for x in out]}")

        # 3. The same equality without gaps is a complete construct, not a
        #    fabricated SEQRES.
        f = d / "continuous.cif"
        build(f, [(30, "A", list(range(1, 31)))])
        out = run(f)
        checks += 1
        ok = out and all(x.severity == INFO for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  SEQRES equal to the modelled count "
              f"with NO gaps is not warned")
        if not ok:
            fails.append(f"continuous case warned: {[x.summary[:60] for x in out]}")

        # 4. Modelling residues the declared sequence does not contain is a
        #    real contradiction in the other direction.
        f = d / "short_seqres.cif"
        build(f, [(10, "A", list(range(1, 31)))])
        out = run(f)
        checks += 1
        ok = any(x.severity == WARNING and "SHORTER" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  a SEQRES shorter than the modelled "
              f"chain is a WARNING")
        if not ok:
            fails.append("short SEQRES not warned")

        # 5. No strand mapping means the entity cannot be matched to a chain.
        #    A guessed match can pair an entity with another entity's chain,
        #    so the finding says the comparison was not made.
        f = d / "nostrand.cif"
        build(f, [(30, "A", list(range(1, 31)))], with_strands=False)
        out = run(f)
        checks += 1
        ok = any("NOT COMPARED" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  without a strand mapping the "
              f"comparison is declined rather than guessed")
        if not ok:
            fails.append(f"no-strand case: {[x.summary[:60] for x in out]}")

        # 6. Scope, asserted as a control. Not detected: a SEQRES generated
        #    from the coordinates of a chain whose lost residues were all
        #    terminal. It is indistinguishable from a complete construct,
        #    because nothing in the file records that those residues
        #    existed. A rule warning whenever SEQRES equals the modelled
        #    length would report it, and would also warn on the 51 of 220
        #    released entries that were modelled end to end.
        f = d / "terminal_loss.cif"
        build(f, [(30, "A", list(range(1, 31)))])
        out = run(f)
        checks += 1
        ok = out and all(x.severity == INFO for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  LIMIT: a terminal-only truncation "
              f"of a complete chain is NOT detectable and is not warned")
        if not ok:
            fails.append("the terminal-loss limit changed; if this is now "
                         "detectable, say how, and update the limit")

    print(f"\n  {checks - len(fails)} of {checks} seqres controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether SEQRES is the sequence that "
          "was actually in the crystal. Nothing in the file can establish "
          "that. It checks that the declared sequence and the coordinates do "
          "not contradict each other.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
