#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.entity.chains_grouped and its clustering.

The clustering aligns two chains by residue number. Two chains of one
entity share the entity's numbering, so a residue missing from one of them
leaves a hole and does not shift everything after it.

Comparing the observed-residue strings position by position, anchored at
the start, puts two copies of one molecule out of register for their whole
length when they differ in how much of the N terminus is ordered: in 10SW,
chains A and B of a single declared entity begin at residues 17 and 11 and
score 0.059 identity against a 0.95 threshold, which would make 8 groups of
the 8 chains of one entity. With its chains split in that way the check
reaches neither of its branches: it can neither report the over-declaration
it exists to find nor confirm correct grouping.

Run: ./.venv/bin/python -I tests/test_chains_grouped.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import entity  # noqa: E402
from depverdict.checks.registry import BLOCKER, INFO, Context  # noqa: E402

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

# Two 40-residue sequences that differ everywhere, so "same molecule" and
# "different molecule" are unambiguous.
SEQ_X = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
SEQ_Y = "WYVTSRQPNMLKIHGFEDCAWYVTSRQPNMLKIHGFEDCA"
AA1to3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
          "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
          "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
          "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def build(path: pathlib.Path, chains, n_entities: int,
          strands: list | None = None) -> None:
    """chains: list of (chain_name, sequence, first_residue_number).

    `strands` gives the entity-to-chain mapping explicitly, one
    comma-separated string per entity. Without it each entity takes one
    chain in order, which cannot express a short bound peptide that is
    its own entity.
    """
    poly = ["loop_", "_entity_poly.entity_id", "_entity_poly.type",
            "_entity_poly.pdbx_strand_id",
            "_entity_poly.pdbx_seq_one_letter_code_can"]
    if strands is None:
        strands = [chains[min(i - 1, len(chains) - 1)][0]
                   for i in range(1, n_entities + 1)]
    assert len(strands) == n_entities, "one strand mapping per entity"
    rows_poly = [f"{i} polypeptide(L) {strands[i - 1]} {SEQ_X}"
                 for i in range(1, n_entities + 1)]

    atoms, aid = [], 0
    for name, seq, first in chains:
        for k, aa in enumerate(seq):
            aid += 1
            num = first + k
            atoms.append(f"ATOM {aid} C CA . {AA1to3[aa]} {name} 1 {num} "
                         f"{aid:.3f} {aid:.3f} {aid:.3f} 1.00 20.00 {num} "
                         f"{name} CA 1")
    path.write_text("data_TEST\n_entry.id TEST\n#\n"
                    + "\n".join(poly) + "\n" + "\n".join(rows_poly) + "\n#\n"
                    + COLS + "\n".join(atoms) + "\n")


def run(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return entity.chains_grouped(
        Context(model_path=str(path), st=st, cif=Cif(str(path))))


def groups_of(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return entity._group_by_identity(entity._chain_seqs(st),
                                     numbered=entity._numbered_seqs(st))


def main() -> int:
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        # 1. The 10SW case. Two copies of one molecule, one with six more
        #    N-terminal residues ordered. Positional comparison would put
        #    them out of register for their whole length.
        f = d / "offset.cif"
        build(f, [("A", SEQ_X, 11), ("B", SEQ_X[6:], 17)], n_entities=1)
        g = groups_of(f)
        check("two copies differing only in ordered N terminus are ONE group",
              len(g) == 1)

        # 2. The check reaches its confirming branch.
        out = run(f)
        check("and the check reports them as correctly declared",
              any(x.severity == INFO and "one entity" in x.summary for x in out))

        # 3. Identical chains declared as two entities raise a BLOCKER,
        #    the defect this check exists to find.
        f = d / "overdeclared.cif"
        build(f, [("A", SEQ_X, 1), ("B", SEQ_X, 1)], n_entities=2)
        out = run(f)
        check("identical chains declared as two entities still raise a BLOCKER",
              any(x.severity == BLOCKER for x in out))

        # 4. Two genuinely different molecules are not merged by the
        #    alignment: shared numbering is not shared identity.
        f = d / "different.cif"
        build(f, [("A", SEQ_X, 1), ("B", SEQ_Y, 1)], n_entities=2)
        g = groups_of(f)
        check("two different molecules on the same numbering stay separate",
              len(g) == 2)

        # 5. A short fragment is not absorbed into a long chain, which is what
        #    the length-ratio guard is for.
        f = d / "fragment.cif"
        build(f, [("A", SEQ_X, 1), ("B", SEQ_X[:12], 1)], n_entities=2)
        g = groups_of(f)
        check("a 12-residue fragment is not merged into a 40-residue chain",
              len(g) == 2)

        # 6. An interior gap, which is the commonest difference between
        #    copies, does not split them either.
        f = d / "interior_gap.cif"
        gapped = [("A", SEQ_X, 1)]
        path = d / "interior_gap.cif"
        build(path, gapped, n_entities=1)
        txt = path.read_text().splitlines(True)
        kept, aid = [], 0
        for ln in txt:
            if ln.startswith("ATOM "):
                fparts = ln.split()
                if fparts[8] in ("20", "21", "22"):
                    continue
            kept.append(ln)
        # add a second chain B identical but complete
        extra = []
        for k, aa in enumerate(SEQ_X):
            aid += 1
            extra.append(f"ATOM {9000 + aid} C CA . {AA1to3[aa]} B 1 {1 + k} "
                         f"{aid:.3f} {aid:.3f} {aid:.3f} 1.00 20.00 {1 + k} "
                         f"B CA 1")
        path.write_text("".join(kept) + "\n".join(extra) + "\n")
        g = groups_of(path)
        check("a copy missing an interior loop is still the same molecule",
              len(g) == 1)

        # 7. An entity made entirely of chains too short to compare must
        #    not inflate the entity count. The sequence grouping keeps a
        #    chain only at ten residues or more, so a bound peptide
        #    contributes no group; counting its entity against the groups
        #    compares unlike things. Four released entries are of this
        #    kind, among them an MHC epitope peptide and a six-residue
        #    arbitrium peptide.
        f = d / "with_peptide.cif"
        build(f, [("A", SEQ_X, 1), ("B", SEQ_X, 1), ("P", SEQ_X[:6], 1)],
              n_entities=2, strands=["A,B", "P"])
        out = run(f)
        check("a short bound peptide does not inflate the entity count",
              not any(x.severity == BLOCKER for x in out),
              f"got {[(x.severity, x.summary[:60]) for x in out]}")

        # 8. An over-declaration is still caught when the chains involved
        #    are long enough to compare.
        f = d / "over_long.cif"
        build(f, [("A", SEQ_X, 1), ("B", SEQ_X, 1)], n_entities=2)
        out = run(f)
        check("an over-declaration among comparable chains still BLOCKS",
              any(x.severity == BLOCKER for x in out),
              f"got {[(x.severity, x.summary[:60]) for x in out]}")

    print(f"\n  {checks - len(fails)} of {checks} chain-grouping controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: entity assignment is curated, and a "
          "sequence comparison cannot establish what the depositor intended. "
          "Five of 220 released entries still group into more clusters than "
          "they declare entities, mostly protein-nucleic complexes and the "
          "conservative length-ratio guard.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
