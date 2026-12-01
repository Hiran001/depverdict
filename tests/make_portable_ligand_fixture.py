#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A model carrying ligands, built without a Chemical Component Dictionary.

The ligand fixture in `tests/ligand/` takes its conformers from the CCD's
ideal coordinates, so it cannot be built on a machine that has no dictionary.
Several controls need a model with a ligand in it for reasons unrelated to
chemistry: one asserts that the dictionary-dependent checks report that they
could not run when there is no dictionary, and another that an unreadable
input is reported rather than raising a traceback. A control of behaviour
without a dictionary cannot itself require one.

The coordinates are therefore written directly. There are two components,
both small enough to write out by hand and both routine in a crystal:

  SO4  a sulfate ion, S at the centre of a tetrahedron of O at 1.47 A
  GOL  glycerol, a three-carbon chain with a hydroxyl on each carbon

The geometry is idealised and the protein is three alanines, so this is a
coordinate file and not a model of anything. Atom names are the archive's for
both components, which is what the checks read.

    python tests/make_portable_ligand_fixture.py [outdir]
"""
from __future__ import annotations

import math
import pathlib
import sys

import gemmi

CELL = (40.0, 40.0, 40.0, 90.0, 90.0, 90.0)

# S at the origin of the group, four O on alternate cube corners at 1.47 A.
_T = 1.47 / math.sqrt(3.0)
SO4 = [("S", "S", (0.0, 0.0, 0.0)),
       ("O1", "O", (_T, _T, _T)),
       ("O2", "O", (_T, -_T, -_T)),
       ("O3", "O", (-_T, _T, -_T)),
       ("O4", "O", (-_T, -_T, _T))]

# Glycerol, an extended C3 chain with one hydroxyl per carbon.
GOL = [("C1", "C", (0.00, 0.00, 0.00)),
       ("O1", "O", (-0.70, 1.19, 0.00)),
       ("C2", "C", (1.52, 0.10, 0.00)),
       ("O2", "O", (2.02, -0.60, 1.13)),
       ("C3", "C", (2.05, -0.50, -1.27)),
       ("O3", "O", (3.47, -0.45, -1.33))]


def _residue(name, seq, atoms, origin, het):
    r = gemmi.Residue()
    r.name = name
    r.seqid = gemmi.SeqId(seq, " ")
    r.het_flag = "H" if het else "A"
    for an, el, (x, y, z) in atoms:
        a = gemmi.Atom()
        a.name, a.element = an, gemmi.Element(el)
        a.pos = gemmi.Position(origin[0] + x, origin[1] + y, origin[2] + z)
        a.occ, a.b_iso = 1.0, 25.0
        r.add_atom(a)
    return r


ALA = [("N", "N", (0.0, 0.0, 0.0)), ("CA", "C", (1.46, 0.0, 0.0)),
       ("C", "C", (2.01, 1.42, 0.0)), ("O", "O", (1.26, 2.39, 0.0)),
       ("CB", "C", (1.99, -0.78, 1.21))]


def build() -> gemmi.Structure:
    st = gemmi.Structure()
    st.name = "PORT"
    st.cell = gemmi.UnitCell(*CELL)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    prot = gemmi.Chain("A")
    for i in range(3):
        prot.add_residue(_residue("ALA", i + 1, ALA,
                                  (10.0 + 3.3 * i, 10.0, 10.0), het=False))
    model.add_chain(prot)
    lig = gemmi.Chain("B")
    lig.add_residue(_residue("SO4", 101, SO4, (20.0, 20.0, 20.0), het=True))
    lig.add_residue(_residue("GOL", 102, GOL, (26.0, 20.0, 20.0), het=True))
    model.add_chain(lig)
    st.add_model(model)
    st.setup_entities()
    return st


def write(out_dir: pathlib.Path) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    st = build()
    doc = st.make_mmcif_document()
    target = out_dir / "portable_ligand.cif"
    doc.write_file(str(target))
    # The checks read what a depositor would have written, so the quantities
    # a run needs are present. Nothing here is a measurement.
    text = target.read_text()
    text += ("\n_refine.ls_d_res_high 1.90\n"
             "_refine.ls_R_factor_R_work 0.1850\n"
             "_refine.ls_R_factor_R_free 0.2240\n"
             "_diffrn_radiation_wavelength.wavelength 0.9795\n")
    target.write_text(text)
    return target


def main() -> int:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
        pathlib.Path(__file__).resolve().parent / "portable"
    p = write(out)
    st = gemmi.read_structure(str(p))
    n = sum(1 for ch in st[0] for r in ch for _a in r)
    codes = sorted({r.name for ch in st[0] for r in ch if r.het_flag == "H"})
    print(f"  wrote {p}")
    print(f"  {n} atoms, het components {codes}, no dictionary consulted")
    if not codes:
        print("  NOT A PASS: the fixture carries no ligand, which is the one "
              "thing it exists for.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
