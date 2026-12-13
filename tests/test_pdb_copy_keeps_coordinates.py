# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A PDB-format copy given to REFMAC keeps the model's Cartesian
coordinates, and a model the program's PDB reader refuses is not copied.

REFMAC takes its cell from the reflection file. Reading mmCIF it keeps the
model's Cartesian coordinates; reading PDB format it keeps the fractional
ones. Where the reflection file's cell carries a decimal the CRYST1 record
rounds away, every atom of the copy then moves in proportion to its
distance from the origin, and the map is computed from coordinates the
model does not hold, so every map-reading route refuses it as not current.
`refmac.run(..., pdb_format_for_refmac=True)` therefore gives the copy's
own CRYST1 cell as a `cell` keyword.

The REFMAC arm builds its own fixture with the two cells different in the
third decimal of a non-90 angle (it asserts that difference first, so it
cannot pass on equal cells) and reports NOT RUN where refmac5 is absent.
"""
from __future__ import annotations

import pathlib
import random
import shutil
import subprocess
import sys

import gemmi
import numpy as np
import pytest

from depverdict import ccp4
from depverdict.refine import refmac

HERE = pathlib.Path(__file__).resolve().parent


def _residue(name, num, x, ic=" ", alt="\0"):
    r = gemmi.Residue()
    r.name, r.seqid = name, gemmi.SeqId(num, ic)
    a = gemmi.Atom()
    a.name, a.element, a.pos, a.altloc = "CA", gemmi.Element("C"), \
        gemmi.Position(x, 0, 0), alt
    r.add_atom(a)
    return r


def _structure(residues):
    st = gemmi.Structure()
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for r in residues:
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    return st


def test_microheterogeneity_does_not_fit_the_pdb_format_as_refmac_reads_it():
    st = _structure([_residue("TYR", 13, 0.0),
                     _residue("ALA", 14, 3.8, alt="B"),
                     _residue("LEU", 14, 3.8, alt="A"),
                     _residue("ARG", 15, 7.6)])
    why = refmac.fits_pdb_format(st)
    assert why and "microheterogeneity" in why and "14" in why, why


def test_an_insertion_code_is_not_microheterogeneity():
    st = _structure([_residue("ALA", 52, 0.0), _residue("GLY", 52, 3.8, "A"),
                     _residue("SER", 53, 7.6)])
    assert refmac.fits_pdb_format(st) is None


def test_the_cell_is_read_as_the_cryst1_record_holds_it(tmp_path):
    p = tmp_path / "m.pdb"
    p.write_text("CRYST1   52.038   67.089  109.448  84.05  87.26  71.72 "
                 "P 1           2\nEND\n")
    assert refmac.pdb_copy_cell(p) == ("52.038", "67.089", "109.448",
                                       "84.05", "87.26", "71.72")
    q = tmp_path / "n.pdb"
    q.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n")
    with pytest.raises(refmac.RefmacFailed):
        refmac.pdb_copy_cell(q)


def _fixture(tmp_path):
    """The synthetic model in a monoclinic cell, moved 30 to 60 A from the
    origin; its reflections computed in beta 97.124 and the model written
    with beta 97.12."""
    subprocess.run([sys.executable, str(HERE / "make_synthetic.py"),
                    str(tmp_path / "syn")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "syn" / "synthetic.cif"))
    st.setup_entities()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(90.0, 80.0, 85.0, 90.0, 97.124, 90.0)
    lo = [min(a.pos.x for c in st[0] for r in c for a in r),
          min(a.pos.y for c in st[0] for r in c for a in r),
          min(a.pos.z for c in st[0] for r in c for a in r)]
    for c in st[0]:
        for r in c:
            for a in r:
                a.pos = gemmi.Position(a.pos.x - lo[0] + 30.0,
                                       a.pos.y - lo[1] + 30.0,
                                       a.pos.z - lo[2] + 30.0)
    st.setup_cell_images()
    calc = gemmi.StructureFactorCalculatorX(st.cell)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    mtz.set_cell_for_all(st.cell)
    mtz.add_dataset("calculated")
    for lbl, typ in (("FreeR_flag", "I"), ("FP", "F"), ("SIGFP", "Q")):
        mtz.add_column(lbl, typ)
    rng = random.Random(20261213)
    rows = []
    for hkl in gemmi.make_miller_array(st.cell, mtz.spacegroup, 3.0, 40.0):
        h, k, l = (int(x) for x in hkl)
        f = abs(calc.calculate_sf_from_model(st[0], (h, k, l)))
        rows.append([h, k, l, 0 if rng.random() < 0.05 else 1, f,
                     max(0.03 * f, 0.1)])
    mtz.set_data(np.array(rows, dtype="float32"))
    (tmp_path / "in").mkdir()
    sf = tmp_path / "in" / "data.mtz"
    mtz.write_to_file(str(sf))
    st.cell = gemmi.UnitCell(90.0, 80.0, 85.0, 90.0, 97.12, 90.0)
    model = tmp_path / "in" / "model.cif"
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(model))
    return model, sf


def _heavy(path):
    st = gemmi.read_structure(str(path))
    return {(c.name, r.seqid.num, r.name, a.name): a.pos
            for c in st[0] for r in c for a in r if not a.is_hydrogen()}


def test_the_copy_keeps_cartesian_coordinates_when_the_cells_differ(
        tmp_path):
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    model, sf = _fixture(tmp_path)
    m_cell = gemmi.read_structure(str(model)).cell
    d_cell = gemmi.read_mtz_file(str(sf)).cell
    # The precondition: without a difference between the two cells this
    # arm could not fail.
    assert abs(m_cell.beta - d_cell.beta) > 0.003, (m_cell, d_cell)
    got = refmac.run(str(model), str(sf), str(tmp_path / "out"), ncyc=0,
                     pdb_format_for_refmac=True,
                     b_model_mismatch_is_accepted=True)
    a, b = _heavy(model), _heavy(got["xyzout"])
    shared = [k for k in a if k in b]
    assert len(shared) == len(a) > 0
    far = max(a[k].dist(b[k]) for k in shared)
    assert far <= 0.001, f"the copy's coordinates moved by up to {far:.4f} A"
    rec = got["read_as_pdb_format"]
    assert rec and rec["cell_keyword"].split()[4] == "97.12", rec
