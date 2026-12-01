# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The protein refinement holds every ligand and its linked residue in place.

Ligands are refined in their own later phase, so the whole-model
refinement of the protein phase holds each ligand and ion, and any residue
covalently linked to one. These controls check which residues are held,
that a held atom is returned exactly to its input coordinates, that the
wrapper takes the request and checks the program imposed it, and that
the policy asks for it.

On nothing: a model with no ligand holds nothing, which is asserted.
"""
from __future__ import annotations

import ast
import inspect
import pathlib

import gemmi
import pytest

from depverdict.refine import anchor, refmac


def _model(tmp_path, with_ligand=True):
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")

    def residue(name, num, atoms, kind):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(str(num))
        res.het_flag = "A" if kind == "polymer" else "H"
        for an, el, xyz in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso = 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)

    residue("SER", 10, [("N", "N", (0, 0, 0)), ("CA", "C", (1.45, 0, 0)),
                        ("C", "C", (2.0, 1.4, 0)), ("O", "O", (1.4, 2.4, 0)),
                        ("CB", "C", (2.0, -0.8, 1.2)),
                        ("OG", "O", (3.4, -0.9, 1.2))], "polymer")
    residue("ALA", 11, [("N", "N", (3.3, 1.5, 0)), ("CA", "C", (4.0, 2.8, 0)),
                        ("C", "C", (5.5, 2.6, 0)), ("O", "O", (6.1, 1.5, 0)),
                        ("CB", "C", (3.6, 3.6, 1.2))], "polymer")
    if with_ligand:
        residue("LIG", 301, [("C1", "C", (4.7, -0.9, 1.4)),
                             ("C2", "C", (5.5, 0.2, 2.0))], "ligand")
        residue("ZN", 401, [("ZN", "Zn", (7.5, 1.0, 0.5))], "ligand")
    residue("HOH", 501, [("O", "O", (9.0, 9.0, 9.0))], "water")
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    if with_ligand:
        for name, kind, p1, p2 in (
                ("covale1", gemmi.ConnectionType.Covale,
                 ("10", "SER", "OG"), ("301", "LIG", "C1")),
                ("metalc1", gemmi.ConnectionType.MetalC,
                 ("11", "ALA", "O"), ("401", "ZN", "ZN"))):
            c = gemmi.Connection()
            c.name, c.type = name, kind
            c.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(p1[0]), p1[1], p1[2])
            c.partner2 = gemmi.AtomAddress("A", gemmi.SeqId(p2[0]), p2[1], p2[2])
            st.connections.append(c)
    (tmp_path / "in").mkdir(exist_ok=True)
    out = tmp_path / "in" / ("model.cif" if with_ligand else "apo.cif")
    st.make_mmcif_document().write_file(str(out))
    return out


def test_ligands_ions_and_covalent_partners_are_held(tmp_path):
    held = anchor.ligands_and_linked(str(_model(tmp_path)))
    # The ligand, the ion, and the serine the ligand is bonded to. The
    # alanine coordinating the zinc is protein, and water is not held.
    assert held == [("A", 10), ("A", 301), ("A", 401)], held


def test_a_model_with_no_ligand_holds_nothing(tmp_path):
    assert anchor.ligands_and_linked(str(_model(tmp_path, False))) == []


def _refined_copy(src, tmp_path, dx):
    """The model with every atom moved, written with a second data block
    the way a refinement program writes its dictionary beside it."""
    doc = gemmi.cif.read(str(src))
    block = doc.sole_block()
    tab = block.find("_atom_site.", ["Cartn_x"])
    for row in tab:
        row[0] = f"{float(row[0]) + dx:.3f}"
    extra = doc.add_new_block("comp_list")
    extra.init_mmcif_loop("_chem_comp.", ["id"]).add_row(["SER"])
    (tmp_path / "work").mkdir(exist_ok=True)
    out = tmp_path / "work" / "refined.mmcif"
    doc.write_file(str(out))
    return out


def _positions(path):
    st = gemmi.read_structure(str(path))
    return {(ch.name, r.seqid.num, a.name): a.pos
            for ch in st[0] for r in ch for a in r}


def test_held_atoms_return_exactly_and_the_rest_keep_their_refined_place(
        tmp_path):
    src = _model(tmp_path)
    refined = _refined_copy(src, tmp_path, 0.2)
    hold = anchor.ligands_and_linked(str(src))
    rec = anchor.restore_positions(str(src), str(refined), hold)
    assert rec["atoms_restored"] == 6 + 2 + 1, rec
    assert abs(rec["largest_shift_undone_A"] - 0.2) < 1e-3, rec
    before, after = _positions(src), _positions(refined)
    for key, pos in after.items():
        moved = pos.dist(before[key])
        if (key[0], key[1]) in hold:
            assert moved < 1e-3, key
        else:
            assert abs(moved - 0.2) < 1e-3, key
    assert len(gemmi.cif.read(str(refined))) == 2, "a data block was lost"


def test_a_held_atom_missing_from_the_refined_file_raises(tmp_path):
    src = _model(tmp_path)
    refined = _refined_copy(src, tmp_path, 0.2)
    doc = gemmi.cif.read(str(refined))
    tab = doc[0].find_mmcif_category("_atom_site.")
    tab.remove_row(len(tab) - 2)
    doc.write_file(str(refined))
    with pytest.raises(RuntimeError, match="held atom"):
        anchor.restore_positions(str(src), str(refined),
                                 anchor.ligands_and_linked(str(src)))


def test_the_wrapper_takes_the_request_and_checks_it_was_imposed():
    assert inspect.signature(refmac.run).parameters[
        "hold_ligands"].default is False
    fn = next(n for n in ast.walk(ast.parse(
        pathlib.Path(refmac.__file__).read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "run")
    called = {n.func.attr for n in ast.walk(fn)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert {"ligands_and_linked", "keywords", "restraint_count",
            "restore_positions"} <= called, called
    assert 0 < refmac.HOLD_SIGMA_A <= 0.01
