# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Renaming a substitute code back keeps everything else in the program's
output.

A five-character component code is refined under a three-character
substitute (`refine.longcode`), and the original code is put back in the
refinement program's output afterwards. Put back by rewriting the file
from a parsed structure, every category the structure reader does not
carry was lost, among them the program's statement about its U values
(`_ccp4_refine_tls.details`). The TLS handling that follows reads that
statement, so a refinement with TLS groups and a long code was refused
as "could not be read as either layout". The rename is now made value
by value in the file itself. Nothing here needs CCP4.
"""
from __future__ import annotations

import gemmi
import pytest

from depverdict.refine import longcode as L


def _output(path, sub="AAB", n=1):
    """A refinement output naming the substitute `sub` on `n` residues,
    with a connection to it and the program's U-value statement."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = "CYS", gemmi.SeqId(10, " "), "A"
    for name, el, x in (("CA", "C", 8.0), ("SG", "S", 9.0)):
        a = gemmi.Atom()
        a.name, a.element, a.pos, a.occ = name, gemmi.Element(el), \
            gemmi.Position(x, 10, 10), 1.0
        r.add_atom(a)
    ch.add_residue(r)
    for k in range(n):
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = sub, gemmi.SeqId(301 + k, " "), "H"
        a = gemmi.Atom()
        a.name, a.element, a.pos, a.occ = "C1", gemmi.Element("C"), \
            gemmi.Position(10.8 + 3 * k, 10, 10), 1.0
        r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    con = gemmi.Connection()
    con.name, con.type = "covale1", gemmi.ConnectionType.Covale
    con.partner1 = gemmi.make_address(ch, ch[0], ch[0]["SG"][0])
    con.partner2 = gemmi.make_address(ch, ch[1], ch[1]["C1"][0])
    st.connections.append(con)
    st.make_mmcif_document().write_file(str(path))
    path.write_text(path.read_text()
                    + "\n_ccp4_refine_tls.details 'U values: residual only'\n")
    return path


def test_the_programs_statement_survives_the_rename(tmp_path):
    p = _output(tmp_path / "refined.mmcif")
    assert L.restore_output(str(p), {"AAB": "A1ABC"}, 1) == 1
    doc = gemmi.cif.read(str(p))
    blk = doc.sole_block()
    assert blk.find_value("_ccp4_refine_tls.details") is not None, \
        "the program's U-value statement was dropped by the rename"
    st = gemmi.read_structure(str(p))
    names = sorted(r.name for ch in st[0] for r in ch)
    assert names == ["A1ABC", "CYS"], names
    ends = sorted(q.res_id.name for c in st.connections
                  for q in (c.partner1, c.partner2))
    assert ends == ["A1ABC", "CYS"], ends


def test_a_count_that_differs_still_raises_and_renames_nothing(tmp_path):
    p = _output(tmp_path / "refined.mmcif", n=2)
    before = p.read_text()
    with pytest.raises(L.CodeSubstitutionImpossible):
        L.restore_output(str(p), {"AAB": "A1ABC"}, 1)
    assert p.read_text() == before


def test_only_code_columns_are_renamed(tmp_path):
    """A value equal to the substitute in a column that does not hold
    component codes is left alone."""
    p = _output(tmp_path / "refined.mmcif")
    p.write_text(p.read_text() + "_struct.title AAB\n")
    L.restore_output(str(p), {"AAB": "A1ABC"}, 1)
    blk = gemmi.cif.read(str(p)).sole_block()
    assert gemmi.cif.as_string(blk.find_value("_struct.title")) == "AAB"


def test_a_tls_refusal_closes_the_route():
    """Every TLS restart refusal is a property of the model or of the
    program's output for it, so it closes the route and is not an
    undeclared failure."""
    from depverdict import refusal
    from depverdict.refine.tls_restart import TLSRestartRefused
    assert refusal.scope_of(TLSRestartRefused({"why": "x"})) == refusal.ROUTE


def test_a_code_written_as_a_pair_is_renamed(tmp_path):
    """A one-row category is written as pairs, not as a loop. The rename
    reaches it there too, in the model and in the dictionary."""
    p = _output(tmp_path / "refined.mmcif")
    p.write_text(p.read_text() + "_pdbx_entity_nonpoly.comp_id AAB\n")
    L.restore_output(str(p), {"AAB": "A1ABC"}, 1)
    blk = gemmi.cif.read(str(p)).sole_block()
    assert gemmi.cif.as_string(
        blk.find_value("_pdbx_entity_nonpoly.comp_id")) == "A1ABC"
    d = tmp_path / "dict.cif"
    d.write_text("data_comp_A1ABC\n_chem_comp_atom.comp_id A1ABC\n"
                 "_chem_comp_atom.atom_id C1\n")
    n = L.rename_in_dictionary(str(d), str(tmp_path / "out.cif"),
                               {"A1ABC": "AAB"})
    doc = gemmi.cif.read(str(tmp_path / "out.cif"))
    blk = doc.find_block("comp_AAB")
    assert blk is not None and n == 2, (n, [b.name for b in doc])
    assert gemmi.cif.as_string(
        blk.find_value("_chem_comp_atom.comp_id")) == "AAB"
