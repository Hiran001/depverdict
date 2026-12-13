# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A free amino acid the refinement program writes back as polymer is not
a lost ligand.

A free glycine, alanine, cysteine or tryptophan modelled as a non-polymer
residue (HETATM) is a ligand to the inventory. REFMAC can write it back as
an ATOM record of the polymer entity, which the inventory reads as polymer
and does not list, so the run was refused as having lost ligands and R-free
was never measured. `refmac._ligand_diff` matches such a residue to the
input's instance by chain, number, insertion code and name, compares its
atoms as for any instance, and records it under
`written_back_as_polymer`. A residue that is truly gone is still a loss.

Nothing here needs CCP4.
"""
from __future__ import annotations

import gemmi

from depverdict.refine import refmac


def _model(tmp_path, name, *, het="H", drop=False):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    poly = gemmi.Chain("A")
    for k in range(3):
        r = gemmi.Residue()
        r.name, r.seqid = "ALA", gemmi.SeqId(1 + k, " ")
        r.entity_type = gemmi.EntityType.Polymer
        for nm, (x, y) in (("N", (0.0, 0.0)), ("CA", (1.5, 0.0)),
                           ("C", (2.2, 1.3)), ("O", (1.6, 2.4))):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(nm[0])
            a.pos, a.occ, a.b_iso = gemmi.Position(x + 3.8 * k, y, 0), 1, 20
            r.add_atom(a)
        poly.add_residue(r)
    m.add_chain(poly)
    if not drop:
        lig = gemmi.Chain("C")
        g = gemmi.Residue()
        g.name, g.seqid, g.het_flag = "GLY", gemmi.SeqId(304, " "), het
        for nm, (x, y) in (("N", (20.0, 20.0)), ("CA", (21.5, 20.0)),
                           ("C", (22.2, 21.3)), ("O", (21.6, 22.4)),
                           ("OXT", (23.4, 21.2))):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(nm[0])
            a.pos, a.occ, a.b_iso = gemmi.Position(x, y, 20.0), 1, 30
            g.add_atom(a)
        lig.add_residue(g)
        m.add_chain(lig)
    st.add_model(m)
    p = tmp_path / name
    st.setup_entities()
    st.make_mmcif_document().write_file(str(p))
    return p


def test_the_glycine_written_back_as_polymer_is_preserved(tmp_path):
    inp = _model(tmp_path, "in.cif", het="H")
    out = _model(tmp_path, "out.cif", het="A")
    d = refmac._ligand_diff(str(inp), str(out))
    assert d["preserved"] is True, d.get("summary")
    assert d["written_back_as_polymer"] == ["C/GLY304"]


def test_a_glycine_that_is_gone_is_still_lost(tmp_path):
    inp = _model(tmp_path, "in.cif", het="H")
    out = _model(tmp_path, "out.cif", drop=True)
    d = refmac._ligand_diff(str(inp), str(out))
    assert d["preserved"] is False, d.get("summary")
    assert d["written_back_as_polymer"] == []
