# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A modified residue the monomer library lacks is listed as needing a
dictionary, as a ligand is.

REFMAC stops on any component it has no description for ("New ligand has
been encountered"), whether the component is a ligand or a residue of a
polymer chain. `restraints.components_needing_restraints` lists both, so
`generate_missing` makes a dictionary for each from the CCD. A standard
residue the library defines is not listed. The library lookup is replaced
by a stand-in, so nothing here needs CCP4.
"""
from __future__ import annotations

import gemmi

from depverdict.ligand import restraints as R


def _model(path):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for i, name in enumerate(("ALA", "7QX", "GLY")):
        r = gemmi.Residue()
        r.name, r.seqid = name, gemmi.SeqId(i + 1, " ")
        r.entity_type = gemmi.EntityType.Polymer
        for j, an in enumerate(("N", "CA", "C", "O")):
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(an[0])
            a.pos, a.occ = gemmi.Position(3.8 * i + 0.5 * j, 0, 0), 1.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def test_a_polymer_component_the_library_lacks_needs_a_dictionary(
        tmp_path, monkeypatch):
    def coverage(codes):
        return {"available": True, "monomer_library": "/stand-in",
                "components": {c: {"in_monomer_library": c != "7QX"}
                               for c in codes}}
    monkeypatch.setattr(R, "coverage", coverage)
    got = R.components_needing_restraints(str(_model(tmp_path / "m.cif")))
    assert got["needs_a_dictionary"] == ["7QX"], got
    assert got["polymer_components_needing_a_dictionary"] == ["7QX"]
    assert "ALA" not in got["needs_a_dictionary"]


def test_a_polymer_whose_components_the_library_holds_needs_none(
        tmp_path, monkeypatch):
    monkeypatch.setattr(R, "coverage", lambda codes: {
        "available": True, "monomer_library": "/stand-in",
        "components": {c: {"in_monomer_library": True} for c in codes}})
    got = R.components_needing_restraints(str(_model(tmp_path / "m.cif")))
    assert got["needs_a_dictionary"] == [], got


def test_a_polymer_amino_acid_is_given_the_peptide_group(tmp_path):
    """AceDRG writes NON-POLYMER for every component. A modified amino acid
    in a chain under that group is joined to its neighbours by a generic
    link (C-N 1.420 A) instead of the peptide link, so its dictionary is
    given the group the library's own modified amino acids carry."""
    from depverdict.ligand import restraints as R
    g, why = R.polymer_group("7QX", "L-peptide linking", {})
    assert g == R.POLYMER_PEPTIDE_GROUP == "peptide", why
    # A CCD non-polymer type, placed in a chain with a backbone.
    g, why = R.polymer_group("XAA", "non-polymer",
                             {"XAA": {"A/5": {"N", "CA", "C", "O", "CB"}}})
    assert g == "peptide", why
    # A nucleotide keeps AceDRG's group.
    g, why = R.polymer_group("XNT", "RNA linking",
                             {"XNT": {"B/3": {"P", "OP1", "C1'"}}})
    assert g is None, why
    d = tmp_path / "x.cif"
    d.write_text("data_comp_list\nloop_\n_chem_comp.id\n"
                 "_chem_comp.three_letter_code\n_chem_comp.name\n"
                 "_chem_comp.group\n7QX 7QX \"a name\" NON-POLYMER\n\n"
                 "data_comp_7QX\n_chem_comp_atom.comp_id 7QX\n")
    assert R.set_dictionary_group(str(d), "7QX", "peptide") == "NON-POLYMER"
    import gemmi
    t = gemmi.cif.read(str(d)).find_block("comp_list").find(
        "_chem_comp.", ["id", "group"])
    assert [(gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1]))
            for r in t] == [("7QX", "peptide")]
    import pytest
    with pytest.raises(R.AceDRGFailed):
        R.set_dictionary_group(str(d), "ZZZ", "peptide")
