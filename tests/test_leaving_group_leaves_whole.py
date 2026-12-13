# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A leaving atom takes the rest of its group with it.

A covalent link is described for the refinement program by AceDRG, told
which atoms leave on each side. The leaving atoms are read from the
dictionary: the heavy atoms bonded to the linked atom that the model does
not carry. Where that atom is the head of a group (a sulfonate's sulfur),
naming it alone leaves its other neighbours with no bond, and AceDRG
refuses the link ("atom O7 has a total valence of 0"), so the model is not
refined at all. The whole absent group now leaves, and where the group
holds an atom the model carries nothing is guessed. Nothing here needs
CCP4.
"""
from __future__ import annotations

import gemmi

from depverdict.refine import covalent

DICT = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
XSO XSO "a test sulfonate" NON-POLYMER 8 6 .

data_comp_XSO
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
XSO C1 C CH1
XSO C2 C CH3
XSO S1 S S
XSO O1 O O
XSO O2 O O
XSO O3 O OH1
XSO H1 H H
XSO HO3 H H
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.value_dist
_chem_comp_bond.value_dist_esd
XSO C1 C2 single 1.52 0.02
XSO C1 S1 single 1.78 0.02
XSO C1 H1 single 1.09 0.02
XSO S1 O1 double 1.45 0.02
XSO S1 O2 double 1.45 0.02
XSO S1 O3 single 1.58 0.02
XSO O3 HO3 single 0.97 0.02
"""


def _ml(tmp_path):
    p = tmp_path / "xso.cif"
    p.write_text(DICT)
    ml = gemmi.MonLib()
    ml.read_monomer_cif(str(p))
    assert "XSO" in ml.monomers
    return ml


def _residue(names):
    r = gemmi.Residue()
    r.name = "XSO"
    for n in names:
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(n[0])
        r.add_atom(a)
    return r


def test_the_absent_group_leaves_whole(tmp_path):
    got, why = covalent._leaving(_ml(tmp_path), "XSO", "C1",
                                 _residue(["C1", "C2"]))
    assert got is not None and got[0] == "S1", (got, why)
    assert set(got) == {"S1", "O1", "O2", "O3"}, (got, why)
    assert "rest of their group" in why, why


def test_a_group_the_model_partly_carries_is_not_guessed(tmp_path):
    got, why = covalent._leaving(_ml(tmp_path), "XSO", "C1",
                                 _residue(["C1", "C2", "O2"]))
    assert got is None and "O2" in why, (got, why)


def test_a_single_leaving_atom_is_unchanged(tmp_path):
    """Where the absent neighbour has no heavy neighbour of its own the
    leaving set is that atom alone, as before."""
    got, why = covalent._leaving(_ml(tmp_path), "XSO", "S1",
                                 _residue(["C1", "C2", "S1", "O1", "O2"]))
    assert got == ["O3"], (got, why)
    assert "rest of their group" not in why, why
