# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A covalent link is described from the caller's dictionary where it
defines the component, as the refinement program reads it.

`refine.covalent._monlib` reads the monomer library and then the caller's
dictionary. Read in that order, a library entry under a code the caller's
dictionary redefines was kept and the caller's ignored, so a link to that
component was described from the wrong compound ("the dictionary of A00
has no atom C03"). The caller's dictionary now takes precedence. Needs the
CCP4 monomer library, which holds A00; NOT RUN without it.
"""
from __future__ import annotations

import pytest

from depverdict.geometry import library
from depverdict.refine import covalent

OWN = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
A00 A00 "redefined here" NON-POLYMER 2 2 .

data_comp_A00
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
A00 C03 C CH2
A00 C04 C CH3
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.value_dist
_chem_comp_bond.value_dist_esd
A00 C03 C04 single 1.52 0.02
"""


def test_the_callers_dictionary_takes_precedence_over_the_library(
        tmp_path):
    try:
        root = library.chosen()["path"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    from depverdict.ligand.ccd import library_file
    if library_file(root, "A00") is None:
        pytest.skip("NOT RUN, not a pass: this library defines no A00")
    own = tmp_path / "own.cif"
    own.write_text(OWN)
    ml = covalent._monlib({"A00"}, str(own))
    names = {a.id for a in ml.monomers["A00"].atoms}
    assert names == {"C03", "C04"}, sorted(names)[:10]
