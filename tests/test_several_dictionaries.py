# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Several restraint dictionaries become one file for every consumer.

The inputs are written here in the monomer-library layout AceDRG writes
and REFMAC reads: a `data_comp_list` index and one `data_comp_XXX` block
per component, and for a covalent dictionary a `data_mod_list` and a
`data_link_list` index with their own blocks. The merged file carries
one index of each kind listing every member, and every member's block
once. A name two files define with different content is refused; the
same content is written once.

One arm reads the two components of the CCP4 monomer library where the
package finds that library, and one reads the Chemical Component
Dictionary's own blocks; each skips, saying it did not run, where its
source is absent. One value with no comma is returned unchanged; an
empty value stays empty.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict import dictionaries

INDEX = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
{rows}
#
"""

COMP = """data_comp_{code}
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
_chem_comp_atom.charge
_chem_comp_atom.x
_chem_comp_atom.y
_chem_comp_atom.z
{code} C1 C CH2 0 0.000 0.000 0.000
{code} O1 O OH1 0 1.420 0.000 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.aromatic
_chem_comp_bond.value_dist
_chem_comp_bond.value_dist_esd
{code} C1 O1 SINGLE n {dist} 0.020
#
"""

COVALENT = """global_
_lib_name         ?
_lib_version      ?
_lib_update       ?
#
data_mod_list
loop_
_chem_mod.id
_chem_mod.name
_chem_mod.comp_id
_chem_mod.group_id
SER-m1 . SER .
#
data_mod_SER-m1
loop_
_chem_mod_atom.mod_id
_chem_mod_atom.function
_chem_mod_atom.atom_id
_chem_mod_atom.new_atom_id
_chem_mod_atom.new_type_symbol
_chem_mod_atom.new_type_energy
SER-m1 delete HG . H {energy}
#
data_link_list
loop_
_chem_link.id
_chem_link.comp_id_1
_chem_link.mod_id_1
_chem_link.group_comp_1
_chem_link.comp_id_2
_chem_link.mod_id_2
_chem_link.group_comp_2
_chem_link.name
SER-{code} SER SER-m1 peptide {code} . non-polymer SER-{code}
#
data_link_SER-{code}
loop_
_chem_link_bond.link_id
_chem_link_bond.atom_1_comp_id
_chem_link_bond.atom_id_1
_chem_link_bond.atom_2_comp_id
_chem_link_bond.atom_id_2
_chem_link_bond.type
_chem_link_bond.value_dist
_chem_link_bond.value_dist_esd
SER-{code} 1 OG 2 C1 SINGLE 1.430 0.020
#
"""


def _row(code):
    return f"{code} {code} 'synthetic {code}' non-polymer 2 2 ."


def _monlib(tmp_path, code, dist="1.420"):
    p = tmp_path / f"{code}.cif"
    p.write_text(INDEX.format(rows=_row(code))
                 + COMP.format(code=code, dist=dist))
    return str(p)


def _covalent(tmp_path, code, energy="H", name=None):
    p = tmp_path / (name or f"{code}_link.cif")
    head, tail = COVALENT.split("data_mod_list", 1)
    p.write_text(head + INDEX.format(rows=_row(code))
                 + COMP.format(code=code, dist="1.420")
                 + "data_mod_list" + tail.format(code=code, energy=energy))
    return str(p)


def _blocks(path):
    return [b.name for b in gemmi.cif.read(str(path))]


def _ids(path, block, cat):
    return sorted(r.str(0) for r in gemmi.cif.read(str(path))
                  .find_block(block).find(cat, ["id"]))


def test_one_or_none_is_unchanged():
    assert dictionaries.one_libin("") == ""
    assert dictionaries.one_libin("/x/one.cif") == "/x/one.cif"


def test_two_monomer_library_files_merge_into_one_index(tmp_path):
    a, b = _monlib(tmp_path, "LGA"), _monlib(tmp_path, "LGB")
    got = dictionaries.one_libin(f"{a},{b}")
    assert got not in (a, b)
    assert _blocks(got).count("comp_list") == 1, _blocks(got)
    assert _ids(got, "comp_list", "_chem_comp.") == ["LGA", "LGB"]
    assert {"comp_LGA", "comp_LGB"} <= set(_blocks(got))
    assert dictionaries.components_in(got) == ["LGA", "LGB"]


def test_covalent_dictionaries_merge_their_modifications_and_links(tmp_path):
    """Each file carries the same serine modification and its own link;
    the merge lists both links, writes the shared modification once and
    does not carry the library header, which defines nothing."""
    a, b = _covalent(tmp_path, "LGA"), _covalent(tmp_path, "LGB")
    got = dictionaries.merge([a, b], str(tmp_path / "out" / "merged.cif"))
    names = _blocks(got["output"])
    for index in ("comp_list", "mod_list", "link_list"):
        assert names.count(index) == 1, names
    assert names.count("mod_SER-m1") == 1, names
    assert {"link_SER-LGA", "link_SER-LGB"} <= set(names)
    assert "" not in names
    assert _ids(got["output"], "link_list", "_chem_link.") == [
        "SER-LGA", "SER-LGB"]
    assert _ids(got["output"], "mod_list", "_chem_mod.") == ["SER-m1"]
    assert dictionaries.defined_in(got["output"]) == {
        "component": ["LGA", "LGB"], "modification": ["SER-M1"],
        "link": ["SER-LGA", "SER-LGB"]}
    assert got["written_once"] == ["modification SER-M1"]
    assert got["not_carried"]


def test_a_name_defined_twice_with_different_content_is_refused(tmp_path):
    a = _covalent(tmp_path, "LGA")
    b = _covalent(tmp_path, "LGB", energy="HX")
    with pytest.raises(RuntimeError) as e:
        dictionaries.one_libin(f"{a},{b}")
    assert "modification SER-M1" in str(e.value), str(e.value)
    (tmp_path / "x").mkdir()
    c = _monlib(tmp_path / "x", "LGA", dist="1.500")
    with pytest.raises(RuntimeError) as e:
        dictionaries.one_libin(f"{_monlib(tmp_path, 'LGA')},{c}")
    assert "component LGA" in str(e.value), str(e.value)


def test_the_same_definition_twice_is_written_once(tmp_path):
    (tmp_path / "x").mkdir()
    a = _monlib(tmp_path, "LGA")
    b = _monlib(tmp_path / "x", "LGA")
    got = dictionaries.merge([a, b], str(tmp_path / "m.cif"))
    assert got["defines"] == ["LGA"]
    assert _blocks(got["output"]).count("comp_LGA") == 1


def test_an_index_listing_several_components_lists_every_one(tmp_path):
    """Every row of the index is read, not the first: LGB is listed and
    has no block of its own in this file."""
    p = tmp_path / "two.cif"
    p.write_text(INDEX.format(rows=_row("LGA") + "\n" + _row("LGB"))
                 + COMP.format(code="LGA", dist="1.420"))
    assert dictionaries.components_in(str(p)) == ["LGA", "LGB"]


def test_the_command_line_merges_monomer_library_files(tmp_path):
    import subprocess
    import sys
    a, b = _monlib(tmp_path, "LGA"), _monlib(tmp_path, "LGB")
    p = subprocess.run([sys.executable, "-m", "depverdict", "--doctor",
                        "--libin", f"{a},{b}"], capture_output=True, text=True)
    assert "dictionaries merged into" in p.stderr, p.stderr[-400:]


def test_the_ccp4_library_s_own_files_merge(tmp_path):
    from depverdict.ligand import ccd
    try:
        root = ccd.find_monomer_library()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    files = [pathlib.Path(str(root or "")) / s
             for s in ("g/GOL.cif", "e/EDO.cif")]
    if not root or not all(f.is_file() for f in files):
        pytest.skip("NOT RUN, not a pass: the monomer library here has no "
                    "GOL and EDO")
    got = dictionaries.merge([str(f) for f in files],
                             str(tmp_path / "lib.cif"))
    assert got["defines"] == ["EDO", "GOL"]
    assert _blocks(got["output"]).count("comp_list") == 1


def test_chemical_component_dictionary_blocks_still_merge(tmp_path):
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    out = []
    for code in ("GOL", "EDO"):
        if code not in c:
            pytest.skip(f"NOT RUN, not a pass: no {code} in the CCD here")
        p = tmp_path / f"{code}.cif"
        p.write_text(c.block_text(code))
        out.append(str(p))
    got = dictionaries.one_libin(",".join(out))
    assert set(dictionaries.components_in(got)) == {"GOL", "EDO"}
