# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A five-character component code is refined under a three-character
substitute that the refinement program knows nothing by.

REFMAC cannot read a code longer than three characters, so
`refine.longcode.prepare` renames it. A substitute that the monomer library
already defines (the library holds A00 and A01, the first two codes a
naive search reaches) names a different compound: the program restrains
the component to that entry, renames its hydrogens to that entry's names,
or stops on a name clash. The substitute therefore excludes every code of
the model, of the monomer library and of the run's dictionary. A long code
the library itself defines is carried into the working dictionary under
its substitute, so the substitute names the right entry.

The library here is a directory built by the test, so the arms need no
CCP4 installation.
"""
from __future__ import annotations

import gemmi
import pytest

from depverdict.refine import longcode as L

ENTRY = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
{code} {code} "a test component" NON-POLYMER 1 1 .

data_comp_{code}
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
{code} {atom} C CH3
"""


def _library(root, entries):
    for code, atom in entries:
        d = root / code[0].lower()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{code}.cif").write_text(ENTRY.format(code=code, atom=atom))
    return root


def _model(path, code="A1ABC"):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = code, gemmi.SeqId(301, " "), "H"
    a = gemmi.Atom()
    a.name, a.element, a.pos, a.occ = "C1", gemmi.Element("C"), \
        gemmi.Position(10, 10, 10), 1.0
    r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def test_a_substitute_is_never_a_code_the_library_defines(tmp_path,
                                                         monkeypatch):
    lib = _library(tmp_path / "lib", [("A00", "X1"), ("A01", "X1")])
    monkeypatch.setattr(L, "refinement_library_codes",
                        lambda: (L.library_codes(lib), str(lib)))
    got = L.prepare(str(_model(tmp_path / "m.cif")), str(tmp_path / "out"))
    sub = got["mapping"]["A1ABC"]
    assert sub not in ("A00", "A01"), got["mapping"]
    assert got["substitutes_exclude"]["monomer_library_codes"] == 2


def test_a_long_code_the_library_defines_is_carried_under_its_substitute(
        tmp_path, monkeypatch):
    lib = _library(tmp_path / "lib", [("A00", "X1"), ("A1ABC", "C1")])
    monkeypatch.setattr(L, "refinement_library_codes",
                        lambda: (L.library_codes(lib), str(lib)))
    got = L.prepare(str(_model(tmp_path / "m.cif")), str(tmp_path / "out"))
    sub = got["mapping"]["A1ABC"]
    assert got["carried_from_the_monomer_library"] == ["A1ABC"]
    assert got["libin"], got
    doc = gemmi.cif.read(got["libin"])
    blk = doc.find_block(f"comp_{sub}")
    assert blk is not None, [b.name for b in doc]
    assert [gemmi.cif.as_string(v) for v in
            blk.find_values("_chem_comp_atom.atom_id")] == ["C1"]
    ids = [gemmi.cif.as_string(v) for v in
           doc.find_block("comp_list").find_values("_chem_comp.id")]
    assert ids == [sub], ids


def test_a_library_that_cannot_be_listed_refuses_rather_than_guesses(
        tmp_path):
    with pytest.raises(L.CodeSubstitutionImpossible):
        L.library_codes(tmp_path / "absent")
    (tmp_path / "empty").mkdir()
    with pytest.raises(L.CodeSubstitutionImpossible):
        L.library_codes(tmp_path / "empty")


def test_a_model_with_no_long_code_is_not_touched(tmp_path):
    got = L.prepare(str(_model(tmp_path / "m.cif", code="ABC")),
                    str(tmp_path / "out"))
    assert got["mapping"] == {} and "no substitution" in got["reason"]


def test_against_the_installed_library_the_substitute_is_free(tmp_path):
    """With the monomer library the refinement program reads, which
    defines A00 and A01, the substitute is a code it does not define."""
    from depverdict.geometry import library
    from depverdict.ligand.ccd import library_file
    try:
        root = library.chosen()["path"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    got = L.prepare(str(_model(tmp_path / "m.cif")), str(tmp_path / "out"))
    sub = got["mapping"]["A1ABC"]
    assert library_file(root, sub) is None, (
        f"the substitute {sub} is an entry of the monomer library at {root}")
