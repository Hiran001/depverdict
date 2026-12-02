# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A refinement output written as one data block without `_exptl` is merged
onto the model it was refined from, so a validation request that requires
`_exptl.method` accepts it; one that still states `_exptl.method` is
returned unchanged. REFMAC writes further data blocks only for the link and
monomer definitions it appends, and its coordinate block never carries
`_exptl`, so a single-block output can belong to a structure with ligands.
Where the merge is refused, or the comparison cannot be made, the output is
used as written and the note says why."""
import pathlib

import gemmi

from depverdict.orchestrate import driver


def _structure():
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for num, (name, atoms) in enumerate((
            ("ALA", (("N", "N", (1.0, 1.0, 1.0)), ("CA", "C", (2.4, 1.0, 1.0)),
                     ("C", "C", (3.0, 2.4, 1.0)), ("O", "O", (2.4, 3.4, 1.0)),
                     ("CB", "C", (3.0, 0.0, 0.2)))),
            ("GLY", (("N", "N", (4.3, 2.5, 1.0)), ("CA", "C", (5.0, 3.7, 1.0)),
                     ("C", "C", (6.5, 3.5, 1.0)), ("O", "O", (7.1, 2.4, 1.0))))), 1):
        res = gemmi.Residue()
        res.name, res.seqid, res.entity_type = name, gemmi.SeqId(str(num)), gemmi.EntityType.Polymer
        for an, el, xyz in atoms:
            a = gemmi.Atom()
            a.name, a.element, a.pos, a.occ, a.b_iso = an, gemmi.Element(el), gemmi.Position(*xyz), 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    return st


def _write(tmp_path, sub, name, *, exptl, shift=0.0):
    st = _structure()
    for m in st:
        for c in m:
            for r in c:
                for a in r:
                    a.pos = gemmi.Position(a.pos.x + shift, a.pos.y, a.pos.z)
    doc = st.make_mmcif_document()
    block = doc.sole_block()
    if exptl:
        block.set_mmcif_category("_exptl.", {"entry_id": ["UNNAMED"], "method": ["X-RAY DIFFRACTION"]})
    else:
        found = block.find_mmcif_category("_exptl.")
        if len(found):
            found.erase()
    (tmp_path / sub).mkdir(exist_ok=True)
    out = tmp_path / sub / name
    doc.write_file(str(out))
    return out


def test_a_single_block_output_without_exptl_is_merged_and_keeps_its_coordinates(tmp_path):
    src = _write(tmp_path, "in", "model.cif", exptl=True)
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=False, shift=0.25)
    assert len(gemmi.cif.read(str(refined))) == 1
    assert not gemmi.cif.read(str(refined)).sole_block().find_mmcif_category("_exptl.")
    path, note = driver.one_block_model(str(refined), str(src), tmp_path / "out")
    assert path != str(refined) and note and "_exptl" in note
    block = gemmi.cif.read(path).sole_block()
    assert "X-RAY DIFFRACTION" in gemmi.cif.as_string(block.find_value("_exptl.method"))
    got = [a.pos.x for m in gemmi.read_structure(path) for c in m for r in c for a in r]
    want = [a.pos.x for m in gemmi.read_structure(str(refined)) for c in m for r in c for a in r]
    assert got == want


def test_a_single_block_output_that_keeps_exptl_is_returned_unchanged(tmp_path):
    src = _write(tmp_path, "in", "model.cif", exptl=True)
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=True, shift=0.25)
    path, note = driver.one_block_model(str(refined), str(src), tmp_path / "out")
    assert path == str(refined) and note is None


def test_nothing_is_merged_where_the_source_has_no_exptl_either(tmp_path):
    src = _write(tmp_path, "in", "model.cif", exptl=False)
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=False, shift=0.25)
    path, note = driver.one_block_model(str(refined), str(src), tmp_path / "out")
    assert path == str(refined) and note is None


def test_an_output_stating_only_the_entry_id_is_merged(tmp_path):
    src = _write(tmp_path, "in", "model.cif", exptl=True)
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=False, shift=0.25)
    doc = gemmi.cif.read(str(refined)); doc.sole_block().set_mmcif_category("_exptl.", {"entry_id": ["UNNAMED"]})
    doc.write_file(str(refined))
    path, note = driver.one_block_model(str(refined), str(src), tmp_path / "out")
    assert path != str(refined)
    assert "X-RAY DIFFRACTION" in gemmi.cif.as_string(gemmi.cif.read(path).sole_block().find_value("_exptl.method"))


def test_a_refused_merge_on_one_block_leaves_the_output_with_the_reason(tmp_path):
    src = _write(tmp_path, "in", "model.cif", exptl=True)
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=False, shift=0.25)
    doc = gemmi.cif.read(str(refined)); table = doc.sole_block().find_mmcif_category("_atom_site.")
    table.remove_row(len(table) - 1); doc.write_file(str(refined))
    path, note = driver.one_block_model(str(refined), str(src), tmp_path / "out")
    assert path == str(refined) and note and "refused" in note


def test_a_source_that_cannot_be_read_is_stated(tmp_path):
    refined = _write(tmp_path, "work", "refined.mmcif", exptl=False, shift=0.25)
    path, note = driver.one_block_model(str(refined), str(tmp_path / "absent.cif"), tmp_path / "out")
    assert path == str(refined) and note and "could not be made" in note
