# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The model a refinement hands on is one block and keeps its annotation.

A refinement program writes its restraint dictionary into the same
document as the coordinates, assigns its own label identifiers and
drops the categories it does not use. The loop merges that output onto
the model the refinement started from before any later operation reads
it. These controls build such a pair and check the merged model: one
data block, the refined coordinates, and the starting model's label
identifiers, formal charges and declared links.

On nothing: a model that is already one block is returned unchanged
with no note, which is asserted here.
"""
from __future__ import annotations

import pathlib

import gemmi

from depverdict.orchestrate import driver


def _annotated(tmp_path) -> pathlib.Path:
    """A serine, a histidine and a zinc, with a metal link and a charge."""
    st = gemmi.Structure()
    st.name = "TEST"
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")

    def residue(name, num, atoms, het):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(str(num))
        res.het_flag = "H" if het else "A"
        for an, el, xyz, charge in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso, a.charge = 1.0, 20.0, charge
            res.add_atom(a)
        chain.add_residue(res)

    residue("SER", 10, [("N", "N", (0.0, 0.0, 0.0), 0),
                        ("CA", "C", (1.45, 0.0, 0.0), 0),
                        ("C", "C", (2.0, 1.4, 0.0), 0),
                        ("O", "O", (1.3, 2.4, 0.0), 0),
                        ("CB", "C", (2.0, -0.8, 1.2), 0),
                        ("OG", "O", (3.4, -0.9, 1.2), 0)], False)
    residue("HIS", 11, [("N", "N", (3.3, 1.5, 0.0), 0),
                        ("CA", "C", (4.0, 2.8, 0.0), 0),
                        ("C", "C", (5.5, 2.6, 0.0), 0),
                        ("O", "O", (6.1, 1.5, 0.0), 0),
                        ("NE2", "N", (5.0, 5.9, 2.0), 0)], False)
    residue("ZN", 301, [("ZN", "Zn", (5.3, 7.9, 2.4), 2)], True)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.assign_label_seq_id()
    con = gemmi.Connection()
    con.name, con.type = "metalc1", gemmi.ConnectionType.MetalC
    con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("11"), "HIS", "NE2")
    con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("301"), "ZN", "ZN")
    st.connections.append(con)
    # Kept in its own directory: the merge refuses to write inside the
    # tree that holds an input.
    (tmp_path / "in").mkdir(exist_ok=True)
    out = tmp_path / "in" / "annotated.cif"
    st.make_mmcif_document().write_file(str(out))
    return out


def _as_a_refinement_writes_it(annotated: pathlib.Path, tmp_path,
                               drop_an_atom=False) -> pathlib.Path:
    """The same atoms moved, relabelled the way a refinement program does,
    with the link and the charges gone and a restraint block appended."""
    doc = gemmi.cif.read(str(annotated))
    block = doc.sole_block()
    table = block.find_mmcif_category("_atom_site.")
    tags = [t.split(".", 1)[1] for t in table.tags]
    ix = {t: i for i, t in enumerate(tags)}
    for row in table:
        row[ix["Cartn_x"]] = f"{float(row[ix['Cartn_x']]) + 0.25:.3f}"
        row[ix["B_iso_or_equiv"]] = "31.50"
        row[ix["label_asym_id"]] = row[ix["auth_asym_id"]]
        row[ix["label_seq_id"]] = "?"
        if "pdbx_formal_charge" in ix:
            row[ix["pdbx_formal_charge"]] = "0"
    if drop_an_atom:
        table.remove_row(len(table) - 2)
    for cat in ("_struct_conn.", "_struct_conn_type."):
        found = block.find_mmcif_category(cat)
        if len(found):
            found.erase()
    extra = doc.add_new_block("comp_list")
    loop = extra.init_mmcif_loop("_chem_comp.", ["id", "name"])
    loop.add_row(["SER", "SERINE"])
    (tmp_path / "work").mkdir(exist_ok=True)
    out = tmp_path / "work" / "refined_as_written.mmcif"
    doc.write_file(str(out))
    return out


def _label_asym(path):
    block = gemmi.cif.read(str(path)).sole_block()
    return sorted(set(block.find_values("_atom_site.label_asym_id")))


def test_the_merged_model_is_one_block_and_joins(tmp_path):
    annotated = _annotated(tmp_path)
    refined = _as_a_refinement_writes_it(annotated, tmp_path)
    assert len(gemmi.cif.read(str(refined))) == 2
    path, note = driver.one_block_model(str(refined), str(annotated),
                                        tmp_path / "out")
    assert note and "NOT" not in note, note
    doc = gemmi.cif.read(path)
    assert len(doc) == 1
    block = doc.sole_block()

    # The label identifiers are the starting model's, and every link
    # partner resolves to an atom row.
    assert _label_asym(path) == _label_asym(annotated)
    used = set(block.find_values("_atom_site.label_asym_id"))
    partners = (set(block.find_values("_struct_conn.ptnr1_label_asym_id"))
                | set(block.find_values("_struct_conn.ptnr2_label_asym_id")))
    assert partners and partners <= used, (partners, used)
    assert "?" not in set(block.find_values("_atom_site.label_seq_id")) \
        or _label_seq(annotated) == _label_seq(path)

    st = gemmi.read_structure(path)
    assert [str(c.type) for c in st.connections] == \
        [str(c.type) for c in gemmi.read_structure(str(annotated)).connections]
    zinc = [a for ch in st[0] for r in ch for a in r if r.name == "ZN"]
    assert len(zinc) == 1 and zinc[0].charge == 2, zinc

    # The coordinates and B factors are the refined ones.
    before = gemmi.read_structure(str(annotated))
    a0 = before[0]["A"][0][0]
    a1 = st[0]["A"][0][0]
    assert abs((a1.pos.x - a0.pos.x) - 0.25) < 1e-3
    assert abs(a1.b_iso - 31.5) < 1e-6


def _label_seq(path):
    block = gemmi.cif.read(str(path)).sole_block()
    return list(block.find_values("_atom_site.label_seq_id"))


def test_a_refusal_fails_the_cycle(tmp_path):
    """A refined file missing an atom cannot be merged row by row.

    The refusal raises. Keeping the coordinate block alone would hand the
    next cycle, and the validation request, a model without `_exptl.method`
    or the rest of the annotation, and the request refuses such a model.
    An expectation of a returned one-block file here would assert that
    loss."""
    import pytest
    annotated = _annotated(tmp_path)
    refined = _as_a_refinement_writes_it(annotated, tmp_path,
                                         drop_an_atom=True)
    with pytest.raises(driver.AnnotationNotCarried) as e:
        driver.one_block_model(str(refined), str(annotated),
                               tmp_path / "out")
    assert "not be carried" in str(e.value), str(e.value)


def test_a_one_block_model_is_returned_as_it_is(tmp_path):
    annotated = _annotated(tmp_path)
    path, note = driver.one_block_model(str(annotated), str(annotated),
                                        tmp_path / "out")
    assert path == str(annotated) and note is None
