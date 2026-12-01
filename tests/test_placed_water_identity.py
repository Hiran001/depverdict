# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A placed water is declared the way the model declares its waters.

A water written with an asym id the model's `_struct_asym` does not
declare makes the next refinement's merge refuse the file, and the
model then reaches validation without its annotation. Built from the
synthetic model with one water in chain A, written by gemmi so the
asyms and the water entity are declared as a refinement program writes
them.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import gemmi                                                    # noqa: E402
import pytest                                                   # noqa: E402

import test_place_waters as T                                   # noqa: E402
from depverdict.refine import place_waters as pw                  # noqa: E402


def _model_with_a_water_in_a(tmp_path) -> pathlib.Path:
    st = T.structure()
    ch = st[0]["A"]
    last = ch[len(ch) - 1]
    r = gemmi.Residue()
    r.name, r.het_flag = "HOH", "H"
    r.seqid = gemmi.SeqId(last.seqid.num + 100, " ")
    a = gemmi.Atom()
    a.name, a.element = "O", gemmi.Element("O")
    p = last[0].pos
    a.pos = gemmi.Position(p.x + 6.0, p.y + 6.0, p.z + 6.0)
    a.occ, a.b_iso = 1.0, 30.0
    r.add_atom(a)
    ch.add_residue(r)
    st.setup_entities()
    st.assign_label_seq_id()
    (tmp_path / "in").mkdir(exist_ok=True)
    out = tmp_path / "in" / "with_water.cif"
    st.make_mmcif_document().write_file(str(out))
    return out


def _declared_and_waters(path):
    b = gemmi.cif.read(str(path)).sole_block()
    declared = {r[0] for r in b.find("_struct_asym.", ["id"])}
    water_entity = [r[0] for r in b.find("_entity.", ["id", "type"])
                    if r[1] == "water"]
    waters = [(r[1], r[2], r[3]) for r in b.find(
        "_atom_site.", ["label_comp_id", "auth_asym_id", "label_asym_id",
                        "label_entity_id"]) if r[0] == "HOH"]
    used = {r[0] for r in b.find("_atom_site.", ["label_asym_id"])}
    return declared, water_entity, waters, used


def _plant(model, chains):
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    a = T.planted_assessment(st, n=6)
    picked = []
    for c in a["candidates"]:
        if c["hydrogen_bond_partners"][0]["chain"] in chains and \
                c["hydrogen_bond_partners"][0]["chain"] not in [
                    p["hydrogen_bond_partners"][0]["chain"] for p in picked]:
            picked.append(c)
    assert {p["hydrogen_bond_partners"][0]["chain"] for p in picked} == \
        set(chains), "the fixture lacks a polar atom in each chain"
    a["candidates"] = a["classified"] = picked
    a["model"] = str(model)
    return a


def test_a_water_in_a_chain_with_waters_takes_their_asym_and_entity(
        tmp_path):
    m = _model_with_a_water_in_a(tmp_path)
    declared0, (went,), waters0, _ = _declared_and_waters(m)
    (asym_a,) = {w[1] for w in waters0 if w[0] == "A"}
    rec = pw.place(str(m), str(m), str(tmp_path / "out"),
                   assessment=_plant(m, ["A"]), gate=False,
                   prune_clashing=False)
    declared, _, waters, used = _declared_and_waters(rec["output"])
    assert declared == declared0
    assert all(w[1] == asym_a and w[2] == went for w in waters
               if w[0] == "A"), waters
    assert used <= declared, sorted(used - declared)


def test_a_water_in_a_chain_without_waters_gets_a_declared_asym(tmp_path):
    m = _model_with_a_water_in_a(tmp_path)
    declared0, (went,), _, _ = _declared_and_waters(m)
    rec = pw.place(str(m), str(m), str(tmp_path / "out"),
                   assessment=_plant(m, ["B"]), gate=False,
                   prune_clashing=False)
    declared, _, waters, used = _declared_and_waters(rec["output"])
    new = declared - declared0
    assert len(new) == 1, (declared0, declared)
    (wb,) = [w for w in waters if w[0] == "B"]
    assert wb[1] in new and wb[2] == went, wb
    assert used <= declared, sorted(used - declared)
    assert rec["mmcif_categories_gained"] == []


def test_a_write_that_would_leave_an_undeclared_asym_is_refused(
        tmp_path, monkeypatch):
    """The write's own assertion, forced: an identity naming an asym the
    file does not declare is refused and nothing is published."""
    m = _model_with_a_water_in_a(tmp_path)
    real = pw._water_identity

    def wrong(block):
        ident = real(block)
        ident["by_chain"]["A"] = ("NOT_DECLARED", ident["entity"])
        return ident
    monkeypatch.setattr(pw, "_water_identity", wrong)
    import pytest
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(m), str(m), str(tmp_path / "out"),
                 assessment=_plant(m, ["A"]), gate=False,
                 prune_clashing=False)
    assert "does not declare" in str(e.value)
    assert not list((tmp_path / "out").rglob("*.cif"))


# ------------------------------------------- the first water of a model
#
# A model that declares `_struct_asym` and no water entity has no water
# asym to reuse. gemmi names a polymer asym `Axp`, the archive names it
# `A`, like its author chain. The first water placed in chain A must then
# be filed in an asym of its own, of a declared water entity, whichever
# convention the model follows: in the archive's, the author chain id is
# the polymer's asym.

def _model_without_waters(tmp_path, archive_style: bool) -> pathlib.Path:
    st = T.structure()
    assert not any(r.name == "HOH" for ch in st[0] for r in ch), (
        "the fixture must start with no water")
    (tmp_path / "in").mkdir(exist_ok=True)
    out = tmp_path / "in" / ("no_water_archive.cif" if archive_style
                             else "no_water_gemmi.cif")
    doc = st.make_mmcif_document()
    if archive_style:
        b = doc.sole_block()
        ren = {r[0]: r[0][:-2] for r in b.find("_struct_asym.", ["id"])
               if r[0].endswith("xp")}
        assert ren, "the fixture declares no polymer asym to rename"
        for tag in ("_struct_asym.", "_atom_site."):
            for r in b.find(tag, ["id" if tag == "_struct_asym."
                                  else "label_asym_id"]):
                if r[0] in ren:
                    r[0] = ren[r[0]]
    doc.write_file(str(out))
    return out


def _asym_entities(path):
    b = gemmi.cif.read(str(path)).sole_block()
    types = {r[0]: r[1] for r in b.find("_entity.", ["id", "type"])}
    return {r[0]: (r[1], types.get(r[1]))
            for r in b.find("_struct_asym.", ["id", "entity_id"])}


@pytest.mark.parametrize("archive_style", [False, True],
                         ids=["gemmi_asym_ids", "archive_asym_ids"])
def test_the_first_water_gets_a_water_asym_and_entity(tmp_path,
                                                      archive_style):
    m = _model_without_waters(tmp_path, archive_style)
    declared0, went0, waters0, _ = _declared_and_waters(m)
    assert went0 == [] and waters0 == [], "the premise: no water entity"
    if archive_style:
        assert "A" in declared0, declared0
    rec = pw.place(str(m), str(m), str(tmp_path / "out"),
                   assessment=_plant(m, ["A"]), gate=False,
                   prune_clashing=False)
    declared, went, waters, used = _declared_and_waters(rec["output"])
    (wa,) = [w for w in waters if w[0] == "A"]
    asyms = _asym_entities(rec["output"])
    assert wa[1] not in declared0, (
        f"the water was filed in an asym the model already declared: {wa}")
    assert wa[1] in declared and used <= declared, (wa, sorted(declared))
    assert len(went) == 1 and wa[2] == went[0], (wa, went)
    assert asyms[wa[1]] == (went[0], "water"), asyms[wa[1]]
    assert rec["water_entity_declared"] == went[0], rec
    assert rec["mmcif_categories_gained"] == []


def test_a_water_filed_in_a_polymer_asym_is_refused(tmp_path, monkeypatch):
    """The write's own invariant, forced: an identity that files the
    water in the polymer's asym is refused and nothing is published."""
    m = _model_without_waters(tmp_path, archive_style=True)
    real = pw._water_identity

    def into_the_polymer(block):
        ident = real(block)
        ident["by_chain"]["A"] = ("A", "?")
        return ident
    monkeypatch.setattr(pw, "_water_identity", into_the_polymer)
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(m), str(m), str(tmp_path / "out"),
                 assessment=_plant(m, ["A"]), gate=False,
                 prune_clashing=False)
    assert "non-water entity" in str(e.value), str(e.value)
    assert not list((tmp_path / "out").rglob("*.cif"))
