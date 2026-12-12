# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Crystallization additives the report flags are removal candidates, and a
studied component never is.

`refine.additives.candidates` selects an additive (`additives.ADDITIVES`)
the report lists in a clash with a polymer residue below RSCC 0.80, or below
RSCC 0.60 whatever its contacts. A component the file declares the SUBJECT
OF INVESTIGATION is vetoed whatever its code, and a file declaring no
subject vetoes every additive, because it cannot say which component is
studied. A biological ligand is never a candidate. The decision loop then
keeps a deletion only where the vacated site is empty
(`test_water_removal_needs_an_empty_site.py`).

Nothing here needs CCP4.
"""
from __future__ import annotations

import gemmi

from depverdict.refine import additives as A


def _row(chain, resnum, resname, *, seq=".", rscc=None, cids=()):
    return {"chain": chain, "resnum": resnum, "resname": resname,
            "seq": seq, "rscc": rscc, "clash_ids": list(cids),
            "n_clashes": len(cids)}


ROWS = [
    _row("A", 10, "LYS", seq="K", cids=("1",)),
    _row("A", 501, "SO4", rscc=0.70, cids=("1",)),       # polymer clash
    _row("A", 502, "GOL", rscc=0.50),                     # poor alone
    _row("A", 503, "EDO", rscc=0.70, cids=("2",)),        # water clash
    _row("W", 900, "HOH", cids=("2",)),
    _row("A", 504, "ATP", rscc=0.30, cids=("3",)),        # biological
    _row("A", 11, "SER", seq="S", cids=("3",)),
    _row("A", 505, "PEG", rscc=0.85, cids=("4",)),        # well fitted
    _row("A", 12, "ASP", seq="D", cids=("4",)),
]


def test_the_rule_selects_flagged_additives_and_nothing_else():
    got = A.candidates(ROWS, {"declared": True, "components": ["XYZ"]})
    picked = {c["where"]: c["grounds"] for c in got["candidates"]}
    assert picked == {
        "A/501": ["clash_with_polymer_and_rscc_below_flagged"],
        "A/502": ["rscc_below_poor"]}, picked
    assert got["vetoed"] == []


def test_a_declared_subject_of_investigation_is_never_a_candidate():
    got = A.candidates(ROWS, {"declared": True, "components": ["SO4"]})
    assert [c["where"] for c in got["candidates"]] == ["A/502"]
    assert [c["where"] for c in got["vetoed"]] == ["A/501"]


def test_a_file_that_declares_no_subject_removes_no_additive():
    got = A.candidates(ROWS, {"declared": False, "components": []})
    assert got["candidates"] == []
    assert {c["where"] for c in got["vetoed"]} == {"A/501", "A/502"}
    assert "subject of investigation" in got["why_none"]


def test_the_declaration_is_read_from_the_file():
    doc = gemmi.cif.read_string(
        "data_x\nloop_\n_pdbx_entity_instance_feature.ordinal\n"
        "_pdbx_entity_instance_feature.comp_id\n"
        "_pdbx_entity_instance_feature.auth_comp_id\n"
        "_pdbx_entity_instance_feature.feature_type\n"
        "1 GOL GOL 'SUBJECT OF INVESTIGATION'\n"
        "2 SO4 SO4 OTHER\n")
    got = A.subject_of_investigation(doc.sole_block())
    assert got == {"declared": True, "components": ["GOL"]}
    none = A.subject_of_investigation(
        gemmi.cif.read_string("data_x\n_cell.length_a 10\n").sole_block())
    assert none == {"declared": False, "components": []}


def test_no_biological_ligand_or_metal_is_in_the_table():
    for code in ("ATP", "NAG", "HEM", "ZN", "MG", "NA", "CL", "HOH"):
        assert code not in A.ADDITIVES, code


# ------------------------------------------------- through the operation

def _model_with_additive(tmp_path, soi):
    import subprocess
    import sys
    import pathlib
    tests = pathlib.Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(tests / "make_synthetic.py"),
                    str(tmp_path / "in")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "in" / "synthetic.cif"))
    st.setup_entities()
    ch = gemmi.Chain("S")
    r = gemmi.Residue()
    r.name, r.het_flag, r.seqid = "SO4", "H", gemmi.SeqId(601, " ")
    for name, el, dx in (("S", "S", 0.0), ("O1", "O", 1.48),
                         ("O2", "O", -1.48), ("O3", "O", 0.0),
                         ("O4", "O", 0.0)):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        dy = {"O3": 1.48, "O4": -1.48}.get(name, 0.0)
        a.pos, a.occ, a.b_iso = gemmi.Position(40.0 + dx, 40.0 + dy,
                                               40.0), 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    model = tmp_path / "in" / "with_so4.cif"
    st.make_mmcif_document().write_file(str(model))
    if soi:
        model.write_text(model.read_text() + (
            "\nloop_\n_pdbx_entity_instance_feature.ordinal\n"
            "_pdbx_entity_instance_feature.comp_id\n"
            "_pdbx_entity_instance_feature.feature_type\n"
            f"1 {soi} 'SUBJECT OF INVESTIGATION'\n"))
    return model, st


def _report(tmp_path, st):
    """A minimal report describing every residue of `st`, with the
    sulfate scored at RSCC 0.41."""
    import xml.etree.ElementTree as ET
    root = ET.Element("wwPDB-validation-information")
    ET.SubElement(root, "Entry", {"pdbid": "TEST"})
    block = ET.SubElement(root, "ModelledEntityInstance")
    for ch in st[0]:
        for r in ch:
            att = {"chain": ch.name, "resnum": str(r.seqid.num),
                   "resname": r.name, "model": "1",
                   "seq": ("." if r.name in ("SO4", "HOH") else "A")}
            if r.name == "SO4":
                att["rscc"] = "0.41"
            ET.SubElement(block, "ModelledSubgroup", att)
    p = tmp_path / "in" / "val.xml"
    ET.ElementTree(root).write(p, encoding="utf-8", xml_declaration=True)
    return p


def test_the_operation_removes_a_flagged_additive_and_names_it(tmp_path):
    from depverdict.refine.run import review_waters
    model, st = _model_with_additive(tmp_path, soi="XYZ")
    rep = _report(tmp_path, st)
    got = review_waters(str(model), validation_report=str(rep),
                        out_dir=str(tmp_path / "out"),
                        removal_rule="report_flagged", remove_additives=True)
    assert [a["where"] for a in got["removed_additives"]] == ["S/601"], got[
        "additives"]
    assert len(got["removed_additives"][0]["positions"]) == 5
    st = gemmi.read_structure(got["output"])
    assert not any(r.name == "SO4" for ch in st[0] for r in ch)


def test_the_operation_keeps_a_studied_additive(tmp_path):
    from depverdict.refine.run import review_waters
    model, st = _model_with_additive(tmp_path, soi="SO4")
    rep = _report(tmp_path, st)
    got = review_waters(str(model), validation_report=str(rep),
                        out_dir=str(tmp_path / "out"),
                        removal_rule="report_flagged", remove_additives=True)
    assert got["removed_additives"] == []
    assert [v["where"] for v in got["additives"]["vetoed"]] == ["S/601"]
    st = gemmi.read_structure(got["output"])
    assert any(r.name == "SO4" for ch in st[0] for r in ch)


# ------------------------------------------------- through the driver

def test_the_driver_sets_aside_only_a_decided_additive():
    from types import SimpleNamespace as NS
    from depverdict.orchestrate import driver as D
    inv = [NS(chain="S", seqid=601, code="SO4", key="S/SO4601"),
           NS(chain="L", seqid=1, code="ATP", key="L/ATP1")]
    rec = {"removed_additives": [
        {"chain": "S", "resnum": 601, "comp": "SO4"},
        {"chain": "L", "resnum": 1, "comp": "ATP"}]}
    kept, aside = D.additives_set_aside(
        inv, {"kwargs": {"remove_additives": True}}, rec)
    assert [i.key for i in aside] == ["S/SO4601"]
    assert [i.key for i in kept] == ["L/ATP1"]
    kept, aside = D.additives_set_aside(inv, {"kwargs": {}}, rec)
    assert aside == [] and len(kept) == 2


def test_the_loop_removes_a_flagged_additive_whose_site_is_empty(
        tmp_path, monkeypatch):
    import importlib.util
    import pathlib
    from depverdict.orchestrate import driver as D
    from depverdict.refine import paired
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "_wrm", here / "test_water_removal_needs_an_empty_site.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    model, st = _model_with_additive(tmp_path, soi="XYZ")
    rep = _report(tmp_path, st)
    (tmp_path / "in" / "maps").mkdir()
    without = st.clone()
    for i in range(len(without[0]) - 1, -1, -1):
        if without[0][i].name == "S":
            without[0].remove_chain("S")
            break
    without.setup_entities()
    input_maps = W._maps(st, tmp_path / "in" / "maps" / "input_maps.mtz")
    omit = W._maps(without, tmp_path / "in" / "maps" / "omit.mtz")
    monkeypatch.setattr(D, "state_of", lambda m, **kw: W._brief(
        m, input_maps if pathlib.Path(m) == model else omit))
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {},
        "undecided_because": "the stand-in states carry no free set"})
    decision = {"operation_id": "solvent.prune", "chosen_by": "a test",
                "because": "a flagged additive", "where": "",
                "kwargs": {"removal_rule": "report_flagged",
                           "remove_additives": True}}
    row = D.iterate(str(model), decision, str(tmp_path / "run" / "cycle"),
                    maps=str(input_maps), report=str(rep), secondary=False,
                    iteration=1, reflections=str(input_maps))
    assert (row.get("ligands_preserved") or {}).get("preserved") is True, (
        row["outcome"], row.get("why"))
    assert row["ligands_preserved"]["additives_removed_as_decided"] == [
        "S/SO4601"]
    assert "S/601" in row["vacated_sites"]["unoccupied"], row["vacated_sites"]
