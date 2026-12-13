# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A report about an earlier model still nominates an additive that has not
moved since.

The decision loop withholds the validation report once a kept cycle has
changed the model, because the report's rows describe atoms that may have
moved. The additive arm of `solvent.prune` reads only the report, so after
the first kept cycle it could not see any candidate. The driver now passes
the withheld report together with the model it scored
(`report_scored_model`), where the operation accepts it, and
`refine.run.report_rows_still_describe` keeps a flagged additive as a
candidate only where its atoms, and the atoms of every residue its flagged
contacts name, are unmoved. The waters are triaged as without a report.
Whether a removal is kept is still decided by the vacated-site judgement on
the recomputed map. Nothing here needs CCP4.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import gemmi

HERE = pathlib.Path(__file__).resolve().parent


def _scored_model(tmp_path):
    """The synthetic model with a sulfate S/601 and a declared subject of
    investigation, as the report scored it."""
    subprocess.run([sys.executable, str(HERE / "make_synthetic.py"),
                    str(tmp_path / "in")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "in" / "synthetic.cif"))
    st.setup_entities()
    ch = gemmi.Chain("S")
    r = gemmi.Residue()
    r.name, r.het_flag, r.seqid = "SO4", "H", gemmi.SeqId(601, " ")
    for name, el, dx, dy in (("S", "S", 0.0, 0.0), ("O1", "O", 1.48, 0.0),
                             ("O2", "O", -1.48, 0.0), ("O3", "O", 0.0, 1.48),
                             ("O4", "O", 0.0, -1.48)):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        a.pos, a.occ, a.b_iso = gemmi.Position(40.0 + dx, 40.0 + dy,
                                               40.0), 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    return st


def _write(st, path):
    st.make_mmcif_document().write_file(str(path))
    path.write_text(path.read_text() + (
        "\nloop_\n_pdbx_entity_instance_feature.ordinal\n"
        "_pdbx_entity_instance_feature.comp_id\n"
        "_pdbx_entity_instance_feature.feature_type\n"
        "1 XYZ 'SUBJECT OF INVESTIGATION'\n"))
    return path


def _report(tmp_path, st):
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


def _moved(st, chain, num, dz):
    st2 = st.clone()
    for r in st2[0][chain]:
        if r.seqid.num == num:
            for a in r:
                a.pos = gemmi.Position(a.pos.x, a.pos.y, a.pos.z + dz)
    return st2


def test_an_unmoved_flagged_additive_is_removed_after_the_model_changed(
        tmp_path):
    from depverdict.refine.run import review_waters
    st = _scored_model(tmp_path)
    scored = _write(st, tmp_path / "in" / "scored.cif")
    rep = _report(tmp_path, st)
    # A kept cycle moved a polymer residue far from the sulfate.
    now = _write(_moved(st, "A", 3, 0.4), tmp_path / "in" / "now.cif")
    got = review_waters(str(now), validation_report=str(rep),
                        report_scored_model=str(scored),
                        out_dir=str(tmp_path / "out"),
                        removal_rule="report_flagged", remove_additives=True)
    assert [a["where"] for a in got["removed_additives"]] == ["S/601"], \
        got["additives"]
    assert got["additives"]["carried_from"]["scored_model"] == str(scored)
    assert got["per_water_records_from"] == "the model itself"


def test_a_flagged_additive_that_moved_is_not_carried(tmp_path):
    from depverdict.refine.run import review_waters
    st = _scored_model(tmp_path)
    scored = _write(st, tmp_path / "in" / "scored.cif")
    rep = _report(tmp_path, st)
    now = _write(_moved(st, "S", 601, 0.1), tmp_path / "in" / "now.cif")
    got = review_waters(str(now), validation_report=str(rep),
                        report_scored_model=str(scored),
                        out_dir=str(tmp_path / "out"),
                        removal_rule="report_flagged", remove_additives=True)
    assert got["removed_additives"] == []
    nc = got["additives"]["not_carried"]
    assert [x["where"] for x in nc] == ["S/601"] and "moved" in nc[0]["why"]


def test_the_driver_passes_the_withheld_report_with_the_model_it_scored():
    from depverdict.orchestrate import driver
    from test_orchestrate_driver import stub_resolved, decision
    r = stub_resolved(optional={"validation_report": "", "remove_additives":
                                False, "report_scored_model": ""})
    built = driver._build_kwargs(r, decision(), model="now.cif",
                                 out_dir="o", maps=None, reflections=None,
                                 report="val.xml", report_current=False,
                                 report_bound_to="input.cif")
    assert built["kwargs"]["validation_report"] == "val.xml"
    assert built["kwargs"]["report_scored_model"] == "input.cif"
    assert built["validation_report_carried_with_its_model"] == "input.cif"
    # An operation that cannot restrict itself is still not given it.
    r = stub_resolved(optional={"validation_report": ""})
    built = driver._build_kwargs(r, decision(), model="now.cif",
                                 out_dir="o", maps=None, reflections=None,
                                 report="val.xml", report_current=False,
                                 report_bound_to="input.cif")
    assert "validation_report" not in built["kwargs"]
    assert built["validation_report_withheld"]


def test_after_a_kept_cycle_the_loop_still_gives_the_report_to_an_operation_that_can_use_it(
        tmp_path, monkeypatch):
    """Through the loop itself, which both releases have: cycle 1 keeps a
    write, so the report no longer describes the current model. Cycle 2
    is an operation that declares `report_scored_model`; it is given the
    report together with the model the report scored. Before this change
    it was given nothing, so the additive arm never saw a candidate after
    the first kept cycle."""
    from depverdict.orchestrate import driver
    from test_orchestrate_driver import (SYNTH, brief, decision, patch,
                                         stub_call, stub_resolved)
    seen = []

    def op(*, model, out_dir, validation_report="", report_scored_model="",
           **kw):
        seen.append({"validation_report": validation_report,
                     "report_scored_model": report_scored_model})
        return stub_call(model=model, out_dir=out_dir, **kw)

    (tmp_path / "inputs").mkdir()
    report = tmp_path / "inputs" / "val.xml"
    report.write_text("<wwPDB-validation-information/>\n")
    patch(monkeypatch,
          resolved=stub_resolved(op, optional={"validation_report": "",
                                               "report_scored_model": "",
                                               "residue_index": 0}),
          states=[brief(SYNTH)] * 3)
    seq = [decision(), decision(kwargs={"residue_index": 3})]
    out = driver.run(str(SYNTH), lambda state, history:
                     (seq.pop(0) if seq else None), str(tmp_path / "out" / "run"),
                     reflections="data.mtz", report=str(report),
                     secondary=False, r_free_interval=0.0030)
    assert out["outcomes"][:2] == [driver.ACCEPTED, driver.ACCEPTED], \
        out["outcomes"]
    assert len(seen) == 2, seen
    assert seen[0]["validation_report"] == str(report), seen
    assert seen[1]["validation_report"] == str(report), seen
    assert pathlib.Path(seen[1]["report_scored_model"]).resolve() == \
        SYNTH.resolve(), seen
