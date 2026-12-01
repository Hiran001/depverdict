# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A refused decision's owner is the phase gate's reading of the model.

The gate reads the subject at a decision's site from the model. On a
route that several phases declare, a decision that names no component
cannot be placed from the decision alone, and work for a LATER phase was
recorded as left behind after an EARLIER one. These controls drive the
loop with a ligand decision on `covalent_geometry_by_refinement`, which
the non-negotiable and ligand phases both declare, and with a water
decision on `declash`, which three phases declare. Each must advance the
run to the phase the gate names and run there; neither is left behind.

The model is the synthetic fixture with one invented component and one
water added by gemmi, written into the test's own directory. The
operation is the stub of `tests/test_orchestrate_driver.py`, judged as a
local correction, so every admitted cycle is accepted and the run goes
on to the next decision.

Not established: what a real ligand operation does in that phase. The
controls establish which phase the run gives the work to.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi

from depverdict.orchestrate import driver, phases

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _residue(name, num, element, pos):
    r = gemmi.Residue()
    r.name = name
    r.seqid = gemmi.SeqId(num, " ")
    r.het_flag = "H"
    a = gemmi.Atom()
    a.name = "C1" if element == "C" else "O"
    a.element = gemmi.Element(element)
    a.pos = gemmi.Position(*pos)
    a.occ = 1.0
    a.b_iso = 20.0
    r.add_atom(a)
    return r


def _model(H, d: pathlib.Path) -> pathlib.Path:
    """The synthetic fixture plus a component `XYZ` at L/701 and a water
    at W/1, each in a chain of its own."""
    st = gemmi.read_structure(str(H.SYNTH))
    st.setup_entities()
    lig = gemmi.Chain("L")
    lig.add_residue(_residue("XYZ", 701, "C", (1.0, 1.0, 1.0)))
    wat = gemmi.Chain("W")
    wat.add_residue(_residue("HOH", 1, "O", (4.0, 4.0, 4.0)))
    st[0].add_chain(lig)
    st[0].add_chain(wat)
    st.setup_entities()
    d.mkdir(parents=True, exist_ok=True)
    out = d / "model.cif"
    st.make_mmcif_document().write_file(str(out))
    return out


def _run(H, monkeypatch, model, seq, out):
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(model) for _ in range(10)])
    return driver.run(str(model), lambda s, h: seq.pop(0) if seq else None,
                      str(out), reflections="data.mtz", secondary=False,
                      r_free_interval=0.0030)


def _ran_in(rec, where):
    return [v["phase"] for v in rec["phase_decisions"]
            if v.get("where") == where and v.get("admitted")]


def test_ligand_work_on_a_shared_route_runs_in_the_ligand_phase(
        tmp_path, monkeypatch):
    H = _harness()
    model = _model(H, tmp_path / "in")
    dec = {"operation_id": "refine.external.solve", "where": "L/701",
           "route": "covalent_geometry_by_refinement"}
    v = phases.gate(dec, model=str(model), phase_name="protein_discretionary")
    assert v["admitted"] is False and v["owned_instead_by"] == ["ligand"], v
    seq = [H.decision(route="rotamer_by_density", where="A/3",
                      kwargs={"residue_index": 2}),
           H.decision(route="covalent_geometry_by_refinement",
                      where="L/701", kwargs={"residue_index": 3}),
           H.decision(route="place_waters", kwargs={"residue_index": 4})]
    rec = _run(H, monkeypatch, model, seq, tmp_path / "run")
    assert rec["left_behind_after_their_phase"] == [], (
        f"ligand-phase work was recorded as left behind: "
        f"{rec['left_behind_after_their_phase']}")
    assert ("protein_discretionary", "ligand") in [
        (x["left"], x["entered"]) for x in rec["phase_advances"]], \
        rec["phase_advances"]
    assert _ran_in(rec, "L/701") == ["ligand"], rec["phase_decisions"]
    assert rec["cycles_run"] == 3, rec["outcomes"]


def test_water_work_on_a_shared_route_runs_in_the_solvent_phase(
        tmp_path, monkeypatch):
    H = _harness()
    model = _model(H, tmp_path / "in")
    seq = [H.decision(route="covalent_geometry_by_refinement",
                      where="L/701", kwargs={"residue_index": 3}),
           H.decision(route="declash", where="W/1",
                      kwargs={"residue_index": 5})]
    rec = _run(H, monkeypatch, model, seq, tmp_path / "run")
    assert rec["left_behind_after_their_phase"] == [], (
        f"solvent-phase work offered in the ligand phase was recorded as "
        f"left behind: {rec['left_behind_after_their_phase']}")
    assert _ran_in(rec, "W/1") == ["solvent"], rec["phase_decisions"]
    assert rec["cycles_run"] == 2, rec["outcomes"]


def test_work_for_a_phase_already_left_is_still_left_behind(tmp_path,
                                                            monkeypatch):
    """The other side: a protein decision offered once the run is in the
    solvent phase belongs to an earlier phase and is not run."""
    H = _harness()
    model = _model(H, tmp_path / "in")
    seq = [H.decision(route="place_waters", kwargs={"residue_index": 1}),
           H.decision(route="declash", where="A/3",
                      kwargs={"residue_index": 2}),
           H.decision(route="place_waters", kwargs={"residue_index": 4})]
    rec = _run(H, monkeypatch, model, seq, tmp_path / "run")
    late = rec["left_behind_after_their_phase"]
    assert [(x["where"], x["owned_by"]) for x in late] == [
        ("A/3", "protein_discretionary")], late
    assert rec["cycles_run"] == 2, rec["outcomes"]
