# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whole-model refinement: the restraints it runs under and the gate on what
it keeps.

The CCP4 monomer library's side-chain targets for some amino acids differ
from the Engh and Huber values the wwPDB report judges by, and a
refinement kept on R-free and the total of validation outliers alone can
add the outliers the report counts. Three rules, each asserted here:

  * the library REFMAC reads (`refine.restraint_library`): CCP4's own, the
    20 amino acids aligned to Engh and Huber, delivered as CLIBD_MON, with
    the program's log required to name it;
  * the X-ray weight: half the matrix weight AUTO reaches on the same
    input (`refmac.AUTO_WEIGHT_FACTOR`);
  * the gate: the local count of polymer standard-geometry outliers
    (`validate.standard_geometry`) is measured for every refinement and
    required, and a refinement whose count cannot be made is not kept and
    closes the operation without stopping the run.

The listing rules and the driver arm need nothing installed. The arms that
run REFMAC, CCP4's Python or the library build need CCP4 and report NOT RUN
without it.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib

import gemmi
import pytest

from depverdict.orchestrate import driver
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


class _SG:
    """`depverdict.validate.standard_geometry`, imported when first used,
    so the driver arms below collect and run on a tree without it."""
    def __getattr__(self, name):
        import importlib
        return getattr(importlib.import_module(
            "depverdict.validate.standard_geometry"), name)


SG = _SG()


# ------------------------------------------------------- the listing rules

def _row(kind, resname, atoms, z, *, resseqs=None, model=None):
    resseqs = resseqs or ["10"] * len(atoms)
    return {"chain": "A", "resnum": resseqs[1 if kind == "bonds" else 1],
            "icode": "", "alt": "", "resname": resname, "atoms": atoms,
            "resnames": [resname] * len(atoms), "resseqs": resseqs,
            "model": model if model is not None else 1.0,
            "ideal": 0.0, "sigma": 1.0, "z": z}


def _scores(bonds=(), angles=(), planes=()):
    return {"bonds": list(bonds), "angles": list(angles),
            "planes": list(planes)}


def _one_residue_model(tmp_path):
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    return str(SYNTH)


def test_a_row_is_listed_past_z_five_at_a_standard_residue(tmp_path):
    m = _one_residue_model(tmp_path)
    listed = SG.listed(_scores(angles=[
        _row("angles", "ASP", ["CA", "CB", "CG"], 6.0),
        _row("angles", "ASP", ["CB", "CG", "OD1"], 4.99),
        _row("angles", "MSE", ["CA", "CB", "CG"], 9.0)]), m)
    angles = [k for k in listed if k[0] == "angle"]
    assert len(angles) == 1, listed
    assert angles[0][1:4] == ("A", "10", "") and angles[0][5] == "CA|CB|CG"


def test_the_plane_rule_and_the_count_change(tmp_path):
    m = _one_residue_model(tmp_path)
    plane = {"residues": [["A", "10", ""]], "resnames": ["ARG"],
             "atoms": ["CD", "NE", "CZ", "NH1", "NH2"], "alt": "",
             "rms_unweighted": 0.08}
    flat = dict(plane, rms_unweighted=0.07)
    got = SG.listed(_scores(planes=[plane, flat]), m)
    assert [k for k in got if k[5] == "sidechain"] == [
        ("planarity", "A", "10", "", "", "sidechain")]
    before = {"counted": True, "n": 1, "by_kind": {}, "rows": ["a"]}
    after = {"counted": True, "n": 3, "by_kind": {}, "rows": ["b", "c", "d"]}
    c = SG.compare(before, after)
    assert c["compared"] and c["rose"] and c["difference"] == 2
    assert c["new"] == ["b", "c", "d"] and c["gone"] == ["a"]
    n = SG.compare(before, {"counted": False, "why_not": "no worker"})
    assert n["compared"] is False and "no worker" in n["why_not"]


def _ccp4_python():
    if SG.ccp4_python() is None:
        pytest.skip("NOT RUN, not a pass: CCP4's Python is not installed "
                    "here, so the cctbx restraints the count rests on are "
                    "absent")


def test_the_count_sees_a_planted_outlier(tmp_path):
    """CCP4. An alanine at the monomer library's ideal coordinates counts no
    outlier; the same residue with its CB moved by 0.6 A counts at least one
    new row at that residue."""
    _ccp4_python()
    from depverdict.geometry import coot_rsr
    try:
        fx = coot_rsr.probe_fixture(tmp_path)
    except coot_rsr.MiniRsrUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    before = SG.count(str(fx["model"]), work_dir=str(tmp_path / "w"))
    assert before["counted"], before.get("why_not")
    st = gemmi.read_structure(str(fx["model"]))
    cb = st[0]["A"][0].find_atom("CB", "*")
    cb.pos = gemmi.Position(cb.pos.x + 0.6, cb.pos.y, cb.pos.z)
    planted = tmp_path / "planted.pdb"
    st.write_pdb(str(planted))
    after = SG.count(str(planted), work_dir=str(tmp_path / "w"))
    assert after["counted"], after.get("why_not")
    c = SG.compare(before, after)
    assert c["rose"] and c["new"], c


# ------------------------------------------------------------- the library

def _ccp4_library(monkeypatch, tmp_path):
    from depverdict.refine import restraint_library as RL
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    try:
        RL.sources()
    except RL.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    return RL


def test_the_aligned_library_carries_the_report_s_targets(tmp_path,
                                                          monkeypatch):
    """CCP4. Built from CCP4's own files, checked on every use, and a
    rewritten file that no longer carries the aligned value is refused."""
    RL = _ccp4_library(monkeypatch, tmp_path)
    lib = RL.aligned_library()
    d = pathlib.Path(lib["directory"])
    assert lib["clibd_mon"].endswith(os.sep)
    assert lib["changed"]["ARG"]["arg_plane"]["replaced"] == [
        "plan-2", "plan-3"]
    assert RL.verify(d, RL.sources()) == []
    asp = d / "a" / "ASP.cif"
    asp.write_text(asp.read_text().replace("112.600", "115.436"))
    with pytest.raises(RL.LibraryUnavailable):
        RL.aligned_library()


def test_a_refinement_reads_the_aligned_library_at_half_the_auto_weight(
        tmp_path, monkeypatch):
    """CCP4. One cycle of REFMAC on the synthetic model: the log names the
    aligned library, the weight is half of AUTO's, and the keyword file
    keeps the protocol as asked while the second pass's file carries the
    matrix weight."""
    # The library module is not imported here, so on a tree without it this
    # arm runs the refinement and fails on what the record says.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    from depverdict.refine import refmac
    try:
        refmac.find_refmac()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    mtz = HERE / "synthetic" / "synthetic.mtz"
    if not (SYNTH.is_file() and mtz.is_file()):
        pytest.skip("NOT RUN, not a pass: the synthetic fixture is absent")
    r = refmac.run(str(SYNTH), str(mtz), str(tmp_path / "out"), ncyc=1)
    lib = r.get("restraint_library") or {}
    assert lib.get("named_in_the_log") and all(
        n.startswith(lib["directory"]) for n in lib["named_in_the_log"]), lib
    assert "/lib/data/monomers" not in " ".join(lib["named_in_the_log"])
    w = r.get("x_ray_weight") or {}
    assert w.get("auto_matrix_weight"), w
    assert w["matrix_weight_used"] == pytest.approx(
        refmac.AUTO_WEIGHT_FACTOR * w["auto_matrix_weight"])
    asked = pathlib.Path(r["keyword_file"]).read_text().lower()
    run = pathlib.Path(w["keywords_run"]).read_text().lower()
    assert "weight auto" in asked and "weight matrix" not in asked
    assert "weight matrix" in run and "weight auto" not in run


# ------------------------------------------------------ the gate, in a run

def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_gate", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _counts_measured(monkeypatch):
    """The total of validation outliers a refinement is judged on, measured
    on both models with one value, as the neighbouring driver tests do."""
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {"n": 3})


def test_a_refinement_whose_count_cannot_be_made_closes_its_route(
        tmp_path, monkeypatch):
    """A refinement cycle is counted and the count is required: one that
    could not be counted is NOT JUDGED and not kept, the operation is closed,
    and the run goes on to the next route."""
    H = _harness()
    resolved = H.stub_resolved(op_id="refine.refmac")
    resolved["record"]["claim"] = "refinement"
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH) for _ in range(6)])
    _counts_measured(monkeypatch)
    monkeypatch.setattr(driver, "standard_geometry_of", lambda p, w: {
        "counted": False, "why_not": "the test withholds the worker"},
        raising=False)
    seq = [H.decision(operation_id="refine.refmac"),
           H.decision(operation_id="stub.next")]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=True, r_free_interval=0.0030,
                     phase_gate=False)
    assert rec["outcomes"][0] == "NOT_JUDGED", rec["outcomes"]
    assert len(rec["outcomes"]) == 2, rec["outcomes"]
    # The stub stands in for every operation here, so the second decision
    # is judged as a refinement too; what matters is that the first closed
    # its own route and the run went on to it.
    assert rec["routes_closed"][0]["closes"] == ["refine.refmac"]
    assert rec["routes_closed"][0]["scope"] == "NOT_JUDGED"


def test_a_counted_refinement_that_adds_outliers_is_rolled_back(
        tmp_path, monkeypatch):
    H = _harness()
    resolved = H.stub_resolved(op_id="refine.refmac")
    resolved["record"]["claim"] = "refinement"
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH) for _ in range(6)])
    counts = {}

    def fake(p, w):
        n = 2 if str(p) == str(H.SYNTH) else 5
        return {"counted": True, "n": n, "by_kind": {"angle": n},
                "rows": [f"angle A {i}" for i in range(n)]}
    _counts_measured(monkeypatch)
    monkeypatch.setattr(driver, "standard_geometry_of", fake, raising=False)
    seq = [H.decision(operation_id="refine.refmac")]
    rec = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=True, r_free_interval=0.0030,
                     phase_gate=False)
    assert rec["outcomes"] == ["ROLLED_BACK"], rec["outcomes"]


def test_a_diverged_refinement_is_recognised():
    """A solver that returned NaN is a divergence; a converging log is not,
    and neither is an R-free that rose, which is the judge's to weigh. A
    refinement at half the AUTO weight was seen to diverge this way (R-free
    0.2684 to 0.6261), and the wrapper recognises it rather than handing
    the result to the judge."""
    from depverdict.refine import refmac
    nan = (" iters          200   7.0E-09   9.3E-14  0.93  9.9E-14\n"
           " iters         5000              NaN              NaN  2.7E-09\n")
    assert "NaN" in refmac.diverged(nan)
    assert refmac.diverged(" iters 200 7.0E-09 9.3E-14\n") is None
    assert refmac.diverged("") is None
    assert issubclass(refmac.RefinementDiverged, refmac.RefmacFailed)
    assert refmac.RefinementDiverged.scope == "ROUTE"


def test_the_halved_weight_applies_to_whole_model_refmac5_only():
    """The factor was measured on whole-model refinement by refmac5. Every
    other form runs once, at the keywords' weight: on a TLS model refined
    coordinates-only, a first pass at AUTO and a second at the halved weight
    made REFMAC fail intermittently where one pass does not."""
    from depverdict.refine import refmac
    f = refmac.halved_weight_applies
    base = dict(positions_only=False, tls_restart=False, tlsin=False,
                named_hold=False, refmacat=False)
    assert f(**base) is True
    for k in base:
        assert f(**{**base, k: True}) is False, k
