# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for a run on an archive entry as deposited.

An archive entry's reflections are a structure-factor mmCIF and its
refinement program carries the observed amplitude through as `FP`. Each
control here builds its input: the synthetic model and its reflections,
or small invented reflection files. None needs CCP4 or the network.

  * a cycle whose operation wrote nothing and whose record restates the
    run's reflection file reads as a cycle that wrote nothing, while a
    coordinate file the operation wrote under an unknown key is still
    refused;
  * the library-free map route and the paired-refinement truncation read
    a structure-factor mmCIF;
  * the paired R-free interval reads the observed amplitude under `FP`,
    records every definition it could not read, and where no interval
    can be computed the bar is the declared R-free tolerance, labelled as
    the fallback in the row and in the readable log.
"""
import importlib.util
import json
import pathlib

import gemmi
import numpy as np
import pytest

from depverdict.orchestrate import driver
from depverdict.refine import paired

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"
SYNTH_MTZ = HERE / "synthetic" / "synthetic.mtz"


def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _as_sf_mmcif(src, dest):
    """The synthetic reflections written as a structure-factor mmCIF, as
    the archive distributes them."""
    mtz = gemmi.read_mtz_file(str(src))
    conv = gemmi.MtzToCif()
    pathlib.Path(dest).write_text(conv.write_cif_to_string(mtz))
    return str(dest)


# ------------------------------------------- a record restating an input

def test_a_record_restating_the_reflection_file_is_a_cycle_that_wrote_nothing(
        tmp_path, monkeypatch):
    H = _H()
    (tmp_path / "input").mkdir()
    sf = _as_sf_mmcif(SYNTH_MTZ, tmp_path / "input" / "entry-sf.cif")

    def solve_like(*, model, out_dir, **kw):
        pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
        # Both arms refused, so no model; the record names the run's
        # reflection file, as `refine.external.solve` does.
        return {"output": None, "ran": True, "model_in": str(model),
                "reflections": sf}

    H.patch(monkeypatch, resolved=H.stub_resolved(solve_like), states=[])
    row = driver.iterate(str(SYNTH), H.decision(), str(tmp_path / "it"),
                         reflections=sf, state_before=H.brief(SYNTH),
                         secondary=False, r_free_interval=0.0047,
                         iteration=1)
    assert row["outcome"] == driver.NO_WRITE, (
        row["outcome"], row["operation"].get("raised"))
    assert not row["operation"].get("raised"), row["operation"]["raised"]


def test_a_model_written_under_an_unknown_key_is_still_refused(
        tmp_path, monkeypatch):
    H = _H()

    def writes_under_another_key(*, model, out_dir, **kw):
        dest = pathlib.Path(out_dir) / "result.cif"
        H.write_moved(model, dest)
        return {"result_model": str(dest)}

    H.patch(monkeypatch, resolved=H.stub_resolved(writes_under_another_key),
            states=[])
    row = driver.iterate(str(SYNTH), H.decision(), str(tmp_path / "it"),
                         state_before=H.brief(SYNTH), secondary=False,
                         r_free_interval=0.0047, iteration=1)
    assert row["outcome"] == driver.OPERATION_FAILED, row["outcome"]
    assert row["operation"]["raised"]["type"] == "UnrecognisedOutputKey"


# -------------------------------------------- reflections given as mmCIF

def test_the_library_free_map_reads_a_structure_factor_mmcif(tmp_path):
    from depverdict import maps_from_model
    sf = _as_sf_mmcif(SYNTH_MTZ, tmp_path / "entry-sf.cif")
    r = maps_from_model.compute(str(SYNTH), sf, str(tmp_path / "m.mtz"))
    assert r["route"] == maps_from_model.ROUTE_COMPUTED
    assert r["observations_format"] == "sf-mmcif"
    assert r["n_reflections"] > 1000, r["n_reflections"]
    labels = {c.label for c in gemmi.read_mtz_file(r["output"]).columns}
    assert {"FWT", "PHWT", "DELFWT", "PHDELWT"} <= labels


def test_the_paired_truncation_reads_a_structure_factor_mmcif(tmp_path):
    sf = _as_sf_mmcif(SYNTH_MTZ, tmp_path / "entry-sf.cif")
    r = paired.truncate(sf, 3.0, str(tmp_path / "cut.mtz"))
    assert 0 < r["reflections_after"] < r["reflections_before"], r
    assert gemmi.read_mtz_file(r["path"]).resolution_high() >= 2.999


# ------------------------------------------------ the paired interval

def _scored(path, fo, fc, flags, amplitude_label="FP"):
    """An invented scored file: Miller indices, a free flag, the observed
    amplitude under `amplitude_label`, and one calculated amplitude."""
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 1")
    m.cell = gemmi.UnitCell(40, 50, 60, 90, 90, 90)
    m.add_dataset("invented")
    for lab, typ in (("FreeR_flag", "I"), (amplitude_label, "F"),
                     ("FC_ALL_LS", "F")):
        m.add_column(lab, typ)
    n = len(fo)
    hkl = np.array([(h, k, l) for h in range(1, 40) for k in range(0, 30)
                    for l in range(0, 30)][:n], dtype=float)
    m.set_data(np.column_stack([hkl, flags, fo, fc]).astype(np.float32))
    m.write_to_file(str(path))
    return str(path)


def _pair(tmp_path, amplitude_label="FP"):
    """Two scored files and, beside them, the refinement log the interval
    reads its free flag from: REFMAC's own lines for a free set flagged 0."""
    tmp_path = pathlib.Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "refmac.log").write_text(
        "  Free R exclusion - flag equals:     0\n"
        "FreeR flag                            0\n")
    rng = np.random.default_rng(7)
    n = 3000
    flags = np.where(rng.random(n) < 0.08, 0.0, 1.0)
    fo = rng.gamma(4.0, 50.0, n)
    fc_a = fo * (1 + rng.normal(0, 0.22, n))
    fc_b = fo * (1 + rng.normal(0, 0.215, n))
    a = _scored(tmp_path / "a.mtz", fo, np.abs(fc_a), flags, amplitude_label)
    b = _scored(tmp_path / "b.mtz", fo, np.abs(fc_b), flags, amplitude_label)
    free = flags == 0
    ra = float(np.abs(fo[free] - np.abs(fc_a[free])).sum()
               / np.abs(fo[free]).sum())
    rb = float(np.abs(fo[free] - np.abs(fc_b[free])).sum()
               / np.abs(fo[free]).sum())
    return a, b, round(ra, 4), round(rb, 4)


def test_the_interval_reads_the_observed_amplitude_under_fp(tmp_path):
    a, b, ra, rb = _pair(tmp_path, "FP")
    iv = paired.free_set_interval(a, b, ra, rb)
    assert iv["interval"] is not None, iv.get("undecided_because")
    assert iv["definition_used"] == "FC_ALL_LS"
    assert iv["by_definition"]["FC_ALL_LS"]["reproduces_the_printed_value"]


def test_a_definition_that_cannot_be_read_is_recorded_and_not_called_compared(
        tmp_path):
    a, b, ra, rb = _pair(tmp_path, "OBS_NOBODY_USES")
    iv = paired.free_set_interval(a, b, ra, rb)
    assert iv["interval"] is None
    assert set(iv["by_definition"]) == set(paired.FC_CANDIDATES)
    assert all(v["compared"] is False for v in iv["by_definition"].values())
    assert "could be compared" in iv["undecided_because"]


def _state(r_free, maps):
    return {"global_fit": {"recalculated": {
        "r_free": {"status": "MEASURED", "value": r_free},
        "map_coefficients": ({"status": "MEASURED", "value": maps}
                             if maps else
                             {"status": "NOT MEASURED", "value": None,
                              "reason": "none in this fixture"})}}}


def test_no_interval_for_a_measured_pair_falls_back_to_the_declared_tolerance(
        tmp_path):
    from depverdict import endtoend
    # Every definition compared and none reproduces the printed R-free:
    # the bar is the declared tolerance, labelled.
    a, b, ra, rb = _pair(tmp_path / "far", "FP")
    value, source = driver.pair_interval(_state(ra + 0.05, a),
                                         _state(rb + 0.05, b))
    assert value == endtoend.ARCHIVE_TOLERANCE["DCC_Rfree"]
    assert source["fallback"] is True
    assert source["declared_as"] == driver.R_FREE_FALLBACK_DECLARED_AS
    assert set(source["by_definition"]) == set(paired.FC_CANDIDATES)
    # No definition could be read, or there is no map: nothing was
    # compared, which is not the fallback's case, so there is no bar.
    a, b, ra, rb = _pair(tmp_path / "unread", "OBS_NOBODY_USES")
    value, source = driver.pair_interval(_state(ra, a), _state(rb, b))
    assert value is None and not driver._is_fallback(source), source
    value, source = driver.pair_interval(_state(ra, None), _state(rb, None))
    assert value is None and "map coefficients" in source["none"]


def test_a_computed_interval_is_not_a_fallback(tmp_path):
    a, b, ra, rb = _pair(tmp_path, "FP")
    value, source = driver.pair_interval(_state(ra, a), _state(rb, b))
    assert value is not None and value != driver.r_free_fallback_bar()
    assert "fallback" not in source and source["definition_used"]


def test_an_unmeasured_r_free_has_no_bar_and_no_fallback():
    value, source = driver.pair_interval(_state(None, None),
                                         _state(0.2713, None))
    assert value is None and "fallback" not in source


def test_a_fallback_bar_is_labelled_in_the_row_and_the_readable_log(
        tmp_path, monkeypatch):
    H = _H()
    seq = [H.decision()]
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH, maps_out="planted.mtz"),
                    H.brief(H.SYNTH, maps_out="planted.mtz")])
    # The fallback's case, planted: a definition compared with the printed
    # R-free and none reproducing it.
    monkeypatch.setattr(paired, "free_set_interval", lambda *a, **k: {
        "interval": None, "by_definition": {"FC_ALL_LS": {
            "n_shared_free": 120, "reproduces_the_printed_value": False}},
        "undecided_because": "no calculated-amplitude definition "
                             "reproduced the printed R-free"})
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections=str(SYNTH_MTZ),
               secondary=False)
    rows = [json.loads(x) for x in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines() if x.strip()]
    src = rows[0]["r_free_interval"]["source"]
    assert src["fallback"] is True, src
    assert rows[0]["r_free_interval"]["value"] == driver.r_free_fallback_bar()
    assert rows[0]["r_free_bar_fallback"]["pairs"], rows[0]
    assert any("FALLBACK" in r for r in rows[0]["verdict"]["reasons"])
    md = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    assert "R-free bar: FALLBACK" in md


def test_the_run_record_names_the_test_set_of_the_run_input(
        tmp_path, monkeypatch):
    """The run record carries the test set the run input's R-free was
    measured on, read from the input's state, and where there is none it
    says which case applies. Three runs: a state carrying a test-set
    record, a measured state on an MTZ carrying none, and an input whose
    R-free was not measured."""
    H = _H()
    planted = {"identified": True, "rewritten": True,
               "source": "planted by this arm"}
    carried = H.brief(H.SYNTH)
    carried["global_fit"]["recalculated"]["test_set"] = planted
    cases = (("carried", carried, planted, None),
             ("mtz", H.brief(H.SYNTH), None, "read an MTZ"),
             ("unmeasured", H.brief(H.SYNTH, r_free=None), None,
              "no measured R-free"))
    for name, first, want, because in cases:
        H.patch(monkeypatch, resolved=H.stub_resolved(), states=[first])
        out = tmp_path / name
        got = driver.run(str(H.SYNTH), lambda s, rows: None, str(out),
                         reflections=str(SYNTH_MTZ), secondary=False)
        rec = json.loads((out / "run_record.json").read_text())
        for summary in (got, rec):
            assert summary["test_set_of_the_run_input"] == want, (
                name, summary["test_set_of_the_run_input"])
            why = summary["test_set_of_the_run_input_absent_because"]
            assert (why is None) if because is None else (because in why), (
                name, why)
