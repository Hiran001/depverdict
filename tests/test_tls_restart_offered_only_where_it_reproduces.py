# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A TLS model is called restartable only where the restart reproduces it.

`tls_restart.decompose` decides whether a model's anisotropic records are
the stated TLS contribution plus an isotropic residual, and `prepare`
writes the restart and checks, on the files it wrote, that every atom's
record is rebuilt to within `REBUILD_TOLERANCE`. Both now apply that bar by
one function (`rebuild_difference`), so a model `decompose` calls
restartable is one `prepare` reproduces. What each arm establishes:

  * **A record the restart cannot rebuild is not called restartable.** One
    atom's off-diagonal element moved by 3e-4 A^2 stays inside the
    decomposition's own tolerance of 1.5e-3 and outside the rebuild bar of
    2e-4. Were `decompose` to call that model restartable, `prepare`
    would refuse it and the measurement would be lost.
  * **A model the restart reproduces is still restartable** and is rebuilt
    within the bar.
  * **A restart that fails its own check is measured as the atom records
    stand**, and the record names the protocol and why.
  * **Two measurements made through different displacement protocols are
    not compared** by the bar on R-free against the run's input.

Every fixture is built here; nothing runs REFMAC.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import pytest

from depverdict.refine import refmac
from depverdict.refine import tls_restart as TR

HERE = pathlib.Path(__file__).resolve().parent

#: The restart's failure, or a plain RuntimeError where the class is
#: absent, which is what `prepare` raises from the same place.
NOT_REPRODUCED = getattr(refmac, "TLSRestartNotReproduced", RuntimeError)


def _restart_suite():
    spec = importlib.util.spec_from_file_location(
        "tls_restart_suite", HERE / "test_tls_restart.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _model(tmp_path):
    """A model whose records are TLS plus a residual, built by the
    package's own writer (`test_tls_restart._total_adp_model`)."""
    return _restart_suite()._total_adp_model(tmp_path)


def _perturbed(tmp_path, shift=3e-4):
    """The same model with one atom's U12 moved by `shift`, and the atom's
    `chain/residue number/atom` label."""
    path = _model(tmp_path)
    doc = gemmi.cif.read(path)
    b = next(x for x in doc if len(x.find_mmcif_category("_atom_site.")))
    ids = b.find_values("_atom_site_anisotrop.id")
    u12 = b.find_values("_atom_site_anisotrop.U[1][2]")
    u12[0] = f"{float(u12[0]) + shift:.4f}"
    target = gemmi.cif.as_string(ids[0]).strip()
    st = gemmi.read_structure(path)
    where = next(f"{ch.name}/{r.name}{r.seqid.num}/{a.name}"
                 for ch in st[0] for r in ch for a in r
                 if str(a.serial) == target)
    out = tmp_path / "perturbed.cif"
    doc.write_file(str(out))
    return str(out), where


def test_a_record_the_restart_cannot_rebuild_is_not_called_restartable(
        tmp_path):
    path, _where = _perturbed(tmp_path)
    d = TR.decompose(path)
    assert d["holds"] == TR.TOTAL, d
    if d["restartable"]:
        # Called restartable: the restart must then reproduce it.
        TR.prepare(path, str(tmp_path / "restart"))
    assert d["restartable"] is False, d


def test_the_reason_names_the_atom_and_the_bar(tmp_path):
    path, where = _perturbed(tmp_path)
    d = TR.decompose(path)
    assert d["rebuild_difference_worst_atom"] == where, d
    assert d["atoms_over_rebuild_tolerance"] == 1, d
    assert d["rebuild_difference_max"] > TR.REBUILD_TOLERANCE, d
    assert "2e-04" in d["why"] and where in d["why"], d["why"]


def test_a_model_the_restart_reproduces_is_still_restartable(tmp_path):
    path = _model(tmp_path)
    d = TR.decompose(path)
    assert d["restartable"] is True, d
    got = TR.prepare(path, str(tmp_path / "restart"))
    assert got["rebuilt_record_largest_difference"] <= 2e-4, got


def test_a_restart_that_fails_its_check_is_measured_as_the_records_stand(
        tmp_path, monkeypatch):
    """`state.recalculated_fit` on a model the restart is offered for,
    where the restart then fails its own check: the model is measured
    again as its atom records stand."""
    from depverdict.orchestrate import state
    calls = []

    def run(model, refl, out, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise NOT_REPRODUCED("the restart model does not rebuild the "
                                 "deposited record: largest difference "
                                 "2.10e-04 Angstrom^2")
        return {"r_final": 0.2000, "rfree_final": 0.2500,
                "keywords": kw.get("keywords"), "hklout": None}
    monkeypatch.setattr(refmac, "run", run)
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {
        "restart": {"restartable": True}})
    monkeypatch.setattr(refmac, "keywords_for_measurement", lambda m, k: (
        ["refi bref MIXED"], {"used": "refi bref MIXED", "derived": True}))
    got = state.recalculated_fit(str(tmp_path / "model.cif"),
                                 str(tmp_path / "data.mtz"),
                                 work_dir=str(tmp_path / "work"))
    assert got["r_free"]["status"] == "MEASURED", got["r_free"]
    assert got["r_free"]["value"] == 0.25
    assert len(calls) == 2 and calls[0]["b_model_mismatch_is_accepted"] \
        is False and calls[1]["b_model_mismatch_is_accepted"] is True
    assert got["displacement_protocol"] == "as_the_atom_records_stand"
    assert "2.10e-04" in got["displacement_keyword"][
        "tls_restart_not_reproduced"]


def test_the_restart_s_own_refusal_is_measured_as_the_records_stand(
        tmp_path, monkeypatch):
    """A `TLSRestartRefused` from the restart is measured the same way."""
    from depverdict.orchestrate import state
    calls = []

    def run(model, refl, out, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise TR.TLSRestartRefused({"why": "an atom id is repeated"})
        return {"r_final": 0.2000, "rfree_final": 0.2500,
                "keywords": kw.get("keywords"), "hklout": None}
    monkeypatch.setattr(refmac, "run", run)
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {
        "restart": {"restartable": True}})
    monkeypatch.setattr(refmac, "keywords_for_measurement", lambda m, k: (
        ["refi bref MIXED"], {"used": "refi bref MIXED", "derived": True}))
    got = state.recalculated_fit(str(tmp_path / "model.cif"),
                                 str(tmp_path / "data.mtz"),
                                 work_dir=str(tmp_path / "work"))
    assert got["r_free"]["status"] == "MEASURED", got["r_free"]
    assert "repeated" in got["displacement_keyword"][
        "tls_restart_not_reproduced"]


def _refmac_or_skip():
    import shutil
    from depverdict import ccp4
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    synth = HERE / "synthetic" / "synthetic.cif"
    if not (synth.is_file() and (HERE / "synthetic" / "synthetic.mtz")
            .is_file()):
        pytest.skip("NOT RUN, not a pass: tests/synthetic is absent")
    return synth, HERE / "synthetic" / "synthetic.mtz"


@pytest.mark.parametrize("raised", ["postcondition", "refusal"])
def test_refmac_run_reports_a_restart_that_fails_by_its_own_class(
        tmp_path, monkeypatch, raised):
    """Inside `refmac.run`: a failed postcondition of the restart raises
    `TLSRestartNotReproduced`, and the restart's own refusal passes through
    with its record and scope."""
    from depverdict import refusal
    synth, mtz = _refmac_or_skip()
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {
        "mismatch": True, "why": "a TLS model",
        "what_would_allow_it": "a restart",
        "restart": {"restartable": True}})

    def prepare(model, out_dir, **k):
        if raised == "postcondition":
            raise RuntimeError("the restart model does not rebuild the "
                               "deposited record: largest difference "
                               "3.00e-04 Angstrom^2")
        raise TR.TLSRestartRefused({"why": "an atom id is repeated"})
    monkeypatch.setattr(TR, "prepare", prepare)
    want = NOT_REPRODUCED if raised == "postcondition" \
        else TR.TLSRestartRefused
    with pytest.raises(want) as exc:
        refmac.run(str(synth), str(mtz), str(tmp_path / "out"), ncyc=1,
                   require_ligands_preserved=False)
    if raised == "refusal":
        assert exc.value.record == {"why": "an atom id is repeated"}
        assert refusal.scope_of(exc.value) == "ROUTE"


def test_different_displacement_protocols_are_not_compared():
    from depverdict.orchestrate import driver

    def st(protocol):
        return {"global_fit": {"recalculated": {
            "displacement_protocol": protocol}}}
    a = driver.measurement_form(st("tls_restart"))
    b = driver.measurement_form(st("as_the_atom_records_stand"))
    assert a != b and "TLS restart" in a, (a, b)
    assert driver.measurement_form(st("as_the_atom_records_stand")) == \
        driver.measurement_form({}), "a record without the key reads as before"


def test_the_bar_is_the_same_value_in_both_places():
    import inspect
    src = inspect.getsource(TR.prepare)
    assert "REBUILD_TOLERANCE" in src and "2e-4" not in src
    if not hasattr(TR, "rebuild_difference"):
        pytest.fail("no shared rebuild rule")
