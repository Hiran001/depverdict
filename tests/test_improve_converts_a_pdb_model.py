# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A PDB-format model given to the decision loop (`--improve`, the server's
`improve`, `driver.run`) is converted to mmCIF before the first cycle, as
the end-to-end chain converts it, so every cycle edits the converted file
and no geometry edit meets a PDB file. Where the converter cannot run, the
run is refused before its directory exists, and the command line exits 2
with the reason rather than a traceback. An mmCIF model is passed through
unchanged.

The model is `tests/synthetic/synthetic.cif`, written as PDB here. The
converter and the state briefs are stubs except in the one arm that runs
CCP4's `pdb_extract`, which reports that it could not run where CCP4 is
absent.
"""
from __future__ import annotations

import hashlib
import pathlib
import shutil

import gemmi
import pytest

from depverdict import convert
from depverdict.orchestrate import driver

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"


def _pdb(tmp_path) -> pathlib.Path:
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    p = tmp_path / "inputs" / "model.pdb"
    p.parent.mkdir(parents=True, exist_ok=True)
    st.write_pdb(str(p))
    assert convert.is_pdb_format(p), p
    return p


def _matching_report(tmp_path) -> pathlib.Path:
    """A validation report naming every residue of the model as the model
    names it, so the loop's check of the report against its starting
    model (`driver.report_identity`) agrees and the arm reaches the step
    it is about."""
    st = gemmi.read_structure(str(SYNTH))
    body = "".join(
        f'<ModelledSubgroup chain="{ch.name}" resnum="{r.seqid.num}" '
        f'resname="{r.name}" rsrz="0.10" rscc="0.95" rama="Favored" '
        f'rota="Favored"/>' for ch in st[0] for r in ch)
    p = tmp_path / "inputs" / "matching_validation.xml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('<?xml version="1.0"?><wwPDB-validation-information>'
                 '<Entry pdbid="TEST" PDB-resolution="2.00"/>' + body
                 + '</wwPDB-validation-information>')
    return p


def _brief(model):
    m = pathlib.Path(model)
    return {"model": {"path": str(m), "chains": ["A"], "n_atoms": 0,
                      "spacegroup": "P 1", "sha256_12":
                          hashlib.sha256(m.read_bytes()).hexdigest()[:12]},
            "independent_quality": {}, "global_fit": {"recalculated": {}},
            "disordered_regions": {"do_not_fit": []}, "n_not_measured": 0}


def _stub_states(monkeypatch, seen):
    def fake_state_of(model, **kw):
        seen.append(str(model))
        return _brief(model)
    monkeypatch.setattr(driver, "state_of", fake_state_of)


def _stub_converter(monkeypatch, calls, usable=True):
    monkeypatch.setattr(convert, "available", lambda: (
        {"usable": True, "program": "a stub", "how": "a test"} if usable
        else {"usable": False, "program": None, "how": None,
              "why": "the converter is absent in this test."}))

    def to_mmcif(model, out_dir=None, **kw):
        calls.append(str(model))
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        dest = d / (pathlib.Path(model).stem + ".cif")
        shutil.copyfile(SYNTH, dest)
        return {"converted": True, "path": str(dest), "program": "a stub",
                "note": "converted by a stub"}
    monkeypatch.setattr(convert, "to_mmcif", to_mmcif)


def test_a_pdb_model_is_converted_before_the_first_cycle(tmp_path,
                                                         monkeypatch):
    src = _pdb(tmp_path)
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls)
    out = driver.run(str(src), lambda s, h: None, str(tmp_path / "run"))
    conv = out.get("input_converted_to_mmcif") or {}
    assert calls == [str(src)], calls
    assert conv.get("from") == str(src), out.get("input_converted_to_mmcif")
    assert conv.get("model", "").endswith(".cif"), conv
    assert out["model_in"] == conv["model"], out["model_in"]
    assert seen and all(not convert.is_pdb_format(p) for p in seen), seen
    assert str(tmp_path / "run") in conv["model"], conv


def test_a_pdb_model_to_compare_with_is_converted_too(tmp_path,
                                                      monkeypatch):
    src = _pdb(tmp_path)
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls)
    out = driver.run(str(SYNTH), lambda s, h: None, str(tmp_path / "run"),
                     compare_to=str(src))
    conv = (out.get("input_converted_to_mmcif") or {}).get("compare_to")
    assert calls == [str(src)], calls
    assert conv and conv["from"] == str(src), out.get(
        "input_converted_to_mmcif")


def test_an_mmcif_model_is_passed_through_unchanged(tmp_path, monkeypatch):
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls)
    out = driver.run(str(SYNTH), lambda s, h: None, str(tmp_path / "run"))
    assert calls == [], calls
    assert out.get("input_converted_to_mmcif") is None, out.get(
        "input_converted_to_mmcif")
    assert out["model_in"] == str(SYNTH), out["model_in"]


def test_a_pdb_model_that_cannot_be_converted_is_refused_first(tmp_path,
                                                               monkeypatch):
    src = _pdb(tmp_path)
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls, usable=False)
    with pytest.raises(driver.DriverError) as exc:
        driver.run(str(src), lambda s, h: None, str(tmp_path / "run"))
    assert "PDB format" in str(exc.value), exc.value
    assert "the converter is absent in this test." in str(exc.value)
    assert not (tmp_path / "run").exists(), (
        "the refusal arrived after the run's directory was made")
    assert seen == [] and calls == [], (seen, calls)


def test_the_command_line_reports_the_refusal_and_exits_2(tmp_path,
                                                         monkeypatch,
                                                         capsys):
    from depverdict import cli
    from depverdict.orchestrate import policy
    src = _pdb(tmp_path)
    sf = tmp_path / "inputs" / "data.mtz"
    sf.write_bytes(b"not read in this test")
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls, usable=False)

    def none_chooser():
        def choose(state, rows):
            return None
        choose.why = {}
        return choose
    monkeypatch.setattr(policy, "chooser", none_chooser)
    rc = cli.main([str(src), "--improve", "--sf", str(sf),
                   "--out-dir", str(tmp_path / "run")])
    err = capsys.readouterr().err
    assert rc == 2, (rc, err)
    assert "could not be performed" in err and "PDB format" in err, err
    assert not (tmp_path / "run").exists()


def test_the_server_reports_the_refusal_as_not_run(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("mcp", reason="could not run: the optional mcp package is not installed")
    from depverdict import server
    src = _pdb(tmp_path)
    sf = tmp_path / "inputs" / "data.mtz"
    sf.write_bytes(b"not read in this test")
    seen, calls = [], []
    _stub_states(monkeypatch, seen)
    _stub_converter(monkeypatch, calls, usable=False)
    got = server.improve(str(src), str(sf), str(tmp_path / "run"))
    assert got.startswith("NOT RUN"), got
    assert "PDB format" in got, got
    assert not (tmp_path / "run").exists()


def test_the_end_to_end_chain_records_the_refusal(tmp_path, monkeypatch):
    """Where the chain's own conversion fails and the loop then refuses the
    PDB-format model, the round returns a record (not started, nothing
    judged, the reason named) instead of raising. No consent is given, so
    nothing is requested; the baseline report names the model's own
    residues, so the loop's check of the report against the model agrees
    and the conversion is the step that refuses."""
    from depverdict import endtoend
    src = _pdb(tmp_path)

    def fails(*a, **k):
        raise convert.ConversionError("a conversion failure planted here")
    monkeypatch.setattr(convert, "available", lambda: {
        "usable": True, "program": "a stub", "how": "a test"})
    monkeypatch.setattr(convert, "to_mmcif", fails)
    got = endtoend.chain(
        str(src), str(tmp_path / "run"),
        structure_factors=str(ROOT / "tests" / "synthetic" / "synthetic.mtz"),
        report_before=str(_matching_report(tmp_path)))
    assert got.get("execution") == "not started", got.get("execution")
    assert got.get("exit") == 3, got.get("exit")
    assert got.get("local_loop", {}).get("ran") is False, got.get(
        "local_loop")
    assert "conversion failure planted here" in str(got.get("why")), \
        got.get("why")
    assert got.get("fetches_performed") == 0, got.get("fetches_performed")


def test_any_conversion_failure_is_a_refusal(tmp_path, monkeypatch):
    """A converter that times out is the loop's refusal too, and the chain
    records it: not only the converter's own error type."""
    import subprocess
    from depverdict import endtoend
    src = _pdb(tmp_path)
    seen = []
    _stub_states(monkeypatch, seen)
    monkeypatch.setattr(convert, "available", lambda: {
        "usable": True, "program": "a stub", "how": "a test"})

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(["pdb_extract"], 1800)
    monkeypatch.setattr(convert, "to_mmcif", slow)
    with pytest.raises(driver.DriverError) as exc:
        driver.run(str(src), lambda s, h: None, str(tmp_path / "run"))
    assert "TimeoutExpired" in str(exc.value), exc.value
    got = endtoend.chain(
        str(src), str(tmp_path / "chain"),
        structure_factors=str(ROOT / "tests" / "synthetic" / "synthetic.mtz"),
        report_before=str(_matching_report(tmp_path)))
    assert got.get("execution") == "not started", got.get("execution")
    assert "TimeoutExpired" in str(got.get("why")), got.get("why")


def test_a_loop_that_stops_without_a_summary_is_recorded(tmp_path,
                                                         monkeypatch):
    """Where the loop has written its log and then raises, the chain's
    record says it ran and that whether it completed is unknown (exit 2)."""
    from depverdict import endtoend

    def stops(model, choose, out_dir, **k):
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "decision_log.jsonl").write_text("{}\n")
        raise driver.DriverError("a stop planted here")
    monkeypatch.setattr(driver, "run", stops)
    got = endtoend.chain(
        str(SYNTH), str(tmp_path / "chain"),
        structure_factors=str(ROOT / "tests" / "synthetic" / "synthetic.mtz"),
        report_before=str(ROOT / "tests" / "synthetic"
                          / "sample_validation.xml"))
    assert got.get("local_loop", {}).get("ran") is True, got.get("local_loop")
    assert got.get("execution") == "unknown", got.get("execution")
    assert got.get("exit") == 2, got.get("exit")
    assert "a stop planted here" in str(got.get("why")), got.get("why")


def test_a_pdb_model_through_the_real_converter(tmp_path, monkeypatch):
    """CCP4's `pdb_extract`, where it is installed: the loop's input is an
    mmCIF carrying every atom of the PDB file."""
    av = convert.available()
    if not av.get("usable"):
        pytest.skip(f"COULD NOT RUN: {av.get('why')}")
    src = _pdb(tmp_path)
    seen = []
    _stub_states(monkeypatch, seen)
    out = driver.run(str(src), lambda s, h: None, str(tmp_path / "run"))
    conv = out.get("input_converted_to_mmcif") or {}
    assert conv.get("model"), out.get("input_converted_to_mmcif")
    got = pathlib.Path(conv["model"])
    assert got.is_file() and not convert.is_pdb_format(got), got
    n_in = gemmi.read_structure(str(src))[0].count_atom_sites()
    n_out = gemmi.read_structure(str(got))[0].count_atom_sites()
    assert n_in == n_out, (n_in, n_out)
