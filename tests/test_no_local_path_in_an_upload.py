# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A file sent to the validation service carries no local path in its content.

A request to the wwPDB validation service sends the model and, when
supplied, the reflections. Each is staged under a fixed basename, which
covers the name of the file. These controls cover the content: the
reflection file converted from MTZ, and any text copy staged for upload.

On nothing: the reader returns an empty list when nothing is staged, and
the request path is exercised with a staged model in both arms, so an
empty result here is always a statement about files that were read.
"""
from __future__ import annotations

import pathlib

import gemmi
import numpy
import pytest

from depverdict import convert
from depverdict import fetch_report as FR

SYNTH = pathlib.Path(__file__).resolve().parent / "synthetic"


def _mtz(directory: pathlib.Path) -> pathlib.Path:
    """A small merged MTZ whose path, title and dataset name are distinctive."""
    directory.mkdir(parents=True)
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 21 21 21")
    m.set_cell_for_all(gemmi.UnitCell(50, 60, 70, 90, 90, 90))
    m.title = "a title naming TargetX with LigandY"
    m.add_dataset("dataset_named_for_the_ligand")
    m.add_column("F", "F")
    m.add_column("SIGF", "Q")
    m.add_column("FreeR_flag", "I")
    rows = [[h, k, l, 100.0 + h, 2.0, (h + k + l) % 20]
            for h in range(1, 6) for k in range(1, 6) for l in range(1, 6)]
    m.set_data(numpy.array(rows, dtype=numpy.float32))
    m.update_reso()
    src = directory / "construct_ligandX.mtz"
    m.write_to_file(str(src))
    return src


def test_the_converted_reflection_file_names_nothing_local(tmp_path):
    src = _mtz(tmp_path / "a_construct_named_dir")
    got = convert.reflections_to_mmcif(str(src), out_dir=str(tmp_path / "tx"))
    text = pathlib.Path(got["path"]).read_text()
    for what, name in (("the input's directory", str(src.parent)),
                       ("the input's file name", src.name),
                       ("the MTZ title", "TargetX"),
                       ("the dataset name", "dataset_named_for_the_ligand")):
        assert name not in text, f"the upload copy carries {what}"
    assert text.startswith("data_"), text[:60]
    n = sum(len(b.make_miller_array())
            for b in gemmi.as_refln_blocks(gemmi.cif.read(got["path"])))
    assert n == 125, n


def test_the_converter_would_write_those_names_if_left_to(tmp_path):
    """The positive arm: the names above are what the default output holds."""
    src = _mtz(tmp_path / "a_construct_named_dir")
    conv = gemmi.MtzToCif()
    conv.with_history = False
    text = conv.write_cif_to_string(gemmi.read_mtz_file(str(src)))
    assert str(src) in text
    assert "dataset_named_for_the_ligand" in text


def test_a_planted_path_is_found_on_its_line_and_a_clean_copy_is_not(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    elsewhere = tmp_path / "x"
    (stage / "sf.cif").write_text(
        f"data_x\n# from merged MTZ: {elsewhere}/y.mtz\n_cell.length_a 1\n")
    (stage / "model.cif").write_text("data_m\n_cell.length_a 1\n")
    got = FR.local_names_in(
        {"structure_factors": stage / "sf.cif", "model": stage / "model.cif"},
        {"structure_factors": elsewhere / "y.mtz"})
    assert [(x["role"], x["line"]) for x in got] == [("structure_factors", 2)]
    assert FR.local_names_in({"model": stage / "model.cif"},
                             {"model": elsewhere / "m.cif"}) == []
    assert FR.local_names_in({}, {}) == []


@pytest.fixture
def a_request_that_records(monkeypatch):
    """The uploader replaced by a recorder, so no connection is opened."""
    calls = []
    monkeypatch.setattr(FR, "available", lambda: {
        "usable": True, "program": FR.PROGRAM, "why": "replaced"})

    def run(argv, **kw):
        calls.append(list(argv))
        return None
    monkeypatch.setattr(FR.phenix, "run", run)
    return calls


def _model(tmp_path, extra=""):
    if not (SYNTH / "synthetic.cif").is_file():
        pytest.skip("the synthetic fixture has not been generated "
                    "(tests/make_synthetic.py)")
    d = tmp_path / "a_construct_named_dir"
    d.mkdir()
    model = d / "model.cif"
    model.write_text((SYNTH / "synthetic.cif").read_text() + extra)
    return model


def test_a_request_is_refused_before_the_uploader_runs(
        tmp_path, a_request_that_records):
    model = _model(tmp_path, extra="\n# refined in {}\n")
    model.write_text(model.read_text().replace("{}", str(model.parent)))
    with pytest.raises(FR.InputNotAccepted) as refused:
        FR.fetch(str(model), str(tmp_path / "out"),
                 **{FR.CONSENT_ARG: True})
    assert "nothing was sent" in str(refused.value)
    assert "model line" in str(refused.value)
    assert a_request_that_records == [], "the uploader ran"


def test_a_clean_model_reaches_the_uploader(tmp_path, a_request_that_records):
    """The other arm: the check does not refuse a file with no local name."""
    model = _model(tmp_path)
    with pytest.raises(FR.FetchUnavailable):
        FR.fetch(str(model), str(tmp_path / "out"), **{FR.CONSENT_ARG: True})
    assert len(a_request_that_records) == 1
    assert a_request_that_records[0][0] == FR.PROGRAM
