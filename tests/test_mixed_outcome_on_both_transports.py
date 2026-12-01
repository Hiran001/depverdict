# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An accepted edit followed by a failure reads the same on both
transports: the run did not complete, whatever the archive measured.

The loop is stubbed to report `operation_failed` after changing the
model, and the report request is stubbed, so the chain reaches its
verdict without CCP4 or a network. The promoted model differs from the
input in its bytes, so the second report is requested and the archive
comparison runs. The verdict is then an archive verdict,
`IMPROVED_ON_THE_ARCHIVE`, with `execution: failed`, and the process
exits 2: an improvement on the archive is a real observation about the
last saved coordinates and an incomplete experiment at the same time,
and a caller chaining on the exit status must not read it as clean.

A second fixture makes the promoted model byte-identical to the input.
The chain then requests no second report and the verdict is
`NOT_JUDGED`, still with `execution: failed` and exit 2.

The reports carry the data values and R values a report of the service
carries, and the input model states the R values its report copies, so
the pair is established to be on one data set and the supplied baseline
is bound to the input.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from depverdict import endtoend as E
from depverdict import fetch_report as FR

REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="t" PDB-resolution="1.80" clashscore="{c}"
         percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="{f}"
         PDB-R="0.1800" PDB-Rfree="0.2200" WilsonBestimate="35.000"
         numMillerIndices="21238" num-free-reflections="1500"/>
</wwPDB-validation-information>
"""
MODEL = ("data_in\n_entry.id IN\n"
         "_refine.pdbx_refine_id 'X-RAY DIFFRACTION'\n"
         "_refine.ls_R_factor_R_work 0.1800\n"
         "_refine.ls_R_factor_R_free 0.2200\n")
CLEAN = {"findings": [], "counts": {}, "inputs_intact": True,
         "model": "in.cif", "structure_factors": "", "notes": [],
         "integrity": {"intact": True}}


def _mixed(tmp_path, monkeypatch):
    m = tmp_path / "in.cif"
    m.write_text(MODEL)
    changed = tmp_path / "out.cif"
    changed.write_text(MODEL + "# changed\n")
    base = tmp_path / "before.xml"
    base.write_text(REPORT.format(c="3.00", f="0.2500"))
    requests = []

    def fetch(model, out_dir, **kw):
        requests.append(str(model))
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        x = d / "r.xml"
        x.write_text(REPORT.format(c="2.00", f="0.2400"))
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": ""}
    import depverdict.orchestrate.driver as D
    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN)
    monkeypatch.setattr(D, "run", lambda *a, **k: {
        "stop_reason": "operation_failed", "cycles_run": 2,
        "cycles_accepted": 1, "model_changed": True,
        "model_out": str(changed),
        "stop_detail": "the second operation raised"})
    return m, base, tmp_path, requests


@pytest.fixture()
def mixed(tmp_path, monkeypatch):
    """The promoted model differs from the input, so the archive judges."""
    return _mixed(tmp_path, monkeypatch)


@pytest.fixture()
def identical(tmp_path, monkeypatch):
    """Every file digests alike, so the promoted model reads as the input
    and no second report is requested."""
    got = _mixed(tmp_path, monkeypatch)
    monkeypatch.setattr(E, "_digest", lambda p: "same")
    return got


def test_the_server_states_it_did_not_complete_and_gives_the_fields(mixed):
    pytest.importorskip("mcp")
    from depverdict import server
    m, base, d, requests = mixed
    prose = server.end_to_end(str(m), str(d / "r1"),
                              structure_factors=str(d / "sf.cif"),
                              validation_report=str(base),
                              i_am_sending_this_to_wwpdb=True)
    assert prose.splitlines()[0].startswith("RUN DID NOT COMPLETE"), prose[:300]
    assert f"VERDICT: {E.IMPROVED}" in prose, prose[:600]
    assert "what the ARCHIVE measured" in prose, prose[-600:]
    got = json.loads(server.end_to_end(
        str(m), str(d / "r2"), structure_factors=str(d / "sf.cif"),
        validation_report=str(base), as_json=True,
        i_am_sending_this_to_wwpdb=True))
    assert got["execution"] == "failed"
    assert got["local_stop_reason"] == "operation_failed"
    # The archive comparison ran on the second report.
    assert got["verdict"] == E.IMPROVED, (got["verdict"], got["why"])
    assert got["archive"]["verdict"] == E.IMPROVED, got["archive"]
    assert got["exit"] == 2, got["exit"]


def test_the_command_line_exits_non_zero_with_the_same_fields(mixed, capsys):
    from depverdict import cli
    m, base, d, requests = mixed
    rc = cli.main([str(m), "--end-to-end", "--sf", str(d / "sf.cif"),
                   "--validation-report", str(base),
                   "--i-am-sending-this-to-wwpdb",
                   "--out-dir", str(d / "r3"), "--json"])
    got = json.loads(capsys.readouterr().out)
    assert got["execution"] == "failed"
    assert got["local_stop_reason"] == "operation_failed"
    assert got["verdict"] == E.IMPROVED, (got["verdict"], got["why"])
    assert len(requests) == 1, requests
    assert rc == 2, rc


def test_a_promoted_model_identical_to_the_input_is_not_judged(identical,
                                                               capsys):
    from depverdict import cli
    m, base, d, requests = identical
    rc = cli.main([str(m), "--end-to-end", "--sf", str(d / "sf.cif"),
                   "--validation-report", str(base),
                   "--i-am-sending-this-to-wwpdb",
                   "--out-dir", str(d / "r4"), "--json"])
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == E.NOT_JUDGED, got["verdict"]
    assert got["execution"] == "failed"
    assert "archive" not in got, sorted(got)
    assert any("promoted model is the input" in s for s in got["steps"])
    assert requests == [], requests
    assert rc == 2, rc
