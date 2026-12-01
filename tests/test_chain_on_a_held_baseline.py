# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The end-to-end chain runs on a baseline the caller holds, and on mmCIF.

Given its baseline report as a file and no consent, the chain sends
nothing: no baseline request, and no second request whether or not the
model changed. A model supplied in PDB format is converted, and the loop
is handed the converted file. The transfer, the deposition check and the
loop are replaced, so this runs anywhere.

On nothing: an unchanged model with a held baseline completes with zero
requests, which is asserted.
"""
from __future__ import annotations

import ast
import pathlib

import gemmi
import pytest

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.orchestrate import driver as D

REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="test" PDB-resolution="1.80" clashscore="5.00"
         percent-rota-outliers="2.00" percent-RSRZ-outliers="9.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"
         DataCompleteness="99.0"/>
</wwPDB-validation-information>
"""
CLEAN_CHECK = {"findings": [], "counts": {}, "inputs_intact": True,
               "model": "in.cif", "structure_factors": "", "notes": [],
               "integrity": {"intact": True}}


def _pdb_model(tmp_path):
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "ALA", gemmi.SeqId("1")
    for nm, el, xyz in (("N", "N", (0, 0, 0)), ("CA", "C", (1.45, 0, 0)),
                        ("C", "C", (2.0, 1.4, 0)), ("O", "O", (1.4, 2.4, 0))):
        a = gemmi.Atom()
        a.name, a.element, a.pos = nm, gemmi.Element(el), gemmi.Position(*xyz)
        a.occ, a.b_iso = 1.0, 20.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    (tmp_path / "in").mkdir()
    out = tmp_path / "in" / "model.pdb"
    st.write_pdb(str(out))
    return out


def _mtz(tmp_path):
    import numpy
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 1")
    m.set_cell_for_all(gemmi.UnitCell(30, 30, 30, 90, 90, 90))
    m.add_dataset("d")
    m.add_column("F", "F")
    m.add_column("SIGF", "Q")
    m.add_column("FreeR_flag", "I")
    rows = [[h, k, l, 100.0, 2.0, (h + k + l) % 20]
            for h in range(1, 4) for k in range(1, 4) for l in range(1, 4)]
    m.set_data(numpy.array(rows, dtype=numpy.float32))
    m.update_reso()
    out = tmp_path / "in" / "data.mtz"
    m.write_to_file(str(out))
    return out


@pytest.fixture
def boundaries(monkeypatch, tmp_path):
    seen = {"fetches": 0, "loop_model": None}

    def fetch(*a, **k):
        seen["fetches"] += 1
        raise AssertionError("a transfer was made")

    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN_CHECK)
    held = tmp_path / "held_report.xml"
    held.write_text(REPORT)
    seen["held"] = str(held)

    def loop(changed):
        def run(model, *a, **k):
            seen["loop_model"] = str(model)
            out = pathlib.Path(model)
            if changed:
                out = tmp_path / "edited.cif"
                out.write_text(pathlib.Path(model).read_text() + "# edit\n")
            return {"stop_reason": "converged", "stop_detail": "",
                    "cycles_run": 1, "cycles_accepted": int(changed),
                    "model_changed": changed, "model_out": str(out)}
        monkeypatch.setattr(D, "run", run)
    seen["loop"] = loop
    return seen


def test_a_held_baseline_and_no_consent_send_nothing(tmp_path, boundaries):
    boundaries["loop"](False)
    model = _pdb_model(tmp_path)
    out = E.chain(str(model), str(tmp_path / "run"),
                  structure_factors=str(_mtz(tmp_path)),
                  report_before=boundaries["held"])
    assert boundaries["fetches"] == 0
    assert out["fetches_performed"] == 0
    assert out["baseline"]["source"] == "supplied by the caller"
    assert any("NOT PERFORMED" in s for s in out["steps"]), out["steps"]


def test_the_loop_edits_the_converted_model(tmp_path, boundaries):
    from depverdict import convert as _convert
    if not _convert.available()["usable"]:
        pytest.skip("NOT RUN, not a pass: no pdb_extract here, so a PDB "
                    "model cannot be converted and the property is not "
                    "exercised")
    boundaries["loop"](False)
    model = _pdb_model(tmp_path)
    out = E.chain(str(model), str(tmp_path / "run"),
                  structure_factors=str(_mtz(tmp_path)),
                  report_before=boundaries["held"])
    conv = out["converted_for_this_run"]
    assert conv["model_was_converted"] is True, conv
    assert boundaries["loop_model"] == conv["the_loop_edits"]
    assert boundaries["loop_model"] != str(model)
    gemmi.cif.read(boundaries["loop_model"])


def test_a_changed_model_with_no_consent_is_not_sent(tmp_path, boundaries):
    boundaries["loop"](True)
    model = _pdb_model(tmp_path)
    out = E.chain(str(model), str(tmp_path / "run"),
                  structure_factors=str(_mtz(tmp_path)),
                  report_before=boundaries["held"])
    assert boundaries["fetches"] == 0
    assert out["verdict"] == E.NOT_JUDGED, out["verdict"]
    assert any("no transfer was permitted" in s for s in out["steps"])


def test_without_a_held_baseline_consent_is_still_required(tmp_path,
                                                           boundaries):
    boundaries["loop"](False)
    with pytest.raises(FR.UploadRefused):
        E.chain(str(_pdb_model(tmp_path)), str(tmp_path / "run"))
    assert boundaries["fetches"] == 0


def test_both_transports_take_the_held_report_and_the_observation():
    root = pathlib.Path(E.__file__).parent
    tree = ast.parse((root / "server.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "end_to_end")
    args = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    assert {"observation", "validation_report"} <= args, sorted(args)
    for name in ("cli.py", "server.py"):
        t = ast.parse((root / name).read_text())
        calls = [n for n in ast.walk(t) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "chain"]
        kws = {k.arg for k in calls[0].keywords if k.arg}
        assert {"report_before", "observation"} <= kws, (name, sorted(kws))


def test_the_second_request_carries_the_converted_reflections():
    src = (pathlib.Path(E.__file__)).read_text()
    i = src.index('after = fetch_report.fetch(')
    assert "structure_factors=_send_sf" in src[i:i + 400]
