# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""R-free is measured on a model whose mmCIF anisotropic rows REFMAC
refuses, by giving it the same coordinates in PDB format.

REFMAC's mmCIF reader can refuse a model's anisotropic rows
(`rdaniso_cif: auth auth_seq_id mismatch`, then "Problem in read aniso"),
and the zero-cycle measurement then has no R-free, so no cycle of that run
is judged against it. The same coordinates written in PDB format, each
anisotropic record after its atom, are read in full. The measurement
retries once with `refmac.run(..., pdb_format_for_refmac=True)` where, and
only where, the failed run's log carries that refusal, and records the file
it read under `read_from`.

REFMAC is replaced by a stand-in that refuses the mmCIF and reads the PDB
copy, so nothing here needs CCP4.
"""
from __future__ import annotations

import pathlib

import gemmi

from depverdict.orchestrate import state as S
from depverdict.refine import refmac


def _stand_in(log_text, calls):
    def run(model, mtz, out_dir, **kw):
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        calls.append(kw.get("pdb_format_for_refmac", False))
        if not kw.get("pdb_format_for_refmac"):
            (out / "refmac.log").write_text(log_text)
            raise refmac.RefmacFailed("refmac5 exited 1 (planted)")
        hkl = out / "refined.mtz"
        hkl.write_text("planted")
        return {"r_final": 0.2429, "rfree_final": 0.2814,
                "hklout": str(hkl), "keywords": [],
                "read_as_pdb_format": {"path": str(out / "m_for_refmac.pdb"),
                                       "why": "planted"}}
    return run


def _model(tmp_path):
    p = tmp_path / "m.cif"
    p.write_text("data_x\n")
    return p


def test_a_refused_anisotropic_read_is_measured_through_pdb_format(
        tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(refmac, "run", _stand_in(
        " rdaniso_cif: auth auth_seq_id mismatch\n"
        " Refmac:  Problem in read aniso\n", calls))
    monkeypatch.setattr(refmac, "keywords_for_measurement",
                        lambda m, k: (None, None))
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {})
    r = S.recalculated_fit(str(_model(tmp_path)), str(tmp_path / "d.mtz"),
                           work_dir=str(tmp_path / "work"))
    assert calls == [False, True], calls
    assert r["r_free"]["status"] == S.MEASURED and \
        r["r_free"]["value"] == 0.2814, r["r_free"]
    assert r["read_from"]["path"].endswith("_for_refmac.pdb")
    assert r["read_from"]["refmac_said_on_the_mmcif"] in \
        refmac.ANISOTROPIC_ROWS_UNREADABLE


def test_any_other_refusal_is_not_retried(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(refmac, "run", _stand_in(
        " Refmac:  New ligand has been encountered. Stopping now\n", calls))
    monkeypatch.setattr(refmac, "keywords_for_measurement",
                        lambda m, k: (None, None))
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {})
    r = S.recalculated_fit(str(_model(tmp_path)), str(tmp_path / "d.mtz"),
                           work_dir=str(tmp_path / "work"))
    assert calls == [False], calls
    assert r["r_free"]["status"] != S.MEASURED


def test_the_pdb_format_limits_are_checked():
    st = gemmi.Structure()
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "GLY", gemmi.SeqId(1, " ")
    a = gemmi.Atom()
    a.name, a.element, a.pos = "CA", gemmi.Element("C"), gemmi.Position(
        1, 2, 3)
    r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    assert refmac.fits_pdb_format(st) is None
    st[0]["A"].name = "AB"
    assert "chain" in refmac.fits_pdb_format(st)
    st[0]["AB"].name = "A"
    st[0]["A"][0].name = "A1LPX"
    assert "residue" in refmac.fits_pdb_format(st)


def test_an_input_and_a_result_read_in_different_forms_are_not_compared():
    """The bar on R-free against the run's input is not applied where the
    input and the result were read through different file forms, and the
    record says why; the same figures in one form are compared."""
    from depverdict.refine import cycle

    def m(rf):
        return {"clashscore": 4.0, "rotamer_outlier_percent": 1.0,
                "r_free": rf}
    ai = {"before": 0.2500, "after": 0.2510, "interval": 0.002,
          "not_comparable": "the run's input was read as the model as "
                            "given and this cycle's result as the "
                            "PDB-format copy"}
    v = cycle.judge(m(0.2500), m(0.2510), r_free_interval=0.002,
                    standard_geometry=True, against_input=ai)
    bar = v["r_free_against_input_bar"]
    assert bar["applied"] is False and "PDB-format" in bar["why_not_applied"]
    assert v["against_input_not_compared"] is True
    assert "PDB-format" in v["against_input_not_compared_because"]
    same = {k: x for k, x in ai.items() if k != "not_comparable"}
    v = cycle.judge(m(0.2500), m(0.2510), r_free_interval=0.002,
                    standard_geometry=True, against_input=same)
    assert v["r_free_against_input_bar"]["applied"] is True
    assert v["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "FAIL"
