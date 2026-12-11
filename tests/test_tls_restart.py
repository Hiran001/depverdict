# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A TLS model whose records are TLS plus a residual is refined as that.

The restart check reads the anisotropic records against the stated
tensors: where they are the TLS contribution plus an isotropic residual,
the residual is recovered and the refinement restarts from the stated
groups, so the model no longer blocks the whole-model refinement. A model
whose tensors do not explain its records is not restartable. A
whole-model refinement that cannot run does not stop the loop.

On nothing: a model with no TLS groups is not restartable and says so.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi

from depverdict.fix import tls as fix_tls
from depverdict.orchestrate import policy as P
from depverdict.refine import tls_restart as TR

HERE = pathlib.Path(__file__).resolve().parent


def _repair_suite():
    spec = importlib.util.spec_from_file_location(
        "repair", HERE / "test_tls_repair.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _with_group_ranges(path):
    """Declare the residue range each TLS group covers, as a refinement
    program writes it: here one group over every residue of chain A."""
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    b.find_mmcif_category("_pdbx_refine_tls_group.").erase()
    g = b.init_mmcif_loop("_pdbx_refine_tls_group.", [
        "id", "refine_tls_id", "beg_auth_asym_id", "beg_auth_seq_id",
        "end_auth_asym_id", "end_auth_seq_id"])
    g.add_row(["1", "1", "A", "1", "A", "38"])
    tab = b.find("_atom_site.", ["auth_asym_id", "pdbx_tls_group_id"])
    for row in tab:
        row[1] = "1" if row[0] == "A" else "."
    doc.write_file(str(path))
    return path


def _total_adp_model(tmp_path):
    """A residual-B model expanded by the package's own writer to the total."""
    R = _repair_suite()
    (tmp_path / "in").mkdir()
    src = _with_group_ranges(R._expandable(R._fixture(
        tmp_path / "in", program_record="U values: residual only")))
    rec = fix_tls.expand_tls_into_adp(str(src), str(tmp_path / "total"))
    return rec["output"]


def test_tls_plus_a_residual_is_restartable(tmp_path):
    got = TR.decompose(_total_adp_model(tmp_path))
    assert got["restartable"] is True, got
    assert got["holds"] == "total_tls_plus_isotropic_residual", got


def test_tensors_that_do_not_explain_the_records_are_not_restartable(tmp_path):
    path = _total_adp_model(tmp_path)
    doc = gemmi.cif.read(path)
    b = next(x for x in doc if len(x.find_mmcif_category("_atom_site.")))
    v = b.find_values("_pdbx_refine_tls.T[1][1]")
    v[0] = f"{float(v[0]) + 0.05:.4f}"
    bad = tmp_path / "bad.cif"
    doc.write_file(str(bad))
    assert TR.decompose(str(bad))["restartable"] is False


def test_a_model_with_no_tls_groups_is_not_restartable():
    synth = HERE / "synthetic" / "synthetic.cif"
    if not synth.is_file():
        import pytest
        pytest.skip("the synthetic fixture has not been generated")
    got = TR.decompose(str(synth))
    assert got["restartable"] is False


def test_a_restartable_model_no_longer_blocks_the_refinement():
    state = {"what_is_modelled": {"b_factor_model": {
        "status": "MEASURED", "value": "mixed", "n_atoms": 100,
        "n_atoms_anisotropic": 100, "tls_restart": {"restartable": True}},
        "tls_records": {"status": "MEASURED", "value": 1}}}
    assert P._b_treatment_blocks_a_refinement(state) is None
    state["what_is_modelled"]["b_factor_model"]["tls_restart"] = {
        "restartable": False}
    assert P._b_treatment_blocks_a_refinement(state) is not None


def test_a_refinement_that_cannot_run_does_not_stop_the_loop(tmp_path,
                                                             monkeypatch):
    """A refinement that raises does not stop the loop. The driver no longer
    holds a branch for `refine.refmac` by name: the refusal's scope decides
    (`depverdict.refusal`), and an undeclared raise closes the operation
    and lets the run continue. Asserted on behaviour, by the end-to-end
    control in test_routes_exhausted.py, rather than on the driver's
    source text, which the scope rule replaced."""
    spec = importlib.util.spec_from_file_location(
        "_routes_exhausted",
        pathlib.Path(__file__).with_name("test_routes_exhausted.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.test_a_failed_refinement_before_the_end_is_completed_with_failures(
        tmp_path, monkeypatch)
    src = (pathlib.Path(P.__file__).parent / "driver.py").read_text()
    assert 'elif decision.get("operation_id") == "refine.refmac":' \
        not in src
