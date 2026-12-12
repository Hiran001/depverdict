# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A cycle's model is named by its iteration, and REFMAC is not started on
a path longer than it reads.

An operation names its output after its input (`fix.apply` appends
`_geometry_fixed`), so a loop that carries each output forward under the
operation's name adds that suffix every cycle. REFMAC reads a file name of
at most `refmac.REFMAC_PATH_MAX` characters and treats a longer one as an
empty file, so after enough cycles a recomputed map is built from a model
read as holding no atoms. The loop now takes each cycle's model up under
`<run input stem>_iteration_<n>`, and `refmac.run` measures every path it
would open before it starts.

The first two arms need nothing; the third needs CCP4's refmac5.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from depverdict.orchestrate import driver
from depverdict.refine import refmac

HERE = pathlib.Path(__file__).resolve().parent


def test_a_path_one_past_the_limit_is_named_and_one_at_it_is_not():
    for length, flagged in ((255, False), (256, True)):
        # refmacat's prepared coordinate file: out/gemmi_<stem>_<pid>.crd.
        out = "/" + "o" * 20
        stem_len = length - len(out) - len("/gemmi_") - 1 - 7 - len(".crd")
        model = "/m/" + "s" * stem_len + ".cif"
        got = refmac.paths_too_long(["refmac5", "XYZIN", model], out, model,
                                    refmacat=True)
        crd = [p for _, p in got if p.endswith(".crd")]
        assert bool(crd) is flagged, (length, got)
        if flagged:
            assert len(crd[0]) == 256
    # Every absolute path in the command line is measured, and a second
    # pass's directory is measured with it.
    long_dir = "/" + "d" * 240
    got = refmac.paths_too_long(
        ["refmac5", "XYZOUT", long_dir + "/refined.mmcif"], long_dir,
        "/m/x.cif", refmacat=False, extra_dirs=[long_dir + "/auto_weight_pass"])
    assert [n for n, _ in got] == [len(long_dir + "/auto_weight_pass"
                                       "/refined.mmcif")]


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_names", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_each_cycle_s_model_is_named_by_its_iteration(tmp_path, monkeypatch):
    """Three accepted cycles of an operation that names its output after its
    input. The name the next cycle reads does not grow, and the operation's
    own file is named in the row."""
    H = _harness()
    if not H.SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")

    def named_after_input(*, model, out_dir, residue_index=0, **kw):
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / (pathlib.Path(model).stem + "_geometry_fixed.cif")
        H.write_moved(model, dest, residue_index=residue_index)
        return {"output": str(dest), "atoms_moved": 1}

    H.patch(monkeypatch, resolved=H.stub_resolved(named_after_input),
            states=[H.brief(H.SYNTH) for _ in range(8)])
    seq = [H.decision(operation_id="stub.op", kwargs={"residue_index": i})
           for i in range(3)]

    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(H.SYNTH), choose, str(tmp_path / "run"),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False)
    assert rec["outcomes"] == ["ACCEPTED"] * 3, rec["outcomes"]
    rows = [json.loads(x) for x in
            pathlib.Path(rec["decision_log"]).read_text().splitlines()]
    stem = H.SYNTH.stem
    assert [pathlib.Path(r["model_out"]).name for r in rows] == [
        f"{stem}_iteration_{r['iteration']}.cif" for r in rows]
    assert [pathlib.Path(r["model_in"]["path"]).stem for r in rows[1:]] == [
        f"{stem}_iteration_{r['iteration']}" for r in rows[:-1]]
    for r in rows:
        wrote = pathlib.Path(r["model_out_as_the_operation_wrote_it"])
        assert wrote.is_file() and wrote.name.endswith("_geometry_fixed.cif")
        # The model sits alone in its own directory, so a measurement that
        # writes into the cycle's directory is outside the model's input
        # tree, as the read-only guard every writer uses requires.
        mo = pathlib.Path(r["model_out"])
        assert mo.parent.name == driver.CYCLE_MODEL_DIR
        assert [p.name for p in mo.parent.iterdir()] == [mo.name]
        from depverdict.safety import ReadOnlyGuard
        g = ReadOnlyGuard()
        g.register(mo)
        cycle_dir = pathlib.Path(r["state_after"]["path"]).parent
        g.assert_outside_inputs(cycle_dir / "state_after_refmac")
    assert pathlib.Path(rec["model_out"]).name == \
        f"{stem}_iteration_{rows[-1]['iteration']}.cif"


def test_refmac_is_not_started_on_a_path_it_cannot_read(tmp_path):
    """CCP4. An output directory deep enough that REFMAC's output names pass
    the limit: the call raises before REFMAC runs, so no log is written."""
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    synth = HERE / "synthetic"
    if not (synth / "synthetic.cif").is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic is absent; "
                    "tests/make_synthetic.py builds it")
    deep = tmp_path
    while len(str(deep)) < 250:
        deep = deep / ("d" * min(60, 250 - len(str(deep))))
    with pytest.raises(refmac.RefmacPathTooLong) as got:
        refmac.run(str(synth / "synthetic.cif"),
                   str(synth / "synthetic.mtz"), str(deep), ncyc=0)
    assert got.value.scope == "ENVIRONMENT"
    assert str(refmac.REFMAC_PATH_MAX) in str(got.value)
    assert not (deep / "refmac.log").exists()
