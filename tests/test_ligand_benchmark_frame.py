# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The ligand density benchmark compares each map with its model first.

`bench/benchmark_ligand_rscc.py` opens a PDB-REDO model and its map
coefficients for every entry and samples the map at every ligand atom.
`Maps.at` refuses to sample until the map has been compared with a model
(`assert_matches_model`) or a reason for having no model frame has been
declared (`declare_no_model_frame`). Every map in the benchmark has a
model, so the benchmark does what the package's own ligand assessment,
`depverdict.ligand.assess`, does: it compares the map with the entry's
model, passing the model's path, before anything is sampled.

Four arms:

  * the benchmark's own entry loop, run on the committed ligand fixture
    laid out as one cached entry, judges the fixture's ligands and
    records no error for the entry. A benchmark that samples an
    unchecked map records `UncheckedFrame` for the entry and judges no
    ligand, so this arm fails on it.
  * the same loop on a copy of that model whose cell edge a is 10% longer
    than the map's refuses the entry as a map of another crystal and
    judges nothing in it. A benchmark that declared no model frame would
    sample that map without complaint, so this arm separates the
    comparison from the declared opt-out.
  * the same loop with a coordinate file beside the map, under the map's
    stem, that differs from the model by one atom moved 0.5 A refuses the
    entry as a map of other coordinates. That comparison runs only when
    the model's path is passed, so this arm fails on a benchmark that
    compares the cell alone.
  * the benchmark's source builds no `Maps` in a function that makes no
    frame call, read with the same walk that
    `tests/test_map_frame_is_checked.py` applies to the package, and it
    builds at least one, so the arm cannot pass on a renamed constructor.

Nothing is fetched. The fixture is placed where the benchmark reads its
cache, and the downloader is replaced by one that refuses any file not
already there. The provenance stamp, which probes the installed
toolchain and takes seconds, is replaced by a stub: it records the run
and has no part in how a map is read.

On nothing: without the committed fixture the two run-time arms are
skipped and reported as NOT RUN, not as passes. The source arm needs only
the benchmark's source and fails if it is absent.
"""
from __future__ import annotations

import ast
import gzip
import importlib.util
import json
import pathlib
import shutil
import sys

import gemmi
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "bench" / "benchmark_ligand_rscc.py"
MODEL = HERE / "ligand" / "ligand_clean.cif"
MAPS = HERE / "ligand" / "ligand_maps.mtz"
#: The identifier the fixture is filed under in the benchmark's cache. A
#: four-character PDB code never begins with 0, so this names no entry.
ENTRY = "0lig"


def _load(name: str, path: pathlib.Path):
    """Import a file as a module, leaving `sys.path` as it was found.

    The benchmark puts its own directory first on `sys.path` so that it
    can import `provenance`; a test process shared with other suites
    should not keep that entry, nor a top-level module of that name.
    """
    saved = list(sys.path)
    before = set(sys.modules)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
        for key in set(sys.modules) - before:
            f = getattr(sys.modules[key], "__file__", None) or ""
            if pathlib.Path(f).parent == BENCH.parent:
                del sys.modules[key]
    return mod


def _run_on(tmp_path: pathlib.Path, model: pathlib.Path, monkeypatch,
            beside: dict | None = None) -> dict:
    """The benchmark's main() over one cached entry; its record.

    `beside` maps a file name to text written into the cache beside the
    entry's model and map.
    """
    if not (MODEL.is_file() and MAPS.is_file()):
        pytest.skip("NOT RUN, not a pass: the committed ligand fixture "
                    "is absent")
    cache, reports = tmp_path / "redo", tmp_path / "reports"
    cache.mkdir()
    reports.mkdir()
    shutil.copyfile(model, cache / f"{ENTRY}_final.cif")
    shutil.copyfile(MAPS, cache / f"{ENTRY}_final.mtz")
    for name, text in (beside or {}).items():
        (cache / name).write_text(text)
    # The entry list is read from the cached reports. This one parses to
    # no residues, so the rank-agreement arm has no pairs.
    (reports / f"{ENTRY}.xml.gz").write_bytes(
        gzip.compress(b"<wwPDB-validation-information/>\n"))

    bench = _load("ligand_benchmark_under_test", BENCH)
    out = tmp_path / "ligand_rscc.json"

    def local_only(url, dest):
        if pathlib.Path(dest).is_file():
            return dest
        raise AssertionError(f"the benchmark asked to fetch {url}, and this "
                             f"control fetches nothing")

    def stub_stamp(**kwargs):
        return {"stub": "the provenance stamp is not exercised here"}

    monkeypatch.setattr(bench, "CACHE", cache)
    monkeypatch.setattr(bench, "REPORTS", reports)
    monkeypatch.setattr(bench, "OUT", out)
    monkeypatch.setattr(bench, "fetch", local_only)
    monkeypatch.setattr(bench, "stamp", stub_stamp)
    monkeypatch.setattr(sys, "argv", [str(BENCH), "--max-entries", "1"])
    saved = list(sys.path)
    try:
        bench.main()
    finally:
        sys.path[:] = saved
    assert out.is_file(), "the benchmark wrote no record"
    return json.loads(out.read_text())


def test_the_benchmark_judges_ligands_in_a_map_matched_to_its_model(
        tmp_path, monkeypatch):
    rec = _run_on(tmp_path, MODEL, monkeypatch)
    rows = rec["per_entry"]
    assert [r["entry"] for r in rows] == [ENTRY.upper()], rows
    errors = [r["error"] for r in rows if "error" in r]
    assert not errors, (
        f"the benchmark stopped at the entry instead of judging it: "
        f"{errors}")
    frame = rows[0].get("map_frame") or {}
    assert frame.get("cell_model") and frame.get("cell_map"), (
        f"the record does not carry the frame comparison: {rows[0]}")
    b = rec["arm_b_displacement"]
    assert b["n_in_place"] >= 1, (
        f"no ligand was judged in place: {b['n_in_place']}")


def test_a_map_of_another_cell_is_refused_and_nothing_is_judged(
        tmp_path, monkeypatch):
    doc = gemmi.cif.read(str(MODEL)) if MODEL.is_file() else None
    if doc is None:
        pytest.skip("NOT RUN, not a pass: the committed ligand fixture "
                    "is absent")
    block = doc.sole_block()
    a = float(block.find_value("_cell.length_a"))
    block.set_pair("_cell.length_a", f"{a * 1.10:.3f}")
    other = tmp_path / "other_cell.cif"
    doc.write_file(str(other))
    assert gemmi.read_structure(str(other)).cell.a == pytest.approx(
        a * 1.10, abs=1e-3), "the planted cell edge was not written"

    rec = _run_on(tmp_path, other, monkeypatch)
    rows = rec["per_entry"]
    assert len(rows) == 1, rows
    err = rows[0].get("error") or ""
    assert "is not of this crystal" in err, (
        f"a map of another cell was not refused by the frame comparison: "
        f"{rows[0]}")
    b = rec["arm_b_displacement"]
    assert b["n_in_place"] == 0 and b["n_displaced"] == 0, (
        f"ligands were judged in a map of another crystal: "
        f"{b['n_in_place']} in place, {b['n_displaced']} displaced")


def test_a_map_of_other_coordinates_is_refused_and_nothing_is_judged(
        tmp_path, monkeypatch):
    if not MODEL.is_file():
        pytest.skip("NOT RUN, not a pass: the committed ligand fixture "
                    "is absent")
    # One coordinate of one heavy atom is changed in the model's own text,
    # so the two files differ in that atom's position and nothing else.
    doc = gemmi.cif.read(str(MODEL))
    tab = doc.sole_block().find("_atom_site.", ["type_symbol", "Cartn_x"])
    row = next(r for r in tab if r[0] != "H")
    x = float(row[1])
    row[1] = f"{x + 0.5:.3f}"
    text = doc.as_string()
    near = gemmi.read_structure(str(MODEL))
    far = gemmi.read_structure_string(text)
    moved = [(a.pos.dist(b.pos)) for ra, rb in zip(near[0].all(), far[0].all())
             for a, b in [(ra.atom, rb.atom)] if a.pos.dist(b.pos) > 1e-6]
    assert len(moved) == 1 and moved[0] == pytest.approx(0.5, abs=1e-3), (
        f"the planted sibling does not differ by one atom moved 0.5 A: "
        f"{moved[:5]}")

    rec = _run_on(tmp_path, MODEL, monkeypatch,
                  beside={f"{ENTRY}_final.mmcif": text})
    rows = rec["per_entry"]
    assert len(rows) == 1, rows
    err = rows[0].get("error") or ""
    assert "was not computed from" in err, (
        f"a map whose sibling coordinates differ from the model was not "
        f"refused, so the model's path did not reach the frame "
        f"comparison: {rows[0]}")
    b = rec["arm_b_displacement"]
    assert b["n_in_place"] == 0 and b["n_displaced"] == 0, (
        f"ligands were judged in a map of other coordinates: "
        f"{b['n_in_place']} in place, {b['n_displaced']} displaced")


def test_the_benchmark_source_makes_a_frame_call_wherever_it_builds_maps():
    assert BENCH.is_file(), f"{BENCH} is absent"
    walk = _load("map_frame_walk", HERE / "test_map_frame_is_checked.py")
    scopes = walk._scopes(ast.parse(BENCH.read_text()))
    assert scopes, "the benchmark builds no Maps, so this arm tests nothing"
    unchecked = [(name, lines) for name, lines, frames in scopes
                 if not frames]
    assert not unchecked, (
        f"Maps built with no frame call in the same function: {unchecked}")
