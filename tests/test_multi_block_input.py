# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A run whose input carries its restraint dictionary as further blocks.

A refinement program's model often holds its dictionary as extra data
blocks, and every writer edits a single-block document. The run reduces
the input once and hands every operation the coordinate block; the other
blocks become the run's dictionary where the caller gave none.
"""
from __future__ import annotations

import pathlib
import sys

import gemmi

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import test_orchestrate_driver as T                            # noqa: E402

from depverdict.orchestrate import driver                         # noqa: E402


def _multi_block(tmp_path) -> pathlib.Path:
    src = gemmi.cif.read(str(T.SYNTH))
    doc = gemmi.cif.Document()
    doc.add_copied_block(src.sole_block())
    extra = doc.add_new_block("comp_list")
    extra.set_pair("_chem_comp.id", "XYZ")
    (tmp_path / "in").mkdir()
    out = tmp_path / "in" / "multi.cif"
    doc.write_file(str(out))
    assert len(gemmi.cif.read(str(out))) == 2
    return out


def test_every_operation_receives_the_coordinate_block(tmp_path,
                                                        monkeypatch):
    multi = _multi_block(tmp_path)
    seen = []

    def op(*, model, out_dir, **kw):
        gemmi.cif.read(str(model)).sole_block()   # a writer's assumption
        seen.append(str(model))
        return T.stub_call(model=model, out_dir=out_dir, write=False,
                           declined=1)
    T.patch(monkeypatch, resolved=T.stub_resolved(op),
            states=[T.brief(T.SYNTH) for _ in range(4)])
    seq = [T.decision()]
    out = driver.run(str(multi), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030)
    assert seen and seen[0].endswith("multi_coords.cif"), (seen,
                                                           out["outcomes"])
    red = out["input_reduced_to_one_block"]
    assert red["blocks_set_aside"] == ["comp_list"], red
    assert red["dictionary_used_as_libin"] is True, red


def test_a_single_block_input_is_not_reduced(tmp_path, monkeypatch):
    assert driver.single_block_input(str(T.SYNTH), tmp_path / "x") is None
