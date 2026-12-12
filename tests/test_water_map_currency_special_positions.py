# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The water classifier's map-currency check applies the special-position
rule too.

`refine.place_waters.map_currency` compares the coordinates the refinement
wrote beside the map with the model under assessment. REFMAC writes an atom
that starts close to its own symmetry image exactly onto the special
position, so without the rule every map of a model carrying such an atom
reads as computed from another model and the classification refuses. The
rule is the one `diagnose.currency` applies
(`currency.SPECIAL_POSITION_RULE`).

Both directions, on the structure `test_currency_special_positions.py`
builds: a water 0.1 A from a two-fold axis written onto the axis is
current; a general-position atom moved by 0.01 A, and a water moved off the
axis, are not. Nothing here needs CCP4.
"""
from __future__ import annotations

import importlib.util
import pathlib

from depverdict.refine import place_waters as pw

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_sp_fixture", HERE / "test_currency_special_positions.py")
SP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SP)


def _case(tmp_path, map_water_x: float, move_ca: float = 0.0):
    import gemmi
    model = SP._write(SP._structure(0.1), tmp_path / "model.cif")
    st = SP._structure(map_water_x)
    if move_ca:
        ca = st[0]["A"][0].find_atom("CA", "*")
        ca.pos = gemmi.Position(ca.pos.x + move_ca, ca.pos.y, ca.pos.z)
    # The sibling the refinement writes beside its map.
    SP._write(st, tmp_path / "maps.cif")
    maps = SP._map(st, tmp_path / "maps.mtz")
    return pw.map_currency(str(model), str(maps))


def test_a_water_written_onto_its_special_position_is_current(tmp_path):
    rec = _case(tmp_path, map_water_x=0.0)
    assert rec["current"] is True, rec
    assert len(rec["on_special_positions"]) == 1
    assert "HOH" in rec["on_special_positions"][0]["atom"]


def test_a_general_position_atom_that_moves_is_still_a_difference(
        tmp_path):
    rec = _case(tmp_path, map_water_x=0.0, move_ca=0.01)
    assert rec["current"] is False, rec
    assert rec["atoms_differing"] == 1
    assert rec["examples"][0]["atom"][4] == "CA"


def test_a_water_moved_off_its_axis_is_a_difference(tmp_path):
    rec = _case(tmp_path, map_water_x=0.11)
    assert rec["current"] is False, rec
    assert rec["on_special_positions"] == []
