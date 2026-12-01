# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The frame check refuses a map computed from other coordinates.

Uses the currency tests' bench: a map with its own model beside it under
the map's stem, and a copy with one atom moved by 0.5 A.

On nothing: without the model's path the frame check is unchanged; a map
whose source cannot be identified is recorded and used.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil

import gemmi
import pytest

from depverdict.diagnose import density as D

HERE = pathlib.Path(__file__).resolve().parent


def _cur():
    spec = importlib.util.spec_from_file_location(
        "cur", HERE / "test_currency.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _bench(tmp_path):
    T = _cur()
    if not pathlib.Path(T.MAPS).is_file():
        pytest.skip("NOT RUN, not a pass: the map fixture is absent")
    shutil.copy(T.MAPS, tmp_path / "refined.mtz")
    T._model(tmp_path / "refined.cif")
    return T, tmp_path


def test_a_map_of_these_coordinates_is_accepted(tmp_path):
    T, b = _bench(tmp_path)
    m = D.Maps(str(b / "refined.mtz"))
    got = m.assert_matches_model(gemmi.read_structure(str(b / "refined.cif")),
                                 model_path=str(b / "refined.cif"))
    assert got["currency"].startswith("CURRENT")


def test_a_map_of_other_coordinates_is_refused(tmp_path):
    T, b = _bench(tmp_path)
    (tmp_path / "w").mkdir()
    moved = T._model(tmp_path / "w" / "moved.cif", move=(("A", 7), "CA", 0.5))
    m = D.Maps(str(b / "refined.mtz"))
    with pytest.raises(ValueError, match="was not computed from"):
        m.assert_matches_model(gemmi.read_structure(str(moved)),
                               model_path=str(moved))


def test_without_the_path_the_frame_check_is_unchanged(tmp_path):
    T, b = _bench(tmp_path)
    m = D.Maps(str(b / "refined.mtz"))
    got = m.assert_matches_model(gemmi.read_structure(str(b / "refined.cif")))
    assert got["currency"] is None
