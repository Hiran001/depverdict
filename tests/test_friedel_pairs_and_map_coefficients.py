# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Observed amplitudes held only as a Friedel pair, beside map coefficients.

Some archive entries carry `F(+)`/`F(-)` (MTZ types G and L) and no merged
amplitude, next to the depositor's `FWT`/`DELFWT` map coefficients. An
amplitude picker that falls back to the unused type-F columns finds the two
map-coefficient columns and refuses as ambiguous, so no map can be
computed. Two rules:

  * map coefficients and calculated amplitudes are never candidates for
    the observed amplitude (`refmac.MAP_COEFFICIENT_LABELS`);
  * a file whose observed amplitudes are only one Friedel pair is given a
    mean amplitude, `FMEAN`/`SIGFMEAN`, in a copy written inside the run's
    directory (`refmac.mean_of_friedel_pairs`), and the method is recorded.

Built here with gemmi; nothing needs CCP4 or a network.
"""
from __future__ import annotations

import math

import gemmi
import numpy as np
import pytest

from depverdict.refine import refmac


def _mtz(path, *, with_mean=False):
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.SpaceGroup("P 21 21 21")
    mtz.set_cell_for_all(gemmi.UnitCell(40, 50, 60, 90, 90, 90))
    mtz.add_dataset("d")
    cols = [("FreeR_flag", "I"), ("F(+)", "G"), ("SIGF(+)", "L"),
            ("F(-)", "G"), ("SIGF(-)", "L"), ("FWT", "F"), ("PHWT", "P"),
            ("DELFWT", "F"), ("PHDELWT", "P")]
    if with_mean:
        cols += [("F", "F"), ("SIGF", "Q")]
    for lab, t in cols:
        mtz.add_column(lab, t)
    hkl = np.array([(1, 0, 0), (0, 2, 0), (1, 1, 1), (2, 1, 3)], float)
    n = len(hkl)
    data = np.column_stack([
        hkl, [0, 1, 2, 3],
        [100.0, 80.0, float("nan"), 50.0], [2.0, 1.0, float("nan"), 1.0],
        [104.0, 80.0, 60.0, float("nan")], [2.0, 1.0, 3.0, float("nan")],
        [90.0] * n, [10.0] * n, [5.0] * n, [20.0] * n]
        + ([[1.0] * n, [0.1] * n] if with_mean else []))
    mtz.set_data(data)
    mtz.write_to_file(str(path))
    return path


def test_map_coefficients_are_never_taken_for_the_observed_amplitude(
        tmp_path):
    p = _mtz(tmp_path / "pairs.mtz")
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.detect_columns(str(p))
    # Neither map-coefficient column is a candidate, so the file is not
    # refused as ambiguous between them; it is refused for carrying no
    # observation it can refine against as it stands.
    assert "ambiguous" not in str(e.value), str(e.value)
    assert "could not identify an observation" in str(e.value)


def test_a_mean_amplitude_is_made_from_the_pair(tmp_path):
    p = _mtz(tmp_path / "pairs.mtz")
    got = refmac.mean_of_friedel_pairs(p, tmp_path)
    assert got is not None
    path, rec = got
    assert rec["from"] == ["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"]
    assert rec["reflections_with_both_mates"] == 2
    assert rec["reflections_with_one_mate"] == 2
    m = gemmi.read_mtz_file(str(path))
    f = m.column_with_label("FMEAN").array
    s = m.column_with_label("SIGFMEAN").array
    assert m.column_with_label("FMEAN").type == "F"
    assert m.column_with_label("SIGFMEAN").type == "Q"
    assert np.allclose(f, [102.0, 80.0, 60.0, 50.0])
    assert s[0] == pytest.approx(0.5 * math.sqrt(2.0 ** 2 + 2.0 ** 2),
                                 rel=1e-6)
    assert s[2] == pytest.approx(3.0) and s[3] == pytest.approx(1.0)
    cols = refmac.detect_columns(str(path))
    assert (cols["FP"], cols["SIGFP"]) == ("FMEAN", "SIGFMEAN"), cols


def test_a_file_with_a_merged_amplitude_is_left_alone(tmp_path):
    p = _mtz(tmp_path / "merged.mtz", with_mean=True)
    assert refmac.mean_of_friedel_pairs(p, tmp_path) is None
