# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Intensities are converted to amplitudes by French-Wilson, once per run.

What each arm establishes:

  * **When.** `needs_conversion` asks for a conversion where the file states
    intensities and no observed amplitude, or the caller chose intensities;
    a file of amplitudes, or one stating both with no choice made, is SILENT.
  * **The conversion against ground truth.** The intensities are made from
    the synthetic fixture's own amplitudes (I = F squared), converted by
    CCP4 ctruncate, and the strong reflections come back at the amplitudes
    they were made from, up to one overall scale; the free flag is the
    input's, per index; the file carries exactly H, K, L, the flag, F and
    SIGF.
  * **The postconditions can fail.** A program output whose free flag
    differs from the input's is refused, and so is one that loses more than
    `MAX_LOST_FRACTION` of the measured reflections.
  * **The run.** `driver.run` given an intensity-only file measures every
    state against the converted file and records the conversion.

The arms that run ctruncate declare themselves NOT RUN where CCP4 is not
installed, which is not a pass.
"""
from __future__ import annotations

import pathlib

import gemmi
import numpy as np
import pytest

import pathlib as _pathlib
import sys as _sys

# The helpers are imported from sibling test files, so the tests directory
# and the repository root are put on the path whatever runs this file.
_HERE = _pathlib.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE.parent))
_sys.path.insert(0, str(_HERE))

from depverdict import ccp4
from depverdict.orchestrate import driver

from test_orchestrate_driver import SYNTH, brief, decision, patch, \
    stub_resolved

ROOT = pathlib.Path(__file__).resolve().parents[1]
F_MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"


def _fw():
    # Imported where used, so an arm that exercises the driver alone runs,
    # and fails on behaviour, on a tree without the module.
    from depverdict.refine import french_wilson
    return french_wilson


def _need_ctruncate():
    if ccp4.find_program("ctruncate") is None:
        pytest.skip("NOT RUN, not a pass: CCP4 ctruncate is not installed")


def intensity_only(dest) -> pathlib.Path:
    """The fixture's amplitudes as intensities: I = F^2, SIGI = 2 F SIGF,
    with the free flag carried and no amplitude column left."""
    src = gemmi.read_mtz_file(str(F_MTZ))
    a = np.array(src, copy=True)
    lab = [c.label for c in src.columns]
    f, s = a[:, lab.index("F")], a[:, lab.index("SIGF")]
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = src.spacegroup
    m.set_cell_for_all(src.cell)
    m.add_dataset("intensities")
    m.add_column("FreeR_flag", "I")
    m.add_column("IMEAN", "J")
    m.add_column("SIGIMEAN", "Q")
    m.set_data(np.column_stack([a[:, 0], a[:, 1], a[:, 2],
                                a[:, lab.index("FreeR_flag")],
                                f * f, 2.0 * f * s]).astype(np.float32))
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    m.write_to_file(str(dest))
    return dest


# ------------------------------------------------------------------- when

def test_a_conversion_is_asked_for_only_where_intensities_stand_alone(
        tmp_path):
    fw = _fw()
    i_only = intensity_only(tmp_path / "i.mtz")
    assert fw.needs_conversion(str(i_only))["why"].startswith(
        "the file states intensities")
    assert fw.needs_conversion(str(F_MTZ)) is None
    assert fw.needs_conversion(str(i_only), observation="amplitude") is None
    # A file stating both: the amplitudes are used unless the caller chose
    # the intensities.
    both = gemmi.read_mtz_file(str(i_only))
    a = np.array(both, copy=True)
    both.add_column("F", "F")
    both.add_column("SIGF", "Q")
    both.set_data(np.column_stack([a, np.sqrt(np.abs(a[:, 4])),
                                   np.ones(len(a))]).astype(np.float32))
    both.write_to_file(str(tmp_path / "both.mtz"))
    assert fw.needs_conversion(str(tmp_path / "both.mtz")) is None
    assert fw.needs_conversion(str(tmp_path / "both.mtz"),
                               observation="intensity") is not None


# ---------------------------------------------------- against ground truth

def test_strong_reflections_come_back_at_their_amplitudes(tmp_path):
    fw = _fw()
    _need_ctruncate()
    i_only = intensity_only(tmp_path / "in" / "i.mtz")
    rec = fw.convert(str(i_only), str(tmp_path / "fw"))
    assert rec["converted"] is True
    assert rec["written_columns"] == ["H", "K", "L", "FreeR_flag", "F",
                                      "SIGF"]
    assert rec["free_flag"]["identical_per_index"] is True
    assert rec["measured_intensities_without_amplitude"] <= \
        fw.MAX_LOST_FRACTION * rec["measured_intensities_in"]
    assert rec["program_version"] and rec["prior_used"]
    out = gemmi.read_mtz_file(rec["written"])
    src = gemmi.read_mtz_file(str(F_MTZ))

    def table(m, lab):
        h = np.asarray(m.make_miller_array(), dtype=int)
        return {tuple(x): v for x, v in zip(h, m.column_with_label(lab).array)}
    f0, s0 = table(src, "F"), table(src, "SIGF")
    f1, fl1 = table(out, "F"), table(out, "FreeR_flag")
    fl0 = table(src, "FreeR_flag")
    strong = [k for k in f1 if f0[k] > 0 and f0[k] / max(s0[k], 1e-6) > 10]
    assert len(strong) > 1000
    ratio = np.array([f1[k] / f0[k] for k in strong])
    scale = float(np.median(ratio))
    assert np.mean(np.abs(ratio / scale - 1) < 0.02) > 0.98, scale
    assert all(fl1[k] == fl0[k] for k in f1)


# ------------------------------------------------- the checks can fail

def _fake_ctruncate(monkeypatch, edit):
    """`ccp4.run` replaced by a stand-in that writes the input back as the
    program's output, with F = sqrt(I), after `edit` has changed it."""
    fw = _fw()

    def run(argv, timeout=None, cwd=None, **k):
        hin = argv[argv.index("-hklin") + 1]
        hout = argv[argv.index("-hklout") + 1]
        m = gemmi.read_mtz_file(hin)
        a = np.array(m, copy=True)
        lab = [c.label for c in m.columns]
        i = a[:, lab.index("IMEAN")]
        m.add_column("F", "F")
        m.add_column("SIGF", "Q")
        a = np.column_stack([a, np.sqrt(np.clip(i, 0, None)),
                             np.ones(len(a))]).astype(np.float32)
        edit(a, [c.label for c in m.columns])
        m.set_data(a)
        m.write_to_file(hout)

        class P:
            returncode, stdout, stderr = 0, "ctruncate version 0.0", ""
        return P(), "direct"
    monkeypatch.setattr(fw.ccp4, "run", run)
    monkeypatch.setattr(fw.ccp4, "find_program", lambda name: "/bin/true")


def test_an_output_whose_free_flag_moved_is_refused(tmp_path, monkeypatch):
    fw = _fw()
    i_only = intensity_only(tmp_path / "in" / "i.mtz")

    def swap(a, lab):
        k = lab.index("FreeR_flag")
        a[:50, k] = a[:50, k] + 1
    _fake_ctruncate(monkeypatch, swap)
    with pytest.raises(fw.ConversionFailed) as e:
        fw.convert(str(i_only), str(tmp_path / "fw"))
    assert "free flag" in str(e.value)
    assert not (tmp_path / "fw" / "reflections_french_wilson.mtz").exists()


def test_an_output_that_lost_reflections_is_refused(tmp_path, monkeypatch):
    fw = _fw()
    i_only = intensity_only(tmp_path / "in" / "i.mtz")

    def lose(a, lab):
        a[: len(a) // 50, lab.index("F")] = np.nan
    _fake_ctruncate(monkeypatch, lose)
    with pytest.raises(fw.ConversionFailed) as e:
        fw.convert(str(i_only), str(tmp_path / "fw"))
    assert "have no amplitude" in str(e.value)


def test_an_unchanged_stand_in_passes_so_the_refusals_are_the_edits(
        tmp_path, monkeypatch):
    fw = _fw()
    i_only = intensity_only(tmp_path / "in" / "i.mtz")
    _fake_ctruncate(monkeypatch, lambda a, lab: None)
    rec = fw.convert(str(i_only), str(tmp_path / "fw"))
    assert rec["converted"] is True


# ----------------------------------------------------------------- the run

def test_the_run_measures_against_the_converted_file(tmp_path, monkeypatch):
    _need_ctruncate()
    i_only = intensity_only(tmp_path / "in" / "i.mtz")
    seen = []
    patch(monkeypatch, resolved=stub_resolved(), states=[brief(SYNTH)])
    real = driver.state_of

    def spy(model, **kw):
        seen.append(kw.get("reflections"))
        return real(model, **kw)
    monkeypatch.setattr(driver, "state_of", spy)
    out = driver.run(str(SYNTH), lambda s, h: None, str(tmp_path / "run"),
                     reflections=str(i_only), secondary=False,
                     r_free_interval=0.0030)
    assert seen, "no state was measured"
    for r in seen:
        assert r != str(i_only), "a state was measured on the intensities"
        m = gemmi.read_mtz_file(str(r))
        assert [c.label for c in m.columns][-2:] == ["F", "SIGF"]
    conv = out["reflections_converted"]
    assert conv["converted"] is True and conv["needed"] is True
    assert conv["reflections_as_given"] == str(i_only)
    assert conv["program"] == "ctruncate"
