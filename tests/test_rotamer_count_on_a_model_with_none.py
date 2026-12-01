# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the local rotamer-outlier count the loop judges on.

`molprobity.rotalyze` prints a row for every scored residue and ends with
a SUMMARY line; asked for outliers only, it prints no row at all on a
model that has none. The count is therefore taken from the full output,
as the rows marked outlier, and a model with no outlier is a measured
zero. An output with no row, one cut short before its SUMMARY line, and
one whose SUMMARY disagrees with its rows about whether there are any
outliers are not measurements.

The program is replaced here by its printed output, in the format it
prints, so no CCP4 is needed. The model is the synthetic one, which the
evaluator only reduces to one block before the program would read it.
"""
import pathlib
import string
import subprocess

import pytest

from depverdict.geometry import rotamer
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"

HEADER = "residue:occupancy:score%:chi1:chi2:chi3:chi4:evaluation:rotamer"
ROWS = [" A   2  LEU:1.00:45.1:296.2:172.9:::Favored:mt",
        " A   5  VAL:1.00:12.4:175.0::::Favored:t",
        " B   7  PHE:1.00:61.0:183.3:79.9:::Favored:t80"]
OUTLIER = " B   9  SER:1.00:0.1:20.4::::OUTLIER:OUTLIER"


def _program(monkeypatch, full: str, outliers_only: str):
    """rotalyze as its printed output: `full` without `outliers_only=True`
    and `outliers_only` with it."""
    def run(args, **kw):
        out = outliers_only if "outliers_only=True" in args else full
        return subprocess.CompletedProcess(args, 0, out, ""), "stub"
    monkeypatch.setattr(rotamer.ccp4, "run", run)
    monkeypatch.setattr(rotamer, "evaluator_version",
                        lambda copy=None: "stub")


def test_a_model_with_no_outlier_is_a_measured_zero(monkeypatch):
    _program(monkeypatch,
             "\n".join([HEADER, *ROWS,
                        "SUMMARY: 0.00% outliers (Goal: < 0.3%)"]) + "\n",
             "\n".join([HEADER,
                        "SUMMARY: 0.00% outliers (Goal: < 0.3%)"]) + "\n")
    r = cycle.rotamer_outliers(str(SYNTH))
    assert r["n"] == 0 and r["residues"] == [], r
    assert r["n_scored"] == 3


def test_the_count_is_the_rows_marked_outlier(monkeypatch):
    _program(monkeypatch,
             "\n".join([HEADER, *ROWS, OUTLIER,
                        "SUMMARY: 25.00% outliers (Goal: < 0.3%)"]) + "\n",
             "\n".join([HEADER, OUTLIER,
                        "SUMMARY: 25.00% outliers (Goal: < 0.3%)"]) + "\n")
    r = cycle.rotamer_outliers(str(SYNTH))
    assert r["n"] == 1 and r["residues"] == ["B/9"], r


def test_one_outlier_in_a_very_large_model_is_counted(monkeypatch):
    # 25,948 scored residues and one outlier: the program prints 0.00%,
    # which agrees with the rows at the precision it prints.
    rows = [f" {ch}{n:4d}  LEU:1.00:45.1:296.2:172.9:::Favored:mt"
            for ch in string.ascii_uppercase for n in range(1, 999)]
    out = " Z 999  SER:1.00:0.1:20.4::::OUTLIER:OUTLIER"
    summary = "SUMMARY: 0.00% outliers (Goal: < 0.3%)"
    _program(monkeypatch, "\n".join([HEADER, *rows, out, summary]) + "\n",
             "\n".join([HEADER, out, summary]) + "\n")
    r = cycle.rotamer_outliers(str(SYNTH))
    assert r["n"] == 1 and r["residues"] == ["Z/999"], r["n"]
    assert r["n_scored"] == len(rows) + 1


def test_an_output_with_no_row_is_not_a_zero(monkeypatch):
    _program(monkeypatch, HEADER + "\n", HEADER + "\n")
    with pytest.raises(rotamer.EvaluatorFailed):
        cycle.rotamer_outliers(str(SYNTH))


def test_an_output_cut_short_is_not_a_measurement(monkeypatch):
    # Rows, and no SUMMARY line: the program's output stopped early.
    _program(monkeypatch, "\n".join([HEADER, *ROWS, OUTLIER]) + "\n",
             "\n".join([HEADER, OUTLIER]) + "\n")
    with pytest.raises(cycle.CycleAborted, match="cut short"):
        cycle.rotamer_outliers(str(SYNTH))


def test_a_summary_disagreeing_with_the_rows_is_not_a_measurement(
        monkeypatch):
    _program(monkeypatch,
             "\n".join([HEADER, *ROWS,
                        "SUMMARY: 5.00% outliers (Goal: < 0.3%)"]) + "\n",
             "\n".join([HEADER,
                        "SUMMARY: 5.00% outliers (Goal: < 0.3%)"]) + "\n")
    with pytest.raises(cycle.CycleAborted, match="disagree"):
        cycle.rotamer_outliers(str(SYNTH))
