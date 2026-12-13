# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""ramalyze's rows are read by the rule its summary counts by.

ramalyze counts each residue once, from its blank or `A` conformer, and
says so in its summary ("altloc A where applicable"), while its rows list
every conformer. A residue whose `A` and `B` conformers are both outliers
therefore has two outlier rows and counts once. The parser compares the
summary with the outlier rows of distinct residues whose conformer is blank
or `A`, keeps every row, and still refuses an output whose rows and summary
disagree under that rule.

ramalyze itself is replaced by its printed output, so nothing here needs
CCP4.
"""
from __future__ import annotations

import types

import pytest

from depverdict.validate import molprobity as mp

HEAD = "residue:score%:phi:psi:evaluation:type\n"


def _out(rows: list, favored: int, allowed: int, outliers: int,
         total: int) -> str:
    return (HEAD + "\n".join(rows) + "\n"
            f"SUMMARY: {favored} Favored, {allowed} Allowed, {outliers} "
            f"Outlier out of {total} residues (altloc A where applicable)\n")


def _parse(monkeypatch, stdout: str) -> dict:
    monkeypatch.setattr(mp, "_run", lambda *a, **k: (
        types.SimpleNamespace(stdout=stdout, returncode=0), "stub"))
    monkeypatch.setattr(mp, "copy_record", lambda c: {"label": "stub"})
    return mp.ramachandran_outliers("model.cif", copy={"programs": {}})


def test_two_conformers_of_one_outlier_count_once(monkeypatch):
    got = _parse(monkeypatch, _out([
        " A  27  SER:6.96:-116.97:-26.20:Favored:General",
        " A 362 AARG:0.04:-153.90:-94.96:OUTLIER:General",
        " A 362 BARG:0.04:-153.83:-95.06:OUTLIER:General",
        " A 604  VAL:0.02:70.17:-32.56:OUTLIER:Isoleucine or valine"],
        1, 0, 2, 3))
    assert got["n_outliers"] == 2
    assert got["n_outlier_rows"] == 3
    assert [r["altloc"] for r in got["outliers"]] == ["A", "B", ""]


def test_an_outlier_only_in_the_b_conformer_is_listed_and_not_counted(
        monkeypatch):
    got = _parse(monkeypatch, _out([
        " A  40 AASP:40.0:-70.0:-40.0:Favored:General",
        " A  40 BASP:0.03:60.0:-120.0:OUTLIER:General"], 1, 0, 0, 1))
    assert got["n_outliers"] == 0
    assert [(r["residue"], r["altloc"]) for r in got["outliers"]] == [
        ("A 40 BASP", "B")]


def test_a_long_chain_name_is_read_from_the_right(monkeypatch):
    got = _parse(monkeypatch, _out([
        "AAA 362 AARG:0.04:-153.90:-94.96:OUTLIER:General",
        "AAA 362 BARG:0.04:-153.83:-95.06:OUTLIER:General"], 0, 0, 1, 1))
    assert got["n_outliers"] == 1
    assert [r["altloc"] for r in got["outliers"]] == ["A", "B"]


def test_rows_that_disagree_with_the_summary_under_the_rule_still_raise(
        monkeypatch):
    # Two distinct residues with blank conformers are outliers and the
    # summary states one: no reading of the summary's rule reconciles them.
    with pytest.raises(mp.MolprobityFailed):
        _parse(monkeypatch, _out([
            " A  10  GLY:0.01:80.0:170.0:OUTLIER:Glycine",
            " A  11  ALA:0.01:60.0:-150.0:OUTLIER:General"], 0, 0, 1, 2))
    # And one blank outlier row against a summary of two.
    with pytest.raises(mp.MolprobityFailed):
        _parse(monkeypatch, _out([
            " A  10  GLY:0.01:80.0:170.0:OUTLIER:Glycine"], 1, 0, 2, 3))
