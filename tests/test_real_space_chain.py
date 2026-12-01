# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The real-space branches have the data they read, and the write its targets.

The state carries the RSRZ value on each outlier row, the report's own
RSR per unit RSRZ by residue type, and the component on rotamer and
Ramachandran rows. R07 rules out a residue whose side chain has no
torsion. `apply_fits` accepts targets in the list shape a decision is
serialised in, and refuses a target that is not a pair.

On nothing: with no report the calibration is NOT MEASURED and empty.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from depverdict.geometry import real_space as RS
from depverdict.orchestrate import policy as P
from depverdict.orchestrate import state as S


def _report(tmp_path):
    root = ET.Element("wwPDB-validation-information")
    ET.SubElement(root, "Entry", {"pdbid": "TEST"})
    for num, name, rsrz, rsr, rota in (
            ("1", "LEU", "1.0", "0.10", ""), ("2", "LEU", "2.0", "0.15", ""),
            ("3", "LEU", "3.0", "0.20", "OUTLIER"),
            ("4", "LEU", "4.0", "0.25", "")):
        ET.SubElement(root, "ModelledSubgroup", {
            "chain": "A", "resnum": num, "resname": name, "model": "1",
            "rsrz": rsrz, "rsr": rsr, "rscc": "0.80", "rota": rota,
            "rama": "Favored"})
    path = tmp_path / "r.xml"
    ET.ElementTree(root).write(path)
    return str(path)


def test_rsrz_rows_carry_the_value_and_rotamer_rows_the_component(tmp_path):
    flags = S.validation_flags(_report(tmp_path))
    rows = flags["rsrz"]["outliers"]
    assert [(r["where"], r["rsrz"]) for r in rows] == [("A/3", 3.0),
                                                       ("A/4", 4.0)], rows
    assert flags["rotamer"]["outliers"] == [{"where": "A/3",
                                             "resname": "LEU"}]


def test_the_report_s_own_calibration_is_recovered(tmp_path):
    node = S.rsr_per_rsrz(_report(tmp_path))
    assert node["by_type"] == {"LEU": 0.05}, node
    assert node["assessment"]["status"] == S.MEASURED


def test_with_no_report_the_calibration_is_not_measured():
    node = S.rsr_per_rsrz(None)
    assert node["by_type"] == {}
    assert node["assessment"]["status"] != S.MEASURED


def test_a_side_chain_with_no_torsion_is_ruled_out():
    row = {"kind": "rsrz", "where": "A/5", "rsrz": 2.3}
    ctx = {"gap_of": {"A/5": {"gap_rsr": 0.01, "gap_rsrz": 0.2}},
           "refit_reach": 0.05,
           "sidechain_of": {"A/5": {"branch": "no_cb_not_a_side_chain"}}}
    got = P._r07(row, {}, ctx)
    assert got and got["action"] == P.NOT_APPLICABLE, got
    assert "no torsion" in got["because"]


def test_apply_fits_refuses_a_target_that_is_not_a_pair(tmp_path):
    with pytest.raises(ValueError, match="pair"):
        RS.apply_fits(str(tmp_path / "m.cif"), str(tmp_path / "maps.mtz"),
                      str(tmp_path / "out"), targets=[["A"]])
