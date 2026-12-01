# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Close contacts as pairs, rebuilt from the XML's shared contact id.

The XML is read, not the PDF. A clash is one fact about two residues and the
PDF prints it as a row in a contact table. Text extraction can break such a
row across several lines with watermark fragments between them, and
reassembling that would risk reporting a contact between two atoms that are
not close. On one report the PDF reader reaches 27 of 29 rows and refuses
the file, where the XML gives all 29.

Pairs are returned, not counts. The XML records each contact under both
partners with a common `cid`, so counting per residue counts the contact
twice and cannot say which two atoms are involved. The pairing is what a
depositor acts on and what a comparison between two reports has to match.

An unpaired contact is reported and is not a failure. A `cid` seen once has
a partner outside the modelled subgroups, most often a symmetry mate.
"""
import pathlib
import xml.etree.ElementTree as ET

import pytest

from depverdict.diagnose.valreport import ValidationReport

HERE = pathlib.Path(__file__).resolve().parent


def _report(tmp_path, subgroups):
    """A minimal validation XML carrying the given subgroups."""
    root = ET.Element("wwPDB-validation-information")
    ET.SubElement(root, "Entry", {"pdbid": "TEST"})
    block = ET.SubElement(root, "ModelledEntityInstance")
    for sg in subgroups:
        clashes = sg.pop("clashes", [])
        el = ET.SubElement(block, "ModelledSubgroup", sg)
        for c in clashes:
            ET.SubElement(el, "clash", c)
    p = tmp_path / "val.xml"
    ET.ElementTree(root).write(p, encoding="utf-8", xml_declaration=True)
    return ValidationReport(str(p))


def _sg(chain, resnum, resname, clashes):
    return {"chain": chain, "resnum": resnum, "resname": resname,
            "clashes": clashes}


def test_a_contact_recorded_under_both_partners_is_one_pair(tmp_path):
    vr = _report(tmp_path, [
        _sg("A", "10", "GLU", [{"atom": "HA", "dist": "2.00",
                                "clashmag": "0.60", "cid": "1"}]),
        _sg("A", "12", "SER", [{"atom": "OG", "dist": "2.00",
                                "clashmag": "0.60", "cid": "1"}]),
    ])
    cp = vr.clash_pairs()
    assert cp["n_pairs"] == 1, cp
    assert cp["n_unpaired"] == 0
    p = cp["pairs"][0]
    assert {p["atom_1"]["resnum"], p["atom_2"]["resnum"]} == {10.0, 12.0}
    assert p["clashmag"] == 0.6


def test_counting_per_residue_would_have_said_two(tmp_path):
    """What the pairing corrects. The same contact appears under both
    residues, so a per-residue count is twice the number of contacts."""
    vr = _report(tmp_path, [
        _sg("A", "10", "GLU", [{"atom": "HA", "dist": "2.00",
                                "clashmag": "0.60", "cid": "1"}]),
        _sg("A", "12", "SER", [{"atom": "OG", "dist": "2.00",
                                "clashmag": "0.60", "cid": "1"}]),
    ])
    assert sum(r["n_clashes"] for r in vr.residues()) == 2
    assert vr.clash_pairs()["n_pairs"] == 1


def test_an_unpaired_contact_is_reported_not_dropped(tmp_path):
    """A partner outside the modelled subgroups, most often a symmetry
    mate. Dropping it would understate the contacts."""
    vr = _report(tmp_path, [
        _sg("A", "10", "GLU", [{"atom": "HA", "dist": "2.10",
                                "clashmag": "0.50", "cid": "9"}]),
    ])
    cp = vr.clash_pairs()
    assert cp["n_pairs"] == 0
    assert cp["n_unpaired"] == 1, cp
    assert cp["unpaired"][0]["cid"] == "9"
    assert cp["unpaired"][0]["n_members"] == 1


def test_a_contact_id_seen_three_times_is_not_made_into_a_pair(tmp_path):
    """The reconstruction rests on a cid appearing exactly twice. Where it
    does not, the assumption is reported rather than forced."""
    vr = _report(tmp_path, [
        _sg("A", str(n), "GLY", [{"atom": "CA", "dist": "2.0",
                                  "clashmag": "0.5", "cid": "4"}])
        for n in (1, 2, 3)])
    cp = vr.clash_pairs()
    assert cp["n_pairs"] == 0
    assert cp["n_unpaired"] == 1
    assert cp["unpaired"][0]["n_members"] == 3


def test_a_report_with_no_clash_yields_no_pair(tmp_path):
    """The negative control. A reconstruction that invented pairs would
    pass every arm above."""
    vr = _report(tmp_path, [_sg("A", "10", "GLU", []),
                            _sg("A", "12", "SER", [])])
    cp = vr.clash_pairs()
    assert cp["n_pairs"] == 0 and cp["n_unpaired"] == 0, cp


def test_the_contact_ids_travel_with_each_residue(tmp_path):
    """Kept so a caller can pair them without re-reading the file."""
    vr = _report(tmp_path, [
        _sg("A", "10", "GLU", [{"atom": "HA", "dist": "2.0",
                                "clashmag": "0.6", "cid": "1"},
                               {"atom": "HB", "dist": "2.1",
                                "clashmag": "0.5", "cid": "2"}]),
    ])
    row = vr.residues()[0]
    assert row["clash_ids"] == ["1", "2"], row["clash_ids"]
    assert row["clash_atoms"] == ["HA", "HB"]
