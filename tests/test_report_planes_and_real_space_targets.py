# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A planarity flag reads the same from either report format.

The XML reader names the class `plane` and the text reader `planarity`;
the report reader returns one name, so an XML report's planarity rows
become targets. The row carries the report's plane type, so a peptide
plane gets no operation and a side-chain plane is projected. The
real-space write takes its targets from the report on both transports.

On nothing: a report with no plane outlier yields no plane target.
"""
from __future__ import annotations

import ast
import pathlib
import xml.etree.ElementTree as ET

import gemmi

from depverdict.geometry import fix as F
from depverdict.triage import run as T

ROOT = pathlib.Path(__file__).resolve().parent.parent / "depverdict"


def _report(tmp_path, rows):
    root = ET.Element("wwPDB-validation-information")
    ET.SubElement(root, "Entry", {"pdbid": "TEST"})
    for resnum, resname, attrs in rows:
        m = ET.SubElement(root, "ModelledSubgroup",
                          {"chain": "A", "resnum": resnum, "resname": resname,
                           "model": "1", "said": "A", "seq": "."})
        if attrs:
            ET.SubElement(m, "plane-outlier", attrs)
    path = tmp_path / "report.xml"
    ET.ElementTree(root).write(path)
    return str(path)


def _model():
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for num, name in ((1, "ARG"), (2, "GLU")):
        r = gemmi.Residue()
        r.name, r.seqid = name, gemmi.SeqId(str(num))
        a = gemmi.Atom()
        a.name, a.element = "CA", gemmi.Element("C")
        a.pos = gemmi.Position(num * 3.8, 0, 0)
        r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    return st


def test_the_reader_returns_one_class_name(tmp_path):
    got = T.read_report(_report(tmp_path, [
        ("1", "ARG", {"type": "sidechain", "planeRMSD": "0.16"})]))
    classes = got["outliers"]
    assert "planarity" in classes and "plane" not in classes, sorted(classes)


def test_an_xml_plane_row_becomes_a_target_with_its_type(tmp_path):
    rows, acc = F.targets_from_report(_report(tmp_path, [
        ("1", "ARG", {"type": "sidechain", "planeRMSD": "0.16"}),
        ("2", "GLU", {"type": "peptide", "omega": "-147.17"})]), _model())
    planes = {r["seqid"]: r.get("plane_type") for r in rows
              if r.get("kind") == "plane"}
    assert planes == {1: "sidechain", 2: "peptide"}, (rows, acc)
    ops = F.propose(rows)
    assert [(o["seqid"], o["op"]) for o in ops] == [(1, "plane")], ops


def test_a_report_with_no_plane_outlier_gives_no_plane_target(tmp_path):
    rows, _ = F.targets_from_report(_report(tmp_path, [("1", "ARG", None)]),
                                    _model())
    assert not [r for r in rows if r.get("kind") == "plane"]


def _apply_fits_calls(path):
    tree = ast.parse(path.read_text())
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "apply_fits"]


def test_the_real_space_write_takes_the_report_s_targets_on_both_transports():
    for name in ("cli.py", "server.py"):
        calls = _apply_fits_calls(ROOT / name)
        assert calls, name
        for c in calls:
            kws = {k.arg for k in c.keywords}
            assert "targets" in kws, (name, sorted(kws))
