# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A stretched declared disulfide is a warning; a far one is a blocker.

Built with the declared-link tests' own fixture writer: cysteine pairs
whose sulfurs sit a chosen distance apart, one link record each. A pair
2.85 A apart (as two released cohort entries declare) is a stretched
disulfide; a pair 3.4 A or 8 A apart is a record naming the wrong
cysteine. The window is pinned from both sides, at 2.95 A inside it and
3.05 A outside, and its value is compared with the cohort record it is
derived from. A covalent record two and a half Angstrom out stays a
blocker (that suite's own control).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent
COHORT = HERE.parent / "bench" / "declared_link_cohort.json"


def _suite():
    spec = importlib.util.spec_from_file_location(
        "dl", HERE / "test_declared_link.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_stretched_disulfide_is_a_warning_and_a_far_one_a_blocker(tmp_path):
    D = _suite()
    cys = [("A", "CYS", n, [("CB", "C", (x, 21.8, 20.0), ""),
                            ("SG", "S", (x, 20.0, 20.0), "")], False)
           for n, x in ((20, 10.0), (30, 12.85), (40, 18.0))]
    stretched = ("disulf1", "disulf", ("A", "CYS", 20, "SG", "1_555"),
                 ("A", "CYS", 30, "SG", "1_555"))
    far = ("disulf2", "disulf", ("A", "CYS", 20, "SG", "1_555"),
           ("A", "CYS", 40, "SG", "1_555"))
    got = D._findings(D._write(tmp_path, cys, [stretched, far]))
    (warn,) = [f for f in D._sev(got, "WARNING") if "stretched" in f.summary]
    assert "disulf1" in warn.evidence and "disulf2" not in warn.evidence
    (blk,) = D._sev(got, "BLOCKER")
    assert "disulf2" in blk.evidence and "disulf1" not in blk.evidence


def _pair(tmp_path, separation, name):
    """Two cysteines whose sulfurs are `separation` A apart, declared as a
    disulfide. Returns the check's findings."""
    D = _suite()
    cys = [("A", "CYS", n, [("CB", "C", (x, 21.8, 20.0), ""),
                            ("SG", "S", (x, 20.0, 20.0), "")], False)
           for n, x in ((20, 10.0), (30, 10.0 + separation))]
    link = ("disulf1", "disulf", ("A", "CYS", 20, "SG", "1_555"),
            ("A", "CYS", 30, "SG", "1_555"))
    return D._findings(D._write(tmp_path, cys, [link], name=name))


def _reading(findings) -> str:
    sev = {(f.severity, "stretched" in f.summary) for f in findings
           if f.severity in ("BLOCKER", "WARNING")}
    assert len(sev) == 1, [(f.severity, f.summary) for f in findings]
    got = sev.pop()
    return "stretched" if got == ("WARNING", True) else got[0]


def test_a_pair_past_the_cohort_window_is_a_blocker(tmp_path):
    """3.4 A is past every disulfide the released cohort declares (the
    longest is 2.880 A), so the record is read as naming the wrong
    cysteine, not as a stretched bond."""
    assert _reading(_pair(tmp_path, 3.4, "p34.cif")) == "BLOCKER"


@pytest.mark.parametrize("separation, reading", [
    (2.95, "stretched"), (3.05, "BLOCKER")])
def test_the_window_is_pinned_from_both_sides(tmp_path, separation, reading):
    assert _reading(_pair(tmp_path, separation,
                          f"p{int(separation * 100)}.cif")) == reading


def test_the_window_is_the_cohort_s_longest_plus_its_stated_margin():
    """The figure the window is derived from is the record's own longest
    declared disulfide, and every released disulfide past the bonding bar
    falls inside the window."""
    from depverdict.checks import ligand as L
    from depverdict.ligand import graph as gr
    rec = json.loads(COHORT.read_text())["declared_disulfides"]
    assert rec["measured"] > 0
    assert L.DISULFIDE_COHORT_LONGEST_A == rec["longest"]["distance_A"]
    radii = 2 * gr.COVALENT_RADII["S"]
    assert 0 < L.DISULFIDE_STRETCH_MARGIN_A < 0.5
    assert abs(L.DISULFIDE_STRETCH_A
               - (rec["longest"]["distance_A"] - radii
                  + L.DISULFIDE_STRETCH_MARGIN_A)) < 1e-9
    for d in rec["past_the_bonding_bar"]:
        assert d["distance_A"] <= radii + L.DISULFIDE_STRETCH_A, d
