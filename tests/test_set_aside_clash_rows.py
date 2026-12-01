# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""At a residue whose report rows were set aside, the package's own
contacts stand in for the report's clash rows.

After a kept refinement the report describes coordinates that no longer
exist, so its rows on every changed residue are set aside
(`validation_flags.set_aside`). The report's clash class is still
MEASURED, with those rows removed, so a rule reading "the report measured
clashes, use its rows" leaves the changed residues with no clash row from
either instrument. The package's own contact list in
`independent_quality.clash_pairs` stands in at exactly those residues, as
the local bond, angle and plane rows do, and a residue not set aside keeps
its report row and gets no local row.

The controls:

  The rows: at a set-aside residue the local row is returned and marked;
  a residue not set aside gets none.

  The branch: `S08` recommends the clash route on a state whose only
  clash rows are local rows at set-aside residues, and on a state that
  carries both kinds it cites each row in the list that holds it. Every
  cited path resolves (`verify_justifications`).

  The bound: a set-aside list shorter than its stated count bounds the
  stand-ins and the decision says so.

On nothing: a state with nothing set aside and a measured report class
returns no local row, which is the arm that keeps one contact from
becoming two rows.
"""
from __future__ import annotations

from depverdict.orchestrate import policy as P
from depverdict.orchestrate import state as S

S08 = "S08_relieve_the_close_contacts_the_data_licenses"


def _row(where, resname, atom, partner, presname, patom, mag):
    return {"where": where, "resname": resname, "atoms": [atom],
            "atom": atom, "partner_where": partner, "partner_atom": patom,
            "partner_resname": presname, "clashmag": mag,
            "n_contacts_at_this_residue": 1}


def _local():
    rows = [_row("A/41", "ILE", "CD1", "B/77", "LEU", "CD2", 0.71),
            _row("B/77", "LEU", "CD2", "A/41", "ILE", "CD1", 0.71),
            _row("C/12", "PHE", "CE1", "C/30", "TYR", "OH", 0.52),
            _row("C/30", "TYR", "OH", "C/12", "PHE", "CE1", 0.52)]
    return S.measured(len(rows), "molprobity.clashscore",
                      residues=[r["where"] for r in rows], n_pairs=2,
                      outliers=rows)


def _report_clash(rows):
    return S.measured(len(rows), "a fixture report",
                      residues=[r["where"] for r in rows], n_pairs=1,
                      outliers=rows)


def _state(*, report_rows, set_aside, with_map=True):
    flags = {cls: S.not_measured("not in this fixture", None)
             for cls in S.FLAG_CLASSES}
    flags["clash"] = _report_clash(report_rows)
    if set_aside is not None:
        flags["set_aside"] = set_aside
    return {"model": {"chains": ["A", "B", "C"], "n_atoms": 4400},
            "maps_used": (S.measured({"2fofc": "fixture", "fofc": "fixture"},
                                     "fixture") if with_map else
                          S.not_measured("no map in this fixture", None)),
            "independent_quality": {
                "clashscore": S.measured(4.10, "molprobity.clashscore"),
                "rotamer_outlier_percent": S.measured(1.85,
                                                      "molprobity.rotalyze"),
                "clash_pairs": _local()},
            "validation_flags": flags}


def _aside(*wheres, n=None):
    w = sorted(wheres)
    return {"n_rows": len(w), "n_residues": len(w) if n is None else n,
            "residues": w, "residues_listed": len(w), "residues_all": w}


def _s08(d):
    return [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"] == S08]


def test_at_a_set_aside_residue_the_local_contact_stands_in():
    st = _state(report_rows=[], set_aside=_aside("A/41", "B/77"))
    rows = P._local_clash_rows(st)
    assert [r["where"] for r in rows] == ["A/41", "B/77"], rows
    assert all(r["read_from"] == "independent_quality.clash_pairs"
               and r["stands_in_at_set_aside_residue"] for r in rows)
    # C/12 and C/30 were not set aside, so they take no local row.
    assert not {"C/12", "C/30"} & {r["where"] for r in rows}


def test_the_clash_route_is_proposed_from_the_stand_in_rows():
    st = _state(report_rows=[], set_aside=_aside("A/41", "B/77"))
    d = P.decide(st)
    got = _s08(d)
    assert got and got[0]["action"] == P.RECOMMEND, got
    assert got[0]["operation"] == "geometry.declash"
    assert "where the report's rows were set aside" in got[0]["because"]
    assert d["coverage"]["local_clash_rows"] == 2
    v = P.verify_justifications(d, st)
    assert v["failed"] == 0, v


def test_with_both_kinds_each_row_is_cited_where_it_is_held():
    rep = [_row("C/12", "PHE", "CE1", "C/30", "TYR", "OH", 0.30)]
    st = _state(report_rows=rep, set_aside=_aside("A/41"))
    d = P.decide(st)
    got = _s08(d)
    assert got and got[0]["action"] == P.RECOMMEND, got
    cited = {f["quantity"] for f in got[0]["fired_on"]}
    # The worst overlap is the local row at A/41, so it is cited in the
    # local list; the report's row is counted in the report's list.
    assert "independent_quality.clash_pairs.outliers" in cited, cited
    assert "validation_flags.clash.value" in cited, cited
    assert "report-flagged (1) or locally measured" in got[0]["because"]
    rows = [r for r in P._rows(st, {"classes_absent": [],
                                    "classes_not_measured": [],
                                    "classes_without_outlier_rows": [],
                                    "extensions_absent_in_use": [],
                                    "extensions_not_testable": [],
                                    "could_not_run": []})[0]
            if r.get("kind") == "clash"]
    by = {}
    for r in rows:
        by.setdefault(r["where"], set()).add(
            r.get("read_from") or "validation_flags.clash")
    assert all(len(v) == 1 for v in by.values()), by
    assert by.get("A/41") == {"independent_quality.clash_pairs"}, by
    assert "B/77" not in by, by
    assert P.verify_justifications(d, st)["failed"] == 0


def test_with_nothing_set_aside_the_report_rows_stand_alone():
    rep = [_row("C/12", "PHE", "CE1", "C/30", "TYR", "OH", 0.30)]
    st = _state(report_rows=rep, set_aside=None)
    assert P._local_clash_rows(st) == []
    st = _state(report_rows=rep, set_aside=_aside())
    assert P._local_clash_rows(st) == []


def test_a_capped_set_aside_list_bounds_the_stand_ins_and_says_so():
    st = _state(report_rows=[], set_aside=_aside("A/41", n=300))
    d = P.decide(st)
    assert any("1 of 300" in s and "clash" in s
               for s in d["coverage"]["could_not_run"]), \
        d["coverage"]["could_not_run"]
    assert [r["where"] for r in P._local_clash_rows(st)] == ["A/41"]
