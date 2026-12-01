# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Issue-by-issue comparison of two validation reports, and saturation.

The fixtures are built here as minimal report XML, so that each
property is set by the test and nothing names a file outside it.

On nothing: a report flagging nothing compares as an empty set; a class
whose validation step a report did not attempt is not compared and its
issues are never counted as cleared.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from depverdict.diagnose import report_issues as RI

DATA = {"DataCompleteness": "90.1", "WilsonBestimate": "35.0",
        "DataAnisotropy": "0.10", "TwinL": "0.48", "TwinL2": "0.30",
        "num-free-reflections": "1500", "EDS_resolution": "2.0",
        "EDS_resolution_low": "40.0"}


#: The steps a report of the service names in `attemptedValidationSteps`.
#: Standard plane and chirality outliers come from validation-pack and the
#: data values from xtriage, so a step list without them assesses neither.
STEPS = "molprobity,validation-pack,xtriage,eds,mogul"


def _xml(path, residues, steps=STEPS, data=None, programs=None):
    """`residues` is a list of (chain, num, name, attrs, children), each
    child a (tag, attrs) pair. `steps=None` omits the step list.
    `programs` is a list of (name, properties) written as the report's
    `<programs>` block."""
    ent = {**({} if steps is None
              else {"attemptedValidationSteps": steps}),
           **(DATA if data is None else data)}
    lines = ['<?xml version="1.0"?>', "<wwPDB-validation-information>",
             "<Entry " + " ".join(f'{k}="{v}"' for k, v in ent.items())
             + "/>"]
    if programs:
        lines.append("<programs>")
        lines += [f'<program name="{n}" version="1" properties="{p}"/>'
                  for n, p in programs]
        lines.append("</programs>")
    for chain, num, name, attrs, kids in residues:
        a = {"chain": chain, "resnum": str(num), "resname": name,
             "icode": " ", "altcode": " ", "model": "1", **attrs}
        lines.append("<ModelledSubgroup " + " ".join(
            f'{k}="{v}"' for k, v in a.items()) + ">")
        for tag, ka in kids:
            lines.append(f"<{tag} " + " ".join(
                f'{k}="{v}"' for k, v in ka.items()) + "/>")
        lines.append("</ModelledSubgroup>")
    lines.append("</wwPDB-validation-information>")
    path.write_text("\n".join(lines))
    return str(path)


def _clash(cid, atom):
    return ("clash", {"cid": cid, "atom": atom, "clashmag": "0.6",
                      "dist": "2.2"})


def _base():
    return [
        ("A", 1, "ARG", {"rota": "OUTLIER", "rsrz": "2.6"},
         [("plane-outlier", {"type": "sidechain", "planeRMSD": "0.14"})]),
        ("A", 2, "SER", {"rama": "OUTLIER"}, [_clash("1", "OG")]),
        ("A", 3, "LEU", {}, [_clash("1", "CD1")]),
        ("A", 4, "THR", {}, [("chiral-outlier",
                              {"atom": "CB", "problem": "WRONG HAND"})]),
        ("A", 101, "HOH", {}, [_clash("2", "O")]),
        ("A", 5, "VAL", {}, [_clash("2", "CG1")]),
    ]


def test_every_class_is_read_with_one_row_per_issue(tmp_path):
    got = RI.issues(_xml(tmp_path / "r.xml", _base()))
    by = got["by_class"]
    assert by["rotamer"] == 1 and by["ramachandran"] == 1
    assert by["rsrz"] == 1 and by["plane"] == 1 and by["chirality"] == 1
    # One contact recorded under both partners is one issue.
    assert by["clash"] == 2, by
    assert got["n_issues"] == 7
    assert got["not_assessed"] == []


def test_cleared_remaining_and_new_are_told_apart(tmp_path):
    before = _xml(tmp_path / "b.xml", _base())
    after_rows = _base()
    after_rows[0] = ("A", 1, "ARG", {}, [])               # rotamer, rsrz,
    #                                                      plane cleared
    after_rows[3] = ("A", 4, "THR", {}, [
        ("chiral-outlier", {"atom": "CB", "problem": "WRONG HAND"}),
        ("angle-outlier", {"atom0": "N", "atom1": "CA", "atom2": "CB",
                           "obs": "121.0", "z": "5.6"})])  # one new
    got = RI.compare(before, _xml(tmp_path / "a.xml", after_rows))
    t = got["totals"]
    assert (t["cleared"], t["new"], t["remaining"]) == (3, 1, 4), t
    assert got["round"] == "IMPROVED"
    assert {x["class"] for x in got["cleared"]} == {"rotamer", "rsrz",
                                                    "plane"}
    assert [x["class"] for x in got["new"]] == ["angle"]


def test_a_round_that_clears_no_more_than_it_adds_is_not_improved(tmp_path):
    before = _xml(tmp_path / "b.xml", _base())
    rows = _base()
    rows[1] = ("A", 2, "SER", {}, [_clash("1", "OG")])     # rama cleared
    rows[2] = ("A", 3, "LEU", {"rota": "OUTLIER"}, [_clash("1", "CD1")])
    got = RI.compare(before, _xml(tmp_path / "a.xml", rows))
    assert got["round"] == "NOT IMPROVED", got["why"]


def test_reports_on_different_data_are_not_compared(tmp_path):
    before = _xml(tmp_path / "b.xml", _base())
    other = dict(DATA, WilsonBestimate="53.7", DataCompleteness="77.6")
    got = RI.compare(before, _xml(tmp_path / "a.xml", _base(), data=other))
    assert got["round"] == "NOT COMPARABLE"
    assert set(got["same_data"]["differ"]) == {"WilsonBestimate"}
    assert "totals" not in got


def test_a_completeness_that_moves_with_the_declared_limit_is_compared(
        tmp_path):
    """The service computes completeness over the model's declared range,
    so a refined model declaring 2.989 A against 2.99 A on the same data
    moves it; every value computed from the data alone is unchanged."""
    before = _xml(tmp_path / "b.xml", _base())
    moved = dict(DATA, DataCompleteness="89.9")
    got = RI.compare(before, _xml(tmp_path / "a.xml", _base(), data=moved))
    assert got["round"] != "NOT COMPARABLE", got.get("why")
    assert got["same_data"]["established"] is True


def test_a_class_one_report_did_not_assess_is_never_cleared(tmp_path):
    before = _xml(tmp_path / "b.xml", _base())
    after = _xml(tmp_path / "a.xml", _base(),
                 steps="molprobity,validation-pack,xtriage,mogul")
    got = RI.compare(before, after)
    assert got["by_class"]["rsrz"]["compared"] is False
    assert all(x["class"] != "rsrz" for x in got["cleared"])
    # UNCHANGED is the round over the classes both reports assessed.
    assert got["round"] == "UNCHANGED"
    # It is not saturation. The earlier report flagged an RSRZ outlier
    # that the later report never assessed, so whether the round cleared
    # it is unknown, and a series ending on this round is not saturated.
    s = RI.series([before, after])
    assert s["saturated"] is None, s["saturation_why"]
    assert "rsrz" in s["saturation_why"], s["saturation_why"]
    assert got["flagged_not_compared"] == ["rsrz"], got


def test_a_removed_residue_does_not_count_as_a_cleared_issue(tmp_path):
    before = _xml(tmp_path / "b.xml", _base())
    rows = [r for r in _base() if r[1] not in (101,)]
    rows = [r if r[1] != 5 else ("A", 5, "VAL", {}, []) for r in rows]
    got = RI.compare(before, _xml(tmp_path / "a.xml", rows))
    assert got["totals"]["residue_absent"] == 1
    assert got["totals"]["cleared"] == 0


def test_the_series_reports_saturation_from_the_latest_round(tmp_path):
    r0 = _xml(tmp_path / "r0.xml", _base())
    rows = _base()
    rows[0] = ("A", 1, "ARG", {}, [])
    r1 = _xml(tmp_path / "r1.xml", rows)
    r2 = _xml(tmp_path / "r2.xml", rows)
    s = RI.series([r0, r1])
    assert s["saturated"] is False
    s = RI.series([r0, r1, r2])
    assert s["saturated"] is True
    assert s["latest_against_input"]["round"] == "IMPROVED"
    with pytest.raises(ValueError):
        RI.series([r0])


def test_the_comparison_is_reachable_from_the_command_line(tmp_path):
    r0 = _xml(tmp_path / "r0.xml", _base())
    rows = _base()
    rows[0] = ("A", 1, "ARG", {}, [])
    r1 = _xml(tmp_path / "r1.xml", rows)
    p = subprocess.run([sys.executable, "-m", "depverdict", "--compare-reports",
                        r0, r1, "--json"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    got = json.loads(p.stdout)
    assert got["saturated"] is False
    p = subprocess.run([sys.executable, "-m", "depverdict", "--compare-reports",
                        r0, r1], capture_output=True, text=True)
    assert p.returncode == 0 and "IMPROVED" in p.stdout, p.stdout


def test_the_comparison_is_reachable_from_the_server(tmp_path):
    pytest.importorskip("mcp")
    from depverdict import server
    r0 = _xml(tmp_path / "r0.xml", _base())
    got = json.loads(server.compare_reports(json.dumps([r0, r0])))
    assert got["saturated"] is True
    assert got["latest_against_previous"]["round"] == "UNCHANGED"


def test_the_end_to_end_chain_compares_its_two_reports():
    import ast
    import pathlib
    from depverdict import endtoend
    tree = ast.parse(pathlib.Path(endtoend.__file__).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "compare"
             and isinstance(n.func.value, ast.Name)
             and n.func.value.id == "_ri"]
    assert calls, "endtoend does not call report_issues.compare"


# ----------------------------------------------------------- one data set
def test_a_declared_low_limit_that_moves_on_one_data_set_is_compared(
        tmp_path):
    """`EDS_resolution_low` reproduces the low limit the model declares,
    so a refinement that rewrites the limit moves it on unchanged data.
    Every value computed from the reflections agrees, so the pair is
    compared."""
    before = _xml(tmp_path / "b.xml", _base(),
                  data=dict(DATA, EDS_resolution_low="48.93"))
    after = _xml(tmp_path / "a.xml", _base(),
                 data=dict(DATA, EDS_resolution_low="50.00"))
    got = RI.compare(before, after)
    assert got["round"] != "NOT COMPARABLE", got.get("why")
    assert got["same_data"]["established"] is True, got["same_data"]
    assert "EDS_resolution_low" not in got["same_data"]["compared"]


def test_the_declared_limits_alone_do_not_establish_one_data_set(tmp_path):
    """Two reports sharing only values that follow the model's declared
    range have not been shown to be on one data set, and the reason names
    the report the reflection-derived values are missing from."""
    limits = {"EDS_resolution": "2.0", "EDS_resolution_low": "40.0"}
    got = RI.compare(_xml(tmp_path / "b.xml", _base()),
                     _xml(tmp_path / "a.xml", _base(), data=limits))
    assert got["same_data"]["established"] is False, got["same_data"]
    assert got["round"] == "NOT COMPARABLE", got["round"]
    assert "totals" not in got
    assert "later report" in got["why"], got["why"]
    # A free-reflection count agreeing on its own establishes nothing: it
    # comes from the step that works over the declared range.
    free = {"num-free-reflections": "1500"}
    got = RI.compare(_xml(tmp_path / "b2.xml", _base(), data=free),
                     _xml(tmp_path / "a2.xml", _base(), data=free))
    assert got["same_data"]["state"] == RI.DATA_UNESTABLISHED, got
    assert got["round"] == "NOT COMPARABLE", got["round"]
    # With no data value in either report, nothing proceeds on residue
    # identity alone.
    got = RI.compare(_xml(tmp_path / "b3.xml", _base(), data={}),
                     _xml(tmp_path / "a3.xml", _base(), data={}))
    assert got["round"] == "NOT COMPARABLE", got["round"]


def test_a_reflection_count_that_differs_is_another_data_set(tmp_path):
    """`numMillerIndices` is counted over the reflections read, so a
    difference in it alone means another data set."""
    got = RI.compare(
        _xml(tmp_path / "b.xml", _base(),
             data=dict(DATA, numMillerIndices="21238")),
        _xml(tmp_path / "a.xml", _base(),
             data=dict(DATA, numMillerIndices="21240")))
    assert got["round"] == "NOT COMPARABLE", got["round"]
    assert set(got["same_data"]["differ"]) == {"numMillerIndices"}


def test_a_value_printed_to_other_decimals_is_the_same_value(tmp_path):
    """Data values are compared as numbers, so 35.0 and 35.000 agree."""
    got = RI.compare(
        _xml(tmp_path / "b.xml", _base(),
             data=dict(DATA, WilsonBestimate="35.0")),
        _xml(tmp_path / "a.xml", _base(),
             data=dict(DATA, WilsonBestimate="35.000")))
    assert got["same_data"]["established"] is True, got["same_data"]


# ------------------------------------------------- what produced a class
#: The attribution a report of the service states in its `<programs>`
#: block for the properties each class is read from.
SERVICE_PROGRAMS = (
    ("molprobity", "rama,rota,clash,bond-outlier,angle-outlier"),
    ("validation-pack", "plane-outlier,chiral-outlier"),
    ("eds", "rsrz,num-free-reflections,EDS_resolution,EDS_resolution_low"),
    ("xtriage", "WilsonBestimate,DataAnisotropy,TwinL,TwinL2,"
                "numMillerIndices"),
    ("mogul", "mogul-bond-outlier,mogul-angle-outlier,"
              "mogul-torsion-outlier,mogul-ring-outlier"))

#: The report property each class is read from, written here apart from
#: the module so that the two can disagree.
CLASS_PROPERTY = {
    "ramachandran": "rama", "rotamer": "rota", "clash": "clash",
    "rsrz": "rsrz", "bond": "bond-outlier", "angle": "angle-outlier",
    "plane": "plane-outlier", "chirality": "chiral-outlier",
    "mogul_bond": "mogul-bond-outlier", "mogul_angle": "mogul-angle-outlier",
    "mogul_torsion": "mogul-torsion-outlier",
    "mogul_ring": "mogul-ring-outlier"}


def _geometry_rows():
    """One standard bond, angle, plane and chirality outlier."""
    return [
        ("A", 1, "ARG", {}, [
            ("bond-outlier", {"atom0": "CA", "atom1": "CB", "obs": "1.70",
                              "z": "6.1"}),
            ("angle-outlier", {"atom0": "N", "atom1": "CA", "atom2": "CB",
                               "obs": "121.0", "z": "5.6"}),
            ("plane-outlier", {"type": "sidechain", "planeRMSD": "0.14"})]),
        ("A", 2, "THR", {}, [
            ("chiral-outlier", {"atom": "CB", "problem": "WRONG HAND"})]),
    ]


def _bare(rows):
    return [(c, n, name, {}, []) for c, n, name, _, _ in rows]


def test_the_declared_producers_are_the_reports_own_attribution(tmp_path):
    """`STEP` names, for each class, the program the report's own
    `<programs>` block attributes it to. Checked against a block shaped as
    the service writes it, so a change in that attribution fails here."""
    named = {p: prog for prog, props in SERVICE_PROGRAMS
             for p in props.split(",")}
    for cls, prop in CLASS_PROPERTY.items():
        assert RI.STEP[cls] == named[prop], (cls, RI.STEP[cls], named[prop])
    # The comparison reads the same attribution from the reports.
    rows = _geometry_rows()
    got = RI.compare(_xml(tmp_path / "b.xml", rows, programs=SERVICE_PROGRAMS),
                     _xml(tmp_path / "a.xml", rows, programs=SERVICE_PROGRAMS))
    for cls in ("bond", "angle", "plane", "chirality"):
        row = got["by_class"][cls]
        assert row["compared"] is True, (cls, row)
        assert row["producer"] == named[CLASS_PROPERTY[cls]], (cls, row)
        assert row["producer_from"].startswith("named by"), (cls, row)


def test_a_class_is_never_cleared_by_a_report_that_did_not_run_its_program(
        tmp_path):
    """Standard bond and angle outliers come from molprobity, and plane and
    chirality outliers from validation-pack. A later report that did not
    run the program clears none of them."""
    before = _xml(tmp_path / "b.xml", _geometry_rows())
    bare = _bare(_geometry_rows())
    got = RI.compare(before, _xml(tmp_path / "a1.xml", bare,
                                  steps="validation-pack,xtriage,eds,mogul"))
    assert not {x["class"] for x in got["cleared"]} & {"bond", "angle"}, (
        got["cleared"])
    assert {"bond", "angle"} <= set(got["flagged_not_compared"]), got
    got = RI.compare(before, _xml(tmp_path / "a2.xml", bare,
                                  steps="molprobity,xtriage,eds,mogul"))
    assert not ({x["class"] for x in got["cleared"]}
                & {"plane", "chirality"}), got["cleared"]
    # With every program run, the same flags read as cleared.
    got = RI.compare(before, _xml(tmp_path / "a3.xml", bare))
    assert {x["class"] for x in got["cleared"]} == {
        "bond", "angle", "plane", "chirality"}, got["cleared"]


def test_the_producer_a_report_names_is_the_one_checked(tmp_path):
    """Where a report's `<programs>` block names the producer of a class,
    both reports must have run that program. Here the block attributes
    standard bond outliers to validation-pack, which the later report did
    not run."""
    moved = (("molprobity", "rama,rota,clash,angle-outlier"),
             ("validation-pack", "bond-outlier,plane-outlier,chiral-outlier"))
    rows = [("A", 1, "ARG", {}, [
        ("bond-outlier", {"atom0": "CA", "atom1": "CB", "obs": "1.70",
                          "z": "6.1"})])]
    before = _xml(tmp_path / "b.xml", rows, programs=moved)
    got = RI.compare(before, _xml(tmp_path / "a.xml", _bare(rows),
                                  steps="molprobity,xtriage,eds,mogul"))
    assert all(x["class"] != "bond" for x in got["cleared"]), got["cleared"]
    assert got["by_class"]["bond"]["producer"] == "validation-pack", got
    # Two reports naming different producers for one class are not
    # compared on it.
    other = _xml(tmp_path / "o.xml", rows, programs=SERVICE_PROGRAMS)
    got = RI.compare(before, other)
    assert got["by_class"]["bond"]["compared"] is False, got["by_class"]
    assert got["by_class"]["bond"]["producer"] is None, got["by_class"]


def test_a_report_that_attempted_nothing_assessed_nothing(tmp_path):
    """A later report naming no attempted step, or carrying no step list,
    assessed nothing: no class is compared and the series is not called
    saturated. One that ran a single program leaves the classes it did not
    run uncompared, and the series is not saturated either."""
    flagged = [("A", 1, "ARG", {"rota": "OUTLIER", "rsrz": "2.6",
                                "rama": "OUTLIER"}, []),
               ("A", 2, "SER", {"rota": "OUTLIER"}, []),
               ("A", 3, "LEU", {"rsrz": "3.1"}, [])]
    r0 = _xml(tmp_path / "r0.xml", flagged)
    for i, steps in enumerate(("", None, "validation-pack")):
        r1 = _xml(tmp_path / f"r1_{i}.xml", _bare(flagged), steps=steps)
        s = RI.series([r0, r1])
        assert s["saturated"] is None, (steps, s["saturation_why"])
        c = s["latest_against_previous"]
        assert (c.get("totals") or {}).get("cleared", 0) == 0, (steps, c)
        if steps != "validation-pack":
            assert c["round"] == "NOT COMPARED", (steps, c["round"])
            assert c["classes_compared"] == [], (steps, c)


# --------------------------------------------- issues on residues added
def _placed_waters(tmp_path):
    """One rotamer outlier cleared, and five placed waters, each clashing
    with a side chain the earlier report already contained."""
    prot = [("A", i, "LEU", {}, []) for i in range(3, 61)]
    before = ([("A", 1, "ARG", {"rota": "OUTLIER"}, []),
               ("A", 2, "SER", {"rota": "OUTLIER"}, [])] + prot)
    after = [("A", 1, "ARG", {}, []), ("A", 2, "SER", {"rota": "OUTLIER"}, [])]
    after += [("A", i, "LEU", {},
               [_clash(str(i), "CD1")] if i <= 7 else [])
              for i in range(3, 61)]
    after += [("A", 500 + i, "HOH", {}, [_clash(str(i), "O")])
              for i in range(3, 8)]
    return (_xml(tmp_path / "b.xml", before),
            _xml(tmp_path / "a.xml", after))


def test_a_contact_with_a_residue_the_round_added_is_new(tmp_path):
    """A clash between a placed water and a side chain both reports
    contain is an issue the round introduced."""
    before, after = _placed_waters(tmp_path)
    got = RI.compare(before, after)
    assert got["totals"]["cleared"] == 1, got["totals"]
    assert got["totals"]["new"] == 5, got["totals"]
    assert got["round"] == "NOT IMPROVED", got["why"]
    assert RI.series([before, after])["saturated"] is True


def test_an_issue_wholly_on_added_residues_counts_against_the_round(
        tmp_path):
    """Two pairs of placed waters clashing with each other: each issue is
    counted as `on_added_residue` and set against the round together with
    the new ones, so one flag cleared against two introduced is not an
    improvement."""
    prot = [("A", i, "LEU", {}, []) for i in range(3, 10)]
    before = [("A", 1, "ARG", {"rota": "OUTLIER"}, [])] + prot
    after = [("A", 1, "ARG", {}, [])] + prot + [
        ("A", 601, "HOH", {}, [_clash("91", "O")]),
        ("A", 602, "HOH", {}, [_clash("91", "O")]),
        ("A", 603, "HOH", {}, [_clash("92", "O")]),
        ("A", 604, "HOH", {}, [_clash("92", "O")])]
    got = RI.compare(_xml(tmp_path / "b.xml", before),
                     _xml(tmp_path / "a.xml", after))
    t = got["totals"]
    assert (t["cleared"], t["new"], t["on_added_residue"]) == (1, 0, 2), t
    assert got["round"] == "NOT IMPROVED", got["why"]
    assert "wholly on residues" in got["why"], got["why"]
