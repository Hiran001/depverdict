# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `depverdict.validate.attribute`.

The arms assert these properties of the record:

* **A missing measurement is not read as a good one.** Every node in the
  record is MEASURED or NOT MEASURED, a NOT MEASURED node never carries a
  value, and a class neither report assesses is NOT MEASURED rather than
  zero. The assertion walks the whole record, so a new field cannot be
  added as a bare value.
* **Both halves are always present.** A threshold count and a
  distribution answer different questions: in the first reproduction
  below, the outlier count among the 22 residues the operation moved
  stays at 22 while 14 of them improve. `require_both=True` raises
  rather than return one half.
* **No entry is dropped by the identifier parser.** Every spelling the
  project emits is either parsed or reported unparsed with a reason,
  because a dropped entry would make an attribution look complete when
  it is not.
* **"Moved nothing" is distinct from "nothing changed".** Those are
  different facts and the record gives them different states. There are
  seven states, each decided by a quantity the run computed, and this
  file reaches all of them.
* **A bad input raises rather than returning an empty touched set.** An
  unreadable residue identifier, an unknown operation kind and an edit
  record that does not say what moved all raise, because an empty set
  returned for a bad input reads exactly like an operation that moved
  nothing.

The two reproductions at the end run against case structures that are
not part of the repository and are located through `case_fixtures`. On a
machine without them they report NOT RUN, which is neither a pass nor a
failure.

Run: ./.venv/bin/python -m pytest -q tests/test_attribute.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so it
# is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import json
import pathlib

import pytest

from depverdict.validate import attribute as A

CASE = case_fixtures.path("case_root")
R5 = case_fixtures.path("full_round5_report")
R8 = case_fixtures.path("full_round8_report")
R11 = case_fixtures.path("full_round11_report")
#: The figures the two reproductions were fixed to, and where the
#: round 8 edit record sits under the case root, from the local
#: fixture map. None where the map does not hold them.
E = case_fixtures.expected("attribute")
EDITS8 = (CASE / E["round8_edit_record"] if CASE and E
          else case_fixtures.missing("round8_edit_record"))
MODEL11 = case_fixtures.path("full_round11_model")


# ------------------------------------------------------- synthetic reports

def _row(chain, num, name, *, rsrz=None, rota=None, rama=None, rscc=None,
         altcode=None, icode=None, clashes=()) -> str:
    at = [f'chain="{chain}"', f'resnum="{num}"', f'resname="{name}"']
    if rsrz is not None:
        at.append(f'rsrz="{rsrz}"')
    if rscc is not None:
        at.append(f'rscc="{rscc}"')
    if rota is not None:
        at.append(f'rota="{rota}"')
    if rama is not None:
        at.append(f'rama="{rama}"')
    if altcode:
        at.append(f'altcode="{altcode}"')
    if icode:
        at.append(f'icode="{icode}"')
    kids = "".join(f'<clash cid="{cid}" atom="{atom}" dist="2.0" '
                   f'clashmag="0.5"/>' for cid, atom in clashes)
    return f'<ModelledSubgroup {" ".join(at)}>{kids}</ModelledSubgroup>'


def _report(tmp_path, name, rows, *, clashscore="1.0") -> str:
    xml = ('<?xml version="1.0"?><wwPDB-validation-information>'
           f'<Entry pdbid="SYNT" PDB-resolution="2.00" '
           f'clashscore="{clashscore}"/>' + "".join(rows)
           + "</wwPDB-validation-information>")
    p = tmp_path / name
    p.write_text(xml)
    return str(p)


@pytest.fixture()
def pair_moved(tmp_path):
    """A/12 moves: it gains an RSRZ outlier and a contact with A/13.

    A/10 clears a rotamer outlier that the operation never touched, and
    A/10 and A/11 change their RSRZ although nothing moved them, which is
    the fact the record has to state.
    """
    before = _report(tmp_path, "before.xml", [
        _row("A", 10, "LEU", rsrz=3.10, rota="OUTLIER", rama="Favored"),
        _row("A", 11, "ALA", rsrz=1.00, rota="Favored", rama="Favored"),
        _row("A", 12, "SER", rsrz=1.50, rota="Favored", rama="Favored"),
        _row("A", 13, "GLY", rsrz=0.50, rota="Favored", rama="Favored"),
    ])
    after = _report(tmp_path, "after.xml", [
        _row("A", 10, "LEU", rsrz=2.80, rota="Favored", rama="Favored"),
        _row("A", 11, "ALA", rsrz=1.20, rota="Favored", rama="Favored"),
        _row("A", 12, "SER", rsrz=2.40, rota="Favored", rama="Favored",
             clashes=[("1", "CB")]),
        _row("A", 13, "GLY", rsrz=0.50, rota="Favored", rama="Favored",
             clashes=[("1", "N")]),
    ])
    return before, after


@pytest.fixture()
def pair_identical(tmp_path):
    """Two reports describing the same model. Nothing crossed, nothing
    moved: the branch where an untouched score is constant."""
    rows = [
        _row("A", 10, "LEU", rsrz=3.10, rota="OUTLIER", rama="Favored"),
        _row("A", 11, "ALA", rsrz=1.00, rota="Favored", rama="Favored"),
        _row("A", 12, "SER", rsrz=1.50, rota="Favored", rama="Favored"),
    ]
    return (_report(tmp_path, "same_a.xml", rows),
            _report(tmp_path, "same_b.xml", rows))


# -------------------------------------------------- the shape of a record

def _value_bearing(node, path=""):
    """Every dict in the record carrying a `value` key, walked whole.

    `A.walk` is not used for this, because it selects on status: it
    yields a node only where `status` is MEASURED or NOT MEASURED, so
    that predicate always holds over its output, and it does not yield a
    dict carrying a value and no status. This record holds 15
    value-bearing dicts against the 12 `walk` yields.
    """
    out = []
    if isinstance(node, dict):
        if "value" in node:
            out.append((path, node))
        for k, v in node.items():
            out += _value_bearing(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += _value_bearing(v, f"{path}[{i}]")
    return out


def test_every_node_is_measured_or_not_measured(pair_moved):
    """No bare value anywhere in the record.

    A reader that scans for `value` finds the key in both cases, so an
    absence is not mistaken for a zero.
    """
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    nodes = A.walk(rec)
    assert nodes, "the record carries no measurement nodes at all"
    for path, node in nodes:
        assert node["status"] in (A.MEASURED, A.NOT_MEASURED), path
        assert "value" in node, f"{path} has no value key"
        if node["status"] == A.NOT_MEASURED:
            assert node["value"] is None, f"{path} is absent and has a value"
            assert node["reason"], f"{path} is absent with no reason"
        else:
            assert node["measured_by"], f"{path} says nothing made it"

    # The same claim over the whole record. Every dict carrying a value
    # is either a measurement node or a declared bar, which is a value
    # with the provenance that fixed it rather than something measured
    # on this run. The record carries three bars: bars.rsrz_outlier,
    # bars.contact_radius_A and bars.name_cap. A value that is neither
    # is the bare value this arm refuses.
    walked = {id(n) for _p, n in nodes}
    everything = _value_bearing(rec)
    assert len(everything) >= len(nodes), (len(everything), len(nodes))
    bare = []
    for path, node in everything:
        if id(node) in walked:
            continue
        if node.get("status") in (A.MEASURED, A.NOT_MEASURED):
            continue
        if str(node.get("provenance") or "").strip():
            continue
        bare.append((path, sorted(node)))
    assert not bare, (
        f"{len(bare)} value(s) carry neither a status nor a provenance, "
        f"so a reader cannot tell a measurement from a bar: {bare}")


def test_the_absence_index_names_every_absence(pair_moved):
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    index = {r["path"] for r in rec["not_measured"]}
    walked = {p for p, n in A.walk(rec) if n["status"] == A.NOT_MEASURED}
    assert index == walked, (index ^ walked)


def test_a_class_neither_report_assesses_is_not_zero(pair_moved):
    """A class a report does not assess is not a class it found clean."""
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues", "residues": []})
    for cls in ("bond", "plane"):
        node = rec["sets"]["classes"][cls]
        assert node["status"] == A.NOT_MEASURED, cls
        assert "not a class it found clean" in node["reason"]
    assert rec["sets"]["classes"]["rotamer"]["status"] == A.MEASURED


def test_a_residue_scored_by_only_one_report_is_named_not_dropped(tmp_path):
    before = _report(tmp_path, "b.xml", [
        _row("A", 10, "LEU", rsrz=1.0, rota="Favored")])
    after = _report(tmp_path, "a.xml", [
        _row("A", 10, "LEU", rsrz=1.0, rota="Favored"),
        _row("A", 99, "HOH", rscc=0.9)])
    rec = A.attribute(before, after, {"kind": "residues", "residues": []})
    res = rec["distribution"]["residues"]
    assert res["in_both"] == 1
    assert res["only_after"]["n"] == 1 and res["only_after"]["names"] == ["A/99"]
    assert res["only_before"]["n"] == 0


def test_conformers_merge_and_the_worse_value_survives(tmp_path):
    """One row per conformer is what the report writes; one residue is
    what the model holds. The merge keeps the worse figure and records
    that there was more than one row."""
    rows = [_row("A", 20, "VAL", rsrz=1.0, altcode="A", rota="Favored"),
            _row("A", 20, "VAL", rsrz=5.0, altcode="B", rota="OUTLIER")]
    before = _report(tmp_path, "b.xml", rows)
    after = _report(tmp_path, "a.xml", rows)
    rec = A.attribute(before, after, {"kind": "residues", "residues": []})
    assert rec["inputs"]["before_report"]["rows"] == 2
    assert rec["inputs"]["before_report"]["residues_after_merge"] == 1
    node = rec["sets"]["classes"]["rsrz_over_2"]
    assert node["value"]["before"] == 1, "the worse conformer did not survive"


# ------------------------------------------------- both halves, or neither

def test_the_record_always_carries_both_halves(pair_moved):
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    assert "sets" in rec and "distribution" in rec
    assert rec["completeness"]["value"] == "BOTH"
    assert "not_sufficient_alone" in rec["sets"]
    assert "not_sufficient_alone" in rec["distribution"]


def test_no_public_function_returns_one_half_alone():
    """The refusal is structural: the two halves are private functions
    and the only public entry point returns both."""
    for name in A.__all__:
        assert not name.startswith("_"), name
    assert "_sets_half" not in A.__all__
    assert "_distribution_half" not in A.__all__
    assert callable(A._sets_half) and callable(A._distribution_half)


def test_require_both_raises_when_the_distribution_cannot_be_measured(
        tmp_path):
    """A report pair carrying no rsrz gives a set comparison and no
    distribution. That is SET ONLY, and `require_both` refuses it."""
    before = _report(tmp_path, "b.xml", [
        _row("A", 10, "LEU", rota="OUTLIER"), _row("A", 11, "ALA",
                                                   rota="Favored")])
    after = _report(tmp_path, "a.xml", [
        _row("A", 10, "LEU", rota="Favored"), _row("A", 11, "ALA",
                                                   rota="OUTLIER")])
    rec = A.attribute(before, after, {"kind": "residues", "residues": []})
    assert rec["completeness"]["value"] == "SET ONLY"
    assert rec["distribution"]["quantities"]["rsrz"]["status"] == A.NOT_MEASURED
    with pytest.raises(A.AttributionIncomplete) as e:
        A.attribute(before, after, {"kind": "residues", "residues": []},
                    require_both=True)
    assert "distribution" in str(e.value)


def test_an_unknown_quantity_is_reported_not_ignored(pair_moved):
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues", "residues": []},
                      quantities=("rsrz", "banana"))
    node = rec["distribution"]["quantities"]["banana"]
    assert node["status"] == A.NOT_MEASURED and "banana" in node["reason"]


# ------------- the attribution states: five here, two under refusals

def _state(rec):
    return rec["reading"]["attribution_state"]["value"]


def test_moved_nothing_is_not_nothing_changed(pair_moved, pair_identical):
    """The negative control. An operation that moved nothing attributes
    nothing, and that reads differently from nothing having changed."""
    bm, am = pair_moved
    bi, ai = pair_identical
    empty = {"kind": "residues", "residues": []}

    moved_nothing = A.attribute(bm, am, empty)
    assert _state(moved_nothing) == "NOTHING DECLARED MOVED"
    assert moved_nothing["sets"]["totals"]["n_changed_entries"] > 0
    assert moved_nothing["sets"]["totals"]["n_new_attributable"] == 0
    assert moved_nothing["sets"]["totals"]["n_cleared_attributable"] == 0
    assert "NOT a finding" in moved_nothing["reading"][
        "attribution_state"]["why"]

    nothing_at_all = A.attribute(bi, ai, empty)
    assert _state(nothing_at_all) == "NOTHING MOVED AND NOTHING CHANGED"
    assert nothing_at_all["sets"]["totals"]["n_changed_entries"] == 0

    assert _state(moved_nothing) != _state(nothing_at_all)


def test_the_other_three_states_are_reachable(pair_moved, pair_identical):
    bm, am = pair_moved
    bi, ai = pair_identical
    assert _state(A.attribute(bm, am, {"kind": "residues",
                                       "residues": ["A/12"]})) == "ATTRIBUTED"
    assert _state(A.attribute(bm, am, {"kind": "residues",
                                       "residues": ["A/11"]})) \
        == "NONE ATTRIBUTABLE"
    assert _state(A.attribute(bi, ai, {"kind": "residues",
                                       "residues": ["A/12"]})) \
        == "NO CHANGE TO ATTRIBUTE"


def test_attribution_follows_the_touched_set(pair_moved):
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    rsrz = rec["sets"]["classes"]["rsrz_over_2"]
    assert [i["id"] for i in rsrz["new"]] == ["A/12"]
    assert rsrz["value"]["n_new_attributable"] == 1
    rota = rec["sets"]["classes"]["rotamer"]
    assert [i["id"] for i in rota["cleared"]] == ["A/10"]
    assert rota["value"]["n_cleared_attributable"] == 0, (
        "A/10 was not in the touched set")
    clash = rec["sets"]["classes"]["clash_pair"]
    assert clash["value"]["n_new"] == 1
    assert clash["value"]["n_new_attributable"] == 1, (
        "a contact is attributable through either partner")
    assert clash["new"][0]["touched_residues"] == ["A/12"]


# ------------------------------- an untouched score is not a constant

def test_untouched_change_is_measured_and_both_branches_fire(
        pair_moved, pair_identical):
    """A residue the operation did not touch can still change its score:
    in the first reproduction below, most untouched residues change
    their RSRZ although their coordinates are identical. The record
    states the fact with the run's own number, and the other branch is
    reachable."""
    bm, am = pair_moved
    rec = A.attribute(bm, am, {"kind": "residues", "residues": ["A/12"]})
    ut = rec["distribution"]["quantities"]["rsrz"]["value"]["untouched"]
    assert ut["n"] == 3 and ut["values_changed"] == 2
    said = " ".join(rec["reading"]["untouched_is_not_exculpation"]["value"])
    assert "2 of 3" in said and "is NOT evidence" in said

    bi, ai = pair_identical
    same = A.attribute(bi, ai, {"kind": "residues", "residues": ["A/12"]})
    ut2 = same["distribution"]["quantities"]["rsrz"]["value"]["untouched"]
    assert ut2["values_changed"] == 0
    said2 = " ".join(same["reading"]["untouched_is_not_exculpation"]["value"])
    assert "behaved as a constant" in said2 and "not a general one" in said2


def test_the_distribution_is_reported_beside_the_summary(pair_moved):
    """A summary statistic can point the opposite way from its own
    distribution, so the two are reported together."""
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    g = rec["distribution"]["quantities"]["rsrz"]["value"]["touched"]
    for half in ("delta", "before", "after"):
        for k in ("n", "min", "q1", "median", "q3", "max", "mean"):
            assert k in g[half], f"{half} is missing {k}"
    assert g["improved"] + g["worsened"] + g["unchanged"] == g["n"]
    assert g["over_bar"]["bar"] == A.RSRZ_OUTLIER
    assert g["over_bar"]["provenance"]


def test_a_count_can_hide_a_gain_and_the_record_shows_both(tmp_path):
    """Every touched residue improves and not one crosses the bar, so the
    count alone reports no change. The record shows both."""
    before = _report(tmp_path, "b.xml", [
        _row("A", n, "LEU", rsrz=v, rota="Favored")
        for n, v in ((10, 8.0), (11, 6.0), (12, 4.0))])
    after = _report(tmp_path, "a.xml", [
        _row("A", n, "LEU", rsrz=v, rota="Favored")
        for n, v in ((10, 7.5), (11, 5.5), (12, 3.5))])
    rec = A.attribute(before, after,
                      {"kind": "residues",
                       "residues": ["A/10", "A/11", "A/12"]})
    counts = rec["sets"]["classes"]["rsrz_over_2"]["value"]
    assert counts["n_new"] == 0 and counts["n_cleared"] == 0
    t = rec["distribution"]["quantities"]["rsrz"]["value"]["touched"]
    assert t["improved"] == 3 and t["delta"]["median"] == -0.5
    assert _state(rec) == "NO CHANGE TO ATTRIBUTE"


# ---------------------------------------------------- the identifier parser

PARSER_CASES = [
    ("plain", "A/41/", "rsrz_over_2", "PARSED", ["A/41"]),
    ("insertion code", "A/52A/", "rsrz_over_2", "PARSED", ["A/52A"]),
    ("insertion code inline", "A/52A", None, "PARSED", ["A/52A"]),
    ("altloc bracketed", "A/217[A]", None, "PARSED", ["A/217"]),
    ("contact pair", "A/63/C <-> A/63/OD1", "clash_pair", "PARSED",
     ["A/63", "A/63"]),
    ("contact with icode", "A/52A/OG <-> B/91/OE2", "clash_pair", "PARSED",
     ["A/52A", "B/91"]),
    ("geometry with atoms", "A/41 C-N-CA", "angle", "PARSED", ["A/41"]),
    ("one letter third, per-residue", "A/100/A", "rsrz_over_2", "PARSED",
     ["A/100A"]),
    ("one letter third, contact", "A/100/A <-> B/7/O", "clash_pair",
     "PARSED", ["A/100", "B/7"]),
    ("one letter third, no class", "A/100/A", None, "UNPARSED", []),
    ("wwPDB colon ligand", "1:A:401:NAG:C1", None, "PARSED", ["A/401"]),
    ("wwPDB colon water", "1:A:290:HOH:O", None, "PARSED", ["A/290"]),
    ("wwPDB colon altloc", "1:A:217[A]:ARG:HH11", None, "PARSED", ["A/217"]),
    ("wwPDB colon icode", "1:A:52A:SER:OG", None, "PARSED", ["A/52A"]),
    ("rubbish", "not a residue", None, "UNPARSED", []),
    ("empty", "", None, "UNPARSED", []),
    ("no separator", "A143", None, "UNPARSED", []),
    ("non numeric", "A/xyz/", None, "UNPARSED", []),
    ("two letter icode", "A/52AB/", None, "UNPARSED", []),
]


@pytest.mark.parametrize("name,text,cls,status,keys", PARSER_CASES,
                         ids=[c[0] for c in PARSER_CASES])
def test_every_identifier_is_parsed_or_reported_unparsed(
        name, text, cls, status, keys):
    """No entry is dropped. An identifier this reader cannot read comes
    back with a reason, because an entry that disappeared would make an
    attribution look complete when it is not."""
    got = A.parse_identifier(text, cls=cls)
    assert got["status"] == status, got
    assert [A._key_str(k) for k in got["residues"]] == keys, got
    if status == "UNPARSED":
        assert got["unparsed"] and all(u["reason"] for u in got["unparsed"])


def test_the_ambiguous_third_field_is_refused_not_guessed():
    """`A/100/A` is residue A/100A under one spelling and atom A of
    residue A/100 under the other. Guessing attaches one residue's
    evidence to another, which is what the insertion code rule exists to
    stop."""
    got = A.parse_identifier("A/100/A")
    assert got["status"] == "UNPARSED"
    u = got["unparsed"][0]
    assert u.get("ambiguous") is True
    assert u["key_if_icode"] == ("A", 100, "A")
    assert u["key_if_atom"] == ("A", 100, "")
    assert A.parse_identifier("A/100/A", cls="rsrz_over_2")["residues"] \
        == [("A", 100, "A")]
    assert A.parse_identifier("A/100/A", cls="clash_pair")["residues"] \
        == [("A", 100, "")]


def test_a_ligand_and_a_water_are_identified_only_where_the_name_is_there():
    """The slash spelling carries no component name, so it cannot say
    whether A/401 is a ligand. The module reads the reports' rows for
    that reason, and the parser says so rather than inferring."""
    lig = A.parse_identifier("1:A:401:NAG:C1")
    wat = A.parse_identifier("1:A:290:HOH:O")
    pol = A.parse_identifier("1:A:217:ARG:CA")
    assert lig["sides"][0]["component"] == "other"
    assert wat["sides"][0]["component"] == "water"
    assert pol["sides"][0]["component"] == "polymer"
    assert A.parse_identifier("A/401/")["sides"][0]["component"] \
        == "unknown from the identifier"


def test_an_altloc_is_recorded_and_kept_out_of_the_key():
    got = A.parse_identifier("1:A:217[A]:ARG:HH11")
    assert got["residues"] == [("A", 217, "")]
    assert got["sides"][0]["altloc"] == "A"


# --------------------------------------------------------------- refusals

def test_an_unknown_operation_kind_is_refused_with_the_vocabulary():
    with pytest.raises(A.AttributionInputError) as e:
        A.touched_residues({"kind": "whatever"})
    assert "whatever" in str(e.value)
    for kind in A.OPERATION_KINDS:
        assert kind in str(e.value)


def test_an_unreadable_residue_identifier_raises_rather_than_shrinking():
    """An empty touched set returned for a bad input reads exactly like an
    operation that moved nothing."""
    with pytest.raises(A.AttributionInputError) as e:
        A.touched_residues({"kind": "residues", "residues": ["A/41", "oops"]})
    assert "oops" in str(e.value)


def test_a_missing_residues_key_is_refused():
    with pytest.raises(A.AttributionInputError) as e:
        A.touched_residues({"kind": "residues"})
    assert "Pass []" in str(e.value)


def test_an_edit_record_that_does_not_say_what_moved_names_its_keys(
        tmp_path):
    """The refusal names the keys the record does carry, so that a wrong
    assumption about a field name is visible in the message."""
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({"operations": [], "n_targets": 3}))
    with pytest.raises(A.AttributionInputError) as e:
        A.touched_residues({"kind": "edit_record", "path": str(p)})
    assert "operations_applied" in str(e.value)
    assert "n_targets" in str(e.value) and "operations" in str(e.value)


def test_an_absent_report_raises_rather_than_returning_a_record(tmp_path):
    rows = [_row("A", 10, "LEU", rsrz=1.0, rota="Favored")]
    real = _report(tmp_path, "real.xml", rows)
    with pytest.raises(A.AttributionInputError) as e:
        A.attribute(real, str(tmp_path / "nope.xml"),
                    {"kind": "residues", "residues": []})
    assert "nothing was attributed" in str(e.value)


def test_an_absent_model_for_an_added_operation_is_not_measured(tmp_path):
    """A distance needs something to measure it in. Without the model the
    touched set is NOT MEASURED and every entry's attribution is unknown
    rather than false."""
    rows = [_row("A", 10, "LEU", rsrz=1.0, rota="OUTLIER")]
    before = _report(tmp_path, "b.xml", rows)
    after = _report(tmp_path, "a.xml", [
        _row("A", 10, "LEU", rsrz=1.0, rota="Favored")])
    rec = A.attribute(before, after,
                      {"kind": "added_residues",
                       "model_after": str(tmp_path / "absent.cif")})
    assert rec["touched"]["status"] == A.NOT_MEASURED
    assert _state(rec) == "TOUCHED SET NOT MEASURED"
    why = rec["reading"]["attribution_state"]["why"]
    assert "unknown, NOT zero" in why


def _tiny_model(path) -> str:
    """ALA A/10 at the origin, ALA A/40 twenty Angstrom away, and a water
    A/90 two and a half Angstrom from the first."""
    import gemmi
    st = gemmi.Structure()
    st.name = "TINY"
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for num, name, atoms in (
            (10, "ALA", [("CA", "C", (0.0, 0.0, 0.0))]),
            (40, "ALA", [("CA", "C", (20.0, 0.0, 0.0))]),
            (90, "HOH", [("O", "O", (2.5, 0.0, 0.0))])):
        res = gemmi.Residue()
        res.name = name
        res.seqid = gemmi.SeqId(num, " ")
        for an, el, (x, y, z) in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(x, y, z)
            a.occ, a.b_iso = 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.setup_cell_images()
    doc = st.make_mmcif_document()
    doc.write_file(str(path))
    return str(path)


def test_an_added_residue_touches_what_is_near_it_and_nothing_else(tmp_path):
    """The proximity path, on a model small enough to check by hand.

    The water sits 2.5 A from A/10 and 17.5 A from A/40, so a 4 A radius
    reaches one of them. This arm exercises the contact arithmetic on any
    machine, where the reproductions below need the case structures.
    """
    model = _tiny_model(tmp_path / "tiny.cif")
    before = _report(tmp_path, "b.xml", [
        _row("A", 10, "ALA", rsrz=1.0, rota="Favored"),
        _row("A", 40, "ALA", rsrz=1.0, rota="Favored")])
    after = _report(tmp_path, "a.xml", [
        _row("A", 10, "ALA", rsrz=2.5, rota="Favored"),
        _row("A", 40, "ALA", rsrz=2.5, rota="Favored"),
        _row("A", 90, "HOH", rscc=0.9)])
    rec = A.attribute(before, after,
                      {"kind": "added_residues", "model_after": model},
                      require_both=True)
    t = rec["touched"]
    assert t["added_residues"]["names"] == ["A/90"], (
        "the added residue is derived from the pair of reports")
    assert t["value"] == ["A/10"], t["value"]
    assert t["means_moved"] is False
    assert t["contacts"]["A/10"]["distance_A"] == pytest.approx(2.5, abs=1e-3)
    new = rec["sets"]["classes"]["rsrz_over_2"]["new"]
    assert {i["id"]: i["attributable"] for i in new} == {"A/10": True,
                                                         "A/40": False}
    assert A.parse_identifier("A/90/")["sides"][0]["component"] \
        == "unknown from the identifier"


def test_a_narrower_radius_reaches_nothing_and_says_so(tmp_path):
    """The negative control for the radius. At 1 A the water touches
    nothing, and an empty touched set from a measurement that ran is
    given a different state from one that was declared empty."""
    model = _tiny_model(tmp_path / "tiny.cif")
    before = _report(tmp_path, "b.xml", [
        _row("A", 10, "ALA", rsrz=1.0, rota="Favored")])
    after = _report(tmp_path, "a.xml", [
        _row("A", 10, "ALA", rsrz=2.5, rota="Favored"),
        _row("A", 90, "HOH", rscc=0.9)])
    rec = A.attribute(before, after,
                      {"kind": "added_residues", "model_after": model,
                       "contact_radius_A": 1.0})
    t = rec["touched"]
    assert t["status"] == A.MEASURED and t["value"] == []
    assert t["radius_A"] == 1.0
    assert rec["sets"]["classes"]["rsrz_over_2"]["value"]["n_new"] == 1
    # An empty set that was measured is not an empty set that was
    # declared. Both attribute nothing and they are different facts, so
    # they get different states and a caller switching on the string
    # does not merge them.
    assert _state(rec) == "TOUCHED SET MEASURED EMPTY"
    declared = A.attribute(before, after, {"kind": "residues",
                                           "residues": []})
    assert _state(declared) == "NOTHING DECLARED MOVED"
    assert _state(rec) != _state(declared)


def test_the_edit_record_accounting_is_reported_not_asserted_away(tmp_path):
    """A target in neither the applied nor the declined list left no row,
    so the record establishes nothing about it. The count is the finding."""
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({
        "n_targets": 5, "atoms_moved": 3,
        "operations_applied": [{"chain": "A", "seqid": 12}],
        "operations_declined": [{"chain": "A", "seqid": 13}]}))
    node = A.touched_residues({"kind": "edit_record", "path": str(p)})
    acc = node["target_accounting"]
    assert acc["n_unaccounted"] == 3 and acc["closes"] is False
    assert "accounts for 2 of them" in node["target_accounting_warning"]


# ----------------------------------------------------------- housekeeping

def test_a_capped_list_states_its_true_count():
    """A capped list is not a total, so a cap always travels with the
    true count."""
    small = A._names(["a", "b"])
    assert small == {"n": 2, "names": ["a", "b"], "names_truncated": False}
    big = A._names([str(i) for i in range(A.NAME_CAP + 10)])
    assert big["n"] == A.NAME_CAP + 10
    assert len(big["names"]) == A.NAME_CAP and big["names_truncated"] is True


def test_every_bar_carries_its_provenance():
    for name, bar in A.BARS.items():
        assert bar["value"] is not None, name
        assert bar["provenance"], name


def test_the_record_can_be_serialised(pair_moved):
    """An orchestrator receives this over a wire, so every value in it has
    to survive json."""
    before, after = pair_moved
    rec = A.attribute(before, after, {"kind": "residues",
                                      "residues": ["A/12"]})
    again = json.loads(json.dumps(rec))
    assert again["completeness"]["value"] == "BOTH"
    assert A.headline(rec), "the scannable form is empty"


def test_importing_in_either_order_does_not_cycle():
    """`depverdict.orchestrate.state` imports `depverdict.validate.molprobity`
    and this module imports state. Neither import order cycles. The arm
    fails if `depverdict/validate/__init__` imports this module eagerly."""
    import importlib
    import sys
    for order in (("depverdict.validate.attribute", "depverdict.orchestrate.state"),
                  ("depverdict.orchestrate.state", "depverdict.validate.attribute")):
        for name in order:
            sys.modules.pop(name, None)
        for name in order:
            importlib.import_module(name)


# ------------------------------------------------------- the reproductions

def _need(*paths):
    absent = [str(p) for p in paths if not pathlib.Path(p).exists()]
    if not E:
        absent.insert(0, "the expected figures in the local fixture "
                         "map")
    if absent:
        pytest.skip("NOT RUN, not a pass: this project's case data is not "
                    "on this machine, so the reproduction established "
                    f"nothing. Absent: {absent[0]}")


def test_reproduction_1_round_5_against_round_8():
    """Round 5 against round 8, a refit of side chains. The expected values
    were fixed before the module was run on these reports and are held in
    the local fixture map.

    Every new contact and every new rotamer outlier sits in a residue the
    refit moved, and none of the new real-space outliers does. The
    distribution adds what the count does not show: the moved residues
    improved by a median that the count over the bar does not register.
    """
    _need(R5, R8, EDITS8)
    x = E["reproduction_1"]
    rec = A.attribute(str(R5), str(R8),
                      {"kind": "edit_record", "path": str(EDITS8)},
                      require_both=True)
    assert len(rec["touched"]["value"]) == x["touched"]
    assert rec["touched"]["atoms_moved"] == x["atoms_moved"]
    acc = rec["touched"]["target_accounting"]
    assert [acc["n_targets"], acc["n_applied"], acc["n_declined"],
            acc["n_unaccounted"]] == x["accounting"]

    cl = rec["sets"]["classes"]["clash_pair"]["value"]
    assert [cl["n_new"], cl["n_new_attributable"]] == x["clash_pair"]
    assert cl["n_new"] == cl["n_new_attributable"]
    ro = rec["sets"]["classes"]["rotamer"]["value"]
    assert [ro["n_new"], ro["n_new_attributable"]] == x["rotamer"]
    assert ro["n_new"] == ro["n_new_attributable"]
    rz = rec["sets"]["classes"]["rsrz_over_2"]["value"]
    assert [rz["before"], rz["after"]] == x["rsrz_before_after"]
    assert [rz["n_new"], rz["n_new_attributable"]] == x["rsrz_new"]
    assert rz["n_new_attributable"] == 0
    assert [i["id"] for i in rec["sets"]["classes"]["rsrz_over_2"]["new"]] \
        == x["rsrz_new_ids"]

    d = rec["distribution"]["quantities"]["rsrz"]["value"]
    assert d["touched"]["n"] == x["touched"]
    assert d["touched"]["delta"]["median"] == pytest.approx(
        x["touched_median"], abs=1e-4)
    assert [d["touched"]["improved"], d["touched"]["worsened"]] \
        == x["touched_improved_worsened"]
    assert [d["touched"]["over_bar"]["before"],
            d["touched"]["over_bar"]["after"]] == x["over_bar"]
    assert d["untouched"]["n"] == x["untouched"]
    assert d["untouched"]["values_changed"] == x["untouched_changed"], (
        "the untouched residues' scores are not constant, which is the "
        "fact that stops `attributable: false` being read as exculpation")
    assert [d["untouched"]["improved"], d["untouched"]["worsened"]] \
        == x["untouched_improved_worsened"]
    assert _state(rec) == "ATTRIBUTED"


def test_reproduction_2_round_5_against_round_11():
    """Round 5 against round 11. The expected values were fixed before
    the module was run on these reports and are held in the local fixture
    map.

    Waters were added and nothing else changed. The real-space outlier
    count holds, two residues cross in and two cross out, and neither
    newcomer is near a placed water.
    """
    _need(R5, R11, MODEL11)
    x = E["reproduction_2"]
    rec = A.attribute(str(R5), str(R11),
                      {"kind": "added_residues", "model_after": str(MODEL11)},
                      require_both=True)
    t = rec["touched"]
    assert t["added_residues"]["n"] == x["added"]
    assert t["added_not_found_in_model"]["n"] == 0
    assert t["means_moved"] is False, (
        "an operation that adds atoms moves nothing, and the record has to "
        "say that its touched set is proximity rather than movement")
    assert len(t["value"]) == x["touched"]

    rz = rec["sets"]["classes"]["rsrz_over_2"]["value"]
    assert [rz["before"], rz["after"]] == x["rsrz_before_after"]
    assert rz["before"] == rz["after"]
    new = rec["sets"]["classes"]["rsrz_over_2"]["new"]
    cleared = rec["sets"]["classes"]["rsrz_over_2"]["cleared"]
    assert [i["id"] for i in new] == x["rsrz_new_ids"]
    assert [i["id"] for i in cleared] == x["rsrz_cleared_ids"]
    assert not any(i["attributable"] for i in new), (
        "neither newcomer contacts a placed water")
    assert rz["n_new_attributable"] == 0

    d = rec["distribution"]["quantities"]["rsrz"]["value"]
    assert d["touched"]["n"] == x["touched"]
    assert d["touched"]["delta"]["median"] == pytest.approx(
        x["touched_median"], abs=1e-4)
    assert d["untouched"]["n"] == x["untouched"]
    assert d["untouched"]["delta"]["median"] == pytest.approx(
        x["untouched_median"], abs=1e-4)
    assert rec["distribution"]["residues"]["only_after"]["n"] == \
        x["added"], (
        "the added waters are scored by the second report alone and are "
        "NOT COMPARED, rather than omitted from the denominator")
    assert _state(rec) == "NONE ATTRIBUTABLE"
