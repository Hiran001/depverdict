# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Criteria version 10, the local contact check: for a correction toward
the declared component, the clash contacts in MolProbity's own contact list
(overlap at least 0.4 A, the clashscore's definition) that involve at least
one atom the correction moved are counted on the corrected model and on
its paired twin. The cycle is kept only where the corrected model's count
exceeds the twin's by at most 2; a difference of exactly 2 is AT_THE_BAR;
a contact list that cannot be read leaves the cycle NOT JUDGED, never a
pass. The depositor's question lists the clashing atom pairs.

The judge, driver and question arms build every contact list here, with
invented atoms, and hold the clashscore and R-free equal on every model, so
only the local count can decide; each fails on a judge without it. The
reader arm feeds the contact list's own row format. The two MolProbity
arms run the program on a built fixture with an atom planted against the
atoms the correction moved, so the names the operation records are shown
to be the names MolProbity prints; without the monomer library, the CCD,
RDKit or MolProbity they report NOT RUN.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import gemmi
import numpy as np
import pytest

from depverdict.orchestrate import driver
from depverdict.refine import composition, cycle

HERE = pathlib.Path(__file__).resolve().parent

#: The atoms an invented correction moved: a side chain at A/5.
MOVED = {"chain": "A", "seqid": 5, "icode": "", "code": "VAL",
         "atoms": ["CB", "CG1", "CG2", "HB", "HG11"]}
#: Contacts on both models, at the moved atoms and away from them.
SHARED = [["A/5 VAL CG1", "A/9 LEU CD1", 0.512],
          ["A/12 ILE CD1", "A/14 PHE CE2", 0.433]]
#: Contacts the correction adds at the moved atoms.
NEW_LOCAL = [["A/5 VAL CG2", "B/1 LIG C7", 0.471],
             ["A/5 VAL HB", "B/1 LIG O5", 0.455],
             ["A/5 VAL HG11", "A/30 TYR OH", 0.618]]
#: Contacts added away from the moved atoms.
NEW_ELSEWHERE = [["A/40 ARG NH1", "A/44 GLU OE2", 0.52],
                 ["A/41 LYS HZ1", "A/2 SER OG", 0.41],
                 ["A/50 VAL HG21", "A/52 LEU HD11", 0.463]]


def _lists(pairs, *, unparsed=0, copy_label="CCP4 9.0.015"):
    return {"secondary_detail": {"molprobity_clashes": {
        "n": len(pairs), "rows_unparsed": unparsed, "pairs": pairs,
        "molprobity_copy": copy_label}}}


def _m(pairs, **kw):
    out = {"clashscore": 5.0, "rotamer_outlier_percent": 2.0,
           "clashing_pairs": 4, "rotamer_outliers": 2,
           "molprobity_clashes": len(pairs), "ramachandran_outliers": 0,
           "r_free": 0.2500}
    out.update(_lists(pairs, **kw))
    return out


def _judge(twin_pairs, corrected_pairs, *, moved=MOVED, twin_kw=None,
           corrected_kw=None):
    twin = {"ran": True, "same_keywords": True,
            "measurement": _m(twin_pairs, **(twin_kw or {})),
            "interval_against_corrected": 0.002,
            "interval_against_input": 0.002, "moved_atoms": moved}
    return cycle.judge(_m(twin_pairs), _m(corrected_pairs, **(corrected_kw
                                                              or {})),
                       r_free_interval=0.002,
                       require=cycle.PRIMARY_CRITERIA,
                       declared_composition={"agrees": True},
                       paired_twin=twin)


# ------------------------------------------------------------ the judge

def test_a_correction_adding_three_local_contacts_is_rolled_back():
    v = _judge(SHARED, SHARED + NEW_LOCAL)
    assert v["accepted"] is False and not v["not_judged"], v["reasons"]
    assert v["failed_criteria"] == ["local_contacts_against_twin"], v
    lc = v["declared_composition"]["paired_twin"]["local_contacts"]
    assert (lc["twin"]["n"], lc["corrected"]["n"], lc["difference"]) == \
        (1, 4, 3), lc
    assert [p["atoms"] for p in lc["added"]] == sorted(
        sorted(p[:2]) for p in NEW_LOCAL), lc["added"]
    text = " ".join(v["reasons"])
    assert "A/5 VAL HB - B/1 LIG O5 0.455" in text, text
    assert v["declared_composition"]["at_the_bar"] == []


def test_a_correction_adding_two_is_kept_at_the_bar():
    v = _judge(SHARED, SHARED + NEW_LOCAL[:2])
    assert v["accepted"] is True and not v["not_judged"], v["reasons"]
    assert v["verdicts"]["local_contacts_against_twin"] == "PASS"
    assert v["declared_composition"]["at_the_bar"] == [
        "local_contacts_against_twin"], v["declared_composition"]
    assert any(r.endswith("AT_THE_BAR") for r in v["reasons"]), v["reasons"]


def test_a_correction_adding_none_is_kept_and_not_at_the_bar():
    v = _judge(SHARED, list(SHARED))
    assert v["accepted"] is True and not v["not_judged"], v["reasons"]
    assert v["declared_composition"]["at_the_bar"] == []
    lc = v["declared_composition"]["paired_twin"]["local_contacts"]
    assert lc["difference"] == 0 and lc["counted"] is True


def test_the_count_is_against_the_twin_not_the_cycle_s_input():
    """The input already carries the three contacts and the twin does not:
    against the input the corrected model adds none, against its twin
    three, and the twin is what the rule compares with."""
    twin = {"ran": True, "same_keywords": True, "measurement": _m(SHARED),
            "interval_against_corrected": 0.002,
            "interval_against_input": 0.002, "moved_atoms": MOVED}
    v = cycle.judge(_m(SHARED + NEW_LOCAL), _m(SHARED + NEW_LOCAL),
                    r_free_interval=0.002, require=cycle.PRIMARY_CRITERIA,
                    declared_composition={"agrees": True}, paired_twin=twin)
    assert v["accepted"] is False and not v["not_judged"], v["reasons"]
    assert v["failed_criteria"] == ["local_contacts_against_twin"], v


def test_contacts_away_from_the_moved_atoms_are_not_counted():
    """Three contacts added elsewhere and one local: kept, difference 1."""
    v = _judge(SHARED, SHARED + NEW_ELSEWHERE + NEW_LOCAL[:1])
    assert v["accepted"] is True, v["reasons"]
    lc = v["declared_composition"]["paired_twin"]["local_contacts"]
    assert lc["difference"] == 1, lc


def test_a_member_under_the_overlap_bar_or_listed_twice_counts_once_or_not():
    low = [["A/5 VAL CG2", "B/1 LIG C9", 0.399]]
    twice = [NEW_LOCAL[0], [NEW_LOCAL[0][1], NEW_LOCAL[0][0], 0.471]]
    v = _judge(SHARED, SHARED + low + twice)
    lc = v["declared_composition"]["paired_twin"]["local_contacts"]
    assert lc["difference"] == 1, lc
    assert lc["below_overlap"]["corrected"] == [
        {"atoms": ["A/5 VAL CG2", "B/1 LIG C9"], "overlap_A": 0.399}]


def test_an_insertion_code_is_a_different_residue():
    other = [["A/5A VAL CG2", "B/1 LIG C7", 0.471]] * 1 + \
            [["A/5A VAL HB", "B/1 LIG O5", 0.455],
             ["A/5A VAL HG11", "A/30 TYR OH", 0.618]]
    v = _judge(SHARED, SHARED + other)
    assert v["accepted"] is True, v["reasons"]
    lc = v["declared_composition"]["paired_twin"]["local_contacts"]
    assert lc["difference"] == 0, lc


@pytest.mark.parametrize("kw,why", [
    ({"corrected_kw": {"unparsed": 1}}, "could not be read"),
    ({"twin_kw": {"unparsed": 2}}, "could not be read"),
    ({"moved": None}, "names no atom the correction moved"),
    ({"moved": dict(MOVED, atoms=[])}, "names no atom the correction moved"),
    ({"twin_kw": {"copy_label": "Phenix 2.2.1"}}, "different MolProbity"),
])
def test_an_unreadable_contact_list_is_not_judged_and_never_a_pass(kw, why):
    v = _judge(SHARED, list(SHARED), **kw)
    assert v["accepted"] is False and v["not_judged"] is True, v["reasons"]
    assert "local_contacts_against_twin" in v["required_but_not_compared"]
    assert any(why in r for r in v["reasons"]), v["reasons"]


def test_a_contact_list_not_recorded_is_not_judged():
    twin = {"ran": True, "same_keywords": True,
            "measurement": {k: v for k, v in _m(SHARED).items()
                            if k != "secondary_detail"},
            "interval_against_corrected": 0.002,
            "interval_against_input": 0.002, "moved_atoms": MOVED}
    v = cycle.judge(_m(SHARED), _m(SHARED), r_free_interval=0.002,
                    require=cycle.PRIMARY_CRITERIA,
                    declared_composition={"agrees": True},
                    paired_twin=twin)
    assert v["not_judged"] is True and v["accepted"] is False, v["reasons"]
    assert any("not recorded on the twin" in r for r in v["reasons"])


# --------------------------------------------------- through the driver

def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _run(tmp_path, monkeypatch, corrected_pairs):
    H = _H()

    def call(**kw):
        rec = H.stub_call(**kw)
        rec["corrects_toward"] = [{"chain": "A", "seqid": 5,
                                   "kind": "residue"}]
        rec["moved_atoms"] = dict(MOVED)
        twin = pathlib.Path(kw["out_dir"]) / "paired_baseline" / "t.cif"
        H.write_moved(kw["model"], twin, shift=0.0)
        rec["paired_baseline"] = {"ran": True, "xyzout": str(twin),
                                  "same_keywords": True}
        return rec
    resolved = copy.deepcopy(H.stub_resolved(fn=call))
    resolved["record"]["claim"] = "declared_composition"
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH), H.brief(H.SYNTH), H.brief(H.SYNTH)])
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub"})
    monkeypatch.setattr(driver, "pair_interval",
                        lambda a, b: (0.002, {"from": "a test"}))

    def clashes(model, copy=None):
        twin_or_input = ("paired_baseline" in str(model)
                         or "paired_twin" in str(model)
                         or str(model) == str(H.SYNTH))
        pairs = SHARED if twin_or_input else corrected_pairs
        return {"n": len(pairs), "rows_unparsed": 0, "pairs": pairs}
    for fn in ("clashing_pairs", "rotamer_outliers",
               "ramachandran_outliers"):
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {"n": 0})
    monkeypatch.setattr(cycle, "molprobity_clashes", clashes)
    seq = [H.decision()]
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections="data.mtz",
               secondary=True, r_free_interval=0.0030)
    rows = [json.loads(x) for x in (tmp_path / "run" / "decision_log.jsonl")
            .read_text().splitlines() if x.strip()]
    return rows[0], (tmp_path / "run" / "DECISION_LOG.md").read_text()


def test_the_driver_rolls_back_a_correction_adding_three_local_contacts(
        tmp_path, monkeypatch):
    row, log = _run(tmp_path, monkeypatch, SHARED + NEW_LOCAL)
    assert row["outcome"] == driver.ROLLED_BACK, row["why"]
    assert row["verdict"]["failed_criteria"] == [
        "local_contacts_against_twin"], row["verdict"]
    assert "the clash contacts at the atoms the correction moved" in \
        row["why"], row["why"]
    assert row["local_contacts"]["difference"] == 3
    assert "**Contacts at the atoms the correction moved**" in log
    assert "A/30 TYR OH - A/5 VAL HG11 0.618" in log, log[-3000:]


def test_the_driver_keeps_two_at_the_bar_and_labels_it(tmp_path,
                                                       monkeypatch):
    row, log = _run(tmp_path, monkeypatch, SHARED + NEW_LOCAL[:2])
    assert row["outcome"] == driver.ACCEPTED, row["why"]
    assert row["at_the_bar"] == ["local_contacts_against_twin"]
    assert "**AT_THE_BAR**: local_contacts_against_twin" in log


# ----------------------------------------------- the depositor's question

def test_the_hand_question_lists_the_clashing_atom_pairs(tmp_path):
    """A C-alpha correction rolled back on the local count: the question
    left at the site names the cycle, the outcome and every clashing pair
    at the moved atoms, on the corrected model and on the twin."""
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    from depverdict.refine import local
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        fx = m.residue(tmp_path / "fx", "VAL", 5, turn_deg=120.0)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: the fixture could not be built "
                    f"here ({type(exc).__name__}: {exc})")
    v = _judge(SHARED, SHARED + NEW_LOCAL)
    row = {"iteration": 4, "outcome": driver.ROLLED_BACK,
           "why": "the rule for a correction toward the declared component "
                  "was not met",
           "decision": {"operation_id": "protein.fix_ca_hand",
                        "where": "A/5"},
           "verdict": v,
           "local_contacts": v["declared_composition"]["paired_twin"][
               "local_contacts"],
           "density_reported": {"ran": True, "decides": False,
                                "definition": local.REFINED_OMIT_DEFINITION,
                                "per_atom": {"CB": {"original": 1.0,
                                                    "corrected": 0.5}}}}
    got = questions.ca_hand_questions(fx["model"], [row])
    assert got, "the D residue raised no question"
    text = present.render(got[0])
    assert "cycle 4" in text and "ROLLED_BACK" in text, text
    for p in NEW_LOCAL + SHARED[:1]:
        assert f"{' - '.join(sorted(p[:2]))} {p[2]}" in text, (p, text)
    labels = {f["label"]: f["value"] for f in got[0]["facts"]}
    assert labels["clash contacts at the atoms the correction moved, "
                  "corrected model, cycle 4"] == 4, labels
    assert labels["clash contacts at the atoms the correction moved, "
                  "paired twin, cycle 4"] == 1, labels


# ------------------------------------------------- the contact list read

def test_the_contact_list_reads_every_residue_name_molprobity_prints(
        monkeypatch):
    """Rows at the printed widths: a code carrying a digit, a two-letter
    and a one-letter code, an insertion code, an alternate location and a
    two-character chain are read; a row that is not a contact is counted
    unparsed, not dropped."""
    from depverdict.validate import molprobity as mp

    def atom(c, n, i, a, r, name):
        return "%2s%4s%1s%1s%3s %4s" % (c, n, i, a, r, name)
    rows = [atom("C", "61", "", "", "GLN", " NE2") + " "
            + atom("S", "3", "", "", "SO4", " O2 ") + " :0.455",
            atom("A", "12", "", "", "ZN", "ZN  ") + " "
            + atom("B", "5", "A", "B", "VAL", "HG11") + " :0.512",
            atom("AB", "-3", "", "", "LYS", " HZ1") + " "
            + atom("A", "1", "", "", "K", " K  ") + " :0.430",
            "this row is not a contact : x"]
    text = "header\nBad Clashes >= 0.4 Angstrom:\n" + "\n".join(rows) + \
        "\nclashscore = 12.00\n"

    class _CP:
        stdout = text
        stderr = ""
    monkeypatch.setattr(mp, "_run", lambda *a, **k: (_CP(), "a test"))
    got = mp.clash_pairs("m.cif", copy={"label": "a test"})
    assert got["rows_unparsed"] == 1, got
    assert got["n_pairs"] == 3, got
    p = got["pairs"]
    assert p[0]["atoms_at"] == [("C", 61, "NE2"), ("S", 3, "O2")]
    assert p[0]["resnames"] == ["GLN", "SO4"]
    assert p[1]["icodes"] == ["", "A"] and p[1]["altloc"] == ["", "B"]
    assert p[1]["resnames"] == ["ZN", "VAL"]
    assert p[2]["atoms_at"][0] == ("AB", -3, "HZ1")
    assert p[2]["resnames"][1] == "K"
    monkeypatch.setattr(mp, "clash_pairs", lambda model, **kw: got)
    rec = cycle.molprobity_clashes("m.cif")
    assert rec["pairs"][1][:2] == ["A/12 ZN ZN", "B/5A VAL HG11 alt B"], \
        rec["pairs"]


def _stub_pairs():
    """A contact at a two-letter component and one at an insertion code,
    as `clash_pairs` returns them."""
    return {"state": "MEASURED", "n_pairs": 2, "rows_unparsed": 0,
            "molprobity_copy": {"label": "a test"},
            "pairs": [
                {"kind": "clash", "overlap": 0.537,
                 "atoms_at": [("A", 12, "ZN"), ("A", 7, "OD1")],
                 "residues": ["A/ZN12", "A/ASP7"], "resnames": ["ZN", "ASP"],
                 "icodes": ["", ""], "altloc": ["", ""],
                 "parent_stems": ["ZN", "OD1"], "intra_residue": False,
                 "has_hydrogen": False},
                {"kind": "clash", "overlap": 0.44,
                 "atoms_at": [("B", 5, "HG11"), ("B", 9, "O")],
                 "residues": ["B/VAL5A", "B/GLY9"],
                 "resnames": ["VAL", "GLY"], "icodes": ["A", ""],
                 "altloc": ["", ""], "parent_stems": ["G1", "O"],
                 "intra_residue": False, "has_hydrogen": True}]}


def test_the_state_rows_name_a_short_code_and_carry_an_insertion_code(
        monkeypatch):
    from depverdict.orchestrate import state
    from depverdict.validate import molprobity as mp
    monkeypatch.setattr(mp, "clash_pairs", lambda model, **kw: _stub_pairs())
    got = state.local_clash_pairs("m.cif")
    rows = {o["where"]: o for o in got["outliers"]}
    assert rows["A/12"]["resname"] == "ZN", rows
    assert "B/5A" in rows and "B/5" not in rows, sorted(rows)
    assert rows["B/5A"]["resname"] == "VAL"


def test_declash_does_not_assess_a_contact_at_an_insertion_code(
        monkeypatch, tmp_path):
    """The evidence reads a residue by chain and number, which at an
    insertion code is the residue without the code: that contact is not
    assessed, and the other is."""
    from depverdict.geometry import declash
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    ch = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "GLY", gemmi.SeqId(1, " ")
    a = gemmi.Atom()
    a.name, a.element, a.pos = "CA", gemmi.Element("C"), gemmi.Position(
        1, 2, 3)
    r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    model = tmp_path / "m.cif"
    st.make_mmcif_document().write_file(str(model))
    seen = []
    monkeypatch.setattr(declash._mp, "clash_pairs",
                        lambda model, **kw: _stub_pairs())
    monkeypatch.setattr(declash, "_as_maps", lambda maps, st: None)
    monkeypatch.setattr(declash, "decide_flag", lambda flag, *a, **k: (
        seen.append(flag["atoms_at"]) or {"state": "unsupported",
                                          "reason": "a test"}))
    got = declash.plan(str(model), "maps.mtz", mean_b=30.0)
    assert len(seen) == 1 and seen[0][0][0] == "A", seen
    icode = [c for c in got["contacts"] if "B/VAL5A" in c["residues"]]
    assert icode and icode[0]["state"] == "not_assessed", got["contacts"]
    assert "insertion code" in icode[0]["reason"], icode[0]


# --------------------------------------- the names MolProbity prints

def _molprobity_or_skip():
    from depverdict.validate import molprobity
    try:
        return molprobity.select()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: MolProbity ({exc})")


def _plant(src, dest, atoms):
    """`src` with each `(chain, code, element, position)` added as a
    one-atom residue, written to `dest`."""
    st = gemmi.read_structure(str(src))
    for chain, code, el, pos in atoms:
        ch = gemmi.Chain(chain)
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = code, gemmi.SeqId(1, " "), "H"
        a = gemmi.Atom()
        a.name, a.element = code, gemmi.Element(el)
        a.pos, a.occ, a.b_iso = gemmi.Position(*pos), 1.0, 30.0
        r.add_atom(a)
        ch.add_residue(r)
        st[0].add_chain(ch)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(dest))
    return dest


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _maps(fx, where):
    from depverdict import maps_from_model
    return maps_from_model.compute(fx["model"], fx["sf"],
                                   str(pathlib.Path(where) / "maps.mtz")
                                   )["output"]


def test_the_count_sees_a_planted_contact_at_a_moved_atom_and_hydrogen(
        tmp_path):
    """The C-alpha correction's record names the atoms it moved; MolProbity
    run on the corrected model with a chloride planted against the riding
    hydrogen of CB and a bromide against CG1 lists contacts at both, and
    the count over the record's names sees them. Every atom of the residue
    outside the main chain that MolProbity names is a name the record
    carries, so no contact there is lost to a naming difference."""
    from depverdict.geometry import ca_hand, library
    try:
        library.chosen()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    copy_ = _molprobity_or_skip()
    try:
        fx = _builder().residue(tmp_path / "fx", "VAL", 5, turn_deg=120.0)
        fx["maps"] = _maps(fx, tmp_path / "fx")
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: the fixture could not be built "
                    f"here ({type(exc).__name__}: {exc})")
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5, refine=False)
    moved = rec["moved_atoms"]
    assert {"CB", "CG1", "CG2", "HA", "HB"} <= set(moved["atoms"]), moved
    assert not set(moved["atoms"]) & ca_hand.MAIN_CHAIN, moved
    st = gemmi.read_structure(rec["output"])
    res = next(r for r in st[0]["A"] if r.seqid.num == 5)
    p = {a.name: np.array(a.pos.tolist()) for a in res}
    out = -sum((p[n] - p["CB"]) / np.linalg.norm(p[n] - p["CB"])
               for n in ("CA", "CG1", "CG2"))
    out /= np.linalg.norm(out)
    cg = (p["CG1"] - p["CB"]) / np.linalg.norm(p["CG1"] - p["CB"])
    planted = _plant(rec["output"], tmp_path / "planted.cif", [
        ("Y", "CL", "Cl", tuple(p["CB"] + 2.9 * out)),
        ("Z", "BR", "Br", tuple(p["CG1"] + 2.2 * cg))])
    both = {}
    for name, model in (("corrected", rec["output"]), ("planted", planted)):
        both[name] = {"secondary_detail": {
            "molprobity_clashes": cycle.molprobity_clashes(str(model),
                                                           copy=copy_)}}
    lc = cycle.local_contacts(both["planted"], both["corrected"], moved)
    assert lc["counted"] is True, lc
    added = [p_["atoms"] for p_ in lc["added"]]
    assert any("Y/1 CL CL" in a and "A/5 VAL HB" in a for a in added), \
        (added, both["planted"])
    assert any("Z/1 BR BR" in a and any(
        x.startswith(("A/5 VAL CG1", "A/5 VAL HG1")) for x in a)
        for a in added), added
    named = set()
    for m_ in both.values():
        for pair in m_["secondary_detail"]["molprobity_clashes"]["pairs"]:
            for atom in pair[:2]:
                k = cycle._contact_atom_key(atom)
                if k and k[:3] == ("A", 5, "") and \
                        k[3] not in ca_hand.MAIN_CHAIN:
                    named.add(k[3])
    assert named and named <= set(moved["atoms"]), (named, moved)


def test_the_ligand_rebuild_names_the_hydrogens_molprobity_places(tmp_path):
    """The rebuild's record names its moved atoms with the hydrogens the
    component's definition bonds to them. MolProbity run on the rebuilt
    model with a chloride planted against a moved atom lists a contact the
    count sees, and every hydrogen of the component MolProbity names is a
    name the definition carries."""
    from depverdict.geometry import library
    from depverdict.ligand import ccd, hand
    pytest.importorskip("rdkit", reason="NOT RUN, not a pass: RDKit")
    try:
        library.chosen()
        if "AIX" not in ccd.shared():
            pytest.skip("NOT RUN, not a pass: the dictionary has no AIX")
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no library or dictionary "
                    f"({exc})")
    copy_ = _molprobity_or_skip()
    try:
        fx = _builder().ligand(tmp_path / "fx", invert=("C4",),
                               reflect=None)
        fx["maps"] = _maps(fx, tmp_path / "fx")
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: the fixture could not be built "
                    f"here ({type(exc).__name__}: {exc})")
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    moved = rec["moved_atoms"]
    mol, names, _s, _i = hand._component_molecule("AIX")
    hydrogens = {n for n in names
                 if mol.GetAtomWithIdx(names.index(n)).GetAtomicNum() == 1}
    assert set(moved["atoms"]) & hydrogens, moved
    st = gemmi.read_structure(rec["output"])
    lig = next(r for r in st[0]["B"] if r.seqid.num == 1)
    pos = {a.name: np.array(a.pos.tolist()) for a in lig}
    centre = np.mean(list(pos.values()), axis=0)
    heavy = [n for n in moved["atoms"] if n in pos]
    far = max(heavy, key=lambda n: np.linalg.norm(pos[n] - centre))
    d = (pos[far] - centre) / np.linalg.norm(pos[far] - centre)
    planted = _plant(rec["output"], tmp_path / "planted.cif",
                     [("Y", "CL", "Cl", tuple(pos[far] + 2.2 * d))])
    both = {}
    for name, model in (("rebuilt", rec["output"]), ("planted", planted)):
        both[name] = {"secondary_detail": {
            "molprobity_clashes": cycle.molprobity_clashes(str(model),
                                                           copy=copy_)}}
    lc = cycle.local_contacts(both["planted"], both["rebuilt"], moved)
    assert lc["counted"] is True, lc
    assert any("Y/1 CL CL" in p_["atoms"] for p_ in lc["added"]), \
        (lc["added"], far)
    printed_h = set()
    for m_ in both.values():
        for pair in m_["secondary_detail"]["molprobity_clashes"]["pairs"]:
            for atom in pair[:2]:
                k = cycle._contact_atom_key(atom)
                if k and k[:2] == ("B", 1) and k[3][:1] in ("H", "D"):
                    printed_h.add(k[3])
    assert printed_h <= hydrogens, (printed_h - hydrogens)
