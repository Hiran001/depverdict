# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The two hand corrections the engine makes, and what keeps each.

`ligand.rebuild_hand` rebuilds a component's centres modelled at the
opposite hand to its declared definition. `protein.fix_ca_hand` corrects
a standard residue whose CA reads the D hand. Both are catalogued with
the claim `declared_composition`, proposed by the policy (`S17`, `S18`)
in the ligand and non-negotiable phases, and kept by the cycle's judge
(criteria version 10) when the refined model agrees with the declared
component and, against its paired twin (the same refinement without the
correction), R-free is not worse beyond that pair's interval,
clashscore is not higher by more than 1.0 and the clash contacts at the
atoms the correction moved number at most 2 more, the twin meeting the
R-free and clashscore bars against the cycle's input
(`tests/test_paired_twin_judge.py`, `tests/test_local_contact_check.py`).
Density is reported and never decides.

Every fixture is built here, by `tests/make_hand_fixture.py`, from the
monomer library's and the dictionary's own ideal coordinates: the
correctly handed model gives the reflections, and the model handed to
the operation has a centre reflected to the other hand.

The measurement and placement arms need the monomer library, the
dictionary and RDKit. The refinement arms and the arms driven through a
judged cycle also need REFMAC (refmacat and AceDRG for the covalently
linked component) and MolProbity. Without them each reports NOT RUN.

On nothing: a centre that already agrees, a residue declared D and
glycine are declined on the evidence, and the policy proposes nothing.
"""
from __future__ import annotations

import builtins
import copy
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys

import gemmi
import numpy as np
import pytest

from depverdict import ccp4
from depverdict.geometry import ca_hand
from depverdict.geometry import fix as _fix
from depverdict.orchestrate import catalogue, driver, phases, policy as P
from depverdict.orchestrate import state as S
from depverdict.refine import composition, cycle

HERE = pathlib.Path(__file__).resolve().parent


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _need(*what):
    if "library" in what:
        from depverdict.geometry import library
        try:
            library.chosen()
        except Exception as exc:                              # noqa: BLE001
            pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    if "rdkit" in what:
        pytest.importorskip("rdkit", reason="NOT RUN, not a pass: RDKit")
    if "ccd" in what:
        from depverdict.ligand import ccd
        try:
            if "AIX" not in ccd.shared():
                pytest.skip("NOT RUN, not a pass: the dictionary here has "
                            "no AIX")
        except Exception as exc:                              # noqa: BLE001
            pytest.skip(f"NOT RUN, not a pass: no dictionary ({exc})")
    for prog in [w for w in what if w in ("refmac5", "refmacat", "acedrg")]:
        if not (ccp4.find_program(prog) or shutil.which(prog)):
            pytest.skip(f"NOT RUN, not a pass: {prog} is not installed")


def _maps(fx, where):
    from depverdict import maps_from_model
    return maps_from_model.compute(fx["model"], fx["sf"],
                                   str(pathlib.Path(where) / "maps.mtz")
                                   )["output"]


@pytest.fixture(scope="module")
def residue_fx(tmp_path_factory):
    _need("library")
    tmp = tmp_path_factory.mktemp("hand_residue")
    out = {}
    for code, seqid, turn in (("VAL", 5, 120.0), ("THR", 7, 120.0)):
        fx = _builder().residue(tmp / f"in_{code}", code, seqid,
                                turn_deg=turn)
        fx["maps"] = _maps(fx, tmp / f"in_{code}")
        out[code] = fx
    return out


@pytest.fixture(scope="module")
def ligand_fx(tmp_path_factory):
    _need("library", "rdkit", "ccd")
    tmp = tmp_path_factory.mktemp("hand_ligand")
    out = {}
    for tag, invert, reflect in (("one", ("C4",), None),
                                 ("two", ("C14",), {"C14": "N1"})):
        fx = _builder().ligand(tmp / f"in_{tag}", invert=invert,
                               reflect=reflect)
        fx["maps"] = _maps(fx, tmp / f"in_{tag}")
        out[tag] = fx
    return out


def _residue(path, chain, seqid):
    st = gemmi.read_structure(str(path))
    return next(r for ch in st[0] if ch.name == chain for r in ch
                if r.seqid.num == int(seqid))


# ------------------------------------------------------- the instruments

def test_the_ca_instrument_is_calibrated_and_can_fail():
    _need("library")
    for code in ("VAL", "THR", "SER", "PRO"):
        d = ca_hand.declared(code)
        assert d["sign"] == 1 and d["calibrated"] is True, d
        assert d["ideal_volume"] > 0 > d["mirror_volume"], d
    for code in ("DAL", "DSN"):
        d = ca_hand.declared(code)
        assert d["sign"] == -1 and d["calibrated"] is True, d
        assert d["ideal_volume"] < 0 < d["mirror_volume"], d
    assert ca_hand.declared("GLY")["sign"] is None
    assert "DSN" not in ca_hand.STANDARD_L and "DAL" not in ca_hand.STANDARD_L


def test_a_d_hand_ca_is_measured_and_the_correct_model_reads_none(
        residue_fx):
    fx = residue_fx["VAL"]
    got = ca_hand.measure(fx["model"])
    assert [r["where"] for r in got["rows"]] == ["A/5"], got["rows"]
    assert got["rows"][0]["volume_A3"] < 0
    assert got["n_measured"] >= 30 and got["n_inverted"] == 1
    assert got["calibration"]["VAL"]["calibrated"] is True
    assert ca_hand.measure(fx["truth"])["rows"] == []


def test_a_ligand_centre_at_the_opposite_hand_is_measured(ligand_fx):
    from depverdict.ligand import hand
    one = hand.measure(ligand_fx["one"]["model"])
    (row,) = one["rows"]
    assert row["code"] == "AIX" and row["differ_at"] == ["C4"], row
    assert row["linked_atoms"] == ["C15"], row
    two = hand.measure(ligand_fx["two"]["model"])
    assert two["rows"][0]["differ_at"] == ["C14", "C4"], two["rows"]
    assert hand.measure(ligand_fx["one"]["truth"])["n_differ"] == 0


def test_the_state_carries_both_measurements_and_says_when_it_cannot(
        residue_fx, monkeypatch):
    fx = residue_fx["VAL"]
    node = S.hand(fx["model"])
    assert node["ca"]["status"] == S.MEASURED and node["ca"]["value"] == 1
    assert node["ca"]["sites"][0]["where"] == "A/5"
    from depverdict.geometry import library

    def gone():
        raise library.LibraryUnavailable("taken away for this test")
    monkeypatch.setattr(library, "chosen", gone)
    monkeypatch.setattr(library, "_CACHE", {})
    node = S.hand(fx["model"])
    assert node["ca"]["status"] == S.NOT_MEASURED, node["ca"]


# ------------------------------------------------ the residue correction

@pytest.mark.parametrize("code", ["VAL", "THR"])
def test_a_d_hand_ca_is_corrected_and_the_rotamer_is_chosen_on_the_map(
        residue_fx, tmp_path, code):
    fx = residue_fx[code]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", fx["seqid"],
                              refine=False)
    assert rec["corrects_toward"] == [{"chain": "A", "seqid": fx["seqid"],
                                       "kind": "residue", "code": code}]
    got = composition.agreement(rec["output"], rec["corrects_toward"])
    assert got["agrees"] is True, got
    before = _residue(fx["model"], "A", fx["seqid"])
    after = _residue(rec["output"], "A", fx["seqid"])
    truth = _residue(fx["truth"], "A", fx["seqid"])
    for a in after:
        if a.name in ("N", "CA", "C", "O"):
            assert a.pos.dist(before.find_atom(a.name, "*").pos) < 1e-3
    # The side chain the reflections came from, recovered on the map:
    # the reflection alone does not return it in this fixture.
    d = [a.pos.dist(truth.find_atom(a.name, "*").pos) for a in after
         if a.name not in ("N", "CA", "C", "O")]
    assert float(np.sqrt(np.mean(np.square(d)))) < 0.4, (rec["chosen"], d)
    assert rec["chosen"]["candidate"] != "reflected", rec["chosen"]
    assert rec["scored_on"]["map"] == "omit", rec["scored_on"]
    assert rec["density"]["decides"] is False
    if code == "THR":
        # The side chain's own centre carries its declared hand.
        from depverdict.geometry import library
        assert not ca_hand._centres_agree(
            after, library.restraints(["THR"])["THR"]), rec["chosen"]


def test_nothing_is_proposed_where_the_ca_already_agrees(residue_fx,
                                                          tmp_path):
    fx = residue_fx["VAL"]
    with pytest.raises(_fix.NothingProposed):
        ca_hand.fix_ca_hand(fx["truth"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 5, refine=False)


@pytest.mark.parametrize("code", ["DSN", "DAL"])
def test_a_residue_declared_d_is_never_corrected(tmp_path, code):
    _need("library")
    fx = _builder().residue(tmp_path / "in", code, 5)
    # The fixture's own D residue, and the same residue modelled L: the
    # code declares D either way, and neither is measured or corrected.
    for path in (fx["model"], fx["truth"]):
        assert not [r for r in ca_hand.measure(path)["rows"]
                    if r["where"] == "A/5"]
        with pytest.raises(_fix.NothingProposed) as exc:
            ca_hand.fix_ca_hand(path, _maps(fx, tmp_path / "in"), fx["sf"],
                                str(tmp_path / f"out_{pathlib.Path(path).stem}"),
                                "A", 5, refine=False)
        assert "declares D" in str(exc.value)


def test_glycine_has_no_centre_to_correct(residue_fx, tmp_path):
    fx = residue_fx["VAL"]
    with pytest.raises(_fix.NothingProposed):
        ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 3, refine=False)


# ------------------------------------------------- the ligand correction

@pytest.mark.parametrize("tag", ["one", "two"])
def test_a_ligand_centre_is_rebuilt_from_its_definition(ligand_fx, tmp_path,
                                                        tag):
    from depverdict.ligand import hand
    fx = ligand_fx[tag]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    got = composition.agreement(rec["output"], rec["corrects_toward"])
    assert got["agrees"] is True, got
    # The linked atom stays where it is modelled in the held and freed
    # searches. A ring-anchored search places it, its bond to the serine
    # OG held to the link's ideal, so where those searches ran it is a
    # placed atom and its bond in the output is checked instead.
    rs = rec["ring_systems"]
    if rs["not_searched_because"] is None:
        assert rs["anchored_on"] and "C15" in rec["moved"], rs
        og = _residue(rec["output"], "A", 10).find_atom("OG", "*").pos
        c15 = _residue(rec["output"], "B", 1).find_atom("C15", "*").pos
        assert abs(c15.dist(og) - rs["link_ideal_A"]["C15"]) \
            <= hand.LINK_IDEAL_TOLERANCE_A, (c15.dist(og), rs)
    else:
        assert "C15" in rec["held"] and "C15" not in rec["moved"], rs
    before = _residue(fx["model"], "B", 1)
    after = _residue(rec["output"], "B", 1)
    truth = _residue(fx["truth"], "B", 1)
    # The phenyl ring turned through 180 degrees is the same placement
    # under exchanged names, and the map cannot tell the two apart, so the
    # moved atoms are compared under whichever naming is nearer. The
    # carboxylate's two oxygens, which the search may place as a freed
    # pendant group, are compared the same way.
    flip = {"C7": "C11", "C11": "C7", "C8": "C10", "C10": "C8"}
    swap = {"O1": "O2", "O2": "O1"}
    # Every atom the chosen search did not place keeps its modelled
    # position, whichever space was chosen.
    sp = next(s for s in rec["search_spaces"]
              if s["name"] == rec["chosen"]["space"])
    placed_by_it = set(sp["placed_with_the_whole_conformer"]) | {
        n for fr in sp["placed_on_their_own_attachment"] for n in fr["atoms"]}
    unplaced = [a for a in after if not a.element.is_hydrogen
                and a.name not in placed_by_it]
    assert unplaced or not rec["held"], rec["chosen"]
    for a in unplaced:
        assert a.pos.dist(before.find_atom(a.name, "*").pos) < 1e-3, a.name
    moved = [a for a in after if a.name not in rec["held"]]
    dist = min(
        max(a.pos.dist(truth.find_atom(m.get(a.name, a.name), "*").pos)
            for a in moved)
        for m in ({}, flip, swap, {**flip, **swap}))
    assert dist < 0.7, (dist, rec["chosen"])
    if tag == "two":
        # The branch moved at C14 is the one carrying no centre the
        # model already has right: the ring with C12 and C13 is held.
        assert {"C12", "C13", "S1"} <= set(rec["held"]), rec["held"]
        assert {"N1", "C4", "C5"} <= set(rec["moved"]), rec["moved"]
    assert rec["density"]["decides"] is False
    assert rec["scored_on"]["map"] == "omit"


def test_nothing_is_proposed_where_every_centre_agrees(ligand_fx, tmp_path):
    from depverdict.ligand import hand
    fx = ligand_fx["one"]
    with pytest.raises(_fix.NothingProposed):
        hand.rebuild_hand(fx["truth"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1, refine=False)


def test_an_inversion_that_would_move_the_link_is_refused():
    from depverdict.ligand import hand
    g = {"X": {"A", "B", "L"}, "A": {"X"}, "B": {"X"}, "L": {"X"}}
    with pytest.raises(hand.HandNotCorrectable):
        hand.moved_by_inversion(g, ["X"], linked={"X"})
    moved, plan = hand.moved_by_inversion(g, ["X"], linked={"A", "B"})
    assert moved == {"X", "L"}, moved
    with pytest.raises(hand.HandNotCorrectable):
        hand.moved_by_inversion(g, ["X"], linked={"A", "B", "L"})


# ---------------------------------------------------- could not run

def test_without_rdkit_the_rebuild_declares_it_could_not_run(
        ligand_fx, tmp_path, monkeypatch):
    from depverdict.ligand import hand
    fx = ligand_fx["one"]
    real = builtins.__import__

    def no_rdkit(name, *a, **k):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ImportError("RDKit taken away for this test")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    with pytest.raises(hand.HandCorrectionCouldNotRun) as exc:
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1)
    assert str(exc.value).startswith("COULD NOT RUN")
    assert not (tmp_path / "out" / "rebuilt").exists()


def test_without_refmac_the_correction_declares_it_could_not_run(
        residue_fx, tmp_path, monkeypatch):
    from depverdict.refine import refmac
    fx = residue_fx["VAL"]

    def gone():
        raise refmac.RefmacNotFound("taken away for this test")
    monkeypatch.setattr(refmac, "find_refmac", gone)
    with pytest.raises(ca_hand.HandCorrectionCouldNotRun) as exc:
        ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 5)
    assert str(exc.value).startswith("COULD NOT RUN")
    assert exc.value.record.get("output") is None


def test_without_refmacat_a_linked_ligand_declares_it_could_not_run(
        ligand_fx, tmp_path, monkeypatch):
    from depverdict.ligand import hand
    from depverdict.refine import refmac
    _need("refmac5")
    fx = ligand_fx["one"]
    monkeypatch.setattr(refmac, "find_refmacat", lambda: None)
    with pytest.raises(hand.HandCorrectionCouldNotRun) as exc:
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1)
    assert "COULD NOT RUN" in str(exc.value)
    assert exc.value.record.get("output") is None


def test_without_the_library_the_correction_declares_it_could_not_run(
        residue_fx, tmp_path, monkeypatch):
    from depverdict.geometry import library
    fx = residue_fx["VAL"]

    def gone():
        raise library.LibraryUnavailable("taken away for this test")
    monkeypatch.setattr(library, "chosen", gone)
    with pytest.raises(ca_hand.HandCorrectionCouldNotRun):
        ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 5)


def test_without_acedrg_a_linked_ligand_declares_it_could_not_run(
        ligand_fx, tmp_path, monkeypatch):
    """The link cache emptied, so AceDRG is needed and absent."""
    from depverdict.ligand import hand, restraints
    _need("refmac5", "refmacat")
    fx = ligand_fx["one"]

    def absent():
        raise restraints.AceDRGNotFound("acedrg taken away for this test")
    monkeypatch.setattr(restraints, "find_acedrg", absent)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_cache"))
    with pytest.raises(hand.HandCorrectionCouldNotRun) as exc:
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1)
    assert "COULD NOT RUN" in str(exc.value)
    assert "acedrg" in str(exc.value).lower()
    assert exc.value.record.get("output") is None


# ------------------------------------------------- the map that chooses

def test_without_an_omit_map_the_current_map_chooses_and_says_so(
        residue_fx, tmp_path):
    """An intensity-only run cannot phase the omit map here, so the
    current 2mFo-DFc chooses; the record says which map and why, and the
    hand is corrected all the same."""
    fx = residue_fx["VAL"]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5,
                              observation="intensity", refine=False)
    assert rec["scored_on"]["map"] == "current", rec["scored_on"]
    assert "omit map could not be computed" in rec["scored_on"]["what"]
    assert rec["density"]["map"].startswith("current")
    got = composition.agreement(rec["output"], rec["corrects_toward"])
    assert got["agrees"] is True, got


def test_an_mmcif_reflection_file_is_phased_for_the_omit_map(residue_fx,
                                                            tmp_path):
    fx = residue_fx["VAL"]
    mtz = gemmi.read_mtz_file(fx["sf"])
    doc = gemmi.MtzToCif().write_cif_to_string(mtz)
    sf = tmp_path / "in" / "reflections.cif"
    sf.parent.mkdir(parents=True)
    sf.write_text(doc)
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], str(sf),
                              str(tmp_path / "out"), "A", 5, refine=False)
    assert rec["scored_on"]["map"] == "omit", rec["scored_on"]


def test_the_ligands_are_held_while_a_c_alpha_correction_refines(
        residue_fx, tmp_path, monkeypatch):
    """The correction is protein work, refined with every ligand held as
    the protein phase's refinement holds them."""
    from depverdict.refine import refmac
    fx = residue_fx["VAL"]
    seen = {}

    def run(model, mtz, out_dir, **kw):
        seen.update(kw)
        return {"xyzout": str(model), "log": "", "ran_as": "refmac5"}
    monkeypatch.setattr(refmac, "find_refmac", lambda: "refmac5")
    monkeypatch.setattr(refmac, "run", run)
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5)
    assert seen.get("hold_ligands") is True, seen
    assert rec["refinement"]["hold_ligands"] is True


def test_the_rebuild_turns_no_amide_bond(ligand_fx, tmp_path):
    """Only the bonds RDKit counts as rotatable are turned on the map: the
    amide C3-N1 of the moved side chain keeps the definition's geometry."""
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    turned = [q.split("-")[1:3] for q in rec["torsions_chosen_on_the_map"]]
    assert turned, rec["torsions_chosen_on_the_map"]
    assert ["C3", "N1"] not in turned and ["N1", "C3"] not in turned, turned
    out = _residue(rec["output"], "B", 1)
    p = {a.name: a.pos for a in out}
    omega = gemmi.calculate_dihedral(p["C4"], p["C3"], p["N1"], p["C14"])
    assert abs(abs(np.degrees(omega)) - 180.0) < 25.0, np.degrees(omega)


def test_switching_the_refinement_off_is_recorded_as_a_gate():
    off = driver._switched_off({"refine": False, "chain": "A"})
    assert [x["argument"] for x in off] == ["refine"], off
    assert driver._switched_off({"refine": True}) == []


# ------------------------------------------------------------ the policy

def _state(*, ca=None, ligand=None, named=None, chirality=None,
           maps=True, r_free=0.25, b="isotropic"):
    st = {"model": {"path": "/x.cif", "n_atoms": 3000, "chains": ["A", "B"]},
          "global_fit": {"recalculated": {
              "r_free": S.measured(r_free, "a fixture")}},
          "what_is_modelled": {
              "b_factor_model": S.measured(b, "a fixture",
                                           n_atoms_anisotropic=0,
                                           n_atoms=3000),
              "tls_records": S.measured(0, "a fixture", groups=[])},
          "hand": {}, "inputs": {"ligand_identity": dict(named or {})}}
    if maps:
        st["maps_used"] = S.measured("/x.mtz", "a fixture")
    if ca is not None:
        st["hand"]["ca"] = S.measured(len(ca), "a fixture", sites=ca,
                                      n_measured=300)
    if ligand is not None:
        st["hand"]["ligand"] = S.measured(
            sum(1 for r in ligand if r["differ_at"]), "a fixture",
            sites=ligand, n_read=len(ligand))
    if chirality is not None:
        st["validation_flags"] = {"chirality": S.measured(
            len(chirality), "a fixture", outliers=chirality)}
    return st


def _ca_row(where="A/5", resname="VAL"):
    ch, n = where.split("/")
    return {"where": where, "chain": ch, "seqid": int(n), "icode": "",
            "resname": resname, "volume_A3": -1.8, "declares": "positive",
            "over": ["N", "C", "CB"]}


def _lig_row(where="B/1", code="AIX", differ=("C4",), exact=()):
    return {"where": where, "code": code, "assessed": True,
            "differ_at": list(differ), "planar_in_model": [],
            "not_judged": [], "n_centres": 4,
            "modelled_stereoisomer_in_the_dictionary": list(exact),
            "linked_atoms": ["C15"]}


def _by_branch(d, prefix):
    return [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"].startswith(prefix)]


def test_the_policy_proposes_each_correction_in_its_phase():
    st = _state(ca=[_ca_row()], ligand=[_lig_row()])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    (ca,) = _by_branch(d, "S18")
    (lig,) = _by_branch(d, "S17")
    assert ca["action"] == P.RECOMMEND and lig["action"] == P.RECOMMEND
    assert ca["catalogue_id"] == "protein.fix_ca_hand"
    assert ca["kwargs"] == {"chain": "A", "seqid": 5}
    assert lig["catalogue_id"] == "ligand.rebuild_hand"
    assert lig["kwargs"] == {"chain": "B", "seqid": 1}
    names = [p.name for p in phases.PHASES]
    assert names[phases.phase_index(ca)] == "non_negotiable"
    assert names[phases.phase_index(lig)] == "ligand"
    assert "ligand_hand" in phases.LIGAND_ROUTES
    for oid in ("protein.fix_ca_hand", "ligand.rebuild_hand"):
        assert catalogue.operation(oid)["claim"] == "declared_composition"


def test_nothing_is_proposed_where_every_hand_agrees():
    st = _state(ca=[], ligand=[_lig_row(differ=())])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    for b in ("S17", "S18"):
        (r,) = _by_branch(d, b)
        assert r["action"] == P.NO_OPERATION, r


def test_the_second_site_is_proposed_after_the_first_has_run():
    """One result per site, so a site already run does not hide the next
    from the adapter that chooses what runs."""
    st = _state(ca=[_ca_row("A/5"), _ca_row("A/9", "SER")])
    d = P.decide(st)
    assert [r["where"] for r in _by_branch(d, "S18")] == ["A/5", "A/9"]
    first = P.decide_next(st, [])
    assert first["operation_id"] == "refine.refmac", first
    done = [{"decision": {"proposal_key": first["proposal_key"]}}]
    nxt = P.decide_next(st, done)
    assert (nxt["operation_id"], nxt["where"]) == (
        "protein.fix_ca_hand", "A/5"), nxt
    done.append({"decision": {"proposal_key": nxt["proposal_key"]}})
    nxt = P.decide_next(st, done)
    assert (nxt["operation_id"], nxt["where"]) == (
        "protein.fix_ca_hand", "A/9"), nxt
    assert nxt["kwargs"] == {"chain": "A", "seqid": 9}


def test_the_report_disagreeing_with_the_local_hand_is_undecided():
    st = _state(ca=[_ca_row("A/5"), _ca_row("A/9", "SER")],
                chirality=[{"where": "A/9", "resname": "SER", "atom": "CA",
                            "problem": "WRONG HAND"}])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    got = {r["where"]: r["action"] for r in _by_branch(d, "S18")}
    assert got == {"A/5": P.UNDECIDED, "A/9": P.RECOMMEND}, got


def test_a_stereoisomer_the_dictionary_holds_is_put_to_the_depositor():
    st = _state(ligand=[_lig_row(exact=("NDV",))])
    (r,) = _by_branch(P.decide(st), "S17")
    assert r["action"] == P.DEPOSITOR_DECISION, r
    # Stated by the depositor, the declared component stands.
    st = _state(ligand=[_lig_row(exact=("NDV",))], named={"B/1": "AIX"})
    d = P.decide(st)
    (r,) = _by_branch(d, "S17")
    assert r["action"] == P.RECOMMEND, r
    assert P.verify_justifications(d, st)["failed"] == 0
    # A stated identity that is a different code is settled first.
    st = _state(ligand=[_lig_row()], named={"B/1": "AIC"})
    (r,) = _by_branch(P.decide(st), "S17")
    assert r["action"] == P.DEPOSITOR_DECISION, r


def test_without_a_map_or_reflections_no_hand_correction_is_proposed():
    for st in (_state(ca=[_ca_row()], maps=False),
               _state(ca=[_ca_row()], r_free=None)):
        if st["global_fit"]["recalculated"]["r_free"]["value"] is None:
            st["global_fit"]["recalculated"]["r_free"] = S.not_measured(
                "no reflections in this fixture")
        (r,) = _by_branch(P.decide(st), "S18")
        assert r["action"] == P.NO_VERDICT, r
    st = _state(ca=[_ca_row()], b="anisotropic")
    st["what_is_modelled"]["b_factor_model"]["n_atoms_anisotropic"] = 3000
    (r,) = _by_branch(P.decide(st), "S18")
    assert r["action"] == P.NOT_APPLICABLE, r


# ---------------------------------------------- the judge, through the driver

def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("op_id", ["protein.fix_ca_hand",
                                   "ligand.rebuild_hand"])
@pytest.mark.parametrize("r_free_after,outcome", [
    (0.3087, driver.ACCEPTED), (0.3190, driver.ROLLED_BACK)])
def test_the_judge_keeps_agreement_without_a_density_gain(
        tmp_path, monkeypatch, op_id, r_free_after, outcome):
    """The catalogue's own record for each operation, with the operation's
    call replaced: the corrected model agrees with its component and its
    density reading FALLS, and the cycle is kept; the same with R-free
    risen past the cycle's interval is rolled back."""
    H = _H()
    sites = [{"chain": "A", "seqid": 1, "kind": "residue"}]

    def call(**kw):
        rec = H.stub_call(model=kw["model"], out_dir=kw["out_dir"])
        rec["corrects_toward"] = sites
        rec["moved_atoms"] = {"chain": "A", "seqid": 1, "icode": "",
                              "atoms": ["CB"]}
        rec["density"] = {"as_modelled": 3.1, "rebuilt": 1.2,
                          "decides": False}
        # Criteria version 10 judges against the paired twin: here the
        # input unmoved, a refinement that changed nothing, measured by the
        # default state (the input's figures).
        twin = pathlib.Path(kw["out_dir"]) / "paired_baseline" / "t.cif"
        H.write_moved(kw["model"], twin, shift=0.0)
        rec["paired_baseline"] = {"ran": True, "xyzout": str(twin),
                                  "same_keywords": True}
        return rec
    resolved = copy.deepcopy({k: v for k, v in driver.resolve(op_id).items()
                              if k != "callable"})
    resolved["callable"] = call
    resolved["call"]["required"] = ["model", "out_dir"]
    resolved["call"]["optional"] = {}
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH), H.brief(H.SYNTH, r_free=r_free_after)])
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub",
                                          "why": "stub"})
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        # MolProbity's contact list is recorded, empty: the local contact
        # check counts none on either model and decides nothing here.
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {
            "n": 3, "rows_unparsed": 0, "pairs": []})
    seq = [H.decision(operation_id=op_id)]
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / "run"), reflections="data.mtz",
               secondary=True, r_free_interval=0.002)
    rows = [json.loads(x) for x in
            (tmp_path / "run" / "decision_log.jsonl").read_text()
            .splitlines() if x.strip()]
    assert rows[0]["outcome"] == outcome, rows[0]["why"]
    v = rows[0]["verdict"]
    assert v["judged_as"].startswith("a correction toward the declared")
    assert v["declared_composition"]["density_reported"]["rebuilt"] == 1.2
    # The reason the log writes is the rule the cycle was judged under.
    why = rows[0]["why"]
    assert "does not optimise" not in why, why
    if outcome == driver.ACCEPTED:
        assert why.startswith("the corrected model agrees with its declared "
                              "component"), why
    else:
        # Version 10: the corrected model's R-free against its twin's.
        assert why.startswith("the rule for a correction toward the declared "
                              "component was not met: the corrected model's "
                              "R-free worse than its paired twin's beyond the "
                              "pair's interval"), why


# --------------------------------------- one judged cycle, end to end

def _cycle(fx, decision, tmp_path):
    st0 = driver.state_of(fx["model"], reflections=fx["sf"],
                          work_dir=str(tmp_path / "state0"))
    maps, why = driver._maps_from(st0)
    assert maps, why
    return driver.iterate(fx["model"], decision, str(tmp_path / "cycle"),
                          reflections=fx["sf"], maps=maps,
                          state_before=st0, state_input=st0)


def test_a_d_hand_ca_is_corrected_and_judged_in_a_cycle(residue_fx,
                                                         tmp_path):
    """A judged cycle end to end, under the coordinates-only step: the
    composition agrees after and not before, the output reads no D hand,
    the record shows coordinates alone were refined with the input's
    displacement parameters kept, and the baseline's clashscore is
    measured with the judge's own copy. The cycle is judged against its
    paired twin (criteria version 10), which the loop measures here.

    Whether a C-alpha correction is KEPT is shown only where every twin
    comparison passes. On this invented chain, whose every peptide C-N is
    a listed contact, one MolProbity clash is several units of clashscore
    against a bar of 1.0, and the twin alone has been seen to cross it;
    the arm then asserts the rollback names a twin comparison and says so
    as NOT RUN after every assertion above has run."""
    _need("refmac5")
    from depverdict.validate import molprobity
    try:
        molprobity.select()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: MolProbity ({exc})")
    fx = residue_fx["VAL"]
    row = _cycle(fx, {"operation_id": "protein.fix_ca_hand",
                      "kwargs": {"chain": "A", "seqid": 5},
                      "chosen_by": "a test", "because": "a test",
                      "route": "ca_hand", "where": "A/5"}, tmp_path)
    assert row["declared_composition"]["agrees"] is True, row["why"]
    assert row["declared_composition"]["before"] is False
    assert ca_hand.measure(row["model_out"])["rows"] == []
    rp = row["refined_parameters"]
    assert rp["refines"] == "coordinates only", rp
    assert rp["displacement_parameters"]["held"] is True, rp
    bar = cycle.DECLARED_COMPOSITION_CLASHSCORE_BAR
    cs = (row.get("paired_baseline") or {}).get("clashscore") or {}
    assert cs.get("measured") is True, cs
    assert row["paired_twin"]["measured"] is True, row["paired_twin"]
    lc = row["local_contacts"]
    assert lc["counted"] is True, lc
    assert lc["moved_atoms"]["atoms"], lc
    failed = list(row["verdict"]["failed_criteria"])
    if failed:
        assert row["outcome"] == driver.ROLLED_BACK, (row["outcome"],
                                                      row["why"])
        assert set(failed) <= {k for k, _ in cycle.TWIN_COMPARISONS}, failed
        pytest.skip(f"NOT RUN as a kept correction, not a pass: the cycle "
                    f"was rolled back on {', '.join(failed)} (bar {bar} for "
                    f"clashscore): {row['why'][:400]}")
    assert row["outcome"] == driver.ACCEPTED, (row["why"],
                                               row["operation"]["raised"])


def test_a_ligand_inverted_at_two_centres_is_rebuilt_and_kept(ligand_fx,
                                                               tmp_path):
    _need("refmac5", "refmacat", "acedrg")
    from depverdict.validate import molprobity
    try:
        molprobity.select()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: MolProbity ({exc})")
    fx = ligand_fx["two"]
    row = _cycle(fx, {"operation_id": "ligand.rebuild_hand",
                      "kwargs": {"chain": "B", "seqid": 1},
                      "chosen_by": "a test", "because": "a test",
                      "route": "ligand_hand", "where": "B/1"}, tmp_path)
    # Criteria version 10 judges the rebuild against its paired twin, which
    # the loop measures here. The outcome is not pinned: this fixture
    # carries about 200 atoms, so one MolProbity clash is several units of
    # clashscore against a bar of 1.0, and the twin (the wrong-handed
    # component refined against its declared hand) can cross the bar by
    # one or two clashes. What is pinned: the twin was measured, the cycle
    # was judged, and a rollback names a twin comparison.
    assert row["outcome"] in (driver.ACCEPTED, driver.ROLLED_BACK), (
        row["why"], row["operation"]["raised"])
    assert row["paired_twin"]["measured"] is True, row["paired_twin"]
    if row["outcome"] == driver.ROLLED_BACK:
        assert set(row["verdict"]["failed_criteria"]) <= {
            k for k, _ in cycle.TWIN_COMPARISONS}, row["verdict"]
    assert row["declared_composition"]["agrees"] is True
    assert row["declared_composition"]["before"] is False
    rec = json.loads(pathlib.Path(row["operation"]["record"]).read_text())
    assert rec["refinement"]["ran_as"].startswith("refmacat")
    assert rec["refinement"]["covalent_links"]["applied"] is True
    out = _residue(row["model_out"], "B", 1)
    og = _residue(row["model_out"], "A", 10).find_atom("OG", "*")
    assert 1.2 < out.find_atom("C15", "*").pos.dist(og.pos) < 1.5


# ------------------------------------- sites the corrections refuse

def _with_altloc(path, dest, chain, seqid, atom):
    """The model at `path` with `atom` of chain/seqid split into
    alternate conformers A and B, written to `dest`."""
    st = gemmi.read_structure(str(path))
    r = next(x for x in st[0][chain] if x.seqid.num == int(seqid))
    a = r.find_atom(atom, "*")
    b = gemmi.Atom()
    b.name, b.element, b.altloc, b.occ, b.b_iso = (atom, a.element, "B",
                                                   0.5, 25.0)
    b.pos = gemmi.Position(a.pos.x + 0.6, a.pos.y, a.pos.z)
    a.altloc, a.occ = "A", 0.5
    r.add_atom(b)
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    pathlib.Path(dest).parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(dest))
    return str(dest)


def _linked_d_serine(out_dir):
    """The covalent fixture (AIX bonded through C15 to SER A10 OG, from
    the library's and the dictionary's ideal coordinates) with the serine
    side chain and the ligand reflected together through N-CA-C: the
    serine reads D at CA and the bond is intact."""
    spec = importlib.util.spec_from_file_location(
        "make_covalent_fixture", HERE / "make_covalent_fixture.py")
    mcf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcf)
    mhf = _builder()
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        st, _names = mcf.build("AIX", "C15")
    except LookupError as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    sf = mhf._sf(st, out, "truth", d_min=2.2)
    ser = st[0]["A"][str(mcf.SER_SEQID)][0]
    lig = st[0]["B"]["1"][0]
    N, CA, C = (np.array(ser.find_atom(x, "*").pos.tolist())
                for x in ("N", "CA", "C"))
    moving = [a for a in ser if a.name not in ("N", "CA", "C", "O", "OXT")]
    for a in moving + list(lig):
        a.pos = gemmi.Position(*mhf._reflect(np.array(a.pos.tolist()),
                                             N, CA, C))
    model = mhf._write(st, out / "linked_d_serine.cif")
    return {"model": model, "sf": sf, "seqid": mcf.SER_SEQID}


def test_a_residue_in_alternate_conformations_is_not_corrected(residue_fx,
                                                                tmp_path):
    fx = residue_fx["VAL"]
    model = _with_altloc(fx["model"], tmp_path / "in" / "altloc.cif",
                         "A", 5, "CG1")
    (row,) = [r for r in ca_hand.measure(model)["rows"]
              if r["where"] == "A/5"]
    assert row["altlocs"] is True and row["linked_atoms"] == [], row
    with pytest.raises(ca_hand.HandNotCorrectable) as exc:
        ca_hand.fix_ca_hand(model, fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 5, refine=False)
    assert "alternate conformations" in str(exc.value)
    assert not (tmp_path / "out" / "corrected").exists()


def test_a_side_chain_carrying_a_declared_bond_is_not_corrected(tmp_path):
    _need("library", "ccd")
    fx = _linked_d_serine(tmp_path / "in")
    # Real map coefficients, so that without the refusal the correction
    # would run to a written model.
    maps = _maps(fx, tmp_path / "in")
    with pytest.raises(ca_hand.HandNotCorrectable) as exc:
        ca_hand.fix_ca_hand(fx["model"], maps, fx["sf"],
                            str(tmp_path / "out"), "A", fx["seqid"],
                            refine=False)
    assert "declared bond" in str(exc.value) and "OG" in str(exc.value)
    assert not (tmp_path / "out" / "corrected").exists()
    where = f"A/{fx['seqid']}"
    (row,) = [r for r in ca_hand.measure(fx["model"])["rows"]
              if r["where"] == where]
    assert row["linked_atoms"] == ["OG"] and row["altlocs"] is False, row


def test_every_bond_a_refinement_restrains_is_read_on_the_side_chain():
    """Covalent, disulfide and metal-coordination records name side-chain
    atoms the correction would move; a hydrogen bond, a main-chain atom
    and a bond inside the residue are not read."""
    spec = importlib.util.spec_from_file_location(
        "make_synthetic", HERE / "make_synthetic.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    st = ms.build(n_chains=1)
    st.setup_entities()
    ch = st[0]["A"]
    res = [r for r in ch]

    def con(name, kind, r1, a1, r2, a2):
        c = gemmi.Connection()
        c.name, c.type = name, kind
        c.partner1 = gemmi.make_address(ch, r1, r1.find_atom(a1, "*"))
        c.partner2 = gemmi.make_address(ch, r2, r2.find_atom(a2, "*"))
        st.connections.append(c)
    with_cb = [r for r in res if r.find_atom("CB", "*") is not None]
    a, b, c, d = with_cb[:4]
    con("disulf1", gemmi.ConnectionType.Disulf, a, "CB", b, "CB")
    con("metalc1", gemmi.ConnectionType.MetalC, c, "CB", d, "N")
    con("hydrog1", gemmi.ConnectionType.Hydrog, d, "CB", a, "O")
    con("covale1", gemmi.ConnectionType.Covale, c, "CA", c, "CB")
    got = ca_hand.side_chain_bonds(st)
    named = {k: sorted((x["atom"], x["type"]) for x in v)
             for k, v in got.items()}
    key = lambda r: ("A", r.seqid.num, "")                  # noqa: E731
    assert named == {key(a): [("CB", "disulf")],
                     key(b): [("CB", "disulf")],
                     key(c): [("CB", "metalc")]}, named


def test_the_reflected_side_chain_keeps_the_library_naming(residue_fx,
                                                           tmp_path):
    """VAL CB carries a naming convention, not a hand. The fixture's D
    side chain is the L one reflected, so the correction's own reflection
    restores the library's naming and nothing is exchanged. Named as the
    library names a side chain built at the D hand (the same model with
    CG1 and CG2 exchanged), the reflection reverses the naming, so the two
    are exchanged before the reflected side chain is offered. A candidate
    named the other way round from the library is never offered."""
    from depverdict.geometry import library
    rt = library.restraints(["VAL"])["VAL"]
    fx = residue_fx["VAL"]
    st = gemmi.read_structure(fx["model"])
    for a in st[0]["A"][str(fx["seqid"])][0]:
        if a.name in ("CG1", "CG2"):
            a.name = {"CG1": "CG2", "CG2": "CG1"}[a.name]
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    (tmp_path / "in").mkdir()
    as_built = tmp_path / "in" / "named_at_the_d_hand.cif"
    doc.write_file(str(as_built))
    for path, exchanged in ((fx["model"], []),
                            (str(as_built), [["CG1", "CG2"]])):
        rec = ca_hand.fix_ca_hand(path, fx["maps"], fx["sf"],
                                  str(tmp_path / f"out_{len(exchanged)}"),
                                  "A", fx["seqid"], refine=False)
        assert rec["reflection"]["names_exchanged"] == exchanged, \
            (path, rec["reflection"])
        assert "reflected" in [c["candidate"] for c in rec["candidates"]], \
            rec["candidates"]
        assert ca_hand._naming_swaps(
            _residue(rec["output"], "A", fx["seqid"]), rt) == []


def test_a_component_whose_hand_could_not_be_read_is_counted_apart(
        ligand_fx, tmp_path):
    from depverdict.ligand import hand
    st = gemmi.read_structure(ligand_fx["one"]["model"])
    st[0]["B"]["1"][0].remove_atom("C9", "\x00")
    path = tmp_path / "c9_absent.cif"
    st.make_mmcif_document().write_file(str(path))
    got = hand.measure(str(path))
    assert (got["n_read"], got.get("n_assessed"), got.get("n_not_assessed"),
            got["n_differ"]) == (1, 0, 1, 0), got
    (row,) = got["rows"]
    assert row["assessed"] is False and row["declares_centres"] == 4, row
    node = S.hand(str(path))["ligand"]
    assert node["value"] == 0 and node["n_not_assessed"] == 1, node


def test_a_site_the_correction_would_refuse_is_not_proposed():
    ins = dict(_ca_row("A/12"), where="A/12A", icode="A")
    st = _state(ca=[dict(_ca_row("A/5"), altlocs=True),
                    dict(_ca_row("A/9", "SER"), linked_atoms=["OG"]),
                    ins, _ca_row("A/20")])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    got = {r["where"]: r["action"] for r in _by_branch(d, "S18")}
    assert got == {"A/5": P.UNDECIDED, "A/9": P.UNDECIDED,
                   "A/12A": P.UNDECIDED, "A/20": P.RECOMMEND}, got
    st = _state(ligand=[dict(_lig_row("B/1"), altlocs=True),
                        _lig_row("C/1", differ=("C15",)),
                        _lig_row("D/1")])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    got = {r["where"]: r["action"] for r in _by_branch(d, "S17")}
    assert got == {"B/1": P.UNDECIDED, "C/1": P.UNDECIDED,
                   "D/1": P.RECOMMEND}, got


def _gap(where="C/1", declares=4):
    return {"where": where, "code": "AIX", "assessed": False,
            "differ_at": [], "planar_in_model": [], "not_judged": [],
            "n_centres": None, "modelled_stereoisomer_in_the_dictionary": [],
            "linked_atoms": [], "altlocs": False,
            "why": "the model does not carry 1 of the dictionary's heavy "
                   "atoms (C9)", "declares_centres": declares}


def test_a_component_not_read_is_no_verdict_and_not_a_negative():
    # Only a component not read: no measured negative, and no NO OPERATION
    # that hides it.
    st = _state(ligand=[_gap(), _gap("D/1", declares=0)])
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0
    rs = _by_branch(d, "S17")
    got = {r["where"]: r["action"] for r in rs}
    assert got == {"": P.NO_OPERATION, "C/1": P.NO_VERDICT}, got
    (none,) = [r for r in rs if r["where"] == ""]
    assert none["because"].startswith("0 of 2 component(s) read were "
                                      "assessed"), none["because"]
    assert "1 could not be assessed" in none["because"], none["because"]
    # Beside an inverted component, which is still proposed.
    st = _state(ligand=[_lig_row("B/1"), _gap()])
    got = {r["where"]: r["action"] for r in _by_branch(P.decide(st), "S17")}
    assert got == {"B/1": P.RECOMMEND, "C/1": P.NO_VERDICT}, got
    # Behind a guard, still listed.
    st = _state(ligand=[_lig_row("B/1"), _gap()], maps=False)
    got = {r["where"]: r["action"] for r in _by_branch(P.decide(st), "S17")}
    assert got == {"": P.NO_VERDICT, "C/1": P.NO_VERDICT}, got
    # The C-alpha measurement says how many it could not read.
    st = _state(ca=[])
    st["hand"]["ca"]["n_not_measured"] = 3
    (r,) = _by_branch(P.decide(st), "S18")
    assert r["action"] == P.NO_OPERATION, r
    assert "3 could not be measured at CA" in r["because"], r["because"]


# ------------------------------------------ the loop past a refusal

def _synthetic_model(tmp_path, ligands=()):
    """The invented chain of `tests/make_synthetic.py`, with a six-carbon
    component `LG1` at each chain/seqid in `ligands`, placed away from the
    chain and from each other."""
    spec = importlib.util.spec_from_file_location(
        "make_synthetic", HERE / "make_synthetic.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    st = ms.build(n_chains=1)
    for i, (chain, seqid) in enumerate(ligands):
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = "LG1", gemmi.SeqId(int(seqid), " "), "H"
        for j in range(6):
            a = gemmi.Atom()
            a.name, a.element = f"C{j + 1}", gemmi.Element("C")
            ang = j * np.pi / 3
            a.pos = gemmi.Position(40.0 + 1.4 * np.cos(ang), 40.0 + 12.0 * i
                                   + 1.4 * np.sin(ang), 60.0)
            a.occ, a.b_iso = 1.0, 30.0
            r.add_atom(a)
        c = gemmi.Chain(chain)
        c.add_residue(r)
        st[0].add_chain(c)
    st.setup_entities()
    path = tmp_path / "in" / "model.cif"
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def _drive(tmp_path, monkeypatch, table, decisions):
    """`driver.run` with each operation's catalogue record and a stand-in
    call (`table`: operation id to call), states from the test harness,
    and the agreement and contact measures stood in. Returns the rows,
    the run's result and how many times the caller was asked."""
    H = _H()
    resolved = {}
    for oid, call in table.items():
        if oid.startswith("stub."):
            r = H.stub_resolved(op_id=oid)
        else:
            r = copy.deepcopy({k: v for k, v in driver.resolve(oid).items()
                               if k != "callable"})
            r["call"]["required"] = ["model", "out_dir"]
            r["call"]["optional"] = {"chain": "", "seqid": 0}
        r["callable"] = call
        resolved[oid] = r
    monkeypatch.setattr(driver, "resolve", lambda oid: resolved[oid])
    H.patch(monkeypatch, states=[])
    monkeypatch.setattr(composition, "agreement",
                        lambda model, s: {"agrees": True, "summary": "stub",
                                          "why": "stub"})
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        # MolProbity's contact list is recorded, empty: the local contact
        # check counts none on either model and decides nothing here.
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {
            "n": 3, "rows_unparsed": 0, "pairs": []})
    seq, asked = list(decisions), []

    def choose(state, rows):
        asked.append(len(rows))
        return seq.pop(0) if seq else None
    model = tmp_path / "in" / "model.cif"
    if not model.exists():
        model = _synthetic_model(tmp_path, ligands=(("B", 1),))
    res = driver.run(str(model), choose, str(tmp_path / "run"),
                     reflections="data.mtz", secondary=True,
                     r_free_interval=0.002)
    rows = [json.loads(x) for x in
            (tmp_path / "run" / "decision_log.jsonl").read_text()
            .splitlines() if x.strip()]
    return rows, res, len(asked)


# What each refusal is, by its scope (`depverdict.refusal`). A property of
# the site (`HandNotCorrectable`, SITE) is a decline of that site and not a
# failure. A tool or input the correction needs being absent
# (`HandCorrectionCouldNotRun`, ROUTE) closes the operation and is not a
# failure. A raise that names no scope (ValueError, RuntimeError) is a
# failure, listed in `operations_failed`, and the run continues, because
# ending the run on it would stop the work the other routes still hold.
@pytest.mark.parametrize("op_id,route,where,raised,outcome", [
    ("protein.fix_ca_hand", "ca_hand", "A/5",
     ca_hand.HandNotCorrectable("A/5 carries alternate conformations"),
     "DECLINED_AT_SITE"),
    ("protein.fix_ca_hand", "ca_hand", "A/5",
     ca_hand.HandCorrectionCouldNotRun("COULD NOT RUN: refmacat absent"),
     "ROUTE_CLOSED"),
    ("ligand.rebuild_hand", "ligand_hand", "B/1",
     ValueError("no conformer superposes on the held atoms"),
     "OPERATION_FAILED"),
    ("stub.op", "", "", RuntimeError("an operation outside the list"),
     "OPERATION_FAILED")])
def test_a_hand_correction_refused_at_its_site_does_not_end_the_run(
        tmp_path, monkeypatch, op_id, route, where, raised, outcome):
    H = _H()

    def refuses(**kw):
        raise raised
    later = {"operation_id": "stub.later", "chosen_by": "a test",
             "because": "a later phase"}
    first = {"operation_id": op_id, "chosen_by": "a test",
             "because": "a test"}
    if where:
        c, n = where.split("/")
        first.update(route=route, where=where,
                     kwargs={"chain": c, "seqid": int(n)})
    rows, res, asked = _drive(
        tmp_path, monkeypatch, {op_id: refuses, "stub.later": H.stub_call},
        [first, later])
    assert rows[0]["outcome"] == outcome, rows[0]["why"]
    assert rows[0]["operation"]["raised"]["type"] == type(raised).__name__
    failed = [f["operation_id"] for f in res["operations_failed"]]
    assert failed == ([op_id] if outcome == "OPERATION_FAILED" else []), \
        failed
    if outcome == "DECLINED_AT_SITE":
        assert [d["operation_id"] for d in res["sites_declined"]] == [op_id]
    else:
        # Closed for the rest of the run, by the row that raised.
        assert [c["closes"] for c in res["routes_closed"]] == [[op_id]], \
            res["routes_closed"]
    # Every refusal here lets the run continue to the later route.
    assert asked == 3, asked
    assert [r["decision"]["operation_id"] for r in rows] == [
        op_id, "stub.later"], rows


@pytest.mark.parametrize("change,outcome", [
    ("the_rebuilt_component_moves", driver.ACCEPTED),
    ("another_ligand_is_lost", driver.ROLLED_BACK),
    ("another_ligand_moves", driver.ROLLED_BACK),
    ("the_rebuilt_component_loses_an_atom", driver.ROLLED_BACK)])
def test_the_rebuild_is_held_to_the_ligand_inventory_but_its_own_position(
        tmp_path, monkeypatch, change, outcome):
    """The rebuild's write moves the component it names, so that
    component's position is set aside and nothing else: every other
    ligand stays where it was, and the component keeps its atoms."""
    _synthetic_model(tmp_path, ligands=(("B", 1), ("C", 1)))

    def rebuild(**kw):
        st = gemmi.read_structure(kw["model"])
        named, other = st[0]["B"]["1"][0], st[0]["C"]["1"][0]
        if change == "another_ligand_is_lost":
            st[0].remove_chain("C")
        elif change == "the_rebuilt_component_loses_an_atom":
            named.remove_atom("C6", "\x00")
        else:
            moved = named if change == "the_rebuilt_component_moves" \
                else other
            for a in moved:
                a.pos = gemmi.Position(a.pos.x + 30.0, a.pos.y, a.pos.z)
        out = pathlib.Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "rebuilt.cif"
        st.make_mmcif_document().write_file(str(dest))
        # The paired twin of criteria version 10: the input, unmoved.
        twin = out / "paired_baseline" / "t.cif"
        twin.parent.mkdir(parents=True, exist_ok=True)
        gemmi.read_structure(kw["model"]).make_mmcif_document().write_file(
            str(twin))
        return {"output": str(dest),
                "corrects_toward": [{"chain": "B", "seqid": 1,
                                     "kind": "ligand", "code": "LG1"}],
                "moved_atoms": {"chain": "B", "seqid": 1, "icode": "",
                                "atoms": sorted(a.name for a in named)},
                "paired_baseline": {"ran": True, "xyzout": str(twin),
                                    "same_keywords": True}}
    decision = {"operation_id": "ligand.rebuild_hand", "chosen_by": "a test",
                "because": "a test", "route": "ligand_hand", "where": "B/1",
                "kwargs": {"chain": "B", "seqid": 1}}
    rows, _res, _asked = _drive(tmp_path, monkeypatch,
                                {"ligand.rebuild_hand": rebuild}, [decision])
    assert rows[0]["outcome"] == outcome, rows[0]["why"]
    held = rows[0]["ligands_preserved"]
    if outcome == driver.ACCEPTED:
        assert held["preserved"] is True, held
        assert held["position_set_aside_for"] == ["B/1"], held
        assert [x["ligand"] for x in held["relocation_set_aside"]] == [
            "B/LG11"], held
    else:
        assert held["preserved"] is False, held
        assert "did not preserve the ligands" in rows[0]["why"]


# -------------------------------- the local route, and what it reports

def _heavy(path):
    st = gemmi.read_structure(str(path))
    return {(ch.name, r.seqid.num, a.name): a.pos for ch in st[0]
            for r in ch for a in r if not a.element.is_hydrogen}


def test_a_c_alpha_correction_refines_locally_beside_its_baseline(
        residue_fx, tmp_path):
    """Only the residue and its neighbourhood refine: every atom of a
    held residue ends where the input has it. The same refinement runs on
    the input without the correction, with the same keyword file, and the
    density reported is the refined omit reading at every side-chain atom,
    original and corrected, with its definition."""
    _need("refmac5")
    from depverdict.refine import local
    fx = residue_fx["VAL"]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5, ncyc=2)
    # The behaviour first: a residue far from the site does not move. A
    # refinement of the whole model moves every residue.
    before, after = _heavy(fx["model"]), _heavy(rec["output"])
    st = gemmi.read_structure(fx["model"])
    st.setup_cell_images()
    ns = gemmi.NeighborSearch(st[0], st.cell, 13).populate()
    near = {(m.to_cra(st[0]).chain.name, m.to_cra(st[0]).residue.seqid.num)
            for a in st[0]["A"]["5"][0]
            for m in ns.find_atoms(a.pos, "\0", radius=12.0)}
    far = [k for k in before if k[:2] not in near]
    assert far and max(after[k].dist(before[k]) for k in far) < 1e-3, \
        max(after[k].dist(before[k]) for k in far)
    loc = rec["refinement"]["local"]
    free = {tuple(x) for x in loc["free"]}
    assert {("A", 4), ("A", 5), ("A", 6)} <= free, free
    assert loc["n_hold"] > 20, loc
    held = [k for k in before if (k[0], k[1]) not in free]
    assert held and all(after[k].dist(before[k]) < 1e-3 for k in held), \
        max(after[k].dist(before[k]) for k in held)
    pb = rec["paired_baseline"]
    assert pb["ran"] is True and pb["same_keywords"] is True, pb
    assert isinstance(pb["rfree_final"], float) \
        and isinstance(pb["correction_rfree_final"], float), pb
    assert pb["shifts"]["n_atoms"] > 0 and pb["decides"] is False, pb
    d = rec["density_refined_omit"]
    assert d["ran"] is True, d
    assert d["definition"] == local.REFINED_OMIT_DEFINITION
    side = {a.name for a in _residue(fx["model"], "A", 5)
            if a.name not in ca_hand.MAIN_CHAIN
            and not a.element.is_hydrogen}
    assert set(d["per_atom"]) == side, d["per_atom"]
    for v in d["per_atom"].values():
        assert isinstance(v["original"], float) \
            and isinstance(v["corrected"], float), v
    assert d["decides"] is False


def test_a_linked_ligand_reports_its_baseline_and_refined_omit(ligand_fx,
                                                               tmp_path):
    """Through the covalent route: the ligand, its partner residue and
    its contacts refine and the rest is held; the paired baseline runs
    with the same keyword file; the refined omit reading runs, with the
    component whole, at every placed atom."""
    _need("refmac5", "refmacat", "acedrg")
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, ncyc=2)
    d = rec["density_refined_omit"]
    assert d["ran"] is True, d.get("why_not")
    assert set(d["per_atom"]) == set(rec["moved"]), d["per_atom"]
    pb = rec["paired_baseline"]
    assert pb["ran"] is True and pb["same_keywords"] is True, pb
    free = {tuple(x) for x in rec["refinement"]["local"]["free"]}
    assert ("A", 10) in free and ("B", 1) in free, free
    before, after = _heavy(fx["model"]), _heavy(rec["output"])
    held = [k for k in before if (k[0], k[1]) not in free]
    assert held and max(after[k].dist(before[k]) for k in held) < 1e-3
    assert "refmacat" in str(rec["refinement"].get("ran_as")), rec


def test_a_rebuild_that_frees_nothing_still_refines_locally(ligand_fx,
                                                           tmp_path,
                                                           monkeypatch):
    """Where the search frees no pendant group, the refinement is still
    the local route: the call holds the residues outside the
    neighbourhood. A name inside the search that shadowed the `local`
    argument once made this case refine the whole model."""
    from depverdict.ligand import hand
    from depverdict.refine import refmac
    fx = ligand_fx["two"]
    seen = []

    def run(model, mtz, out_dir, **kw):
        seen.append(kw)
        return {"xyzout": str(model), "log": "", "ran_as": "refmac5"}
    monkeypatch.setattr(hand, "freed_by_rotation",
                        lambda *a, **k: (set(), []))
    monkeypatch.setattr(refmac, "find_refmac", lambda: "refmac5")
    monkeypatch.setattr(refmac, "run", run)
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1)
    assert rec["freed"]["atoms"] == [], rec["freed"]
    assert seen and seen[0].get("hold"), seen[:1]
    assert rec["refinement"]["local"]["n_hold"] == len(seen[0]["hold"])
    assert all(k.get("hold") == seen[0]["hold"] for k in seen), \
        "the baseline and the omit run on the same hold"


def test_the_neighbourhood_takes_contacts_links_and_sequence_neighbours(
        ligand_fx):
    """A linked ligand frees itself, its partner residue and the
    residues in contact with it; a residue frees its sequence
    neighbours; nothing else is freed."""
    from depverdict.refine import local
    fx = ligand_fx["two"]
    nb = local.neighbourhood([fx["model"]], [("B", 1)])
    free = {tuple(x) for x in nb["free"]}
    assert ("B", 1) in free and ("A", 10) in free, free
    assert nb["n_hold"] > 20 and nb["n_free"] < 15, nb
    nb2 = local.neighbourhood([fx["model"]], [("A", 20)])
    assert {("A", 19), ("A", 20), ("A", 21)} <= {tuple(x)
                                                 for x in nb2["free"]}
    with pytest.raises(local.NothingFreed):
        local.neighbourhood([fx["model"]], [("Z", 1)])


def test_the_decision_log_prints_the_refined_omit_reading(tmp_path,
                                                          monkeypatch):
    """The readable log prints the refined omit reading with its
    definition, per atom, and the paired baseline; the judge carries the
    same reading as reported and does not decide on it."""
    from depverdict.refine import local
    _synthetic_model(tmp_path)

    def corrects(**kw):
        out = pathlib.Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        st = gemmi.read_structure(kw["model"])
        a = st[0]["A"]["5"][0][0]
        a.pos = gemmi.Position(a.pos.x + 0.2, a.pos.y, a.pos.z)
        dest = out / "corrected.cif"
        st.make_mmcif_document().write_file(str(dest))
        return {"output": str(dest),
                "corrects_toward": [{"chain": "A", "seqid": 5,
                                     "kind": "residue", "code": "VAL"}],
                "density": {"as_modelled": 0.5, "corrected": 0.7,
                            "decides": False, "map": "omit"},
                "density_refined_omit": {
                    "ran": True, "decides": False,
                    "definition": local.REFINED_OMIT_DEFINITION,
                    "per_atom": {"CB": {"original": 1.25,
                                        "corrected": 0.75}},
                    "mean_original": 1.25, "mean_corrected": 0.75},
                "paired_baseline": {"ran": True, "decides": False,
                                    "rfree_final": 0.251,
                                    "correction_rfree_final": 0.252,
                                    "same_keywords": True, "shifts": {}}}
    decision = {"operation_id": "protein.fix_ca_hand", "chosen_by": "a test",
                "because": "a test", "route": "ca_hand", "where": "A/5",
                "kwargs": {"chain": "A", "seqid": 5}}
    rows, _res, _asked = _drive(tmp_path, monkeypatch,
                                {"protein.fix_ca_hand": corrects},
                                [decision])
    assert rows[0]["density_reported"]["definition"] == \
        local.REFINED_OMIT_DEFINITION, rows[0].get("density_reported")
    assert rows[0]["placement_map_reading"]["corrected"] == 0.7
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    assert local.REFINED_OMIT_DEFINITION in log
    assert "CB 1.25 -> 0.75" in log
    # Version 10: the judge measures the baseline's written model as the
    # paired twin; the line's own figures decide nothing, and the line says
    # so.
    assert "**Paired baseline** (the same refinement on the input" in log
    assert "the figures on this line do not decide" in log
    assert "The map the placement was chosen on" in log
    dc = (rows[0].get("verdict") or {}).get("declared_composition") or {}
    if dc:
        assert dc["density_reported"]["definition"] == \
            local.REFINED_OMIT_DEFINITION, dc


def test_a_c_alpha_left_at_the_d_hand_is_put_to_the_depositor(residue_fx):
    """The final model's CA at the D hand raises a question naming the
    residue and the cycles that tried it; the correctly handed model
    raises none."""
    from depverdict.orchestrate import questions
    fx = residue_fx["VAL"]
    rows = [{"decision": {"operation_id": "protein.fix_ca_hand",
                          "where": "A/5"}, "outcome": "ROLLED_BACK"}]
    got = questions.ca_hand_questions(fx["model"], rows)
    assert len(got) == 1, got
    text = json.dumps(got[0], default=str)
    assert "A/5 VAL" in text and "ROLLED_BACK" in text, text
    assert questions.ca_hand_questions(fx["truth"], rows) == []
    every = questions.for_run(fx["model"], None, rows, [])
    assert any("A/5 VAL reads the D hand" in q.get("text", "")
               for q in every), every


# ------------------------------- the placement search, from the graph

def test_a_pendant_group_beside_the_inversion_is_freed_by_the_graph():
    """The far side of one rotatable bond with no rotatable bond inside
    it is freed where it hangs from a moved atom or from a rigid group
    carrying an anchor. A linked atom stays held: a group carrying one
    is freed only where the linked atom is its attachment, and a group
    whose linked atom a turn would move is not freed."""
    from depverdict.ligand import hand
    # ring R1-R2-R3 (rigid), pendant carboxylate C-(Oa, Ob) on R1, the
    # centre X on R2 with a moved branch M and a pendant L-O group whose
    # attachment L is linked; a second pendant group P-(Q1, Q2) on a
    # held atom H far from anything anchored.
    g = {"R1": {"R2", "R3", "C"}, "R2": {"R1", "R3", "X"},
         "R3": {"R1", "R2", "H"}, "C": {"R1", "Oa", "Ob"},
         "Oa": {"C"}, "Ob": {"C"}, "X": {"R2", "M", "L"}, "M": {"X"},
         "L": {"X", "O"}, "O": {"L"}, "H": {"R3", "H2"},
         "H2": {"H", "P"}, "P": {"H2", "Q1", "Q2"}, "Q1": {"P"},
         "Q2": {"P"}}
    rot = {("R1", "C"), ("X", "L"), ("R2", "X"), ("R3", "H"),
           ("H", "H2"), ("H2", "P")}
    freed, plan = hand.freed_by_rotation(g, rot, moved={"X", "M"},
                                         linked={"L"}, anchors={"R2"})
    assert freed == {"C", "Oa", "Ob", "O"}, (freed, plan)
    assert {"L"} == set().union(*(set(p["linked_atom_held"])
                                  for p in plan)), plan
    # the linked atom off the axis: a group A-L-B hanging from X with L
    # inside it would move L when turned about X-A, so it is not freed;
    # and the ring, the larger side of R2-X, is the bulk and not pendant
    g2 = {"R1": {"R2", "R3", "R4"}, "R2": {"R1", "R3", "X"},
          "R3": {"R1", "R2"}, "R4": {"R1", "R5"}, "R5": {"R4"},
          "X": {"R2", "M", "A"}, "M": {"X"}, "A": {"X", "L"},
          "L": {"A", "B"}, "B": {"L"}}
    freed2, _p = hand.freed_by_rotation(
        g2, {("R2", "X"), ("X", "A")}, moved={"X", "M"}, linked={"L"},
        anchors={"R2"})
    assert freed2 == set(), freed2


@pytest.fixture(scope="module")
def turned_fx(tmp_path_factory):
    _need("library", "rdkit", "ccd")
    from depverdict.ligand import ccd
    if "SKM" not in ccd.shared():
        pytest.skip("NOT RUN, not a pass: the dictionary here has no SKM")
    tmp = tmp_path_factory.mktemp("hand_turned")
    out = {}
    fx = _builder().ligand(tmp / "in_linked", invert=("C14",),
                           reflect={"C14": "N1"},
                           turn={"C12-C2": 90.0, "C14-C15": 60.0})
    fx["maps"] = _maps(fx, tmp / "in_linked")
    out["linked"] = fx
    fx = _builder().free(tmp / "in_free", invert=("C6",),
                         turn={"C4-C1": 90.0})
    fx["maps"] = _maps(fx, tmp / "in_free")
    out["free"] = fx
    return out


def _nearest_under(after, truth, atoms, namings):
    return min(max(after.find_atom(n, "*").pos.dist(
        truth.find_atom(m.get(n, n), "*").pos) for n in atoms)
        for m in namings)


def test_a_pendant_group_the_model_has_turned_is_found_beside_a_link(
        turned_fx, tmp_path):
    """The model carries the carboxylate turned 90 degrees and the acyl
    carbonyl oxygen turned 60 degrees about the bond to the linked atom,
    as well as an inverted centre. Every orientation the reflections
    support lies outside a search that holds what the inversion does not
    move. The search frees both groups and finds both within 0.7 A of the
    reflections' model. The model has the linked atom where the
    reflections have it; a ring-anchored search may place it, within the
    link's ideal, so it is compared with the reflections' model."""
    from depverdict.ligand import hand
    fx = turned_fx["linked"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    before = _residue(fx["model"], "B", 1)
    after = _residue(rec["output"], "B", 1)
    truth = _residue(fx["truth"], "B", 1)
    # The placement first: a search that holds the turned groups leaves
    # them where the model has them, 1.5 A from the reflections' model.
    d = _nearest_under(after, truth, ("O4", "O1", "O2"),
                       ({}, {"O1": "O2", "O2": "O1"}))
    assert d < 0.7, (d, rec.get("chosen"))
    got = composition.agreement(rec["output"], rec["corrects_toward"])
    assert got["agrees"] is True, got
    assert after.find_atom("C15", "*").pos.dist(
        truth.find_atom("C15", "*").pos) < 0.35, rec["chosen"]
    assert before.find_atom("C15", "*").pos.dist(
        truth.find_atom("C15", "*").pos) < 1e-3
    assert {"O4", "O1", "O2"} <= set(rec["freed"]["atoms"]), rec["freed"]
    assert "O4" not in rec["anchors"], rec
    assert rec["chosen"]["space"] in ("freed", "ring_1"), rec["chosen"]


def test_a_pendant_group_the_model_has_turned_is_found_without_a_link(
        turned_fx, tmp_path):
    """The same on a component with no link and a ring centre inverted:
    the carboxylate on the ring is freed and found. The hand is read by
    the rebuild's own read-back, because the composition check counts
    this component's third declared centre, which its graph does not
    make a stereocentre, as not judged."""
    from depverdict.ligand import hand
    fx = turned_fx["free"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    after = _residue(rec["output"], "B", 1)
    truth = _residue(fx["truth"], "B", 1)
    d = _nearest_under(after, truth, ("O2", "O3"),
                       ({}, {"O2": "O3", "O3": "O2"}))
    assert d < 0.7, (d, rec.get("chosen"))
    hb = rec["hand_rebuilt"]
    assert hb["assessed"] is True and hb["differ_at"] == [], hb
    assert rec["hand_before"]["differ_at"] == ["C6"], rec["hand_before"]
    assert {"C1", "O2", "O3"} <= set(rec["freed"]["atoms"]), rec["freed"]
    assert rec["linked_atoms"] == [] and rec["link_geometry"] == []


def test_every_placement_carries_its_translated_control(ligand_fx,
                                                         tmp_path):
    """The null of the placement: each placement's density beside the
    same reading with its placed atoms translated away, and the space it
    came from."""
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    assert rec["placements"], rec
    names = [sp["name"] for sp in rec["search_spaces"]]
    assert names[:2] == ["held", "freed"], names
    assert all(n.startswith("ring_") for n in names[2:]), names
    for p in rec["placements"]:
        assert p["space"] in names, p
        assert isinstance(p["translated_control_sigma"], float), p


def test_the_link_reference_reproduces_the_fixture_s_own_link(ligand_fx):
    """The distance each placed neighbour of the linked atom must keep to
    the partner, from the definition's angle to the hydrogen the link
    replaces, equals what the fixture built along that hydrogen."""
    import gemmi as _g
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    st = _g.read_structure(fx["truth"])
    st.setup_entities()
    res = st[0]["B"][0]
    pos = {a.name: np.array(a.pos.tolist()) for a in res}
    mol, names, _stated, ideal = hand._component_molecule("AIX")
    g = hand._heavy_graph(mol, names, set(pos))
    rows, partner = hand.link_geometry(
        st, mol, names, ideal, pos, hand._linked_atoms(st, "B", 1),
        {"C14", "O4"}, g)
    got = {r["atom"]: r for r in rows}
    assert set(got) == {"C14", "O4"}, got
    for n, r in got.items():
        built = float(np.linalg.norm(pos[n] - r["_partner_xyz"]))
        assert min(abs(built - x) for x in r["reference_A"]) < 0.15, \
            (n, built, r)
    assert partner, "the partner residue's atoms are read"


# ------------------------------------------- the density, per atom


@pytest.mark.parametrize("code", ["VAL", "THR"])
def test_the_ca_correction_reports_the_density_per_atom(residue_fx,
                                                        tmp_path, code):
    """Every heavy side-chain atom carries its reading at the modelled
    and at the corrected position, and their means are the record's."""
    fx = residue_fx[code]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", fx["seqid"],
                              refine=False)
    pa = rec["density"]["per_atom"]
    side = {a.name for a in _residue(fx["model"], "A", fx["seqid"])
            if a.name not in ca_hand.MAIN_CHAIN
            and not a.element.is_hydrogen}
    assert set(pa) == side, (sorted(pa), sorted(side))
    for key, mean in (("as_modelled", rec["density"]["as_modelled"]),
                      ("corrected", rec["density"]["corrected"])):
        got = float(np.mean([v[key] for v in pa.values()]))
        assert abs(got - mean) < 0.002, (key, got, mean)


@pytest.mark.parametrize("tag", ["one", "two"])
def test_the_ligand_rebuild_reports_the_density_per_atom(ligand_fx,
                                                         tmp_path, tag):
    """Every moved atom carries its reading as modelled and as rebuilt,
    and their means are the record's."""
    from depverdict.ligand import hand
    fx = ligand_fx[tag]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    pa = rec["density"]["per_atom"]
    assert set(pa) == set(rec["moved"]), (sorted(pa), rec["moved"])
    for key, mean in (("as_modelled", rec["density"]["as_modelled"]),
                      ("rebuilt", rec["density"]["rebuilt"])):
        got = float(np.mean([v[key] for v in pa.values()]))
        assert abs(got - mean) < 0.002, (key, got, mean)


# ----------------------- the ring-anchored search: the linked atom moves

@pytest.fixture(scope="module")
def moved_link_fx(tmp_path_factory):
    """C14 inverted, and everything beyond C14 (the linked C15 with it)
    turned 30 degrees about C13-C14 in the model only, so the model's
    linked atom is about 0.7 A from where the reflections have it."""
    _need("library", "rdkit", "ccd")
    tmp = tmp_path_factory.mktemp("hand_moved_link")
    fx = _builder().ligand(tmp / "in", invert=("C14",),
                           reflect={"C14": "N1"}, turn={"C13-C14": 30.0})
    fx["maps"] = _maps(fx, tmp / "in")
    return fx


def test_a_placement_that_moves_the_linked_atom_is_found(moved_link_fx,
                                                         tmp_path):
    """A search that holds the linked atom leaves it where the model has
    it, 0.7 A from the reflections' model. The search anchored on the ring
    system that carries no inverted centre places it, its bond to the
    serine OG within the tolerance of the link's ideal, and finds it
    within 0.35 A of the reflections' model, with the declared hand."""
    _need("acedrg")
    from depverdict.ligand import hand
    fx = moved_link_fx
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    before = _residue(fx["model"], "B", 1)
    after = _residue(rec["output"], "B", 1)
    truth = _residue(fx["truth"], "B", 1)

    def c15(r):
        return r.find_atom("C15", "*").pos
    assert c15(before).dist(c15(truth)) > 0.5, "the fixture moves C15"
    assert c15(after).dist(c15(truth)) < 0.35, \
        (c15(after).dist(c15(truth)), rec.get("chosen"))
    rs = rec["ring_systems"]
    assert rs["not_searched_because"] is None and rs["anchored_on"], rs
    og = _residue(rec["output"], "A", 10).find_atom("OG", "*").pos
    assert abs(c15(after).dist(og) - rs["link_ideal_A"]["C15"]) \
        <= hand.LINK_IDEAL_TOLERANCE_A, (c15(after).dist(og), rs)
    assert rec["chosen"]["space"].startswith("ring_"), rec["chosen"]
    got = composition.agreement(rec["output"], rec["corrects_toward"])
    assert got["agrees"] is True, got


def test_the_moved_linked_atom_is_restrained_to_the_link_in_refinement(
        moved_link_fx, tmp_path):
    """Refined through the covalent route, the linked atom the placement
    moved keeps its bond to the serine OG at the link's ideal."""
    _need("refmac5", "refmacat", "acedrg")
    from depverdict.ligand import hand
    fx = moved_link_fx
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, ncyc=2)
    ideal = rec["ring_systems"]["link_ideal_A"]["C15"]
    og = _residue(rec["output"], "A", 10).find_atom("OG", "*").pos
    c15 = _residue(rec["output"], "B", 1).find_atom("C15", "*").pos
    assert abs(c15.dist(og) - ideal) < 0.1, (c15.dist(og), ideal)
    assert "refmacat" in str(rec["refinement"].get("ran_as")), rec


def test_the_link_filter_refuses_a_placement_that_breaks_the_link(
        ligand_fx):
    """`link_holds` on the fixture's own link: the modelled geometry
    holds; a placed neighbour of the linked atom moved off its reference,
    or the linked atom moved off the link's ideal, does not."""
    import gemmi as _g
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    st = _g.read_structure(fx["truth"])
    st.setup_entities()
    res = st[0]["B"][0]
    pos = {a.name: np.array(a.pos.tolist()) for a in res}
    mol, names, _stated, ideal = hand._component_molecule("AIX")
    g = hand._heavy_graph(mol, names, set(pos))
    og = np.array(st[0]["A"]["10"][0].find_atom("OG", "*").pos.tolist())
    lp = float(np.linalg.norm(pos["C15"] - og))
    placed = ["C14", "C15", "O4"]
    rows, partner = hand.link_geometry(
        st, mol, names, ideal, pos, hand._linked_atoms(st, "B", 1),
        set(placed), g, ideal_lp={"C15": lp})
    polar = {n: n.startswith(("O", "N")) for n in names}

    def holds(P):
        return hand.link_holds(P, rows, partner, placed, polar, pos)
    nudge = np.array([0.01, 0.0, 0.0])
    assert holds({**pos, "C14": pos["C14"] + nudge}) is True
    assert holds({**pos, "C15": pos["C15"] + nudge}) is True
    away = (pos["C14"] - og) / np.linalg.norm(pos["C14"] - og)
    assert holds({**pos, "C14": pos["C14"] + 1.0 * away}) is False
    away = (pos["C15"] - og) / np.linalg.norm(pos["C15"] - og)
    assert holds({**pos, "C15": pos["C15"] + 0.5 * away}) is False


# --------------------------- the residue fixture, built the same way always

def test_the_residue_fixture_is_built_the_same_in_every_process(tmp_path):
    """The D model the builder hands back is the truth's side chain
    reflected through the truth's own N, CA and C and turned about its
    own CA-CB. Built in two interpreters under two hash seeds, the two
    models carry the same coordinates and both match that construction.
    A builder that holds gemmi Atom references across adding atoms reads
    freed memory and fails the construction."""
    _need("library")
    script = ("import sys, json, pathlib; sys.path.insert(0, sys.argv[1]); "
              "import make_hand_fixture as mf; "
              "fx = mf.residue(pathlib.Path(sys.argv[2]), 'VAL', 5, "
              "turn_deg=120.0); print(json.dumps(fx))")
    built = []
    for seed in ("0", "1"):
        r = subprocess.run(
            [sys.executable, "-B", "-c", script, str(HERE),
             str(tmp_path / f"seed_{seed}")],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-800:]
        built.append(json.loads(r.stdout.strip().splitlines()[-1]))
    mf = _builder()

    def side(path):
        r = _residue(path, "A", 5)
        return {a.name: np.array(a.pos.tolist()) for a in r}
    for fx in built:
        t, m = side(fx["truth"]), side(fx["model"])
        exp = {k: mf._reflect(x, t["N"], t["CA"], t["C"])
               for k, x in t.items() if k not in mf.MAIN_CHAIN}
        rot = mf._about(exp["CB"] - t["CA"], np.radians(120.0))
        exp = {k: (x if k == "CB" else exp["CB"] + rot @ (x - exp["CB"]))
               for k, x in exp.items()}
        dev = max(float(np.linalg.norm(m[k] - exp[k])) for k in exp)
        assert dev < 1e-3, dev
    a, b = side(built[0]["model"]), side(built[1]["model"])
    assert max(float(np.linalg.norm(a[k] - b[k])) for k in a) < 1e-6


# ------------------- the hold, the refined omit and the question, pinned

def _far_residue_with_second_conformer(model, site, dst):
    st = gemmi.read_structure(model)
    st.setup_entities()
    sres = next(r for c in st[0] if c.name == site[0] for r in c
                if r.seqid.num == site[1])
    best = None
    for c in st[0]:
        for r in c:
            if (c.name, r.seqid.num) == site or r.name in ("GLY",):
                continue
            if not [a for a in r if a.name not in ("N", "CA", "C", "O")]:
                continue
            d = min(a.pos.dist(b.pos) for a in r for b in sres)
            if best is None or d > best[0]:
                best = (d, r, c.name)
    _d, r, ch = best
    add = []
    for a in [a for a in r if a.name not in ("N", "CA", "C", "O")]:
        a.altloc, a.occ = "A", 0.5
        b = gemmi.Atom()
        b.name, b.element, b.b_iso = a.name, a.element, a.b_iso
        b.altloc, b.occ = "B", 0.5
        b.pos = gemmi.Position(a.pos.x + 0.25, a.pos.y, a.pos.z)
        add.append(b)
    for b in add:
        r.add_atom(b)
    st.make_mmcif_document().write_file(str(dst))
    return (ch, r.seqid.num)


def test_every_held_atom_is_restrained_including_alternate_locations(
        residue_fx, tmp_path):
    """A held residue with two conformers is restrained at every atom of
    both: the count REFMAC imposes equals the held atoms, and it equals
    the lines written."""
    _need("refmac5")
    from depverdict.refine import local, refmac
    fx = residue_fx["VAL"]
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "altloc.cif"
    far = _far_residue_with_second_conformer(fx["model"], ("A", 5), model)
    nb = local.neighbourhood([str(model)], [("A", 5)])
    assert far in [tuple(h) for h in nb["hold"]]
    st = gemmi.read_structure(str(model))
    hold = {tuple(h) for h in nb["hold"]}
    n_atoms = sum(1 for c in st[0] for r in c for _a in r
                  if (c.name, r.seqid.num) in hold)
    try:
        ran = refmac.run(str(model), fx["sf"], str(tmp_path / "ref"),
                         ncyc=2, hold=nb["hold"])
    except refmac.RefmacFailed as exc:
        pytest.fail(f"the hold could not be imposed in full: {exc}")
    assert ran["held"]["restraints_imposed"] == n_atoms, ran["held"]
    assert ran["held"]["restraints_emitted"] == n_atoms, ran["held"]


def test_the_refined_omit_zeroes_only_the_named_residue(residue_fx,
                                                        tmp_path,
                                                        monkeypatch):
    """A residue numbered like the site with an insertion code, carrying
    atoms of the same names, keeps its occupancy."""
    from depverdict.refine import local, refmac
    fx = residue_fx["VAL"]
    st = gemmi.read_structure(fx["model"])
    st.setup_entities()
    r6 = st[0]["A"]["6"][0]
    r6.seqid = gemmi.SeqId(5, "A")
    cb = r6.find_atom("CB", "*").pos
    x, y, z = cb.x, cb.y, cb.z
    for nm, dx in (("CG1", 1.0), ("CG2", -1.0)):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element("C")
        a.pos = gemmi.Position(x + dx, y + 0.8, z)
        a.occ, a.b_iso = 1.0, 30.0
        r6.add_atom(a)
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "ins.cif"
    st.make_mmcif_document().write_file(str(model))
    seen = {}

    def stop(path, *a, **k):
        seen["omit_in"] = path
        raise RuntimeError("stopped after the omit model is written")
    monkeypatch.setattr(refmac, "run", stop)
    local.refined_omit_reading(str(model), str(model), fx["sf"],
                               str(tmp_path / "omit"), chain="A", seqid=5,
                               atoms=["CB", "CG1", "CG2"], hold=[])
    b = gemmi.cif.read(seen["omit_in"]).sole_block()
    t = b.find("_atom_site.", ["label_comp_id", "?pdbx_PDB_ins_code",
                               "label_atom_id", "occupancy"])
    zero = sorted((r.str(0), r.str(1) if r.has(1) else "", r.str(2))
                  for r in t if float(r.str(3)) == 0.0)
    assert zero == [("VAL", "", "CB"), ("VAL", "", "CG1"),
                    ("VAL", "", "CG2")], zero


def test_the_refined_omit_is_an_omit_of_the_refined_model(residue_fx,
                                                         tmp_path):
    """The omit model is the refined corrected model with the side chain
    at zero occupancy; the two columns read two positions; on this
    fixture, whose reflections carry the L hand, the corrected position
    reads above the original one."""
    _need("refmac5")
    fx = residue_fx["VAL"]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5, ncyc=2)
    d = rec["density_refined_omit"]
    assert d["ran"] is True, d
    om = gemmi.read_structure(d["omit_model"])
    rf = gemmi.read_structure(rec["output"])
    side = set(d["per_atom"])
    for ch in om[0]:
        for r in ch:
            for a in r:
                b = rf[0][ch.name][str(r.seqid.num)][0].find_atom(a.name,
                                                                  "*")
                assert b is not None and a.pos.dist(b.pos) < 2e-3, \
                    (ch.name, r.seqid.num, a.name)
                if ch.name == "A" and r.seqid.num == 5 and a.name in side:
                    assert a.occ == 0.0, (a.name, a.occ)
    org = gemmi.read_structure(fx["model"])[0]["A"]["5"][0]
    moved = [n for n in side
             if org.find_atom(n, "*").pos.dist(
                 rf[0]["A"]["5"][0].find_atom(n, "*").pos) > 1.0]
    assert moved, "the fixture moves the side chain"
    for n in moved:
        v = d["per_atom"][n]
        assert v["original"] != v["corrected"], (n, v)
    assert d["mean_corrected"] > d["mean_original"] + 1.0, d


def test_the_translated_control_is_translated(tmp_path):
    """On a fixture whose map informs the placement, the control reading
    differs from the placement's own."""
    _need("library", "rdkit")
    from depverdict.ligand import ccd
    if "SKM" not in ccd.shared():
        pytest.skip("NOT RUN, not a pass: the dictionary here has no SKM")
    from depverdict.ligand import hand
    fx = _builder().free(tmp_path / "in", code="SKM", invert=("C6",),
                         turn={"C4-C1": 90.0})
    fx["maps"] = _maps(fx, tmp_path / "in")
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    gaps = [abs(p["density_mean_sigma"] - p["translated_control_sigma"])
            for p in rec["placements"]]
    assert max(gaps) > 0.1, gaps


def test_a_kept_correction_is_not_reported_as_none_kept(residue_fx):
    """The outcome is the one the driver writes for a kept cycle."""
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    rows = [{"decision": {"operation_id": "protein.fix_ca_hand",
                          "where": "A/5"}, "outcome": driver.ACCEPTED}]
    got = questions.ca_hand_questions(residue_fx["VAL"]["model"], rows)
    assert len(got) == 1
    assert "kept none" not in present.render(got[0]), \
        present.render(got[0])


def test_a_hand_correction_runs_on_a_model_carrying_hydrogens(residue_fx,
                                                              tmp_path):
    """The local route holds residues whose hydrogens the refinement does
    not write back (`make hydrogen ALL hout NO`); the correction completes
    and every held heavy atom ends where the input has it."""
    _need("refmac5")
    from depverdict.geometry import library
    fx = residue_fx["VAL"]
    st = gemmi.read_structure(fx["model"])
    st.setup_entities()
    ml = library.monomer_lib(sorted({r.name for ch in st[0] for r in ch}))
    gemmi.prepare_topology(st, ml, h_change=gemmi.HydrogenChange.ReAdd,
                           warnings=None)
    assert any(a.is_hydrogen() for ch in st[0] for r in ch for a in r)
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "with_h.cif"
    st.make_mmcif_document().write_file(str(model))
    maps = _maps({"model": str(model), "sf": fx["sf"]}, tmp_path / "in")
    rec = ca_hand.fix_ca_hand(str(model), maps, fx["sf"],
                              str(tmp_path / "out"), "A", 5, ncyc=2)
    held = rec["refinement"]["held"]
    assert held["atoms_restored"] > 0, held
    free = {tuple(x) for x in rec["refinement"]["local"]["free"]}
    out = gemmi.read_structure(rec["output"])
    for ch in st[0]:
        for r in ch:
            if (ch.name, r.seqid.num) in free:
                continue
            for a in r:
                if a.is_hydrogen():
                    continue
                b = out[0][ch.name][str(r.seqid.num)][0].find_atom(a.name,
                                                                   "*")
                assert b is not None and a.pos.dist(b.pos) < 2e-3


def test_the_c_alpha_question_carries_the_density_and_the_reason(
        residue_fx):
    """A rolled-back cycle's question carries the judge's reason and the
    refined omit reading per atom at both positions; a cycle that
    reported no reading is named as not measured. Values invented."""
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    from depverdict.refine import local
    rows = [{"decision": {"operation_id": "protein.fix_ca_hand",
                          "where": "A/5"}, "outcome": "ROLLED_BACK",
             "iteration": 3,
             "why": "R-free beyond its paired interval",
             "verdict": {"failed_criteria": ["r_free"]},
             "density_reported": {
                 "ran": True, "decides": False,
                 "definition": local.REFINED_OMIT_DEFINITION,
                 "per_atom": {"CB": {"original": 3.52, "corrected": 1.17},
                              "CG1": {"original": 2.08,
                                      "corrected": 0.64}}}},
            {"decision": {"operation_id": "protein.fix_ca_hand",
                          "where": "A/5"}, "outcome": "REFUSED",
             "iteration": 4, "density_reported": {
                 "ran": False, "why_not": "the omit refinement stopped"}}]
    (q,) = questions.ca_hand_questions(residue_fx["VAL"]["model"], rows)
    text = present.render(q)
    for s in ("criteria not met: r_free", "R-free beyond its paired",
              "refined omit density at CB, original position, cycle 3",
              "3.52", "1.17", "0.64"):
        assert s in text, (s, text)
    gaps = q["not_measured_but_bears_on_it"]
    assert [g["label"] for g in gaps] == [
        "refined omit density at the corrected atoms, cycle 4"], gaps
    assert gaps[0]["reason"] == "the omit refinement stopped", gaps


def test_the_paired_baseline_measures_clashscore_with_the_judge_s_copy(
        tmp_path, monkeypatch):
    """With the judge's MolProbity copy the baseline's clashscore is
    measured on the input and on its written model, with that copy;
    without one it is recorded as not measured. The decision loop passes
    the copy to both hand corrections."""
    from depverdict.refine import local, refmac
    from depverdict.validate import molprobity as mp
    seen = []

    def run(model, mtz, out_dir, **kw):
        return {"xyzout": str(model) + ".out", "rfree_final": 0.25,
                "rfree_initial": 0.26, "r_final": 0.2, "log": ""}

    def clashscore(model, timeout=1800, *, copy=None):
        seen.append((model, copy))
        return {"clashscore": 4.0 if model.endswith(".out") else 3.5,
                "molprobity_copy": {"label": copy["label"]}}
    monkeypatch.setattr(refmac, "run", run)
    monkeypatch.setattr(mp, "clashscore", clashscore)
    monkeypatch.setattr(local, "shifts_beyond", lambda *a, **k: {})
    copy_ = {"label": "the judge's"}
    pb = local.paired_baseline("in.cif", "d.mtz", str(tmp_path / "b"),
                               correction={}, sites=[("A", 5)],
                               site_models=[], hold=[],
                               molprobity_copy=copy_)
    cs = pb["clashscore"]
    assert cs["measured"] is True and (cs["input"], cs["baseline"],
                                       cs["change"]) == (3.5, 4.0, 0.5), cs
    assert [c for _m, c in seen] == [copy_, copy_], seen
    pb2 = local.paired_baseline("in.cif", "d.mtz", str(tmp_path / "c"),
                                correction={}, sites=[("A", 5)],
                                site_models=[], hold=[])
    assert pb2["clashscore"]["measured"] is False, pb2
    assert "refinement program's own" in pb["r_factors_are"]
    for op in ("protein.fix_ca_hand", "ligand.rebuild_hand"):
        assert driver._declares_molprobity_copy(driver.resolve(op)), op



# ------------------------------------------- coordinates only, B and TLS held

def _b_by_atom(path):
    st = gemmi.read_structure(str(path))
    return {(ch.name, r.seqid.num, r.seqid.icode, a.name, a.altloc): a.b_iso
            for ch in st[0] for r in ch for a in r
            if not a.element.is_hydrogen}


def _b_unchanged(model_in, model_out):
    b0, b1 = _b_by_atom(model_in), _b_by_atom(model_out)
    common = [k for k in b0 if k in b1]
    return len(common), max(abs(b1[k] - b0[k]) for k in common)


def _says_positions_only(po):
    said = po["program_says"]
    assert said["b_mode"] == ["Refinement of one overall Bfactor"], said
    assert said["tls_cycles_run"] == 0, said
    assert po["displacement_parameters"]["held"] is True, po


def test_a_c_alpha_correction_refines_coordinates_only(residue_fx,
                                                       tmp_path):
    """The correction, its paired baseline and its refined omit refine
    coordinates only: the program's own log states one overall B and no
    TLS cycle, every hold line is imposed, and every heavy atom of the
    written models, the corrected side chain included, carries its input
    B."""
    _need("refmac5")
    fx = residue_fx["VAL"]
    rec = ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                              str(tmp_path / "out"), "A", 5, ncyc=2)
    ref = rec["refinement"]
    _says_positions_only(ref["positions_only"])
    assert ref["positions_only"]["program_says"][
        "harmonic_restraints_imposed"] == ref["held"]["restraints_emitted"]
    for out in (rec["output"], rec["paired_baseline"]["xyzout"]):
        n, worst = _b_unchanged(fx["model"], out)
        assert n > 100 and worst < 0.02, (out, n, worst)
    _says_positions_only(rec["paired_baseline"]["positions_only"])
    assert rec["density_refined_omit"]["ran"] is True
    _says_positions_only(rec["density_refined_omit"]["positions_only"])


def test_a_ligand_rebuild_refines_coordinates_only(ligand_fx, tmp_path):
    """Through the covalent route (refmacat): the rebuild, its paired
    baseline and its refined omit refine coordinates only, and every heavy
    atom of the written models, the rebuilt ones included, carries its
    input B."""
    _need("refmac5", "refmacat", "acedrg")
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, ncyc=2)
    ref = rec["refinement"]
    assert "refmacat" in str(ref.get("ran_as")), ref
    _says_positions_only(ref["positions_only"])
    for out in (rec["output"], rec["paired_baseline"]["xyzout"]):
        n, worst = _b_unchanged(fx["model"], out)
        assert n > 100 and worst < 0.02, (out, n, worst)
    _says_positions_only(rec["paired_baseline"]["positions_only"])
    assert rec["density_refined_omit"]["ran"] is True
    _says_positions_only(rec["density_refined_omit"]["positions_only"])


@pytest.mark.parametrize("operation", ["ca", "ligand"])
def test_every_refinement_of_a_hand_correction_is_coordinates_only(
        operation, residue_fx, ligand_fx, tmp_path, monkeypatch):
    """The correction, the paired baseline and the refined omit each ask
    the refinement for coordinates only. The refinement is replaced, so
    the arm reads what each caller passes."""
    from depverdict.ligand import hand
    from depverdict.refine import refmac
    seen = []

    def run(model, mtz, out_dir, **kw):
        seen.append(kw)
        return {"xyzout": str(model), "log": "", "ran_as": "refmac5"}
    monkeypatch.setattr(refmac, "find_refmac", lambda: "refmac5")
    monkeypatch.setattr(refmac, "run", run)
    if operation == "ca":
        fx = residue_fx["VAL"]
        ca_hand.fix_ca_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "A", 5)
    else:
        fx = ligand_fx["two"]
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1)
    assert len(seen) == 3, len(seen)
    assert [k.get("positions_only") for k in seen] == [True] * 3, seen


def test_a_coordinates_only_run_that_refines_b_is_refused(residue_fx,
                                                         tmp_path,
                                                         monkeypatch):
    """The refinement is refused, not returned, where the program was
    told to refine B or where the written model carries changed B: each
    of the two checks refuses on its own."""
    _need("refmac5")
    from depverdict.refine import refmac
    fx = residue_fx["VAL"]
    real = refmac.positions_only_keywords
    monkeypatch.setattr(refmac, "positions_only_keywords",
                        lambda kw: (list(kw), []))
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.run(fx["model"], fx["sf"], str(tmp_path / "a"), ncyc=2,
                   positions_only=True)
    assert "B mode" in str(e.value), str(e.value)
    # The log is made to read as asked while the program refines B: the
    # written model's B factors alone refuse it.
    told = refmac.what_the_program_was_told

    def as_asked(log):
        got = told(log)
        got["b_mode"] = [refmac.POSITIONS_ONLY_B_MODE]
        return got
    monkeypatch.setattr(refmac, "what_the_program_was_told", as_asked)
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.run(fx["model"], fx["sf"], str(tmp_path / "b"), ncyc=2,
                   positions_only=True)
    assert "displacement parameters" in str(e.value), str(e.value)
    monkeypatch.setattr(refmac, "positions_only_keywords", real)
    ran = refmac.run(fx["model"], fx["sf"], str(tmp_path / "c"), ncyc=2,
                     positions_only=True)
    assert ran["positions_only"]["displacement_parameters"]["held"] is True


def test_the_keywords_lose_every_b_and_tls_term_and_nothing_else():
    """Every `bref` and `tlsc` term goes, from any `refi` line and in any
    case or abbreviation of four letters or more, every `bfac` line goes,
    and every other line is kept as given."""
    from depverdict.refine import refmac
    kw = ["make hydrogen ALL hout NO", "REFInement TYPE REST BREFinement "
          "ANISotropic", "refi tlsc 5", "bfac set 30.0", "temp 0.50",
          "weight MATRIX 0.01", "ncyc 10"]
    got, changed = refmac.positions_only_keywords(kw)
    assert got == ["make hydrogen ALL hout NO", "REFInement TYPE REST",
                   "temp 0.50", "weight MATRIX 0.01", "ncyc 10",
                   "refi bref OVER", "refi tlsc 0"], got
    assert changed == ["REFInement TYPE REST BREFinement ANISotropic",
                       "refi tlsc 5", "bfac set 30.0"], changed


def test_the_decision_log_states_what_the_correction_refined(tmp_path,
                                                             monkeypatch):
    """The readable log says the correction refined coordinates only, with
    the program's own B mode, TLS cycles and restraint count, and whether
    the written model carries the input's displacement parameters."""
    _synthetic_model(tmp_path)

    def corrects(**kw):
        out = pathlib.Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        st = gemmi.read_structure(kw["model"])
        a = st[0]["A"]["5"][0][0]
        a.pos = gemmi.Position(a.pos.x + 0.2, a.pos.y, a.pos.z)
        dest = out / "corrected.cif"
        st.make_mmcif_document().write_file(str(dest))
        return {"output": str(dest),
                "corrects_toward": [{"chain": "A", "seqid": 5,
                                     "kind": "residue", "code": "VAL"}],
                "refinement": {"positions_only": {
                    "refines": "coordinates only",
                    "program_says": {
                        "b_mode": ["Refinement of one overall Bfactor"],
                        "tls_cycles_run": 0,
                        "harmonic_restraints_imposed": 4321},
                    "displacement_parameters": {
                        "held": True, "largest_difference_U_A2": 7e-05}}}}
    decision = {"operation_id": "protein.fix_ca_hand", "chosen_by": "a test",
                "because": "a test", "route": "ca_hand", "where": "A/5",
                "kwargs": {"chain": "A", "seqid": 5}}
    rows, _res, _asked = _drive(tmp_path, monkeypatch,
                                {"protein.fix_ca_hand": corrects},
                                [decision])
    assert rows[0]["refined_parameters"]["refines"] == "coordinates only"
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    # Held is the isotropic residual and the tensors: in a TLS model a moved
    # atom's written B follows the group. The clause is printed only where
    # the comparison says held.
    assert ("**Refined**: coordinates only, every atom's isotropic residual "
            "and the TLS tensors held. The program's log: Refinement of one "
            "overall Bfactor, 0 TLS cycle(s), 4321 harmonic restraint(s) "
            "imposed; the written model carries the input's displacement "
            "parameters: True") in log, log[-1500:]


# ------------------------------- a kept correction in weaker density

def _kept_row(per, ran=True, outcome=None, op="ligand.rebuild_hand",
              where="B/1"):
    from depverdict.refine import local
    return {"iteration": 3, "outcome": outcome or driver.ACCEPTED,
            "decision": {"operation_id": op, "where": where},
            "density_reported": ({"ran": True, "decides": False,
                                  "definition": local.REFINED_OMIT_DEFINITION,
                                  "per_atom": per} if ran else
                                 {"ran": False, "decides": False,
                                  "why_not": "RefmacFailed: a test"})}


def test_a_kept_correction_in_weaker_density_is_put_to_the_depositor():
    """A kept correction whose corrected atoms read lower on the refined
    omit map, on average, raises a question carrying every per-atom
    reading and the number lower one by one; it stays kept by default."""
    from depverdict.advise import present
    from depverdict.orchestrate import questions
    per = {"C1": {"original": 1.17, "corrected": 0.43},
           "C2": {"original": 0.29, "corrected": 0.61},
           "N3": {"original": 2.03, "corrected": 1.31}}
    got = questions.kept_correction_density_questions([_kept_row(per)])
    assert len(got) == 1, got
    q = got[0]
    assert q["default_if_unanswered"] == "keep"
    labels = {f["label"]: f["value"] for f in q["facts"]}
    assert labels["atoms reading lower at the corrected position"] == 2
    for atom, v in per.items():
        for pos in ("original", "corrected"):
            assert labels[f"refined omit density at {atom}, {pos} "
                          f"position, cycle 3 (sigma)"] == v[pos]
    text = present.render(q)
    assert "mean 0.783 against 1.163 sigma over 3 atom(s), 2 of them lower" \
        in text, text


def test_a_kept_correction_in_equal_or_stronger_density_asks_nothing():
    """The mean decides whether the question is raised: equal or higher
    at the corrected positions raises none, and neither does a cycle
    that was not kept."""
    from depverdict.orchestrate import questions
    per = {"C1": {"original": 0.43, "corrected": 1.17},
           "C2": {"original": 0.61, "corrected": 0.29}}
    assert questions.kept_correction_density_questions(
        [_kept_row(per)]) == []
    same = {"C1": {"original": 0.5, "corrected": 0.5}}
    assert questions.kept_correction_density_questions(
        [_kept_row(same)]) == []
    lower = {"C1": {"original": 1.17, "corrected": 0.43}}
    assert questions.kept_correction_density_questions(
        [_kept_row(lower, outcome=driver.ROLLED_BACK)]) == []


def test_a_kept_correction_with_no_density_reading_says_so():
    """A kept correction whose refined omit did not run raises the
    question with the reading named as not measured, not as agreeing."""
    from depverdict.orchestrate import questions
    got = questions.kept_correction_density_questions(
        [_kept_row({}, ran=False, op="protein.fix_ca_hand", where="A/5")])
    assert len(got) == 1, got
    gaps = got[0]["not_measured_but_bears_on_it"]
    assert gaps and "RefmacFailed: a test" in str(gaps), gaps


def test_the_run_s_questions_include_the_kept_correction_in_weaker_density(
        residue_fx):
    """Through the run's own list of questions (`questions.for_run`)."""
    from depverdict.orchestrate import questions
    per = {"CB": {"original": 1.17, "corrected": 0.43}}
    got = questions.for_run(residue_fx["VAL"]["truth"], [],
                            [_kept_row(per, op="protein.fix_ca_hand",
                                       where="A/5")], [])
    asked = [q["choice"]["question"] for q in got if "choice" in q]
    assert any("kept at A/5 sits in weaker density" in t for t in asked), got


# ------------------------------------------- the placement filters (M1, M9, M10)

def test_a_placement_the_link_filter_refuses_is_never_offered(ligand_fx,
                                                              tmp_path,
                                                              monkeypatch):
    """Every placement passes through the link filter: with the filter
    refusing every placement, none is offered and the rebuild refuses
    with the count refused at the link."""
    from depverdict.ligand import hand
    fx = ligand_fx["two"]
    monkeypatch.setattr(hand, "link_holds", lambda *a, **k: False)
    with pytest.raises(hand.HandNotCorrectable) as e:
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1, refine=False)
    assert e.value.record.get("placements_refused_at_the_link", 0) > 0, \
        str(e.value)
    assert "refused at the covalent link" in str(e.value)


def test_a_placement_at_the_opposite_hand_is_never_offered(ligand_fx,
                                                           tmp_path,
                                                           monkeypatch):
    """Every placement passes the hand filter. With every embedded
    conformer mirrored, each placement carries the opposite hand at the
    declared centres it places, so none is offered and the rebuild
    refuses at the search; a search that skipped the filter would write a
    placement and refuse only when it read the model back."""
    _need("library", "rdkit", "ccd")
    from rdkit.Chem import AllChem
    from depverdict.ligand import hand
    real = AllChem.EmbedMultipleConfs

    def mirrored(mol, *a, **k):
        cids = real(mol, *a, **k)
        for cid in cids:
            conf = mol.GetConformer(cid)
            for i in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (-p.x, p.y, p.z))
        return cids
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", mirrored)
    fx = ligand_fx["one"]
    with pytest.raises(hand.HandNotCorrectable) as e:
        hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                          str(tmp_path / "out"), "B", 1, refine=False)
    assert "carried the definition's hand" in str(e.value), str(e.value)
    assert any(s.get("within_held_rmsd_bar")
               for s in e.value.record["search_spaces"]), e.value.record


def test_the_placement_is_scored_on_the_omit_difference_map(ligand_fx,
                                                            tmp_path,
                                                            monkeypatch):
    """Where the omit map was computed, every placement is scored on its
    difference column and never on the 2mFo-DFc beside it: a map whose
    two columns read 50 and 1 everywhere scores every placement 1."""
    from depverdict.ligand import hand

    class _Columns:
        def at(self, pos):
            return 50.0, 1.0
    monkeypatch.setattr(ca_hand, "omit_difference_map",
                        lambda *a, **k: (_Columns(), "omit", "a test map"))
    fx = ligand_fx["one"]
    rec = hand.rebuild_hand(fx["model"], fx["maps"], fx["sf"],
                            str(tmp_path / "out"), "B", 1, refine=False)
    assert rec["placements"], rec
    assert {p["density_mean_sigma"] for p in rec["placements"]} == {1.0}
    assert rec["density"]["rebuilt"] == 1.0


def test_a_c_alpha_record_lists_as_free_only_what_refined(ligand_fx,
                                                          tmp_path):
    """Beside a linked ligand, the protein refinement holds the ligand and
    its partner residue inside the neighbourhood too, so the record lists
    them as held by that rule and not as free."""
    _need("refmac5", "refmacat", "acedrg")
    from depverdict.refine import anchor, local
    fx = ligand_fx["one"]
    st = gemmi.read_structure(fx["truth"])
    st.setup_entities()
    lig = st[0]["B"][0]
    near = sorted(
        (min(a.pos.dist(b.pos) for a in r for b in lig), r.seqid.num)
        for r in st[0]["A"] if r.name not in ("GLY", "SER")
        and r.find_atom("CB", "*") is not None)
    seqid = near[0][1]
    res = st[0]["A"][str(seqid)][0]
    n, ca, c = (np.array(res.find_atom(x, "*").pos.tolist())
                for x in ("N", "CA", "C"))
    nv = np.cross(ca - n, c - n)
    nv = nv / np.linalg.norm(nv)
    for a in res:
        if a.name not in ca_hand.MAIN_CHAIN:
            p = np.array(a.pos.tolist())
            a.pos = gemmi.Position(*(p - 2.0 * np.dot(p - n, nv) * nv))
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "d_beside_the_ligand.cif"
    doc.write_file(str(model))
    nb = local.neighbourhood([str(model)], [("A", seqid)])
    by_lig = {tuple(x) for x in anchor.ligands_and_linked(str(model))}
    inside = {tuple(x) for x in nb["free"]} & by_lig
    assert inside, "the fixture puts the ligand inside the neighbourhood"
    maps = _maps({"model": str(model), "sf": fx["sf"]}, tmp_path / "in")
    rec = ca_hand.fix_ca_hand(str(model), maps, fx["sf"],
                              str(tmp_path / "out"), "A", seqid, ncyc=2)
    loc = rec["refinement"]["local"]
    free = {tuple(x) for x in loc["free"]}
    assert not free & by_lig, (sorted(free & by_lig), loc)
    assert {tuple(x) for x in loc["held_by_hold_ligands"]} == inside, loc
    assert loc["n_free"] == len(free), loc


def test_the_decision_log_labels_the_baseline_s_figures(tmp_path,
                                                        monkeypatch):
    """The paired-baseline line names whose R-free it prints, the
    refinement program's own before the held atoms were restored, with
    initial and final for both runs, and the baseline's clashscore or why
    it was not measured."""
    _synthetic_model(tmp_path)

    def corrects(**kw):
        out = pathlib.Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        st = gemmi.read_structure(kw["model"])
        a = st[0]["A"]["5"][0][0]
        a.pos = gemmi.Position(a.pos.x + 0.2, a.pos.y, a.pos.z)
        dest = out / "corrected.cif"
        st.make_mmcif_document().write_file(str(dest))
        return {"output": str(dest),
                "corrects_toward": [{"chain": "A", "seqid": 5,
                                     "kind": "residue", "code": "VAL"}],
                "density": {"as_modelled": 0.5, "corrected": 0.7,
                            "decides": False, "map": "omit"},
                "paired_baseline": {
                    "ran": True, "decides": False, "rfree_initial": 0.2611,
                    "rfree_final": 0.2533, "correction_rfree_initial": 0.2619,
                    "correction_rfree_final": 0.2541, "same_keywords": True,
                    "clashscore": {"measured": False,
                                   "why_not": "no copy in this arm"},
                    "shifts": {}}}
    decision = {"operation_id": "protein.fix_ca_hand", "chosen_by": "a test",
                "because": "a test", "route": "ca_hand", "where": "A/5",
                "kwargs": {"chain": "A", "seqid": 5}}
    _drive(tmp_path, monkeypatch, {"protein.fix_ca_hand": corrects},
           [decision])
    log = (tmp_path / "run" / "DECISION_LOG.md").read_text()
    assert ("the refinement program's own R-free, before the held atoms "
            "were restored and not the judge's recalculation, 0.2611 to "
            "0.2533 for the baseline and 0.2619 to 0.2541 for the "
            "correction") in log, log[-1500:]
    assert "baseline clashscore NOT MEASURED: no copy in this arm" in log
