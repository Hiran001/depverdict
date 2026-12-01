#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `ligand.chirality`: what it excludes and what it still catches.

The dictionary declares a stereocentre at a terminal phosphate phosphorus
whose two oxygens its own connectivity makes interchangeable, so the sign
of the chiral volume there reports which of two arbitrary names the
depositor wrote first. Comparing such centres gives 8 rows in 2 of 59 real
deposited entries, all false: exchanging the names O1P and O2P in the model
alone flips the sign and makes all eight agree. Dictionary-wide, 1,177 of
83,943 declared centres are of that kind, and the check excludes them.

The exclusion is paired with a genuine centre, deliberately inverted, which
still fires. That is arm `a_genuine_centre_still_fires`. It distinguishes a
precondition that silences a false row from a comparison that is switched
off, and without it the suite would pass with the comparison removed.

Every arm is paired. The pseudo-centre is silent and the genuine centre
fires; the planar branch fires on a planted centre and a tetrahedral centre
does not; a flat reference conformer gives no verdict and does not suppress
the model-side planarity finding.

Run: ./.venv/bin/python tests/test_chirality_narrowing.py
Exit 0 every arm that could run passed, 1 one failed, 2 nothing ran.
"""
from __future__ import annotations

import json
import os as _os
import pathlib
import statistics
import sys as _sys
import tempfile

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import gemmi                                                # noqa: E402

import depverdict.run as R                                    # noqa: E402
from check_source import severities_emitted                  # noqa: E402
from cannot_run import not_run, skip_types               # noqa: E402
from cohort_record import capped_reason                      # noqa: E402
from depverdict.checks import ligand as L                      # noqa: E402
from depverdict.checks.registry import Context                 # noqa: E402
from depverdict.diagnose import valreport_rows as VR           # noqa: E402
from depverdict.ligand import ccd as ccdmod                    # noqa: E402
from depverdict.ligand import graph as gr                      # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"
VALREP = ROOT / "bench" / "downloads" / "valreports_cohort"

#: The published figure the borrowed bar rests on: the help states the
#: chiral volume of an amino-acid Calpha as 2.6 or -2.6 cubic Angstrom.
PUBLISHED_CA_VOLUME = 2.6


class NotRun(Exception):
    """An input this arm needs is absent, so it established nothing."""


def not_run_(reason: str):
    """This file's reason, through the one shared helper.

    Skips under pytest and raises NotRun for this file's own
    runner, so a machine lacking the dictionary or a cohort file
    reports NOT RUN and not a failure.
    """
    not_run(reason, NotRun)
def _ccd():
    try:
        return ccdmod.shared()
    except ccdmod.CCDNotFound as e:
        not_run_(f"no Chemical Component Dictionary: {e}")


def _model_from_conformer(code: str, move=None):
    """A model graph built from the component's own conformer.

    The model and the reference then agree by construction, so any
    disagreement an arm produces comes from what that arm did and from
    nothing else. `move` is a hook that edits the coordinate dict first.
    """
    comp = _ccd().get(code)
    assert comp is not None, code
    ideal = comp.ideal_coords()
    pos = dict(ideal)
    if move is not None:
        move(comp, pos)
    names = sorted(pos)
    els = [comp.element_of(n) for n in names]
    g = gr.graph_from_positions(names, els, [pos[n] for n in names],
                                source="model")
    return comp, ideal, g


def _row(rows, atom):
    got = [r for r in rows if r["atom"] == atom]
    assert len(got) == 1, (atom, [r["atom"] for r in rows])
    return got[0]


# --------------------------------------------------------------- the arms

def test_a_pseudo_centre_is_silent_and_names_the_pair():
    """FAD P: the dictionary declares it and its own connectivity denies it."""
    comp, ideal, g = _model_from_conformer("FAD")
    rows, cov = gr.chirality_rows(g, comp, ideal)
    p = _row(rows, "P")
    assert p["verdict"] == gr.NOT_A_STEREOCENTRE, p
    assert p["interchangeable_substituents"] == ["O1P/O2P"], p
    assert p["inverted"] is False and p["near_planar"] is False, p
    pa = _row(rows, "PA")
    assert pa["verdict"] == gr.NOT_A_STEREOCENTRE, pa
    assert cov["unmeasured"], cov
    return (f"P -> {p['verdict']} naming {p['interchangeable_substituents']}, "
            f"PA likewise, and both are counted as unmeasured")


def test_a_genuine_centre_still_fires():
    """The negative control for the exclusion.

    FAD C3B is a centre the orbit test calls distinguishable. Exchanging
    the positions of two of its distinguishable substituents inverts the
    configuration exactly, and the check still reports it. The arm fails
    with the sign comparison removed, and with the precondition applied
    to the whole instance instead of to the centre.
    """
    moved = []

    def swap(comp, pos):
        adj = {}
        for b in comp.bonds:
            adj.setdefault(b.a, set()).add(b.b)
            adj.setdefault(b.b, set()).add(b.a)
        nbrs = sorted(n for n in adj["C3B"] if n in pos)
        a, b = nbrs[0], nbrs[1]
        pos[a], pos[b] = pos[b], pos[a]
        moved.extend([a, b])

    comp, ideal, g = _model_from_conformer("FAD", move=swap)
    rows, _cov = gr.chirality_rows(g, comp, ideal)
    r = _row(rows, "C3B")
    assert r["verdict"] == gr.INVERTED, r
    assert r["inverted"] is True, r
    assert r["chiral_volume_model_A3"] * r["chiral_volume_ccd_A3"] < 0, r
    # The plant is local. Every declared centre whose own neighbours
    # were not among the two atoms exchanged still agrees, so the arm
    # demonstrates one inversion and not a whole-molecule mirror.
    adj = {}
    for b in comp.bonds:
        adj.setdefault(b.a, set()).add(b.b)
        adj.setdefault(b.b, set()).add(b.a)
    untouched = [x for x in rows
                 if x["atom"] != "C3B"
                 and not ({x["atom"]} | adj.get(x["atom"], set()))
                 & set(moved)]
    assert untouched, [x["atom"] for x in rows]
    assert all(x["verdict"] in (gr.AGREES, gr.NOT_A_STEREOCENTRE)
               for x in untouched), \
        [(x["atom"], x["verdict"]) for x in untouched]
    return (f"C3B -> {r['verdict']} ({r['chiral_volume_model_A3']} against "
            f"{r['chiral_volume_ccd_A3']}) after exchanging {moved}; "
            f"{len(untouched)} centre(s) away from the plant unchanged")


def test_the_planar_branch_fires_on_demand():
    """It fires on 0 of 200 released entries, so it needs a plant."""
    def flatten(comp, pos):
        adj = {}
        for b in comp.bonds:
            adj.setdefault(b.a, set()).add(b.b)
            adj.setdefault(b.b, set()).add(b.a)
        trio = sorted(n for n in adj["C3B"] if n in pos)[:3]
        pos["C3B"] = tuple(
            sum(pos[n][i] for n in trio) / 3.0 for i in range(3))

    comp, ideal, g = _model_from_conformer("FAD", move=flatten)
    rows, cov = gr.chirality_rows(g, comp, ideal)
    r = _row(rows, "C3B")
    assert r["verdict"] == gr.PLANAR_IN_MODEL, r
    assert abs(r["chiral_volume_model_A3"]) < gr.PLANAR_BAR_A3, r
    assert r["near_planar"] is True and r["inverted"] is False, r
    assert cov["outliers"] >= 1, cov
    return (f"C3B at the centroid of its trio -> {r['verdict']} "
            f"({r['chiral_volume_model_A3']} A^3, bar {gr.PLANAR_BAR_A3})")


def test_a_flat_reference_gives_no_verdict_and_suppresses_nothing():
    """The dictionary's own flat conformer is a fact about the dictionary.

    188 declared centres over 128 codes have one. The arm is paired
    because the two halves are different claims. Where the model is flat
    too, the model side decides and the finding is about this model's
    geometry. Where the model is tetrahedral and only the reference is
    flat, there is no verdict, because the dictionary's sign carries no
    configuration to compare against. The two are separate verdicts, so
    a flat reference does not silence a model-side finding.
    """
    ccd = _ccd()
    code = centre = None
    for cand in ("1R6", "357", "A1AO0"):
        comp = ccd.get(cand)
        if comp is None:
            continue
        ideal = comp.ideal_coords()
        g = _model_from_conformer(cand)[2]
        rows, _cov = gr.chirality_rows(g, comp, ideal)
        flat = [r for r in rows
                if abs(r["chiral_volume_ccd_A3"]) < gr.PLANAR_BAR_A3]
        if flat:
            code, centre = cand, flat[0]["atom"]
            break
    if code is None:
        not_run_("no probed component has a flat reference conformer "
                     "in this dictionary copy")
    comp, ideal, g = _model_from_conformer(code)
    rows, _cov = gr.chirality_rows(g, comp, ideal)
    same = _row(rows, centre)
    assert same["verdict"] == gr.PLANAR_IN_MODEL, same

    def lift(comp, pos):
        # A neighbour moves, not the centre. Bonds in the model graph are
        # perceived from distance, so moving the centre itself out of
        # reach of its neighbours leaves it with fewer than three and the
        # row disappears instead of changing verdict.
        adj = {}
        for b in comp.bonds:
            adj.setdefault(b.a, set()).add(b.b)
            adj.setdefault(b.b, set()).add(b.a)
        nb = sorted(n for n in adj[centre] if n in pos)[0]
        x, y, z = pos[nb]
        pos[nb] = (x, y, z + 0.9)

    comp2, ideal2, g2 = _model_from_conformer(code, move=lift)
    rows2, _cov2 = gr.chirality_rows(g2, comp2, ideal2)
    moved = _row(rows2, centre)
    assert moved["verdict"] == gr.NO_VERDICT_REFERENCE_FLAT, moved
    assert moved["inverted"] is False and moved["near_planar"] is False, \
        moved
    import inspect
    src = inspect.getsource(gr.chirality_rows)
    assert "abs(v_model) < planar_bar" in src, src[:200]
    assert "abs(v_ref) < planar_bar" in src, src[:200]
    assert src.index("abs(v_model) < planar_bar") < \
        src.index("abs(v_ref) < planar_bar"), (
        "the model side must be tested FIRST, or a flat reference "
        "conformer silences a finding about the model")
    return (f"{code} {centre}: flat in both -> {same['verdict']}; "
            f"lifted 2 A out of plane -> {moved['verdict']}")


def test_the_check_is_silent_with_no_ligand_and_says_so():
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    ctx = Context(model_path="empty.cif", st=st, cif=None)
    assert L.chirality(ctx) == [], L.chirality(ctx)
    src = (ROOT / "depverdict" / "checks" / "ligand.py").read_text()
    assert "ON NOTHING, three different states" in src, \
        "the three empty inputs are not declared in the check's source"
    return "no ligand instance -> no finding, and the source declares it"


def test_no_dictionary_is_unchecked_rather_than_a_pass():
    """With no dictionary reachable the check returns one UNCHECKED finding."""
    saved = dict(_os.environ)
    saved_cand = ccdmod.ccd_candidates
    saved_shared = getattr(ccdmod, "_SHARED", None)
    try:
        ccdmod.ccd_candidates = lambda: []
        if hasattr(ccdmod, "_SHARED"):
            ccdmod._SHARED = None
        _os.environ.pop("DEPVERDICT_CCD", None)
        _os.environ.pop("CCP4", None)
        st = gemmi.Structure()
        st.add_model(gemmi.Model("1"))
        ch = st[0].add_chain(gemmi.Chain("A"))
        res = gemmi.Residue()
        res.name = "ATP"
        res.seqid = gemmi.SeqId("1")
        res.het_flag = "H"
        atom = gemmi.Atom()
        atom.name = "PA"
        atom.element = gemmi.Element("P")
        atom.pos = gemmi.Position(0, 0, 0)
        res.add_atom(atom)
        ch.add_residue(res)
        ctx = Context(model_path="noccd.cif", st=st, cif=None)
        got = L.chirality(ctx)
    finally:
        ccdmod.ccd_candidates = saved_cand
        if hasattr(ccdmod, "_SHARED"):
            ccdmod._SHARED = saved_shared
        _os.environ.clear()
        _os.environ.update(saved)
    assert len(got) == 1 and got[0].severity == "UNCHECKED", \
        [(f.severity, f.summary) for f in got]
    assert "No conclusion about the ligands" in got[0].evidence, got[0]
    return "no dictionary -> one UNCHECKED finding, not silence"


def test_the_scale_anchor_the_borrowed_bar_rests_on():
    """The quantity must reproduce the archive's own published figure.

    The help states an amino-acid Calpha at 2.6 or -2.6 cubic Angstrom. If
    this ever fails, the 0.7 planarity bar may not be borrowed from the
    same document, because the quantity being measured is not the one the
    document describes.
    """
    p = COHORT / "1A0L.cif"
    if not p.exists():
        not_run_(f"{p} is absent")
    st = gemmi.read_structure(str(p))
    vols = []
    for ch in st[0]:
        for res in ch:
            want = {}
            for a in res:
                if a.name in ("N", "CA", "C", "CB"):
                    want[a.name] = (a.pos.x, a.pos.y, a.pos.z)
            if len(want) == 4:
                vols.append(gr._signed_volume(
                    want["CA"], want["N"], want["C"], want["CB"]))
    assert len(vols) > 100, len(vols)
    med = statistics.median(vols)
    assert abs(abs(med) - PUBLISHED_CA_VOLUME) < 0.3, med
    assert sum(1 for v in vols if abs(v) > 1.5) > 0.95 * len(vols), (
        "most Calpha volumes must be well past the planarity bar")
    return (f"{len(vols)} Calpha sets, median {med:+.3f} A^3 against the "
            f"published {PUBLISHED_CA_VOLUME}")


def test_the_coverage_companion_prints_the_archives_four_numbers():
    """outliers / analysed / observed / defined, and UNCHECKED at zero."""
    _ccd()        # NOT RUN rather than a false zero where there is none
    cands = [ROOT / "corpus" / "obsolete" / "files" / "4D93.cif",
             COHORT / "1LDP.cif", COHORT / "2JID.cif"]
    p = next((q for q in cands if q.exists()), None)
    if p is None:
        not_run_(f"none of {[str(q) for q in cands]} is present")
    fs = L.chirality(R.build_context(str(p)))
    cov = [f for f in fs if f.summary.startswith("chirality coverage")]
    assert len(cov) == 1, [f.summary for f in fs]
    for word in ("outlier(s) of", "analysed", "observed in the "
                 "coordinates", "defined in the chemical component "
                 "dictionary"):
        assert word in cov[0].summary, (word, cov[0].summary)
    assert "fewer than three bonded heavy neighbours" in cov[0].evidence, \
        cov[0].evidence
    return cov[0].summary


def test_the_archives_own_chirality_verdict_reaches_a_row():
    """The report carries WRONG HAND and PLANAR; both must arrive typed."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<wwPDB-validation-information>
 <Entry pdbid="test" PDB-resolution="1.50"/>
 <ModelledSubgroup chain="A" resnum="1" resname="NAG" altcode=" "
   icode=" " model="1" said="A" ent="1" seq="1">
  <chiral-outlier atom="C1" problem="WRONG HAND"/>
 </ModelledSubgroup>
 <ModelledSubgroup chain="A" resnum="2" resname="SER" altcode=" "
   icode=" " model="1" said="A" ent="1" seq="2">
  <chiral-outlier atom="CA" problem="PLANAR"/>
 </ModelledSubgroup>
 <ModelledSubgroup chain="A" resnum="3" resname="ALA" altcode=" "
   icode=" " model="1" said="A" ent="1" seq="3"/>
</wwPDB-validation-information>
"""
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "v.xml"
        p.write_text(xml)
        rows = VR.rows(str(p))["rows"]["value"]
        # The negative: with the elements removed, no row carries one.
        q = pathlib.Path(t) / "clean.xml"
        q.write_text("\n".join(ln for ln in xml.splitlines()
                               if "chiral-outlier" not in ln))
        clean = VR.rows(str(q))["rows"]["value"]
    got = [(r["resname"], c["atom"], c["problem"])
           for r in rows for c in r["chirality_outliers"]]
    assert got == [("NAG", "C1", "WRONG HAND"),
                   ("SER", "CA", "PLANAR")], got
    assert sum(r["n_chirality_outliers"] for r in rows) == 2, rows
    assert sum(r["n_chirality_outliers"] for r in clean) == 0, clean
    assert all("ligRSRZ" in r["absent"] for r in rows), rows[0]["absent"]
    return (f"{got} reach rows; with the elements removed the count is 0, "
            f"and `ligRSRZ` is named as absent rather than unmapped")


def test_the_cohort_accuses_only_what_the_archive_also_flags():
    """0 false positives of 200, and every miss is in a declared exclusion.

    The standard is outside this package's computation: the wwPDB
    validation report for each entry, which carries the archive's own
    `chiral-outlier` elements.
    """
    rec = ROOT / "bench" / "criteria_checks_cohort.json"
    if not rec.exists():
        not_run_(f"{rec} is absent; run "
                     f"bench/measure_criteria_checks_cohort.py")
    if not VALREP.is_dir():
        not_run_(f"{VALREP} is absent")
    data = json.loads(rec.read_text())
    # A capped record cannot carry this claim. A record written with
    # `--limit` covers part of the cohort, so an entry the archive flags
    # and the record omits would read as a miss. A capped record is
    # reported as NOT RUN with the reason. The rule is in
    # tests/cohort_record.py.
    why = capped_reason(data, rec)
    if why:
        not_run_(why)
    accused = {e["entry"] for e in data["entries"]
               if e["ligand_chirality"]["warnings"]}
    flagged, polymer_only, anomeric_only = set(), set(), set()
    AA = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
          "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
          "TYR", "VAL", "MSE"}
    for p in sorted(VALREP.glob("*_validation.xml")):
        txt = p.read_text(errors="replace")
        if "<chiral-outlier" not in txt:
            continue
        entry = p.name.split("_")[0].upper()
        rows = VR.rows(str(p))["rows"]["value"]
        hits = [(r["resname"], c["atom"]) for r in rows
                for c in r["chirality_outliers"]]
        flagged.add(entry)
        if all(n in AA for n, _a in hits):
            polymer_only.add(entry)
        elif all(a in ("C1", "NA") for _n, a in hits):
            anomeric_only.add(entry)
    assert flagged, "no archive report carries a chiral-outlier"
    false_positives = sorted(accused - flagged)
    assert not false_positives, (
        f"{false_positives} are accused here and carry no chiral-outlier "
        f"in their own archive validation report")
    missed = flagged - accused
    unexplained = sorted(missed - polymer_only - anomeric_only)
    assert not unexplained, (
        f"{unexplained} are flagged by the archive and missed here for a "
        f"reason this control cannot name")
    return (f"accused {len(accused)} of 200, every one also flagged by its "
            f"own archive report; the archive flags {len(flagged)}, and "
            f"the {len(missed)} not reached are "
            f"{len(polymer_only & missed)} polymer-residue and "
            f"{len(anomeric_only & missed)} anomeric or metal-centre "
            f"entries, both declared holes")


def test_no_arm_of_this_check_is_a_blocker():
    got = severities_emitted(L.chirality)
    assert got == {"WARNING", "UNCHECKED", "INFO"}, sorted(got)
    assert "BLOCKER" not in got, sorted(got)
    return (f"the check builds findings at {sorted(got)}; the archive "
            f"releases 12 of 200 entries carrying a chirality outlier, so "
            f"a BLOCKER would assert OneDep rejects what it has accepted")


ARMS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


_SKIPS = skip_types(NotRun)


def main() -> int:
    ran = passed = 0
    notrun, failed = [], []
    for fn in ARMS:
        name = fn.__name__[5:].replace("_", " ")
        try:
            detail = fn()
        # `_SKIPS` and not `NotRun` alone. Under pytest the signal is
        # _pytest.outcomes.Skipped, which derives from BaseException,
        # so a clause naming only NotRun would let it end the suite
        # in place of a NOT RUN line.
        except _SKIPS as e:
            notrun.append(name)
            print(f"  NOT RUN  {name}\n             {e}")
            continue
        except AssertionError as e:
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             {e}")
            continue
        except Exception as e:                              # noqa: BLE001
            # A control that raised did not pass. It is reported as a
            # failure with its exception, so the suite still prints its
            # summary.
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             raised "
                  f"{type(e).__name__}: {e}")
            continue
        ran += 1
        passed += 1
        print(f"  PASS     {name}\n             {detail}")
    print(f"\n  {passed} of {ran} arms that could run passed; "
          f"{len(notrun)} could not run")
    print("  WHAT THIS DOES NOT CHECK: the anomeric carbon, whose third "
          "substituent lies in the next residue and which a per-residue "
          "graph cannot reach; polymer residues, which this check does "
          "not cover at all; and whether a centre the archive does NOT "
          "flag is correct, which no reconstruction can establish.")
    if failed:
        return 1
    if not ran:
        print("  NOT A PASS: no arm ran, so nothing was established.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
