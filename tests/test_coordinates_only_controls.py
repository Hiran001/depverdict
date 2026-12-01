# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A coordinates-only refinement holds occupancies, compares every atom it
claims to hold, and gates its comparison on the cycles the program ran; its
parameter comparison is held on both sides of its tolerance and follows a
moved atom of a TLS group; a TLS cycle in the program's log refuses the run;
and the hand question for a ligand the loop tried to rebuild names the
attempt.

Every model is built here from the suite's invented chain; nothing is read
from outside the repository. The refinement arms need refmac5 and report
NOT RUN without it.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil

import gemmi
import pytest

from depverdict import ccp4
from depverdict.refine import refmac

def _library_found():
    """Whether the library these tests read can be chosen, asked the way
    the code under test asks it."""
    from depverdict.geometry import library
    try:
        library.chosen()
        return True
    except library.LibraryUnavailable:
        return False


_NEEDS_LIBRARY = pytest.mark.skipif(
    not _library_found(),
    reason="NOT RUN, not a pass: no CCP4 monomer library is installed")

HERE = pathlib.Path(__file__).resolve().parent


def _need_refmac():
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")


def _fixture(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.residue(tmp_path / "fx", "VAL", 5, turn_deg=120.0)


def _split_into_alternates(model, dest, seqid=3, shift=0.6):
    st = gemmi.read_structure(str(model))
    r = next(r for r in st[0]["A"] if r.seqid.num == seqid)
    atoms = [(a.name, a.element.name, a.pos, a.b_iso) for a in r]
    for name, *_ in atoms:
        r.remove_atom(name, "\0")
    for alt, dx in (("A", 0.0), ("B", shift)):
        for name, el, pos, b in atoms:
            a = gemmi.Atom()
            a.name, a.element = name, gemmi.Element(el)
            a.pos = gemmi.Position(pos.x + dx, pos.y, pos.z)
            a.altloc, a.occ, a.b_iso = alt, 0.5, b
            r.add_atom(a)
    st.setup_entities()
    dest.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(dest))
    return dest


OCCUPANCY_LINES = ["occupancy group id 1 chain A residue 3 alt A",
                   "occupancy group id 2 chain A residue 3 alt B",
                   "occupancy group alts complete 1 2",
                   "occupancy refine"]


def test_the_occupancy_refinement_line_is_taken_out():
    """`occupancy refine` asks the program to refine occupancies, which a
    coordinates-only refinement does not do: it is removed and listed;
    the group definitions, inert without it, stay."""
    kw = list(refmac.DEFAULT_KEYWORDS) + OCCUPANCY_LINES
    got, changed = refmac.positions_only_keywords(kw)
    assert "occupancy refine" not in got, got
    assert "occupancy refine" in changed, changed
    assert OCCUPANCY_LINES[0] in got


def test_a_coordinates_only_run_keeps_every_occupancy(tmp_path):
    """With the depositor's occupancy refinement in the keywords, the
    alternate conformations keep their occupancies."""
    _need_refmac()
    fx = _fixture(tmp_path)
    m = _split_into_alternates(fx["model"], tmp_path / "in" / "alt.cif")
    ran = refmac.run(str(m), fx["sf"], str(tmp_path / "out"),
                     keywords=list(refmac.DEFAULT_KEYWORDS) + OCCUPANCY_LINES,
                     ncyc=3, positions_only=True)
    st = gemmi.read_structure(ran["xyzout"])
    occ = [a.occ for r in st[0]["A"] if r.seqid.num == 3 for a in r]
    assert len(occ) == 8 and all(abs(o - 0.5) < 1e-3 for o in occ), occ


def test_an_occupancy_the_program_changed_refuses_the_model(tmp_path,
                                                             monkeypatch):
    """With the keyword filter bypassed, the comparison of the written
    model refuses the refinement on the occupancies alone."""
    _need_refmac()
    fx = _fixture(tmp_path)
    m = _split_into_alternates(fx["model"], tmp_path / "in" / "alt.cif")
    real = refmac.positions_only_keywords

    def keeps_occupancy(kw):
        got, changed = real([k for k in kw if k != "occupancy refine"])
        return got + ["occupancy refine"], changed
    monkeypatch.setattr(refmac, "positions_only_keywords", keeps_occupancy)
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.run(str(m), fx["sf"], str(tmp_path / "out"),
                   keywords=list(refmac.DEFAULT_KEYWORDS) + OCCUPANCY_LINES,
                   ncyc=3, positions_only=True)
    assert "occupanc" in str(e.value), str(e.value)


@_NEEDS_LIBRARY
def test_a_comparison_that_compared_no_atom_does_not_read_held(tmp_path):
    """An output whose atoms match none of the input's keys establishes
    nothing; it is not held, whatever the B factors."""
    fx = _fixture(tmp_path)
    st = gemmi.read_structure(fx["model"])
    for r in st[0]["A"]:
        for a in r:
            a.b_iso += 40.0
    st[0]["A"].name = "Z"
    st.setup_entities()
    other = tmp_path / "renamed.cif"
    st.make_mmcif_document().write_file(str(other))
    got = refmac.displacement_parameters_held(fx["model"], str(other))
    assert got["held"] is not True, got


def test_the_comparison_runs_when_the_program_ran_cycles(tmp_path):
    """The comparison is gated on the cycles the program runs: with two
    `ncyc` lines the program takes the last, so `ncyc 0` then `ncyc 2`
    refines, and the written model is compared."""
    _need_refmac()
    fx = _fixture(tmp_path)
    kw = [k for k in refmac.DEFAULT_KEYWORDS if not k.startswith("ncyc")]
    ran = refmac.run(fx["model"], fx["sf"], str(tmp_path / "out"),
                     keywords=kw + ["ncyc 0", "ncyc 2"], positions_only=True)
    dp = ran["positions_only"]["displacement_parameters"]
    assert dp.get("held") is True and dp.get("atoms_compared"), dp


# ---------------------------------- the comparison's tolerance, both sides

def _with_b_raised(model, dest, delta, n=1):
    st = gemmi.read_structure(str(model))
    k = 0
    for r in st[0]["A"]:
        for a in r:
            if k < n and not a.is_hydrogen():
                a.b_iso += delta
                k += 1
    st.setup_entities()
    st.make_mmcif_document().write_file(str(dest))
    return dest


@_NEEDS_LIBRARY
def test_the_comparison_refuses_a_b_change_past_its_tolerance(tmp_path):
    """One atom's B raised by 0.1 A^2 (U 1.3e-3) is a change; by 0.01 A^2
    (U 1.3e-4) it is within what the program's rounding leaves. Both sides
    of `POSITIONS_ONLY_U_TOLERANCE` are held here."""
    fx = _fixture(tmp_path)
    big = _with_b_raised(fx["model"], tmp_path / "big.cif", 0.1)
    small = _with_b_raised(fx["model"], tmp_path / "small.cif", 0.01)
    assert refmac.displacement_parameters_held(fx["model"], str(big))[
        "held"] is False
    assert refmac.displacement_parameters_held(fx["model"], str(small))[
        "held"] is True


# ------------------------- a moved atom of a TLS group follows the group

def _tls_with_libration(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "test_tls_restart", HERE / "test_tls_restart.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not (HERE / "synthetic" / "synthetic.cif").is_file():
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")
    from depverdict.refine import tls_restart as tr
    path = m._total_adp_model(tmp_path)
    doc = gemmi.cif.read(path)
    blk = next(b for b in doc if len(b.find_mmcif_category("_atom_site.")))
    g0 = tr.groups_of_block(blk)
    for tag, v in (("L[1][1]", "20.0"), ("L[2][2]", "15.0"),
                   ("L[3][3]", "22.0"), ("S[1][2]", "0.50")):
        blk.find_values(f"_pdbx_refine_tls.{tag}")[0] = v
    g1 = tr.groups_of_block(blk)
    dest = tmp_path / "tls_lib.cif"
    doc.write_file(str(dest))
    st = gemmi.read_structure(str(dest))
    for ch in st[0]:
        for r in ch:
            for a in r:
                if not a.aniso.nonzero():
                    continue
                p = [a.pos.x, a.pos.y, a.pos.z]
                u = np.array([[a.aniso.u11, a.aniso.u12, a.aniso.u13],
                              [a.aniso.u12, a.aniso.u22, a.aniso.u23],
                              [a.aniso.u13, a.aniso.u23, a.aniso.u33]])
                g = tr._group_of(g0, ch.name, r.seqid.num)
                if g is None:
                    continue
                u = u - tr.u_tls(g, p) + tr.u_tls(
                    tr._group_of(g1, ch.name, r.seqid.num), p)
                a.aniso = gemmi.SMat33f(u[0, 0], u[1, 1], u[2, 2],
                                        u[0, 1], u[0, 2], u[1, 2])
                a.b_iso = float(np.trace(u) / 3.0 * 8 * np.pi ** 2)
    doc2 = st.make_mmcif_document()
    src = next(b for b in doc if len(b.find_mmcif_category("_atom_site.")))
    out_blk = doc2[0]
    for cat in ("_pdbx_refine_tls.", "_pdbx_refine_tls_group."):
        t = src.find_mmcif_category(cat)
        if len(t):
            nt = out_blk.init_mmcif_loop(cat, [x[len(cat):] for x in t.tags])
            for row in t:
                nt.add_row([row[i] for i in range(len(t.tags))])
    doc2.write_file(str(dest))
    return str(dest), g1


import numpy as np  # noqa: E402


def test_a_moved_atom_of_a_tls_group_is_compared_at_its_new_position(
        tmp_path):
    """In a group that librates, an atom moved 1.5 A carries the group's
    contribution at its new position: that output holds, and the same
    output with the atom's old record does not."""
    from depverdict.refine import tls_restart as tr
    model, groups = _tls_with_libration(tmp_path)
    assert tr.decompose(model)["holds"] == tr.TOTAL, tr.decompose(model)
    st = gemmi.read_structure(model)
    ch = st[0][0]
    r = ch[len(ch) // 2]
    a = next(x for x in r if x.aniso.nonzero())
    g = tr._group_of(groups, ch.name, r.seqid.num)
    old = [a.pos.x, a.pos.y, a.pos.z]
    new = [old[0] + 1.5, old[1], old[2]]
    u0 = np.array([[a.aniso.u11, a.aniso.u12, a.aniso.u13],
                   [a.aniso.u12, a.aniso.u22, a.aniso.u23],
                   [a.aniso.u13, a.aniso.u23, a.aniso.u33]])
    followed = u0 - tr.u_tls(g, old) + tr.u_tls(g, new)
    assert np.abs(followed - u0).max() > 5e-3, "the group must librate"
    doc = gemmi.cif.read(model)

    def write(u, name):
        s2 = gemmi.read_structure(model)
        b = next(x for x in s2[0][0][len(ch) // 2] if x.name == a.name)
        b.pos = gemmi.Position(*new)
        b.aniso = gemmi.SMat33f(u[0, 0], u[1, 1], u[2, 2],
                                u[0, 1], u[0, 2], u[1, 2])
        b.b_iso = float(np.trace(u) / 3.0 * 8 * np.pi ** 2)
        d2 = s2.make_mmcif_document()
        src = next(x for x in doc if len(x.find_mmcif_category("_atom_site.")))
        for cat in ("_pdbx_refine_tls.", "_pdbx_refine_tls_group."):
            t = src.find_mmcif_category(cat)
            if len(t):
                nt = d2[0].init_mmcif_loop(cat, [x[len(cat):] for x in t.tags])
                for row in t:
                    nt.add_row([row[i] for i in range(len(t.tags))])
        p = tmp_path / name
        d2.write_file(str(p))
        return str(p)
    good = write(followed, "followed.cif")
    stale = write(u0, "stale.cif")
    got = refmac.displacement_parameters_held(model, good)
    assert got["held"] is True, got
    assert refmac.displacement_parameters_held(model, stale)["held"] is False


# -------------- a rolled-back ligand hand rebuild is named in its question

@_NEEDS_LIBRARY
def test_a_rolled_back_ligand_rebuild_is_named_in_the_hand_question(
        tmp_path):
    """The hand question for a named component the loop tried to rebuild
    and rolled back states the attempt, its outcome and the reason, as the
    C-alpha question does (`ca_hand_questions`): the depositor otherwise
    reads a default of "rebuild" with no word that the rebuild was made,
    judged and rolled back."""
    pytest.importorskip("rdkit", reason="NOT RUN, not a pass: RDKit")
    from depverdict.ligand import ccd
    from depverdict.orchestrate import driver, questions
    try:
        if "AIX" not in ccd.shared():
            pytest.skip("NOT RUN, not a pass: no AIX in the dictionary")
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no dictionary ({exc})")
    spec = importlib.util.spec_from_file_location(
        "make_hand_fixture", HERE / "make_hand_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    fx = m.ligand(tmp_path / "fx", invert=("C14",), reflect={"C14": "N1"})
    why = ("clashscore, corrected model against its paired twin 3.10 -> "
           "4.30 (+1.20, bar 1.0)")
    from depverdict.refine import local
    rows = [{"iteration": 4, "outcome": driver.ROLLED_BACK, "why": why,
             "decision": {"operation_id": "ligand.rebuild_hand",
                          "where": "B/1"},
             "verdict": {"failed_criteria": ["clashscore_against_twin"]},
             "density_reported": {
                 "ran": True, "decides": False,
                 "definition": local.REFINED_OMIT_DEFINITION,
                 "per_atom": {"C14": {"original": 1.17, "corrected": 0.43},
                              "N1": {"original": 0.29,
                                     "corrected": float("nan")}}},
             "paired_twin": {"measured": True, "contacts": {
                 "listed": True, "net_against_twin": 1,
                 "added_against_twin": [
                     {"atoms": ["A/9 LEU CD1", "B/1 AIX C14"],
                      "overlap_A": 0.436}],
                 "gone_against_twin": []}}}]
    got = questions.for_run(fx["model"], None, rows, [],
                            ligand_identity={"B/1": "AIX"})
    hand = [q for q in got
            if "hand" in str(q).lower() and "B/1" in str(q)]
    assert hand, [str(q)[:200] for q in got]
    text = str(hand[0])
    assert "rebuild_hand" in text and "ROLLED_BACK" in text, text[:1500]
    assert "+1.20" in text, text[:1500]
    # The contacts it added against its twin, from MolProbity's own list.
    assert "A/9 LEU CD1 - B/1 AIX C14 0.436" in text, text[:3000]
    # The refined omit reading per atom, and the unread one named.
    labels = {f["label"]: f["value"] for f in hand[0]["choice"]["facts"]}
    assert labels["refined omit density at C14, corrected position, "
                  "cycle 4 (sigma)"] == 0.43, labels
    assert "N1 corrected" in str(
        hand[0]["choice"]["not_measured_but_bears_on_it"])
    # Tried at the site: not "was not recoded", and the rebuild left is by
    # hand.
    assert "was not recoded" not in text
    assert "by hand: the decision loop's ligand.rebuild_hand was tried" \
        in text


# ------------------------- a TLS cycle the program reports refuses the run

def test_a_tls_cycle_in_the_log_refuses_a_coordinates_only_run(tmp_path,
                                                                 monkeypatch):
    """With a TLS cycle forced past the keyword rewrite, the program's own
    log reports it and the run is refused on that alone: on this model the
    tensors move by no more than the comparison's tolerance, so the log is
    the only witness."""
    _need_refmac()
    spec = importlib.util.spec_from_file_location(
        "test_tls_restart", HERE / "test_tls_restart.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not (HERE / "synthetic" / "synthetic.cif").is_file():
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")
    (tmp_path / "in").mkdir()
    model = m._total_adp_model(tmp_path / "in")
    real = refmac.positions_only_keywords
    monkeypatch.setattr(refmac, "positions_only_keywords",
                        lambda kw: (real(kw)[0] + ["refi tlsc 3"],
                                    real(kw)[1]))
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.run(model, str(HERE / "synthetic" / "synthetic.mtz"),
                   str(tmp_path / "out"), ncyc=2, positions_only=True)
    assert "TLS refinement cycle" in str(e.value), str(e.value)
