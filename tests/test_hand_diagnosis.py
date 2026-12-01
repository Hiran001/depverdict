#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The enantiomorph diagnosis answers only what its witnesses support.

The controls cover the following. The derivation of an enantiomorphic pair
from a group's own operations, over the whole installed space-group table and
against a pair the International Tables name. The four relations two
declarations can stand in. The asymmetric-unit reading that decides a relabel
from a reindex, and the columns a relabel does not correct. The reflection
relabel and the change-of-hand transformation, each required to change what
it claims to change and nothing else. The chiral-volume statistic read out of
a refinement log, including the section a row belongs to. The chirality
witness's own control, in both directions. Every verdict branch. The
refinement path end to end on a fixture built here, where the answer is an
input.

An arm that cannot run reports it. The refinement arm needs CCP4 and is
reported as NOT RUN where there is none, which is neither a pass nor a
failure. No other arm needs anything beyond the repository.

Scope: no arm measures a real crystal. The repository carries no structure
in an enantiomorphic space group, so the fixture below is built from the
synthetic fragment and its amplitudes are calculated from it rather than
observed. A measurement against observed data is a separate run against
files that are not in the repository.

The synthetic fragment carries the protein chirality. Its improper torsion
N-CA-C-CB is negative at every residue, the sign refined protein models
have, and the monomer library puts none of its chiral centres past the
outlier cutoff. The inverted arm is built by mirroring it, and which of the
two the library prefers is measured rather than assumed.
"""
from __future__ import annotations

import json
import math
import pathlib
import tempfile

import gemmi
import numpy as np
import pytest

from depverdict.diagnose import hand

HERE = pathlib.Path(__file__).resolve().parent
SYNTHETIC = HERE / "synthetic" / "synthetic.cif"
DEG = 180.0 / math.pi


# --------------------------------------------------------------- helpers

def _tmp(prefix: str) -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp(prefix=prefix))


def _mirror(src, dest, hm: str) -> int:
    """Negate every fractional coordinate, independently of the module.

    The module's own transformation is compared against this, so the two are
    separate implementations of the same operation rather than one checking
    itself.
    """
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    n = 0
    for model in st:
        for ch in model:
            for res in ch:
                for at in res:
                    f = st.cell.fractionalize(at.pos)
                    at.pos = st.cell.orthogonalize(
                        gemmi.Fractional(-f.x, -f.y, -f.z))
                    n += 1
    st.spacegroup_hm = hm
    st.setup_cell_images()
    st.make_mmcif_document().write_file(str(dest))
    return n


def _improper_signs(path) -> dict:
    """The sign distribution of N-CA-C-CB, as a relative reading.

    This says whether two models are mirror images of each other. It does not
    label L or D: that label comes from the monomer library, which is
    external to both. Residues missing any of the four atoms are counted, not
    skipped.
    """
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = {"positive": 0, "negative": 0, "unmeasurable": 0}
    for ch in st[0]:
        for res in ch:
            info = gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid():
                continue
            got = {n: res.find_atom(n, "*") for n in ("N", "CA", "C", "CB")}
            if any(a is None for a in got.values()):
                out["unmeasurable"] += 1
                continue
            d = gemmi.calculate_dihedral(*(got[n].pos for n in
                                           ("N", "CA", "C", "CB"))) * DEG
            out["positive" if d > 0 else "negative"] += 1
    out["measured"] = out["positive"] + out["negative"]
    return out


def _mtz_object(hm: str, cell, rows, labels=(("F", "F"), ("SIGF", "Q"))):
    """A small MTZ in memory, with the given rows."""
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup(hm)
    m.cell = cell
    m.add_dataset("controlled")
    for lab, typ in labels:
        m.add_column(lab, typ)
    m.set_data(np.array(rows, dtype="float32")
               if rows else np.zeros((0, 3 + len(labels)), dtype="float32"))
    return m


def _mtz(hm: str, cell, rows, labels=(("F", "F"), ("SIGF", "Q"))):
    """The same, written to a temporary file.

    A file holding no reflection is not available: the library refuses to
    read one back, so the empty-input arm uses `_mtz_object` and the
    function that takes an object.
    """
    assert rows, ("an MTZ holding no reflection cannot be written and read "
                  "back by this library; use _mtz_object")
    d = _tmp("hand_mtz_") / "controlled.mtz"
    _mtz_object(hm, cell, rows, labels).write_to_file(str(d))
    return d


LOG_CUTOFF = "Chiral volume outliers 10.000"
LOG_CENTRES = ("Chiral centres: refined atoms                   "
               "{n}     {rms}     {sigma}")
LOG_RMS = "     Rms ChirVolume    {rms}   {rms}"
LOG_ROW = ("A     21 ILE CA    mod.=  -2.57 id.=   2.60 "
           "dev=  5.168 sig.=  0.200")


def _log(n_centres=666, rms="0.1075", sigma="0.200", chiral_rows=0,
         vdw_rows=0, with_rms=True, with_centres=True) -> pathlib.Path:
    """A refinement log carrying the lines the chirality witness reads."""
    lines = ["Sigma cutoffs for printing out outliers", LOG_CUTOFF, ""]
    if with_centres:
        lines.append(LOG_CENTRES.format(n=n_centres, rms=rms, sigma=sigma))
    if with_rms:
        lines.append(LOG_RMS.format(rms=rms))
    if chiral_rows:
        lines += ["    ****      Chiral volume outliers      ****", ""]
        lines += [LOG_ROW] * chiral_rows
    if vdw_rows:
        lines += ["    ****           VDW outliers           ****", ""]
        lines += [LOG_ROW] * vdw_rows
    d = _tmp("hand_log_") / "refmac.log"
    d.write_text("\n".join(lines) + "\n")
    return d


def _chir(frac, rms, n=666, sigma=0.2):
    """A chirality reading as `chirality_from_log` returns one."""
    rows = int(round(frac * n))
    return {"status": "MEASURED", "rms_chiral_volume": rms,
            "restraint_sigma": sigma, "n_centres": n,
            "sigma_from_target": round(rms / sigma, 2),
            "n_chiral_volume_outlier_rows": rows,
            "outlier_sigma_cutoff": 10.0,
            "wrong_sign_fraction": round(rows / n, 4),
            "wrong_sign_fraction_is": f"{rows} of {n}",
            "chiral_outlier_example": LOG_ROW if rows else None,
            "n_vdw_outlier_rows": 0, "log": "controlled"}


# ------------------------------------------------ witness 1: the pair

def test_the_pair_the_international_tables_name_is_derived():
    """P 41 21 2 and P 43 21 2, against a fact from outside the table.

    The derivation is computed from the operations, so this compares it with
    a specimen whose answer comes from the International Tables rather than
    from the same file the derivation reads.
    """
    e = hand.enantiomorph(gemmi.SpaceGroup("P 43 21 2"))
    assert e["has_partner"] is True, e
    assert e["partner"] == "P 41 21 2" and e["partner_number"] == 92, e
    assert e["how"].startswith("the group's own operations"), e


@pytest.mark.parametrize("name", ["P 21 21 21", "C 1 2 1", "P 1", "P 21"])
def test_a_group_with_no_enantiomorph_says_so(name):
    """The other end. A derivation that always found a partner would pass
    the case above."""
    e = hand.enantiomorph(gemmi.find_spacegroup_by_name(name))
    assert e["has_partner"] is False, e
    assert "same group" in e["why"] or "no group" in e["why"], e


def test_every_derived_pair_satisfies_the_definition(capsys):
    """Over the whole table, with the denominator printed.

    Each pair must share its rotation parts and its Laue class, differ as
    operator sets, be Sohncke, and be an involution. A pair failing any of
    those is not a pair however the lookup came out.
    """
    t = hand.pair_table()
    assert t["n_settings_examined"] > 0, (
        "NOT A PASS: the space-group table yielded no setting, so nothing "
        "was derived")
    for pair in t["pairs"]:
        a, b = (gemmi.SpaceGroup(n) for n in pair["numbers"])
        ea, eb = hand.enantiomorph(a), hand.enantiomorph(b)
        assert ea["partner_number"] == b.number, (pair, ea)
        assert eb["partner_number"] == a.number, (pair, eb)
        for rec in (ea, eb):
            assert all(rec["checks"].values()), (pair, rec["checks"])
    with capsys.disabled():
        print(f"\n  {t['n_pairs']} enantiomorphic pairs derived from "
              f"{t['n_settings_examined']} settings in the gemmi "
              f"{t['gemmi_version']} table, "
              f"{t['n_settings_flagged_enantiomorphic']} of which carry the "
              f"table's own flag; unresolved {len(t['unresolved'])}")


def test_the_derivation_agrees_with_the_tabulated_flag():
    """A consistency check and not an external one: the operations and the
    flag come from one bundled table. A disagreement is a fault in this
    installation rather than a fact about the world.

    Both directions can fail, which is why the derivation does not require
    the flag. A group the flag names and the operations cannot resolve to a
    pair is listed as unresolved; a pair the operations give whose members
    the flag does not name is listed as derived but not flagged. Were the
    flag a precondition of the derivation, the second list would be empty by
    construction and this arm would measure only the first.
    """
    t = hand.pair_table()
    assert t["unresolved"] == [], t["unresolved"]
    assert t["derived_but_not_flagged"] == [], t["derived_but_not_flagged"]
    flagged = {sg.number for sg in gemmi.spacegroup_table()
               if sg.is_enantiomorphic()}
    derived = {n for p in t["pairs"] for n in p["numbers"]}
    assert derived == flagged, {"only_derived": sorted(derived - flagged),
                                "only_flagged": sorted(flagged - derived)}


def test_a_candidate_that_fails_a_definitional_check_is_refused(monkeypatch):
    """The negative control for witness 1. A lookup returning a group that is
    not a valid partner is rejected with the failed checks named, so the
    partner reported is one the operations confirm and not only one the
    lookup returned."""
    monkeypatch.setattr(gemmi, "find_spacegroup_by_ops",
                        lambda ops: gemmi.SpaceGroup("P 1"))
    e = hand.enantiomorph(gemmi.SpaceGroup("P 43 21 2"))
    assert e["has_partner"] is False, e
    assert e["rejected_candidate"] == "P 1", e
    failed = [k for k, v in e["checks"].items() if not v]
    assert "rotation_parts_identical" in failed, e["checks"]
    assert all(k in e["why"] for k in failed), e["why"]


# ------------------------------------------------ witness 1: the relation

@pytest.mark.parametrize("model,data,expected", [
    ("P 43 21 2", "P 41 21 2", hand.PAIR),
    ("P 41 21 2", "P 43 21 2", hand.PAIR),
    ("P 43 21 2", "P 43 21 2", hand.SAME),
    ("P 43 21 2", "P 41", hand.UNRELATED),
    ("P 21 21 21", "P 43 21 2", hand.NO_PARTNER),
    # A group with no enantiomorph is outside this diagnosis even when the
    # two files agree, which is the case that reaches the package most often.
    ("C 1 2 1", "C 1 2 1", hand.NO_PARTNER),
])
def test_the_four_relations_are_distinguished(model, data, expected):
    r = hand.relation(gemmi.find_spacegroup_by_name(model),
                      gemmi.find_spacegroup_by_name(data))
    assert r["relation"] == expected, r


def test_an_unreadable_declaration_is_undecided():
    r = hand.relation(None, gemmi.SpaceGroup("P 43 21 2"))
    assert r["relation"] == hand.UNDECIDED and "model" in r["why"], r
    r2 = hand.relation(gemmi.SpaceGroup("P 43 21 2"), None)
    assert r2["relation"] == hand.UNDECIDED and "reflection" in r2["why"], r2


# ------------------------------------- witness 1: the asymmetric unit

CELL = gemmi.UnitCell(44, 44, 62, 90, 90, 90)
PAIR_GROUPS = [gemmi.SpaceGroup("P 43 21 2"), gemmi.SpaceGroup("P 41 21 2")]


def test_an_empty_reflection_file_is_not_a_pass():
    """Emptiness decides nothing. Over no reflection, "every reflection lies
    in the asymmetric unit" is vacuously true, so it is not reported."""
    a = hand.asu_status(_mtz_object("P 43 21 2", CELL, []), PAIR_GROUPS)
    assert a["decided"] is False, a
    assert a["correction_is"] is None, a
    assert "NOT A PASS" in a["why"], a["why"]
    assert a["n_reflections_checked"] == 0


def test_reflections_in_the_asu_of_both_read_as_a_relabel():
    rows = [[h, k, l, 100.0, 2.0] for h, k, l in
            gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 4.0)]
    a = hand.asu_status(
        gemmi.read_mtz_file(str(_mtz("P 43 21 2", CELL, rows))), PAIR_GROUPS)
    assert a["decided"] is True and a["correction_is"] == "a relabel", a
    assert a["n_reflections_checked"] == len(rows)
    assert set(a["n_outside_asu"].values()) == {0}, a
    assert a["what_a_relabel_does_not_correct"] == [], a


def test_an_index_outside_the_asu_refuses_the_relabel_reading():
    """The negative control: a file that is not a reduced unique list must
    not be told that a relabel is the whole correction."""
    rows = [[h, k, l, 100.0, 2.0] for h, k, l in
            gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 6.0)]
    rows.append([-rows[0][0], -rows[0][1], -rows[0][2] - 1, 50.0, 2.0])
    a = hand.asu_status(
        gemmi.read_mtz_file(str(_mtz("P 43 21 2", CELL, rows))), PAIR_GROUPS)
    assert a["decided"] is True, a
    assert a["correction_is"] == "not established as a relabel", a
    assert max(a["n_outside_asu"].values()) > 0, a


def test_phase_columns_are_reported_as_outside_a_relabel():
    """A phase belongs to the hand it was computed in, and a header relabel
    does not transform it."""
    rows = [[h, k, l, 100.0, 2.0, 35.0] for h, k, l in
            gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 6.0)]
    d = _mtz("P 43 21 2", CELL, rows,
             labels=(("F", "F"), ("SIGF", "Q"), ("PHWT", "P")))
    a = hand.asu_status(gemmi.read_mtz_file(str(d)), PAIR_GROUPS)
    assert a["phase_columns"] == ["PHWT (phase angle)"], a
    assert len(a["what_a_relabel_does_not_correct"]) == 1, a
    assert "phase" in a["what_a_relabel_does_not_correct"][0]


# ------------------------------------- the two file transformations

def test_a_relabel_changes_the_header_and_nothing_else():
    rows = [[h, k, l, 100.0, 2.0] for h, k, l in
            gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 5.0)]
    src = _mtz("P 43 21 2", CELL, rows)
    before = hand._data_digest(gemmi.read_mtz_file(str(src)))
    r = hand.relabel(src, _tmp("hand_relabel_") / "out.mtz", "P 41 21 2")
    assert r["space_group"] == "P 41 21 2" and r["was"] == "P 43 21 2", r
    assert r["data"]["digest"] == before["digest"], r


def test_a_relabel_that_moved_the_data_raises(monkeypatch):
    """The negative control for the relabel. Its assertion fires when the
    reflection data differ across the relabel, the case in which the two
    arms would differ in more than a space-group record."""
    rows = [[h, k, l, 100.0, 2.0] for h, k, l in
            gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 6.0)]
    src = _mtz("P 43 21 2", CELL, rows)
    calls = {"n": 0}
    real = hand._data_digest

    def drifting(mtz):
        calls["n"] += 1
        rec = dict(real(mtz))
        rec["digest"] = f"{rec['digest']}-{calls['n']}"
        return rec

    monkeypatch.setattr(hand, "_data_digest", drifting)
    with pytest.raises(ValueError, match="changed its reflections"):
        hand.relabel(src, _tmp("hand_relabel_") / "out.mtz", "P 41 21 2")


def test_the_change_of_hand_matches_an_independent_inversion():
    """The module's transformation against a separate implementation of the
    same operation, atom by atom, and the declared group against the derived
    partner."""
    work = _tmp("hand_transform_")
    src = work / "model_P43212.cif"
    st = gemmi.read_structure(str(SYNTHETIC))
    st.setup_entities()
    st.cell = CELL
    st.spacegroup_hm = "P 43 21 2"
    st.setup_cell_images()
    st.make_mmcif_document().write_file(str(src))

    mine = work / "mirror_by_the_test.cif"
    n = _mirror(src, mine, "P 41 21 2")
    theirs = hand.apply_hand_operator(src, work / "by_the_module.cif",
                                      gemmi.SpaceGroup("P 43 21 2"))
    assert theirs["n_atoms_moved"] == n, (theirs, n)
    assert theirs["space_group"] == "P 41 21 2", theirs
    assert theirs["coordinates"]["digest"] \
        != theirs["source_coordinates"]["digest"], theirs
    a = gemmi.read_structure(str(mine))
    b = gemmi.read_structure(theirs["path"])
    worst = max(x.pos.dist(y.pos) for x, y in
                zip((at for ch in a[0] for r in ch for at in r),
                    (at for ch in b[0] for r in ch for at in r)))
    assert worst < 1e-3, f"the two inversions disagree by {worst} Angstrom"
    assert hand._coord_digest(str(mine))["n_atoms"] == n


def test_the_two_models_are_mirror_images_by_a_second_measurement():
    """The improper torsion must flip for every residue, which is what makes
    the pair an enantiomer pair rather than two arbitrary models. It does not
    say which one is the protein: the monomer library says that."""
    work = _tmp("hand_signs_")
    src = work / "a.cif"
    st = gemmi.read_structure(str(SYNTHETIC))
    st.setup_entities()
    st.cell, st.spacegroup_hm = CELL, "P 43 21 2"
    st.setup_cell_images()
    st.make_mmcif_document().write_file(str(src))
    _mirror(src, work / "b.cif", "P 41 21 2")
    a, b = _improper_signs(src), _improper_signs(work / "b.cif")
    assert a["measured"] == b["measured"] > 0, (a, b)
    assert a["positive"] == b["negative"] and a["negative"] == b["positive"]
    assert min(a["positive"], a["negative"]) == 0, (
        f"the fixture mixes both signs, so it is not one hand: {a}")


def test_a_group_with_no_other_hand_refuses_the_transformation():
    work = _tmp("hand_nohand_")
    st = gemmi.read_structure(str(SYNTHETIC))
    st.setup_entities()
    st.make_mmcif_document().write_file(str(work / "p212121.cif"))
    with pytest.raises(ValueError, match="no enantiomorph"):
        hand.apply_hand_operator(work / "p212121.cif", work / "out.cif",
                                 gemmi.SpaceGroup("P 21 21 21"))


# ------------------------------------- witness 2 and 3: reading a log

def test_the_chiral_statistic_is_read_with_its_cutoff():
    c = hand.chirality_from_log(_log(n_centres=666, rms="0.1075",
                                     chiral_rows=0))
    assert c["status"] == "MEASURED", c
    assert c["rms_chiral_volume"] == 0.1075 and c["n_centres"] == 666
    assert c["restraint_sigma"] == 0.2 and c["sigma_from_target"] == 0.54
    assert c["outlier_sigma_cutoff"] == 10.0, c
    assert c["wrong_sign_fraction"] == 0.0, c


def test_outlier_rows_are_matched_by_section_not_by_shape():
    """Every one of REFMAC's outlier tables prints rows of the same shape, so
    a shape-only match counts another table's rows as this one's. A log whose
    only rows are VDW rows must report no chiral-volume outlier."""
    c = hand.chirality_from_log(_log(chiral_rows=0, vdw_rows=7))
    assert c["n_chiral_volume_outlier_rows"] == 0, c
    assert c["n_vdw_outlier_rows"] == 7, c
    assert c["wrong_sign_fraction"] == 0.0, c
    d = hand.chirality_from_log(_log(chiral_rows=5, vdw_rows=7))
    assert d["n_chiral_volume_outlier_rows"] == 5, d
    assert d["n_vdw_outlier_rows"] == 7, d


def test_a_log_without_the_statistic_is_undecided():
    for kwargs in ({"with_rms": False}, {"with_centres": False}):
        c = hand.chirality_from_log(_log(**kwargs))
        assert c["status"] == hand.UNDECIDED, (kwargs, c)
    missing = hand.chirality_from_log(_tmp("hand_nolog_") / "absent.log")
    assert missing["status"] == hand.UNDECIDED and "no log" in missing["why"]


def test_rows_without_a_centre_count_have_no_denominator():
    """A fraction with no denominator is unknown and must not read as zero."""
    text = _log(chiral_rows=3).read_text().replace(
        "Chiral centres: refined atoms                   666",
        "Chiral centres: refined atoms                   nan")
    d = _tmp("hand_nodenom_") / "refmac.log"
    d.write_text(text)
    c = hand.chirality_from_log(d)
    assert c["status"] == hand.UNDECIDED or \
        c.get("wrong_sign_fraction") is None, c


# ------------------------------------- witness 3: the decision and its control

def _fit_with(as_supplied, transformed=None, other_hand=None):
    """A fit record carrying logs for the arms, as `chirality` reads one."""
    arms = {"model_hand": {"log": str(as_supplied)}}
    if other_hand is not None:
        arms["other_hand"] = {"log": str(other_hand)}
    if transformed is not None:
        arms["inverted"] = {"log": str(transformed)}
    return {"arms": arms}


def test_without_its_control_the_witness_declines():
    """No transformed arm means the instrument has not been shown to separate
    an enantiomer pair, so no reading is offered however good the number."""
    c = hand.chirality(_fit_with(_log(rms="0.1075", chiral_rows=0)))
    assert c["says"] == hand.UNDECIDED, c
    assert c["separation_demonstrated"] is False, c
    assert "not been shown to separate" in c["why"] or \
        "No inverted arm" in c["why"], c["why"]


def test_arms_that_do_not_separate_decline():
    c = hand.chirality(_fit_with(_log(rms="0.1075", chiral_rows=0),
                                 transformed=_log(rms="0.2", chiral_rows=0)))
    assert c["says"] == hand.UNDECIDED, c
    assert c["separation_demonstrated"] is False, c
    assert "or above" in c["why"], c["why"]


def test_the_reading_follows_the_reference_in_either_direction():
    """The symmetry control. Which arm carries the protein is what this
    witness reports, so swapping the two arms swaps the reading. A test of
    one direction alone would pass on a witness hardcoded to its first
    argument."""
    clean, dirty = _log(rms="0.1075", chiral_rows=0), _log(
        rms="4.7598", chiral_rows=598)
    protein = hand.chirality(_fit_with(clean, transformed=dirty))
    assert protein["says"] == hand.AS_SUPPLIED_IS_PROTEIN, protein
    assert protein["separation_demonstrated"] is True, protein
    inverted = hand.chirality(_fit_with(dirty, transformed=clean))
    assert inverted["says"] == hand.AS_SUPPLIED_IS_INVERTED, inverted
    assert inverted["separation_demonstrated"] is True, inverted
    assert protein["separation"]["as_supplied_wrong_sign_fraction"] == \
        inverted["separation"]["transformed_wrong_sign_fraction"]


def test_readings_that_contradict_each_other_decline():
    """The count of centres disagreeing with the reference decides and the
    rms is a second reading of the same thing. Where they point opposite
    ways, one is not measuring chirality here."""
    c = hand.chirality({"arms": {
        "model_hand": {"log": "a"}, "inverted": {"log": "b"}}})
    # Built directly, because no real log carries a contradiction.
    rec = {"as_supplied": _chir(0.9, 0.05), "inverted": _chir(0.0, 9.9)}
    out = hand.chirality({"arms": {"model_hand": {"log": "x"},
                                   "inverted": {"log": "y"}}})
    assert out["says"] == hand.UNDECIDED, out       # both logs are absent
    import unittest.mock as m
    with m.patch.object(hand, "chirality_from_log",
                        side_effect=lambda p: rec["as_supplied"]
                        if str(p) == "x" else rec["inverted"]):
        out2 = hand.chirality({"arms": {"model_hand": {"log": "x"},
                                        "inverted": {"log": "y"}}})
    assert out2["says"] == hand.UNDECIDED, out2
    assert "opposite ways" in out2["why"], out2["why"]


def test_two_hands_disagreeing_about_one_model_decline():
    """The chiral volume is a property of the coordinates and the restraints,
    so the two hands run on identical coordinates must report it alike."""
    c = hand.chirality(_fit_with(_log(rms="0.1075", chiral_rows=0),
                                 transformed=_log(rms="4.7598",
                                                  chiral_rows=598),
                                 other_hand=_log(rms="0.9000",
                                                 chiral_rows=0)))
    assert c["says"] == hand.UNDECIDED, c
    assert "different chiral-volume rms" in c["why"], c["why"]


def test_a_witness_with_no_log_for_the_model_declines():
    c = hand.chirality({"arms": {}})
    assert c["says"] == hand.UNDECIDED and "no refinement log" in c["why"], c


# ------------------------------------------------------------ the verdict

def _rel(relation, model="P 43 21 2", data="P 41 21 2"):
    out = {"relation": relation, "model_group": model, "data_group": data,
           "why": "controlled"}
    if relation in (hand.PAIR, hand.SAME):
        out["model_enantiomorph"] = {"has_partner": True,
                                     "partner": "P 41 21 2"}
    return out


ASU = {"decided": True, "correction_is": "a relabel",
       "n_reflections_checked": 41217,
       "what_a_relabel_does_not_correct": []}
FIT = {"model": {"says": hand.MODEL_HAND, "why": "controlled",
                 "arms": {}, "statistics_used": []},
       "other": {"says": hand.OTHER_HAND, "why": "controlled",
                 "arms": {}, "statistics_used": []},
       "none": {"says": hand.UNDECIDED, "why": "controlled",
                "arms": {}, "statistics_used": []}}
CHIR = {"protein": {"says": hand.AS_SUPPLIED_IS_PROTEIN, "why": "controlled"},
        "inverted": {"says": hand.AS_SUPPLIED_IS_INVERTED,
                     "why": "controlled"},
        "none": {"says": hand.UNDECIDED, "why": "controlled"}}


@pytest.mark.parametrize("relation,fit,chir,expected", [
    (hand.PAIR, "model", "protein", hand.CORRECT_REFLECTIONS),
    (hand.PAIR, "other", "protein", hand.CORRECT_MODEL_RECORD),
    (hand.PAIR, "model", "inverted", hand.COORDINATES_INVERTED),
    (hand.PAIR, "other", "inverted", hand.COORDINATES_INVERTED),
    (hand.PAIR, "none", "inverted", hand.COORDINATES_INVERTED),
    (hand.PAIR, "model", "none", hand.UNDECIDED_VERDICT),
    (hand.PAIR, "none", "protein", hand.UNDECIDED_VERDICT),
    (hand.SAME, "model", "protein", hand.NO_DISAGREEMENT),
    (hand.SAME, "other", "protein", hand.CORRECT_BOTH),
    (hand.SAME, "none", "none", hand.NOT_APPLICABLE),
    (hand.UNRELATED, "model", "protein", hand.NOT_APPLICABLE),
    (hand.NO_PARTNER, "none", "none", hand.NOT_APPLICABLE),
    (hand.UNDECIDED, "none", "none", hand.UNDECIDED_VERDICT),
])
def test_every_verdict_branch_is_reachable_and_says_something_different(
        relation, fit, chir, expected):
    v = hand._verdict(_rel(relation), FIT[fit], CHIR[chir], ASU,
                      "/tmp/model.cif", "/tmp/data.mtz")
    assert v["verdict"] == expected, v
    if expected == hand.CORRECT_REFLECTIONS:
        assert v["file_to_change"] == "/tmp/data.mtz" and \
            v["change_to"] == "P 43 21 2", v
    elif expected in (hand.CORRECT_MODEL_RECORD, hand.COORDINATES_INVERTED):
        assert v["file_to_change"] == "/tmp/model.cif", v
    else:
        assert v["file_to_change"] is None, v


def test_the_verdicts_are_all_distinct():
    """A table of branches is only a table if the branches differ."""
    names = [hand.CORRECT_REFLECTIONS, hand.CORRECT_MODEL_RECORD,
             hand.CORRECT_BOTH, hand.COORDINATES_INVERTED,
             hand.NO_DISAGREEMENT, hand.NOT_APPLICABLE,
             hand.UNDECIDED_VERDICT]
    assert len(set(names)) == len(names)


def test_a_named_correction_carries_the_relabel_reading():
    v = hand._verdict(_rel(hand.PAIR), FIT["model"], CHIR["protein"],
                      {"decided": False, "correction_is": None,
                       "why": "NOT A PASS: no reflection was checked"},
                      "/tmp/m.cif", "/tmp/d.mtz")
    assert v["verdict"] == hand.CORRECT_REFLECTIONS, v
    assert "not established" in v["why"], v["why"]


# ------------------------------------------------- the deprived environment

def test_without_a_refinement_program_the_fit_declines(monkeypatch):
    """A machine without CCP4. The arms that need it report that they did
    not run, which is not a pass."""
    from depverdict.refine import refmac
    monkeypatch.setattr(refmac, "find_refmac",
                        lambda: (_ for _ in ()).throw(
                            refmac.RefmacNotFound("controlled: no CCP4")))
    f = hand.fit("/tmp/m.cif", "/tmp/d.mtz", "/tmp/out", "P 43 21 2",
                 "P 41 21 2")
    assert f["available"] is False and f["says"] == hand.UNDECIDED, f
    assert "no refinement program" in f["why"], f["why"]
    c = hand.chirality(f)
    assert c["says"] == hand.UNDECIDED, c
    v = hand._verdict(_rel(hand.PAIR), f, c, ASU, "/tmp/m.cif", "/tmp/d.mtz")
    assert v["verdict"] == hand.UNDECIDED_VERDICT, v


def test_without_a_monomer_library_the_record_says_what_breaks(monkeypatch):
    from depverdict.ligand import ccd
    monkeypatch.setattr(ccd, "find_monomer_library", lambda: None)
    r = hand.reference_data()
    assert r["monomer_library"]["path"] is None, r["monomer_library"]
    assert "REFMAC restraints unavailable" in \
        r["monomer_library"].get("note", "") or \
        "what_breaks_if_it_is_absent" in r["monomer_library"], r


def test_the_reference_record_names_its_source_and_its_age():
    r = hand.reference_data()
    sg = r["space_group_table"]
    assert sg["n_settings_examined"] > 0 and sg["n_pairs"] > 0, sg
    assert "International Tables" in sg["authoritative_source"]
    assert "bundled" in sg["what_is_installed"]
    mon = r["monomer_library"]
    assert "path" in mon, mon
    if mon.get("path"):
        assert mon.get("newest_component_mtime"), (
            "the library's age is not bounded, so its currency is unstated")


# ------------------------------------------ diagnose, without a refinement

def test_a_group_with_no_enantiomorph_is_not_applicable():
    """The commonest case in the archive, and the one where firing would
    accuse correct work."""
    out = hand.diagnose(str(SYNTHETIC),
                        str(HERE / "synthetic" / "synthetic.mtz"))
    assert out["verdict"] == hand.NOT_APPLICABLE, out
    assert out["pair_witness"]["relation"] == hand.NO_PARTNER, out
    assert "fit_witness" not in out, (
        "a refinement was prepared for a group that has no other hand")
    json.dumps(out)


def test_without_a_reflection_file_nothing_is_compared():
    out = hand.diagnose(str(SYNTHETIC))
    assert out["verdict"] in (hand.NOT_APPLICABLE, hand.UNDECIDED_VERDICT)
    assert out["structure_factors"] is None, out
    json.dumps(out)


def test_an_output_directory_inside_the_input_tree_is_refused():
    """The refusal arrives before anything runs, so a caller is not told
    halfway through a measurement that it cannot write."""
    from depverdict.safety import WouldModifyInput
    with pytest.raises(WouldModifyInput):
        hand.diagnose(str(SYNTHETIC),
                      str(HERE / "synthetic" / "synthetic.mtz"),
                      str(HERE / "synthetic" / "hand_out"))


def test_the_record_is_serialisable(monkeypatch):
    """Every transport this reaches writes it as JSON, so a value that
    cannot be serialised makes the record unreportable."""
    from depverdict.refine import refmac
    monkeypatch.setattr(refmac, "find_refmac",
                        lambda: (_ for _ in ()).throw(
                            refmac.RefmacNotFound("controlled: no CCP4")))
    work = _tmp("hand_json_")
    out = hand.diagnose(str(SYNTHETIC),
                        str(HERE / "synthetic" / "synthetic.mtz"), str(work))
    json.dumps(out)
    t = hand.shared_observations(str(HERE / "synthetic" / "synthetic.mtz"),
                                 str(HERE / "synthetic" / "synthetic.mtz"))
    json.dumps(t)
    assert t["same_observations"] is True, t
    assert t["pearson"] == pytest.approx(1.0, abs=1e-6), t


def test_files_holding_different_observations_are_refused():
    """The transfer check's other end: a fit measured over one file answers a
    question about another only where the two hold the same observations."""
    rows = [[h, k, l, 100.0 + i, 2.0] for i, (h, k, l) in
            enumerate(gemmi.make_miller_array(CELL, PAIR_GROUPS[0], 5.0))]
    a = _mtz("P 43 21 2", CELL, rows)
    b = _mtz("P 43 21 2", CELL, [[h, k, l, 500.0, 2.0]
                                 for h, k, l, *_ in rows])
    t = hand.shared_observations(str(a), str(b))
    assert t["same_observations"] is False, t
    assert t["n_shared"] == len(rows), t
    # The other end again: two files whose indices do not meet at all.
    far = _mtz("P 43 21 2", CELL, [[h, k, l + 40, 100.0, 2.0]
                                   for h, k, l, *_ in rows])
    disjoint = hand.shared_observations(str(a), str(far))
    assert disjoint["same_observations"] is False, disjoint
    assert disjoint["n_shared"] < len(rows), disjoint


# ------------------------------- the refinement path, truth as an input

def _refmac_or_declare():
    from depverdict.refine import refmac
    try:
        return refmac.find_refmac()
    except Exception as exc:                                   # noqa: BLE001
        pytest.skip(f"NOT RUN: no refinement program here, so the fit and "
                    f"chirality witnesses were not exercised. This is "
                    f"neither a pass nor a failure: {exc}")


@pytest.fixture(scope="module")
def tetragonal():
    """A protein-handed fragment in P 43 21 2 and its own calculated
    amplitudes, labelled P 41 21 2.

    The answer is an input. The amplitudes are computed from this model in
    this hand, so the hand the data support is known by construction, and the
    label on the reflection file is the one a scaling program would have
    written. The model is the synthetic fragment, whose chiral centres agree
    with the monomer library. The inverted arm is built from it by
    mirroring, which is the direction the names imply.
    """
    _refmac_or_declare()
    work = _tmp("hand_tetra_")
    source = work / "fragment_P41212.cif"
    st = gemmi.read_structure(str(SYNTHETIC))
    st.setup_entities()
    residues = [r for ch in st[0] for r in ch][:12]
    atoms = [a for r in residues for a in r]
    centre = gemmi.Position(
        sum(a.pos.x for a in atoms) / len(atoms),
        sum(a.pos.y for a in atoms) / len(atoms),
        sum(a.pos.z for a in atoms) / len(atoms))
    keep = gemmi.Structure()
    keep.cell, keep.spacegroup_hm = CELL, "P 41 21 2"
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for r in residues:
        res = gemmi.Residue()
        res.name, res.seqid = r.name, r.seqid
        for a in r:
            at = gemmi.Atom()
            at.name, at.element, at.occ, at.b_iso = (a.name, a.element,
                                                     a.occ, 20.0)
            at.pos = gemmi.Position(a.pos.x - centre.x + 13.0,
                                    a.pos.y - centre.y + 17.0,
                                    a.pos.z - centre.z + 21.0)
            res.add_atom(at)
        chain.add_residue(res)
    model.add_chain(chain)
    keep.add_model(model)
    keep.setup_entities()
    keep.setup_cell_images()
    keep.make_mmcif_document().write_file(str(source))

    # The fragment itself, relabelled into the hand the data will be
    # calculated in. It is not mirrored: the fragment carries the protein
    # chirality, so mirroring here would make the fixture's "as
    # supplied" model the inverted one and invert every reading.
    model_path = work / "model_P43212.cif"
    doc = gemmi.cif.read(str(source))
    blk = doc.sole_block()
    blk.set_pair("_symmetry.space_group_name_H-M",
                 gemmi.cif.quote("P 43 21 2"))
    doc.write_file(str(model_path))
    mirrored = gemmi.read_structure(str(model_path))
    mirrored.spacegroup_hm = "P 43 21 2"
    mirrored.setup_entities()
    mirrored.setup_cell_images()
    # The cell carries its symmetry images. The calculator reads them from
    # the cell it is given, and a cell built from its parameters alone has
    # none, which would make the amplitudes those of a single copy and
    # leave the two hands fitting them equally.
    assert len(mirrored.cell.images) == 7, (
        f"the fixture's cell carries {len(mirrored.cell.images)} symmetry "
        f"image(s) and P 43 21 2 has 7 besides the identity, so the "
        f"amplitudes would not be this crystal's")
    calc = gemmi.StructureFactorCalculatorX(mirrored.cell)
    rows = []
    for i, (h, k, l) in enumerate(
            gemmi.make_miller_array(CELL, gemmi.SpaceGroup("P 43 21 2"),
                                    2.5)):
        f = abs(calc.calculate_sf_from_model(mirrored[0],
                                             [int(h), int(k), int(l)]))
        rows.append([int(h), int(k), int(l), f, max(0.01, 0.02 * f),
                     1 if i % 20 == 0 else 0])
    data = work / "data_P41212.mtz"
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 41 21 2")       # the provisional label
    m.cell = CELL
    m.add_dataset("calculated")
    for lab, typ in (("F", "F"), ("SIGF", "Q"), ("FreeR_flag", "I")):
        m.add_column(lab, typ)
    m.set_data(np.array(rows, dtype="float32"))
    m.update_reso()
    m.write_to_file(str(data))
    n_atoms = sum(1 for m in mirrored for ch in m for r in ch for a in r)
    return {"model": str(model_path), "data": str(data),
            "n_atoms": n_atoms,
            "n_reflections": len(rows), "out": str(_tmp("hand_tetra_out_"))}


def test_the_measurement_names_the_reflection_file(tetragonal):
    """End to end, on data whose hand is known by construction.

    Three arms run. The declared hand must fit, the other hand must not, the
    transformed coordinates in the other hand must fit as the declared arm
    does, and the chirality must separate the two. The verdict must name the
    reflection file, which is the file carrying the label a scaling program
    writes.
    """
    out = hand.diagnose(tetragonal["model"], tetragonal["data"],
                        tetragonal["out"])
    json.dumps(out)
    assert out["pair_witness"]["relation"] == hand.PAIR, out["pair_witness"]
    f = out["fit_witness"]
    assert f["available"] is True, f
    assert f["says"] == hand.MODEL_HAND, f
    assert f["observations_identical_across_arms"] is True, f
    assert f["coordinates_identical_in_the_two_hands"] is True, f
    assert set(f["statistics_used"]) == {"r", "rfree"}, f
    assert f["free_set_present"] is True, f
    for key, gap in f["gaps_other_hand_minus_model_hand"].items():
        assert gap > hand.FIT_GAP_MIN, (key, gap)
    inv = f["inverted_arm"]
    assert inv["degeneracy_demonstrated"] is True, inv
    assert set(inv["statistics_matching_the_declared_arm"]) == {"r", "rfree"}
    for tag, arm in f["arms"].items():
        assert arm["refmac_saw"], (tag, arm)
        assert str(arm["space_group_number"]) in " ".join(arm["refmac_saw"])
    c = out["chirality_witness"]
    assert c["says"] == hand.AS_SUPPLIED_IS_PROTEIN, c
    assert c["separation_demonstrated"] is True, c
    sep = c["separation"]
    assert sep["as_supplied_wrong_sign_fraction"] \
        <= hand.CHIRAL_WRONG_FRACTION_OK, sep
    assert sep["transformed_wrong_sign_fraction"] \
        >= hand.CHIRAL_WRONG_FRACTION_INVERTED, sep
    assert out["verdict"] == hand.CORRECT_REFLECTIONS, out
    # The named file is compared by identity, not by spelling. Every input is
    # resolved when it is registered, so the record carries the resolved
    # spelling while the fixture holds whatever `mkdtemp` returned, and the
    # two differ for one file wherever a path component has a second form: a
    # Windows 8.3 short name (RUNNER~1) or a symlinked temporary directory.
    # Comparing the strings fails there on a correct verdict. `samefile`
    # compares device and inode, so it still refuses a different file and a
    # similarly named one, which is what this assertion is for: establishing
    # that the reflection file reaching the checker is the one built here.
    named = pathlib.Path(out["file_to_change"])
    assert named.resolve() == pathlib.Path(tetragonal["data"]).resolve(), out
    assert named.samefile(tetragonal["data"]), out
    assert out["change_to"] == "P 43 21 2", out
    assert out["inputs_unchanged"]["intact"] is True, out["inputs_unchanged"]


def test_swapping_the_arms_swaps_the_reading(tetragonal):
    """On the same two logs, the reading must follow the reference and not the
    order of the arguments. This is the inverted-model case reached without a
    second refinement."""
    out = hand.diagnose(tetragonal["model"], tetragonal["data"],
                        tetragonal["out"])
    arms = out["fit_witness"]["arms"]
    swapped = {"arms": {"model_hand": arms["inverted"],
                        "inverted": arms["model_hand"]}}
    c = hand.chirality(swapped)
    assert c["says"] == hand.AS_SUPPLIED_IS_INVERTED, c
    v = hand._verdict(_rel(hand.PAIR), out["fit_witness"], c,
                      out["pair_witness"]["asu_and_columns"],
                      tetragonal["model"], tetragonal["data"])
    assert v["verdict"] == hand.COORDINATES_INVERTED, v
    assert v["file_to_change"] == tetragonal["model"], v


def test_dropping_the_control_arm_costs_the_chirality_reading(tetragonal):
    """What the inverted arm is for. Without it the fit still measures the
    hand and witness 3 has no negative control, so the diagnosis declines
    rather than resting on an unexercised instrument."""
    out = hand.diagnose(tetragonal["model"], tetragonal["data"],
                        str(_tmp("hand_tetra_noctl_")),
                        include_inverted_arm=False)
    f = out["fit_witness"]
    assert f["says"] == hand.MODEL_HAND, f
    assert f["inverted_arm"]["degeneracy_demonstrated"] is False, f
    assert "general property" in f["inverted_arm"]["reading"], f
    assert out["chirality_witness"]["says"] == hand.UNDECIDED, out
    assert out["verdict"] == hand.UNDECIDED_VERDICT, out
