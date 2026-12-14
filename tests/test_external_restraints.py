#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The route restrains the archive's own figures and shows that it did.

Each control here guards against an outcome that would be a plausible
answer rather than an error.

A keyword accepted without effect. REFMAC takes several restraint
syntaxes without complaint and imposes nothing, so its own count of
external restraints is the only evidence that a keyword was applied. A
run whose log prints no restraint table reads as UNDECIDED and not as
zero: zero is a measurement, and an absent table is not.

A link angle restrained at the wrong residue. The keyword written here
names one residue for all three atoms. A peptide link angle's third
atom belongs to the next residue, so the same keyword would restrain a
different angle and REFMAC would accept it. Such a row is skipped with
that reason rather than written.

A library value substituted for the archive's. The route restrains the
report's own number. A row stating no mean and sigma is skipped and
counted, and is not given a library value.

An unmeasured quantity read as unharmed. An arm whose clashscore did
not run has not been shown to do no harm, so an absent number fails the
gate rather than counting as "did not rise".

A count quoted where a magnitude is needed. The gate's verdict is the
number of restraints past the library's fixed bar. Five N-CA bonds
already at the bar that each drift by about half a sigma raise the bond
count from 1 to 6, which is a different event from one bond moving by
five sigma and calls for a different decision. The worst member's own
change is reported beside every count, and where no per-member figure
exists the magnitude reads UNDECIDED rather than as a change of zero.

A correction credited to a mechanism that did no work. If the control
arm, which imposes no restraint, also clears the angles, the restraint
is not what cleared them and the control arm is the one shipped.

Usage: ./.venv/bin/python -m pytest tests/test_external_restraints.py
"""
from __future__ import annotations

import pytest

from depverdict.refine import external as E


def _t(**over):
    base = {"chain": "A", "seqid": 32, "atoms": ["CB", "CA", "C"],
            "icode": "", "report_mean": 109.46, "report_stdev": 1.84}
    base.update(over)
    return base


# ------------------------------------------------------------ keywords

def test_the_keyword_carries_the_reports_own_target_and_sigma():
    b = E.restraint_lines([_t()])
    assert b["n_sent"] == 1
    line = b["lines"][0]
    assert "valu 109.46" in line and "sigm 1.84" in line
    # One residue, named for every one of the three atoms.
    assert line.count("chai A resi 32") == 3
    assert "atom CB" in line and "atom CA" in line and "atom C " in line


def test_a_link_angle_is_skipped_with_that_reason_not_written():
    b = E.restraint_lines([_t(atoms=["CA", "C", "N"])])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "spans_a_peptide_bond"


def test_the_callers_link_flag_is_honoured_even_on_ordinary_names():
    b = E.restraint_lines([_t(spans_a_peptide_bond=True)])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "spans_a_peptide_bond"


@pytest.mark.parametrize("over", [
    {"report_mean": None},
    {"report_stdev": None},
    {"report_stdev": 0},
])
def test_a_row_with_no_report_figures_is_skipped_not_given_a_library_value(
        over):
    b = E.restraint_lines([_t(**over)])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "no_report_figures"


def test_a_sigma_override_is_applied_and_recorded_as_one():
    b = E.restraint_lines([_t()], sigma=0.5)
    assert "sigm 0.5" in b["lines"][0]
    assert b["sigma_override"] == 0.5


def test_a_malformed_atom_list_is_skipped_rather_than_guessed():
    b = E.restraint_lines([_t(atoms=["CB", "CA"])])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "not_three_atoms"


def test_an_empty_target_list_sends_nothing_and_says_so():
    b = E.restraint_lines([])
    assert b["n_sent"] == 0 and b["skipped"] == []


# ------------------------------------------------- C1, the keyword control

def test_a_missing_log_is_undecided_and_not_zero(tmp_path):
    r = E.imposed_count(tmp_path / "nope.log")
    assert r["status"] == "UNDECIDED" and r["value"] is None


def test_a_log_with_no_restraint_table_is_undecided_and_not_zero(tmp_path):
    p = tmp_path / "refmac.log"
    p.write_text("REFMAC ran\nR factor 0.2\n")
    r = E.imposed_count(p)
    assert r["status"] == "UNDECIDED" and r["value"] is None
    assert "NOT zero" in r["why"]


def test_the_external_column_is_read_from_refmacs_own_table(tmp_path):
    p = tmp_path / "refmac.log"
    # monomer, external, total
    p.write_text("   Bonds:       4508      0   4508\n"
                 "   Angles:      6122      8   6130\n")
    r = E.imposed_count(p)
    assert r["status"] == "MEASURED" and r["value"] == 8


# ------------------------------------------------------------- the gate

# The shape `_library_counts` produces: bond, angle and plane. Chirality
# is not among them, and the gate reports that separately rather than
# treating its absence as "did not rise".
#
# These carry no `per_restraint` map, so most of the controls below
# exercise the gate for a caller that supplies no per-member figure. The
# magnitude controls build their own.
_CLEAN = {"bond": 0, "angle": 2, "plane": 0}
_MP = {"clashscore": 3.0, "rotamer_outlier_percent": 2.0}


def test_the_gate_passes_where_nothing_rose():
    g = E._gate(_CLEAN, dict(_CLEAN, angle=1), _MP, _MP)
    assert g["passes"] is True and g["reasons"] == []


@pytest.mark.parametrize("after,mp_after,word", [
    (dict(_CLEAN, bond=1), _MP, "bond"),
    (dict(_CLEAN, plane=1), _MP, "plane"),
    (dict(_CLEAN, angle=3), _MP, "angle"),
    (_CLEAN, dict(_MP, clashscore=3.5), "clashscore"),
    (_CLEAN, dict(_MP, rotamer_outlier_percent=2.5), "rotamer"),
])
def test_the_gate_fails_on_any_rise_and_names_it(after, mp_after, word):
    g = E._gate(_CLEAN, after, _MP, mp_after)
    assert g["passes"] is False
    assert any(word in r for r in g["reasons"])


def test_an_unmeasured_quantity_fails_the_gate_rather_than_passing():
    """An arm whose clashscore did not run has not shown it did no harm."""
    g = E._gate(_CLEAN, _CLEAN, {"error": "molprobity not found"}, _MP)
    assert g["passes"] is False
    assert g["passes"] is False
    assert "NOT MEASURED" in " ".join(g["reasons"])
    assert "clashscore" in g["unmeasured"]


def test_the_gate_reports_every_reason_not_the_first():
    g = E._gate(_CLEAN, dict(_CLEAN, bond=1, plane=1),
                _MP, dict(_MP, clashscore=9.0))
    assert len(g["reasons"]) >= 3


# -------------------------------------------------------- the selection

def _arm(cleared=True, gate=True, ran=True):
    return {"ran": ran,
            "gate": {"passes": gate, "reasons": [] if gate else ["x"]},
            "per_target": {"all_cleared": cleared, "cleared": 1, "n": 1}}


def test_the_control_ships_when_it_also_works():
    """The control arm also clears the angles, so the correction is not
    credited to the restraint."""
    name, why = E._select({"control": _arm(), "restrained": _arm()},
                          {"verdict": "PASS"})
    assert name == "control"
    assert "REFUTED" in why


def test_the_restrained_arm_ships_only_when_the_control_does_not():
    name, why = E._select(
        {"control": _arm(cleared=False), "restrained": _arm()},
        {"verdict": "PASS"})
    assert name == "restrained"
    assert "P2 holds" in why


def test_nothing_ships_when_refmacs_own_count_did_not_confirm_the_keywords():
    """A result is not attributed to a restraint that REFMAC's own count
    does not confirm was imposed."""
    name, why = E._select(
        {"control": _arm(cleared=False), "restrained": _arm()},
        {"verdict": "UNDECIDED", "why": "no table in the log"})
    assert name is None
    assert "UNDECIDED" in why


def test_nothing_ships_when_neither_arm_works_and_both_reasons_are_given():
    name, why = E._select(
        {"control": _arm(gate=False), "restrained": _arm(cleared=False)},
        {"verdict": "PASS"})
    assert name is None
    assert "restrained" in why and "control" in why


def test_an_arm_that_cleared_the_angles_but_failed_the_gate_does_not_ship():
    name, _ = E._select(
        {"control": _arm(gate=False), "restrained": _arm(gate=False)},
        {"verdict": "PASS"})
    assert name is None


# ------------------------------------------------------------ the scale

def test_z_against_the_report_is_its_own_arithmetic():
    assert E.z_against_report(111.46, 109.46, 2.0) == pytest.approx(1.0)
    assert E.z_against_report(107.46, 109.46, 1.0) == pytest.approx(-2.0)


@pytest.mark.parametrize("args", [
    (None, 109.0, 1.0), (109.0, None, 1.0),
    (109.0, 109.0, None), (109.0, 109.0, 0),
])
def test_a_missing_figure_gives_no_z_rather_than_a_number(args):
    assert E.z_against_report(*args) is None


# -------------------------------------------------- the per-member change

def _r(kind="bond", chain="A", seqid=61, atoms=("N", "CA"), z=-4.63,
       comp="VAL", icode="", altloc=""):
    return {"kind": kind, "chain": chain, "seqid": seqid,
            "atoms": list(atoms), "z": z, "comp": comp,
            "icode": icode, "altloc": altloc}


def _members(rows):
    """A per-restraint map keyed exactly as the measurement keys it.

    Built through `_restraint_identity` rather than by writing keys here,
    so these controls cannot pass against a key shape the measurement
    does not produce.
    """
    out = {}
    for r in rows:
        out[E._restraint_identity(r)] = {
            "z": r["z"], "kind": r["kind"],
            "where": "%s/%s" % (r["chain"], r["seqid"]),
            "comp": r.get("comp"), "atoms": r["atoms"]}
    return out


def _counts(bond=0, angle=2, plane=0, members=None):
    d = {"bond": bond, "angle": angle, "plane": plane}
    if members is not None:
        d["per_restraint"] = members
    return d


# Five bonds that one refinement moved past the bar, each already close
# to it.
_BEFORE_FIVE = [_r(seqid=61, z=-4.63), _r(seqid=263, z=-4.66),
                _r(chain="B", seqid=211, z=-4.74),
                _r(chain="B", seqid=286, z=-4.84),
                _r(chain="B", seqid=186, z=-4.86)]
_AFTER_FIVE = [_r(seqid=61, z=-5.09), _r(seqid=263, z=-5.10),
               _r(chain="B", seqid=211, z=-5.36),
               _r(chain="B", seqid=286, z=-5.30),
               _r(chain="B", seqid=186, z=-5.09)]


def test_a_risen_count_names_the_restraints_that_crossed_the_bar():
    """A refusal a depositor can act on says how far past the line it went.

    The reason names the restraints that crossed the bar, not the largest
    change in the model, and the two can be different restraints. Here
    five bonds cross, each landing just past the bar. In the next control
    the largest single change is a bond that goes from 0.28 to 1.42 and
    crosses nothing. A reason quoting only the largest change would
    describe a bond the refusal is not about.
    """
    g = E._gate(_counts(bond=1, members=_members(_BEFORE_FIVE)),
                _counts(bond=6, members=_members(_AFTER_FIVE)), _MP, _MP)
    assert g["passes"] is False
    reason = next(r for r in g["reasons"] if r.startswith("bond"))
    assert "1 to 6" in reason
    # B/211 lands furthest past the bar, 4.74 to 5.36.
    assert "5 crossed" in reason
    assert "B/211" in reason and "4.74" in reason and "5.36" in reason
    mag = g["magnitude"]["bond"]
    assert mag["status"] == "MEASURED"
    assert mag["n_crossed"] == 5 and mag["n_came_back"] == 0
    assert mag["crossed"][0]["where"] == "B/211"
    assert mag["crossed"][0]["change"] == pytest.approx(0.62, abs=5e-3)
    assert mag["worst"]["change"] == pytest.approx(0.62, abs=5e-3)
    assert mag["n_worsened"] == 5 and mag["n_improved"] == 0
    assert mag["n_matched"] == 5
    assert mag["bar"] == 5.0


def test_the_largest_change_is_reported_when_it_is_a_different_restraint():
    """The largest change crosses nothing and is still named."""
    before = _members([_r(seqid=61, z=-4.63),
                       _r(chain="B", seqid=204, atoms=("CG", "CD"), z=0.28)])
    after = _members([_r(seqid=61, z=-5.09),
                      _r(chain="B", seqid=204, atoms=("CG", "CD"), z=1.42)])
    g = E._gate(_counts(bond=1, members=before),
                _counts(bond=2, members=after), _MP, _MP)
    reason = next(r for r in g["reasons"] if r.startswith("bond"))
    assert "1 crossed the bar, furthest past it A/61" in reason
    assert "largest single change" in reason
    assert "B/204" in reason and "1.42" in reason
    mag = g["magnitude"]["bond"]
    assert mag["n_crossed"] == 1
    assert mag["worst"]["where"] == "B/204"
    assert mag["worst"]["change"] == pytest.approx(1.14)


def test_no_per_member_figure_is_undecided_rather_than_no_change():
    """Zero would read as "nothing moved", which an absence cannot show."""
    g = E._gate(_CLEAN, dict(_CLEAN, bond=1), _MP, _MP)
    mag = g["magnitude"]["bond"]
    assert mag["status"] == "UNDECIDED"
    assert mag["worst"] is None
    assert "not a change of zero" in mag["why"]
    # The verdict is unchanged by the absence: the count still rose.
    assert g["passes"] is False
    assert any("1 to 6" not in r and "bond outliers rose" in r
               for r in g["reasons"])


def test_a_flat_count_hiding_one_large_loss_passes_and_names_it():
    """The gate's limit, shown on a constructed case.

    The bar is the count, and here the count does not move. A restraint
    going from 1.0 to 4.9 sigma crosses no bar, so this arm passes, and
    the magnitude block is where that loss is visible. No bar on the
    magnitude is registered, so the control asserts a pass.
    """
    before = _counts(bond=0, members=_members([_r(z=1.0)]))
    after = _counts(bond=0, members=_members([_r(z=4.9)]))
    g = E._gate(before, after, _MP, _MP)
    assert g["passes"] is True and g["reasons"] == []
    mag = g["magnitude"]["bond"]
    assert mag["worst"]["change"] == pytest.approx(3.9)
    assert mag["n_crossed"] == 0
    # A passing arm still states what the flat count did not see.
    assert "largest single bond change" in mag["reading"]
    assert "passes this gate" in g["magnitude_is_not_the_verdict"]


def test_an_unmatched_member_is_counted_not_assumed_harmless():
    before = _counts(bond=0, members=_members([_r(seqid=61)]))
    after = _counts(bond=0, members=_members([_r(seqid=61),
                                              _r(seqid=99, z=-5.2)]))
    mag = E._gate(before, after, _MP, _MP)["magnitude"]["bond"]
    assert mag["n_matched"] == 1
    assert mag["n_only_after"] == 1 and mag["n_only_before"] == 0


def test_no_member_of_that_kind_in_both_models_is_undecided():
    before = _counts(bond=0, members=_members([_r(seqid=61)]))
    after = _counts(bond=0, members=_members([_r(seqid=99)]))
    mag = E._gate(before, after, _MP, _MP)["magnitude"]["bond"]
    assert mag["status"] == "UNDECIDED"
    assert "not a change of zero" in mag["why"]
    assert mag["n_only_before"] == 1 and mag["n_only_after"] == 1


def test_a_sign_flip_through_zero_is_not_an_improvement():
    """A deviation is worse the further it sits from the ideal either way."""
    before = _counts(bond=0, members=_members([_r(z=-4.0)]))
    after = _counts(bond=0, members=_members([_r(z=4.5)]))
    mag = E._gate(before, after, _MP, _MP)["magnitude"]["bond"]
    assert mag["worst"]["change"] == pytest.approx(0.5)
    assert mag["n_worsened"] == 1


def test_the_outer_atoms_are_a_set_so_a_reordered_pair_is_one_restraint():
    assert (E._restraint_identity(_r(atoms=("N", "CA")))
            == E._restraint_identity(_r(atoms=("CA", "N"))))
    a = E._restraint_identity(_r(kind="angle", atoms=("CB", "CA", "C")))
    b = E._restraint_identity(_r(kind="angle", atoms=("C", "CA", "CB")))
    assert a == b
    # Permuting the vertex names a different angle, so a different key.
    c = E._restraint_identity(_r(kind="angle", atoms=("CA", "CB", "C")))
    assert c != a


def test_the_conformation_is_part_of_the_identity():
    """Two alternatives of one atom are different atoms."""
    assert (E._restraint_identity(_r(altloc="A"))
            != E._restraint_identity(_r(altloc="B")))


def test_the_bar_did_not_move_when_the_magnitude_arrived():
    """The verdict is the same with per-member figures present.

    The magnitudes are reported beside the verdict. A count that rises
    fails and a count that stays flat passes, whatever the sizes are.
    """
    big = _members([_r(z=-4.0)])
    worse = _members([_r(z=-9.0)])
    assert E._gate(_counts(bond=0, members=big),
                   _counts(bond=0, members=worse), _MP, _MP)["passes"] is True
    assert E._gate(_counts(bond=0, members=big),
                   _counts(bond=1, members=worse), _MP, _MP)["passes"] is False
    # A count that rises with no matched restraint crossing says so,
    # rather than quoting a member that improved. Here the one matched
    # bond came back from 9.0 to 4.0, so whatever raised the count is a
    # restraint evaluable only after the run and the reason reports that
    # rather than attributing the rise to the member it can see.
    g = E._gate(_counts(bond=1, members=worse),
                _counts(bond=2, members=big), _MP, _MP)
    reason = next(r for r in g["reasons"] if r.startswith("bond"))
    assert "NO restraint evaluable in both models crossed the bar" in reason
    mag = g["magnitude"]["bond"]
    assert mag["n_crossed"] == 0 and mag["n_came_back"] == 1


def test_the_record_omits_the_member_map_and_counts_it_instead():
    """The per-restraint map can hold tens of thousands of rows, so the
    record carries its size and not the map."""
    full = _counts(bond=1, members=_members(_BEFORE_FIVE))
    thin = E._without_members(full)
    assert "per_restraint" not in thin
    assert thin["per_restraint_members"] == 5
    assert thin["bond"] == 1 and thin["angle"] == 2


# ------------------------------------------- the link angles, by measurement

@pytest.mark.parametrize("atoms,expect,why", [
    (["N", "CA", "C"], False, "tau, which lies wholly inside its residue"),
    (["CA", "C", "N"], True, "the peptide link"),
    (["C", "N", "CA"], True, "the peptide link, written the other way"),
    (["O", "C", "N"], True,
     "1505 of the corpus's 4630 link rows, and the framing a set test "
     "cannot see"),
    (["C", "N", "CD"], True, "the proline link"),
    (["O3'", "P", "O5'"], True, "the phosphodiester link"),
    (["P", "O3'", "C3'"], True, "the phosphodiester link, other framing"),
    (["OP1", "P", "O3'"], True, "the phosphodiester link at a free oxygen"),
    (["CB", "CA", "C"], False, "an ordinary side-chain angle"),
    (["CB", "CA"], False, "not three atoms"),
])
def test_a_link_is_told_from_an_intra_residue_angle(atoms, expect, why):
    """A link angle is told from tau by its vertex, not by its atom set.

    `{"CA","C","N"}` and `{"C","N","CA"}` are the same set, and `N-CA-C`
    has it too, so a test on the set recognises one framing of the link
    and calls tau a link. The rule reads `N` and `C` both present with a
    vertex other than `CA`, or `P` and `O3'` both present. Both
    directions are controlled here.
    """
    from depverdict.geometry.library import spans_a_peptide_bond
    assert spans_a_peptide_bond(atoms) is expect, why


def test_the_archives_own_link_attribute_wins_over_the_names():
    """The names are a fallback for a report that carries no attribute."""
    from depverdict.geometry.library import spans_a_peptide_bond
    assert spans_a_peptide_bond(["CB", "CA", "C"], "LINK1") is True
    assert spans_a_peptide_bond(["CB", "CA", "C"], None) is False


def test_a_link_framing_the_old_set_test_missed_is_not_written():
    """No one-residue keyword is written for O-C-N, which spans the
    peptide link."""
    b = E.restraint_lines([_t(atoms=["O", "C", "N"])])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "spans_a_peptide_bond"


def test_the_tau_angle_is_restrained_rather_than_refused():
    """N-CA-C lies within one residue, so it is restrained."""
    b = E.restraint_lines([_t(atoms=["N", "CA", "C"])])
    assert b["n_sent"] == 1
    assert "atom N" in b["lines"][0] and "atom CA" in b["lines"][0]


# ------------------------------------------------- the insertion code

def test_a_residue_with_an_insertion_code_is_skipped_not_guessed():
    """The keyword names a residue by number alone."""
    b = E.restraint_lines([_t(icode="A")])
    assert b["n_sent"] == 0
    assert b["skipped"][0]["why"] == "has_an_insertion_code"


def test_a_blank_insertion_code_is_not_an_insertion_code():
    assert E.restraint_lines([_t(icode=" ")])["n_sent"] == 1
    assert E.restraint_lines([_t(icode="")])["n_sent"] == 1


# ----------------------------------------- the denominator and the reasons

def test_what_is_scored_is_what_was_restrained():
    """A skipped target cannot clear, so it is not scored.

    `restraint_lines` records the targets it sent, and the arm is scored
    on those. Scoring the whole input list would leave `all_cleared`
    false whenever a report holds one link angle, and no arm would ship.
    """
    b = E.restraint_lines([_t(), _t(atoms=["O", "C", "N"], seqid=40)])
    assert b["n_sent"] == 1 and len(b["skipped"]) == 1
    assert [t["seqid"] for t in b["sent"]] == [32]


def test_an_arm_that_ran_and_met_the_gate_is_not_called_did_not_run():
    arm = {"ran": True, "gate": {"passes": True, "reasons": []},
           "per_target": {"all_cleared": False, "cleared": 1, "n": 3,
                          "not_measured": 0}}
    why = E._why_not(arm)
    assert "did not run" not in why
    assert "cleared 1 of 3" in why


def test_an_arm_that_did_not_run_says_so_with_its_reason():
    assert "did not run" in E._why_not({"ran": False, "why": "REFMAC died"})
    assert "REFMAC died" in E._why_not({"ran": False, "why": "REFMAC died"})


# ------------------------------------------------------ declared precision

def test_a_molprobity_rise_inside_the_tools_own_printing_is_not_a_rise():
    """The package declares 0.01 to be what its printing can explain."""
    from depverdict.validate.molprobity import TOLERANCE
    assert TOLERANCE == 0.01
    g = E._gate(_CLEAN, _CLEAN, _MP, dict(_MP, clashscore=3.0 + TOLERANCE))
    assert g["passes"] is True
    g2 = E._gate(_CLEAN, _CLEAN, _MP, dict(_MP, clashscore=3.0 + 0.02))
    assert g2["passes"] is False
    assert any("clashscore" in r for r in g2["reasons"])


def test_the_member_counts_are_split_at_the_measurements_precision():
    """A change of 0.01 cannot be told from the rounding that produced it."""
    before = _counts(bond=0, members=_members([
        _r(seqid=1, z=1.00), _r(seqid=2, z=1.00), _r(seqid=3, z=1.00)]))
    after = _counts(bond=0, members=_members([
        _r(seqid=1, z=1.01), _r(seqid=2, z=1.50), _r(seqid=3, z=0.50)]))
    mag = E._gate(before, after, _MP, _MP)["magnitude"]["bond"]
    assert mag["n_unchanged_within_precision"] == 1
    assert mag["n_worsened"] == 1 and mag["n_improved"] == 1
    assert mag["precision"] == 0.01


def test_the_median_is_the_median_and_not_the_upper_middle():
    assert E._median([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)
    assert E._median([1.0, 2.0, 3.0]) == pytest.approx(2.0)


# ------------------------------- the model in hand, not the report's model

def test_the_route_scores_its_targets_against_the_model_it_is_given(
        tmp_path, monkeypatch):
    """A report's flag is about the model that was uploaded.

    By the time a depositor acts on a report the model has usually moved,
    so each target is measured in the model the route is given, and one
    already inside the report's bar is not restrained. In one refinement
    round the report flagged `8` angles this route accepts, `6` were
    already inside the bar in the model the round started from, and `2`
    remained to restrain.

    A target that is already clear clears in both arms. A run over all
    `8` would report `8` of `8` against the control's `8` of `8`, and the
    comparison with the control would attribute nothing to the restraint.

    The arms are not run here. The control exercises the scoring that
    happens before them, with the measurement planted so that the branch
    under test is the one taken.
    """
    seen = {}

    def _fake_measure(model, chain, seqid, atoms, icode=""):
        # A/131 is still past the bar. A/32 is inside it.
        seen[(chain, seqid)] = True
        if (chain, seqid) == ("A", 131):
            return {"measured": True, "value": 107.364, "resname": "LEU"}
        return {"measured": True, "value": 109.40, "resname": "ARG"}

    monkeypatch.setattr(E, "measure_angle", _fake_measure)
    monkeypatch.setattr(E, "_library_counts",
                        lambda m: {"bond": 0, "angle": 0, "plane": 0})

    def _no_arms(*a, **k):
        raise RuntimeError("the arms are not exercised by this control")

    monkeypatch.setattr("depverdict.refine.local.refine_locally", _no_arms)
    monkeypatch.setattr("depverdict.validate.molprobity.measure",
                        lambda *a, **k: {"clashscore": 1.0,
                                         "rotamer_outlier_percent": 0.0})
    targets = [
        _t(chain="A", seqid=131, atoms=["CA", "CB", "CG"],
           report_mean=113.8, report_stdev=1.0),
        _t(chain="A", seqid=32, atoms=["CB", "CA", "C"],
           report_mean=109.46, report_stdev=1.84),
    ]
    rec = E.solve("model.cif", "sf.mtz", targets, str(tmp_path / "out"))
    b = rec["restraints"]
    assert b["n_sent"] == 1, b
    assert [t["seqid"] for t in b["sent"]] == [131]
    assert b["n_already_within_the_bar"] == 1
    gone = b["already_within_the_bar"][0]
    assert gone["where"] == "A/32"
    assert "already within the report's own bar" in gone["why"]
    assert gone["z_now"] == pytest.approx(-0.03, abs=0.02)


def test_an_angle_that_cannot_be_measured_is_restrained_not_assumed_clear(
        tmp_path, monkeypatch):
    """An absent value is not a value inside the bar."""
    monkeypatch.setattr(E, "measure_angle",
                        lambda *a, **k: {"measured": False,
                                         "why": "no atom CG in A/131 LEU"})
    monkeypatch.setattr(E, "_library_counts",
                        lambda m: {"bond": 0, "angle": 0, "plane": 0})
    monkeypatch.setattr("depverdict.refine.local.refine_locally",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("not exercised")))
    monkeypatch.setattr("depverdict.validate.molprobity.measure",
                        lambda *a, **k: {"clashscore": 1.0,
                                         "rotamer_outlier_percent": 0.0})
    rec = E.solve("model.cif", "sf.mtz", [_t()], str(tmp_path / "out"))
    b = rec["restraints"]
    assert b["n_sent"] == 1
    assert b["n_already_within_the_bar"] == 0
    assert b["sent"][0]["not_measured_before"].startswith("no atom")


# --------------------------------------- keywords reaching both arms

def test_a_keyword_carrying_an_external_restraint_is_refused():
    """The control arm is defined by having none of them."""
    with pytest.raises(ValueError) as e:
        E.solve("m", "s", [], "/tmp/nowhere",
                keywords=["exte angl firs chai A resi 1 atom N"])
    assert "control arm is defined by having none" in str(e.value)


def test_an_ordinary_keyword_is_recorded_as_reaching_both_arms(
        tmp_path, monkeypatch):
    """A caller's keyword reaches both arms, so a round refined at a
    given X-ray weight can be reproduced through this route."""
    monkeypatch.setattr(E, "measure_angle",
                        lambda *a, **k: {"measured": True, "value": 107.0,
                                         "resname": "LEU"})
    monkeypatch.setattr(E, "_library_counts",
                        lambda m: {"bond": 0, "angle": 0, "plane": 0})
    got = {}

    def _capture(*a, **k):
        got["extra"] = list(k.get("extra_keywords") or [])
        raise RuntimeError("stop after the first arm")

    monkeypatch.setattr("depverdict.refine.local.refine_locally", _capture)
    monkeypatch.setattr("depverdict.validate.molprobity.measure",
                        lambda *a, **k: {"clashscore": 1.0,
                                         "rotamer_outlier_percent": 0.0})
    rec = E.solve("model.cif", "sf.mtz",
                  [_t(chain="A", seqid=131, atoms=["CA", "CB", "CG"],
                      report_mean=113.8, report_stdev=1.0)],
                  str(tmp_path / "out"),
                  keywords=["weight matrix 0.001"])
    assert rec["restraints"]["keywords_both_arms"] == ["weight matrix 0.001"]
    assert got["extra"][0] == "weight matrix 0.001"


# ------------------------------------------ a result that does not move

def test_ccp4_programs_run_single_threaded_unless_the_caller_says_otherwise():
    """A gate keyed on a clashscore does not depend on machine load.

    CCP4 programs are run with the thread count pinned to one, which
    fixes the order of the floating-point arithmetic. A local refinement
    repeated four times from byte-identical keyword files, with nothing
    else running, gave the identical model each time. One run made while
    other CCP4 work was running gave a different model: the clashscore
    moved from `2.76` to `3.10` while R-free moved by `0.0001`. A
    clashscore counts contacts past a `0.4` Angstrom overlap, so a
    difference too small to show in R-free moves two or three contacts
    across the line.

    The caller keeps the override, because the cost of one thread is
    wall-clock time on a large refinement.
    """
    import os
    from unittest import mock
    from depverdict import ccp4
    seen = {}

    def _fake_run(argv, **kw):
        seen["env"] = dict(kw.get("env") or {})

        class _R:
            returncode, stdout, stderr = 0, "", ""
        return _R()

    with mock.patch.object(ccp4.process_tree, "run", _fake_run), \
            mock.patch.object(ccp4, "setup_script", lambda: None), \
            mock.patch.object(ccp4, "already_sourced", lambda: True):
        ccp4.run(["true"])
    assert seen["env"].get("OMP_NUM_THREADS") == "1"
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        assert seen["env"].get(v) == "1", v

    # The caller keeps the override.
    with mock.patch.object(ccp4.process_tree, "run", _fake_run), \
            mock.patch.object(ccp4, "setup_script", lambda: None), \
            mock.patch.object(ccp4, "already_sourced", lambda: True):
        ccp4.run(["true"], extra_env={"OMP_NUM_THREADS": "8"})
    assert seen["env"].get("OMP_NUM_THREADS") == "8"


def test_an_inherited_thread_setting_is_not_overridden():
    """The pin is applied with `setdefault`, so a value already set in the
    environment is kept."""
    import os
    from unittest import mock
    from depverdict import ccp4
    seen = {}

    def _fake_run(argv, **kw):
        seen["env"] = dict(kw.get("env") or {})

        class _R:
            returncode, stdout, stderr = 0, "", ""
        return _R()

    with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}), \
            mock.patch.object(ccp4.process_tree, "run", _fake_run), \
            mock.patch.object(ccp4, "setup_script", lambda: None), \
            mock.patch.object(ccp4, "already_sourced", lambda: True):
        ccp4.run(["true"])
    assert seen["env"].get("OMP_NUM_THREADS") == "4"


# -------------------------------------------- three ways to have no line

def test_no_target_offered_is_not_every_target_skipped(tmp_path):
    """Nothing was asked, so nothing was measured about the model."""
    rec = E.solve("m.cif", "s.mtz", [], str(tmp_path / "a"))
    assert rec["ran"] is False
    assert rec["why"] == "no target was offered"
    assert "not a finding about the model" in rec["what_this_means"]


def test_every_target_already_clear_says_there_is_nothing_to_correct(
        tmp_path, monkeypatch):
    """Distinct from a target being skipped as unrestrainable."""
    monkeypatch.setattr(E, "measure_angle",
                        lambda *a, **k: {"measured": True, "value": 109.46,
                                         "resname": "ARG"})
    rec = E.solve("m.cif", "s.mtz", [_t()], str(tmp_path / "b"))
    assert rec["ran"] is False
    assert "already within the report's own bar" in rec["why"]
    assert "nothing to correct" in rec["what_this_means"]
    assert rec["restraints"]["n_already_within_the_bar"] == 1


def test_a_skipped_target_still_reports_the_skip(tmp_path):
    """A link angle cannot be restrained by this keyword, which is a
    different finding from having no target."""
    rec = E.solve("m.cif", "s.mtz", [_t(atoms=["O", "C", "N"])],
                  str(tmp_path / "c"))
    assert rec["ran"] is False
    assert rec["why"] == "no target yielded a restraint line"
    assert rec["restraints"]["skipped"][0]["why"] == "spans_a_peptide_bond"



# ----------------- an arm is a refinement and is gated as one

_LIB = {"bond": 0, "plane": 0, "angle": 2}
_MP_B = {"clashscore": 7.29, "rotamer_outlier_percent": 5.68}
_MP_A = {"clashscore": 7.42, "rotamer_outlier_percent": 5.22}
_OUT_B = {"molprobity_clashes": 59, "rotamer_outliers": 25,
          "ramachandran_outliers": 1, "r_free": 0.3048}
_OUT_A = {"molprobity_clashes": 60, "rotamer_outliers": 23,
          "ramachandran_outliers": 1, "r_free": 0.2989}


def test_an_arm_that_raises_the_clashscore_and_lowers_the_total_passes():
    """An arm is a refinement and is gated as one.

    The fixture is shaped like one refinement arm: clashscore up
    by 0.13, R-free lower, total validation outliers lower. Under the
    two-score rule, which is set for a correction that moves a few
    atoms, the arm is refused. With the outlier counts supplied it is
    judged by the refinement rule and passes.
    """
    from depverdict.refine import external
    old = external._gate(_LIB, _LIB, _MP_B, _MP_A)
    assert old["passes"] is False
    assert any("clashscore rose" in r for r in old["reasons"]), old["reasons"]

    new = external._gate(_LIB, _LIB, _MP_B, _MP_A,
                         outliers_before=_OUT_B, outliers_after=_OUT_A)
    assert new["passes"] is True, new["reasons"]
    assert "a refinement" in new["judged_as"]
    assert new["refinement_rule"]["total"]["before"] == 85
    assert new["refinement_rule"]["total"]["after"] == 84
    # The score that worsened stays in the record and does not decide.
    assert new["scores"]["clashscore"] == {"before": 7.29, "after": 7.42,
                                           "decides": False}


def test_an_arm_whose_total_rises_is_refused():
    from depverdict.refine import external
    worse = dict(_OUT_A, molprobity_clashes=66)
    g = external._gate(_LIB, _LIB, _MP_B, _MP_A,
                       outliers_before=_OUT_B, outliers_after=worse)
    assert g["passes"] is False
    assert any("total validation outliers rose, 85 to 90" in r
               for r in g["reasons"]), g["reasons"]


def test_an_arm_whose_r_free_rises_is_refused():
    from depverdict.refine import external
    g = external._gate(_LIB, _LIB, _MP_B, _MP_A, outliers_before=_OUT_B,
                       outliers_after=dict(_OUT_A, r_free=0.3081))
    assert g["passes"] is False
    assert any("R-free rose" in r for r in g["reasons"]), g["reasons"]


def test_an_arm_with_a_count_missing_is_not_shown_to_be_unharmed():
    """An absent count fails the gate, as an absent score does."""
    from depverdict.refine import external
    g = external._gate(_LIB, _LIB, _MP_B, _MP_A, outliers_before=_OUT_B,
                       outliers_after=dict(_OUT_A,
                                           ramachandran_outliers=None))
    assert g["passes"] is False
    assert g["unmeasured"], g
    assert any("NOT MEASURED" in r for r in g["reasons"])


def test_a_geometry_class_that_rises_still_refuses_the_arm():
    """The rule for a refinement replaces the two scores and nothing else."""
    from depverdict.refine import external
    g = external._gate(_LIB, dict(_LIB, angle=5), _MP_B, _MP_A,
                       outliers_before=_OUT_B, outliers_after=_OUT_A)
    assert g["passes"] is False
    assert any("angle outliers rose" in r for r in g["reasons"])
