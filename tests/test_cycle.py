# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the cycle orchestrator's decisions.

The reference case is `test_round8_is_rejected`. Round 8 of a worked
deposition was judged independently: the wwPDB validation service reported
more clashing pairs and more rotamer outliers for a refitting that raised
the density score on every residue it moved. The judge has to reject it.

The figures are invented. Each comparison below carries the difference
the round 5 and round 8 validation reports showed, which is all the judge
reads, and none of the reports' own values. These controls assert the
decision given the measurement, not the measurement.
"""
import pytest

from depverdict.refine import cycle


ROUND5 = {"clashing_pairs": 34, "rotamer_outliers": 17, "r_free": 0.3323}
ROUND8 = {"clashing_pairs": 49, "rotamer_outliers": 21, "r_free": 0.3328}


def test_round8_is_rejected():
    """The independently judged reference case is not accepted."""
    j = cycle.judge(ROUND5, ROUND8, r_free_interval=0.0030)
    assert j["accepted"] is False
    assert set(j["failed_criteria"]) == {"clashing_pairs", "rotamer_outliers"}
    # The rejection is on the two quantities the refitting does not
    # optimise, not on the one it does.
    assert j["verdicts"]["clashing_pairs"] == "FAIL"
    assert j["verdicts"]["rotamer_outliers"] == "FAIL"


def test_round8_r_free_alone_would_not_have_caught_it():
    """R-free alone does not separate the reference case.

    R-free moved across round 8 by less than a free set of a thousand
    to a few thousand reflections resolves, so a loop judged on R-free
    alone would accept a cycle that added 15 clashes and 4 rotamer
    outliers. The judge therefore does not rest on R-free, and
    an UNDECIDED criterion is counted as undecided rather than as a pass.
    """
    j = cycle.judge(ROUND5, ROUND8, r_free_interval=0.0030)
    assert j["verdicts"]["r_free"] == "UNDECIDED"
    assert j["n_undecided"] == 1


def test_an_improvement_is_accepted():
    """Negative control for the judge: an improvement is accepted.

    A judge that rejected everything would pass the reference case. A
    cycle that lowers both counts is accepted.
    """
    better = {"clashing_pairs": 29, "rotamer_outliers": 15, "r_free": 0.3277}
    j = cycle.judge(ROUND5, better, r_free_interval=0.0030)
    assert j["accepted"] is True
    assert j["failed_criteria"] == []
    assert j["verdicts"]["r_free"] == "PASS"


def test_no_change_is_accepted_but_establishes_nothing():
    """An unchanged cycle is accepted and establishes nothing.

    Acceptance is "nothing got worse", which is what the module says it
    is. R-free is UNDECIDED, and `what_acceptance_means` states that
    acceptance is not an improvement.
    """
    same = dict(ROUND5)
    j = cycle.judge(ROUND5, same, r_free_interval=0.0030)
    assert j["accepted"] is True
    assert j["verdicts"]["r_free"] == "UNDECIDED"
    assert "does not mean the model improved" in j["what_acceptance_means"]


def test_a_worse_r_free_past_the_interval_fails():
    worse = {"clashing_pairs": 34, "rotamer_outliers": 17, "r_free": 0.3377}
    j = cycle.judge(ROUND5, worse, r_free_interval=0.0030)
    assert j["accepted"] is False
    assert j["failed_criteria"] == ["r_free"]


def test_an_unmeasured_r_free_is_undecided_not_a_pass():
    """An empty comparison is not evidence.

    With no R-free on one side nothing was compared, so the verdict is
    UNDECIDED and is counted. Reported as a pass it would read as a
    criterion met.
    """
    a = {"clashing_pairs": 34, "rotamer_outliers": 17, "r_free": None}
    j = cycle.judge(ROUND5, a, r_free_interval=0.0030)
    assert j["verdicts"]["r_free"] == "UNDECIDED"
    assert j["n_undecided"] >= 1


def test_no_interval_is_undecided_not_a_pass():
    """A difference with no interval establishes nothing about itself."""
    a = {"clashing_pairs": 34, "rotamer_outliers": 17, "r_free": 0.3227}
    j = cycle.judge(ROUND5, a, r_free_interval=None)
    assert j["verdicts"]["r_free"] == "UNDECIDED"


def test_registration_refuses_to_continue_under_changed_criteria(tmp_path):
    """A run cannot be continued once the criteria have moved."""
    cycle.register(str(tmp_path), model="m.cif", mtz="d.mtz")
    import json
    p = tmp_path / "cycle_registration.json"
    reg = json.loads(p.read_text())
    reg["criteria"] = {"accept_a_cycle_when": "anything at all"}
    p.write_text(json.dumps(reg))
    with pytest.raises(cycle.CycleAborted):
        cycle.register(str(tmp_path), model="m.cif", mtz="d.mtz")


def test_registration_is_written_before_anything_runs(tmp_path):
    reg = cycle.register(str(tmp_path), model="m.cif", mtz="d.mtz")
    assert (tmp_path / "cycle_registration.json").exists()
    assert reg["criteria"] is cycle.CRITERIA
    assert "r_free" in reg["criteria"]["what_is_not_optimised_by_the_refit"]


# ===================================================================
# R-free as a declared, optional criterion
# ===================================================================
#
# R-free is a row of the measure table, evaluated by its own function: it
# enters `compared` when both sides carry it, enters `not_evaluated` when
# neither does, and can be named in `require`. The arms below pin each of
# those, and `test_no_verdict_moved_by_tabling_r_free` pins three verdicts
# that its being tabled leaves as they are.

BOTH = {"clashing_pairs": 10, "rotamer_outliers": 17, "r_free": 0.3323}
NEITHER = {"clashing_pairs": 10, "rotamer_outliers": 17}


def test_r_free_is_compared_when_both_sides_carry_it():
    """`compared` is what `require` is answered from, so a criterion
    evaluated outside the table has to enter it or the requirement is
    unsatisfiable by construction."""
    for label, after, interval in (
            ("falls past the interval",
             {**BOTH, "r_free": 0.3227}, 0.0030),
            ("rises past the interval",
             {**BOTH, "r_free": 0.3427}, 0.0030),
            ("moves inside the interval",
             {**BOTH, "r_free": 0.3327}, 0.0030),
            ("no interval given", {**BOTH, "r_free": 0.3427}, None)):
        j = cycle.judge(BOTH, after, r_free_interval=interval)
        assert "r_free" in j["compared"], label
        assert "r_free" in j["direction"]["improved"] \
            + j["direction"]["unchanged"] + j["direction"]["worsened"], label


def test_an_unmeasured_r_free_is_not_evaluated_and_says_so():
    """Absent from both sides is an absence of measurement, which is a
    different state from a comparison that could not resolve.

    It carries no verdict, so the readable log cannot print one
    criterion twice under two different words.
    """
    j = cycle.judge(NEITHER, NEITHER)
    assert "r_free" in j["not_evaluated"]
    assert "not a pass" in j["not_evaluated"]["r_free"]
    assert "r_free" not in j["verdicts"]
    assert "r_free" not in j["compared"]


def test_a_caller_may_require_r_free():
    """Both halves. A required R-free that falls past the interval is
    judged and accepted, and a required R-free that neither side carries
    is NOT JUDGED."""
    j = cycle.judge(BOTH, {**BOTH, "r_free": 0.3227},
                    r_free_interval=0.0030, require=("r_free",))
    assert j["not_judged"] is False
    assert j["accepted"] is True
    j = cycle.judge(NEITHER, NEITHER, require=("r_free",))
    assert j["not_judged"] is True
    assert j["accepted"] is False
    assert "r_free" in j["required_but_not_compared"]


def test_the_driver_does_not_require_r_free():
    """R-free is optional by policy, and this arm enforces it.

    R-free needs a refinement program and a free set. Requiring it would
    make every cycle on a machine with neither NOT JUDGED, which is the
    same reason the local counts are not required.
    """
    from depverdict.orchestrate import driver
    assert "r_free" not in driver.REQUIRE
    assert "r_free" not in cycle.PRIMARY_CRITERIA


def test_the_policy_is_in_the_registered_criteria():
    """A policy that exists only in the code applying it is one a reader
    cannot tell was fixed in advance."""
    policy = cycle.CRITERIA["r_free_policy"]
    assert "OPTIONAL" in policy
    # The registered text names the interval the driver computes for every
    # cycle from its own free set. A text saying nothing computes one
    # would contradict `driver.iterate`, which calls
    # `paired.free_set_interval` on each cycle's pair of maps.
    assert "free_set_interval" in policy
    assert "UNDECIDED in every run" not in policy
    assert "require=('r_free',)" in policy


def test_exactly_one_measure_declares_its_own_evaluator():
    """The generic loop skips an entry that declares its own evaluator,
    so the set of entries doing so is pinned: a further entry acquiring
    the field would stop being compared by the loop."""
    declaring = [m["key"] for m in cycle.MEASURES if m.get("evaluated_by")]
    # Eight entries declare one, each for a stated reason. R-free is
    # three-valued against a per-run interval. The total of validation
    # outliers is a sum that decides only for a refinement, and so is the
    # standard-geometry count, which the caller measures on both models
    # with one external program run and passes in. Agreement
    # with the declared component is three-valued and decides only for
    # an operation whose claim is `declared_composition`. The contacts at
    # a zone refinement's moved atoms, its targets and its collateral
    # restraints are evaluated only for a correction by zone refinement,
    # and a measurement not made leaves each NOT JUDGED. R-free against
    # the run's input is evaluated after the rules that demote a verdict to
    # advisory, so that it decides for every operation (version 14).
    assert declaring == ["total_validation_outliers",
                         "standard_geometry_outliers", "r_free",
                         "r_free_against_run_input",
                         "declared_composition",
                         "zone_contacts_at_moved_atoms",
                         "zone_targets_closer_to_the_ideal",
                         "zone_restraints_kept_inside_collateral_z"
                         ], declaring
    for m in cycle.MEASURES:
        if not m.get("evaluated_by"):
            assert m["tolerance"] is not None, m["key"]


def test_the_rollback_reason_names_r_free_with_its_numbers():
    """The driver names a failed criterion through the measure table and
    filters its reasons by that name, so R-free, as a row of the table,
    gives a rollback reason carrying its name and its figures."""
    from depverdict.orchestrate import driver
    assert driver._name_of("r_free") == "R-free"
    j = cycle.judge(BOTH, {**BOTH, "r_free": 0.3549},
                    r_free_interval=0.0050)
    assert j["failed_criteria"] == ["r_free"]
    name = driver._name_of("r_free")
    matched = [r for r in j["reasons"] if r.startswith(name)]
    assert matched, j["reasons"]
    assert "+0.0226" in matched[0]


def test_no_verdict_moved_by_tabling_r_free():
    """Tabling R-free does not tighten the judge.

    Three verdicts are pinned: an unmeasured R-free does not block, a
    change inside the interval does not block, and a resolvable rise
    rejects.
    """
    j = cycle.judge(NEITHER, NEITHER)
    assert j["accepted"] is True, "an unmeasured R-free must not block"
    j = cycle.judge(BOTH, {**BOTH, "r_free": 0.3327},
                    r_free_interval=0.0030)
    assert j["accepted"] is True
    assert j["verdicts"]["r_free"] == "UNDECIDED"
    j = cycle.judge(BOTH, {**BOTH, "r_free": 0.3427},
                    r_free_interval=0.0030)
    assert j["accepted"] is False
    assert j["failed_criteria"] == ["r_free"]


def test_no_criterion_claims_independence_an_operation_contradicts():
    """Which operations select on each quantity is computed over the
    catalogue.

    Independence of a criterion from the operations is a claim about the
    whole set, so each measure names the operations that select on it
    rather than carrying one boolean. The coordinate-writing operations
    that refuse their own write on the two primary quantities are named
    by both, because for those the judge re-applies a test the operation
    already applied.

    The set is derived from two signals that exist independently of the
    measure table: the implementing function taking a `molprobity_gate`
    argument, and the implementing function calling MolProbity itself.
    A field added only for this control to read would make it circular.
    """
    import ast
    import importlib
    import inspect
    import pathlib

    from depverdict.orchestrate import catalogue

    consults = ("verdict_for_write", "measure", "clashscore", "rotalyze")
    aliases = ("molprobity", "_mp")
    gated, proposers = set(), set()
    unreadable = []
    for op in catalogue.OPERATIONS:
        rec = catalogue.operation(op.id)
        call = rec.get("call") or {}
        mod_name, fn_name = call.get("module"), call.get("function")
        if not mod_name or not fn_name:
            continue
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name)
            sig = "molprobity_gate" in inspect.signature(fn).parameters
            tree = ast.parse(pathlib.Path(inspect.getfile(mod)).read_text())
            site = any(
                isinstance(n, ast.Attribute) and n.attr in consults
                and isinstance(n.value, ast.Name) and n.value.id in aliases
                for d in ast.walk(tree)
                if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))
                and d.name == fn_name
                for n in ast.walk(d))
        except Exception as exc:                            # noqa: BLE001
            unreadable.append(f"{op.id}: {type(exc).__name__}: {exc}")
            continue
        if (sig or site) and rec.get("kind") == "writes_coordinates":
            gated.add(op.id)
        if any("molprobity" in str(p) for p in (rec.get("preconditions")
                                                or [])) \
                and rec.get("kind") == "proposes":
            proposers.add(op.id)

    # An empty derivation is not a pass: a walk that matched nothing
    # would assert nothing and read as agreement.
    assert gated, (f"no coordinate-writing operation was found to gate "
                   f"its own write on MolProbity, so this control "
                   f"compared nothing. Unreadable: {unreadable}")
    assert not unreadable, unreadable

    for m in cycle.MEASURES:
        assert "independent_of_every_operation_here" not in m, m["key"]
        assert isinstance(m["selects_for_operations"], tuple), m["key"]
        for name in m["selects_for_operations"]:
            catalogue.operation(name)        # raises on an unknown id
        if m["primary"]:
            missing = gated - set(m["selects_for_operations"])
            assert not missing, (
                f"{m['key']} does not name {sorted(missing)}, which gate "
                f"their own write on it")
    by_key = {m["key"]: m for m in cycle.MEASURES}
    assert by_key["clashing_pairs"]["selects_for_operations"] == (), (
        "no operation's gate runs the local pair count, which is the "
        "whole reason it is kept")
    for key in ("rotamer_outlier_percent", "rotamer_outliers"):
        missing = proposers - set(by_key[key]["selects_for_operations"])
        assert not missing, f"{key} does not name {sorted(missing)}"


def test_which_criteria_no_gate_runs_is_computed_over_the_table():
    """The module prose names them, so the set is asserted here.

    Both the module docstring and the `clashing_pairs` row state which
    criteria no operation's gate runs. That is a claim about the whole
    table, so it is computed over the table and compared with the prose:
    a criterion added or re-pointed fails this control until the prose
    agrees.
    """
    # A row selected on by every operation of one claim names the claim
    # rather than the operations, and is not ungated.
    ungated = {m["key"] for m in cycle.MEASURES
               if not m["selects_for_operations"]
               and not m.get("selected_by_claim")}
    from depverdict.orchestrate import catalogue
    for m in cycle.MEASURES:
        if m.get("selected_by_claim"):
            assert m["selected_by_claim"] in catalogue._CLAIM_MEANS, m["key"]
    assert ungated == {"clashing_pairs", "r_free",
                       "r_free_against_run_input",
                       "total_validation_outliers",
                       "standard_geometry_outliers",
                       "zone_contacts_at_moved_atoms",
                       "zone_targets_closer_to_the_ideal",
                       "zone_restraints_kept_inside_collateral_z"}, (
        f"the prose in this module names `clashing_pairs`, R-free, R-free "
        f"against the run's input, the total of validation outliers, the standard-geometry count and "
        f"the three criteria of a zone "
        f"refinement as the criteria no operation's gate runs; the table "
        f"now says {sorted(ungated)}")
    assert "Eight criteria here are run by no operation's" in (
        cycle.__doc__ or ""), "the module prose no longer says eight"
    # Of these, `clashing_pairs` reaches a verdict and R-free is
    # UNDECIDED without a caller-supplied interval.
    j = cycle.judge(BOTH, {**BOTH, "r_free": 0.3427})
    assert j["verdicts"]["r_free"] == "UNDECIDED"
    assert j["verdicts"]["clashing_pairs"] in ("PASS", "FAIL", "ADVISORY")



# ------------------- the rule for a refinement (`CRITERIA_VERSION` 4)

#: A refinement that lowers R-free, lowers the clashscore, removes two
#: rotamer outliers and four MolProbity clashes, and raises the local
#: heavy-atom contact count by one.
REF_BEFORE = {"clashscore": 7.29, "rotamer_outlier_percent": 5.68,
              "clashing_pairs": 9, "rotamer_outliers": 25,
              "molprobity_clashes": 59, "ramachandran_outliers": 1,
              "r_free": 0.3048}
REF_AFTER = {"clashscore": 6.78, "rotamer_outlier_percent": 5.22,
             "clashing_pairs": 10, "rotamer_outliers": 23,
             "molprobity_clashes": 55, "ramachandran_outliers": 1,
             "r_free": 0.2983}
PRIMARY = cycle.PRIMARY_CRITERIA


def test_the_local_contact_count_does_not_overrule_the_clashscore():
    """It rose by one while the clashscore fell, and it does not decide."""
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=PRIMARY)
    assert j["verdicts"]["clashscore"] == "PASS"
    assert j["verdicts"]["clashing_pairs"] == "ADVISORY"
    assert "clashing_pairs" not in j["failed_criteria"]
    assert j["accepted"] is True
    assert "does not decide" in j["advisory"]["clashing_pairs"]


def test_the_contact_count_still_decides_where_the_clashscore_is_absent():
    """It is then the only measure of contacts the cycle has."""
    b = {k: v for k, v in REF_BEFORE.items() if k != "clashscore"}
    a = {k: v for k, v in REF_AFTER.items() if k != "clashscore"}
    j = cycle.judge(b, a)
    assert j["verdicts"]["clashing_pairs"] == "FAIL"
    assert "clashing_pairs" in j["failed_criteria"]
    assert j["accepted"] is False


def test_and_it_decides_where_the_clashscore_worsened_too():
    worse = dict(REF_AFTER, clashscore=7.80)
    j = cycle.judge(REF_BEFORE, worse, require=PRIMARY)
    assert j["verdicts"]["clashscore"] == "FAIL"
    assert j["verdicts"]["clashing_pairs"] == "FAIL"
    assert j["accepted"] is False


def test_a_refinement_is_kept_when_r_free_and_the_total_do_not_rise():
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=PRIMARY, refinement=True)
    assert j["accepted"] is True, j["failed_criteria"]
    assert j["verdicts"]["total_validation_outliers"] == "PASS"
    assert j["verdicts"]["r_free"] == "PASS"
    t = j["refinement_rule"]["total"]
    assert (t["before"], t["after"]) == (85, 79), t
    assert "a refinement" in j["judged_as"]


def test_a_refinement_whose_clashscore_worsens_is_refused():
    """Criteria version 13: the clashscore decides a refinement.

    A refinement that raises the clashscore by 0.13 and removes more
    rotamer outliers than it adds clashes was kept under version 12, the
    clashscore reported as advisory, because only the total decided. The
    archive's harm guard judges the clashscore on its own, so such a
    refinement made a guarded metric worse while passing the rule. It is
    now refused on the clashscore, with the total still reported.
    """
    after = dict(REF_AFTER, clashscore=7.42, molprobity_clashes=60,
                 rotamer_outliers=23)
    j = cycle.judge(REF_BEFORE, after, require=PRIMARY, refinement=True)
    assert j["accepted"] is False
    assert j["failed_criteria"] == ["clashscore"]
    assert (j["refinement_rule"]["total"]["before"],
            j["refinement_rule"]["total"]["after"]) == (85, 84)
    assert j["refinement_rule"]["total"]["rose"] is False
    # A rise within the program's printed precision is not a rise.
    within = dict(REF_AFTER, clashscore=7.30)
    assert cycle.judge(REF_BEFORE, within, require=PRIMARY,
                       refinement=True)["accepted"] is True


def test_a_refinement_whose_rotamer_percentage_worsens_is_refused():
    """Criteria version 13: the rotamer outlier percentage decides a
    refinement, and the local rotamer count stays advisory."""
    after = dict(REF_AFTER, rotamer_outlier_percent=5.80)
    j = cycle.judge(REF_BEFORE, after, require=PRIMARY, refinement=True)
    assert j["accepted"] is False
    assert "rotamer_outlier_percent" in j["failed_criteria"]


def test_a_refinement_may_not_spend_more_r_free_than_the_archive_tolerance():
    """Criteria version 13: R-free fails a refinement on a rise past the
    archive comparison's own tolerance, even inside the cycle's interval."""
    from depverdict import endtoend
    cap = endtoend.ARCHIVE_TOLERANCE["DCC_Rfree"]
    after = dict(REF_AFTER, r_free=REF_BEFORE["r_free"] + cap + 0.0005,
                 molprobity_clashes=50)
    j = cycle.judge(REF_BEFORE, after, r_free_interval=0.01,
                    require=PRIMARY, refinement=True)
    assert j["verdicts"]["r_free"] == "FAIL", j["reasons"]
    assert j["accepted"] is False
    inside = dict(after, r_free=REF_BEFORE["r_free"] + cap - 0.0005)
    j = cycle.judge(REF_BEFORE, inside, r_free_interval=0.01,
                    require=PRIMARY, refinement=True)
    assert j["verdicts"]["r_free"] != "FAIL", j["reasons"]


def test_a_refinement_is_refused_when_the_standard_geometry_count_rises():
    """Criteria version 13: the local standard-geometry count decides a
    refinement; a count not made is NOT JUDGED where it is required; with
    no count supplied it is not evaluated and not a pass."""
    sg = {"compared": True, "before": 3, "after": 5, "rose": True,
          "new": ["angle A 7  ", "angle A 9  "], "gone": []}
    req = tuple(PRIMARY) + (cycle.STANDARD_GEOMETRY_KEY,)
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=req, refinement=True,
                    standard_geometry_count=sg)
    assert j["accepted"] is False
    assert j["failed_criteria"] == [cycle.STANDARD_GEOMETRY_KEY]
    ok = dict(sg, after=3, rose=False, new=[])
    assert cycle.judge(REF_BEFORE, REF_AFTER, require=req, refinement=True,
                       standard_geometry_count=ok)["accepted"] is True
    missing = {"compared": False, "why_not": "the worker did not run"}
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=req, refinement=True,
                    standard_geometry_count=missing)
    assert j["accepted"] is False and j["not_judged"] is True
    assert cycle.STANDARD_GEOMETRY_KEY in j["required_but_not_compared"]
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=PRIMARY,
                    refinement=True)
    assert cycle.STANDARD_GEOMETRY_KEY in j["not_evaluated"]
    # For anything but a refinement the count is reported and never
    # decides.
    j = cycle.judge(REF_BEFORE, REF_AFTER, require=PRIMARY,
                    standard_geometry_count=sg)
    assert j["verdicts"][cycle.STANDARD_GEOMETRY_KEY] == "REPORTED"


def test_a_refinement_is_refused_when_the_total_rises():
    after = dict(REF_AFTER, molprobity_clashes=66)
    j = cycle.judge(REF_BEFORE, after, require=PRIMARY, refinement=True)
    assert j["accepted"] is False
    assert j["failed_criteria"] == ["total_validation_outliers"]


def test_a_refinement_is_refused_when_r_free_rises():
    after = dict(REF_AFTER, r_free=0.3061)
    j = cycle.judge(REF_BEFORE, after, require=PRIMARY, refinement=True)
    assert j["accepted"] is False
    assert "r_free" in j["failed_criteria"]
    # A rise the free set cannot resolve does not fail it where an
    # interval is supplied.
    j = cycle.judge(REF_BEFORE, after, r_free_interval=0.0030,
                    require=PRIMARY, refinement=True)
    assert j["accepted"] is True, j["failed_criteria"]
    assert j["verdicts"]["r_free"] == "UNDECIDED"


@pytest.mark.parametrize("gone", ["ramachandran_outliers",
                                  "rotamer_outliers", "r_free"])
def test_a_refinement_missing_a_count_is_not_judged_and_not_kept(gone):
    """An absent count is not a count of zero."""
    after = {k: v for k, v in REF_AFTER.items() if k != gone}
    j = cycle.judge(REF_BEFORE, after, require=PRIMARY, refinement=True)
    assert j["accepted"] is False
    assert j["not_judged"] is True, j
    assert j["required_but_not_compared"], j


def test_the_local_count_stands_in_for_the_clash_count_and_says_so():
    b = {k: v for k, v in REF_BEFORE.items() if k != "molprobity_clashes"}
    a = {k: v for k, v in REF_AFTER.items() if k != "molprobity_clashes"}
    r = cycle.refinement_rule(b, a)
    assert r["compared"] is True
    t = r["total"]
    assert t["local_contact_count_stands_in_for_molprobity_clashes"] is True
    assert t["components"][0] == "clashing_pairs"
    assert (t["before"], t["after"]) == (9 + 25 + 1, 10 + 23 + 1)


def test_nothing_changing_is_kept_and_is_said_to_be_nothing():
    """The declared uninformative result: kept, and not called a gain."""
    j = cycle.judge(REF_BEFORE, dict(REF_BEFORE), require=PRIMARY,
                    refinement=True)
    assert j["accepted"] is True
    assert j["refinement_rule"]["nothing_measurable_changed"] is True
    better = cycle.judge(REF_BEFORE, REF_AFTER, require=PRIMARY,
                         refinement=True)
    assert better["refinement_rule"]["nothing_measurable_changed"] is False


def test_which_operations_are_judged_as_a_refinement():
    assert cycle.judged_as_a_refinement("refine.refmac", "refinement")
    assert cycle.judged_as_a_refinement("refine.external.solve", "restraint")
    assert cycle.judged_as_a_refinement("anything", "refinement")
    assert not cycle.judged_as_a_refinement("geometry.angle", "restraint")
    assert not cycle.judged_as_a_refinement("solvent.prune", "deletion")



# ------------------------------ a standard-geometry correction, on geometry

def test_a_geometry_correction_is_not_rejected_on_r_free():
    worse_fit = {"clashing_pairs": 34, "rotamer_outliers": 17,
                 "r_free": 0.3377}
    assert cycle.judge(ROUND5, worse_fit,
                       r_free_interval=0.0030)["accepted"] is False
    j = cycle.judge(ROUND5, worse_fit, r_free_interval=0.0030,
                    standard_geometry=True)
    assert j["accepted"] is True, j["reasons"]
    assert j["verdicts"]["r_free"] == "ADVISORY"
    assert "r_free" in j["advisory"]


def test_a_geometry_correction_that_adds_a_clash_is_still_rejected():
    clash = {"clashing_pairs": 35, "rotamer_outliers": 17, "r_free": 0.3323}
    j = cycle.judge(ROUND5, clash, r_free_interval=0.0030,
                    standard_geometry=True)
    assert j["accepted"] is False
    assert "clashing_pairs" in j["failed_criteria"]


def test_only_a_restraint_claim_is_judged_on_geometry():
    assert cycle.judged_as_standard_geometry("restraint") is True
    assert cycle.judged_as_standard_geometry("conformation") is False
    assert cycle.judged_as_standard_geometry("refinement") is False
    assert cycle.judged_as_standard_geometry("") is False



# ------------------------------- what a cycle gains against its R-free cost
# The figures are invented, shaped like three rounds of one refinement:
# gains of 7, 3 and 0 validation outliers at small R-free costs, each
# judged against a paired free-set interval of its own.

def _m(total_clashes, rotamers, r_free):
    return {"molprobity_clashes": total_clashes, "rotamer_outliers": rotamers,
            "ramachandran_outliers": 0, "clashing_pairs": 2,
            "r_free": r_free}


def test_a_refinement_that_clears_outliers_may_spend_the_interval():
    j = cycle.judge(_m(33, 17, 0.2521), _m(28, 15, 0.2524),
                    r_free_interval=0.0016, refinement=True)
    assert j["accepted"] is True, j["reasons"]


def test_a_refinement_that_clears_nothing_may_not_raise_r_free():
    j = cycle.judge(_m(26, 14, 0.2529), _m(26, 14, 0.2533),
                    r_free_interval=0.0006, refinement=True)
    assert j["accepted"] is False
    assert "r_free" in j["failed_criteria"]
    assert any("buys nothing" in r for r in j["reasons"])


def test_a_refinement_that_clears_nothing_and_costs_nothing_is_kept():
    j = cycle.judge(_m(26, 14, 0.2529), _m(26, 14, 0.2527),
                    r_free_interval=0.0006, refinement=True)
    assert j["accepted"] is True, j["reasons"]


def test_a_drift_past_the_interval_against_the_input_rejects():
    step = cycle.judge(_m(28, 15, 0.2524), _m(26, 14, 0.2529),
                       r_free_interval=0.0007, refinement=True)
    assert step["accepted"] is True
    j = cycle.judge(_m(28, 15, 0.2524), _m(26, 14, 0.2529),
                    r_free_interval=0.0007, refinement=True,
                    against_input={"before": 0.2516, "after": 0.2529,
                                   "interval": 0.0010})
    assert j["accepted"] is False
    assert any("against the input" in r for r in j["reasons"])


def test_against_the_input_inside_its_interval_does_not_reject():
    # Inside the pair's interval and inside the bar on R-free against the
    # run's input (version 14, +0.0005 at most), so neither rejects. A rise
    # of +0.0008, inside this interval, is past that bar and rejects
    # (`test_r_free_against_the_input.py`).
    j = cycle.judge(_m(28, 15, 0.2524), _m(26, 14, 0.2526),
                    r_free_interval=0.0007, refinement=True,
                    against_input={"before": 0.2521, "after": 0.2526,
                                   "interval": 0.0015})
    assert j["accepted"] is True, j["reasons"]
