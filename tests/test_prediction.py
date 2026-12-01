# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the registered-prediction capability.

The capability's claim is narrow, so the controls are about that claim:
not that a prediction is right, but that a registered prediction can be
wrong, that a clause nothing could settle is reported as settling nothing,
and that the clauses being scored are the ones in the registration file
rather than ones held in the checker's own source.

The controls, and what each one checks.

  reproduction      the round-11 prediction of the worked case, scored by
                    this module: `9` HELD, `1` REFUTED, `0` NOT TESTABLE,
                    with the refuted clause named. Requires the case
                    reports and declares NOT A PASS without them.
  negative          a clause that must fail is reported REFUTED, on
                    synthetic reports and on the case pair, which shows
                    that the checker can refute.
  not testable      an attribute absent from a report yields NOT TESTABLE
                    and counts toward neither total.
  immutability      re-registering a changed prediction refuses, and a
                    registration edited after the fact refuses to load.
  the bar           the bar is derived from the decimals the report prints,
                    differs between quantities in one report, takes the
                    coarser side, and is stated with its reason.
  reproduction rule a headline that closes against its rows reads
                    REPRODUCES and one that does not reads UNRESOLVED,
                    and an UNRESOLVED reproduction does not change a
                    clause verdict.
  the shape         the MEASURED and NOT MEASURED nodes are field for
                    field the ones `depverdict.orchestrate.state` emits,
                    which is the reason the module may restate them rather
                    than import them.

Most of these build their own reports and run anywhere. The ones that need
the case reports are marked and skip with a stated reason, so that a
control that did not run is distinguishable from one that passed.

Run: ./.venv/bin/python -I -m pytest tests/test_prediction.py -q
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import json
import os
import pathlib

import pytest

from depverdict.safety import WouldModifyInput
from depverdict.validate import prediction as P

# --------------------------------------------------------------- the case
#
# The two validation reports of the worked case. They are unpublished data
# held outside the repository: read, never copied and never written to.

#: Resolved through `case_fixtures`. On a machine without the fixture map,
#: such as a continuous-integration runner, both resolve to a path that
#: does not exist and the marked controls skip with their reason. Pointing
#: `DEPVERDICT_CASE_FIXTURES` at a JSON file that holds an empty object
#: reproduces that environment.
R5 = case_fixtures.path("full_round5_report")
R11 = case_fixtures.path("full_round11_report")
#: The printed figures of the refuted clause, from the local fixture
#: map. None where the map does not hold them.
E = case_fixtures.expected("prediction")
needs_case = pytest.mark.skipif(
    not (R5.exists() and R11.exists() and E),
    reason=f"NOT A PASS, nothing was compared: the case reports "
           f"({R5}, {R11}) or their expected figures are not on this "
           f"machine")

#: The prediction registered before the round-11 model was submitted,
#: given as the arguments a caller passes, so that what is scored is a
#: registration and not a table.
ROUND11_CLAUSES = [
    ("Fo_Fc_correlation", "rise", None,
     "solvent placed at unmodelled positive difference peaks removes "
     "exactly the density this quantity measures as missing"),
    ("DCC_R", "fall", None, "information, not evidence"),
    ("DCC_Rfree", "fall", None,
     "information, not evidence: the difference map the sites were picked "
     "from is computed from every reflection, the free set included"),
    ("EDS_R", "fall", None, "information, not evidence"),
    ("percent-RSRZ-outliers", "fall_within", 2.0,
     "the structure's real-space outliers sit in a disordered segment and "
     "solvent does not address them. A rise refutes the side-chain "
     "classifier"),
    ("percent-rota-outliers", "unchanged", None, "no polymer atom moved"),
    ("percent-rama-outliers", "unchanged", None, "no polymer atom moved"),
    ("angles_rmsz", "unchanged", None, "no polymer atom moved"),
    ("bonds_rmsz", "unchanged", None, "no polymer atom moved"),
    ("clashscore", "not_rise", None,
     "the declared safeguard: a rise means the placed waters "
     "collide and the local gate does not reproduce the archive here"),
]


def round11_clauses() -> list:
    return [P.clause(q, d, w, bound=b) for q, d, b, w in ROUND11_CLAUSES]


# ----------------------------------------------------------- synthetic reports
#
# Two attributes are enough to exercise every branch, and a report built
# here can be made to carry a value the real pair never will. The row
# section is written so the headline reconstruction has something to close
# against.

def write_report(path: pathlib.Path, entry: dict,
                 rows: list | None = None) -> str:
    attrs = " ".join(f'{k}="{v}"' for k, v in entry.items())
    body = ""
    for r in rows or []:
        body += "  <ModelledSubgroup " + " ".join(
            f'{k}="{v}"' for k, v in r.items()) + "/>\n"
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<wwPDB-validation-information>\n'
        f'  <Entry {attrs}/>\n{body}'
        '</wwPDB-validation-information>\n')
    return str(path)


def residue_rows(n_total: int, n_outlier: int, chain: str = "A") -> list:
    """`n_total` residues carrying an rsrz, `n_outlier` of them above 2."""
    rows = []
    for i in range(n_total):
        rows.append({"chain": chain, "resnum": i + 1, "icode": " ",
                     "altcode": " ", "resname": "ALA",
                     "rsrz": "3.500" if i < n_outlier else "0.500"})
    return rows


def pair(tmp_path, before: dict, after: dict,
         before_rows=None, after_rows=None):
    """Two reports, in a directory of their own.

    The reports sit under `reports/` and the registration under `reg/`,
    because `register` refuses an output directory inside an input's tree
    and that refusal is itself one of the controls below.
    """
    d = pathlib.Path(tmp_path) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return (write_report(d / "before.xml", before, before_rows),
            write_report(d / "after.xml", after, after_rows))


def register_and_check(tmp_path, clauses, before, after,
                       before_rows=None, after_rows=None, **kw):
    tmp_path = pathlib.Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    b, a = pair(tmp_path, before, after, before_rows, after_rows)
    reg = P.register(str(tmp_path / "reg"), b, clauses, **kw)
    return P.check(reg["path"], a, baseline_report=b)


def verdicts(record) -> dict:
    return {r["quantity"]: r["verdict"] for r in record["clauses"]}


# =========================================================================
# 1. The reproduction control
# =========================================================================

@needs_case
def test_the_round11_prediction_scores_nine_held_one_refuted(tmp_path):
    """The round-11 prediction, scored from a registration file.

    The control fixes the counts and names the refuted clause, because
    `9` of `10` with a different clause refuted would be a different
    result reported by the same numbers.
    """
    reg = P.register(str(tmp_path / "reg"), str(R5), round11_clauses(),
                     model="the full-length construct at round 11")
    rec = P.check(reg["path"], str(R11), baseline_report=str(R5),
                  out_path=str(tmp_path / "check.json"))
    agg = rec["aggregate"]
    assert (agg["n_held"], agg["n_refuted"], agg["n_not_testable"]) == \
        (9, 1, 0), P.headline(rec)
    assert verdicts(rec)["percent-RSRZ-outliers"] == P.REFUTED
    refuted = [r for r in rec["clauses"] if r["verdict"] == P.REFUTED]
    assert [r["quantity"] for r in refuted] == ["percent-RSRZ-outliers"]
    assert refuted[0]["before"]["printed"] == E["refuted_before"]
    assert refuted[0]["after"]["printed"] == E["refuted_after"]
    assert agg["verdict"] == P.REFUTED and agg["partly_held"] is True
    assert "partly right is not a prediction that was right" in agg["summary"]


@needs_case
def test_the_four_construction_clauses_did_not_move_at_all(tmp_path):
    """A model whose polymer atoms are unchanged cannot move these.

    They are registered as assertions about the construction rather than
    about the chemistry, so a nonzero delta here would mean the two
    reports do not judge the models the record says they judge.
    """
    reg = P.register(str(tmp_path / "reg"), str(R5), round11_clauses())
    rec = P.check(reg["path"], str(R11), baseline_report=str(R5))
    for r in rec["clauses"]:
        if r["direction"] == "unchanged":
            assert r["delta"]["value"] == 0.0, r


@needs_case
def test_the_refuted_headline_does_not_close_while_others_do(tmp_path):
    """A published headline is compared with the rows beneath it.

    The refuted clause's published percentage does not reproduce from the
    rows beneath it, and the two other declared headlines in the same file
    reproduce exactly. The pairing separates a property of the report from
    a fault in the reproducer, which a control asserting only the failure
    would not.
    """
    rep = P.reproduce_headlines(str(R11))
    assert rep["unresolved"] == ["percent-RSRZ-outliers"], rep["reading"]
    assert rep["reproduce"] == ["percent-rama-outliers",
                                "percent-rota-outliers"], rep["reading"]
    v = rep["quantities"]["percent-RSRZ-outliers"]["value"]
    assert v["verdict"] == P.UNRESOLVED
    assert v["numerator_that_would_reproduce"] == v["numerator"] + 1, v
    # The baseline's own headline closes, so the new report's failure to
    # close is a change rather than a standing property.
    base = P.reproduce_headlines(str(R5))
    assert base["unresolved"] == [], base["reading"]


@needs_case
def test_an_unresolved_reproduction_does_not_rescore_the_clause(tmp_path):
    """The registered condition was about the published percentage.

    That the percentage cannot be reproduced from the rows is a property
    of the report and does not re-score the prediction. The clause stays
    REFUTED and the reproduction is reported beside it.
    """
    reg = P.register(str(tmp_path / "reg"), str(R5), round11_clauses())
    rec = P.check(reg["path"], str(R11), baseline_report=str(R5))
    row = [r for r in rec["clauses"]
           if r["quantity"] == "percent-RSRZ-outliers"][0]
    assert row["verdict"] == P.REFUTED
    assert row["reproduction_in_the_new_report"]["value"]["verdict"] == \
        P.UNRESOLVED
    assert rec["unresolved_refutations"][0]["quantity"] == \
        "percent-RSRZ-outliers"
    assert rec["aggregate"]["n_refuted"] == 1


@needs_case
def test_a_planted_clause_on_the_real_pair_is_refuted(tmp_path):
    """The negative control, on the case pair.

    `clashscore` held at exactly its baseline value, so a clause
    predicting a rise must be refuted. A checker that held it would be
    agreeing with whatever it is given.
    """
    planted = [P.clause("clashscore", "rise",
                        "PLANTED: this must fail, clashscore did not move")]
    reg = P.register(str(tmp_path / "reg"), str(R5), planted)
    rec = P.check(reg["path"], str(R11), baseline_report=str(R5))
    assert verdicts(rec) == {"clashscore": P.REFUTED}
    assert rec["aggregate"]["verdict"] == P.REFUTED
    assert rec["aggregate"]["n_held"] == 0


# =========================================================================
# 2. The negative control, on synthetic reports so it runs anywhere
# =========================================================================

def test_every_direction_can_both_hold_and_be_refuted(tmp_path):
    """Each branch of the direction vocabulary fires both ways.

    A direction that cannot be refuted is an assertion that cannot fail,
    and it passes every report it is ever shown.
    """
    cases = {
        "rise": (("1.00", "2.00"), ("1.00", "0.50")),
        "fall": (("2.00", "1.00"), ("1.00", "2.00")),
        "unchanged": (("1.00", "1.00"), ("1.00", "1.05")),
        "not_rise": (("1.00", "0.50"), ("1.00", "1.50")),
    }
    for direction, ((hb, ha), (rb, ra)) in cases.items():
        for (b, a), want in (((hb, ha), P.HELD), ((rb, ra), P.REFUTED)):
            d = tmp_path / f"{direction}_{want}"
            d.mkdir()
            rec = register_and_check(
                d, [P.clause("clashscore", direction, "control")],
                {"clashscore": b}, {"clashscore": a})
            assert verdicts(rec) == {"clashscore": want}, (direction, b, a)


def test_fall_within_is_refuted_by_a_rise_and_by_too_large_a_fall(tmp_path):
    """Both halves of the bounded direction can refute it.

    A "may improve a little" clause that a large improvement cannot refute
    is not a prediction about a mechanism. It is a prediction that the
    number will not get worse, and it should be registered as `not_rise`
    if that is what is meant.
    """
    for before, after, want in (("18.42", "18.60", P.REFUTED),
                                ("18.42", "16.81", P.HELD),
                                ("18.42", "18.42", P.HELD),
                                ("18.42", "14.81", P.REFUTED)):
        d = tmp_path / f"{before}_{after}"
        d.mkdir()
        rec = register_and_check(
            d, [P.clause("percent-RSRZ-outliers", "fall_within",
                         "control", bound=2.0)],
            {"percent-RSRZ-outliers": before},
            {"percent-RSRZ-outliers": after})
        assert verdicts(rec) == {"percent-RSRZ-outliers": want}, (
            before, after, rec["clauses"][0]["verdict_because"])


# =========================================================================
# 3. NOT TESTABLE is an outcome, and it is not a pass
# =========================================================================

def test_an_absent_attribute_is_not_testable_and_counts_toward_neither(
        tmp_path):
    """An attribute absent from a report establishes nothing.

    The clause is NOT TESTABLE and is counted with neither the held nor
    the refuted clauses, so a missing measurement is not read as a good
    one.
    """
    rec = register_and_check(
        tmp_path,
        [P.clause("clashscore", "not_rise", "present in both"),
         P.clause("EDIAm_median", "rise", "absent from both reports")],
        {"clashscore": "4.27"}, {"clashscore": "4.27"})
    agg = rec["aggregate"]
    assert verdicts(rec) == {"clashscore": P.HELD,
                             "EDIAm_median": P.NOT_TESTABLE}
    assert (agg["n_held"], agg["n_refuted"], agg["n_not_testable"]) == \
        (1, 0, 1)
    assert agg["n_held"] + agg["n_refuted"] + agg["n_not_testable"] == \
        agg["n_clauses"]
    row = [r for r in rec["clauses"] if r["verdict"] == P.NOT_TESTABLE][0]
    assert row["before"]["status"] == P.NOT_MEASURED
    assert row["delta"]["status"] == P.NOT_MEASURED
    assert row["delta"]["value"] is None
    assert "NOTHING was established" in row["verdict_because"]
    paths = {n["path"] for n in rec["not_measured"]}
    assert any("EDIAm_median" in r["quantity"] for r in rec["clauses"])
    assert any(p.startswith("clauses[1]") for p in paths), paths


def test_an_attribute_absent_only_from_the_new_report_is_not_testable(
        tmp_path):
    """Absent from either side, not only from both."""
    rec = register_and_check(
        tmp_path, [P.clause("clashscore", "fall", "control")],
        {"clashscore": "6.12"}, {"other": "1.00"})
    assert verdicts(rec) == {"clashscore": P.NOT_TESTABLE}
    assert rec["aggregate"]["verdict"] == P.NOT_TESTABLE
    assert "not a pass" in rec["aggregate"]["summary"]


def test_a_prediction_none_of_whose_clauses_can_be_tested_is_not_held(
        tmp_path):
    """Nothing was compared, so nothing is established.

    The aggregate verdict is NOT TESTABLE rather than HELD: a comparison
    over no testable clause does not report success.
    """
    rec = register_and_check(
        tmp_path, [P.clause("absent_a", "rise", "x"),
                   P.clause("absent_b", "fall", "y")],
        {"clashscore": "4.27"}, {"clashscore": "4.27"})
    assert rec["aggregate"]["verdict"] == P.NOT_TESTABLE
    assert rec["aggregate"]["n_held"] == 0


def test_a_value_whose_precision_cannot_be_read_is_not_testable(tmp_path):
    """No bar can be derived, so the movement cannot be judged.

    The quantity moved and the record says so. The movement is not called
    real, because the bar that separates a real change from rounding is
    not derivable from the printed form.
    """
    rec = register_and_check(
        tmp_path, [P.clause("IoverSigma", "rise", "control")],
        {"IoverSigma": "1.0e-3"}, {"IoverSigma": "2.0e-3"})
    row = rec["clauses"][0]
    assert row["verdict"] == P.NOT_TESTABLE
    assert row["delta"]["status"] == P.MEASURED
    assert row["tolerance"]["status"] == P.NOT_MEASURED
    assert "decimal precision" in row["tolerance"]["reason"]


# =========================================================================
# 4. The registration is immutable
# =========================================================================

def test_re_registering_a_changed_prediction_refuses(tmp_path):
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    out = str(tmp_path / "reg")
    P.register(out, b, [P.clause("clashscore", "not_rise", "first")])
    with pytest.raises(P.RegistrationConflict):
        P.register(out, b, [P.clause("clashscore", "rise", "changed")])
    with pytest.raises(P.RegistrationConflict):
        P.register(out, b, [P.clause("clashscore", "not_rise", "first"),
                            P.clause("EDS_R", "fall", "added")])


def test_re_registering_the_identical_prediction_is_permitted(tmp_path):
    """A driver that registers on every start is not made to special-case
    its second run, and the file that results is the same file."""
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    out = str(tmp_path / "reg")
    first = P.register(out, b, [P.clause("clashscore", "not_rise", "x")])
    again = P.register(out, b, [P.clause("clashscore", "not_rise", "x")])
    assert first["core_digest"] == again["core_digest"]


def test_re_registering_against_a_changed_baseline_report_refuses(tmp_path):
    """The baseline is part of what was registered.

    Same clauses against a different baseline is a different prediction,
    and a check that accepted it would be comparing against a report the
    prediction was never made about.
    """
    b = pathlib.Path(pair(tmp_path, {"clashscore": "4.27"},
                          {"clashscore": "4.27"})[0])
    out = str(tmp_path / "reg")
    P.register(out, str(b), [P.clause("clashscore", "not_rise", "x")])
    write_report(b, {"clashscore": "6.12"})
    with pytest.raises(P.RegistrationConflict):
        P.register(out, str(b), [P.clause("clashscore", "not_rise", "x")])


def test_a_registration_edited_after_the_fact_refuses_to_load(tmp_path):
    """A prediction that can be edited after the report arrives is not a
    prediction, and nothing downstream can tell when the edit happened."""
    b, a = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    reg = P.register(str(tmp_path / "reg"), b,
                     [P.clause("clashscore", "rise", "x")])
    p = pathlib.Path(reg["path"])
    doc = json.loads(p.read_text())
    doc["clauses"][0]["direction"] = "not_rise"
    p.write_text(json.dumps(doc, indent=2))
    with pytest.raises(P.RegistrationAltered):
        P.load_registration(str(p))
    with pytest.raises(P.RegistrationAltered):
        P.check(str(p), a)


def test_checking_against_a_different_baseline_refuses(tmp_path):
    b, a = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    other = write_report(pathlib.Path(b).parent / "other.xml",
                         {"clashscore": "9.99"})
    reg = P.register(str(tmp_path / "reg"), b,
                     [P.clause("clashscore", "not_rise", "x")])
    with pytest.raises(P.BaselineMismatch):
        P.check(reg["path"], a, baseline_report=other)


def test_the_baseline_may_be_taken_from_the_registration_and_says_so(
        tmp_path):
    """The baseline file need not survive, and the record names which
    source the comparison used."""
    b, a = pair(tmp_path, {"clashscore": "6.12"}, {"clashscore": "4.27"})
    b = pathlib.Path(b)
    reg = P.register(str(tmp_path / "reg"), str(b),
                     [P.clause("clashscore", "fall", "x")])
    b.unlink()
    rec = P.check(reg["path"], a)
    assert verdicts(rec) == {"clashscore": P.HELD}
    assert "not supplied" in rec["baseline_report"]["source"]
    assert rec["clauses"][0]["before"]["printed"] == "6.12"


# =========================================================================
# 5. The clauses come from the file
# =========================================================================

def test_the_scored_clauses_are_the_registrations_and_not_the_sources(
        tmp_path):
    """The expectations are read from the registration, not from source.

    A quantity that appears nowhere in the module's source is registered
    and scored, and two registrations over the same pair of reports
    produce different clause lists.
    """
    src = pathlib.Path(P.__file__).read_text()
    assert "DataCompleteness" not in src
    entry = {"DataCompleteness": "84.31", "clashscore": "4.27"}
    b, a = pair(tmp_path, entry, {"DataCompleteness": "91.00",
                                  "clashscore": "4.27"})
    one = P.register(str(tmp_path / "r1"), b,
                     [P.clause("DataCompleteness", "rise", "x")])
    two = P.register(str(tmp_path / "r2"), b,
                     [P.clause("clashscore", "not_rise", "y")])
    assert verdicts(P.check(one["path"], a)) == {"DataCompleteness": P.HELD}
    assert verdicts(P.check(two["path"], a)) == {"clashscore": P.HELD}


def test_a_registration_with_no_clauses_refuses(tmp_path):
    """A check against it would report that everything held."""
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    with pytest.raises(P.PredictionError):
        P.register(str(tmp_path / "reg"), b, [])


def test_one_quantity_cannot_be_registered_twice(tmp_path):
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    with pytest.raises(P.PredictionError):
        P.register(str(tmp_path / "reg"), b,
                   [P.clause("clashscore", "rise", "x"),
                    P.clause("clashscore", "fall", "y")])


def test_a_clause_is_validated_when_it_is_written(tmp_path):
    with pytest.raises(P.UnknownDirection):
        P.clause("clashscore", "improve", "not a direction")
    with pytest.raises(P.PredictionError):
        P.clause("percent-RSRZ-outliers", "fall_within", "no bound given")
    with pytest.raises(P.PredictionError):
        P.clause("clashscore", "rise", "x", bound=2.0)
    with pytest.raises(P.PredictionError):
        P.clause("clashscore", "rise", "   ")


def test_a_clause_on_a_quantity_the_baseline_lacks_still_registers(tmp_path):
    """It is a prediction about a quantity that may appear.

    Registering it is different from refusing it, and the check reports it
    NOT TESTABLE if it is still absent, which says what happened.
    """
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    reg = P.register(str(tmp_path / "reg"), b,
                     [P.clause("EDIAm_median", "rise", "may appear")])
    node = reg["baseline"]["values"]["EDIAm_median"]
    assert node["status"] == P.NOT_MEASURED and node["value"] is None


# =========================================================================
# 6. The bar, and why it is not a constant
# =========================================================================

def test_the_bar_is_half_the_last_decimal_the_report_prints():
    assert P.tolerance("18.42", "18.60")["value"] == pytest.approx(0.005)
    assert P.tolerance("0.2650", "0.2564")["value"] == pytest.approx(0.00005)
    assert P.tolerance("0.871", "0.878")["value"] == pytest.approx(0.0005)
    assert P.tolerance("3", "4")["value"] == pytest.approx(0.5)


def test_the_bar_takes_the_coarser_of_the_two_printed_values():
    """A comparison is only as precise as its less precise side."""
    coarse = P.tolerance("0.28", "0.2650")
    assert coarse["value"] == pytest.approx(0.005)
    assert coarse["decimals_printed"] == {"before": 2, "after": 4, "used": 2}


FLAT_BAR = 0.005
"""A fixed bar, half a unit in the second decimal place.

It suits a quantity printed to two decimals and is too coarse for a finer
one, which the next control demonstrates. It is named so that the control
states what the derived bar is compared against.
"""


def test_a_flat_bar_calls_a_real_change_in_a_finer_quantity_rounding(
        tmp_path):
    """Why the bar is derived per quantity rather than fixed.

    One report prints `percent-RSRZ-outliers` to two decimals and `DCC_R`
    to four. A fall of `0.0030` in the four-decimal quantity is `30` units
    in its last printed place, `60` times the derived bar of `0.00005`,
    and cannot be rounding. The flat two-decimal bar of `0.005` does not
    distinguish it from rounding. The derived bar scores it as a fall.

    On the case pair the two bars agree on every clause: the smallest real
    movement there is `0.0070`, above the flat bar as well. The property
    is therefore shown here on a constructed case, and the next control
    asserts the agreement on the case pair.
    """
    rec = register_and_check(
        tmp_path,
        [P.clause("DCC_R", "fall", "a real fall, four decimals printed")],
        {"DCC_R": "0.2650"}, {"DCC_R": "0.2620"})
    row = rec["clauses"][0]
    assert abs(row["delta"]["value"]) == pytest.approx(0.0030)
    assert abs(row["delta"]["value"]) < FLAT_BAR    # the flat bar misses it
    assert row["tolerance"]["value"] == pytest.approx(0.00005)
    assert row["verdict"] == P.HELD


@needs_case
def test_the_two_bars_agree_on_every_clause_of_the_real_pair(tmp_path):
    """The derived bar and the flat bar call the same clauses a movement
    on the case pair, so the derived bar changes no verdict there."""
    reg = P.register(str(tmp_path / "reg"), str(R5), round11_clauses())
    rec = P.check(reg["path"], str(R11), baseline_report=str(R5))
    for r in rec["clauses"]:
        d, tol = r["delta"]["value"], r["tolerance"]["value"]
        assert (abs(d) > tol) == (abs(d) > FLAT_BAR), (r["quantity"], d, tol)


def test_a_movement_of_one_printed_unit_is_a_change_and_zero_is_not(
        tmp_path):
    """Two printed values differing by one unit in the last place cannot
    be the same number; two printing identically can be."""
    one_unit = register_and_check(
        tmp_path / "a", [P.clause("clashscore", "rise", "x")],
        {"clashscore": "4.27"}, {"clashscore": "4.28"})
    same = register_and_check(
        tmp_path / "b", [P.clause("clashscore", "unchanged", "x")],
        {"clashscore": "4.27"}, {"clashscore": "4.27"})
    assert verdicts(one_unit) == {"clashscore": P.HELD}
    assert verdicts(same) == {"clashscore": P.HELD}


def test_the_bar_is_named_with_its_reason_in_every_record(tmp_path):
    """Each record states the bar, the rule it is derived by and the
    decimals used, so the bar can be inspected."""
    rec = register_and_check(
        tmp_path, [P.clause("clashscore", "not_rise", "x")],
        {"clashscore": "4.27"}, {"clashscore": "4.27"})
    for text in (rec["tolerance_rule"],
                 rec["clauses"][0]["tolerance"]["tolerance_rule"]):
        assert "rounded" in text and "printed place" in text
    assert rec["clauses"][0]["tolerance"]["decimals_printed"]["used"] == 2



# =========================================================================
# 7. The headline against its own rows
# =========================================================================

def test_a_headline_that_closes_against_its_rows_reproduces(tmp_path):
    p = write_report(tmp_path / "r.xml",
                     {"percent-RSRZ-outliers": "20.00"},
                     residue_rows(100, 20))
    v = P.reproduce_headlines(p)["quantities"]["percent-RSRZ-outliers"]
    assert v["value"]["verdict"] == P.REPRODUCES
    assert (v["value"]["numerator"], v["value"]["denominator"]) == (20, 100)


def test_a_headline_that_does_not_close_is_unresolved_and_names_the_gap(
        tmp_path):
    """The record gives the numerator that would reproduce the headline,
    and so how many rows are unaccounted for."""
    p = write_report(tmp_path / "r.xml",
                     {"percent-RSRZ-outliers": "21.00"},
                     residue_rows(100, 20))
    v = P.reproduce_headlines(p)["quantities"][
        "percent-RSRZ-outliers"]["value"]
    assert v["verdict"] == P.UNRESOLVED
    assert v["numerator"] == 20 and v["numerator_that_would_reproduce"] == 21


def test_alternate_conformations_collapse_to_one_residue(tmp_path):
    """A residue modelled twice contributes one row per conformation.

    Counting rows would inflate the denominator, and the published
    percentage would then fail to reproduce because of the counting and
    not because of the report. Rows are therefore collapsed by residue
    identity.
    """
    rows = residue_rows(100, 20)
    twin = dict(rows[50])
    twin["altcode"] = "B"
    rows.append(twin)
    p = write_report(tmp_path / "r.xml",
                     {"percent-RSRZ-outliers": "20.00"}, rows)
    v = P.reproduce_headlines(p)["quantities"][
        "percent-RSRZ-outliers"]["value"]
    assert v["rows_read"] == 101 and v["denominator"] == 100
    assert v["rows_collapsed_by_identity"] == 1
    assert v["duplicated_identities"] == ["A/51"]
    assert v["verdict"] == P.REPRODUCES


def test_an_insertion_code_separates_two_residues(tmp_path):
    """Two residues differing only by insertion code share a chain and a
    number, so an identity without it merges them."""
    rows = residue_rows(2, 0)
    extra = dict(rows[1])
    extra["icode"] = "A"
    rows.append(extra)
    p = write_report(tmp_path / "r.xml",
                     {"percent-RSRZ-outliers": "0.00"}, rows)
    v = P.reproduce_headlines(p)["quantities"][
        "percent-RSRZ-outliers"]["value"]
    assert v["denominator"] == 3 and v["rows_collapsed_by_identity"] == 0


def test_a_report_with_no_rows_is_not_measured_rather_than_zero(tmp_path):
    """An empty denominator compares nothing, so nothing is established.

    Reporting `0 per cent reproduces` over no rows at all is the empty
    comparison read as a result.
    """
    p = write_report(tmp_path / "r.xml", {"percent-RSRZ-outliers": "18.60"})
    n = P.reproduce_headlines(p)["quantities"]["percent-RSRZ-outliers"]
    assert n["status"] == P.NOT_MEASURED
    assert "denominator is empty" in n["reason"]


def test_a_quantity_with_no_declared_rule_is_not_measured(tmp_path):
    """And it names the quantities that do have one."""
    p = write_report(tmp_path / "r.xml", {"clashscore": "4.27"},
                     residue_rows(10, 1))
    n = P.reproduce_headline(
        P.ValidationReport(p), "clashscore")
    assert n["status"] == P.NOT_MEASURED
    assert n["declared_for"] == sorted(P.RECONSTRUCTIONS)


def test_each_reconstruction_rule_states_where_its_bar_comes_from():
    """A threshold applied here must say whose it is."""
    for q, spec in P.RECONSTRUCTIONS.items():
        assert spec["rule"] and spec["bar_provenance"], q
        assert ("bar" in spec) == (spec["kind"] == "threshold"), q


# =========================================================================
# 8. The record shape
# =========================================================================

def test_the_node_shape_is_the_one_the_state_brief_emits():
    """The reason this module may restate the shape rather than import it.

    `state` loads gemmi and the density stack to measure a structure; this
    one reads two XML files. Two implementations of one shape diverge the
    moment either is edited, so they are compared here instead.
    """
    state = pytest.importorskip(
        "depverdict.orchestrate.state",
        reason="NOT A PASS, nothing was compared: the state brief could "
               "not be imported here")
    assert (P.MEASURED, P.NOT_MEASURED) == (state.MEASURED,
                                            state.NOT_MEASURED)
    assert P.measured(1.0, "by") == state.measured(1.0, "by")
    assert P.not_measured("r", "w") == state.not_measured("r", "w")
    rec = {"a": P.not_measured("gone", "a report")}
    assert P.not_measured_index(rec) == state.not_measured_index(rec)


def test_no_bare_value_sits_anywhere_in_a_record(tmp_path):
    """Every node carrying a `value` declares a status beside it."""
    rec = register_and_check(
        tmp_path,
        [P.clause("clashscore", "not_rise", "x"),
         P.clause("absent", "rise", "y")],
        {"clashscore": "4.27"}, {"clashscore": "4.27"})
    for path, node in P.walk(rec):
        assert node["status"] in (P.MEASURED, P.NOT_MEASURED), path
        assert "value" in node, path
        if node["status"] == P.NOT_MEASURED:
            assert node["value"] is None and node["reason"], path


def test_the_scannable_form_is_derived_from_the_record(tmp_path):
    """The printed lines are rendered from the record, so the two cannot
    carry different numbers."""
    rec = register_and_check(
        tmp_path, [P.clause("clashscore", "fall", "x")],
        {"clashscore": "6.12"}, {"clashscore": "4.27"})
    lines = P.headline(rec)
    assert any("6.12" in ln and "4.27" in ln and P.HELD in ln
               for ln in lines), lines
    assert rec["aggregate"]["summary"] in lines[-1]


def test_the_record_says_what_it_does_not_establish(tmp_path):
    rec = register_and_check(
        tmp_path, [P.clause("DCC_Rfree", "fall", "information")],
        {"DCC_Rfree": "0.3060"}, {"DCC_Rfree": "0.2960"})
    assert "better" in rec["what_this_does_not_establish"]
    assert rec["clauses"][0]["why_predicted"] == "information"


def test_the_inputs_are_not_written_to(tmp_path):
    """The input reports are read only: registering into a report's own
    directory refuses and leaves the file unchanged."""
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "4.27"})
    before = pathlib.Path(b).read_bytes()
    with pytest.raises(WouldModifyInput):
        P.register(str(pathlib.Path(b).parent), b,
                   [P.clause("clashscore", "rise", "x")])
    assert pathlib.Path(b).read_bytes() == before


# ------------------------------------------- what the ordering rests on
#
# Scope of the ordering. The timestamp is taken from the local clock and
# the digest is written by the process that writes the clauses. Together
# they establish that the file was not amended piecemeal. They do not
# establish that it preceded the report.


def test_a_registration_states_the_limit_of_its_own_ordering(tmp_path):
    b, _ = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "3.97"})
    reg = P.register(str(tmp_path / "reg"), b,
                     [P.clause("clashscore", "fall", "x")])
    assurance = reg["chronological_assurance"]
    assert assurance == P.CHRONOLOGICAL_ASSURANCE
    # The three limits are asserted by name, because a presence check
    # would pass a field that says nothing in particular.
    for phrase in ("LIMITED", "machine's clock",
                   "not independently verifiable"):
        assert phrase in assurance, phrase
    # The statement is in the file as well as in the returned dict, since
    # the file is what a reader opens.
    on_disk = json.loads(pathlib.Path(reg["path"]).read_text())
    assert on_disk["chronological_assurance"] == assurance
    assert on_disk["registered_at_clock"]


def test_the_score_carries_the_assurance_with_it(tmp_path):
    rec = register_and_check(
        tmp_path, [P.clause("clashscore", "fall", "x")],
        {"clashscore": "4.27"}, {"clashscore": "3.97"})
    assert (rec["registration"]["chronological_assurance"]
            == P.CHRONOLOGICAL_ASSURANCE)


def test_a_registration_written_before_the_field_existed_says_so(tmp_path):
    """A registration file without the key is scored, and the score says
    that the assurance was not recorded.

    The assurance itself is the same for such a file. Only the statement
    of it is absent, so the score supplies one.
    """
    b, a = pair(tmp_path, {"clashscore": "4.27"}, {"clashscore": "3.97"})
    reg = P.register(str(tmp_path / "old"), b,
                     [P.clause("clashscore", "fall", "x")])
    p = pathlib.Path(reg["path"])
    doc = json.loads(p.read_text())
    del doc["chronological_assurance"]
    p.write_text(json.dumps(doc, indent=2) + "\n")
    # The digest covers the clauses, the baseline and the bar rule, so
    # removing a field outside it must still load.
    rec = P.check(str(p), a, baseline_report=b)
    assurance = rec["registration"]["chronological_assurance"]
    assert assurance == P.CHRONOLOGICAL_ASSURANCE_UNRECORDED
    assert "NOT RECORDED" in assurance
