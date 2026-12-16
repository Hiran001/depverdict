# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A prediction about what the next validation report will say, registered
before the model is submitted and checked clause by clause when it arrives.

Comparing two validation reports is a reading: it says what moved. It
cannot say whether the operation that was applied did what was claimed
for it, because a claim that was never written down in a form that could
fail agrees with whatever happened.

A registration turns the round into a test. The quantities, the directions
and the reasons are fixed in a file before the submission, so the report
that comes back can refute them, and a refutation is attributed to the
registered condition it breaks.

A clause is a quantity the report prints, a predicted direction, the
reason it was predicted and, for `fall_within`, a bound. The direction
vocabulary is closed (`DIRECTIONS`), so a direction this module does not
define raises at registration rather than being accepted and then
skipped.

Three outcomes.

  HELD          the quantity was present in both reports and its movement
                satisfied the predicted direction, judged against the bar
                that separates a real change from rounding.
  REFUTED       present in both reports and it did not.
  NOT TESTABLE  absent from one or both reports, not numeric, or printed
                in a form whose precision cannot be read. Nothing was
                established, so it counts toward neither total and the
                aggregate states how many there were.

Any refuted clause makes the aggregate verdict REFUTED, and the summary
states how many held, so that a partly correct prediction is not reported
as a correct one.

The bar is derived per quantity. A validation report prints each quantity
rounded, and it does not use one precision: in the wwPDB reports examined,
`percent-RSRZ-outliers` is printed to two decimals and `DCC_R` to four.
One constant is then either blind on the finer quantity or crosses
rounding noise on the coarser. So the bar is half the last decimal place
the report prints for that attribute, taken from the coarser of the two
printed values, which is the smallest bar a difference cannot cross by
rounding alone. `TOLERANCE_RULE` states it and every record carries the
derived value with the strings it came from.

Scope. A held clause does not establish that a model is better. It means
the archive's own measurement agrees with what was written down in advance
about that quantity. Several of the clauses worth registering are
information rather than evidence: adding ordered solvent adds parameters
and R-free can then move in either direction, so an R-free clause holding
says the arithmetic behaved and says nothing about the solvent. The
clause's own `why` is where that is
recorded, and it travels with the verdict.

A headline figure need not agree with the rows beneath it.
`reproduce_headlines` recomputes each declared headline percentage from
the per-residue rows of the same file under a declared rule. In one report
examined, one headline required one more outlier than the rows carry while
the two other declared headlines reproduced exactly, which locates the
difference in that headline rather than in the reproduction. For a refuted
clause, a headline that does not reproduce is reported as UNRESOLVED beside
the clause and the verdict is unchanged, because the registered condition
concerns the published percentage.

The shapes. Every measurement has one of two shapes, to which a caller may
add keys:

    {"status": "MEASURED",     "value": ..., "measured_by": ...}
    {"status": "NOT MEASURED", "value": None, "reason": ...,
     "what_would_supply_it": ...}

`value` is present in both, so an absent number cannot be read as a zero.
This is `depverdict.orchestrate.state`'s vocabulary. It is restated here
rather than imported because that module loads gemmi and the whole density
stack to measure a structure, and this one reads two XML files.
`tests/test_prediction.py` compares the two shapes field by field.

Usage.

    reg = prediction.register(out_dir, baseline_report, [
        prediction.clause("Fo_Fc_correlation", "rise", "solvent placed at "
                          "unmodelled positive peaks removes the density "
                          "this quantity measures as missing"),
        prediction.clause("percent-rota-outliers", "unchanged",
                          "no polymer atom moved"),
        prediction.clause("percent-RSRZ-outliers", "fall_within",
                          "the real-space outliers sit in a disordered "
                          "segment and solvent does not address them",
                          bound=2.0),
    ])
    rec = prediction.check(reg["path"], after_report)
    rec["aggregate"]["verdict"]        # HELD | REFUTED | NOT TESTABLE
    rec["aggregate"]["summary"]        # one sentence, derived
    rec["clauses"][i]["verdict"]       # per clause
    rec["not_measured"]                # every absent measurement, by path

`register` refuses to overwrite a registration whose clauses, baseline or
bar rule differ from the ones it is given, and `check` refuses a
registration file whose contents no longer match the digest written with
them, so an edit to a clause in place is detected.

What the ordering rests on. A registration is a locally timestamped
prediction. `registered_at` comes from this machine's clock, the digest is
computed and stored by the same process that writes the clauses, and both
the file and the digest can be deleted and rewritten by their author. The
digest covers the schema, the clauses, the baseline, the bar rule and the
meaning of each direction. `registered_at`, `model` and `note` lie outside
it. Together the timestamp and the digest establish that the digested part
of the file is internally consistent and has not been edited piecemeal.
They do not establish that it was written before the report arrived:
nothing is countersigned, timestamped by a third party or published to
anything the author does not control.

A record of this kind is therefore evidence about process and is not
independently verifiable preregistration. Where the ordering has to be
demonstrated, the registration needs an external anchor that precedes the
report and that the author cannot rewrite: a commit pushed to a remote, a
timestamping service, or a copy held by someone else. A commit made after
the report is back anchors nothing about the ordering, whatever date it
carries. Every record carries `chronological_assurance` stating this.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import time

from ..diagnose.valreport import ValidationReport
from ..safety import ReadOnlyGuard

# --------------------------------------------------------------- vocabulary

#: The record shape. `depverdict.orchestrate.state` uses the same two words
#: and the same keys; the control in tests/test_prediction.py compares them
#: field by field rather than trusting that they still agree.
MEASURED = "MEASURED"
NOT_MEASURED = "NOT MEASURED"

#: A clause outcome. An attribute absent from a report establishes nothing
#: about the prediction, so NOT TESTABLE is a third outcome and counts
#: toward neither total.
HELD = "HELD"
REFUTED = "REFUTED"
NOT_TESTABLE = "NOT TESTABLE"

#: A headline-against-rows outcome.
REPRODUCES = "REPRODUCES"
UNRESOLVED = "UNRESOLVED"

#: Bumped when `DIRECTIONS` or `TOLERANCE_RULE` changes, because either
#: changes what a registered clause means. A record carries it, so a reader
#: of an old registration knows which vocabulary scored it.
SCHEMA = "depverdict.validate.prediction/1"

#: What the ordering rests on, in one string, written into every
#: registration and carried into every score. It is defined once, so the
#: two records cannot carry different wording.
CHRONOLOGICAL_ASSURANCE = (
    "LIMITED. `registered_at` is this machine's clock and `core_digest` was "
    "written by the process that wrote the clauses, so together they show "
    "the file is internally consistent and was not amended clause by "
    "clause. They do not show that it preceded the report: nothing here is "
    "countersigned, timestamped by a third party, or published where the "
    "author cannot rewrite it. This is not independently verifiable "
    "preregistration, and an anchor made after the report arrived does not "
    "make it one.")

#: For a registration file that carries no `chronological_assurance` key.
#: The assurance is the same, and the score states it so that a missing
#: field is not read as a missing limit.
CHRONOLOGICAL_ASSURANCE_UNRECORDED = (
    "NOT RECORDED IN THE REGISTRATION, which predates this field. The "
    "assurance is unchanged and is the one above: a local clock and a "
    "self-written digest, which is not independently verifiable "
    "preregistration.")


class PredictionError(RuntimeError):
    """Base for every refusal in this module."""


class UnknownDirection(PredictionError):
    """A clause names a direction this module does not define.

    Raised rather than skipped. A misspelt direction would otherwise be
    accepted at registration, match no branch at check time, and be
    reported as untestable for a reason unrelated to the report.
    """


class RegistrationConflict(PredictionError):
    """Re-registering over a registration whose content differs."""


class RegistrationAltered(PredictionError):
    """The registration file no longer matches the digest written with it.

    Nothing is checked. A registration edited after it was written may
    have been edited after the report arrived, and a verdict on it would
    not be a test of a prediction.
    """


class BaselineMismatch(PredictionError):
    """The baseline report offered at check time is not the one registered."""


# -------------------------------------------------------------- directions
#
# Closed vocabulary. `means` is what the clause asserts, in the words a
# reader needs. `refuted_by` is what the report would have to show to break
# it, and it is carried into the record of every scored clause so the caller
# does not have to re-derive it.
#
# `fall_within` is the one that takes a bound, and it is two assertions in
# one: the quantity does not rise, and it does not fall by more than the
# bound. Without the lower limit, a prediction of "may improve a little"
# could not be refuted by a large improvement and would only predict that
# the number does not get worse.

DIRECTIONS = {
    "rise": {
        "means": "rises by more than the printing bar",
        "refuted_by": "no rise, or a fall",
        "needs_bound": False,
    },
    "fall": {
        "means": "falls by more than the printing bar",
        "refuted_by": "no fall, or a rise",
        "needs_bound": False,
    },
    "unchanged": {
        "means": "does not move by more than the printing bar",
        "refuted_by": "any movement past the bar, in either direction",
        "needs_bound": False,
    },
    "not_rise": {
        "means": "does not rise by more than the printing bar; a fall is "
                 "permitted and is not itself evidence",
        "refuted_by": "a rise past the bar",
        "needs_bound": False,
    },
    "fall_within": {
        "means": "does not rise, and does not fall by more than the stated "
                 "bound. Both halves can refute it",
        "refuted_by": "a rise past the bar, or a fall larger than the bound",
        "needs_bound": True,
    },
}

#: Stated in the record of every check, so that the bar applied to a clause
#: can be read and disputed.
TOLERANCE_RULE = (
    "half of the last decimal place the report PRINTS for that attribute, "
    "taken from the coarser of the two printed values. A report prints each "
    "quantity already rounded, so two printed values can differ while the "
    "underlying numbers do not; half a unit in the last printed place is the "
    "smallest bar a difference cannot cross by rounding alone. It is derived "
    "per quantity rather than fixed, because one report prints different "
    "quantities to different precisions and a single constant is then blind "
    "on the finer ones. A value printed in a form with no readable decimal "
    "precision yields NO BAR and its clause is NOT TESTABLE.")

#: Matches a plain decimal, which is the only form whose printed precision
#: can be read off. Scientific notation and anything else is refused rather
#: than guessed at.
_DECIMAL = re.compile(r"^[+-]?\d+(\.(?P<frac>\d+))?$")


# ------------------------------------------------------------- the shapes

def measured(value, by: str, **extra) -> dict:
    """One measurement that was made, with what made it."""
    return {"status": MEASURED, "value": value, "measured_by": by, **extra}


def not_measured(reason: str, what_would_supply_it: str | None = None,
                 **extra) -> dict:
    """One measurement that was not made, with why.

    `value` is present and None, so a reader scanning for `value` finds a
    key in both cases and cannot mistake an absence for a zero.
    """
    assert reason, "a NOT MEASURED node without a reason is a silent gap"
    return {"status": NOT_MEASURED, "value": None, "reason": reason,
            "what_would_supply_it": what_would_supply_it, **extra}


def walk(node, path: str = "") -> list:
    """Every measurement node in a record, as (path, node) pairs."""
    out = []
    if isinstance(node, dict):
        if node.get("status") in (MEASURED, NOT_MEASURED):
            out.append((path, node))
        for k, v in node.items():
            if k in ("status", "value", "measured_by", "reason",
                     "what_would_supply_it"):
                continue
            out += walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += walk(v, f"{path}[{i}]")
    return out


def not_measured_index(record: dict) -> list:
    """Every absent measurement in a record, by path, with its reason.

    A caller that reads nothing else still knows what the record does not
    establish.
    """
    return [{"path": p, "reason": n["reason"],
             "what_would_supply_it": n.get("what_would_supply_it")}
            for p, n in walk(record) if n["status"] == NOT_MEASURED]


# ------------------------------------------------------------- the bar

def printed_decimals(text: str | None) -> int | None:
    """How many decimal places the report printed, or None if unreadable."""
    if text is None:
        return None
    m = _DECIMAL.match(text.strip())
    if m is None:
        return None
    frac = m.group("frac")
    return len(frac) if frac else 0


def tolerance(before_text: str | None, after_text: str | None) -> dict:
    """The bar separating a real change from rounding, for one quantity.

    Derived from the coarser of the two printed forms: a comparison is only
    as precise as its less precise side. NOT MEASURED when either printed
    form states no readable decimal precision.
    """
    db, da = printed_decimals(before_text), printed_decimals(after_text)
    if db is None or da is None:
        bad = [t for t, d in ((before_text, db), (after_text, da))
               if d is None]
        return not_measured(
            f"a printed value ({', '.join(repr(b) for b in bad)}) states no "
            f"readable decimal precision, so the bar separating a real "
            f"change from rounding cannot be derived",
            "a report printing this quantity as a plain decimal",
            tolerance_rule=TOLERANCE_RULE)
    decimals = min(db, da)
    value = 0.5 * (10.0 ** -decimals)
    return measured(
        value, "half the last decimal place printed, from the coarser side",
        decimals_printed={"before": db, "after": da, "used": decimals},
        tolerance_rule=TOLERANCE_RULE)


# ---------------------------------------------------------- the clauses

def clause(quantity: str, direction: str, why: str,
           bound: float | None = None) -> dict:
    """One registered clause, validated at the moment it is written.

    Raises rather than returning something a checker would later have to
    report as untestable for a reason that is not about the report.
    """
    if direction not in DIRECTIONS:
        raise UnknownDirection(
            f"{direction!r} is not a direction this module defines. The "
            f"vocabulary is {sorted(DIRECTIONS)}, and it is closed so that "
            f"a misspelt direction cannot be registered and then silently "
            f"skipped at check time.")
    spec = DIRECTIONS[direction]
    if spec["needs_bound"] and bound is None:
        raise PredictionError(
            f"direction {direction!r} needs a bound ({spec['means']}) and "
            f"none was given, so the clause states no condition that could "
            f"fail.")
    if not spec["needs_bound"] and bound is not None:
        raise PredictionError(
            f"direction {direction!r} takes no bound and {bound!r} was "
            f"given. A bound that nothing reads is a condition a reader "
            f"believes is being applied.")
    if not (why or "").strip():
        raise PredictionError(
            f"the clause on {quantity!r} states no reason. A direction with "
            f"no mechanism behind it cannot be wrong for an informative "
            f"reason, which is the whole of what a registration buys.")
    out = {"quantity": quantity, "direction": direction, "why": why.strip(),
           "means": spec["means"], "refuted_by": spec["refuted_by"]}
    if bound is not None:
        out["bound"] = float(bound)
    return out


def _entry_text(report: ValidationReport, quantity: str) -> str | None:
    """The attribute as printed, which is what the bar is derived from."""
    v = report.entry.get(quantity)
    if v is None:
        return None
    v = v.strip()
    return v or None


def _value_node(report: ValidationReport, quantity: str,
                which: str) -> dict:
    text = _entry_text(report, quantity)
    if text is None:
        return not_measured(
            f"the {which} report carries no {quantity!r} attribute on its "
            f"Entry element",
            f"a report that scores {quantity!r}; the attribute is absent, "
            f"not zero",
            report=report.path)
    try:
        value = float(text)
    except ValueError:
        return not_measured(
            f"the {which} report prints {quantity!r} as {text!r}, which is "
            f"not a number",
            "a report printing this quantity numerically",
            report=report.path, printed=text)
    return measured(value, f"the {which} wwPDB validation report's Entry "
                           f"element", printed=text, report=report.path)


def _judge(direction: str, delta: float, tol: float,
           bound: float | None) -> tuple[bool, str]:
    """Whether the movement satisfies the direction, with the sentence why.

    The sentence is assembled from the numbers this call is given, so it
    describes the report being scored. A direction with no test raises
    `UnknownDirection`.
    """
    if direction == "rise":
        ok = delta > tol
        return ok, (f"delta {delta:+.4f} {'exceeds' if ok else 'does not exceed'} "
                    f"the bar {tol:.4f}")
    if direction == "fall":
        ok = delta < -tol
        return ok, (f"delta {delta:+.4f} {'is below' if ok else 'is not below'} "
                    f"minus the bar {-tol:.4f}")
    if direction == "unchanged":
        ok = abs(delta) <= tol
        return ok, (f"|delta| {abs(delta):.4f} "
                    f"{'is within' if ok else 'exceeds'} the bar {tol:.4f}")
    if direction == "not_rise":
        ok = delta <= tol
        return ok, (f"delta {delta:+.4f} {'does not exceed' if ok else 'exceeds'} "
                    f"the bar {tol:.4f}")
    if direction == "fall_within":
        rose = delta > tol
        fell_too_far = delta < -(bound + tol)
        ok = not (rose or fell_too_far)
        if rose:
            why = (f"delta {delta:+.4f} is a RISE past the bar {tol:.4f}, "
                   f"and this direction permits no rise")
        elif fell_too_far:
            why = (f"delta {delta:+.4f} is a fall larger than the registered "
                   f"bound {bound:.4f} (plus the bar {tol:.4f})")
        else:
            why = (f"delta {delta:+.4f} lies in the registered window "
                   f"[{-bound:.4f}, 0] to within the bar {tol:.4f}")
        return ok, why
    raise UnknownDirection(
        f"{direction!r} has no test in this module, so the clause was NOT "
        f"judged. The vocabulary is {sorted(DIRECTIONS)}.")


# ------------------------------------------- headline against its own rows
#
# A printed percentage is a ratio over rows the same file carries. Whether
# it closes against them is a question about the report, and it is the
# first question a refuted clause raises.
#
# Each rule names the attribute, how a row becomes a numerator member, and
# how the denominator is formed. Numerator and denominator are
# de-duplicated on residue identity: a residue modelled in alternate
# conformations contributes one row per conformation, and counting rows
# would inflate the denominator so that the published percentage does not
# reproduce. Identity is chain, residue number and insertion code, which is
# `valreport`'s own identity for a residue and for the same reason: two
# residues differing only by insertion code share a chain and a number.

RSRZ_OUTLIER = 2.0

RECONSTRUCTIONS = {
    "percent-RSRZ-outliers": {
        "attribute": "rsrz",
        "kind": "threshold",
        "bar": RSRZ_OUTLIER,
        "bar_provenance": "the wwPDB's own bar for a real-space outlier, "
                          "which the report applies and this module does "
                          "not choose",
        "rule": "100 * (residues with rsrz above the bar) / (residues "
                "carrying an rsrz attribute), de-duplicated on residue "
                "identity",
    },
    "percent-rota-outliers": {
        "attribute": "rota",
        "kind": "label",
        "outlier_label": "OUTLIER",
        "bar_provenance": "the report's own label; no threshold is applied "
                          "here",
        "rule": "100 * (residues whose rota is OUTLIER) / (residues "
                "carrying a rota attribute), de-duplicated on residue "
                "identity",
    },
    "percent-rama-outliers": {
        "attribute": "rama",
        "kind": "label",
        "outlier_label": "OUTLIER",
        "bar_provenance": "the report's own label; no threshold is applied "
                          "here",
        "rule": "100 * (residues whose rama is OUTLIER) / (residues "
                "carrying a rama attribute), de-duplicated on residue "
                "identity",
    },
}


def _identity(el) -> tuple:
    return (el.get("chain"), el.get("resnum"), (el.get("icode") or "").strip())


def _rows_carrying(report: ValidationReport, attribute: str) -> list:
    """Every element of the report carrying the attribute, whatever its tag.

    Walked over the whole tree rather than over one element name, because
    the question is what the file contains and not what this module expects
    it to contain. The tags actually found are reported.
    """
    return [el for el in report.root.iter()
            if (el.get(attribute) or "").strip() != ""]


def reproduce_headline(report: ValidationReport, quantity: str) -> dict:
    """Does this printed percentage close against the rows beneath it?

    MEASURED with a verdict of REPRODUCES or UNRESOLVED, or NOT MEASURED
    when no rule is declared for the quantity, when the headline is absent
    or its printed precision cannot be read, or when no row carries the
    attribute. UNRESOLVED states that the two halves of one file do not
    agree and names the numerator that would make them agree. It is not a
    finding that the report is in error.
    """
    spec = RECONSTRUCTIONS.get(quantity)
    if spec is None:
        return not_measured(
            f"no row-level reconstruction rule is declared for {quantity!r}",
            f"a rule in RECONSTRUCTIONS saying which rows of the report "
            f"form the numerator and the denominator of {quantity!r}",
            declared_for=sorted(RECONSTRUCTIONS))
    headline_text = _entry_text(report, quantity)
    if headline_text is None:
        return not_measured(
            f"the report carries no {quantity!r} attribute, so there is no "
            f"headline to reproduce",
            "a report that scores this quantity", report=report.path)
    decimals = printed_decimals(headline_text)
    if decimals is None:
        return not_measured(
            f"the headline {quantity!r} is printed as {headline_text!r}, "
            f"whose precision cannot be read, so a recomputed value cannot "
            f"be compared against it at the precision it was printed",
            "a headline printed as a plain decimal",
            report=report.path, printed=headline_text)

    rows = _rows_carrying(report, spec["attribute"])
    if not rows:
        return not_measured(
            f"no element of the report carries a {spec['attribute']!r} "
            f"attribute, so the denominator is empty and nothing was "
            f"compared",
            f"a report carrying per-residue {spec['attribute']!r} rows",
            report=report.path, headline=float(headline_text))

    seen: dict = {}
    for el in rows:
        seen[_identity(el)] = seen.get(_identity(el), 0) + 1
    denominator_ids = set(seen)
    duplicated = sorted(f"{c}/{n}{i}" for (c, n, i), k in seen.items()
                        if k > 1)
    if spec["kind"] == "threshold":
        hits = [el for el in rows
                if float(el.get(spec["attribute"])) > spec["bar"]]
    else:
        hits = [el for el in rows
                if el.get(spec["attribute"]) == spec["outlier_label"]]
    numerator_ids = {_identity(el) for el in hits}

    den, numr = len(denominator_ids), len(numerator_ids)
    recomputed = 100.0 * numr / den
    headline = float(headline_text)
    agrees = f"{recomputed:.{decimals}f}" == f"{headline:.{decimals}f}"

    # The numerator that would print this headline over this denominator.
    # It says how many rows are unaccounted for. It is computed, so it is
    # None when no integer numerator reproduces the headline at all.
    implied = round(headline * den / 100.0)
    implied_ok = f"{100.0 * implied / den:.{decimals}f}" == (
        f"{headline:.{decimals}f}")

    verdict = REPRODUCES if agrees else UNRESOLVED
    if agrees:
        why = (f"{numr} of {den} prints as {headline_text}, which is the "
               f"headline")
    elif implied_ok:
        why = (f"{numr} of {den} prints as {recomputed:.{decimals}f}; the "
               f"headline {headline_text} needs a numerator of {implied} "
               f"over the same denominator, which is {implied - numr:+d} "
               f"against the rows this report carries")
    else:
        why = (f"{numr} of {den} prints as {recomputed:.{decimals}f} and no "
               f"integer numerator over {den} prints {headline_text}, so "
               f"the denominator is not the one the headline was formed "
               f"over")

    return measured(
        {"verdict": verdict,
         "headline": headline,
         "headline_printed": headline_text,
         "recomputed": round(recomputed, 6),
         "recomputed_printed": f"{recomputed:.{decimals}f}",
         "numerator": numr,
         "denominator": den,
         "numerator_that_would_reproduce": implied if implied_ok else None,
         "rows_read": len(rows),
         "rows_collapsed_by_identity": len(rows) - den,
         "duplicated_identities": duplicated,
         "element_tags_read": sorted({el.tag for el in rows}),
         "why": why},
        "recomputed from this report's own per-residue rows",
        rule=spec["rule"], bar_provenance=spec["bar_provenance"],
        report=report.path)


def reproduce_headlines(report_path: str) -> dict:
    """Every declared headline reconstruction, run on one report.

    Running all of them together is the control on the reproducer itself: a
    file in which one headline fails and the others reproduce is a fact
    about that headline, while a file in which all of them fail points to
    the reproducer.
    """
    report = ValidationReport(str(report_path))
    rows = {q: reproduce_headline(report, q) for q in RECONSTRUCTIONS}
    agree = [q for q, n in rows.items()
             if n["status"] == MEASURED and n["value"]["verdict"] == REPRODUCES]
    disagree = [q for q, n in rows.items()
                if n["status"] == MEASURED
                and n["value"]["verdict"] == UNRESOLVED]
    absent = [q for q, n in rows.items() if n["status"] == NOT_MEASURED]
    return {
        "what_this_is": ("each declared headline percentage recomputed from "
                         "the per-residue rows of the same file"),
        "report": str(report_path),
        "quantities": rows,
        "n_reproduce": len(agree), "n_unresolved": len(disagree),
        "n_not_measured": len(absent),
        "reproduce": sorted(agree), "unresolved": sorted(disagree),
        "not_measured": sorted(absent),
        "reading": (
            f"{len(agree)} of {len(rows)} declared headlines reproduce from "
            f"this report's own rows"
            + (f"; {len(disagree)} do not ({', '.join(sorted(disagree))})"
               if disagree else "")
            + (f"; {len(absent)} could not be compared" if absent else "")),
        "what_this_does_not_establish": (
            "that the report is wrong. It establishes whether two halves of "
            "one file agree under the rule stated beside each quantity, and "
            "a disagreement is a fact to carry, not a correction to apply"),
    }


# ------------------------------------------------------------ registration

def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _core(clauses: list, baseline: dict) -> dict:
    """The part of a registration that may never change after it is written."""
    return {"schema": SCHEMA, "clauses": clauses, "baseline": baseline,
            "tolerance_rule": TOLERANCE_RULE,
            "directions": {k: v["means"] for k, v in DIRECTIONS.items()}}


def _core_digest(core: dict) -> str:
    return hashlib.sha256(_canonical(core).encode()).hexdigest()


REGISTRATION_NAME = "prediction_registration.json"


def register(out_dir: str, baseline_report: str, clauses: list,
             *, model: str | None = None, note: str | None = None,
             now: float | None = None) -> dict:
    """Write a prediction to disk before the model is submitted.

    The baseline report is read here and the baseline value of every
    quantity is recorded with it, so the comparison the check performs is
    fixed at registration and cannot drift to a different baseline
    afterwards. The SHA-256 of the baseline file is recorded, and a digest
    of the schema, the clauses, the baseline, the bar rule and the meaning
    of each direction travels in the registration as `core_digest`.

    Refuses to overwrite an existing registration whose clauses, baseline
    or bar rule differ: a run cannot be continued under a changed
    prediction. Re-registering the identical prediction is permitted and
    rewrites the file, so a driver that registers on every start needs no
    special case for its second run.

    A clause on a quantity the baseline report does not carry is accepted
    and recorded as NOT MEASURED at baseline. The check reports such a
    clause NOT TESTABLE, because there is no baseline value to difference
    against.

    Raises `PredictionError` for an empty clause list, for an item that is
    not a clause and for a quantity registered twice, and
    `UnknownDirection` for a direction outside the vocabulary.
    """
    guard = ReadOnlyGuard()
    base_path = guard.register(baseline_report)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not clauses:
        raise PredictionError(
            "a registration with no clauses states nothing that could be "
            "refuted, and a check against it would report that everything "
            "held. Register at least one clause.")
    seen: set = set()
    for c in clauses:
        if not isinstance(c, dict) or "quantity" not in c:
            raise PredictionError(
                f"{c!r} is not a clause; build each one with "
                f"prediction.clause(), which validates the direction.")
        if c["direction"] not in DIRECTIONS:
            raise UnknownDirection(
                f"clause on {c['quantity']!r} names direction "
                f"{c['direction']!r}, which is not in {sorted(DIRECTIONS)}.")
        if c["quantity"] in seen:
            raise PredictionError(
                f"{c['quantity']!r} is registered twice. Two clauses on one "
                f"quantity cannot both be the prediction, and an aggregate "
                f"over them double-counts whichever way they resolve.")
        seen.add(c["quantity"])

    report = ValidationReport(str(base_path))
    baseline = {
        "path": str(base_path),
        "sha256": guard.digest(base_path),
        "values": {c["quantity"]: _value_node(report, c["quantity"],
                                              "baseline")
                   for c in clauses},
    }
    core = _core(list(clauses), baseline)
    digest = _core_digest(core)

    path = out / REGISTRATION_NAME
    if path.exists():
        prior = json.loads(path.read_text())
        if prior.get("core_digest") != digest:
            raise RegistrationConflict(
                f"{path} already registers a different prediction "
                f"(core digest {prior.get('core_digest')!r} against "
                f"{digest!r}). A registration is what makes the next report "
                f"a test rather than a reading, so it cannot be rewritten "
                f"once written: register the new prediction in a new "
                f"directory, and say which round the old one belongs to.")

    reg = {
        "what_this_is": ("a locally timestamped prediction about what the "
                         "next validation report will say, written before "
                         "this process submitted the model"),
        # The assurance is stated beside the timestamp. A local clock and
        # a digest written by the same process establish that the digested
        # part of the file has not been edited piecemeal. They do not
        # establish that it was written before the report arrived.
        "chronological_assurance": CHRONOLOGICAL_ASSURANCE,
        "schema": SCHEMA,
        "registered_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(now or time.time())),
        "registered_at_clock": "the local clock of the machine that wrote it",
        "model": str(model) if model else None,
        "note": note,
        "core_digest": digest,
        "how_to_check": ("depverdict.validate.prediction.check(<this file>, "
                         "<the report when it arrives>)"),
        **core,
    }
    path.write_text(json.dumps(reg, indent=2) + "\n")
    integrity = guard.verify_unchanged()
    assert integrity["intact"], integrity
    reg["path"] = str(path)
    return reg


def load_registration(path: str) -> dict:
    """Read a registration and refuse one that has been edited since.

    The digest covers the schema, the clauses, the baseline, the bar rule
    and the meaning of each direction. A file whose content no longer
    matches it is a prediction that was changed after it was registered,
    and nothing downstream can tell whether that happened before or after
    the report arrived.
    """
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / REGISTRATION_NAME
    reg = json.loads(p.read_text())
    want = reg.get("core_digest")
    core = {k: reg.get(k) for k in ("schema", "clauses", "baseline",
                                    "tolerance_rule", "directions")}
    got = _core_digest(core)
    if want != got:
        raise RegistrationAltered(
            f"{p} carries core digest {want!r} but its contents digest to "
            f"{got!r}, so the clauses, the baseline or the bar rule were "
            f"edited after registration. Nothing was checked. A prediction "
            f"that can be edited after the report arrives is not a "
            f"prediction.")
    reg["path"] = str(p)
    return reg


# ------------------------------------------------------------------ check

def check(registration: str | dict, after_report: str, *,
          baseline_report: str | None = None,
          out_path: str | None = None) -> dict:
    """Score a registered prediction against the report that arrived.

    The clauses come from the registration file, never from this module's
    source, so that changing a clause and changing the checker are
    separate actions.

    `baseline_report` re-reads the baseline from the file rather than
    trusting the values recorded at registration, and refuses if the file
    is not the one registered. Omitted, the registered values are used and
    the record says so.

    Returns the record and writes it to `out_path` when given. Raises only
    when the inputs are not what they claim to be. A report that cannot
    settle a clause yields NOT TESTABLE, which is an outcome.
    """
    reg = (registration if isinstance(registration, dict)
           else load_registration(registration))
    if isinstance(registration, dict) and "core_digest" in reg:
        core = {k: reg.get(k) for k in ("schema", "clauses", "baseline",
                                        "tolerance_rule", "directions")}
        if _core_digest(core) != reg["core_digest"]:
            raise RegistrationAltered(
                "the registration passed in does not match its own core "
                "digest, so its clauses or baseline were changed after it "
                "was registered. Nothing was checked.")

    guard = ReadOnlyGuard()
    after_path = guard.register(after_report)
    after = ValidationReport(str(after_path))

    registered_baseline = reg["baseline"]
    if baseline_report is not None:
        base_path = guard.register(baseline_report)
        got = guard.digest(base_path)
        if got != registered_baseline.get("sha256"):
            raise BaselineMismatch(
                f"{base_path} digests to {got} and the registration was "
                f"made against {registered_baseline.get('sha256')} "
                f"({registered_baseline.get('path')}). A prediction checked "
                f"against a different baseline establishes nothing about "
                f"the one that was registered.")
        before_report = ValidationReport(str(base_path))
        baseline_source = "re-read from the registered file and digest-matched"
    else:
        before_report = None
        baseline_source = ("the values recorded in the registration; the "
                           "baseline report was not supplied to this check")

    rows = []
    for c in reg["clauses"]:
        q = c["quantity"]
        if before_report is not None:
            before = _value_node(before_report, q, "baseline")
        else:
            before = dict(registered_baseline["values"].get(q) or not_measured(
                f"the registration records no baseline value for {q!r}",
                "a registration written by this module"))
        after_node = _value_node(after, q, "new")
        row = {"quantity": q, "direction": c["direction"],
               "why_predicted": c["why"], "means": c.get("means"),
               "refuted_by": c.get("refuted_by"),
               "before": before, "after": after_node}
        if "bound" in c:
            row["bound"] = c["bound"]

        if before["status"] != MEASURED or after_node["status"] != MEASURED:
            missing = [w for w, n in (("baseline", before),
                                      ("new", after_node))
                       if n["status"] != MEASURED]
            row["delta"] = not_measured(
                f"{q!r} was not measured in the {' and '.join(missing)} "
                f"report, so no movement exists to judge",
                "a report carrying this attribute")
            row["tolerance"] = not_measured(
                f"no bar is derived for a quantity that was not measured on "
                f"both sides",
                "both reports carrying this attribute")
            row["verdict"] = NOT_TESTABLE
            row["verdict_because"] = (
                f"{q!r} is absent from the {' and '.join(missing)} report. "
                f"NOTHING was established about this clause and it counts "
                f"toward neither total.")
            rows.append(row)
            continue

        tol = tolerance(before.get("printed"), after_node.get("printed"))
        row["tolerance"] = tol
        delta = after_node["value"] - before["value"]
        row["delta"] = measured(
            round(delta, 10), "the two reported values, differenced",
            arithmetic=f"{after_node['printed']} - {before['printed']}")
        if tol["status"] != MEASURED:
            row["verdict"] = NOT_TESTABLE
            row["verdict_because"] = (
                f"{q!r} moved by {delta:+.4f}, and the bar that separates a "
                f"real change from rounding could not be derived: "
                f"{tol['reason']}. NOTHING was established.")
            rows.append(row)
            continue

        ok, why = _judge(c["direction"], delta, tol["value"], c.get("bound"))
        row["verdict"] = HELD if ok else REFUTED
        row["verdict_because"] = (
            f"predicted {c['direction']} ({c.get('means')}); {why}")
        if not ok:
            rep = reproduce_headline(after, q)
            row["reproduction_in_the_new_report"] = rep
            if before_report is not None:
                row["reproduction_in_the_baseline_report"] = (
                    reproduce_headline(before_report, q))
        rows.append(row)

    n_held = sum(r["verdict"] == HELD for r in rows)
    n_ref = sum(r["verdict"] == REFUTED for r in rows)
    n_nt = sum(r["verdict"] == NOT_TESTABLE for r in rows)
    assert n_held + n_ref + n_nt == len(rows), (n_held, n_ref, n_nt, len(rows))

    if n_ref:
        verdict = REFUTED
        summary = (
            f"REFUTED: {n_ref} of {len(rows)} registered clauses were "
            f"refuted and {n_held} held"
            + (f", with {n_nt} not testable" if n_nt else "")
            + ". A prediction that is partly right is not a prediction that "
              "was right.")
    elif n_held:
        verdict = HELD
        summary = (
            f"HELD: all {n_held} testable clauses of {len(rows)} held"
            + (f"; {n_nt} could not be tested and establish nothing"
               if n_nt else "")
            + ".")
    else:
        verdict = NOT_TESTABLE
        summary = (
            f"NOT TESTABLE: none of the {len(rows)} registered clauses could "
            f"be tested, so NOTHING was established. This is not a pass.")

    unresolved = [
        {"quantity": r["quantity"],
         "why": r["reproduction_in_the_new_report"]["value"]["why"]}
        for r in rows
        if r["verdict"] == REFUTED
        and r.get("reproduction_in_the_new_report", {}).get("status")
        == MEASURED
        and r["reproduction_in_the_new_report"]["value"]["verdict"]
        == UNRESOLVED]

    record = {
        "what_this_is": ("a registered prediction scored clause by clause "
                         "against the validation report that arrived"),
        "schema": SCHEMA,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # The assurance is carried with the score, so a verdict read from
        # this record states that its ordering rests on a local clock.
        "registration": {"path": reg.get("path"),
                         "registered_at": reg.get("registered_at"),
                         "core_digest": reg.get("core_digest"),
                         "chronological_assurance":
                             reg.get("chronological_assurance")
                             or CHRONOLOGICAL_ASSURANCE_UNRECORDED,
                         "model": reg.get("model")},
        "baseline_report": {"path": registered_baseline.get("path"),
                            "sha256": registered_baseline.get("sha256"),
                            "source": baseline_source},
        "new_report": {"path": str(after_path),
                       "sha256": guard.digest(after_path)},
        "tolerance_rule": TOLERANCE_RULE,
        "clauses": rows,
        "aggregate": {
            "n_clauses": len(rows), "n_held": n_held, "n_refuted": n_ref,
            "n_not_testable": n_nt, "verdict": verdict, "summary": summary,
            "partly_held": bool(n_ref and n_held),
            "counting": ("NOT TESTABLE clauses count toward neither total. "
                         "n_held + n_refuted + n_not_testable = n_clauses"),
        },
        "headline_reproduction_in_the_new_report":
            reproduce_headlines(str(after_path)),
        "unresolved_refutations": unresolved,
        "what_this_does_not_establish": (
            "that the model is better. A clause holding means the archive's "
            "own measurement agrees with what was written down in advance "
            "about that quantity, and several quantities worth registering "
            "are information rather than evidence. Each clause carries the "
            "reason it was predicted, which is where that is recorded"),
    }
    record["not_measured"] = not_measured_index(record)
    integrity = guard.verify_unchanged()
    assert integrity["intact"], integrity
    if out_path:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, indent=2) + "\n")
        record["written_to"] = str(p)
    return record


def headline(record: dict) -> list:
    """One line per clause, derived from the record it is given.

    Generated by reading the record rather than written beside it, so the
    scannable form and the structured form cannot disagree.
    """
    lines = []
    for r in record.get("clauses", []):
        b = r["before"].get("printed") or "-"
        a = r["after"].get("printed") or "-"
        d = (f"{r['delta']['value']:+.4f}"
             if r["delta"]["status"] == MEASURED else "-")
        pred = r["direction"] + (f"({r['bound']})" if "bound" in r else "")
        lines.append(f"{r['quantity']:<26}{b:>10}{a:>11}{d:>10}  "
                     f"{pred:<18}{r['verdict']}")
    agg = record.get("aggregate", {})
    lines.append(f"  {agg.get('n_held')} HELD, {agg.get('n_refuted')} "
                 f"REFUTED, {agg.get('n_not_testable')} NOT TESTABLE of "
                 f"{agg.get('n_clauses')}")
    lines.append(f"  {agg.get('summary', '')}")
    for u in record.get("unresolved_refutations", []):
        lines.append(f"  UNRESOLVED {u['quantity']}: {u['why']}")
    return lines
