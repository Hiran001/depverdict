# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The choice record, its prose, and the gate that ties the two together."""
from __future__ import annotations

import re

from ..orchestrate import state as _state

#: Bumped when the record's shape changes, so a stored choice cannot be
#: read under a schema it was not written against.
CHOICE_VERSION = 1

#: A choice needs at least this many options. One option is a verdict.
MIN_OPTIONS = 2


class NotAChoice(ValueError):
    """Raised when the record would not present a decision at all."""


Choice = dict


def cost(label: str, value=None, *, by: str = "", reason: str = "",
         what_would_supply_it: str = "", unit: str = "",
         direction: str = "") -> dict:
    """One cost or benefit of an option, measured or declared absent.

    `direction` says which way the quantity moves and what that means,
    because a signed number alone does not say whether `+0.004` is a
    cost or a benefit. It is required of a measured cost and refused of
    an absent one, which has no movement to describe.
    """
    if value is None:
        if not reason:
            raise NotAChoice(
                f"the cost {label!r} carries no value and no reason. An "
                f"option whose cost was not measured must say so: a "
                f"missing cost reads as no cost")
        if direction:
            raise NotAChoice(
                f"the cost {label!r} was not measured, so it has no "
                f"direction to report")
        node = _state.not_measured(reason, what_would_supply_it or None)
    else:
        if not by:
            raise NotAChoice(
                f"the cost {label!r} has a value and no `measured_by`. A "
                f"figure with no path to what produced it is a rumour")
        if not direction:
            raise NotAChoice(
                f"the cost {label!r} states no direction, so a reader "
                f"cannot tell the price from the prize")
        node = _state.measured(value, by, unit=unit, direction=direction)
    node["label"] = label
    return node


def option(key: str, summary: str, *, costs: list,
           reviewer_may_say: str = "", what_it_asserts: str = "") -> dict:
    """One course of action, with its measured consequences."""
    if not costs:
        raise NotAChoice(
            f"option {key!r} lists no costs. An option with no stated "
            f"consequence cannot be compared with another")
    return {"key": key, "summary": summary,
            "what_it_asserts": what_it_asserts,
            "costs": costs, "reviewer_may_say": reviewer_may_say}


def fact(label: str, value, by: str, *, unit: str = "",
         means: str = "", cited: bool = False) -> dict:
    """A figure the question turns on, belonging to no single option.

    The stated limit, the shell where I/sigma crosses a bar, the count of
    flagged residues: each frames the choice without being a cost of any
    one course of action. They are held in the record because the gate
    requires figures in the prose to come from it, and a framing figure
    written only into free text would have no source.
    """
    if value is None:
        raise NotAChoice(
            f"the fact {label!r} has no value. An absent figure that "
            f"bears on the choice goes in `not_measured_but_bears_on_it`, "
            f"where it is rendered as absent")
    if not by:
        raise NotAChoice(f"the fact {label!r} names nothing that measured it")
    node = _state.measured(value, by, unit=unit, means=means)
    node["label"] = label
    # A cited convention is not a measurement. A journal's explanation
    # threshold, a conventional bar and a regulatory limit are chosen
    # values, so `render` writes "cited from" for them rather than
    # "measured by". They are held in the record all the same, because
    # the prose quotes them and the gate checks the prose against it.
    node["kind"] = "CITED" if cited else "MEASURED BY INSTRUMENT"
    return node


def _checked_gaps(rows: list) -> list:
    """Validate the gap entries, so that a record that builds also renders.

    A gap carries a `label` and a `reason`. An entry that is not a
    mapping, or that lacks either field, is refused here with the field
    named, at construction like the rest of the record, because `render`
    reads `reason` directly. `what_would_supply_it` is optional. When
    present it distinguishes a gap that one more measurement would close
    from one that cannot be closed.
    """
    out = []
    for i, n in enumerate(rows):
        if not isinstance(n, dict):
            raise NotAChoice(
                f"gap {i} is a {type(n).__name__} and not a mapping, so "
                f"it names neither what is missing nor why")
        label = str(n.get("label", "")).strip()
        reason = str(n.get("reason", "")).strip()
        if not label:
            raise NotAChoice(
                f"gap {i} has no `label`, so a reader cannot tell what "
                f"was not measured. Got keys: {sorted(n)}")
        if not reason:
            raise NotAChoice(
                f"gap {label!r} has no `reason`, so it states that "
                f"something is missing without saying why it bears on "
                f"the choice. Got keys: {sorted(n)}")
        row = {"label": label, "reason": reason}
        if str(n.get("what_would_supply_it", "")).strip():
            row["what_would_supply_it"] = str(
                n["what_would_supply_it"]).strip()
        out.append(row)
    return out


def choice(question: str, *, whose: str, why_asked: list, options: list,
           facts: list | None = None,
           recommendation: str = "", because: str = "",
           default_if_unanswered: str = "",
           not_measured_but_bears_on_it: list | None = None) -> Choice:
    """Assemble a choice, refusing any shape that is not one.

    `whose` names who decides. It is a required argument because the
    record presents a decision that is not the package's, and `render`
    states whose it is directly under the question.
    """
    if len(options) < MIN_OPTIONS:
        raise NotAChoice(
            f"{len(options)} option(s) given and a choice needs at least "
            f"{MIN_OPTIONS}. A single option is a verdict, and a verdict "
            f"belongs in a check where it can be gated")
    keys = [o["key"] for o in options]
    if len(set(keys)) != len(keys):
        raise NotAChoice(f"two options share a key: {keys}")
    if not why_asked:
        raise NotAChoice(
            "no evidence is given for why the question is being asked, so "
            "the reader cannot tell whether it needed asking")
    if recommendation and recommendation not in keys:
        raise NotAChoice(
            f"the recommendation names {recommendation!r}, which is not "
            f"one of the options {keys}")
    if recommendation and not because:
        raise NotAChoice(
            "a recommendation with no reasoning is advice, and the "
            "reader cannot weigh advice against their own knowledge of "
            "the sample")
    return {"choice_version": CHOICE_VERSION,
            "question": question,
            "facts": list(facts or []),
            "whose_decision": whose,
            "why_asked": why_asked,
            "options": options,
            "recommendation": recommendation or None,
            "because": because or None,
            "default_if_unanswered": default_if_unanswered or None,
            "not_measured_but_bears_on_it":
                _checked_gaps(not_measured_but_bears_on_it or []),
            "this_is_not_a_verdict": (
                "No option here is a defect and none is refused. The "
                "package measured the consequences and states a "
                "preference; the decision is named above and is not the "
                "package's")}


# ----------------------------------------------------------------- prose


def _fmt(v, unit: str = "") -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        s = f"{v}"
    elif isinstance(v, float):
        s = f"{v:.4f}".rstrip("0").rstrip(".")
    else:
        return str(v)
    return f"{s} {unit}".strip()


def render(ch: Choice) -> str:
    """The choice as prose for the person who has to decide it."""
    L = [f"## {ch['question']}", "",
         f"**This is {ch['whose_decision']}'s decision.** "
         f"{ch['this_is_not_a_verdict']}", "",
         "### Why this is being asked", ""]
    for w in ch["why_asked"]:
        L.append(f"- {w}")
    L.append("")
    if ch.get("facts"):
        L.append("### The figures this turns on")
        L.append("")
        for f in ch["facts"]:
            verb = ("cited from" if f.get("kind") == "CITED"
                    else "measured by")
            L.append(f"- **{f['label']}**: "
                     f"{_fmt(f['value'], f.get('unit', ''))}"
                     + (f". {f['means']}" if f.get("means") else "")
                     + f" ({verb} `{f['measured_by']}`)")
        L.append("")
    for o in ch["options"]:
        L.append(f"### Option `{o['key']}`: {o['summary']}")
        L.append("")
        if o.get("what_it_asserts"):
            L.append(f"What this asserts: {o['what_it_asserts']}")
            L.append("")
        for c in o["costs"]:
            if c["status"] == "MEASURED":
                L.append(f"- **{c['label']}**: "
                         f"{_fmt(c['value'], c.get('unit', ''))}. "
                         f"{c['direction']} "
                         f"(measured by `{c['measured_by']}`)")
            else:
                L.append(f"- **{c['label']}**: NOT MEASURED. "
                         f"{c['reason']}"
                         + (f" Would be supplied by: "
                            f"{c['what_would_supply_it']}"
                            if c.get("what_would_supply_it") else ""))
        if o.get("reviewer_may_say"):
            L.append("")
            L.append(f"A reviewer may say: {o['reviewer_may_say']}")
        L.append("")
    if ch["not_measured_but_bears_on_it"]:
        L.append("### What bears on this and was not measured")
        L.append("")
        for n in ch["not_measured_but_bears_on_it"]:
            L.append(f"- **{n.get('label', 'unnamed')}**: {n['reason']}"
                     + (f" Would be supplied by: "
                        f"{n['what_would_supply_it']}"
                        if n.get("what_would_supply_it") else ""))
        L.append("")
    if ch["recommendation"]:
        L.append(f"### Recommendation: `{ch['recommendation']}`")
        L.append("")
        L.append(ch["because"])
        L.append("")
    if ch["default_if_unanswered"]:
        L.append(f"**If no answer is given:** {ch['default_if_unanswered']}")
        L.append("")
    return "\n".join(L)


# ------------------------------------------------------------- the gate

#: A run of digits with an optional sign and decimal part.
#:
#: A match does not begin directly after a word character or a full
#: stop. A citation's page range reads as two numbers and a hyphen, so
#: in "Science 336, 1030-1033" the hyphen is not taken as a sign and no
#: source is demanded for "-1033". Residue ranges ("385-390") and dates
#: ("2026-11-12") have the same shape.
_NUM = re.compile(r"(?<![\d\w.])[-+]?\d+(?:\.\d+)?")


def _record_numbers(ch: Choice) -> set:
    """Every number the record supplies, as the strings prose may use."""
    out = set()

    def add(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, int):
            out.add(str(v))
            out.add(f"+{v}")
            return
        if isinstance(v, float):
            for p in range(0, 7):
                s = f"{v:.{p}f}"
                out.add(s)
                out.add(s.rstrip("0").rstrip("."))
                if v > 0:
                    out.add(f"+{s}")
                    out.add(f"+{s.rstrip('0').rstrip('.')}")
            return

    def walk(node):
        if isinstance(node, dict):
            if node.get("status") == "MEASURED":
                add(node.get("value"))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(ch)
    return {s for s in out if s}


#: Tokens whose digits are identifiers and not figures. They are removed
#: before the scan, because a DOI, a URL or an accession carries digits
#: that no measurement supplies.
_IDENTIFIER = re.compile(
    r"(?:doi:\s*\S+|https?://\S+|\b10\.\d{4,}/\S+|\bPMID:?\s*\d+"
    r"|\bPMC\d+)", re.IGNORECASE)


def verify(ch: Choice, prose: str | None = None) -> dict:
    """Check that the figures in the prose are ones the record supplies.

    `render` assembles the prose from the record, but fields such as
    `because`, `why_asked` and `reviewer_may_say` are free text in which
    a figure can be quoted, and this is the check on that text.

    A figure with a decimal point or a sign must match a measured value
    in the record. Unsigned whole numbers are not required to have a
    source, and DOIs, URLs and accession numbers are removed before the
    scan.

    Scope, also returned as `what_this_does_not_check`: the check
    establishes that a figure appears in the record, not that it is
    quoted about the quantity it was measured on, since `0.3` as a cost
    and `0.3` as a bar are one string. A figure written in words carries
    no digits and is not seen.
    """
    text = prose if prose is not None else render(ch)
    identifiers = len(_IDENTIFIER.findall(text))
    text = _IDENTIFIER.sub(" ", text)
    supplied = _record_numbers(ch)
    unsupported, seen, required = [], 0, 0
    for m in _NUM.finditer(text):
        s = m.group(0)
        seen += 1
        # A bare unsigned integer may be a count the prose itself
        # states, such as a number of options. Only figures with a
        # decimal point or a sign are required to come from a
        # measurement, because unsigned integers are too common in
        # ordinary prose to be told apart from measured figures.
        if "." not in s and not s.startswith(("+", "-")):
            continue
        required += 1
        if s not in supplied:
            unsupported.append(s)
    return {"figures_seen": seen,
            "identifiers_skipped": identifiers,
            "figures_required_to_have_a_source": required,
            "figures_verified": required - len(unsupported),
            "unsupported": unsupported,
            "ok": not unsupported,
            "what_this_does_not_check": (
                "that a figure was quoted about the quantity it was "
                "measured on: two different quantities sharing a value "
                "share a string. And a figure written in words carries "
                "no digits and is not seen. Unsigned whole numbers are "
                "not required to have a source, because prose uses them "
                "for counts and labels")}
