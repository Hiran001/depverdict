# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The shape of a structural decision, not a threshold on one number.

A threshold answers whether one number is past a bar. A decision about a
modelled feature is taken in a fixed order:

  1 what does the model assert here?
  2 which lines of evidence bear on that assertion, and which of them are
    independent of each other?
  3 do the independent lines agree?
  4 where they are borderline, which error is worse?
  5 a borderline case is reported as borderline.

Step 2 is what a set of thresholds does not provide. Per-atom density and
a real-space correlation are the same instrument read twice, so their
agreement is one line, not two. A conformational precedent from a
fragment distribution is independent of the map entirely. Votes are
therefore counted once per group of lines sharing an instrument, so that
two views of one measurement do not count as confirmation.

Step 4 decides the unclear case, and the caller states it through
`worse_error` and `default_when_unclear`. For a modelled feature the two
errors are unequal: **claiming a feature that is absent is worse than
omitting one that is present**, because the archive's own guidance is not
to model what was not observed, and because positive difference density
shows where an omitted feature can be added back, while a modelled
feature that is absent leaves no comparable signal for a reader of the
model.

Nothing here deletes, moves or writes anything. `decide` returns the
reasoning with its values, so that a reader can disagree with it and the
same reasoning can be read back out of a record.
"""
from __future__ import annotations

#: What a line of evidence says about the assertion.
SUPPORTS = "supports"
AGAINST = "against"
NEUTRAL = "neutral"
BORDERLINE = "borderline"
NOT_MEASURED = "not_measured"


class Line:
    """One line of evidence, with what it is independent of.

    `independent_of` names the other lines this one does not share an
    instrument with. It is stated per line rather than inferred, because
    whether two measurements are independent is a fact about how they
    were made and cannot be recovered from their values.
    """

    def __init__(self, name: str, instrument: str, value, says: str,
                 independent_of=(), why: str = "", conclusive: bool = False):
        assert says in (SUPPORTS, AGAINST, NEUTRAL, BORDERLINE, NOT_MEASURED), says
        self.name = name
        self.instrument = instrument
        self.value = value
        self.says = says
        self.independent_of = tuple(independent_of)
        self.why = why
        #: A conclusive line that says `against` settles the question
        #: alone. Used for a statement the archive makes outright, not for
        #: a value past a bar of this package's choosing.
        self.conclusive = conclusive

    def as_dict(self) -> dict:
        return {"line": self.name, "instrument": self.instrument,
                "value": self.value, "says": self.says,
                "independent_of": list(self.independent_of),
                "why": self.why, "conclusive": self.conclusive}


def _independent_groups(lines) -> list:
    """Lines grouped so that each group shares an instrument.

    Two lines are in the same group unless each names the other in its
    `independent_of`. Independence declared on one side only is not
    accepted.
    """
    groups: list = []
    for ln in lines:
        placed = False
        for g in groups:
            if all(other.name not in ln.independent_of
                   or ln.name not in other.independent_of
                   for other in g):
                g.append(ln)
                placed = True
                break
        if not placed:
            groups.append([ln])
    return groups


def decide(assertion: str, lines, *, worse_error: str,
           default_when_unclear: str) -> dict:
    """The decision, with the reasoning that produced it.

    `worse_error` names which mistake costs more, and
    `default_when_unclear` is what to do when the independent lines do
    not settle it. Both are required, so that the asymmetry the decision
    applies is stated in its record.
    """
    lines = list(lines)
    groups = _independent_groups(lines)

    measured = [ln for ln in lines if ln.says != NOT_MEASURED]
    not_measured = [ln for ln in lines if ln.says == NOT_MEASURED]

    # One vote per independent group, so two views of one instrument
    # count once. A group votes against where at least one measured
    # member says against and the others say neutral, and supports
    # likewise. A group whose measured members are all neutral votes
    # neutral. A group whose members disagree, or any of which is
    # borderline, votes borderline: that describes the instrument and is
    # not a tie to be broken.
    votes = []
    for g in groups:
        says = {ln.says for ln in g if ln.says != NOT_MEASURED}
        if not says:
            continue
        if says == {AGAINST} or says == {AGAINST, NEUTRAL}:
            votes.append(AGAINST)
        elif says == {SUPPORTS} or says == {SUPPORTS, NEUTRAL}:
            votes.append(SUPPORTS)
        elif says == {NEUTRAL}:
            votes.append(NEUTRAL)
        else:
            votes.append(BORDERLINE)

    conclusive = [ln for ln in measured if ln.conclusive]
    n_against = votes.count(AGAINST)
    n_supports = votes.count(SUPPORTS)
    n_borderline = votes.count(BORDERLINE)

    # The verdict follows from the votes. A conclusive line against the
    # assertion settles it. Otherwise one or more votes against and none
    # in support give `against_the_assertion`, and the reverse gives
    # `supported`; a borderline or neutral vote beside them does not
    # change that. Nothing measured gives `not_assessed`, and
    # `default_when_unclear` applies to the rest.
    if any(ln.says == AGAINST for ln in conclusive):
        verdict, confidence = "against_the_assertion", "conclusive"
        why = (f"{conclusive[0].name} settles it alone: "
               f"{conclusive[0].why or conclusive[0].instrument}")
    elif n_against and not n_supports:
        verdict = "against_the_assertion"
        confidence = ("two or more independent lines" if n_against > 1
                      else "one independent line")
        why = f"{n_against} independent line(s) against, none supporting"
    elif n_supports and not n_against:
        verdict = "supported"
        confidence = ("two or more independent lines" if n_supports > 1
                      else "one independent line")
        why = f"{n_supports} independent line(s) supporting, none against"
    elif not measured:
        verdict, confidence = "not_assessed", "nothing was measured"
        why = ("no line of evidence could be measured, which is not a "
               "statement about the model")
    else:
        verdict = default_when_unclear
        confidence = "borderline"
        why = (f"the independent lines do not settle it: {n_supports} "
               f"supporting, {n_against} against, {n_borderline} "
               f"self-disagreeing. Defaulted because {worse_error}")

    return {
        "asserts": assertion,
        "verdict": verdict,
        "confidence": confidence,
        "why": why,
        "independent_groups": [[ln.name for ln in g] for g in groups],
        "n_independent_lines": len(groups),
        "votes": votes,
        "evidence": [ln.as_dict() for ln in lines],
        "not_measured": [ln.name for ln in not_measured],
        "worse_error": worse_error,
        "default_when_unclear": default_when_unclear,
        "what_this_is_not":
            "a deletion, a move, or any change to a model. It is the "
            "reasoning with its numbers, so a person can disagree with it "
            "and so the same reasoning reads back out of a record later.",
        "how_to_read_the_count":
            "votes are per INDEPENDENT GROUP, not per measurement. A "
            "per-atom density value and a real-space correlation are one "
            "instrument looked at twice and count once; counting them "
            "twice would manufacture agreement.",
    }
