#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on the choice record: it offers a choice, and every figure in
it has a source.

Each control here covers a malformed record that would still render as a
plausible document. A choice with one option reads as advice. An option
whose cost was not measured reads as cost-free. A figure written into
the reasoning by hand reads the same as one an instrument produced. None
of these shows in the rendered output, so each is refused when the
record is built or verified, and each has a control that demonstrates
the refusal.

Usage: ./.venv/bin/python -m pytest tests/test_advise_choice.py
"""
from __future__ import annotations

import pytest

from depverdict import advise
from depverdict.advise import present as P


def _cost(**kw):
    base = {"label": "R-free", "value": 0.2936, "by": "paired.run",
            "direction": "lower is better"}
    base.update(kw)
    return advise.cost(**base)


def _two_options():
    return [advise.option("keep", "keep the stated limit",
                          costs=[_cost()],
                          reviewer_may_say="the outer shell is weak"),
            advise.option("cut", "cut to 2.30",
                          costs=[_cost(value=0.2916)],
                          reviewer_may_say="observations were discarded")]


def _choice(**kw):
    base = {"question": "Which resolution limit should the deposition "
                        "state?",
            "whose": "the depositor",
            "why_asked": ["mean I/sigma falls below 2 near the stated "
                          "limit"],
            "facts": [advise.fact("the cut under consideration", 2.30,
                                  "the operator's request", unit="A"),
                      advise.fact("the stated limit", 2.014,
                                  "the deposited MTZ", unit="A")],
            "options": _two_options(),
            "recommendation": "keep",
            "because": "the criterion does not separate the limits"}
    base.update(kw)
    return advise.choice(**base)


# ------------------------------------------------- a choice is a choice


def test_a_well_formed_choice_is_accepted():
    ch = _choice()
    assert ch["choice_version"] == advise.CHOICE_VERSION
    assert ch["whose_decision"] == "the depositor"
    assert len(ch["options"]) == 2


def test_one_option_is_not_a_choice():
    """The negative control for the form itself."""
    with pytest.raises(advise.NotAChoice) as e:
        _choice(options=_two_options()[:1])
    assert "verdict" in str(e.value)


def test_no_options_is_not_a_choice():
    with pytest.raises(advise.NotAChoice):
        _choice(options=[])


def test_duplicate_option_keys_are_refused():
    opts = _two_options()
    opts[1]["key"] = "keep"
    with pytest.raises(advise.NotAChoice):
        _choice(options=opts)


def test_a_choice_with_no_evidence_is_refused():
    """A question asked for no stated reason cannot be weighed."""
    with pytest.raises(advise.NotAChoice) as e:
        _choice(why_asked=[])
    assert "needed asking" in str(e.value)


def test_a_recommendation_must_name_an_option_that_exists():
    with pytest.raises(advise.NotAChoice) as e:
        _choice(recommendation="truncate_harder")
    assert "not" in str(e.value)


def test_a_recommendation_without_reasoning_is_refused():
    with pytest.raises(advise.NotAChoice) as e:
        _choice(because="")
    assert "advice" in str(e.value)


def test_a_choice_may_decline_to_recommend():
    """Refusing to recommend is a legitimate outcome, so it is allowed."""
    ch = _choice(recommendation="", because="")
    assert ch["recommendation"] is None


# --------------------------------------------------- a cost is measured


def test_an_option_with_no_costs_is_refused():
    with pytest.raises(advise.NotAChoice) as e:
        advise.option("cut", "cut to 2.30", costs=[])
    assert "consequence" in str(e.value)


def test_a_cost_with_no_value_and_no_reason_is_refused():
    """The central control: an unmeasured cost may not read as no cost."""
    with pytest.raises(advise.NotAChoice) as e:
        advise.cost("clashscore")
    assert "reads as no cost" in str(e.value)


def test_an_unmeasured_cost_is_accepted_when_it_says_so():
    c = advise.cost("clashscore", reason="MolProbity could not run here",
                    what_would_supply_it="a CCP4 installation")
    assert c["status"] == "NOT MEASURED"
    assert c["value"] is None


def test_a_measured_cost_needs_its_measurer():
    with pytest.raises(advise.NotAChoice) as e:
        advise.cost("R-free", value=0.29, direction="lower is better")
    assert "rumour" in str(e.value)


def test_a_measured_cost_needs_a_direction():
    """A signed number alone does not say which way is better."""
    with pytest.raises(advise.NotAChoice) as e:
        advise.cost("R-free", value=0.29, by="paired.run")
    assert "price from the prize" in str(e.value)


def test_an_unmeasured_cost_may_not_claim_a_direction():
    with pytest.raises(advise.NotAChoice):
        advise.cost("R-free", reason="not run", direction="lower is better")


# ------------------------------------------- every figure has a source


def test_the_rendered_prose_passes_its_own_gate():
    ch = _choice()
    v = advise.verify(ch)
    assert v["ok"], v["unsupported"]
    assert v["figures_seen"] > 0


def test_a_figure_invented_in_the_reasoning_is_caught():
    """The negative control for the gate.

    `because` is free text and nothing else reads it. A figure written
    there by hand is indistinguishable in the output from one an
    instrument produced, which is the failure this catches.
    """
    ch = _choice(because="the cut lowers R-free by 0.0180, which settles "
                         "it")
    v = advise.verify(ch)
    assert not v["ok"]
    assert "0.0180" in v["unsupported"]


def test_a_figure_the_record_supplies_is_not_flagged_wherever_it_sits():
    ch = _choice(because="R-free is 0.2936 on the arm that keeps the "
                         "limit")
    assert advise.verify(ch)["ok"]


def test_the_gate_does_not_flag_ordinary_whole_numbers():
    """An unsigned integer is not required to have a source, so the gate
    does not fire on ordinary prose."""
    ch = _choice(because="there are 2 options and both were measured")
    assert advise.verify(ch)["ok"]


def test_the_gate_states_what_it_cannot_check():
    v = advise.verify(_choice())
    assert "quantity it was" in v["what_this_does_not_check"]


def test_the_gate_can_be_pointed_at_prose_that_was_edited():
    """A document edited after rendering is the realistic case."""
    ch = _choice()
    edited = advise.render(ch) + "\n\nThe gap widens to 0.0712.\n"
    v = advise.verify(ch, edited)
    assert not v["ok"]
    assert "0.0712" in v["unsupported"]


# ------------------------------------------------------------ the prose


def test_the_prose_names_whose_decision_it_is_before_anything_else():
    text = advise.render(_choice())
    assert text.index("the depositor") < text.index("Option")


def test_an_unmeasured_cost_is_rendered_as_unmeasured():
    ch = _choice(options=[
        advise.option("keep", "keep the stated limit", costs=[_cost()]),
        advise.option("cut", "cut to 2.30", costs=[
            advise.cost("clashscore", reason="not run on this arm",
                        what_would_supply_it="MolProbity on the arm")])])
    text = advise.render(ch)
    assert "NOT MEASURED" in text
    assert "MolProbity on the arm" in text


def test_the_prose_carries_the_not_a_verdict_statement():
    assert "not the package's" in advise.render(_choice())


# ------------------------------------------------------------- the facts


def test_a_framing_figure_needs_a_measurer():
    with pytest.raises(advise.NotAChoice) as e:
        advise.fact("the stated limit", 2.014, "")
    assert "measured it" in str(e.value)


def test_an_absent_framing_figure_is_refused_here():
    """It belongs in the absent list, where it renders as absent."""
    with pytest.raises(advise.NotAChoice) as e:
        advise.fact("CC(1/2) at the limit", None, "the processing log")
    assert "not_measured_but_bears_on_it" in str(e.value)


def test_the_facts_are_rendered_with_what_they_mean():
    ch = _choice(facts=[advise.fact(
        "where I/sigma crosses 2", 2.29, "equal-population shells",
        unit="A", means="beyond this the shells are mostly noise")])
    text = advise.render(ch)
    assert "2.29 A" in text
    assert "mostly noise" in text


def test_a_framing_figure_in_free_text_passes_once_it_is_a_fact():
    """The gate's purpose: the figure is allowed because it has a source."""
    ch = _choice(because="the cut at 2.30 A is not separated from 2.014")
    assert advise.verify(ch)["ok"]


def test_the_module_is_reachable_by_its_own_name():
    """The module and its main export do not share a name.

    The package re-exports the function `choice`, so a module of the
    same name would be shadowed by it: `from depverdict.advise import
    choice` would return the function. The module that defines the
    record is named `present`, and both are importable.
    """
    assert P.verify is advise.verify
    assert P.CHOICE_VERSION == advise.CHOICE_VERSION
    assert callable(P.choice)
    assert P.__name__.endswith("present")


# ------------------------------------ the gate does not fire on prose
#
# Each of these strings contains digits that are not a figure: a page
# range, a residue range, a date, a DOI and a shell range. The gate
# demands no source for them.


@pytest.mark.parametrize("text,why", [
    ("Karplus and Diederichs, 2012, Science 336, 1030-1033", "page range"),
    ("residues 385-390 of chain B", "residue range"),
    ("measured on 2026-11-12", "a date"),
    ("doi:10.1126/science.1218231", "a DOI"),
    ("shells 1-7 were complete", "a shell range"),
])
def test_the_gate_does_not_demand_a_source_for_a_range_or_a_date(text, why):
    ch = _choice(because=text)
    v = advise.verify(ch)
    assert v["ok"], f"{why}: {v['unsupported']}"


def test_a_genuine_negative_figure_is_still_required_to_have_a_source():
    """A hyphen in a range is not a sign, and a real sign is still read.

    This arm separates the range rule above from an exemption for every
    negative number.
    """
    ch = _choice(because="R-free moved by -0.0180, which settles it")
    v = advise.verify(ch)
    assert not v["ok"]
    assert "-0.0180" in v["unsupported"]


def test_a_negative_figure_the_record_supplies_passes():
    ch = _choice(facts=_choice()["facts"]
                 + [advise.fact("delta R-free", -0.002, "paired.run")],
                 because="R-free moved by -0.002, inside the interval")
    v = advise.verify(ch)
    assert v["ok"], v["unsupported"]


def test_an_identifier_is_counted_as_skipped_rather_than_ignored():
    """Skipping is counted, so the gate's stated coverage is what it read."""
    ch = _choice(because="see doi:10.1126/science.1218231 and PMID 22628654")
    v = advise.verify(ch)
    assert v["ok"], v["unsupported"]
    assert v["identifiers_skipped"] == 2


def test_a_cited_convention_is_not_rendered_as_a_measurement():
    """A threshold set by convention is not a number an instrument produced.

    A journal's explanation trigger is therefore rendered as "cited
    from" its source, and "measured by" is kept for measurements.
    """
    ch = _choice(facts=_choice()["facts"] + [
        advise.fact("the journal explanation trigger", 93.0,
                    "Acta Cryst. F Notes for Authors, Table 3",
                    unit="per cent", cited=True),
        advise.fact("the measured completeness", 86.1,
                    "shell_completeness.py", unit="per cent")])
    text = advise.render(ch)
    assert "cited from `Acta Cryst. F Notes for Authors, Table 3`" in text
    assert "measured by `shell_completeness.py`" in text
    assert "measured by `Acta Cryst" not in text


def test_a_cited_figure_is_still_required_to_be_in_the_record():
    """The distinction changes the wording, never the gate's reach."""
    ch = _choice(because="the trigger is 93.0 per cent")
    assert not advise.verify(ch)["ok"]
    ch2 = _choice(facts=_choice()["facts"]
                  + [advise.fact("trigger", 93.0, "Acta F", cited=True)],
                  because="the trigger is 93.0 per cent")
    assert advise.verify(ch2)["ok"]
