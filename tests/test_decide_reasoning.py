# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the decision structure.

Two properties of the structure are under control: one instrument is not
counted twice towards confidence, and the asymmetry between the two
possible errors is stated. Each has a control that fails if the property
is lost.
"""
import pytest

from depverdict.decide import reasoning as R


def _line(name, says, independent_of=(), conclusive=False):
    return R.Line(name, f"instrument for {name}", 1.0, says,
                  independent_of=independent_of, conclusive=conclusive)


WORSE = "claiming an absent feature is worse than omitting a present one"


def test_two_views_of_one_instrument_count_once():
    """Two lines that do not name each other as independent form one
    group and count once."""
    d = R.decide("x is present",
                 [_line("per-atom density", R.AGAINST),
                  _line("real-space correlation", R.AGAINST)],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["n_independent_lines"] == 1, d["independent_groups"]
    assert d["confidence"] == "one independent line", (
        "two views of one instrument were counted as two lines")


def test_two_genuinely_independent_lines_count_twice():
    d = R.decide("x is present",
                 [_line("density", R.AGAINST, independent_of=("chemistry",)),
                  _line("chemistry", R.AGAINST, independent_of=("density",))],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["n_independent_lines"] == 2
    assert d["confidence"] == "two or more independent lines"


def test_independence_declared_on_ONE_side_only_is_refused():
    """Independence has to be declared by both lines.

    A measurement cannot certify its own independence from another.
    """
    d = R.decide("x is present",
                 [_line("density", R.AGAINST, independent_of=("chemistry",)),
                  _line("chemistry", R.AGAINST)],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["n_independent_lines"] == 1, (
        "one-sided independence was honoured, which lets a line vote twice")


def test_a_conclusive_line_settles_it_against_a_disagreeing_group():
    """The glycerol case: density borderline, chemistry conclusive."""
    d = R.decide("a GOL is present",
                 [_line("shape", R.BORDERLINE, independent_of=("precedent",)),
                  _line("atoms", R.SUPPORTS, independent_of=("precedent",)),
                  R.Line("precedent", "fragment distribution", "no neighbour",
                         R.AGAINST, independent_of=("shape", "atoms"),
                         conclusive=True, why="no neighbour in 154 fragments")],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["verdict"] == "against_the_assertion"
    assert d["confidence"] == "conclusive"
    assert "no neighbour" in d["why"]


def test_a_neutral_line_cannot_eject_anything():
    """A neutral line does not count against the assertion.

    A phosphate at RSCC 0.95 with a B ratio of 2.03 is kept. A rule that
    let a high B vote against would remove correctly modelled groups.
    """
    d = R.decide("a PO4 is present",
                 [_line("shape", R.SUPPORTS, independent_of=("b_factor",)),
                  R.Line("b_factor", "B ratio to the model mean", 2.03,
                         R.NEUTRAL, independent_of=("shape",),
                         why="high B with density present is a real group "
                             "loosely held")],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["verdict"] == "supported", d


def test_an_unclear_decision_defaults_and_SAYS_it_defaulted():
    d = R.decide("x is present",
                 [_line("density", R.SUPPORTS, independent_of=("chemistry",)),
                  _line("chemistry", R.AGAINST, independent_of=("density",))],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["verdict"] == "against_the_assertion"
    assert d["confidence"] == "borderline", "a tie was reported as confident"
    assert "Defaulted because" in d["why"]
    assert d["worse_error"] == WORSE


def test_nothing_measured_is_NOT_a_verdict_about_the_model():
    """ON NOTHING: `not_assessed`, and the reason says what that is not.

    With every line NOT_MEASURED the verdict is `not_assessed`, and `why`
    states that it is not a statement about the model.
    """
    d = R.decide("x is present",
                 [_line("density", R.NOT_MEASURED),
                  _line("chemistry", R.NOT_MEASURED)],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert d["verdict"] == "not_assessed"
    assert "not a statement about the model" in d["why"]
    assert d["not_measured"] == ["density", "chemistry"]


def test_the_asymmetry_is_REQUIRED_not_optional():
    """The asymmetry between the two errors is a required argument, so
    every decision states it."""
    with pytest.raises(TypeError):
        R.decide("x", [_line("a", R.SUPPORTS)])


def test_an_invalid_verdict_string_is_refused_at_construction():
    with pytest.raises(AssertionError):
        R.Line("a", "i", 1.0, "probably_fine")


def test_the_output_states_how_to_read_the_count():
    d = R.decide("x is present", [_line("density", R.SUPPORTS)],
                 worse_error=WORSE, default_when_unclear="against_the_assertion")
    assert "one instrument looked at twice" in d["how_to_read_the_count"]
    assert "a deletion" in d["what_this_is_not"]  # the key names the negation
