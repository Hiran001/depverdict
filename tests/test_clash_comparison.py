# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The clash decision compares each contact pair.

`fix.clash_verdict` decides whether an operation would create a clash by
comparing the overlap at each contact pair before and after the move. A
comparison of only the deepest overlap on the moved atoms reaches a
different verdict in one specific case: the operation removes a deep
contact and creates a shallower one, so the maximum falls while a new clash
appears.

That case cannot be reached through a real structure without constructing
coordinates to produce it, which is why the decision is a function of the
two contact maps. These controls give it the maps directly.

Not established: that the case occurs in a real model. On the one model
examined the deepest overlap also rose in all nine clash declines, so the
per-pair comparison and the maximum-only comparison give the same counts
there.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict.geometry import fix  # noqa: E402

# A contact pair key as `_overlaps` builds it: two atom names, two altlocs,
# and the symmetry image index.
P1 = ("CE", "", "SG", "", 0)
P2 = ("CE", "", "NE1", "", 0)
P3 = ("O3", "", "CD", "", 0)


def test_a_new_contact_is_refused_while_the_maximum_falls():
    """The case the per-pair comparison exists for.

    The deepest overlap falls from 0.70 to 0.65, so a comparison of maxima
    accepts. A new contact at 0.65 appears where there was none, so the
    per-pair comparison refuses and names it.
    """
    v = fix.clash_verdict({P1: 0.70}, {P1: 0.60, P2: 0.65})
    assert v["worsened"], (
        "a contact created at 0.65 A where there was none must refuse the "
        "operation, and this verdict accepted it")
    assert v["would_decline_on_the_worst_overlap_alone"] is False, (
        "the deepest overlap falls from 0.70 to 0.65 here, so a "
        "maximum-only comparison must NOT refuse. If this is true the "
        "control is no longer testing the difference between the two "
        "comparisons")
    assert v["clash_pairs"][0]["atoms"] == ["CE", "NE1"]
    assert v["clash_pairs"][0]["overlap_before"] == 0.0
    assert v["pairs_with_no_overlap_before"] == 1
    assert "0.00 to 0.65" in v["worsened"][0], v["worsened"]


def test_a_deepening_contact_is_refused_by_either_comparison():
    """The ordinary case, where the two comparisons agree.

    All nine clash declines on the one model examined are of this kind.
    A control holding only this case would pass with the per-pair
    comparison removed.
    """
    v = fix.clash_verdict({P1: 0.52}, {P1: 0.61})
    assert v["worsened"]
    assert v["would_decline_on_the_worst_overlap_alone"] is True
    assert v["pairs_with_no_overlap_before"] == 0


def test_an_operation_that_improves_every_contact_is_accepted():
    """The negative half: an operation that improves every contact passes."""
    v = fix.clash_verdict({P1: 0.80, P2: 0.50}, {P1: 0.30, P2: 0.10})
    assert not v["worsened"], v["worsened"]
    assert v["would_decline_on_the_worst_overlap_alone"] is False


def test_a_contact_inside_the_tolerance_is_accepted():
    """A rise inside the tolerance is accepted and one past it is refused."""
    tol = fix.CLASH_TOLERANCE
    v = fix.clash_verdict({P1: 0.60}, {P1: 0.60 + tol / 2})
    assert not v["worsened"], (
        f"a rise of {tol / 2} A is inside the {tol} A tolerance and must "
        f"not refuse")
    v = fix.clash_verdict({P1: 0.60}, {P1: 0.60 + tol * 2})
    assert v["worsened"], f"a rise of {tol * 2} A is past the tolerance"


def test_a_contact_below_the_clash_threshold_is_accepted():
    """Depth matters as well as direction."""
    assert not fix.clash_verdict({}, {P1: fix.CLASH - 0.01})["worsened"]
    assert fix.clash_verdict({}, {P1: fix.CLASH + 0.01})["worsened"]


def test_several_new_contacts_are_all_named():
    v = fix.clash_verdict({}, {P1: 0.50, P2: 0.60, P3: 0.70})
    assert len(v["clash_pairs"]) == 3
    assert v["pairs_with_no_overlap_before"] == 3
    assert v["worst_overlap_after"] == 0.70
    assert v["worst_overlap_before"] == 0.0


def test_an_empty_pair_of_maps_refuses_nothing_and_says_so():
    """An empty input is neither a pass nor a failure.

    No contact within the search radius is a real and common result, and
    the verdict for it is that nothing refuses the operation. The maxima
    are 0.0 rather than absent, so a consumer formatting them cannot
    raise.
    """
    v = fix.clash_verdict({}, {})
    assert v["worsened"] == []
    assert v["clash_pairs"] == []
    assert v["worst_overlap_before"] == 0.0
    assert v["worst_overlap_after"] == 0.0
    assert v["would_decline_on_the_worst_overlap_alone"] is False


def test_an_empty_worsened_set_implies_the_maximum_did_not_cross():
    """The implication `_check` asserts, over a sweep rather than one case.

    `worst_overlap_before` is the maximum over the before map, so a pair
    whose after value exceeds it by more than the tolerance exceeds its own
    before value by more than the tolerance too. An empty `worsened` with
    the maximum-only condition true would mean the two disagree, which the
    pair accounting does not permit, and `_check` raises on it.
    """
    step = 0.05
    n = 0
    for b1 in [i * step for i in range(0, 25)]:
        for b2 in [i * step for i in range(0, 25)]:
            for a1 in [i * step for i in range(0, 25)]:
                v = fix.clash_verdict({P1: b1, P2: b2}, {P1: a1})
                n += 1
                if not v["worsened"]:
                    assert not v["would_decline_on_the_worst_overlap_alone"], (
                        f"before {b1:.2f}/{b2:.2f} after {a1:.2f}: no pair "
                        f"refuses and the maximum-only comparison does, "
                        f"which breaks the implication _check asserts")
    assert n == 25 ** 3, n
