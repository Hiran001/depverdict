# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whether the site a component was removed from still carries density.

The question, and why it is separate from how well a component fitted.
"This pose does not fit" and "nothing is at this site" are different
claims. The first is a statement about a model and is what a fit score
measures. The second is a statement about the experiment and needs the
difference map of a model that no longer contains the component. A
component can be modelled wrongly while its site is occupied, and removing
it then exchanges a badly modelled component, which a validation report
shows, for an unmodelled feature, which it does not.

The measurement. The positions of the removed atoms are sampled in the
mFo-DFc map, and the result is read against an empirical null built from
the same rigid shape placed at random empty positions in random
orientations, which is the null used for ligand magnitude in
`depverdict.ligand.density`. A cluster of n atoms has more chance of
catching a peak than one point does, so a per-point null would understate
what chance can produce, and a mean quoted without a null has no scale.

`require_unoccupied` raises rather than warns because the two errors are
unequal. Refusing a removal whose site is occupied costs the rebuild of a
component that needed one. Allowing it leaves in the deposition an
undeclared feature that no other check in this package looks for.

Scope. The result does not identify what occupies the site. Density at the
removed positions shows that something is there which the removed shape
matched; it does not show that the removed pose was right, and a partial
match is the common case. The verdict names the three readings that remain
open (rebuild, model two orientations, or leave the component out and
declare the density) and leaves the choice between them to the depositor.

On an empty or unusable input: NOT A PASS. The state is `not_assessed`
with a reason, nothing having been compared, and `require_unoccupied`
raises on it.
"""
from __future__ import annotations

import statistics

import gemmi

from ..ligand.density import EmptySpace, magnitude_null
from .density import Maps

#: Placements of the removed shape in empty space. The same default as the
#: ligand magnitude null, so the two are read on one scale.
N_PLACEMENTS = 300

#: A site is called occupied when its mean mFo-DFc exceeds this quantile of
#: the null. Not a sigma level: the quantity is a quantile of this map's own
#: empty space, so a noisy map raises the bar on itself.
NULL_QUANTILE = "q99"

#: The observation must also clear the null's maximum over every
#: placement. One bar is on a quantile and one on the whole null, because
#: a q99 over 300 placements is the third-highest value and a single
#: placement landing on a real feature would set it.
REQUIRE_ABOVE_MAX = True


class SiteStillOccupied(Exception):
    """Raised when a removal is not supported by a measurement.

    Either the site is still occupied, so the removal would leave
    unexplained density behind, or the site was not assessed.
    """

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


def removed_positions(st: gemmi.Structure, chain: str, seqid: int,
                      comp: str | None = None) -> list:
    """Heavy-atom positions of one residue, from the model that still has it.

    A removal is measured against the map of the model that no longer
    contains the component, and the positions come from the model that
    did. A post-removal model holds no such residue, so the lookup raises
    rather than returning an empty list.
    """
    for ch in st[0]:
        if ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num != seqid:
                continue
            if comp is not None and r.name.strip().upper() != comp.strip().upper():
                continue
            pos = [a.pos for a in r if a.element != gemmi.Element("H")]
            if not pos:
                raise LookupError(
                    f"{chain}/{r.name}{seqid} carries no heavy atom, so "
                    f"there are no positions to sample")
            return pos
    raise LookupError(
        f"no residue {chain}/{seqid}"
        + (f" named {comp}" if comp else "")
        + " in this model. The positions must come from the model that "
          "still contains the component, not the one it was removed from")


#: An atom of `st_after` this close to a removed position means the model
#: still occupies the site, so the map is not a post-removal map.
STILL_PRESENT_A = 0.5


def assess_removal(positions: list, maps: Maps, st_after: gemmi.Structure,
                   placements: int = N_PLACEMENTS, seed: int = 0,
                   allow_pre_removal: bool = False,
                   empty: EmptySpace | None = None) -> dict:
    """Whether the site at `positions` is still occupied in `maps`.

    `st_after` is the model without the component, and the empty-space null
    is built from it: built from the model that still had the component,
    the component's own site would be excluded from the solvent and the
    null would be drawn from a different population.

    Requires a map computed from a model that no longer contains the
    component, which in practice means after re-refinement. In the map of a
    model that still contains it, mFo-DFc at its atoms reports misfit: near
    zero where the model explains the density and negative where the model
    has more electrons than the data support. That is a different quantity
    from what the site of an absent component shows: "this pose fits badly"
    is not "nothing is here".

    The model is therefore checked for atoms within `STILL_PRESENT_A` of
    the positions given, and the result is `not_assessed` when any is
    found. `allow_pre_removal` is for a caller that wants the misfit
    reading; the choice is recorded in the result as `pre_removal_allowed`.
    Where the check itself cannot run, the result carries
    `presence_check: "could not run"` and the assessment proceeds.

    `empty` is an `EmptySpace` built from `st_after`, for a caller that
    assesses several sites of one model on one map: the null is a property
    of the map's empty space, so one is built and every site is compared
    with it. Without it one is built here.
    """
    # The map's frame is compared against the model here, once for both
    # transports: the CLI and the server each call this with a newly
    # built Maps, and a map of another crystal is refused before any
    # site is sampled.
    maps.assert_matches_model(st_after)
    out = {"n_atoms": len(positions), "placements_requested": placements}
    if not positions:
        out.update({"state": "not_assessed",
                    "why": "no positions were given, so nothing was "
                           "sampled and nothing is established"})
        return out
    if maps.diff is None:
        out.update({"state": "not_assessed",
                    "why": "this map set carries no difference map, and the "
                           "2mFo-DFc map contains the model's own "
                           "contribution so it cannot answer this"})
        return out

    # Whether this is a post-removal map. A model that still occupies
    # these positions means it is not, and the number measured would then
    # be misfit rather than the occupancy of a vacated site.
    try:
        from .. import symmetry
        ns = symmetry.neighbor_search(st_after, STILL_PRESENT_A + 1.0)
        still = 0
        for q in positions:
            for mark in ns.find_atoms(q, '\0', radius=STILL_PRESENT_A):
                if mark.to_cra(st_after[0]).atom.pos.dist(q) <= STILL_PRESENT_A:
                    still += 1
                    break
    except Exception:                                      # noqa: BLE001
        still = 0
        out["presence_check"] = "could not run"
    out["atoms_still_present"] = still
    out["pre_removal_allowed"] = bool(allow_pre_removal)
    if still and not allow_pre_removal:
        out.update({
            "state": "not_assessed",
            "why": (f"{still} of {len(positions)} position(s) are still "
                    f"occupied by an atom of the model given, so this is "
                    f"not the map of a model without the component. In such "
                    f"a map mFo-DFc at these positions reports MISFIT, not "
                    f"whether a vacated site is occupied, and the two are "
                    f"not interchangeable. Re-refine without the component "
                    f"and pass that model and its map, or set "
                    f"allow_pre_removal to ask for the misfit reading "
                    f"deliberately"),
        })
        return out

    vals = [maps.at(p)[1] for p in positions]
    out["observed_mean"] = round(statistics.fmean(vals), 4)
    out["observed_median"] = round(statistics.median(vals), 4)
    out["observed_max"] = round(max(vals), 4)
    out["atoms_at_or_above_2_sigma"] = sum(1 for v in vals if v >= 2.0)
    out["atoms_at_or_above_3_sigma"] = sum(1 for v in vals if v >= 3.0)

    # `EmptySpace` is built from the structure alone, as `depverdict.ligand`
    # builds it, so the solvent population is the one the ligand magnitude
    # null is drawn from. Its second argument is a clearance radius, not a
    # map.
    if empty is None:
        empty = EmptySpace(st_after)
    null = magnitude_null(positions, maps, empty, placements=placements,
                          seed=seed, which="diff")
    out["null"] = null
    if not null.get("usable"):
        out.update({"state": "not_assessed",
                    "why": "the null could not be formed: "
                           + str(null.get("why"))})
        return out

    bar = null[NULL_QUANTILE]
    out["null_bar"] = bar
    out["null_max"] = null["max"]
    clears_bar = out["observed_mean"] > bar
    clears_max = out["observed_mean"] > null["max"]
    if clears_bar and (clears_max or not REQUIRE_ABOVE_MAX):
        out.update({
            "state": "occupied",
            "why": (f"mean mFo-DFc at the removed positions is "
                    f"{out['observed_mean']:+.2f} sigma against a null "
                    f"{NULL_QUANTILE} of {bar:+.2f} and a null maximum of "
                    f"{null['max']:+.2f} over {null['placements']} "
                    f"placements of this same shape in this map's empty "
                    f"space"),
            "open_readings": [
                "rebuild the component so that every atom fits",
                "model two partially occupied orientations",
                "leave it out and declare the density in the deposition",
            ],
            "what_this_does_not_say": (
                "what occupies the site, nor that the removed pose was "
                "right. A partial match is the common case."),
        })
        return out
    out.update({
        "state": "unoccupied",
        "why": (f"mean mFo-DFc at the removed positions is "
                f"{out['observed_mean']:+.2f} sigma, which this map's own "
                f"empty space reaches: null {NULL_QUANTILE} "
                f"{bar:+.2f}, maximum {null['max']:+.2f} over "
                f"{null['placements']} placements"),
    })
    return out


def require_unoccupied(result: dict) -> dict:
    """Raise unless the site was assessed and found unoccupied.

    `not_assessed` raises: nothing was compared, so no measurement
    supports the removal.
    """
    state = result.get("state")
    if state == "unoccupied":
        return result
    if state == "occupied":
        raise SiteStillOccupied(
            "this removal would leave unexplained density behind: "
            + str(result.get("why")), result)
    raise SiteStillOccupied(
        "this removal was not licensed by any measurement: "
        + str(result.get("why", "the site was not assessed")), result)
