# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The density evidence a coordinate edit is permitted to act on.

The experimental density decides whether coordinates may be moved. The
geometry writer measures the targeted restraint, collateral restraints,
peptide planes, displacement and clashes, and this module supplies the
measurement against the map. An edit either carries density evidence
bound to the model it edits, or it is a geometry-only operation and is
recorded as one.

The outcomes, and what each permits:

  SUPPORTED      a `CONFORMATION` claim whose moved atoms all sit in
                 ordered density after the move, none having fallen by
                 more than `MAX_FALL_SIGMA` where the fall was measured.
                 An automatic move is permitted. Only a `CONFORMATION`
                 claim can reach it, because only that claim asserts the
                 atoms belong where it puts them.
  SUPPORTED_NO_WORSE
                 a `RESTRAINT` claim whose worst single-atom fall is
                 within `MAX_FALL_SIGMA`. An automatic move is
                 permitted. This is a statement about the change and not
                 about the support: the atoms may sit in weak density
                 throughout, which is the ordinary case for a bond or
                 angle correction inside a disordered side chain. It has
                 its own token, so that a consumer keying on the token
                 can tell it from the absolute statement `SUPPORTED`
                 makes.
  NEEDS_REVIEW   for a `CONFORMATION` claim, the weakest moved atom lands
                 between `WEAK` and `ORDERED`, or an atom falls by more
                 than `MAX_FALL_SIGMA` while the weakest stays ordered.
                 For a `RESTRAINT` claim, an atom falls by more than
                 `MAX_FALL_SIGMA` while the weakest stays at or above
                 `WEAK`, or the density before the move was not
                 measured. A person decides; the writer declines.
  NOT_SUPPORTED  any moved atom lands in difference density at or below
                 `NEGATIVE`, which is the data contradicting the atom.
                 For a `CONFORMATION` claim, also where the weakest moved
                 atom lands below `WEAK`. For a `RESTRAINT` claim, also
                 where an atom falls by more than `MAX_FALL_SIGMA` and
                 the weakest lands below `WEAK`. The writer declines.
  UNASSESSED     no non-hydrogen atom of the operation could be sampled.
                 Nothing was measured, so nothing is permitted. This is
                 not a pass. A missing or refused map does not produce
                 this outcome: the writer raises `EvidenceMissing` or
                 `EvidenceError`.

The candidate is evaluated at its new coordinates. A good value where the
atom started says nothing about where it is being put, and the move is a
change of position. `support` is called after the operation is applied in
memory and before it is accepted.

The evidence is bound to the model and the map. A map path carries no
connection to a model, and a decision taken against one model does not
transfer to another. The cell and space group are compared by
`Maps.assert_matches_model`, and the digests of both files are recorded so
a consumer can see which pair produced a verdict.
"""
from __future__ import annotations

import hashlib
import pathlib

from ..diagnose.density import ORDERED, WEAK, NEGATIVE

#: How far any single moved atom may fall and still permit an automatic
#: move, in sigma of this map. A judgement, not a measurement: it is half
#: the distance between `WEAK` and `ORDERED`, so a move that costs more
#: than half the band between weak and ordered density is referred to a
#: person. The number is stated here so that it can be reviewed directly.
MAX_FALL_SIGMA = (ORDERED - WEAK) / 2.0

#: What an operation claims, which decides what the density must show.
#:
#: `CONFORMATION` is a claim that the atoms belong somewhere else: a
#: side-chain rotamer change moves a group across a torsional barrier and
#: asserts a different conformation, so the recipient site has to support
#: it in absolute terms. Better support in another copy is a reason to
#: consider a candidate and is not evidence about the site receiving it.
#:
#: `RESTRAINT` is a claim about a bond length, an angle or a plane: that a
#: measured value should sit at its ideal. It moves an atom by a fraction
#: of an Angstrom and asserts nothing about where the group belongs. An
#: absolute requirement would refuse to tidy geometry wherever a side
#: chain is disordered, and it would not be a safeguard: a low density
#: value can mean disorder, low occupancy or a misplaced model, and it
#: does not select between correcting, rebuilding and leaving a feature
#: alone. The condition is therefore that the move must not make the
#: support worse.
CONFORMATION = "conformation"
RESTRAINT = "restraint"

SUPPORTED = "supported"
SUPPORTED_NO_WORSE = "supported_no_worse"
NEEDS_REVIEW = "needs_review"
NOT_SUPPORTED = "not_supported"
UNASSESSED = "unassessed"

#: The outcomes a writer may act on without a person. There are two
#: tokens for two evidential standards, both automatic, so that no
#: writer's behaviour depends on the split and no reader can take the
#: weaker for the stronger. A consumer that wants the absolute statement
#: reads `SUPPORTED`; one that only needs "an automatic move is
#: permitted" reads this tuple.
AUTOMATIC = (SUPPORTED, SUPPORTED_NO_WORSE)


class EvidenceError(ValueError):
    """The evidence offered cannot support a coordinate edit."""


class EvidenceMissing(EvidenceError):
    """A coordinate edit was requested with no density evidence."""


def digest(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


class DensityEvidence:
    """A map, bound to one model, that an edit may be measured against."""

    def __init__(self, maps, st, model_path: str, map_path: str = ""):
        self.maps = maps
        self.model_path = str(model_path)
        self.map_path = str(map_path or getattr(maps, "path", ""))
        # A map of another crystal is refused before anything is
        # sampled. `assert_matches_model` raises ValueError, which the
        # caller turns into a refusal rather than into a verdict.
        self.crystal = maps.assert_matches_model(
            st, model_path=self.model_path)
        try:
            self.model_digest = digest(self.model_path)
        except OSError as exc:
            raise EvidenceError(
                f"the model {self.model_path} could not be digested "
                f"({exc}), so this evidence could not be bound to it and "
                f"nothing may be measured against it.") from exc
        # A map path that cannot be read is a refusal, not an empty
        # digest. An evidence record with a blank map digest could not be
        # told from one taken against a map that was never named.
        if self.map_path:
            try:
                self.map_digest = digest(self.map_path)
            except OSError as exc:
                raise EvidenceError(
                    f"the map {self.map_path} could not be digested "
                    f"({exc}), so a verdict taken against it could not be "
                    f"traced to a file.") from exc
        else:
            self.map_digest = ""

    def provenance(self) -> dict:
        return {
            "model": self.model_path, "model_sha256_16": self.model_digest,
            "map": self.map_path, "map_sha256_16": self.map_digest,
            "crystal_match": self.crystal,
            "thresholds_sigma": {"ordered": ORDERED, "weak": WEAK,
                                 "negative_difference": NEGATIVE,
                                 "max_fall": round(MAX_FALL_SIGMA, 3)},
            "outcome_permitting_an_automatic_move": list(AUTOMATIC),
        }

    def at(self, atoms, positions=None) -> dict:
        """The weakest 2mFo-DFc and the worst mFo-DFc over these atoms.

        `positions`, when given, is sampled instead of each atom's current
        position, one per atom in the same order. It is how the same set
        of atoms is measured where they were before an operation moved
        them, without copying the structure.
        """
        if positions is not None and len(positions) != len(atoms):
            raise EvidenceError(
                f"{len(positions)} position(s) were given for "
                f"{len(atoms)} atom(s). Sampling them against each other "
                f"would report a density for the wrong atom. Nothing was "
                f"sampled.")
        best, worst_diff, per = None, None, []
        for i, a in enumerate(atoms):
            if a.element.name == "H":
                continue
            pos = a.pos if positions is None else positions[i]
            b, d = self.maps.at(pos)
            # The raw value is kept beside the rounded one. The
            # difference of two samples rounded to 0.01 sigma can be off
            # by up to 0.01, so the arithmetic is done on the raw values
            # and the record carries the rounded ones for reading.
            per.append({"atom": a.name, "sigma": round(b, 2),
                        "sigma_raw": b,
                        "difference_sigma": (round(d, 2)
                                             if d is not None else None)})
            best = b if best is None else min(best, b)
            if d is not None:
                worst_diff = d if worst_diff is None else min(worst_diff, d)
        return {"weakest_sigma": (round(best, 2) if best is not None
                                  else None),
                "weakest_sigma_raw": best,
                "worst_difference_sigma": (round(worst_diff, 2)
                                           if worst_diff is not None
                                           else None),
                "atoms": per}

    def support(self, atoms, before_positions=None,
                claim: str = CONFORMATION) -> dict:
        """The outcome for a candidate, measured where the atoms now are.

        `before_positions` are the positions these same atoms held before
        the operation, which is what makes a fall measurable. Without
        them the fall condition cannot fire, and the record carries
        `fall_measured: False` rather than reporting that it passed. A
        `RESTRAINT` claim without them is `NEEDS_REVIEW`.
        """
        after = self.at(atoms)
        before = (self.at(atoms, before_positions)
                  if before_positions is not None else None)
        weakest = after["weakest_sigma"]
        worst_d = after["worst_difference_sigma"]

        # The fall is bounded per atom, not on the minimum over the set.
        # A rule written on the minimum cannot see an atom collapse while
        # another holds the minimum steady: two atoms at 1.4 and 10.0
        # sigma moving to 1.4 and 1.5 leave the minimum at 1.4, so the
        # set-wise fall is zero while one atom has lost 8.5 sigma of
        # support. The worst single-atom fall is what the condition uses,
        # and the atom it happened at is named.
        fell, fell_at = None, None
        if before:
            b_by = {a["atom"]: a for a in before["atoms"]}
            for a in after["atoms"]:
                was = b_by.get(a["atom"])
                if was is None:
                    continue
                drop = was["sigma_raw"] - a["sigma_raw"]
                if fell is None or drop > fell:
                    fell, fell_at = drop, a["atom"]
            if fell is not None:
                fell = round(fell, 2)

        if claim not in (CONFORMATION, RESTRAINT):
            raise EvidenceError(
                f"{claim!r} is not a claim this can judge. An operation "
                f"asserts a {CONFORMATION} or a {RESTRAINT}, and the two "
                f"are measured differently.")
        absolute = claim == CONFORMATION

        if weakest is None:
            outcome, why = UNASSESSED, ("no non-hydrogen atom of this "
                                        "operation could be sampled")
        elif worst_d is not None and worst_d <= NEGATIVE:
            outcome, why = NOT_SUPPORTED, (
                f"a moved atom lands in difference density at "
                f"{worst_d:+.2f} sigma, at or past the {NEGATIVE} sigma at "
                f"which the data contradicts an atom")
        elif not absolute and fell is not None and fell > MAX_FALL_SIGMA \
                and weakest < WEAK:
            # Each number is attributed to the atom it belongs to.
            # `weakest` is the minimum over every moved atom and
            # `fell_at` is the atom with the worst single-atom fall, and
            # the two need not be the same atom: with CB unmoved at 0.20
            # and CG falling from 8.80 to 0.40, the fall of 8.40 sigma is
            # CG's and the 0.20 is CB's. The condition tests both
            # quantities, so the sentence reports both, each with its
            # own atom.
            _landed = next((a["sigma"] for a in after["atoms"]
                            if a["atom"] == fell_at), None)
            outcome, why = NOT_SUPPORTED, (
                f"{fell_at} loses {fell:.2f} sigma and lands at "
                + (f"{_landed:.2f}" if _landed is not None
                   else "a value that was not sampled")
                + f", and the weakest moved atom lands at {weakest:.2f}, "
                f"below the {WEAK} that counts as weak density, so this "
                f"correction of a measured value moves an atom out of "
                f"what support it had")
        elif not absolute and fell is None:
            outcome, why = NEEDS_REVIEW, (
                "the density before the move was not measured, so whether "
                "this correction makes the support worse is unknown")
        elif absolute and weakest < WEAK:
            outcome, why = NOT_SUPPORTED, (
                f"the weakest moved atom lands at {weakest:.2f} sigma, "
                f"below the {WEAK} sigma that counts as weak density, and "
                f"a change of conformation asserts that the atoms belong "
                f"where it puts them")
        elif absolute and weakest < ORDERED:
            outcome, why = NEEDS_REVIEW, (
                f"the weakest moved atom lands at {weakest:.2f} sigma, "
                f"between weak ({WEAK}) and ordered ({ORDERED}), so "
                f"whether to move it is a person's decision")
        elif fell is not None and fell > MAX_FALL_SIGMA:
            # The band is derived from the number rather than fixed in
            # the sentence. A RESTRAINT claim reaches this branch with
            # its weakest atom anywhere at or above `WEAK`, so the clause
            # states which band the figure lies in.
            _band = ("still in ordered density" if weakest >= ORDERED
                     else f"below the {ORDERED} sigma that counts as "
                          f"ordered")
            outcome, why = NEEDS_REVIEW, (
                f"{fell_at} has fallen {fell:.2f} sigma, past the "
                f"{MAX_FALL_SIGMA:.2f} this permits automatically, and "
                f"the weakest moved atom lands at {weakest:.2f} sigma, "
                f"{_band}")
        elif absolute:
            outcome, why = SUPPORTED, (
                f"every moved atom is in ordered density after the move, "
                f"the weakest at {weakest:.2f} sigma")
        else:
            # The restraint branch tests the fall, so its sentence
            # reports the fall. It has its own token and wording because
            # it does not test the absolute condition the conformation
            # branch tests.
            _band = ("in ordered density" if weakest >= ORDERED
                     else ("between the "
                           f"{WEAK} that counts as weak and the "
                           f"{ORDERED} that counts as ordered"
                           if weakest >= WEAK
                           else f"below the {WEAK} that counts as weak "
                                f"density"))
            outcome, why = SUPPORTED_NO_WORSE, (
                f"the correction did not make the support worse: the "
                f"worst single-atom fall is {fell:+.2f} sigma, within "
                f"the {MAX_FALL_SIGMA:.2f} this permits. The weakest "
                f"moved atom is at {weakest:.2f} sigma, {_band}. This "
                f"outcome is about the CHANGE and not about the support, "
                f"so it does not state that the atoms sit in ordered "
                f"density")
        return {"outcome": outcome, "why": why, "claim": claim,
                "after": after, "before": before,
                "fell_sigma": fell,
                "fell_at_atom": fell_at,
                "fall_is_per_atom": True,
                "fall_measured": fell is not None,
                "permits_automatic_move": outcome in AUTOMATIC}
