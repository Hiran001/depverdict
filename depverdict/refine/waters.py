# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Triage ordered waters against the validation report, and against density.

Ordered water is the easiest thing in a model to get wrong. Adding waters adds
parameters, which lowers R-work, and R-free can then move in either direction,
so R-free does not show whether a water is real. The evidence that does is the
density it sits in and whether it collides with anything.

The wwPDB validation report already carries both, per residue: clash count and
magnitude, and real-space fit as RSRZ, RSCC and EDIAm. This module reads what
`diagnose.valreport` has already parsed and turns it into a per-water verdict
with the evidence attached.

A clash is not resolved automatically. A clash between a water and a side chain
means one of the two is wrong. Deleting the water always clears the clash, and
doing that automatically can hide a modelling error in the protein. Every clash
verdict therefore names the partner, so that a person can decide which atom is
misplaced.

Nothing here edits a model in place. `prune` returns a new structure and the
caller decides where to write it.
"""
from __future__ import annotations

WATER_NAMES = {"HOH", "DOD", "WAT"}

# Thresholds. These are this package's choices and not community standards,
# and each is named here with its reason so that it can be examined and
# changed.
CLASH_SERIOUS = 0.5      # Angstrom overlap. Above this the contact is not a
                         # close approach, it is two atoms in the same place.
CLASH_MINOR = 0.4

# Density thresholds are relative to the other waters in the same structure,
# not absolute.
#
# A fixed EDIAm < 0.4, taken from residue-level practice, does not transfer
# to waters. Measured across 26 entries and 8,980 waters it removes a median
# of 22 percent and up to 47 percent, with essentially every removal coming
# from that one criterion, and the structures losing most are at 0.48 to 1.29
# Angstrom, where waters are best determined.
#
# Waters sit systematically lower on EDIAm than protein residues in every
# entry examined (4G5X: water median 0.44 against protein 0.94; 4LZT 0.53
# against 0.81; 5D8V 0.55 against 0.74). A single atom does not score like a
# multi-atom residue on a metric built for residues.
#
# A purely relative rule flags a fixed share of waters however good the
# structure is. A weak-density criterion alone therefore yields REVIEW and
# never REMOVE. REMOVE needs a serious clash as well, or negative difference
# density, which is an absolute signal.
EDIAM_RELATIVE_QUANTILE = 0.10   # bottom decile of this entry's waters
RSCC_POOR = 0.60         # real-space correlation, absolute, rarely decisive
RSRZ_POOR = 2.0          # the wwPDB convention; in practice rarely reported
                         # for waters at all, so it almost never fires
# THE REPORT-FLAGGED REMOVAL CANDIDATES. A water is a candidate for removal
# by the decision loop on any of three grounds, each a flag of the
# validation report or of the map: a serious clash (`CLASH_SERIOUS`); any
# clash together with a report RSCC below `RSCC_FLAGGED`; or mFo-DFc below
# -3 sigma at the water. A candidate is a selection and not a verdict:
# deleting a water asserts that nothing belongs at its site, and the
# measurement that bears on that is the difference map recomputed without
# it (`diagnose.omit_site.assess_removal`), which the loop applies after the
# deletion. Weak density alone is never a ground.
RSCC_FLAGGED = 0.80
REMOVAL_GROUNDS = ("clash_serious", "clash_with_rscc_below_flagged",
                   "negative_difference_density")

# B factors are compared against this structure's own waters, for the same
# reason the density thresholds are.
#
# The alternative, a water B exceeding 1.8 times the model mean B, is a bar
# set by the polymer: the model mean is a per-atom mean over every non-H atom
# and polymer atoms dominate it. Measured over 151 entries and 45,548 waters,
# that rule flags a median of 7.3 percent of an entry's waters and ranges
# from 0 to 69.7 percent, with 20 entries above half. Its hit rate is ordered
# by how well the structure is refined: Spearman -0.856 against the model
# mean B and -0.671 against resolution, so it fires hardest where the data is
# best. On a 1.4 Angstrom entry with a mean B of 15.2 the threshold lands at
# 27.4 and the water B distribution starts at 27.3, flagging 637 of 640
# waters.
#
# Against the median B of the entry's own waters, over the same 151 entries,
# the median flagged fraction is 0.0 percent and the maximum 19.0, no entry
# exceeds half, Spearman against resolution falls to -0.093, and among the 70
# entries where the rule fires at all it is -0.142 against the model mean B.
# The rule is silent in 81 of 151 entries, and those have a higher mean B
# (median 33.2 against 21.9 where it fires), so whether the criterion fires
# still relates to the structure's order, much more weakly and in the same
# direction.
#
# Applied only at or above B_MIN_WATERS waters, because below that there is no
# distribution to take a median of.
B_RATIO_HIGH = 1.8       # times the median B of this entry's own waters
B_MIN_WATERS = 20


def _is_water(resname: str) -> bool:
    return (resname or "").strip().upper() in WATER_NAMES


def _ediam_floor(report_residues: list[dict]) -> float | None:
    """The EDIAm value at the bottom decile of this structure's own waters.

    Returns None when fewer than 20 waters carry the metric, which is too
    few to form a distribution. The density criterion is then not applied,
    and no fixed constant is substituted.
    """
    vals = sorted(r["ediam"] for r in report_residues
                  if _is_water(r.get("resname", "")) and r.get("ediam") is not None)
    if len(vals) < 20:
        return None
    return vals[int(EDIAM_RELATIVE_QUANTILE * (len(vals) - 1))]


def _b_ceiling(report_residues: list[dict]) -> float | None:
    """B above which a water is unusual among this entry's own waters.

    Returns None below B_MIN_WATERS waters carrying a B. The criterion is
    then not applied, and no bar set by the polymer is substituted. See the
    note on B_RATIO_HIGH.
    """
    vals = [r["owab"] for r in report_residues
            if _is_water(r.get("resname", "")) and r.get("owab") is not None]
    if len(vals) < B_MIN_WATERS:
        return None
    vals.sort()
    n = len(vals)
    median = (vals[n // 2] if n % 2
              else 0.5 * (vals[n // 2 - 1] + vals[n // 2]))
    return B_RATIO_HIGH * median if median > 0 else None


def triage(report_residues: list[dict], model_mean_b: float | None = None,
           maps_lookup=None) -> list[dict]:
    """One verdict per water, with the evidence that produced it.

    `report_residues` is `ValidationReport.residues()`, or the same shape from
    `contacts.as_report_residues` when there is no report.

    `maps_lookup` is an optional callable taking (chain, resnum) and returning
    (sigma_2fofc, sigma_fofc), used when maps are available locally. It is
    optional because the validation report alone is often all a depositor has.

    `model_mean_b` is recorded as context and is not what the B criterion
    compares against. The comparison is against the median B of this entry's
    own waters, for the reason set out at B_RATIO_HIGH.
    """
    floor = _ediam_floor(report_residues)
    ceiling = _b_ceiling(report_residues)
    out = []
    for r in report_residues:
        if not _is_water(r.get("resname", "")):
            continue
        reasons, evidence = [], {}

        worst = r.get("worst_clash") or 0.0
        n_cl = r.get("n_clashes") or 0
        if n_cl and worst >= CLASH_SERIOUS:
            reasons.append("clash_serious")
        elif n_cl and worst >= CLASH_MINOR:
            reasons.append("clash_minor")
        if n_cl:
            evidence["clash"] = {"n": n_cl, "worst_overlap_A": round(worst, 2)}

        rscc, rsrz, ediam = r.get("rscc"), r.get("rsrz"), r.get("ediam")
        if rscc is not None and rscc < RSCC_POOR:
            reasons.append("weak_density_rscc")
            evidence["rscc"] = rscc
        if rsrz is not None and rsrz > RSRZ_POOR:
            reasons.append("weak_density_rsrz")
            evidence["rsrz"] = rsrz
        if ediam is not None and floor is not None and ediam <= floor:
            reasons.append("weak_density_ediam_for_this_structure")
            evidence["ediam"] = ediam
            evidence["ediam_floor_this_entry"] = round(floor, 3)

        owab = r.get("owab")
        if owab is not None and ceiling is not None and owab > ceiling:
            reasons.append("high_b_for_this_structure")
            evidence["b_iso"] = owab
            evidence["b_ceiling_this_entry"] = round(ceiling, 1)
            if model_mean_b:
                # Context, not the basis of the verdict.
                evidence["model_mean_b"] = round(model_mean_b, 1)

        if maps_lookup is not None:
            try:
                s2, sd = maps_lookup(r.get("chain", ""), r.get("resnum"))
                if s2 is not None:
                    evidence["map_2fofc_sigma"] = round(s2, 2)
                    if s2 < 1.0:
                        reasons.append("below_1sigma_2fofc")
                if sd is not None:
                    evidence["map_fofc_sigma"] = round(sd, 2)
                    if sd < -3.0:
                        reasons.append("negative_difference_density")
            except Exception as e:
                # Recorded, not swallowed. A lookup that failed is not a
                # lookup that found nothing: the verdict below then rests on
                # contacts alone, and the evidence says so for a caller who
                # supplied maps so that the density would be used.
                evidence["density_lookup_failed"] = (
                    f"{type(e).__name__}: {e}")
                reasons.append("density_not_available")

        # A verdict, not a decision.
        weak = [x for x in reasons if x.startswith("weak_density")]
        density_unavailable = "density_not_available" in reasons
        # Negative difference density is the one density signal that is
        # absolute rather than relative: the map indicates that no atom
        # belongs at the site.
        refuted = "negative_difference_density" in reasons

        if "clash_serious" in reasons and (weak or refuted):
            verdict = "REMOVE"
            note = ("Collides badly and the density does not argue for it. "
                    "Nothing supports keeping this one.")
        elif refuted:
            verdict = "REMOVE"
            note = ("Sits in negative difference density. The map is saying "
                    "there should not be an atom here.")
        elif "clash_serious" in reasons:
            verdict = "REVIEW"
            note = ("Collides badly. One of the two atoms is misplaced and it "
                    "may not be the water. Look at the partner before "
                    "deleting, because removing the water always clears the "
                    "clash whether or not the water was the problem.")
        elif weak or "clash_minor" in reasons \
                or "high_b_for_this_structure" in reasons \
                or "below_1sigma_2fofc" in reasons:
            verdict = "REVIEW"
            note = ("Poorly supported relative to the other waters in this "
                    "structure. That is a reason to look, not a reason to "
                    "delete on its own.")
        elif density_unavailable:
            # KEEP stands, and the note states that it rests on contacts
            # alone and says nothing about the density.
            verdict = "KEEP"
            note = ("Nothing argues against this water, but the density "
                    "lookup FAILED, so this verdict rests on contacts alone. "
                    "It is not a statement about the density. See "
                    "evidence.density_lookup_failed.")
        else:
            verdict = "KEEP"
            note = ""

        # The report-flagged removal grounds (`REMOVAL_GROUNDS`), recorded
        # beside the verdict whatever it is.
        grounds = []
        if "clash_serious" in reasons:
            grounds.append("clash_serious")
        if n_cl and rscc is not None and rscc < RSCC_FLAGGED:
            grounds.append("clash_with_rscc_below_flagged")
            evidence["rscc_report"] = rscc
        if refuted:
            grounds.append("negative_difference_density")

        out.append({
            "chain": r.get("chain", ""), "resnum": r.get("resnum"),
            "resname": r.get("resname", ""), "verdict": verdict,
            "reasons": reasons, "evidence": evidence, "note": note,
            "removal_grounds": grounds,
        })
    return out


def summarise(verdicts: list[dict]) -> dict:
    n = len(verdicts)
    counts = {"KEEP": 0, "REVIEW": 0, "REMOVE": 0}
    for v in verdicts:
        counts[v["verdict"]] += 1
    return {
        "n_waters": n,
        **{k.lower(): v for k, v in counts.items()},
        "pct_removed": round(100 * counts["REMOVE"] / n, 1) if n else 0.0,
        "caveat": ("Adding waters adds parameters and lowers R-work, which "
                   "is fitted. R-free is computed on withheld reflections and "
                   "may move either way, so neither direction establishes "
                   "that adding or removing a water was right. These verdicts "
                   "come from density and contacts, never from R-free."),
    }


def prune(st, verdicts: list[dict], remove_review: bool = False,
          also_remove=()):
    """Return a copy of the structure with the condemned residues gone.

    Never edits in place. `remove_review` is off by default, because a
    REVIEW verdict means a person has to look.

    `also_remove` is an explicit instruction, given as `(chain, seqid)`
    pairs, and bypasses the water test. It is how an ion is removed:
    every other path in this module is gated on a water residue name.

    The decision about an ion is not made here. It is settled by
    `orchestrate.phases.ion_is_removable`, which needs the depositor's
    `structural_ions` list and the difference density at the ion's own
    position: a declared structural ion is never removable whatever the
    map says, and an undeclared one only where the map refutes it below
    -3 sigma. That rule concerns the protein's chemistry and is kept
    outside the water routine.

    Returns the copy, the number removed by verdict and the number
    removed by explicit instruction. The count is split so that a reader
    can see which authority removed what.
    """
    import copy
    drop = {(v["chain"], int(v["resnum"])) for v in verdicts
            if v["verdict"] == "REMOVE"
            or (remove_review and v["verdict"] == "REVIEW")}
    explicit = {(str(c), int(n)) for c, n in (also_remove or ())}
    new = copy.deepcopy(st)
    removed = 0
    removed_explicit = 0
    for model in new:
        for chain in model:
            # Deleted by index, leaving the other residues untouched.
            # Rebuilding the chain from a list of the residues to keep is
            # not equivalent: those are references into the chain's own
            # storage, so emptying the chain first invalidates them, and
            # the residues added back carry an empty component name. A
            # water with an empty name is not a water to any later reader.
            doomed = [i for i, res in enumerate(chain)
                      if _is_water(res.name)
                      and (chain.name, res.seqid.num) in drop]
            # An explicit instruction is not water-gated, and it is the
            # only way a non-water leaves this function.
            named = [i for i, res in enumerate(chain)
                     if (chain.name, res.seqid.num) in explicit
                     and i not in doomed]
            removed_explicit += len(named)
            for i in sorted(set(doomed) | set(named), reverse=True):
                del chain[i]
            removed += len(doomed)

    # The postcondition is asserted: the number of residues that left the
    # copy is checked against the number asked for, by verdict and by
    # explicit instruction.
    _before = sum(1 for m in st for c in m for _ in c)
    _after = sum(1 for m in new for c in m for _ in c)
    _asked = removed + removed_explicit
    if _before - _after != _asked:
        raise RuntimeError(
            f"prune removed {_before - _after} residue(s) and was "
            f"asked for {_asked}: {removed} by verdict and "
            f"{removed_explicit} by explicit instruction. The copy is "
            f"not what was requested and is not returned")

    # Every named residue must have been found. The arithmetic above also
    # balances when a named residue does not exist: nothing is removed,
    # nothing is counted, and the difference is zero. A name that matches
    # no residue is therefore an error here and not a no-op.
    if explicit and removed_explicit != len(explicit):
        _present = {(c.name, r.seqid.num) for m in st for c in m
                    for r in c}
        _absent = sorted(f"{c}/{n}" for c, n in explicit
                         if (c, n) not in _present)
        raise RuntimeError(
            f"{len(explicit)} residue(s) were named for removal and "
            f"{removed_explicit} were removed. Not found in the model: "
            + (", ".join(_absent) if _absent else "none, so the "
               "discrepancy is not a missing residue and the copy is "
               "not what was requested")
            + ". Nothing is returned")
    return new, removed, removed_explicit
