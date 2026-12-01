# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is the ligand supported by the experiment, and is there anything unmodelled.

A ligand is usually the reason the experiment was done and is often the
central figure of the resulting paper, so the evidence for it is read closely.
This module measures that evidence under three rules that the rest of the
package also follows and that matter most for ligands.

**The baseline is this structure's own residues, not a constant.** Waters sit
systematically lower than protein residues on residue-derived fit metrics, so a
threshold taken from residue practice removes a median of 22 percent of the
waters in structures at 0.5 to 1.3 Angstrom. Ligands differ from residues in
the opposite direction, being larger and often better ordered than an average
residue. The correlation is therefore reported both absolutely and as a
percentile of the distribution over this entry's own polymer residues, measured
through the same code path.

**No verdict comes from a fit metric.** Deleting ligand atoms raises the
correlation of the atoms that remain. Lowering occupancy improves the fit.
Adding a ligand to a blob adds parameters and lowers R-work, the fitted
quantity. R-free is computed on withheld reflections and can move in either
direction, so neither direction establishes the placement. The verdict here
comes from the per-atom density, which names the atoms, and the correlation is
reported as corroboration. No threshold is applied to the correlation: none has
been validated per decision.

**A difference blob is not a ligand.** Blob reporting answers "is there
unmodelled density, where, and how big". That is a measurement, and it places
nothing. Fitting a conformer into a blob is model building, the task of Coot or
phenix.ligandfit.
"""
from __future__ import annotations

import gemmi

from .. import symmetry
from ..diagnose.density import Maps, ORDERED, WEAK, NEGATIVE
from ..wording import (FIT_STATISTIC_LIMITS,
                       PARTIAL_LIGAND_IDENTITY)

# ---------------------------------------------------------------------------
# The per-atom threshold, taken from this map's empty space
# ---------------------------------------------------------------------------
# The only verdict this module promotes to a BLOCKER is decided against this
# map's own empty space rather than against a constant.
#
# WEAK = 0.6 sigma is calibrated on protein residues in diagnose/density.py.
# Measured over six PDB-REDO entries, the fraction of empty points exceeding
# it varies fifty-fold (0.0015 to 0.0790) and is not predicted by resolution,
# so "below 0.6 sigma" means something different in every map. A rule
# requiring every atom to be below it is also geometrically harder to satisfy
# as the ligand grows: measured over ligands placed in verified voids, it
# detects 11 of 11 below 13 heavy atoms against 1 of 6 at 43.
SOLVENT_CLEARANCE_A = 6.0     # a point this far from every atom is empty
SOLVENT_SAMPLE = 4000         # points sampled per structure
SOLVENT_QUANTILE = 0.99       # "higher than 99% of empty points in this map"
SOLVENT_ALPHA = 0.05          # one-sided, for "consistent with solvent alone"
SOLVENT_MIN_SAMPLE = 200      # below this there is no distribution to use

# Grid points within this distance of a ligand atom enter the correlation.
#
# The radius is a choice rather than a standard, and it changes the answer: a
# small radius measures the peak and ignores shape, a large one dilutes the
# ligand with its surroundings. The correlation is therefore reported at three
# radii, and a value that falls off with radius indicates a peak-only fit.
RSCC_RADII = (1.5, 2.0, 2.5)
RSCC_DEFAULT = 2.0

# Polymer residues sampled for the baseline distribution. Enough for a stable
# decile, cheap enough to run on every structure.
BASELINE_SAMPLE = 400

# Difference-density contour levels for blob reporting. Blob volume depends
# strongly on the contour, so three levels are reported: a volume quoted at one
# level does not support a packing argument.
BLOB_SIGMA_LEVELS = (2.5, 3.0, 3.5)
BLOB_MIN_VOLUME_A3 = 15.0

# Rule-of-thumb molecular volume per non-hydrogen atom, used only to refute:
# a blob far smaller than n_heavy * this cannot hold the compound. The converse
# does not follow. Organic crystals run about 17-20 A^3 per non-hydrogen atom.
VOLUME_PER_HEAVY_ATOM_A3 = 18.0


def min_symmetry_distance(cell, p: gemmi.Position, q: gemmi.Position) -> float:
    """Shortest distance from p to any symmetry or lattice image of q.

    A difference-map blob is found in the unit cell, not in the asymmetric
    unit, so the blob corresponding to a given ligand is often a symmetry copy
    of it tens of Angstrom away in the deposited frame. The minimum over every
    image is the distance between the blob and the site it sits on.
    """
    best = cell.find_nearest_pbc_image(p, q, 0).dist()
    for idx in range(1, len(cell.images) + 1):
        best = min(best, cell.find_nearest_pbc_image(p, q, idx).dist())
    return best


def pbc_distance(st, pos: gemmi.Position, mark, cra) -> float:
    """Distance from `pos` to the atom behind `mark`, through its symmetry image.

    `mark.to_cra(model).atom.pos` is the atom's position in the asymmetric
    unit. The neighbour search finds symmetry and lattice images, so the mark
    that was within the search radius is frequently not at that position.
    `find_nearest_pbc_image` with `image_idx=0` considers lattice translations
    only, so the mark's own `image_idx` is passed. A crystal is both periodic
    and symmetric, and the distance to a symmetry contact is defined only
    through the image that made the contact.
    """
    return st.cell.find_nearest_pbc_image(pos, cra.atom.pos,
                                          mark.image_idx).dist()


def random_cell_position(rng, cell) -> gemmi.Position:
    """A point drawn uniformly over one unit cell, in Cartesian coordinates.

    Fractional coordinates are drawn on [0, 1) and converted through the cell
    transform. Drawing Cartesian coordinates on [0, a] x [0, b] x [0, c]
    instead samples the cell's bounding box, which equals the cell only when
    the axes are orthogonal. In an oblique cell the box overlaps the cell
    partially, and because the emptiness test is periodic every proposal still
    lands somewhere, so the wrapped distribution is non-uniform while no
    proposal is rejected.

    Measured on a cell with gamma = 120 degrees and alpha = beta = 90, the
    wrapped fractional-y strip [0, 0.15470) takes 26.8 per cent of box-drawn
    proposals against the 15.47 per cent its volume is owed. Sampling in
    fractional space takes 15.5 per cent, the figure the null assumes
    throughout. `tests/test_cell_sampling.py` asserts both halves.
    """
    return cell.orthogonalize(
        gemmi.Fractional(rng.random(), rng.random(), rng.random()))


def solvent_baseline(st, maps: Maps, clearance: float = SOLVENT_CLEARANCE_A,
                    sample: int = SOLVENT_SAMPLE, seed: int = 0) -> dict:
    """What an empty point of this map looks like, in this map's own sigma.

    Random points at least `clearance` from every atom of every symmetry copy.
    Symmetry copies are included because a crystallographic map is periodic: a
    point outside the model's bounding box usually sits on a neighbouring
    molecule rather than in solvent.

    Returns the distribution and the exceedance probability at the threshold
    the verdict will use, so a caller can compute how many atoms of an n-atom
    ligand would clear that threshold on noise alone.
    """
    import random
    rng = random.Random(seed)
    ns = symmetry.neighbor_search(st, clearance + 1.0)
    vals, tries, limit = [], 0, sample * 60
    while len(vals) < sample and tries < limit:
        tries += 1
        p = random_cell_position(rng, st.cell)
        occupied = False
        for mark in ns.find_atoms(p, "\0", radius=clearance):
            cra = mark.to_cra(st[0])
            if pbc_distance(st, p, mark, cra) < clearance:
                occupied = True
                break
        if occupied:
            continue
        sig, _d = maps.at(p)
        vals.append(sig)
    vals.sort()
    out = {"n": len(vals), "points_tried": tries,
           "clearance_A": clearance,
           "quantile_used": SOLVENT_QUANTILE}
    if len(vals) < SOLVENT_MIN_SAMPLE:
        out["usable"] = False
        out["why"] = (
            f"only {len(vals)} empty points found in {tries} tries at "
            f"{clearance} A clearance, which is too few to form a "
            f"distribution. The per-atom threshold falls back to the "
            f"residue-calibrated constant, and that fallback is reported "
            f"rather than hidden.")
        return out

    def q(f):
        return vals[min(len(vals) - 1, int(f * (len(vals) - 1)))]

    out.update({
        "usable": True,
        "median": round(q(0.5), 4),
        "q99": round(q(0.99), 4),
        "q999": round(q(0.999), 4),
        "max": round(vals[-1], 4),
        "p_above_weak_constant": round(
            sum(1 for v in vals if v >= WEAK) / len(vals), 5),
    })
    return out


def atom_threshold(solvent: dict | None) -> tuple:
    """(threshold in sigma, exceedance probability, how it was chosen).

    Floored at the residue-calibrated constant so a very clean map cannot push
    the threshold below it: that direction would call ordinary weak atoms
    absent.
    """
    if not solvent or not solvent.get("usable"):
        return WEAK, None, "constant (no usable solvent baseline)"
    thr = max(WEAK, float(solvent["q99"]))
    if thr <= WEAK:
        return WEAK, solvent.get("p_above_weak_constant"), \
            f"constant {WEAK} sigma (this map's 99th solvent percentile is " \
            f"lower, at {solvent['q99']})"
    return thr, 1.0 - SOLVENT_QUANTILE, \
        f"this map's {SOLVENT_QUANTILE:.2%} solvent percentile"


def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p). Exact, n is small here."""
    from math import comb
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(comb(n, i) * p ** i * (1.0 - p) ** (n - i)
                        for i in range(k, n + 1)))


def consistent_with_solvent(n_atoms: int, n_above: int, p: float | None,
                            alpha: float = SOLVENT_ALPHA,
                            null: dict | None = None) -> dict:
    """Is this ligand indistinguishable from empty solvent?

    The test compares the observed number of atoms above the threshold with
    the number that solvent alone would put there. Both scale with n, so the
    comparison is size-independent by construction. A rule of "every atom
    below threshold" is a conjunction over n atoms: in real solvent each atom
    is another chance to catch a noise spike, so that rule becomes
    geometrically harder to satisfy as the ligand grows and misses large
    drug-like ligands.

    Approximation: atoms of a ligand are about 1.5 A apart and the map is
    spatially correlated, so they are not independent samples and the
    binomial is an approximation. Measured per entry, the independent case
    predicts outcomes closely enough to be usable. Where an empirical null can
    be built it is used instead. With neither a null nor an exceedance
    probability, the all-atoms-below rule is applied. The method that ran is
    recorded in the result.
    """
    # The empirical null replaces the binomial where one could be built. The
    # p-value is (1 + #{k_null >= k_obs}) / (1 + N)
    # rather than the bare fraction, so it can never be exactly zero on a
    # finite sample: with N = 300 the smallest value it can take is 0.0033.
    if null is not None and null.get("usable"):
        counts = null["counts_sorted"]
        ge = sum(1 for k in counts if k >= n_above)
        pv = (1 + ge) / (1 + len(counts))
        return {"consistent": bool(pv > alpha), "p_value": round(pv, 5),
                "expected_above": null["mean"], "observed_above": n_above,
                "alpha": alpha,
                "method": f"empirical null, {len(counts)} placements of this "
                          f"ligand's own shape in this map's empty space",
                "null_max_above": null["max"],
                "null_dispersion_vs_binomial": null.get("dispersion")}
    if p is None:
        return {"consistent": n_above == 0, "p_value": None,
                "expected_above": None,
                "method": "all-atoms-below (no solvent distribution at all)",
                "why": "no solvent exceedance probability available, so the "
                       "all-atoms-below rule was applied"}
    exp = n_atoms * p
    pv = _binom_sf(n_above, n_atoms, p)
    out = {"consistent": bool(pv > alpha), "p_value": round(pv, 5),
           "expected_above": round(exp, 3), "observed_above": n_above,
           "alpha": alpha,
           "method": "binomial, which assumes the atoms are independent "
                     "samples of the map and is known to be anti-conservative "
                     "because they are not"}
    if null is not None:
        out["why_not_empirical"] = null.get("why", "no cluster null supplied")
    return out


# ---------------------------------------------------------------------------
# The empirical null: ligand-shaped clusters of points in this map's empty space
# ---------------------------------------------------------------------------
# Each constant below is a literal in this module, and no code path fits any
# of them to a benchmark result. They were fixed before the benchmark that
# judges them was run, an ordering that cannot be verified from this
# repository.
#
# The binomial above treats a ligand's n atoms as n independent samples of the
# map. A crystallographic map is correlated on the scale of the resolution,
# and a ligand's atoms are about 1.5 Angstrom apart, so they sample one
# correlated neighbourhood. Exceedances therefore arrive in clumps: either
# the neighbourhood sits on a noise ridge and several atoms clear the threshold
# together, or none does. Clumping leaves the mean alone and inflates the
# variance, so the true null is over-dispersed and its upper tail is heavier
# than the binomial's. The binomial p-value then comes out too small, "not
# consistent with solvent" fires too readily, and the ligand is called
# supported when solvent alone could have produced what was seen.
#
# `cluster_null` reports `dispersion`, the ratio of the observed variance to
# the binomial variance at the same mean. It tests the reasoning above
# directly: a ratio near 1 means the binomial is adequate.
#
# Measured over 535 ligands in 34 entries: median 1.118, lower quartile 0.989.
# Over-dispersion is therefore present on real maps and weak, and it does not
# account for the difference between the two rules. Over the same ligands the
# two disagree on 2 verdicts in 112. The empirical null is better justified
# than the binomial and is not measurably better on this data, and both
# figures are reported.
N_CLUSTER_PLACEMENTS = 300
MIN_CLUSTER_PLACEMENTS = 60
CLUSTER_ORIGIN_SAMPLE = 1500
MIN_CLUSTER_ORIGINS = 50


class EmptySpace:
    """Random positions in this crystal that are empty, and the search that proves it.

    Separate from `solvent_baseline`. That function answers "what does an
    empty point look like" and returns a JSON-safe summary that goes into the
    report. This class holds live gemmi objects and answers "where can a whole
    ligand be put without touching anything", which needs the neighbour search
    kept rather than summarised.

    Built once per structure and reused for every ligand in it. When the same
    map is assessed with a ligand moved, the same EmptySpace is passed for both
    assessments: the null is a property of this map's empty space and not of
    where the ligand under test sits, and two different nulls would make the
    two verdicts incomparable.
    """

    def __init__(self, st, clearance: float = SOLVENT_CLEARANCE_A,
                 n: int = CLUSTER_ORIGIN_SAMPLE, seed: int = 0):
        import random
        self.st = st
        self.clearance = clearance
        self._ns = symmetry.neighbor_search(st, clearance + 1.0)
        rng = random.Random(seed)
        self.origins, tries, limit = [], 0, n * 60
        while len(self.origins) < n and tries < limit:
            tries += 1
            p = random_cell_position(rng, st.cell)
            if self.is_empty(p):
                self.origins.append(p)
        self.points_tried = tries
        self.usable = len(self.origins) >= MIN_CLUSTER_ORIGINS

    def is_empty(self, pos: gemmi.Position) -> bool:
        """At least `clearance` from every atom of every symmetry copy.

        The periodic image comes from the mark, not from image 0, because a
        crystal is both periodic and symmetric (see `pbc_distance`).
        """
        for mark in self._ns.find_atoms(pos, "\0", radius=self.clearance):
            cra = mark.to_cra(self.st[0])
            if pbc_distance(self.st, pos, mark, cra) < self.clearance:
                return False
        return True


def _random_rotation(rng) -> gemmi.Mat33:
    """A rotation uniform on SO(3), by Shoemake's quaternion method.

    Uniform random Euler angles are not uniform rotations: they concentrate
    near the poles, which would place every shape in a biased set of
    orientations and narrow the null.
    """
    import math
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    x = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
    y = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
    z = math.sqrt(u1) * math.sin(2 * math.pi * u3)
    w = math.sqrt(u1) * math.cos(2 * math.pi * u3)
    return gemmi.Mat33([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def magnitude_null(positions, maps: Maps, empty: EmptySpace,
                   placements: int = N_CLUSTER_PLACEMENTS,
                   seed: int = 0, which: str = "best") -> dict:
    """The mean density over a ligand-shaped cluster, in this map's empty space.

    The null for the magnitude test. That test raises no blocker by itself:
    `assess_instance` uses it to withhold one where the two tests disagree and
    to qualify the advice about atoms below the per-atom threshold.

    `cluster_null` scores a count of atoms above a threshold, which discards
    the magnitudes, and the threshold it counts against rises with the map's
    noise: measured over 34 entries it reaches 0.882 sigma in the noisiest
    quartile against 0.600 in the rest, and the fraction of ligands the wwPDB
    validation report scores above 0.7 that come back partly absent rises from
    0.23 to 0.42 while the archive's own score stays flat across the strata.

    The mean separates a weak but real ligand from empty space where the count
    cannot. Worked example, `1BVR A/THT1302`: mean +0.517 sigma against a
    maximum of +0.342 over 300 empty-space placements of its own shape, with
    only 2 of its 24 atoms above the threshold.

    Same shape, same origins, same rotations and the same seed as
    `cluster_null`, so the two nulls are directly comparable on one ligand.

    `which` selects the map. `best` is 2mFo-DFc and is the default. `diff` is
    mFo-DFc, the map to use for a site the model does not occupy: the 2mFo-DFc
    map contains the model's own contribution and so says nothing about
    whether an absent component should be there.
    """
    if which not in ("best", "diff"):
        raise ValueError(f"which must be 'best' or 'diff', not {which!r}")
    if which == "diff" and maps.diff is None:
        return {"n_atoms": len(positions), "usable": False,
                "why": "this map set carries no difference map, so a "
                       "question about an unoccupied site cannot be asked "
                       "of it"}
    import random
    import statistics
    n = len(positions)
    out = {"n_atoms": n, "placements_requested": placements}
    if n == 0 or not empty.usable:
        out.update({"usable": False,
                    "why": f"no empty positions available in this cell at "
                           f"{empty.clearance} A clearance"})
        return out
    cx = sum(p.x for p in positions) / n
    cy = sum(p.y for p in positions) / n
    cz = sum(p.z for p in positions) / n
    local = [gemmi.Vec3(p.x - cx, p.y - cy, p.z - cz) for p in positions]
    rng = random.Random(seed)
    means, tries = [], 0
    limit = placements * 80
    while len(means) < placements and tries < limit:
        tries += 1
        rot = _random_rotation(rng)
        o = empty.origins[rng.randrange(len(empty.origins))]
        pts, ok = [], True
        for v in local:
            w = rot.multiply(v)
            p = gemmi.Position(o.x + w.x, o.y + w.y, o.z + w.z)
            if not empty.is_empty(p):
                ok = False
                break
            pts.append(p)
        if not ok:
            continue
        idx = 0 if which == "best" else 1
        means.append(statistics.fmean(maps.at(p)[idx] for p in pts))
    out["placements"] = len(means)
    out["placements_tried"] = tries
    if len(means) < MIN_CLUSTER_PLACEMENTS:
        out.update({"usable": False,
                    "why": f"only {len(means)} of {placements} placements of "
                           f"this ligand's shape fitted in empty space in "
                           f"{tries} tries, which is too few to form a null"})
        return out
    ms = sorted(means)
    out.update({
        "usable": True,
        "map": which,
        "means_sorted": ms,
        "mean_of_means": round(statistics.fmean(ms), 4),
        "sd": round(statistics.stdev(ms), 4) if len(ms) > 1 else None,
        "max": round(ms[-1], 4),
        "q99": round(ms[min(len(ms) - 1, int(0.99 * (len(ms) - 1)))], 4),
    })
    return out


def distinguishable_from_solvent(observed_mean: float, null: dict | None,
                                 alpha: float = SOLVENT_ALPHA) -> dict:
    """Is the ligand's mean density higher than empty space puts there?

    One sided, same form as the count test: the p-value is the fraction of
    empty-space placements whose mean reaches the observed mean, with the
    (1 + count) / (1 + N) correction so it is never exactly zero.

    `consistent` True means the mean is indistinguishable from empty space,
    and False means the ligand as a whole is above it. `tests/test_ligands.py`
    asserts the orientation in both directions.
    """
    if not null or not null.get("usable"):
        return {"usable": False, "consistent": None,
                "why": (null or {}).get("why", "no magnitude null available")}
    ms = null["means_sorted"]
    ge = sum(1 for m in ms if m >= observed_mean)
    pv = (1 + ge) / (1 + len(ms))
    sd = null.get("sd") or 0.0
    return {
        "usable": True,
        "consistent": bool(pv > alpha),
        "p_value": round(pv, 5),
        "observed_mean": round(observed_mean, 4),
        "null_mean_of_means": null["mean_of_means"],
        "null_sd": null.get("sd"),
        "null_max": null["max"],
        "z_against_null": (round((observed_mean - null["mean_of_means"]) / sd, 2)
                           if sd else None),
        "alpha": alpha,
        "placements": len(ms),
        "method": (f"empirical null on the MEAN over {len(ms)} placements of "
                   f"this ligand's own shape in this map's empty space, "
                   f"threshold free"),
    }


def cluster_null(positions, threshold: float, maps: Maps, empty: EmptySpace,
                 placements: int = N_CLUSTER_PLACEMENTS, seed: int = 0) -> dict:
    """How many of n ligand-shaped points clear `threshold` in empty solvent.

    The ligand's own heavy-atom coordinates are taken as a rigid shape, which
    carries n and the real inter-atom spacing, and that shape is placed at
    random empty positions in random orientations. Every atom of every
    placement is checked for clearance, not the centroid alone, because a
    centroid test says nothing for a ligand longer than the clearance radius.

    Neither the position of the ligand in the model nor any verdict enters the
    null, so it is independent of both arms of the benchmark.
    """
    import random
    n = len(positions)
    out = {"n_atoms": n, "placements_requested": placements,
           "threshold_sigma": round(threshold, 3)}
    if n == 0 or not empty.usable:
        out.update({"usable": False,
                    "why": f"no empty positions available in this cell at "
                           f"{empty.clearance} A clearance"})
        return out
    cx = sum(p.x for p in positions) / n
    cy = sum(p.y for p in positions) / n
    cz = sum(p.z for p in positions) / n
    local = [gemmi.Vec3(p.x - cx, p.y - cy, p.z - cz) for p in positions]
    rng = random.Random(seed)
    counts, above_total, tries = [], 0, 0
    limit = placements * 80
    while len(counts) < placements and tries < limit:
        tries += 1
        rot = _random_rotation(rng)
        o = empty.origins[rng.randrange(len(empty.origins))]
        pts, ok = [], True
        for v in local:
            w = rot.multiply(v)
            p = gemmi.Position(o.x + w.x, o.y + w.y, o.z + w.z)
            if not empty.is_empty(p):
                ok = False
                break
            pts.append(p)
        if not ok:
            continue
        k = sum(1 for p in pts if maps.at(p)[0] >= threshold)
        counts.append(k)
        above_total += k
    out["placements"] = len(counts)
    out["placements_tried"] = tries
    if len(counts) < MIN_CLUSTER_PLACEMENTS:
        out.update({"usable": False,
                    "why": f"only {len(counts)} of {placements} placements of "
                           f"this ligand's shape fitted in empty space in "
                           f"{tries} tries, which is too few to form a null. "
                           f"The binomial is used instead and this is said in "
                           f"the record rather than hidden."})
        return out
    m = above_total / (len(counts) * n)
    mean = sum(counts) / len(counts)
    var = sum((k - mean) ** 2 for k in counts) / max(1, len(counts) - 1)
    binom_var = n * m * (1.0 - m)
    out.update({
        "usable": True,
        "counts_sorted": sorted(counts),
        "mean": round(mean, 4),
        "variance": round(var, 4),
        "per_point_exceedance": round(m, 5),
        "binomial_variance_at_same_mean": round(binom_var, 4),
        "dispersion": round(var / binom_var, 3) if binom_var > 0 else None,
        "max": max(counts),
    })
    return out


# ---------------------------------------------------------------------------
# calculated maps, on the observed map's own grid
# ---------------------------------------------------------------------------

def calculated_map(st, like: gemmi.FloatGrid, d_min: float) -> gemmi.FloatGrid:
    """Fc density for the whole model, sampled on `like`'s grid.

    The whole model, not the ligand alone. A ligand sits against its
    environment, and correlating a ligand-only calculated map against an
    observed map that contains the protein as well would score the protein's
    density as ligand error.

    No bulk solvent is modelled here, which depresses the correlation slightly
    and uniformly. The ligand and the baseline residues are measured through
    this same function, so the bias is common to both and cancels in the
    comparison. An absolute correlation from this function is not comparable
    with a wwPDB RSCC.
    """
    dc = gemmi.DensityCalculatorX()
    dc.d_min = d_min
    dc.rate = 1.5
    dc.set_grid_cell_and_spacegroup(st)
    dc.set_refmac_compatible_blur(st[0])
    dc.put_model_density_on_grid(st[0])
    # The calculated map is truncated to the same resolution as the observed
    # one. Sampling the real-space atomic density directly gives a
    # full-resolution map, sharper than any observed one, and comparing the
    # two then measures the resolution difference rather than the fit: on the
    # synthetic fixture that puts the median residue correlation at 0.67 where
    # the true value is above 0.99, and it depresses every ligand RSCC by a
    # similar amount. The round trip through reciprocal space with an explicit
    # dmin makes the two maps comparable.
    asu = gemmi.transform_map_to_f_phi(dc.grid).prepare_asu_data(
        dmin=d_min, unblur=dc.blur)
    return asu.transform_f_phi_to_map(
        exact_size=(like.nu, like.nv, like.nw))


def _mask_points(grid: gemmi.FloatGrid, positions: list, radius: float) -> list:
    """Indices of grid points within `radius` of any of `positions`.

    `set_points_around` is symmetry and periodicity aware, which matters: a
    ligand near a cell edge would otherwise lose half its mask.
    """
    mask = gemmi.Int8Grid()
    mask.setup_from_arg(grid) if hasattr(mask, "setup_from_arg") else None
    mask.spacegroup = grid.spacegroup
    mask.set_unit_cell(grid.unit_cell)
    mask.set_size(grid.nu, grid.nv, grid.nw)
    for p in positions:
        mask.set_points_around(p, radius=radius, value=1)
    mask.symmetrize_max()
    arr = mask.array
    import numpy as np
    return np.nonzero(arr.ravel())[0]


def correlation(obs: gemmi.FloatGrid, calc: gemmi.FloatGrid,
                positions: list, radius: float) -> dict:
    """Pearson correlation of observed against calculated over a local mask."""
    import numpy as np
    idx = _mask_points(obs, positions, radius)
    if len(idx) < 20:
        return {"rscc": None, "n_points": int(len(idx)),
                "why": "too few grid points in the mask to correlate"}
    o = obs.array.ravel()[idx].astype("float64")
    c = calc.array.ravel()[idx].astype("float64")
    if o.std() == 0 or c.std() == 0:
        return {"rscc": None, "n_points": int(len(idx)),
                "why": "no variation in one of the two maps"}
    r = float(np.corrcoef(o, c)[0, 1])
    return {"rscc": round(r, 4), "n_points": int(len(idx))}


# ---------------------------------------------------------------------------
# the baseline, from this structure's own residues
# ---------------------------------------------------------------------------

def residue_baseline(st, maps: Maps, calc: gemmi.FloatGrid,
                     radius: float = RSCC_DEFAULT,
                     sample: int = BASELINE_SAMPLE) -> dict:
    """Correlation distribution over this entry's polymer residues.

    Sampled evenly through the model rather than taking the first N, which would
    measure one chain or one terminus. With fewer than 20 polymer residues, or
    fewer than 20 correlations, there is no distribution: the record carries a
    `median` of None and the reason, and no percentile is reported against it.
    """
    from .inventory import is_water, _STANDARD
    residues = []
    for ch in st[0]:
        for res in ch:
            if is_water(res.name):
                continue
            if (res.name or "").strip().upper() in _STANDARD:
                residues.append(res)
    if len(residues) < 20:
        return {"n": len(residues), "values": [], "median": None,
                "why": "fewer than 20 polymer residues: no distribution"}
    step = max(1, len(residues) // sample)
    vals = []
    for res in residues[::step]:
        pos = [a.pos for a in res if a.element.name != "H"]
        if not pos:
            continue
        c = correlation(maps.best, calc, pos, radius)
        if c.get("rscc") is not None:
            vals.append(c["rscc"])
    vals.sort()
    if len(vals) < 20:
        return {"n": len(vals), "values": vals, "median": None,
                "why": "too few residues produced a correlation"}
    return {
        "n": len(vals),
        "median": round(vals[len(vals) // 2], 4),
        "decile_10": round(vals[int(0.10 * (len(vals) - 1))], 4),
        "decile_90": round(vals[int(0.90 * (len(vals) - 1))], 4),
        "values": vals,
        "radius_A": radius,
        "note": ("Computed through the same code path as the ligand value, so "
                 "the two are comparable with each other and not with a wwPDB "
                 "RSCC."),
    }


# A percentile against a baseline with no spread is arithmetic, not
# information: on a noiseless synthetic map every residue correlates at 1.0, so
# any ligand lands at the 0th percentile whatever its fit. Below this spread the
# percentile is withheld with a reason instead of being reported.
BASELINE_MIN_SPREAD = 0.02


def percentile_of(value: float | None, baseline: dict):
    """(percentile, why_not). One of the two is always None."""
    vals = baseline.get("values") or []
    if value is None or not vals:
        return None, "no baseline distribution"
    spread = vals[-1] - vals[0]
    if spread < BASELINE_MIN_SPREAD:
        return None, (f"this entry's residue correlations span only "
                      f"{spread:.3f}, so a percentile against them carries no "
                      f"information")
    below = sum(1 for v in vals if v < value)
    return round(100.0 * below / len(vals), 1), None


# ---------------------------------------------------------------------------
# per-ligand assessment
# ---------------------------------------------------------------------------

def assess_instance(inst, st, maps: Maps, calc: gemmi.FloatGrid,
                    baseline: dict | None = None,
                    solvent: dict | None = None,
                    empty: EmptySpace | None = None) -> dict:
    """What the density says about one ligand instance.

    The verdict comes from the per-atom density, which names atoms and is
    therefore actionable. The correlation is reported next to it, with no
    threshold applied.
    """
    atoms = []
    for a in inst.heavy:
        pos = gemmi.Position(a.x, a.y, a.z)
        b, d = maps.at(pos)
        atoms.append({"atom": a.name, "element": a.element,
                      "occ": round(a.occ, 2), "b_iso": round(a.b_iso, 1),
                      "map_2fofc_sigma": round(b, 2),
                      "map_fofc_sigma": round(d, 2) if d is not None else None})
    if not atoms:
        return {"ligand": inst.key, "verdict": "no_atoms",
                "recommendation": "nothing to assess"}

    positions = [gemmi.Position(a.x, a.y, a.z) for a in inst.heavy]
    rsccs = {}
    for r in RSCC_RADII:
        rsccs[f"{r}"] = correlation(maps.best, calc, positions, r)
    main = rsccs[f"{RSCC_DEFAULT}"].get("rscc")

    # The per-atom threshold comes from this map's own empty space when a
    # solvent baseline was supplied, and falls back to the residue-calibrated
    # constant when it was not. Which one applied is recorded in
    # `atom_threshold_source`, so verdicts compared across runs are known to
    # share a threshold definition or not.
    thr, p_solvent, thr_how = atom_threshold(solvent)
    absent = [a["atom"] for a in atoms if a["map_2fofc_sigma"] < thr]
    above = [a["atom"] for a in atoms if a["map_2fofc_sigma"] >= thr]
    refuted = [a["atom"] for a in atoms
               if a["map_fofc_sigma"] is not None
               and a["map_fofc_sigma"] <= NEGATIVE]
    worst = min(a["map_2fofc_sigma"] for a in atoms)
    best = max(a["map_2fofc_sigma"] for a in atoms)
    # The null is built from this map's empty space, for this ligand's shape.
    # When no EmptySpace was supplied the binomial is used, and which one ran
    # is recorded in `solvent_test["method"]`.
    null = (cluster_null(positions, thr, maps, empty)
            if empty is not None else None)
    solvent_test = consistent_with_solvent(len(atoms), len(above), p_solvent,
                                           null=null)

    # The magnitude statistic keeps what the count discards. It raises no
    # blocker, for the reason given below. It withholds one where it disagrees
    # with the count, and it qualifies the advice about atoms below the
    # per-atom threshold.
    import statistics as _stats
    observed_mean = _stats.fmean(a["map_2fofc_sigma"] for a in atoms)
    mnull = (magnitude_null(positions, maps, empty)
             if empty is not None else None)
    mag_test = distinguishable_from_solvent(observed_mean, mnull)
    clearly_present = bool(mag_test.get("usable")
                           and mag_test["consistent"] is False)

    # The order of the tests matters: `unsupported` is tested before
    # `refuted_by_difference_density`.
    #
    # A ligand with no positive density at all and negative difference density
    # on top is labelled `unsupported`, which this package reports as a
    # BLOCKER, and not `refuted_by_difference_density`, which it reports as a
    # WARNING. Negative difference density is the stronger statement (the map
    # contradicts the atom and is not merely silent about it), so the label of
    # weaker severity must not pre-empt the stronger one, and the solvent test
    # goes first. `refuted_by_difference_density` covers a ligand that does
    # have positive density and also has negative difference density, which is
    # the partial-occupancy or wrong-compound signature rather than an absent
    # ligand.
    #
    # The count test raises the blocker and the magnitude test does not.
    # Measured on 528 displaced ligands in 34 entries, deciding on the
    # magnitude instead lowers detection in every size band, worst 0.9661 to
    # 0.9153 at 21 to 30 heavy atoms. The magnitude statistic answers "is there
    # density here", not "is this ligand here", so a void containing any
    # density reads as occupied. The count test is the more specific of the
    # two, and this verdict needs specificity.
    #
    # The two measurements can disagree. The count test asks whether more
    # atoms clear the threshold than empty space would put there. The
    # magnitude test asks whether the ligand's mean density is above what
    # empty space gives. A ligand can fail the first and pass the second, and
    # the two statements then point opposite ways over the same map. A
    # disagreement is therefore its own verdict, `evidence_conflicting`, which
    # is reported as a WARNING rather than as a BLOCKER and carries both
    # numbers. The blocker is reserved for the case where nothing in the map
    # distinguishes the ligand from empty space by either measure.
    disagree = bool(solvent_test["consistent"]) and clearly_present
    blocker_fires = bool(solvent_test["consistent"]) and not disagree
    blocker_by = ("count above threshold, with the magnitude test agreeing "
                  "or unavailable")

    if disagree:
        verdict = "evidence_conflicting"
        action = (
            f"THE TWO DENSITY MEASUREMENTS DISAGREE about this ligand, so "
            f"neither verdict is available from this map. Counting atoms "
            f"above the per-atom threshold, {solvent_test.get('observed_above', 0)} of "
            f"{len(atoms)} clear {thr:.2f} sigma against "
            f"{solvent_test.get('expected_above')} expected from this map's "
            f"own solvent noise (p = {solvent_test.get('p_value')}), which "
            f"does not separate it from empty space. Taking its mean density "
            f"instead, {mag_test['observed_mean']} sigma against "
            f"{mag_test['null_mean_of_means']} from "
            f"{mag_test['placements']} placements of its own shape in this "
            f"map's empty space (p = {mag_test.get('p_value')}), which does. "
            f"The count test is the more specific of the two and the "
            f"magnitude test keeps what the count discards, and nothing here "
            f"adjudicates between them. Look at the ligand in the map, and "
            f"at its occupancy: a ligand at partial occupancy gives weak "
            f"density at every atom and is one way to produce exactly this "
            f"pair of results."
            # `refuted` is tested after this branch, so the negative
            # difference density on a ligand reaching here is added to its
            # message at this point. Negative difference density is the map
            # contradicting an atom, and it belongs in any message about this
            # ligand.
            + (f" The difference map ALSO contradicts "
               f"{len(refuted)} atom(s) ({', '.join(refuted[:5])}), which "
               f"neither test above uses: the data is not merely silent "
               f"about them." if refuted else ""))
    elif blocker_fires:
        verdict = "unsupported"
        n_above = solvent_test.get("observed_above", 0)
        exp = solvent_test.get("expected_above")
        action = (
            "This ligand is INDISTINGUISHABLE FROM EMPTY SOLVENT in this map. "
            + (f"Its mean 2mFo-DFc is {mag_test['observed_mean']} sigma, "
               f"against {mag_test['null_mean_of_means']} sigma from "
               f"{mag_test['placements']} placements of its own shape in this "
               f"map's empty space (highest {mag_test['null_max']}, "
               f"p = {mag_test['p_value']}). "
               if mag_test.get("usable") else "")
            + (f"{n_above} of {len(atoms)} atoms clear the threshold, against "
               f"{exp} expected from this map's own solvent noise alone "
               f"(p = {solvent_test['p_value']}). "
               if exp is not None else
               f"No atom of it reaches {thr:.2f} sigma. ")
            + "This map does not distinguish it from empty space, by "
              "either measure. That is a failure to distinguish and not a "
              "demonstration that nothing is there: a weak ligand at low "
              "occupancy can read this way, and so can a map that is poorly "
              "phased at this site. It should not be in a deposition unless "
              "something other than this map supports it, and if something "
              "does, say what in the deposition remarks."
            + (f" The difference map ALSO contradicts "
               f"{len(refuted)} atom(s) ({', '.join(refuted[:5])}), which is "
               f"the stronger statement: the data is not merely silent about "
               f"them." if refuted else ""))
    elif refuted:
        verdict = "refuted_by_difference_density"
        action = (f"Negative difference density on {', '.join(refuted[:6])}. The "
                  f"data is actively saying there should not be an atom there. "
                  f"Check the identity and the occupancy before anything else; "
                  f"a ligand refined at full occupancy into partial density "
                  f"produces exactly this.")
    elif absent:
        verdict = "atoms_absent"
        action = (f"{len(absent)} of {len(atoms)} atoms below {thr:.2f} sigma: "
                  f"{', '.join(absent[:8])}"
                  f"{'...' if len(absent) > 8 else ''}. Decide per atom "
                  f"whether the ligand is partially occupied, partially "
                  f"disordered, or the wrong compound. "
                  + PARTIAL_LIGAND_IDENTITY)
    elif worst >= ORDERED:
        verdict = "well_ordered"
        action = ("Every atom is in density. If the geometry is flagged, refine "
                  "against the map with proper restraints; do not idealise it "
                  "out of density.")
    else:
        verdict = "partially_ordered"
        action = ("Present but weak throughout. Refine occupancy and B "
                  "together with care: they are correlated. "
                  + FIT_STATISTIC_LIMITS)


    # The magnitude statistic also qualifies the advice.
    #
    # The per-atom threshold rises with the map's noise. Measured over 34
    # entries it reaches 0.882 sigma in the noisiest quartile against 0.600 in
    # the rest, and the fraction of ligands the wwPDB validation report scores
    # above 0.7 that come back `atoms_absent` rises from 0.23 to 0.42 while the
    # archive's own score stays flat. Those ligands are present, so advice to
    # consider whether the compound is wrong would describe the threshold
    # rather than the ligand.
    #
    # The verdict is unchanged and the message carries the magnitude evidence
    # beside it. Suppressing the verdict instead removes it entirely: measured,
    # `atoms_absent` goes from 154 of 543 to 0 of 543. This sits outside the
    # verdict ladder so that no branch can omit it.
    if absent and clearly_present:
        action += (
            f" CONTEXT: the ligand as a whole is clearly above this map's "
            f"empty space (mean {mag_test['observed_mean']} sigma against "
            f"{mag_test['null_mean_of_means']} from "
            f"{mag_test['placements']} placements of its own shape in empty "
            f"space, z = {mag_test.get('z_against_null')}, "
            f"p = {mag_test.get('p_value')}). This map's "
            f"per-atom threshold is {thr:.2f} sigma, and a noisy map pushes "
            f"that up: measured over 34 entries it reaches 0.88 sigma in the "
            f"noisiest quartile against 0.60 in the rest. Treat the atom list "
            f"as where to look, not as a count of missing atoms, and do not "
            f"change the compound on the strength of it.")

    env = _environment(st, inst)
    out = {
        "ligand": inst.key, "code": inst.code,
        "n_heavy_atoms": len(atoms),
        "verdict": verdict, "recommendation": action,
        "atoms": atoms,
        "absent_atoms": absent, "refuted_atoms": refuted,
        "min_2fofc_sigma": round(worst, 2), "max_2fofc_sigma": round(best, 2),
        "occupancies": inst.occupancies,
        "mean_b": inst.mean_b,
        "environment": env,
        "rscc": main,
        "rscc_by_radius": {k: v.get("rscc") for k, v in rsccs.items()},
        "rscc_radius_A": RSCC_DEFAULT,
        "atom_threshold_sigma": round(thr, 3),
        "atom_threshold_source": thr_how,
        "solvent_exceedance_p": p_solvent,
        "atoms_above_threshold": above,
        "solvent_test": solvent_test,
        "magnitude_test": mag_test,
        "mean_2fofc_sigma": round(observed_mean, 3),
        "blocker_decided_by": blocker_by,
        "magnitude_null": ({k: v for k, v in mnull.items()
                            if k != "means_sorted"}
                           if mnull is not None else None),
        "solvent_cluster_null": ({k: v for k, v in null.items()
                                  if k != "counts_sorted"}
                                 if null is not None else None),
        "limits": ("The correlation is local to this run and is not a wwPDB "
                   "RSCC: no bulk solvent is modelled. No threshold is applied "
                   "to it. The verdict comes from the per-atom density, "
                   "whose threshold is this map's own solvent distribution "
                   "where one could be measured. The 'unsupported' verdict is "
                   "a comparison against what solvent alone would give, not a "
                   "conjunction over every atom, because a conjunction becomes "
                   "geometrically harder to satisfy as the ligand grows. "
                   "Failing to separate a ligand from solvent is not a "
                   "demonstration that the ligand is absent, and the alpha "
                   "of that comparison is not a rate at which weak genuine "
                   "ligands are condemned: no such rate has been measured "
                   "here. Where the count and the magnitude measurements "
                   "point opposite ways the verdict is "
                   "'evidence_conflicting', which is a review finding and "
                   "not a blocker. AND THE MAP IS MODEL-PHASED: these "
                   "coefficients come from a refinement that included this "
                   "ligand, so density is pulled towards the atoms as "
                   "modelled. That bias runs in the ligand's favour, which "
                   "makes a verdict of 'unsupported' on such a map a "
                   "stronger statement than it would be on an omit map. It "
                   "does NOT make a measured rate of wrongly condemning a "
                   "real ligand a bound on what an omit or feature-enhanced "
                   "map would give: those maps change the phases and the "
                   "bulk-solvent mask, which moves the empirical null as "
                   "well as the ligand, and nothing here establishes that "
                   "the two move together or that the ordering of verdicts "
                   "survives. An error rate holds for the map type it was "
                   "measured on. Nothing here computes one for any other."),
    }
    if baseline and baseline.get("median") is not None:
        pct, why = percentile_of(main, baseline)
        out["rscc_percentile_vs_own_residues"] = pct
        if why:
            out["rscc_percentile_withheld"] = why
        out["rscc_baseline_median"] = baseline["median"]
        out["rscc_baseline_decile_10"] = baseline["decile_10"]
    return out


def _environment(st, inst, radius: float = 4.0) -> dict:
    """Mean B of what the ligand touches, as a local comparison for its own B.

    A ligand B factor compared with the whole-model mean says little: a ligand
    on a flexible loop should have a high B, and one buried in a core should not.
    The contacting residues are the comparison that carries information.
    """
    ns = symmetry.neighbor_search(st, radius + 1.0)
    bs, partners = [], set()
    for a in inst.heavy:
        p = gemmi.Position(a.x, a.y, a.z)
        for mark in ns.find_atoms(p, "\0", radius=radius):
            cra = mark.to_cra(st[0])
            if cra.residue.seqid.num == inst.seqid and cra.chain.name == inst.chain:
                continue
            if cra.atom.element.name == "H":
                continue
            if pbc_distance(st, p, mark, cra) > radius:
                continue
            bs.append(cra.atom.b_iso)
            partners.add(f"{cra.chain.name}/{cra.residue.name}"
                         f"{cra.residue.seqid.num}")
    if not bs:
        return {"n_contact_atoms": 0, "mean_b_of_contacts": None,
                "b_ratio": None, "partners": [],
                "note": "nothing within 4 A: this ligand touches nothing in "
                        "the model, which is itself worth explaining."}
    mb = sum(bs) / len(bs)
    return {"n_contact_atoms": len(bs), "mean_b_of_contacts": round(mb, 1),
            "b_ratio": round(inst.mean_b / mb, 2) if mb else None,
            "partners": sorted(partners)[:12]}


# ---------------------------------------------------------------------------
# unmodelled density: located and measured here, never fitted
# ---------------------------------------------------------------------------

def _blob_capacity(volume_A3: float) -> dict:
    """What a blob of this volume could hold, as a heavy-atom count.

    A volume in cubic Angstrom has to be converted before it means anything
    to a reader. This states the conversion, and it is one-directional for the
    reason `room_for` gives: a blob too small is below the capacity bar,
    and a blob large enough supports nothing, because disordered solvent and
    cryoprotectant look the same as a ligand.
    """
    cap = int(volume_A3 // VOLUME_PER_HEAVY_ATOM_A3)
    return {
        "heavy_atoms_it_could_hold": cap,
        "per_heavy_atom_A3": VOLUME_PER_HEAVY_ATOM_A3,
        "note": ("An upper bound at this contour. A compound needing more "
                 "heavy atoms than this does not fit; one needing fewer is "
                 "not thereby supported."),
    }


def unmodelled_blobs(st, maps: Maps, levels=BLOB_SIGMA_LEVELS,
                     min_volume: float = BLOB_MIN_VOLUME_A3,
                     max_report: int = 25, ligands: list | None = None) -> dict:
    """Positive difference-density blobs not explained by the current model.

    Reported at several contour levels, because a blob's volume is a function
    of the contour level and a single volume does not support a packing
    argument.

    Each blob carries the nearest modelled residue, which makes it actionable:
    a blob 3 Angstrom from a lysine is probably a missing side-chain rotamer or
    an ion, not a drug.
    """
    if maps.diff is None:
        return {"available": False,
                "why": ("no difference-map coefficients in this MTZ "
                        "(DELFWT/PHDELWT or FOFCWT/PHFOFCWT). Unmodelled "
                        "density cannot be found without them.")}
    sigma = float(maps.diff.array.std()) or 1.0
    mean = float(maps.diff.array.mean())
    ns = symmetry.neighbor_search(st, 6.0)
    lig_centres = [(i.key, gemmi.Position(*i.centroid)) for i in (ligands or [])]
    out = {"available": True, "sigma_of_difference_map": round(sigma, 4),
           "levels": {}}
    for lv in levels:
        cutoff = mean + lv * sigma
        blobs = gemmi.find_blobs_by_flood_fill(
            maps.diff, cutoff=cutoff, min_volume=min_volume,
            min_score=0.0, min_peak=cutoff)
        rows = []
        for b in blobs[:max_report]:
            near, near_d, near_sym = _nearest_residue(st, ns, b.peak_pos)
            rows.append({
                "peak_sigma": round((b.peak_value - mean) / sigma, 2),
                "volume_A3": round(b.volume, 1),
                "capacity": _blob_capacity(b.volume),
                "score": round(b.score, 1),
                "centroid": [round(b.centroid.x, 2), round(b.centroid.y, 2),
                             round(b.centroid.z, 2)],
                "peak_position": [round(b.peak_pos.x, 2), round(b.peak_pos.y, 2),
                                  round(b.peak_pos.z, 2)],
                "nearest_modelled": near,
                "nearest_modelled_A": round(near_d, 2) if near_d is not None else None,
                "nearest_modelled_symmetry": near_sym,
            })
            if lig_centres:
                best_key, best_d = None, None
                for key, c in lig_centres:
                    d = min_symmetry_distance(st.cell, b.centroid, c)
                    if best_d is None or d < best_d:
                        best_key, best_d = key, d
                rows[-1]["nearest_modelled_ligand"] = best_key
                rows[-1]["nearest_modelled_ligand_A"] = round(best_d, 2)
                rows[-1]["at_a_modelled_ligand"] = bool(best_d <= 2.0)
        out["levels"][f"{lv}sigma"] = {
            "n_blobs": len(blobs), "reported": len(rows), "blobs": rows}
    out["caveat"] = (
        "A positive difference blob is unexplained density. It is not a "
        "ligand, an ion or a water until something other than its existence "
        "says so: the crystallisation conditions, the soak, the anomalous "
        "signal, or the chemistry. Blob volume depends on the contour level, "
        "which is why three are reported. Nothing is placed by this function. "
        "Positions are in the unit cell's frame: a blob belonging to a site in "
        "the asymmetric unit is frequently a symmetry copy of it, which is why "
        "the nearest modelled atom carries its symmetry code and the distance "
        "to a modelled ligand is computed over every symmetry image.")
    return out


def _nearest_residue(st, ns, pos: gemmi.Position, radius: float = 6.0):
    """Nearest modelled atom to a point, counting symmetry images.

    The symmetry code is reported alongside the name, because "4 Angstrom from
    a lysine" and "4 Angstrom from a lysine in the next molecule" lead to
    different actions, and a blob at a crystal contact is read differently
    from one in a pocket.
    """
    best, best_d, best_sym = None, None, ""
    for mark in ns.find_atoms(pos, "\0", radius=radius):
        cra = mark.to_cra(st[0])
        img = st.cell.find_nearest_pbc_image(pos, cra.atom.pos, mark.image_idx)
        d = img.dist()
        if best_d is None or d < best_d:
            best_d = d
            best = (f"{cra.chain.name}/{cra.residue.name}"
                    f"{cra.residue.seqid.num}/{cra.atom.name}")
            best_sym = "" if img.same_asu() else img.symmetry_code(True)
    return best, best_d, best_sym


def room_for(blob_volume_A3: float, n_heavy_atoms: int) -> dict:
    """Can a blob of this volume hold a compound with this many heavy atoms.

    One-directional by construction. A blob much smaller than the compound
    is reported as below the capacity bar. A blob large enough does not
    support the compound: unmodelled density of the right size is the
    normal appearance of disordered solvent, a cryo agent, a buffer
    component and a crystallisation additive, all of which are more common
    than the compound of interest.

    The bar is a rule of thumb and has not been calibrated against omitted
    ligands, so a blob below it is not reported as refuting the compound.
    """
    need = n_heavy_atoms * VOLUME_PER_HEAVY_ATOM_A3
    ratio = blob_volume_A3 / need if need else None
    return {
        "blob_volume_A3": round(blob_volume_A3, 1),
        "volume_needed_A3": round(need, 1),
        "ratio": round(ratio, 2) if ratio is not None else None,
        "per_heavy_atom_A3": VOLUME_PER_HEAVY_ATOM_A3,
        "below_capacity_bar": bool(ratio is not None and ratio < 0.35),
        "calibrated": False,
        "note": ("A ratio below about 0.35 means the blob at this contour "
                 "holds less than a third of the volume the compound needs. "
                 "The bar has not been calibrated against omitted ligands, "
                 "so this is not a refutation. A ratio at or above 1 is not "
                 "evidence that the compound is present; disordered solvent and "
                 "cryoprotectant look the same. The volume per heavy atom is a "
                 "rule of thumb for organic matter, not a measurement of this "
                 "crystal."),
    }
