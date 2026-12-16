# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Place ordered waters into unmodelled difference density, or refuse to.

`waters.py` triages the waters a model already has and places none. This
module finds the positive mFo-DFc lobes that lie away from every modelled
atom and at hydrogen-bond distance from a nitrogen or an oxygen, which is
where an unmodelled solvent shell shows, and writes a water at each lobe
that passes every test below.

R-free is not the acceptance condition. Adding a water adds parameters,
which lowers R-work, and R-free can then move in either direction whether
or not the water is real (see `waters.py`), so neither direction shows that
it is.
The evidence used is the peak height in the difference map, the hydrogen-bond
geometry at the site, the absence of a close contact, and the 2mFo-DFc value
where the atom would go.

Not every lobe is a water. A lobe 1.80 Angstrom from a phenylalanine CG is
density that side chain should occupy in another conformation, and a lobe
1.65 Angstrom from an asparagine OD1 is at bonding distance, not
hydrogen-bonding distance. A water placed at such a site does not clash, so a
validation report does not flag it and the modelling error it covers stays
hidden. The classes are therefore separated before anything is placed, every
refusal names the residue whose atom should be there, and the refused set is
reported.

Scope:

  * A water is not distinguished from an ion. Density cannot separate species
    that differ by one or two electrons, such as sodium, magnesium and a
    water (see `checks.metadata.ion_provenance`). A site whose coordination
    shell looks metallic is refused, and every atom placed is labelled HOH by
    assumption. The assumption is a field of the record.
  * A placed water is not established as real. The site satisfies the
    published bars a water-picking program applies and nothing in the model
    contradicts it. The refinement that follows and the validation report
    after it judge the result.
  * Nothing is refined. Each water is placed at the peak of its lobe with a
    starting B and an occupancy of 1, as a water picker leaves it.
  * Under `UNDER_WATERED_RULE`, the rule the decision loop places under and
    only for a model under-watered for its resolution (`under_watered`),
    the peak is the maximum of the tricubic interpolation of the map rather
    than a grid point, the partner and floor bars are stricter, a site the
    run emptied is not refilled, and a water is kept only where it keeps
    its density in the map recomputed from the model carrying it.

The bars are published ones where published ones exist, and `bars()` gives
the source of each. The defaults of `mmtbx.solvent.ordered_solvent`, which
ships inside the CCP4 suite, supply the difference-map cutoff, the 2mFo-DFc
floor, the maximum distance to a partner, the B-factor window, the starting
occupancy and the resolution limit. Coot's `findwaters` and CCP4's `watpeak`
are recorded beside them for comparison. Three bars are this package's own
and are labelled so: the floor on the distance to any modelled atom, the
metal-coordination band, and the lobe radius.

The lobes come from `orchestrate.state`. The orchestration state's
`maps.matches_model` key compares the cell and space group and does not
establish that the map was computed from the coordinates under assessment, so
`map_currency` does not consult it. `map_currency` compares the coordinates
the map was computed from against the coordinates under assessment, atom by
atom, and a placement whose map currency is not established is refused unless
the caller declares otherwise.
"""
from __future__ import annotations

import json
import math
import pathlib
import re

import gemmi

from ..diagnose import density as _density
from ..diagnose.density import MAINCHAIN, SIDECHAIN_ORDER
from ..ligand.edit import AtomSiteEditor
from . import contacts as _contacts
from ..orchestrate import state as _state
from ..safety import ReadOnlyGuard, UnsafeDestination, safe_destination
from ..validate import molprobity


class PlacementError(RuntimeError):
    """The operation refused. Nothing was written."""


class MapNotCurrent(PlacementError):
    """The map was not shown to have been computed from this model. The
    run's evidence cannot serve, so the scope is RUN_EVIDENCE."""
    scope = "RUN_EVIDENCE"


class ResolutionBeyondTheLimit(PlacementError):
    """The data do not reach the resolution at which ordered water is
    placed. That holds for every site of the model, so the scope is
    ROUTE."""
    scope = "ROUTE"


class NextMapUnavailable(PlacementError):
    """Under the under-watered rule, the map that checks each placed water
    could not be computed from the model carrying them. The check is part
    of the rule, so nothing is written. It is a property of the model and
    the run's data, not of one site, so the scope is ROUTE."""
    scope = "ROUTE"


class NothingToPlace(PlacementError):
    """No lobe survived classification, so no model was written.

    Its own type, because an empty result returned as a record reads as a
    completed operation. Nothing was placed and that is a measurement, not a
    failure: the record travels on the exception.
    """

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


# --------------------------------------------------------------- the classes
#
# Every class is a module-level `CLASS_*` constant listed in `CLASSES`.
# `tests/test_place_waters.py` parses this file for the `CLASS_*` names,
# requires `CLASSES` to list exactly those, and requires each to be produced
# by a demonstration in that suite, so a class added without one fails there.

#: A donor or acceptor at hydrogen-bonding distance, nothing closer than the
#: floor, a peak above the cutoff, 2mFo-DFc support at the site, and a lobe
#: the size of one atom. The only class that is placed.
CLASS_WATER_CANDIDATE = "water_candidate"

#: Within the floor of a side-chain atom, or at bonding distance from a
#: residue whose side chain is incompletely modelled. This is density an atom
#: of the protein should occupy. Refused, and the residue is named.
CLASS_SIDE_CHAIN_DENSITY = "side_chain_density"

#: Within the floor of any other modelled atom: a main-chain atom, a ligand,
#: an existing water, or a symmetry mate's atom. Refused, and the atom is
#: named. Bonding distance to a backbone carbonyl is not a water site either.
CLASS_TOO_CLOSE_TO_MODEL = "too_close_to_model"

#: A coordination shell that looks metallic and a nearest contact the floor
#: lets through: several polar atoms, from more than one residue, inside the
#: shell, with the nearest in the metal-oxygen band. Refused, because the
#: species cannot be assigned from density and placing a water asserts one.
#: A tightly coordinated metal (Mg-O 2.07, Zn-O 2.0) sits below
#: `MIN_ANY_ATOM_A` and is refused by the floor as `too_close_to_model`.
#: Those records carry `ion_like_shell`, so the mechanism is named there too.
CLASS_ION_SUSPECT = "ion_suspect"

#: No nitrogen, oxygen or sulphur within hydrogen-bonding range. An ordered
#: water is ordered because it is hydrogen bonded. Refused.
CLASS_UNSUPPORTED = "unsupported"

#: A van der Waals overlap with an atom this water does not hydrogen bond to,
#: deeper than MolProbity's clash convention. A water can clear the floor on
#: the distance to any atom and still collide: an oxygen 2.5 Angstrom from a
#: carbon is 0.7 Angstrom inside their radii, which is a clash, and the floor
#: does not test it because it is not a hydrogen-bonding distance. Refused,
#: with the overlap and the partner named, so that a site the MolProbity gate
#: would count as a clash is declined before the write.
CLASS_STERIC_CLASH = "steric_clash"

#: The lobe's own density reaches further from its peak than one atom's does,
#: so the feature is more than one atom: an unmodelled ligand, a displaced
#: fragment, or several sites merged. A water at its peak would explain part
#: of it and leave the rest. Refused.
CLASS_TOO_LARGE = "too_large"

#: Every hydrogen-bond partner this lobe has sits at a residue number in the
#: caller's `disputed` window, where the residue identity is unsettled. A
#: water justified only by such a residue has no established partner.
#: Refused.
CLASS_DISPUTED_PARTNER = "disputed_partner"

#: The 2mFo-DFc value where the atom would go is below the floor a water
#: picker requires, or no 2mFo-DFc map was readable there at all. Refused.
CLASS_WEAK_2FOFC = "weak_2fofc"

#: Below the difference-map cutoff. Reachable because the cutoff is a
#: parameter: a caller searching at a lower sigma than it accepts gets these
#: back classified rather than omitted.
CLASS_BELOW_CUTOFF = "below_cutoff"

CLASSES = (
    CLASS_WATER_CANDIDATE,
    CLASS_SIDE_CHAIN_DENSITY,
    CLASS_TOO_CLOSE_TO_MODEL,
    CLASS_ION_SUSPECT,
    CLASS_UNSUPPORTED,
    CLASS_STERIC_CLASH,
    CLASS_TOO_LARGE,
    CLASS_DISPUTED_PARTNER,
    CLASS_WEAK_2FOFC,
    CLASS_BELOW_CUTOFF,
)

#: The one class that may be written.
PLACEABLE = (CLASS_WATER_CANDIDATE,)


# ------------------------------------------------------------------ the bars
#
# Each entry in `bars()`: the value, where it came from, and what it is for. A
# bar with no published source says "THIS PROJECT'S, not published".

#: The phenix water picker as shipped inside the CCP4 suite. Its defaults are
#: read from its source.
_PHENIX = ("mmtbx.solvent.ordered_solvent default, read from "
           "/opt/xtal/ccp4-9/lib/python3.9/site-packages/mmtbx/solvent/"
           "ordered_solvent.py")
_PHENIX_PEAKS = ("mmtbx.find_peaks default, read from "
                 "/opt/xtal/ccp4-9/lib/python3.9/site-packages/mmtbx/"
                 "find_peaks.py")

#: mFo-DFc peak height, in sigma of that map, for a site to be a candidate.
PEAK_SIGMA_MIN = 3.0

#: 2mFo-DFc value at the site, in sigma. phenix calls a site below this a poor
#: map value and rejects it.
MAP_2FOFC_MIN = 1.0

#: The longest distance from the lobe to the polar atom that justifies it.
H_BOND_MAX_A = 3.2

#: The shortest distance permitted to any modelled atom. This package's own
#: value. phenix's published floor is 1.8 Angstrom to any atom, and its later
#: refinement and filtering cycles remove what that admits. This operation
#: writes once and has no such cycle. 1.8 Angstrom is a covalent bond length,
#: so a lobe there, for example 1.80 Angstrom from a phenylalanine CG, is a
#: missing or misplaced atom of the model and not a water. 2.2 is the short
#: edge of the observed hydrogen-bond distribution, so a real water is not
#: excluded by it.
MIN_ANY_ATOM_A = 2.2

#: The band in which a contact looks like metal coordination rather than a
#: hydrogen bond, with the shell a coordination sphere fills. This package's
#: own values, from the ordinary metal-oxygen distances (Mg-O 2.07, Zn-O 2.0,
#: Cd-O 2.2 to 2.4, Na-O 2.38, Ca-O 2.40). A refusal criterion and never an
#: identification: see the module docstring.
ION_BAND_A = (1.8, 2.4)
ION_SHELL_A = 2.6
ION_SHELL_MIN_PARTNERS = 3
#: and from more than one residue, because two atoms of one arginine at 2.0
#: and 2.5 Angstrom are a misplaced guanidinium and not a coordination sphere.
ION_SHELL_MIN_RESIDUES = 2

#: How far from the lobe peak its own density may extend. This package's own
#: value, set by measurement: a feature reaching further than one atom's
#: density is more than one atom.
#:
#: The rule: the bar must not refuse a lobe known to be a water, so it is the
#: smallest round value at or above the largest radius observed over the
#: calibration set. The rule was fixed before the value was measured.
#:
#: The calibration: waters were deleted one at a time from a refined
#: structure, the map recomputed from the depleted model, and the radius of
#: the lobe left at each site measured. n = 12, min 1.00, median 1.51, max
#: 1.99 Angstrom. The set is every site where a lobe was found and not only
#: the sites that were accepted, so the lobes this bar refuses are part of
#: the sample that sets it.
#:
#: Limits: n = 12 in one structure, so a larger sample may
#: carry a known water above this value, and the bar is applied to
#: structures other than the one it was calibrated on. At 1.8, the value
#: reasoned from one atom's density alone, 3 of those 12 known waters are
#: refused.
#:
#: A loose value is tolerable here because its effect shows downstream. A
#: water placed at the peak of a two-atom feature explains part of it and
#: leaves the rest, which the next validation report shows as residual
#: difference density. A water placed in side-chain density does not clash
#: and nothing downstream shows it, which is what `MIN_ANY_ATOM_A` guards,
#: and that test runs first.
LOBE_RADIUS_MAX_A = 2.0

#: Starting values for a placed water: phenix's initial occupancy, and its
#: filter window on B used here to clamp the starting B.
START_OCCUPANCY = 1.0
B_ISO_MIN = 1.0
B_ISO_MAX = 80.0

#: Water is not picked at a resolution lower than this.
LOW_RESOLUTION_LIMIT_A = 2.8

#: Elements whose close approach to a water oxygen is coordination rather
#: than a collision. The steric test does not exempt them, so a water in a
#: metal's first shell is refused. The list lets the refusal say that the
#: contact may be a coordinate bond: a water at a normal metal-oxygen
#: coordination distance sits well inside the van der Waals sum.
METAL_ELEMENTS = ("NA", "MG", "K", "CA", "MN", "FE", "CO", "NI", "CU", "ZN",
                  "CD", "HG", "PT", "AU", "AG", "SR", "BA", "LI", "RB", "CS",
                  "AL", "PB", "TL", "GD", "SM", "YB", "EU", "W", "MO", "V",
                  "CR")

#: Elements that can donate or accept a hydrogen bond to a water oxygen.
#: Sulphur is included. An S...O hydrogen bond is longer than an O...O one, so
#: holding sulphur to the same `H_BOND_MAX_A` rejects some real sulphur
#: partners and admits none it should not. No longer bound is applied to
#: sulphur, because this package holds no sourced value for one.
POLAR_ELEMENTS = ("N", "O", "S")

#: Residue numbers whose identity is treated as unsettled. A water whose
#: hydrogen-bond partners all sit at such residues is refused, because a
#: partner of unsettled identity does not justify it. Which residues are
#: unsettled is a fact about one structure, for example where two models
#: of the same protein assign different residue types to one number, so
#: the default is empty and a caller that knows of such residues passes
#: them as `disputed` to `classify`, `assess` or `place`.
DISPUTED_RESIDUES: tuple = ()

#: The component, atom name and element written for a placed water.
WATER_COMP = "HOH"
WATER_ATOM = "O"
WATER_ELEMENT = "O"
WATER_NAMES = ("HOH", "DOD", "WAT")

#: What a placed atom is, held as a constant of the operation. `place` writes
#: this and never copies it from the assessment it is handed, so a caller
#: supplying its own assessment cannot replace the statement that the species
#: is assumed.
SPECIES_ASSUMPTION = (
    "EVERY CANDIDATE IS LABELLED HOH BY ASSUMPTION. Density cannot "
    "distinguish species that differ by one or two electrons, which is this "
    "package's own position in checks.metadata.ion_provenance: sodium, "
    "magnesium and a water refine alike. Sites whose coordination looks "
    "metallic are refused rather than assigned, which narrows the assumption "
    "and does not remove it. Anomalous data, or the crystallisation record, "
    "is what settles a species, and neither is read here.")


#: The resolution is compared at the precision a model's header states it
#: to. A map's own high-resolution limit carries the reflections' last
#: digits (2.80003 A for data stated as 2.8 A), and compared unrounded the
#: policy, which reads the header, and this operation, which reads the map,
#: disagreed at the boundary.
RESOLUTION_DECIMALS = 2


def beyond_the_resolution_limit(resolution_A) -> bool:
    """Whether data at `resolution_A` fall short of
    `LOW_RESOLUTION_LIMIT_A`, compared at `RESOLUTION_DECIMALS`. The policy
    and the operation both decide through this function."""
    return (round(float(resolution_A), RESOLUTION_DECIMALS)
            > LOW_RESOLUTION_LIMIT_A)


# ------------------------------------------- under-watered models

#: Upper edges, in Angstrom of header resolution, of the bins the
#: under-watered criterion is read in. Nothing beyond the picker's own
#: `LOW_RESOLUTION_LIMIT_A` is binned, so a model there is never placed into.
UNDER_WATERED_BIN_EDGES_A = (1.5, 1.8, 2.1, 2.4, 2.8)

#: The median waters per polymer residue in each bin, over the 300
#: development inputs (n 40, 55, 69, 48 and 36; 52 inputs lie beyond
#: 2.8 Angstrom). Counts are `orchestrate.state.what_is_modelled`'s, the
#: resolution `orchestrate.state.header_fit`'s, so the criterion is read
#: with the functions a run measures with.
UNDER_WATERED_BIN_MEDIANS = (0.9803, 0.666, 0.4593, 0.2699, 0.0813)

#: A model is under-watered when its waters per polymer residue fall below
#: this fraction of its bin's median: far below the typical value, not
#: merely in the lower part of the distribution. Over the development
#: inputs it flags 20 of 248 binned models, ten of them carrying no water.
UNDER_WATERED_FRACTION = 0.25

#: The rule a caller names to place under the strict bars below, which is
#: how the decision loop places waters into a model that is under-watered
#: for its resolution. A well-watered model is never placed into by the
#: loop (`orchestrate.policy` S15).
UNDER_WATERED_RULE = "under_watered_model"

#: Under the rule, no modelled atom closer than this, and at least one
#: nitrogen, oxygen or sulphur no further than `STRICT_H_BOND_MAX_A`: a
#: hydrogen-bond partner at 2.5 to 3.3 Angstrom.
STRICT_MIN_ANY_ATOM_A = 2.5
STRICT_H_BOND_MAX_A = 3.3

#: Under the rule, a site within this distance of a water an earlier cycle
#: of the run removed from a site found empty is not placed into, so the
#: loop does not refill a site it has just emptied.
REMOVED_SITE_CLEARANCE_A = 2.2

#: Under the rule, how many maps are recomputed from the model carrying the
#: placed waters before the set is accepted. Each round removes the waters
#: that lost their density; a set that still loses some after this many
#: maps is not written.
NEXT_MAP_ROUNDS_MAX = 4

#: In the map recomputed from the model carrying it, a placed water keeps
#: its density when 2mFo-DFc at it is at least `MAP_2FOFC_MIN` and mFo-DFc
#: at it is above minus this (the package's own bar for a water in
#: refuting density, `refine.waters`).
NEXT_MAP_REFUTING_SIGMA = 3.0


def under_watered(n_waters, n_polymer_residues, resolution_A) -> dict:
    """Whether a model is clearly under-watered for its resolution.

    Returns `under_watered` True or False, or None with the reason where it
    cannot be read (no resolution, no polymer residue, or data beyond
    `LOW_RESOLUTION_LIMIT_A`, where no water is placed whatever the count).
    The bin, its median and the threshold are carried, so the verdict can be
    checked by hand.
    """
    rec = {"waters": n_waters, "polymer_residues": n_polymer_residues,
           "resolution_A": resolution_A,
           "fraction_of_bin_median": UNDER_WATERED_FRACTION,
           "derived_from": ("waters per polymer residue in the 300 "
                            "development inputs, by resolution bin")}
    if not isinstance(resolution_A, (int, float)) or resolution_A <= 0:
        return {**rec, "under_watered": None,
                "why": "the model states no resolution"}
    if beyond_the_resolution_limit(resolution_A):
        return {**rec, "under_watered": None,
                "why": (f"the data reach {resolution_A} A, short of the "
                        f"{LOW_RESOLUTION_LIMIT_A} A limit below which a "
                        f"water picker places ordered water")}
    if not isinstance(n_polymer_residues, int) or n_polymer_residues <= 0 \
            or not isinstance(n_waters, int) or n_waters < 0:
        return {**rec, "under_watered": None,
                "why": "the waters or the polymer residues were not counted"}
    r = round(float(resolution_A), RESOLUTION_DECIMALS)
    i = next(k for k, e in enumerate(UNDER_WATERED_BIN_EDGES_A) if r <= e)
    med = UNDER_WATERED_BIN_MEDIANS[i]
    wpr = n_waters / n_polymer_residues
    th = UNDER_WATERED_FRACTION * med
    lo = UNDER_WATERED_BIN_EDGES_A[i - 1] if i else 0.0
    return {**rec, "waters_per_residue": round(wpr, 4),
            "bin_A": [lo, UNDER_WATERED_BIN_EDGES_A[i]],
            "bin_median": med, "threshold": round(th, 4),
            "under_watered": wpr < th,
            "why": (f"{n_waters} water(s) over {n_polymer_residues} polymer "
                    f"residue(s) is {wpr:.4f} per residue, "
                    + ("below" if wpr < th else "at or above")
                    + f" {th:.4f}, {UNDER_WATERED_FRACTION} of the median "
                      f"{med} of the development inputs at {lo} to "
                      f"{UNDER_WATERED_BIN_EDGES_A[i]} A")}


def interpolated_peak(grid, pos) -> tuple:
    """The density's maximum near the grid point nearest `pos`, interpolated.

    A lobe's highest grid point sits up to half a grid step from the
    density's maximum on each axis. Along each grid axis a parabola is fitted
    through the logarithms of the three values centred on that point, which
    is exact for a Gaussian peak; where a value is not positive the parabola
    is fitted through the values themselves, and where neither is concave the
    axis keeps the grid point. Each offset is held to one grid step. The
    position returned is in the periodic image of `pos`. Returns
    `(position, value, shift_A)`, the value the tricubic interpolation of the
    grid at that position.
    """
    gp = grid.get_nearest_point(pos)
    u, v, w = gp.u, gp.v, gp.w
    f0 = grid.get_value(u, v, w)
    off = []
    for axis in range(3):
        lo, hi = [u, v, w], [u, v, w]
        lo[axis] -= 1
        hi[axis] += 1
        fm, fp = grid.get_value(*lo), grid.get_value(*hi)
        d = 0.0
        # The logarithms only where all three values are positive; the
        # values themselves always.
        fits = ([(math.log(fm), math.log(f0), math.log(fp))]
                if min(fm, f0, fp) > 0 else []) + [(fm, f0, fp)]
        for a, b, c in fits:
            den = a - 2.0 * b + c
            if den < 0:
                d = max(-1.0, min(1.0, 0.5 * (a - c) / den))
                break
        off.append(d)
    base = st_cell_image(grid, grid.point_to_position(gp), pos)
    delta = grid.unit_cell.orthogonalize(gemmi.Fractional(
        off[0] / grid.nu, off[1] / grid.nv, off[2] / grid.nw))
    q = gemmi.Position(base.x + delta.x, base.y + delta.y, base.z + delta.z)
    return q, float(grid.tricubic_interpolation(q)), float(q.dist(pos))


def st_cell_image(grid, p, near):
    """`p` moved to the periodic image nearest `near`."""
    return grid.unit_cell.find_nearest_pbc_position(near, p, 0)


def rule_record(rule: str | None, avoid_sites: list | None = None) -> dict:
    """What a placement rule changes, for the record."""
    if rule != UNDER_WATERED_RULE:
        return {"name": None,
                "what_it_is": ("the published bars of `bars()`, each water "
                               "at its lobe's highest grid point")}
    return {
        "name": UNDER_WATERED_RULE,
        "what_it_is": (
            "the bars a decision loop places under, for a model that is "
            "under-watered for its resolution: mFo-DFc at least "
            f"{PEAK_SIGMA_MIN} sigma with 2mFo-DFc at least "
            f"{MAP_2FOFC_MIN} sigma at the site; a nitrogen, oxygen or "
            f"sulphur partner at {STRICT_MIN_ANY_ATOM_A} to "
            f"{STRICT_H_BOND_MAX_A} A and no modelled atom closer than "
            f"{STRICT_MIN_ANY_ATOM_A} A; each water at the maximum of the "
            f"tricubic interpolation of the mFo-DFc map; no new clash (the "
            f"clash stage); no site within {REMOVED_SITE_CLEARANCE_A} A of "
            f"a water this run removed from an empty site; and each placed "
            f"water must keep 2mFo-DFc at least {MAP_2FOFC_MIN} sigma and "
            f"mFo-DFc above -{NEXT_MAP_REFUTING_SIGMA} sigma in the map "
            f"recomputed from the model carrying it, up to "
            f"{NEXT_MAP_ROUNDS_MAX} maps. R-free against the run's input "
            f"then decides the cycle in the loop's judge"),
        "strict_min_any_atom_A": STRICT_MIN_ANY_ATOM_A,
        "strict_h_bond_max_A": STRICT_H_BOND_MAX_A,
        "removed_site_clearance_A": REMOVED_SITE_CLEARANCE_A,
        "sites_avoided": len(avoid_sites or []),
        "next_map_rounds_max": NEXT_MAP_ROUNDS_MAX,
        "next_map_refuting_sigma": NEXT_MAP_REFUTING_SIGMA,
    }


def bars(disputed: tuple = DISPUTED_RESIDUES) -> dict:
    """Every threshold with its provenance, for the record.

    Built from the constants above rather than retyped, so a bar changed in
    one place cannot be reported as the other.
    """
    return {
        "peak_sigma_min": {
            "value": PEAK_SIGMA_MIN, "unit": "sigma of mFo-DFc",
            "source": _PHENIX + " (primary_map_cutoff = 3.)",
            "comparison": ("Coot findwaters, /opt/xtal/ccp4-9/bin/findwaters, "
                           "uses 2.0 by default and is therefore more "
                           "permissive; the stricter published bar is taken")},
        "map_2fofc_min": {
            "value": MAP_2FOFC_MIN, "unit": "sigma of 2mFo-DFc",
            "source": _PHENIX + " (secondary_map_and_map_cc_filter."
                                "poor_map_value_threshold = 1.0)"},
        "h_bond_max_A": {
            "value": H_BOND_MAX_A, "unit": "Angstrom",
            "source": _PHENIX + " (dist_max = 3.2, the maximum distance "
                                "between a water and any atom); the same "
                                "value is " + _PHENIX_PEAKS
                      + " map_next_to_model.max_model_peak_dist"},
        "min_any_atom_A": {
            "value": MIN_ANY_ATOM_A, "unit": "Angstrom",
            "source": "THIS PROJECT'S, not published",
            "why": ("phenix's published floor is dist_min = 1.8 to any atom, "
                    "cleaned up by the refinement and filtering cycles that "
                    "follow it. This operation writes once and has no such "
                    "cycle. 1.8 Angstrom is a covalent bond length, so a lobe "
                    "there is a missing or misplaced atom of the model; 2.2 "
                    "is the short edge of the observed hydrogen-bond "
                    "distribution, so a real water is not excluded")},
        "ion_band_A": {
            "value": list(ION_BAND_A), "shell_A": ION_SHELL_A,
            "shell_min_partners": ION_SHELL_MIN_PARTNERS,
            "source": "THIS PROJECT'S, not published",
            "why": ("ordinary metal-oxygen distances: Mg-O 2.07, Zn-O 2.0, "
                    "Cd-O 2.2 to 2.4, Na-O 2.38, Ca-O 2.40. A REFUSAL "
                    "criterion and never an identification: density cannot "
                    "separate species one or two electrons apart")},
        "lobe_radius_max_A": {
            "value": LOBE_RADIUS_MAX_A, "unit": "Angstrom",
            "source": "THIS PROJECT'S, not published",
            "why": ("the furthest a lobe's own grid points may lie from its "
                    "peak. MEASURED, by deleting waters one at a time from a "
                    "solved structure and recording the radius of the lobe "
                    "left behind: n 12, min 1.00, median 1.51, max 1.99 "
                    "Angstrom. The rule, fixed before the value, is that the "
                    "bar must not refuse a lobe known to be a water, so it is "
                    "the smallest round value at or above that maximum. One "
                    "structure, so a larger sample may carry "
                    "a known water above it")},
        "start_occupancy": {
            "value": START_OCCUPANCY,
            "source": _PHENIX + " (occupancy = 1.0, the initial value for a "
                                "newly added water)"},
        "b_iso_window": {
            "value": [B_ISO_MIN, B_ISO_MAX],
            "source": _PHENIX + " (b_iso_min = 1.0, b_iso_max = 80.0, the "
                                "window outside which a water is rejected); "
                                "used here to clamp the STARTING B"},
        "low_resolution_limit_A": {
            "value": LOW_RESOLUTION_LIMIT_A,
            "source": _PHENIX + " (low_resolution = 2.8, below which water is "
                                "not picked even if requested)"},
        "steric_clash": {
            "overlap_floor_A": _contacts.CLASH_FLOOR,
            "metal_coordination_exempted": False,
            "metal_coverage": (
                "A water in a metal's first coordination shell sits 2.0 to "
                "2.4 Angstrom from it by design and is refused here as an "
                "overlap. The refusal is conservative and the contact may be "
                "a coordinate bond, and the record of such a site carries "
                "metal_coordination_not_exempted so a reader can find them. "
                "Measured on one structure: its lowest-B water sits within "
                "coordination distance of a symmetry-related metal and is "
                "refused this way. A structure carrying no metal is "
                "unaffected"),
            "hydrogen_bond_max_A": _contacts.HBOND_MAX,
            "radii": "depverdict.refine.contacts.VDW",
            "source": ("depverdict.refine.contacts, imported rather than "
                       "restated: its CLASH_FLOOR is MolProbity's 0.4 "
                       "Angstrom convention, so the quantity here is the one "
                       "a wwPDB validation report counts. Its own note "
                       "records why the floor is 0.4 and not 0: a water "
                       "hydrogen bonded to a backbone carbonyl oxygen "
                       "necessarily sits about 2.9 Angstrom from that "
                       "carbonyl CARBON, 0.35 Angstrom inside the sum of "
                       "their radii, and counting that would make every "
                       "well-placed water a clash")},
        "polar_elements": {
            "value": list(POLAR_ELEMENTS),
            "source": "THIS PROJECT'S",
            "why": ("an S...O hydrogen bond is longer than an O...O one, so "
                    "holding sulphur to the same maximum rejects some real "
                    "sulphur partners and admits none it should not")},
        "lobe_search": {
            "sigma": _state.UNMODELLED_SIGMA,
            "exclude_within_A": _state.UNMODELLED_EXCLUDE_A,
            "keep_within_A_of_deposited_copy": _state.UNMODELLED_NEAR_A,
            "minimum_volume_A3": _state.UNMODELLED_MIN_VOLUME_A3,
            "source": ("depverdict.orchestrate.state, imported rather than "
                       "restated so the two cannot drift. Those bars are this "
                       "project's, not published"),
            "comparison": ("CCP4 watpeak, /opt/xtal/ccp4-9/html/watpeak.html, "
                           "takes peaks within DISTANCE dmax (default 5.0 A) "
                           "of the molecule and its HETATOMONLY switch matches "
                           "only to oxygen or nitrogen; the 5.0 A locality "
                           "radius here is the same number")},
        "disputed_residues": {
            "value": list(disputed),
            "source": ("set by the caller for this structure, empty by "
                       "default. Where two models of the same protein "
                       "assign different residues to one number, a water "
                       "placed against one assignment is not evidence "
                       "under the other")},
    }


# -------------------------------------------------------------- map currency

def _altloc(atom) -> str:
    """The altloc as a string, with the blank case normalised to empty.

    gemmi reports an absent altloc as `'\\0'`, which is truthy, so a blank
    altloc tested for truth would read as a conformer. The NUL is stripped
    here.
    """
    return (atom.altloc or "").replace("\x00", "").strip()


def _atom_key(chain, res, atom) -> tuple:
    return (chain.name, res.seqid.num, res.seqid.icode.strip(),
            res.name.strip(), atom.name.strip(), _altloc(atom))


def _positions(st) -> dict:
    out = {}
    for ch in st[0]:
        for res in ch:
            for atom in res:
                if atom.element.name == "H":
                    continue
                out[_atom_key(ch, res, atom)] = atom.pos
    return out


def map_currency(model: str, mtz: str, *, tol_A: float = 0.001) -> dict:
    """Was this map computed from this model? Measured, never assumed.

    The coordinate file the refinement wrote beside the map is compared
    against the model under assessment, atom by atom, keyed on chain,
    residue number, insertion code, component, atom name and altloc. A
    refinement writes its coordinates and its map coefficients together, so
    the sibling is the model the map came from. The orchestration state's
    `maps.matches_model` key compares the cell and space group only and is
    not consulted.

    With no sibling coordinate file the status is NOT MEASURED, which is not
    a pass. A map whose source model cannot be found may be of any round, and
    the record says so.

    An atom on a special position is the same atom when the refinement only
    wrote it onto that position: the displacement is counted as differing
    only where it fails `diagnose.currency.SPECIAL_POSITION_RULE`, the rule
    the run's other map-currency comparison applies, and each atom it
    accepts is listed in `on_special_positions`.
    """
    mp, dp = pathlib.Path(model), pathlib.Path(mtz)
    siblings = [dp.with_suffix(ext) for ext in (".mmcif", ".cif", ".pdb")]
    source = next((s for s in siblings if s.is_file()), None)
    if source is None:
        return {
            "status": "NOT MEASURED",
            "map": str(dp),
            "model": str(mp),
            "current": None,
            "reason": ("no coordinate file sits beside this map, so the model "
                       "it was computed from is not identifiable here and "
                       "currency was NOT established. This is not a pass: a "
                       "map of an earlier round samples at the right "
                       "coordinates and returns a number for every atom"),
            "what_would_supply_it": (
                "the coordinate file the refinement that wrote this map wrote "
                f"with it, as {dp.stem}.mmcif, .cif or .pdb beside it"),
        }
    try:
        a = _positions(gemmi.read_structure(str(source)))
        st_model = gemmi.read_structure(str(mp))
        b = _positions(st_model)
    except Exception as exc:                                    # noqa: BLE001
        return {"status": "NOT MEASURED", "map": str(dp), "model": str(mp),
                "map_source_model": str(source), "current": None,
                "reason": f"a coordinate file could not be read: {exc}"}

    from ..diagnose import currency as _currency
    shared = a.keys() & b.keys()
    differing, on_special = [], []
    for k in shared:
        d = a[k].dist(b[k])
        if d > tol_A:
            sp = _currency.projected_onto_a_special_position(
                st_model, (b[k].x, b[k].y, b[k].z), (a[k].x, a[k].y, a[k].z))
            if sp["projected"]:
                on_special.append({"atom": list(k),
                                   "distance_A": round(d, 4), **sp})
                continue
            differing.append({"atom": list(k), "distance_A": round(d, 4)})
    differing.sort(key=lambda r: -r["distance_A"])
    only_map = sorted(a.keys() - b.keys())
    only_model = sorted(b.keys() - a.keys())
    current = (not differing) and not only_map and not only_model
    return {
        "status": "MEASURED",
        "map": str(dp),
        "model": str(mp),
        "map_source_model": str(source),
        "current": current,
        "tolerance_A": tol_A,
        "heavy_atoms_map_source": len(a),
        "heavy_atoms_model": len(b),
        "heavy_atoms_compared": len(shared),
        "atoms_differing": len(differing),
        "largest_difference_A": (differing[0]["distance_A"] if differing
                                 else 0.0),
        "examples": differing[:10],
        "on_special_positions": on_special,
        "special_position_rule": _currency.SPECIAL_POSITION_RULE,
        "in_map_source_only": len(only_map),
        "in_model_only": len(only_model),
        "measured_by": (
            f"heavy-atom positions of {source.name}, the coordinate file the "
            f"refinement wrote beside this map, against {mp.name}, keyed on "
            f"chain, residue number, insertion code, component, atom name and "
            f"altloc"),
        "what_this_does_not_establish": (
            "that the map is correct, or that the refinement that produced it "
            "was the right one. Only that the coordinates it was computed "
            "from are the coordinates under assessment."),
    }


# ---------------------------------------------------------- finding the lobes

def _lobe_radius_A(grid, points, peak) -> float:
    """How far the lobe's own points reach from its peak, in Angstrom.

    Minimum-image, because a lobe may straddle a cell boundary: the grouping
    is periodic and a plain difference would then be a whole cell edge out.
    `orthogonalize` is linear, so applying it to a wrapped fractional
    difference gives the orthogonal difference.
    """
    pf = grid.point_to_fractional(grid.get_point(*peak))
    best = 0.0
    for p in points:
        f = grid.point_to_fractional(grid.get_point(*p))
        d = [f.x - pf.x, f.y - pf.y, f.z - pf.z]
        d = [x - round(x) for x in d]
        o = grid.unit_cell.orthogonalize(gemmi.Fractional(*d))
        best = max(best, math.sqrt(o.x * o.x + o.y * o.y + o.z * o.z))
    return best


def lobes(st, maps, *, sigma: float | None = None,
          exclude_A: float | None = None, near_A: float | None = None,
          min_volume_A3: float | None = None) -> dict:
    """Every unmodelled positive lobe, with no cap on the list returned.

    The primitives and the bars are `orchestrate.state`'s, imported rather
    than restated, so the two cannot drift apart and the records are the same
    records. Its `[:50]` cap is not applied: that function reports the 50
    strongest with its own total beside them, which suits a brief, while a
    classification needs every lobe so that its denominator is complete.

    `tests/test_place_waters.py` runs both over one map and requires the
    totals to agree and the 50 strongest to match record for record.
    """
    import numpy as np

    sigma = _state.UNMODELLED_SIGMA if sigma is None else sigma
    exclude_A = _state.UNMODELLED_EXCLUDE_A if exclude_A is None else exclude_A
    near_A = _state.UNMODELLED_NEAR_A if near_A is None else near_A
    min_volume_A3 = (_state.UNMODELLED_MIN_VOLUME_A3 if min_volume_A3 is None
                     else min_volume_A3)

    if maps is None or getattr(maps, "diff", None) is None:
        raise PlacementError(
            "no mFo-DFc difference map was available, so no unmodelled "
            "density was measured and nothing was classified. An atom MISSING "
            "from the model is visible only there. Supply an MTZ carrying "
            "DELFWT/PHDELWT or FOFCWT/PHFOFCWT.")
    g = maps.diff
    if g.spacegroup is None:
        raise PlacementError(
            "the difference map carries no space group, so the exclusion "
            "could not be applied over the symmetry copies and nothing was "
            "counted. Counting without it would call a symmetry mate's own "
            "atoms unmodelled density.")

    arr = np.asarray(g.array)
    atoms = _state._heavy_atoms(st)

    excl = _state._mask_like(g)
    for a in atoms:
        excl.set_points_around(a.pos, radius=exclude_A, value=1)
    excl.symmetrize_max()
    near = _state._mask_like(g)
    for a in atoms:
        near.set_points_around(a.pos, radius=near_A, value=1)

    threshold = maps._dm + sigma * maps._ds
    mask = ((arr >= threshold) & (np.asarray(near.array) == 1)
            & (np.asarray(excl.array) == 0))
    idx = [tuple(int(x) for x in p) for p in np.argwhere(mask)]
    voxel = g.unit_cell.volume / (g.nu * g.nv * g.nw)
    groups = _state._lobes(idx, g.nu, g.nv, g.nw)

    ns = gemmi.NeighborSearch(st[0], st.cell, near_A + 1.0)
    ns.populate()

    out, dropped, merged = [], 0, 0
    seen: dict = {}
    for pts in groups:
        volume = len(pts) * voxel
        if volume < min_volume_A3:
            dropped += 1
            continue
        peak = max(pts, key=lambda p: arr[p])
        pos = g.get_position(*peak)
        peak_sigma = (float(arr[peak]) - maps._dm) / maps._ds
        best = None
        for m in ns.find_atoms(pos, "\0", radius=near_A):
            if m.image_idx != 0:
                continue
            d = ns.dist(pos, m.pos)
            if best is None or d < best[0]:
                cra = m.to_cra(st[0])
                best = (d, f"{cra.chain.name}/{cra.residue.seqid.num}",
                        cra.residue.name, cra.atom.name, cra.atom.pos)
        shown = (st.cell.find_nearest_pbc_position(best[4], pos, 0)
                 if best else pos)
        contact = ({"distance_A": round(best[0], 2), "where": best[1],
                    "resname": best[2], "atom": best[3]} if best else None)
        key = _state._symmetry_key(g, g.get_point(*peak))
        if key in seen:
            merged += 1
            prior = out[seen[key]]
            copies = prior.setdefault("symmetry_copies", [])
            closer = (contact is not None
                      and (prior["nearest_modelled"] is None
                           or contact["distance_A"]
                           < prior["nearest_modelled"]["distance_A"]))
            if closer:
                copies.append(prior["nearest_modelled"])
                prior["nearest_modelled"] = contact
                prior["position"] = [round(shown.x, 2), round(shown.y, 2),
                                     round(shown.z, 2)]
            else:
                copies.append(contact)
            continue
        seen[key] = len(out)
        out.append({
            "peak_sigma": round(peak_sigma, 2),
            "volume_A3": round(volume, 1),
            "n_points": len(pts),
            "radius_A": round(_lobe_radius_A(g, pts, peak), 2),
            "position": [round(shown.x, 2), round(shown.y, 2),
                         round(shown.z, 2)],
            "position_frame": ("the periodic image nearest the atom in "
                               "`nearest_modelled`, so it is in the model's "
                               "frame and not necessarily inside the cell"),
            "nearest_modelled": contact,
        })
    out.sort(key=lambda r: -r["peak_sigma"])
    return {
        "lobes": out,
        "n_lobes": len(out),
        "symmetry_copies_merged": merged,
        "below_minimum_volume_discarded": dropped,
        "grid_points_above_threshold": len(idx),
        "voxel_volume_A3": round(voxel, 3),
        "bars": {"sigma": sigma, "exclude_within_A": exclude_A,
                 "keep_within_A_of_deposited_copy": near_A,
                 "minimum_volume_A3": min_volume_A3},
        "measured_by": (
            f"mFo-DFc from {maps.path}, thresholded at {sigma} sigma, "
            f"excluded within {exclude_A} A of any atom over every symmetry "
            f"copy, kept within {near_A} A of the deposited copy, and "
            f"de-duplicated on the crystal's own symmetry so one feature is "
            f"one entry. The primitives and the bars are "
            f"depverdict.orchestrate.state's; the list is NOT capped here"),
        "coverage": (
            f"{len(out)} lobe(s) found and every one is returned. {dropped} "
            f"were below the minimum volume and {merged} were symmetry copies "
            f"of a lobe already recorded; neither is a lobe this module "
            f"declined to look at"),
    }


# ------------------------------------------------------------ classification

def _is_polar(atom) -> bool:
    return atom.element.name in POLAR_ELEMENTS


def _missing_sidechain(res) -> list:
    """Side-chain atoms this residue type has and this copy does not carry."""
    want = SIDECHAIN_ORDER.get(res.name.strip().upper())
    if want is None:
        return []
    have = {a.name.strip() for a in res if a.element.name != "H"}
    return [n for n in want if n not in have]


def _neighbourhood(st, ns, pos, radius: float) -> list:
    """Every modelled heavy atom within `radius`, symmetry images included.

    Symmetry images are kept. A water that clashes with a symmetry mate
    clashes in the crystal, and the lobe search excludes density at a symmetry
    mate's atoms because those atoms are modelled.
    """
    seen, out = set(), []
    for m in ns.find_atoms(pos, "\0", radius=radius):
        cra = m.to_cra(st[0])
        if cra.atom.element.name == "H":
            continue
        d = ns.dist(pos, m.pos)
        key = (cra.chain.name, cra.residue.seqid.num,
               cra.residue.seqid.icode.strip(), cra.atom.name,
               _altloc(cra.atom), int(m.image_idx), round(d, 3))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "chain": cra.chain.name,
            "resnum": cra.residue.seqid.num,
            "icode": cra.residue.seqid.icode.strip(),
            "resname": cra.residue.name.strip(),
            "atom": cra.atom.name.strip(),
            "altloc": _altloc(cra.atom),
            "element": cra.atom.element.name,
            "b_iso": round(cra.atom.b_iso, 2),
            "occ": round(cra.atom.occ, 2),
            "distance_A": round(d, 2),
            "symmetry_image": int(m.image_idx),
            "is_mainchain": cra.atom.name.strip() in MAINCHAIN,
            "is_polar": _is_polar(cra.atom),
            "is_water": cra.residue.name.strip().upper() in WATER_NAMES,
            "_res": cra.residue,
        })
    out.sort(key=lambda r: r["distance_A"])
    return out


def classify(lobe: dict, neighbours: list, map_2fofc_sigma: float | None, *,
             peak_sigma_min: float = PEAK_SIGMA_MIN,
             map_2fofc_min: float = MAP_2FOFC_MIN,
             h_bond_max_A: float = H_BOND_MAX_A,
             min_any_atom_A: float = MIN_ANY_ATOM_A,
             lobe_radius_max_A: float = LOBE_RADIUS_MAX_A,
             disputed: tuple = DISPUTED_RESIDUES) -> dict:
    """One lobe, one class, with every number that decided it.

    The tests run in a fixed order: peak height, then the floor on the
    distance to any modelled atom (`side_chain_density` or
    `too_close_to_model`), then the van der Waals overlap test, then the
    metal band for sites the floor lets through, then size, then the partner,
    then the disputed-identity rule, then the 2mFo-DFc floor. A lobe reaching
    the end is a candidate.

    The floor comes before the size test because a refusal has to name the
    mechanism a depositor can act on. A misplaced side chain leaves a large
    lobe, so with the size test first a lobe 1.80 Angstrom from a
    phenylalanine CG would come back `too_large`, which is true and does not
    name the phenylalanine.

    `neighbours` is `_neighbourhood`'s list, nearest first, symmetry images
    included. `map_2fofc_sigma` is the best map at the peak, or None when no
    2mFo-DFc map was readable there, in which case the lobe is refused.
    """
    peak = lobe["peak_sigma"]
    radius = lobe.get("radius_A")
    nearest = neighbours[0] if neighbours else None
    polar = [n for n in neighbours
             if n["is_polar"] and n["distance_A"] <= h_bond_max_A]
    shell = [n for n in neighbours
             if n["is_polar"] and n["distance_A"] <= ION_SHELL_A]
    shell_residues = {(n["chain"], n["resnum"], n["icode"]) for n in shell}
    ion_like = bool(
        nearest is not None and nearest["is_polar"]
        and len(shell) >= ION_SHELL_MIN_PARTNERS
        and len(shell_residues) >= ION_SHELL_MIN_RESIDUES
        and ION_BAND_A[0] <= nearest["distance_A"] <= ION_BAND_A[1])
    shell_record = [{k: n[k] for k in ("chain", "resnum", "resname", "atom",
                                       "element", "distance_A")}
                    for n in shell]
    # The disputed-identity constraint is computed before any branch and
    # carried on every record. A class reports the most actionable mechanism
    # and only one class can win, so a lobe refused for a more specific
    # reason would otherwise carry no trace of the constraint. This flag is
    # independent of the class: `assess` counts it across every class, and
    # `place` refuses to write a candidate carrying it.
    disputed_only = bool(polar) and all(n["resnum"] in disputed for n in polar)

    def out(cls, why, **extra):
        rec = {
            "class": cls,
            "why": why,
            "peak_sigma": peak,
            "lobe_radius_A": radius,
            "volume_A3": lobe.get("volume_A3"),
            "map_2fofc_sigma": (None if map_2fofc_sigma is None
                                else round(map_2fofc_sigma, 2)),
            "position": lobe.get("position"),
            "nearest_modelled": (
                None if nearest is None else
                {k: nearest[k] for k in ("chain", "resnum", "resname", "atom",
                                         "element", "altloc", "distance_A",
                                         "symmetry_image", "is_mainchain",
                                         "b_iso")}),
            "hydrogen_bond_partners": [
                {k: n[k] for k in ("chain", "resnum", "resname", "atom",
                                   "element", "distance_A", "symmetry_image",
                                   "b_iso")}
                for n in polar],
            # Independent of the class, so a count taken over these does
            # not depend on the order of the branches.
            "justified_only_by_disputed_residues": disputed_only,
            "n_hydrogen_bond_partners": len(polar),
            "ion_like_shell": ion_like,
            "bars_applied": {
                "peak_sigma_min": peak_sigma_min,
                "map_2fofc_min": map_2fofc_min,
                "h_bond_max_A": h_bond_max_A,
                "min_any_atom_A": min_any_atom_A,
                "lobe_radius_max_A": lobe_radius_max_A,
            },
        }
        rec.update(extra)
        return rec

    if peak < peak_sigma_min:
        return out(CLASS_BELOW_CUTOFF,
                   f"the mFo-DFc peak is {peak:.2f} sigma, below the "
                   f"{peak_sigma_min} sigma cutoff a water picker applies")

    if nearest is not None and nearest["distance_A"] < min_any_atom_A:
        # Which kind of model density this is depends on what the nearest
        # atom is and on whether a residue within reach carries side-chain
        # atoms it does not model.
        incomplete, seen_res = [], set()
        for n in neighbours:
            if n["distance_A"] > h_bond_max_A:
                break
            rk = (n["chain"], n["resnum"], n["icode"], n["altloc"])
            if rk in seen_res:
                continue
            seen_res.add(rk)
            miss = _missing_sidechain(n["_res"])
            if miss:
                incomplete.append({"where": f"{n['chain']}/{n['resnum']}",
                                   "resname": n["resname"],
                                   "atoms_not_modelled": miss,
                                   "nearest_atom_of_it_A": n["distance_A"]})
        who = (f"{nearest['chain']}/{nearest['resnum']} {nearest['resname']} "
               f"{nearest['atom']}")
        side_chain = (not nearest["is_mainchain"] and not nearest["is_water"]
                      and nearest["resname"] in SIDECHAIN_ORDER
                      and SIDECHAIN_ORDER[nearest["resname"]])
        if side_chain or incomplete:
            return out(CLASS_SIDE_CHAIN_DENSITY,
                       f"{nearest['distance_A']:.2f} A from {who}, inside the "
                       f"{min_any_atom_A} A floor and "
                       + ("at bonding distance"
                          if nearest["distance_A"] < MIN_ANY_ATOM_A else
                          "closer than the strict rule's hydrogen-bond floor")
                       + f" from a side chain. This is density a side chain "
                       f"should occupy. A WATER PLACED HERE WOULD NOT CLASH: "
                       f"it would sit in the density looking correct and bury "
                       f"the modelling error"
                       + (f". {len(incomplete)} residue(s) within "
                          f"{h_bond_max_A} A carry side-chain atoms that are "
                          f"not modelled" if incomplete else ""),
                       side_chain_that_would_reach_it=(who if side_chain
                                                       else None),
                       residues_with_unmodelled_side_chain_atoms=incomplete,
                       coordination_shell=(shell_record if ion_like
                                           else []))
        return out(CLASS_TOO_CLOSE_TO_MODEL,
                   f"{nearest['distance_A']:.2f} A from {who}"
                   + (" of a symmetry mate" if nearest["symmetry_image"]
                      else "")
                   + f", inside the {min_any_atom_A} A floor. "
                   + ("A covalent bond is 1.3 to 1.6 A, so a lobe this close "
                      "is an atom of the model that is missing or misplaced, "
                      "not a water"
                      if nearest["distance_A"] < MIN_ANY_ATOM_A else
                      "Under the strict rule a water's nearest atom sits at "
                      "2.5 A or more, so this site is not placed")
                   + (f". ITS SHELL ALSO LOOKS METALLIC: {len(shell)} polar "
                      f"atoms from {len(shell_residues)} residue(s) within "
                      f"{ION_SHELL_A} A. A tightly coordinated metal sits "
                      f"below this floor, so the refusal is right and the "
                      f"class is the less specific of the two"
                      if ion_like else ""),
                   coordination_shell=(shell_record if ion_like
                                       else []))

    # A van der Waals overlap with an atom this water does not bond to. The
    # floor above concerns bonding distance and does not test an oxygen
    # 2.5 A from a carbon, which is 0.7 A inside their radii. The definition,
    # the radii and the 0.4 A floor are imported from `refine.contacts`, so
    # the quantity is the one a validation report counts.
    clashes = []
    for n in neighbours:
        if n["is_polar"] and n["distance_A"] <= _contacts.HBOND_MAX:
            continue          # a hydrogen bond, by design well inside the sum
        over = (_contacts.VDW.get(n["element"].upper(), _contacts.DEFAULT_VDW)
                + _contacts.VDW["O"]) - n["distance_A"]
        if over > _contacts.CLASH_FLOOR:
            clashes.append({"chain": n["chain"], "resnum": n["resnum"],
                            "resname": n["resname"], "atom": n["atom"],
                            "element": n["element"],
                            "distance_A": n["distance_A"],
                            "overlap_A": round(over, 2),
                            "symmetry_image": n["symmetry_image"]})
    if clashes:
        clashes.sort(key=lambda c: -c["overlap_A"])
        w = clashes[0]
        metal = w["element"].upper() in METAL_ELEMENTS
        return out(CLASS_STERIC_CLASH,
                   f"{w['overlap_A']:.2f} A inside the van der Waals sum of a "
                   f"water oxygen and {w['chain']}/{w['resnum']} "
                   f"{w['resname']} {w['atom']} at {w['distance_A']:.2f} A"
                   + (" of a symmetry mate" if w["symmetry_image"] else "")
                   + f", past the {_contacts.CLASH_FLOOR} A MolProbity counts "
                     f"as a clash. {len(clashes)} such contact(s). Hydrogen "
                     f"bonds to a polar atom within {_contacts.HBOND_MAX} A "
                     f"are excluded"
                   + (f". **THE NEAREST OFFENDER IS A "
                      f"{w['element'].upper()}, AND THIS TEST DOES NOT "
                      f"EXEMPT METAL COORDINATION.** A water in a metal's "
                      f"first shell sits 2.0 to 2.4 A from it by design, "
                      f"which is a coordinate bond and reads here as an "
                      f"overlap. The refusal is CONSERVATIVE and its reason "
                      f"is wrong: this may be a legitimate first-shell "
                      f"water. Decide it by hand"
                      if metal else
                      ", so this is a collision and not a bond"),
                   steric_clashes=clashes,
                   metal_coordination_not_exempted=metal)

    if ion_like:
        return out(CLASS_ION_SUSPECT,
                   f"{len(shell)} polar atoms from {len(shell_residues)} "
                   f"residue(s) within {ION_SHELL_A} A and the nearest at "
                   f"{nearest['distance_A']:.2f} A, inside the "
                   f"{ION_BAND_A[0]} to {ION_BAND_A[1]} A metal-oxygen band "
                   f"and above the {min_any_atom_A} A floor, so nothing else "
                   f"would have refused it. Density cannot separate a water "
                   f"from a sodium or a magnesium, so the species is not "
                   f"assigned and nothing is placed here",
                   coordination_shell=shell_record)

    if radius is not None and radius > lobe_radius_max_A:
        return out(CLASS_TOO_LARGE,
                   f"the lobe reaches {radius:.2f} A from its own peak, past "
                   f"the {lobe_radius_max_A} A one atom's density occupies, "
                   f"so this feature is more than one atom and a water at its "
                   f"peak would explain part of it and leave the rest")

    if not polar:
        # The message names the neighbourhood examined and not a radius,
        # because this function is handed a list and does not know how far
        # it reaches.
        others = [n["distance_A"] for n in neighbours if n["is_polar"]]
        beyond = (f"the nearest nitrogen, oxygen or sulphur is {min(others)} A "
                  f"away" if others else
                  f"no nitrogen, oxygen or sulphur is among the "
                  f"{len(neighbours)} modelled atom(s) examined here")
        return out(CLASS_UNSUPPORTED,
                   f"no donor or acceptor within {h_bond_max_A} A: {beyond}. "
                   f"An ordered water is ordered because it is hydrogen "
                   f"bonded; a peak with no partner is bulk solvent or noise")

    if disputed_only:
        return out(CLASS_DISPUTED_PARTNER,
                   f"every one of the {len(polar)} partner(s) sits at a "
                   f"residue numbered in {tuple(disputed)}, where two "
                   f"models of this protein assign different residues. "
                   f"A water hydrogen bonded to a residue whose "
                   f"identity is unsettled is justified by nothing")

    if map_2fofc_sigma is None:
        return out(CLASS_WEAK_2FOFC,
                   "no 2mFo-DFc map was readable at this site, so the best "
                   "map was NOT consulted there. Nothing was measured, which "
                   "is not a pass")
    if map_2fofc_sigma < map_2fofc_min:
        return out(CLASS_WEAK_2FOFC,
                   f"2mFo-DFc is {map_2fofc_sigma:.2f} sigma at the site, "
                   f"below the {map_2fofc_min} sigma a water picker requires. "
                   f"The difference map says something is missing and the "
                   f"best map does not carry an atom there")

    return out(CLASS_WATER_CANDIDATE,
               f"peak {peak:.2f} sigma, 2mFo-DFc {map_2fofc_sigma:.2f} sigma, "
               f"{len(polar)} hydrogen-bond partner(s) the nearest at "
               f"{polar[0]['distance_A']:.2f} A, nearest modelled atom of any "
               f"kind {nearest['distance_A']:.2f} A away, lobe radius "
               f"{radius:.2f} A")


# ---------------------------------------------------------------- assessment

def assess(model: str, sf: str, *, guard: ReadOnlyGuard | None = None,
           currency_unverified_ok: bool = False,
           max_waters: int | None = None,
           disputed: tuple = DISPUTED_RESIDUES,
           rule: str | None = None,
           avoid_sites: list | None = None) -> dict:
    """Classify every unmodelled lobe. Writes nothing.

    `disputed` is the caller's window of residue numbers whose identity is
    unsettled in this structure, empty by default; see `classify`.

    `rule=UNDER_WATERED_RULE` applies the strict bars: each lobe's position
    is moved to the maximum of the tricubic interpolation of the mFo-DFc
    map (`interpolated_peak`) before it is classified, no modelled atom may
    sit closer than `STRICT_MIN_ANY_ATOM_A`, a partner must sit within
    `STRICT_H_BOND_MAX_A`, two candidates may not sit closer than
    `STRICT_MIN_ANY_ATOM_A`, and a candidate within
    `REMOVED_SITE_CLEARANCE_A` of a position in `avoid_sites` (waters an
    earlier cycle removed from a site found empty) is refused.

    `currency_unverified_ok` lets a run proceed on a map whose currency is
    not established. The record then carries
    `map_currency_declared_unverified` as true, and a result obtained that
    way should not be described as density-supported.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    sp = guard.register(sf)

    currency = map_currency(str(mp), str(sp))
    if not currency.get("current") and not currency_unverified_ok:
        raise MapNotCurrent(
            f"the map in {sp} was not shown to have been computed from {mp}: "
            f"{currency.get('reason') or currency}. Nothing was classified "
            f"and nothing was written. `state_brief`'s `maps.matches_model` "
            f"key reads true without testing this, so it is not consulted. "
            f"Recompute the map from this model, or pass "
            f"currency_unverified_ok=True to declare a run whose map "
            f"provenance is unestablished.")

    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    maps = _density.Maps(str(sp))
    frame = maps.assert_matches_model(st)
    if beyond_the_resolution_limit(maps.resolution):
        raise ResolutionBeyondTheLimit(
            f"the map reaches {maps.resolution:.2f} A, beyond the "
            f"{LOW_RESOLUTION_LIMIT_A} A limit below which a water picker "
            f"does not pick water even when asked ({_PHENIX}, "
            f"low_resolution = {LOW_RESOLUTION_LIMIT_A}). Nothing was "
            f"classified.")

    if rule not in (None, UNDER_WATERED_RULE):
        raise PlacementError(
            f"rule={rule!r} is not a placement rule; the one rule is "
            f"{UNDER_WATERED_RULE!r}. Nothing was classified.")
    strict = rule == UNDER_WATERED_RULE
    floor = STRICT_MIN_ANY_ATOM_A if strict else MIN_ANY_ATOM_A
    strict_bars = ({"min_any_atom_A": STRICT_MIN_ANY_ATOM_A,
                    "h_bond_max_A": STRICT_H_BOND_MAX_A} if strict else {})
    avoid = [gemmi.Position(*a) for a in (avoid_sites or [])]

    found = lobes(st, maps)
    ns = gemmi.NeighborSearch(st[0], st.cell, _state.UNMODELLED_NEAR_A + 1.0)
    ns.populate()

    records = []
    for lobe in found["lobes"]:
        if strict:
            q, v, shift = interpolated_peak(
                maps.diff, gemmi.Position(*lobe["position"]))
            lobe = {**lobe,
                    "position_grid_point": lobe["position"],
                    "position": [round(q.x, 3), round(q.y, 3),
                                 round(q.z, 3)],
                    "interpolation_shift_A": round(shift, 3),
                    "peak_sigma_interpolated": round(
                        (v - maps._dm) / maps._ds, 2)}
        pos = gemmi.Position(*lobe["position"])
        nb = _neighbourhood(st, ns, pos, _state.UNMODELLED_NEAR_A)
        best, _diff = maps.at(pos)
        rec = classify(lobe, nb, best, disputed=disputed, **strict_bars)
        if strict:
            for k in ("position_grid_point", "interpolation_shift_A",
                      "peak_sigma_interpolated"):
                rec[k] = lobe[k]
            if rec["class"] == CLASS_WATER_CANDIDATE and avoid:
                d = min(st.cell.find_nearest_image(pos, a).dist()
                        for a in avoid)
                if d < REMOVED_SITE_CLEARANCE_A:
                    rec["class"] = CLASS_TOO_CLOSE_TO_MODEL
                    rec["why"] = (
                        f"{d:.2f} A from a water an earlier cycle of this "
                        f"run removed from a site the map recomputed "
                        f"without it showed empty, inside the "
                        f"{REMOVED_SITE_CLEARANCE_A} A clearance. The run "
                        f"does not refill a site it has just emptied")
        records.append(rec)

    # Two candidates cannot be placed on top of each other. The lobes are
    # de-duplicated on the crystal's symmetry and excluded from the modelled
    # atoms, and neither step measures one candidate's distance to the next.
    # The weaker peak yields, so the outcome does not depend on list order.
    kept: list = []
    for rec in sorted([r for r in records
                       if r["class"] == CLASS_WATER_CANDIDATE],
                      key=lambda r: -r["peak_sigma"]):
        p = gemmi.Position(*rec["position"])
        clash = None
        for q, other in kept:
            d = st.cell.find_nearest_image(p, q).dist()
            if d < floor:
                clash = (round(d, 2), other)
                break
        if clash is None:
            kept.append((p, rec))
            continue
        rec["class"] = CLASS_TOO_CLOSE_TO_MODEL
        rec["why"] = (
            f"{clash[0]} A from a stronger candidate at "
            f"{clash[1]['position']} ({clash[1]['peak_sigma']} sigma), inside "
            f"the {floor} A floor. Two waters cannot occupy one "
            f"site, and the stronger peak is kept")

    candidates = [r for r in records if r["class"] == CLASS_WATER_CANDIDATE]
    candidates.sort(key=lambda r: -r["peak_sigma"])
    capped = None
    if max_waters is not None and len(candidates) > max_waters:
        capped = {"requested": max_waters, "candidates_found": len(candidates),
                  "note": ("A CAP THE CALLER ASKED FOR. The candidates below "
                           "it are not refusals and the number placed is a "
                           "LOWER BOUND on what this assessment found")}
        candidates = candidates[:max_waters]

    unknown = sorted({r["class"] for r in records} - set(CLASSES))
    if unknown:
        raise PlacementError(
            f"classification produced {unknown}, which is not in CLASSES. A "
            f"class that is not registered is a class no control exercises.")
    counts = {c: sum(1 for r in records if r["class"] == c) for c in CLASSES}

    # The disputed-identity constraint, counted across every class. A lobe
    # justified only by a residue of unsettled identity is out of scope
    # whatever else is true of it, so the count does not depend on which
    # refusal won.
    disputed = [r for r in records
                if r.get("justified_only_by_disputed_residues")]
    leaked = [r for r in candidates
              if r.get("justified_only_by_disputed_residues")]
    if leaked:
        raise PlacementError(
            f"{len(leaked)} candidate(s) are justified only by a residue in "
            f"{tuple(disputed)}, whose identity two models of this protein "
            f"disagree about. Nothing was written. This is a "
            f"bug in depverdict: the classifier should have refused them.")

    return {
        "model": str(mp),
        "map": str(sp),
        "resolution_A": round(maps.resolution, 3),
        "map_frame": frame,
        "map_currency": currency,
        "map_currency_declared_unverified": bool(
            currency_unverified_ok and not currency.get("current")),
        "bars": bars(disputed),
        "rule": rule_record(rule, avoid_sites),
        "lobes_found": found["n_lobes"],
        "lobes_classified": len(records),
        "lobe_search": {k: found[k] for k in
                        ("symmetry_copies_merged",
                         "below_minimum_volume_discarded",
                         "grid_points_above_threshold", "voxel_volume_A3",
                         "measured_by", "coverage")},
        "counts_by_class": counts,
        "justified_only_by_disputed_residues": {
            "n": len(disputed),
            "residues": list(disputed),
            "by_class": {c: sum(1 for r in disputed if r["class"] == c)
                         for c in CLASSES
                         if any(r["class"] == c for r in disputed)},
            "placed": 0,
            "why": ("counted over every class, not only over "
                    f"{CLASS_DISPUTED_PARTNER}: a lobe can be refused for a "
                    "more specific reason and still be out of scope, and a "
                    "count that moves when the order of the branches moves is "
                    "not a count of the constraint"),
        },
        "classified": records,
        "candidates": candidates,
        "cap": capped,
        "species_assumption": SPECIES_ASSUMPTION,
        "what_this_does_not_establish": (
            "that any candidate is a real water. It establishes that the site "
            "satisfies the bars a published water picker applies and that no "
            "modelled atom, symmetry copies included, contradicts it. R-free "
            "is not consulted and must not be: a water adds parameters, and "
            "R-free can move in either direction whether or not the water "
            "is real, so neither direction shows that it is."),
    }


# ----------------------------------------------------------------- the write

def _next_free_number(ed: AtomSiteEditor, chain: str) -> int:
    used = set()
    for r in range(ed.n_rows()):
        ch = (ed.value(r, "auth_asym_id") or ed.value(r, "label_asym_id"))
        if ch != chain:
            continue
        try:
            used.add(int(ed.value(r, "auth_seq_id")))
        except ValueError:
            pass
    return (max(used) + 1) if used else 1


def _starting_b(rec: dict) -> float:
    """A starting B from the partners this water hydrogen bonds to.

    A water's displacement tracks the atoms holding it, and the refinement
    that follows refines this value immediately. Clamped into phenix's own
    window, outside which it rejects a water.
    """
    bs = [p["b_iso"] for p in rec["hydrogen_bond_partners"]
          if p.get("b_iso") is not None]
    if not bs and rec.get("nearest_modelled"):
        bs = [rec["nearest_modelled"]["b_iso"]]
    if not bs:
        raise PlacementError(
            "a candidate carries no partner with a B factor, so no starting B "
            "could be taken from its environment. Nothing was written.")
    return max(B_ISO_MIN, min(B_ISO_MAX, sum(bs) / len(bs)))


def _annotation_note(cats_before: set) -> str:
    if "_chem_comp." in cats_before:
        return ("this file carries a _chem_comp loop. A HOH row was NOT added "
                "to it: declaring a component is an assertion about the "
                "chemistry of the deposition and belongs to the annotator, "
                "and the category set is asserted unchanged across this "
                "write.")
    return ("this file carries NO _chem_comp loop, so HOH cannot be declared "
            "in it without adding an mmCIF category, which this write asserts "
            "it does not do. The depositor or the annotator adds _chem_comp, "
            "the water entity and the _pdbx_entity_nonpoly row. Where the model "
            "declares a water entity, a placed water takes the asym and entity "
            "of the waters already in its chain, or a new _struct_asym row "
            "for that chain. Where it declares _struct_asym and no water "
            "entity, a water entity is declared in its _entity loop (and in "
            "_pdbx_entity_nonpoly where that loop exists) and the water gets "
            "a new _struct_asym row of that entity; with no _entity loop to "
            "declare one in, the new asym's entity is '?'. A placed water "
            "never takes an asym the model declares for another entity. "
            "Where the model declares no _struct_asym, label_asym_id was set "
            "to the auth chain and label_entity_id to '?', meaning UNSET: a "
            "non-polymer component is its own entity and inheriting a "
            "neighbour's entity id would be a wrong statement rather than a "
            "missing one.")


def _water_contacts(verdict: dict, placed: list) -> dict:
    """Clash contacts naming a placed water, counted absolutely.

    The count is absolute because the clashscore is normalised per 1000
    atoms and this operation changes the denominator. The lines are the ones
    `molprobity.clashscore` records. When the gate measured nothing the
    status is NOT MEASURED and no zero is reported.
    """
    def lines(side):
        m = verdict.get(side) or {}
        return (m.get("clashscore_detail") or {}).get("contact_lines")

    before, after = lines("before_measurement"), lines("after_measurement")
    if before is None or after is None:
        return {"status": "NOT MEASURED",
                "verdict": verdict.get("verdict"),
                "reason": ("the MolProbity gate did not run, or recorded no "
                           "contact lines, so no count was taken. This is NOT "
                           "a count of zero")}
    numbers = {p["where"].split("/")[1] for p in placed}
    hits = [ln.strip() for ln in after
            if WATER_COMP in ln and any(n in ln for n in numbers)]
    return {
        "status": "MEASURED",
        "contact_lines_before": len(before),
        "contact_lines_after": len(after),
        "contact_lines_after_naming_a_placed_water": len(hits),
        "examples": hits[:10],
        "measured_by": ("the contact lines molprobity.clashscore prints, "
                        "matched on the component id HOH and the residue "
                        "number of a placed water. It is a TEXT match on the "
                        "program's own output, reported as context beside the "
                        "gate and not as the gate"),
    }


def _water_identity(block) -> dict:
    """How the model already declares its waters.

    `by_chain` maps an author chain to the `(label_asym_id,
    label_entity_id)` its modelled waters carry, where that asym is
    declared in `_struct_asym` or no `_struct_asym` loop exists.
    `entity` is the id of the `_entity` row of type water, or None.
    `declared` is the set of `_struct_asym` ids.
    """
    declared = {r[0] for r in block.find("_struct_asym.", ["id"])}
    entity = None
    for r in block.find("_entity.", ["id", "type"]):
        if r[1].strip().lower() == "water":
            entity = r[0]
            break
    counts: dict = {}
    for r in block.find("_atom_site.", ["label_comp_id", "auth_asym_id",
                                        "label_asym_id", "label_entity_id"]):
        if r[0].strip().upper() not in WATER_NAMES:
            continue
        if declared and r[2] not in declared:
            continue
        key = (r[2], r[3])
        counts.setdefault(r[1], {}).setdefault(key, 0)
        counts[r[1]][key] += 1
    by_chain = {ch: max(c.items(), key=lambda kv: kv[1])[0]
                for ch, c in counts.items()}
    return {"by_chain": by_chain, "entity": entity, "declared": declared}


def _declare_water_entity(block, ident: dict):
    """Add one `_entity` row of type water, and its `_pdbx_entity_nonpoly`
    row where that loop exists. Returns the new entity id, or None where the
    file has no `_entity` category to add it to: adding a category is a
    change this write asserts it does not make."""
    t = block.find_mmcif_category("_entity.")
    tags = [x.split(".", 1)[1] for x in t.tags]
    if not len(t) or "id" not in tags or "type" not in tags:
        return None
    k = tags.index("id")
    ids = {gemmi.cif.as_string(r[k]).strip() for r in t}
    nums = [int(x) for x in ids if x.isdigit()]
    new = str(max(nums) + 1) if nums else "1"
    while new in ids:
        new = str(int(new) + 1)
    t.ensure_loop()
    t.append_row([new if item == "id" else "water"
                  if item in ("type", "pdbx_description") else "?"
                  for item in tags])
    nonpoly = block.find_mmcif_category("_pdbx_entity_nonpoly.")
    if len(nonpoly):
        ntags = [x.split(".", 1)[1] for x in nonpoly.tags]
        nonpoly.ensure_loop()
        nonpoly.append_row([new if item == "entity_id" else "water"
                            if item == "name" else WATER_COMP
                            if item == "comp_id" else "?"
                            for item in ntags])
    ident["entity"] = new
    ident["entity_declared"] = new
    return new


def _declare_water_asym(block, chain: str, ident: dict) -> str:
    """Add one `_struct_asym` row for a new water asym in `chain`."""
    t = block.find_mmcif_category("_struct_asym.")
    base = f"{chain}xw"
    new, n = base, 1
    while new in ident["declared"]:
        n += 1
        new = f"{base}{n}"
    t.ensure_loop()
    row = []
    for tag in t.tags:
        item = tag.split(".", 1)[1]
        row.append(new if item == "id" else
                   (ident["entity"] or "?") if item == "entity_id" else "?")
    t.append_row(row)
    ident["declared"].add(new)
    ident["by_chain"][chain] = (new, ident["entity"] or "?")
    return new


def _stage(mp: pathlib.Path, candidates: list, staged: pathlib.Path) -> dict:
    """Write `candidates` as new water rows into a staged copy of `mp`.

    Every assertion this operation makes about the write is made here,
    because the write happens more than once: the hydrogen-aware clash stage
    re-stages after removing a water, and the checks have to cover the file
    that is published.

    Returns the record of what was placed. Raises if any assertion fails; a
    file this call has staged is removed first.
    """
    doc = gemmi.cif.read(str(mp))
    block = doc.sole_block()
    cats_before = set(block.get_mmcif_category_names())
    st_before = gemmi.read_structure(str(mp))
    st_before.setup_entities()
    atoms_before = st_before[0].count_atom_sites()
    waters_before = sum(1 for ch in st_before[0] for r in ch
                        if r.name.strip().upper() in WATER_NAMES)

    ident = _water_identity(block)
    asym_added: list = []
    _used0 = {r[0] for r in block.find("_atom_site.", ["label_asym_id"])}
    undeclared_before = (_used0 - ident["declared"]) if ident["declared"]         else set()
    ed = AtomSiteEditor(block)
    rows_before = ed.n_rows()
    # The next id is one past every id `_atom_site` or
    # `_atom_site_anisotrop` names, so a placed water cannot take an id an
    # anisotropic record still carries from a removed atom.
    next_id = ed.next_atom_id()
    orphans_before = set(ed.anisotrop_orphans())
    next_num: dict = {}
    placed = []
    for k, rec in enumerate(candidates):
        partner = (rec["hydrogen_bond_partners"][0]
                   if rec["hydrogen_bond_partners"]
                   else rec["nearest_modelled"])
        chain = partner["chain"]
        if chain not in next_num:
            next_num[chain] = _next_free_number(ed, chain)
        seqid = next_num[chain]
        next_num[chain] += 1
        b_iso = _starting_b(rec)
        x, y, z = rec["position"]
        if chain in ident["by_chain"]:
            label_asym, label_entity = ident["by_chain"][chain]
        elif ident["declared"]:
            # The model declares its asyms. The water gets an asym of its
            # own, never the author chain id, which in the archive's
            # convention is the polymer's asym. Where no water entity is
            # declared, one is declared first.
            if not ident["entity"]:
                _declare_water_entity(block, ident)
            label_asym = _declare_water_asym(block, chain, ident)
            label_entity = ident["entity"] or "?"
            asym_added.append(label_asym)
        else:
            label_asym, label_entity = chain, "?"
        ed.append({
            "group_PDB": "HETATM", "id": str(next_id + k),
            "type_symbol": WATER_ELEMENT, "label_atom_id": WATER_ATOM,
            "label_alt_id": ".", "label_comp_id": WATER_COMP,
            "label_asym_id": label_asym, "label_entity_id": label_entity,
            "label_seq_id": ".", "pdbx_PDB_ins_code": "?",
            "Cartn_x": "%.3f" % x, "Cartn_y": "%.3f" % y,
            "Cartn_z": "%.3f" % z,
            "occupancy": "%.2f" % START_OCCUPANCY,
            "B_iso_or_equiv": "%.2f" % b_iso,
            "pdbx_formal_charge": "?", "auth_seq_id": str(seqid),
            "auth_comp_id": WATER_COMP, "auth_asym_id": chain,
            "auth_atom_id": WATER_ATOM, "pdbx_PDB_model_num": "1",
        })
        placed.append({
            "where": f"{chain}/{seqid}",
            "label_asym_id": label_asym,
            "label_entity_id": label_entity,
            "position": rec["position"],
            "b_iso_start": round(b_iso, 2),
            "occupancy": START_OCCUPANCY,
            "peak_sigma": rec["peak_sigma"],
            "map_2fofc_sigma": rec["map_2fofc_sigma"],
            "lobe_radius_A": rec["lobe_radius_A"],
            "volume_A3": rec["volume_A3"],
            "nearest_modelled": rec["nearest_modelled"],
            "hydrogen_bond_partners": rec["hydrogen_bond_partners"],
            "class": rec["class"],
            "why": rec["why"],
            "bars_applied": rec["bars_applied"],
            "species": ("written as HOH BY ASSUMPTION: density cannot "
                        "separate a water from an isoelectronic ion and "
                        "nothing here tried"),
        })

    if ed.n_rows() != rows_before + len(candidates):
        raise PlacementError(
            f"appended {len(candidates)} rows and the loop went from "
            f"{rows_before} to {ed.n_rows()}. Nothing about this edit can be "
            f"trusted and nothing was published.")
    # A placed water is an isotropic start: no anisotropic record names
    # its id, and every record names an atom as it did before the write.
    placed_ids = {str(next_id + k) for k in range(len(candidates))}
    carrying = sorted(placed_ids & set(ed.anisotrop_ids()))
    new_orphans = sorted(set(ed.anisotrop_orphans()) - orphans_before)
    if carrying or new_orphans:
        raise PlacementError(
            f"after the write {len(carrying)} placed water(s) would carry an "
            f"anisotropic record (ids {carrying[:3]}) and "
            f"{len(new_orphans)} record(s) would name no atom "
            f"({new_orphans[:3]}). Nothing was published.")
    # No placed water is filed in an asym the model declares for an entity
    # that is not water: `_struct_asym` would then say the water belongs
    # to that entity.
    entity_type = {r[0]: r[1].strip().lower()
                   for r in block.find("_entity.", ["id", "type"])}
    asym_entity = {r[0]: r[1] for r in block.find("_struct_asym.",
                                                  ["id", "entity_id"])}
    misfiled = sorted({p["label_asym_id"] for p in placed
                       if gemmi.cif.as_string(asym_entity.get(
                           p["label_asym_id"], "?")).strip()
                       and entity_type.get(asym_entity[p["label_asym_id"]],
                                           "water") != "water"})
    if misfiled:
        raise PlacementError(
            f"a placed water would be filed in asym(s) {misfiled}, which "
            f"`_struct_asym` declares for a non-water entity. Nothing was "
            f"published.")
    cats_after = set(block.get_mmcif_category_names())
    if cats_after != cats_before:
        raise PlacementError(
            f"the edit changed the mmCIF category set: lost "
            f"{sorted(cats_before - cats_after)}, gained "
            f"{sorted(cats_after - cats_before)}. Nothing was published. This "
            f"is a bug in depverdict, not in your file.")

    _declared = {r[0] for r in block.find("_struct_asym.", ["id"])}
    _used = {r[0] for r in block.find("_atom_site.", ["label_asym_id"])}
    _new_undeclared = ((_used - _declared) - undeclared_before
                       if _declared else set())
    if _new_undeclared:
        raise PlacementError(
            f"after the write `_atom_site.label_asym_id` would use "
            f"{sorted(_new_undeclared)}, which `_struct_asym` does not "
            f"declare, and the next refinement's merge would refuse the "
            f"file. Nothing was published.")

    staged.write_text(doc.as_string())

    # Measured on the written file and not on the document in memory:
    # coordinates are serialised to three decimals, and the file is what a
    # reader gets.
    st_after = gemmi.read_structure(str(staged))
    st_after.setup_entities()
    atoms_after = st_after[0].count_atom_sites()
    waters_after = sum(1 for ch in st_after[0] for r in ch
                       if r.name.strip().upper() in WATER_NAMES)
    if atoms_after != atoms_before + len(candidates):
        staged.unlink(missing_ok=True)
        raise PlacementError(
            f"the written file has {atoms_after} atoms against "
            f"{atoms_before} before and {len(candidates)} placed, which does "
            f"not close. NOTHING WAS PUBLISHED: the candidate was staged, "
            f"measured, refused and removed.")
    if waters_after != waters_before + len(candidates):
        staged.unlink(missing_ok=True)
        raise PlacementError(
            f"the written file carries {waters_after} water(s) against "
            f"{waters_before} before and {len(candidates)} placed. A water "
            f"whose component id did not survive the write is not a water to "
            f"any later reader. NOTHING WAS PUBLISHED.")

    # Every atom present before the write is still where it was. This
    # operation adds and never moves, and an append that rewrote a row would
    # not show in the counts above.
    before_pos, after_pos = _positions(st_before), _positions(st_after)
    moved = [{"atom": list(k),
              "distance_A": round(before_pos[k].dist(after_pos[k]), 4)}
             for k in before_pos.keys() & after_pos.keys()
             if before_pos[k].dist(after_pos[k]) > 0.0]
    if moved:
        staged.unlink(missing_ok=True)
        raise PlacementError(
            f"{len(moved)} atom(s) present in the input moved: {moved[:3]}. "
            f"This operation adds atoms and never moves one. NOTHING WAS "
            f"PUBLISHED.")

    return {"placed": placed, "water_asym_declared": asym_added,
            "water_entity_declared": ident.get("entity_declared"),
            "label_asym_undeclared_in_the_input": sorted(undeclared_before),
            "atoms_before": atoms_before,
            "atoms_after": atoms_after, "waters_before": waters_before,
            "waters_after": waters_after,
            "mmcif_categories": len(cats_before),
            "mmcif_categories_lost": sorted(cats_before - cats_after),
            "mmcif_categories_gained": sorted(cats_after - cats_before),
            "chem_comp_declared": "_chem_comp." in cats_before}


def _waters_named_in_new_contacts(before_lines, after_lines,
                                  placed: list) -> list:
    """Placed waters MolProbity names in a contact the input did not have.

    The lines are the program's own. A line reads, for example:

        A 271  GLU  HG2  A 324  HOH  O   :0.631

    Either side may be the water. Where a line names two placed waters the
    weaker peak is the one returned, so the stronger evidence survives and the
    choice does not depend on which side the program printed first.
    """
    keys = {p["where"]: p for p in placed}
    old = {ln.strip() for ln in before_lines}
    out = {}
    for raw in after_lines:
        ln = raw.strip()
        if ln in old or WATER_COMP not in ln:
            continue
        named = [f"{m.group(1)}/{m.group(2)}" for m in
                 re.finditer(r"(\S+)\s+(\d+)\s+" + WATER_COMP + r"\s+\S+", ln)]
        mine = [k for k in named if k in keys]
        if not mine:
            continue
        pick = min(mine, key=lambda k: keys[k]["peak_sigma"])
        out.setdefault(pick, []).append(ln)
    return [{"where": k, "peak_sigma": keys[k]["peak_sigma"],
             "contact_lines": v} for k, v in out.items()]


def _next_map_check(model, placed: list, mtz, work, observation,
                    libin) -> dict:
    """Each placed water read in the map recomputed from `model`.

    The map is the loop judge's own: a zero-cycle refinement of `model`
    against `mtz` (`orchestrate.state.recalculated_fit`). A map that could
    not be computed, or one computed without a refinement, raises
    `NextMapUnavailable`: the check is part of the rule and is not skipped.
    """
    # The refinement refuses an output directory inside the directory of
    # its input, and the staged model sits in the operation's own
    # directory, so the model is copied into a directory of its own beside
    # the one the refinement writes.
    work = pathlib.Path(work)
    (work / "model").mkdir(parents=True, exist_ok=True)
    checked = work / "model" / pathlib.Path(str(model)).name.lstrip(".")
    checked.write_bytes(pathlib.Path(str(model)).read_bytes())
    fit = _state.recalculated_fit(str(checked), str(mtz),
                                  work_dir=str(work / "fit"),
                                  observation=observation, libin=libin)
    mc = fit.get("map_coefficients") or {}
    if mc.get("status") != _state.MEASURED or \
            mc.get("route") == "computed_without_refinement":
        raise NextMapUnavailable(
            f"the map recomputed from the model carrying the placed waters "
            f"could not be computed by a refinement: "
            f"{str(mc.get('reason') or mc.get('note') or mc)[:300]}. The "
            f"check is part of the {UNDER_WATERED_RULE} rule, so nothing "
            f"was written.")
    st = gemmi.read_structure(str(checked))
    st.setup_entities()
    maps = _density.Maps(str(mc["value"]))
    maps.assert_matches_model(st)
    rows = []
    for pl in placed:
        b, d = maps.at(gemmi.Position(*pl["position"]))
        ok = (b is not None and b >= MAP_2FOFC_MIN
              and d is not None and d > -NEXT_MAP_REFUTING_SIGMA)
        rows.append({"where": pl["where"], "position": pl["position"],
                     "map_2fofc_sigma": None if b is None else round(b, 2),
                     "map_fofc_sigma": None if d is None else round(d, 2),
                     "keeps_density": bool(ok)})
    rf = fit.get("r_free") or {}
    return {"map": str(mc["value"]),
            "r_free": rf.get("value") if isinstance(rf, dict) else None,
            "rows": rows, "failing": [r for r in rows
                                      if not r["keeps_density"]]}


def place(model: str, sf: str, out_dir: str, *, out_name: str = "",
          guard: ReadOnlyGuard | None = None,
          currency_unverified_ok: bool = False,
          max_waters: int | None = None,
          gate: bool = True, require_gate: bool = False,
          prune_clashing: bool = True, prune_rounds: int = 3,
          assessment: dict | None = None,
          molprobity_copy: dict | None = None,
          disputed: tuple = DISPUTED_RESIDUES,
          rule: str | None = None,
          mtz: str | None = None,
          observation: str | None = None,
          libin: str | None = None,
          avoid_sites: list | None = None,
          placement_round: int | None = None) -> dict:
    """Write a copy of `model` carrying one water per candidate site.

    `disputed` is passed to `assess`, and names the window in the
    refusal of a supplied assessment that still carries a candidate
    justified only by a disputed residue.

    `rule=UNDER_WATERED_RULE` places under the strict bars of `assess` and
    adds a check after the clash stage: a map is recomputed from the model
    carrying the placed waters (`orchestrate.state.recalculated_fit`, the
    zero-cycle refinement the loop's judge runs, against `mtz`, the run's
    reflections, with `observation` and `libin`), and a water whose
    2mFo-DFc there is below `MAP_2FOFC_MIN` or whose mFo-DFc is at or below
    -`NEXT_MAP_REFUTING_SIGMA` is removed, up to `NEXT_MAP_ROUNDS_MAX`
    maps. The set written is one every member of which kept its density in
    a map computed from exactly that set; a set that does not settle is not
    written. `avoid_sites` is passed to `assess`. `placement_round` is the
    round number a decision loop gives each repeated placement, recorded
    and not otherwise used.

    The edit is applied as row appends to the original `_atom_site` loop
    inside the document that was read, which is how every coordinate operation
    in this package writes: a model written out through a parser drops mmCIF
    categories, and for a deposition the header is the part that matters.
    `geometry.fix._write_positions_into_document` edits rows in place because
    it moves atoms; this appends because it adds them. Both assert the
    category set afterwards.

    `prune_clashing` is a separate stage. The classifier works on heavy
    atoms, while MolProbity adds hydrogens with `reduce`: of six clashes
    measured against placed waters, five were against a hydrogen, a water
    oxygen near a carbon whose hydrogen points at it. No heavy-atom bar
    separates these. Measured on a refined structure, real waters sit as
    close as 2.53 Angstrom to a carbon while the clashing placed ones sat at
    2.86 to 3.09, so a bar refusing every clash would refuse 66 per cent of
    the real waters. The clash stage therefore uses the program that places
    the hydrogens. It stages the file, asks `molprobity.clashscore` which
    placed waters appear in a contact the input did not have, removes those,
    and re-stages, up to `prune_rounds` times.

    With the clash stage on, the MolProbity gate across this write is a
    consistency check on clashes and not independent evidence about them,
    because the same program decided what to remove. This bears on how the
    clashscore of the output is quoted. Everything else the gate measures,
    and the wwPDB validation report afterwards, remain independent.
    `prune_clashing=False` keeps the gate independent, and a write that
    worsens the clashscore beyond the gate's tolerance is then refused. The
    record states which was done.

    A clash between a water and a side chain means one of the two is wrong,
    and deleting the water always clears it, which is why `waters.py` does
    not make that judgement for a water a depositor already has. Here the
    water is one this operation proposes to add, so declining to add it
    asserts nothing about the partner, and the partner is named in the
    record.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    guard.register(sf)
    if not str(mp).lower().endswith((".cif", ".mmcif")):
        raise PlacementError(
            f"{mp} is not mmCIF. Waters are added as row appends to "
            f"_atom_site so that nothing else in the file can change, and "
            f"writing a model out through a parser loses the header, which "
            f"for a deposition is the part that matters. Convert first: "
            f"gemmi convert in.pdb out.cif, check the result, then edit that.")
    if prune_clashing and not gate:
        raise PlacementError(
            "prune_clashing was asked for with the gate switched off. The "
            "prune is driven by the contact lines the gate's own program "
            "prints, so with no gate there is nothing to prune on. Nothing "
            "was written.")
    strict = rule == UNDER_WATERED_RULE
    if strict and not mtz:
        raise NextMapUnavailable(
            f"the {UNDER_WATERED_RULE} rule checks each placed water in a "
            f"map recomputed from the model carrying it, and no reflection "
            f"file (`mtz`) was given to recompute one from. Nothing was "
            f"written.")
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    a = assessment or assess(str(mp), sf, guard=guard,
                             currency_unverified_ok=currency_unverified_ok,
                             max_waters=max_waters, disputed=disputed,
                             rule=rule, avoid_sites=avoid_sites)
    if strict and (a.get("rule") or {}).get("name") != UNDER_WATERED_RULE:
        raise PlacementError(
            f"the {UNDER_WATERED_RULE} rule was asked for and the supplied "
            f"assessment was not made under it, so its positions and bars "
            f"are not the rule's. Nothing was written.")
    candidates = list(a["candidates"])
    if not candidates:
        raise NothingToPlace(
            f"no lobe survived classification, so no model was written. "
            f"{a['lobes_classified']} lobe(s) were classified: "
            + ", ".join(f"{k} {v}" for k, v in a["counts_by_class"].items()
                        if v)
            + ". This is a measurement, not a failure: it says the unmodelled "
              "density here is not water.",
            a)

    # The disputed-identity constraint is asserted again at the write.
    # `assess` already refuses, and a caller may supply its own `assessment`,
    # so the check is repeated inside the function that writes.
    leaked = [r for r in candidates
              if r.get("justified_only_by_disputed_residues")]
    if leaked:
        raise PlacementError(
            f"{len(leaked)} candidate(s) are justified only by a residue of "
            f"unsettled identity (the window passed here: {tuple(disputed)}). "
            f"NOTHING WAS WRITTEN. First: "
            f"{leaked[0].get('position')}")

    name = out_name or (mp.stem + "_waters.cif")
    try:
        dest = safe_destination(out, name, guard)
        staged = safe_destination(out, ".candidate." + name, guard)
    except UnsafeDestination as exc:
        raise PlacementError(str(exc)) from exc

    # One MolProbity copy for the clash stage and the gate:
    # `molprobity_copy` where the caller passes one, which inside the loop
    # is the copy the cycle's judge selected, and otherwise the copy
    # `molprobity.select()` chooses.
    before_measurement = None
    if gate:
        before_measurement = molprobity.measure(str(mp),
                                                copy=molprobity_copy)

    pruned: list = []
    rounds: list = []
    written = _stage(mp, candidates, staged)
    for attempt in range(1, (prune_rounds if prune_clashing else 0) + 1):
        after = molprobity.clashscore(str(staged), copy=molprobity_copy)
        hits = _waters_named_in_new_contacts(
            before_measurement["clashscore_detail"]["contact_lines"],
            after["contact_lines"], written["placed"])
        rounds.append({
            "round": attempt,
            "waters_in_the_file": len(written["placed"]),
            "clashscore": after["clashscore"],
            "placed_waters_in_a_new_contact": len(hits),
            "removed": [h["where"] for h in hits],
            "contacts": [ln for h in hits for ln in h["contact_lines"]],
        })
        if not hits:
            break
        drop = {h["where"] for h in hits}
        keep, gone = [], []
        for cand, p in zip(candidates, written["placed"]):
            (gone if p["where"] in drop else keep).append((cand, p))
        for cand, p in gone:
            pruned.append({
                "position": p["position"], "peak_sigma": p["peak_sigma"],
                "map_2fofc_sigma": p["map_2fofc_sigma"],
                "hydrogen_bond_partners": p["hydrogen_bond_partners"],
                "removed_in_round": attempt,
                "contact_lines": next(h["contact_lines"] for h in hits
                                      if h["where"] == p["where"]),
                "why": ("MolProbity named this water in a contact the input "
                        "did not have. The classifier works on heavy atoms "
                        "and could not see it, which for five of six cases "
                        "measured was a hydrogen. Declining to ADD a water "
                        "asserts nothing about the partner named beside it"),
            })
        candidates = [c for c, _ in keep]
        if not candidates:
            staged.unlink(missing_ok=True)
            raise NothingToPlace(
                f"every candidate was removed by the clash stage over "
                f"{attempt} round(s), so no model was written.", a)
        written = _stage(mp, candidates, staged)

    # THE NEXT MAP, under the strict rule. Each round recomputes the map
    # from the staged model, removes the waters that lost their density,
    # and re-stages, until a round removes none.
    next_map = None
    if strict:
        next_map = {"what_it_is": (
            f"each placed water read in the map recomputed from the model "
            f"carrying the placed set: kept where 2mFo-DFc is at least "
            f"{MAP_2FOFC_MIN} sigma and mFo-DFc is above "
            f"-{NEXT_MAP_REFUTING_SIGMA} sigma"), "rounds": [],
            "removed": []}
        settled = False
        for k in range(1, NEXT_MAP_ROUNDS_MAX + 1):
            chk = _next_map_check(staged, written["placed"], mtz,
                                  out / f"next_map_{k}", observation, libin)
            next_map["rounds"].append({
                "round": k, "map": chk["map"], "r_free": chk["r_free"],
                "waters_in_the_file": len(written["placed"]),
                "lost_density": len(chk["failing"])})
            if not chk["failing"]:
                next_map["final"] = chk["rows"]
                settled = True
                break
            drop = {r["where"] for r in chk["failing"]}
            next_map["removed"] += [dict(r, removed_in_round=k)
                                    for r in chk["failing"]]
            keep = [(c, pl) for c, pl in zip(candidates, written["placed"])
                    if pl["where"] not in drop]
            candidates = [c for c, _ in keep]
            if not candidates:
                staged.unlink(missing_ok=True)
                raise NothingToPlace(
                    f"every placed water lost its density in the map "
                    f"recomputed from the model carrying it (round {k}), "
                    f"so no model was written.", a)
            written = _stage(mp, candidates, staged)
        if not settled:
            staged.unlink(missing_ok=True)
            raise NothingToPlace(
                f"the placed set still lost density after "
                f"{NEXT_MAP_ROUNDS_MAX} recomputed maps, so the last set was "
                f"never checked in a map computed from itself and no model "
                f"was written.", a)

    verdict = molprobity.verdict_for_write(str(mp), str(staged), run=gate,
                                           require=require_gate,
                                           copy=molprobity_copy)
    contacts = _water_contacts(verdict, written["placed"])
    if verdict.get("verdict") == molprobity.REFUSE:
        # The operation's own gate refused its write. That is returned, not
        # raised: the waters were applied to a staged copy, measured and
        # refused, which is the gate working, and a caller reading the
        # record sees `output` None beside the waters it would have placed.
        # The decision loop reports this as REFUSED_BY_OPERATION.
        staged.unlink(missing_ok=True)
        _why = (f"the MolProbity gate refused this write: "
                f"{verdict.get('why')}. NOTHING WAS PUBLISHED: the "
                f"candidate was staged, measured, refused and removed, so "
                f"{dest} does not exist.")
        refused = {
            "input": str(mp), "map": a["map"], "output": None,
            "state": "refused_by_its_molprobity_gate",
            "why": _why,
            "operations_applied": written["placed"],
            "waters_placed": 0,
            "waters_refused_with_the_write": len(written["placed"]),
            "molprobity": verdict,
            "molprobity_gate": verdict,
            "new_clash_contacts_naming_a_placed_water": contacts,
            "pruned_for_clashes": pruned,
            "inputs_unchanged": guard.verify_unchanged(),
        }
        rec_path = safe_destination(out, "placed_waters.json", guard)
        rec_path.write_text(json.dumps(refused, indent=2, default=str))
        refused["record"] = str(rec_path)
        return refused

    staged.replace(dest)

    record = {
        "input": str(mp),
        "map": a["map"],
        "output": str(dest),
        "waters_placed": len(written["placed"]),
        "candidates_before_the_clash_stage": len(a["candidates"]),
        "removed_by_the_clash_stage": len(pruned),
        **{k: written[k] for k in
           ("atoms_before", "atoms_after", "waters_before", "waters_after",
            "mmcif_categories", "mmcif_categories_lost",
            "mmcif_categories_gained", "chem_comp_declared",
            "water_asym_declared", "water_entity_declared")},
        "annotation_owed": _annotation_note(
            {"_chem_comp."} if written["chem_comp_declared"] else set()),
        "map_currency": a["map_currency"],
        "map_currency_declared_unverified":
            a["map_currency_declared_unverified"],
        "bars": a["bars"],
        "counts_by_class": a["counts_by_class"],
        # The lobes refused as metal-like, by site, for the question the
        # run leaves the depositor.
        "ion_suspect_sites": [
            {"position": c.get("position"),
             "peak_sigma": c.get("peak_sigma"),
             "nearest_modelled": c.get("nearest_modelled")}
            for c in (a.get("classified") or [])
            if c.get("class") == CLASS_ION_SUSPECT],
        "justified_only_by_disputed_residues":
            a.get("justified_only_by_disputed_residues"),
        "lobes_classified": a["lobes_classified"],
        "placed": written["placed"],
        "pruned_for_clashes": pruned,
        "clash_stage": {
            "ran": bool(prune_clashing and gate),
            "rounds": rounds,
            "max_rounds": prune_rounds,
            "what_it_is": (
                "the placed waters MolProbity named in a contact the input "
                "did not have, removed and the file re-staged. It uses that "
                "program because the classifier works on heavy atoms and the "
                "contacts are against hydrogens: measured on a solved "
                "structure, real waters sit as close as 2.53 Angstrom to a "
                "carbon while the clashing placed ones sat at 2.86 to 3.09, "
                "so no heavy-atom bar separates them"),
            "what_it_costs": (
                "THE MOLPROBITY GATE BELOW IS THEN A CONSISTENCY CHECK ON "
                "CLASHES AND NOT INDEPENDENT EVIDENCE ABOUT THEM, because the "
                "same program decided what to remove. Everything else the "
                "gate measures, and the wwPDB validation report afterwards, "
                "remain independent."
                if (prune_clashing and gate) else
                "nothing: the clash stage did not run, so the gate's verdict "
                "on clashes is independent of how the waters were chosen"),
        },
        "cap": a["cap"],
        "rule": a.get("rule") or rule_record(None),
        "placement_round": placement_round,
        "next_map": next_map,
        "molprobity_gate": verdict,
        "new_clash_contacts_naming_a_placed_water": contacts,
        "gate_coverage": (
            "The MolProbity gate compares clashscore and rotamer outliers "
            "across this write. BOTH ARE WEAK FOR THIS OPERATION AND THE "
            "REASON IS ARITHMETIC: clashscore is per 1000 atoms, so placing "
            f"{len(written['placed'])} atom(s) enlarges its denominator and "
            "the value can fall while a clash is added; and no water has a "
            "rotamer, so the rotamer term cannot move. The absolute count "
            "beside it, taken from the contact lines the program prints, is "
            "the quantity that carries this write. What refuses a clashing "
            "site before it is written at all is the per-site floor on the "
            "distance to any modelled atom, the van der Waals overlap test "
            "against everything this water does not hydrogen bond to, and "
            "then the clash stage above."),
        "species_assumption": SPECIES_ASSUMPTION,
        "inputs_unchanged": guard.verify_unchanged(),
        "what_this_does_not_establish": (
            "that the placed waters are real, or that the model is better. "
            "Nothing was refined: each water sits at its lobe's peak with a "
            "starting B and an occupancy of 1. R-free is not reported here "
            "and must not be used to judge this: a water adds parameters, and "
            "R-free can move in either direction whether or not the water is "
            "real, so neither direction shows that it is. The judge is the "
            "refinement that follows and the validation report after it."),
    }
    rec_path = safe_destination(out, "placed_waters.json", guard)
    rec_path.write_text(json.dumps(record, indent=2, default=str))
    record["inputs_unchanged"] = guard.verify_unchanged()
    rec_path.write_text(json.dumps(record, indent=2, default=str))
    record["record"] = str(rec_path)
    return record
