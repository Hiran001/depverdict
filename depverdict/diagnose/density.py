# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Density evidence at specific atoms.

Backbone angles, NCS agreement and validation percentiles are summaries, and
on a held-out benchmark NCS agreement carried no discriminating power. The
electron density is the experimental observation, and it is what a validation
flag is checked against here.

`assess` reads a residue's atoms in the 2mFo-DFc and mFo-DFc maps, in sigma,
and returns a verdict with a recommendation. The conditions are tested in
this order and the first that holds gives the verdict:

  no main-chain atom (N, CA, C, O, OXT)
      `no_atoms`.
  weakest main-chain atom below WEAK
      `backbone_not_in_density`. The reading does not separate a misplaced
      main chain from a disordered one.
  CB below WEAK in every conformer
      `sidechain_absent`. For a component with no CB the condition is that
      no side-chain atom reaches WEAK in any conformer.
  one or more side-chain atoms below WEAK
      `sidechain_partly_unsupported`. Each atom is judged on its own value,
      and the atoms listed are those of the conformer with the fewest below
      WEAK. Shortening a side chain leaves SEQRES unchanged and wwPDB does
      not flag it.
  weakest main-chain atom at or above ORDERED
      `well_ordered`. A flagged residue is real-space refined against the
      map; idealising its geometry moves the model out of density.
  otherwise
      `partially_ordered`.

The two side-chain verdicts do not apply to GLY. A note is added where
mFo-DFc reaches NEGATIVE on any atom, which contradicts an atom placed there,
where the mean B exceeds twice the model mean, where alternate conformations
differ in which side-chain atoms the map supports, and where the component
has no side-chain bond table.

Nothing here modifies a model. Each function returns a measurement and what
it implies.
"""
from __future__ import annotations
import math
import gemmi

# A canonical order for reporting, and nothing more. Which atoms the map
# supports, and how each is joined to the backbone, is decided over
# `SIDECHAIN_BONDS` below. The minimum over all side-chain atoms is not used
# for that, because the terminal atom is almost always the weakest: on one
# structure that minimum puts 47% of side chains below the bar, including
# ordinary lysines whose NZ is mobile at moderate resolution (median minimum
# 0.15 sigma across 88 copies), which is a property of lysine and not of the
# model.
SIDECHAIN_ORDER = {
    "ARG": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"],
    "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "GLN": ["CB", "CG", "CD", "OE1", "NE2"],
    "MET": ["CB", "CG", "SD", "CE"],
    "MSE": ["CB", "CG", "SE", "CE"],
    "ASP": ["CB", "CG", "OD1", "OD2"],
    "ASN": ["CB", "CG", "OD1", "ND2"],
    "LEU": ["CB", "CG", "CD1", "CD2"],
    "ILE": ["CB", "CG1", "CG2", "CD1"],
    "PHE": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "TRP": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "HIS": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "SER": ["CB", "OG"], "THR": ["CB", "OG1", "CG2"],
    "CYS": ["CB", "SG"], "VAL": ["CB", "CG1", "CG2"],
    "PRO": ["CB", "CG", "CD"], "ALA": ["CB"], "GLY": [],
}

# The side chain as a bond graph, not as a list.
#
# A list has one direction, so a routine walking it stops at the first weak
# atom and calls everything after it unsupported. ILE is the clear case: its
# atoms are CB, CG1, CG2, CD1, and CG2 is on the other branch from CD1. A weak
# CG2 says nothing about CD1, which is bonded to CG1.
#
# Rings are why these are edges and not parents. An aromatic ring is reachable
# from CB by two paths, so one weak ring atom does not separate the rest from
# the backbone, and a parent table would say it does. The closing bond is
# included in every ring below.
SIDECHAIN_BONDS = {
    "ARG": [("CB", "CG"), ("CG", "CD"), ("CD", "NE"), ("NE", "CZ"),
            ("CZ", "NH1"), ("CZ", "NH2")],
    "LYS": [("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")],
    "GLU": [("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2")],
    "GLN": [("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2")],
    "MET": [("CB", "CG"), ("CG", "SD"), ("SD", "CE")],
    "MSE": [("CB", "CG"), ("CG", "SE"), ("SE", "CE")],
    "ASP": [("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")],
    "ASN": [("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")],
    "LEU": [("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")],
    "ILE": [("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")],
    "PHE": [("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"),
            ("CD2", "CE2"), ("CE1", "CZ"), ("CE2", "CZ")],
    "TYR": [("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"),
            ("CD2", "CE2"), ("CE1", "CZ"), ("CE2", "CZ"), ("CZ", "OH")],
    "TRP": [("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "NE1"),
            ("NE1", "CE2"), ("CD2", "CE2"), ("CD2", "CE3"), ("CE2", "CZ2"),
            ("CE3", "CZ3"), ("CZ2", "CH2"), ("CZ3", "CH2")],
    "HIS": [("CB", "CG"), ("CG", "ND1"), ("CG", "CD2"), ("ND1", "CE1"),
            ("CD2", "NE2"), ("CE1", "NE2")],
    "SER": [("CB", "OG")],
    "THR": [("CB", "OG1"), ("CB", "CG2")],
    "CYS": [("CB", "SG")],
    "VAL": [("CB", "CG1"), ("CB", "CG2")],
    "PRO": [("CB", "CG"), ("CG", "CD")],
    "ALA": [],
    "GLY": [],
}

# 2mFo-DFc thresholds in sigma.
ORDERED = 1.2
WEAK = 0.6
# mFo-DFc threshold at which an atom is contradicted by the data.
NEGATIVE = -3.0
MAINCHAIN = {"N", "CA", "C", "O", "OXT"}



class MapNotCurrentForModel(ValueError):
    """The map's coefficients were shown to have been computed from other
    coordinates than the model's. The run's evidence cannot serve, so the
    scope is RUN_EVIDENCE (`depverdict.refusal`). A ValueError, as before,
    so a caller that catches ValueError still catches it."""
    scope = "RUN_EVIDENCE"

class UncheckedFrame(RuntimeError):
    """Raised when a map is sampled before its crystal frame is settled."""


class Maps:
    """2mFo-DFc and mFo-DFc, sampled in sigma units.

    Takes map coefficients, which every refinement program emits (REFMAC writes
    FWT/PHWT and DELFWT/PHDELWT). Maps are not computed from amplitudes here,
    because that requires bulk-solvent modelling and scaling, and an error in
    either would affect every value sampled.
    """

    def __init__(self, mtz_path: str, sample_rate: float = 3.0):
        self.path = mtz_path
        # Sampling is refused until the crystal frame has been
        # established: `at` raises `UncheckedFrame` unless
        # `assert_matches_model` or `declare_no_model_frame` has run. The
        # check is enforced inside the sampling call, so it holds for
        # every site that builds a Maps.
        self._frame_checked = False
        mtz = gemmi.read_mtz_file(mtz_path)
        labels = {c.label for c in mtz.columns}
        self.resolution = mtz.resolution_high()
        # The crystal frame the coefficients were computed in. A map of
        # another crystal samples at the right coordinates in the wrong
        # frame and returns plausible numbers for every atom, so the
        # frame is carried here and compared against the model by
        # assert_matches_model() before anything is sampled.
        self.cell = mtz.cell
        self.spacegroup = mtz.spacegroup

        # Every recognised pair is collected, not only the first match. A file
        # carrying coefficients for two datasets offers two valid pairs. The
        # first in the preference order is sampled, and the pair used and the
        # pairs declined are both recorded, so that the choice is visible in
        # the record.
        def pick(options):
            return [(f, p) for f, p in options if f in labels and p in labels]

        counts = {}
        for c in mtz.columns:
            counts[c.label] = counts.get(c.label, 0) + 1

        best_pairs = pick([("FWT", "PHWT"), ("2FOFCWT", "PH2FOFCWT"),
                           ("FWT", "PHIFWT"), ("2FOFCWT", "PHI2FOFCWT")])
        diff_pairs = pick([("DELFWT", "PHDELWT"), ("FOFCWT", "PHFOFCWT"),
                           ("DELFWT", "PHIDELWT")])
        if not best_pairs:
            raise ValueError(
                f"no 2mFo-DFc coefficients in {mtz_path}. Expected FWT/PHWT or "
                f"2FOFCWT/PH2FOFCWT. Found: {sorted(labels)}")
        best = best_pairs[0]
        diff = diff_pairs[0] if diff_pairs else None

        # A label that occurs twice names two columns, and which of them the
        # transform reads would decide every value sampled. The labels are
        # therefore counted, and a duplicated label among the pairs in use is
        # refused.
        ambiguous = sorted({lab for lab in (list(best) + list(diff or ()))
                            if counts.get(lab, 0) > 1})
        if ambiguous:
            raise ValueError(
                f"{mtz_path} carries more than one column for "
                f"{', '.join(ambiguous)}, so the coefficients to sample are "
                f"ambiguous and nothing was sampled. Which column is read "
                f"would decide every value in this assessment. Split the "
                f"datasets, or write an MTZ carrying one map per label.")

        self.best_labels, self.diff_labels = best, diff
        self.declined_best = [p for p in best_pairs[1:]]
        self.declined_diff = [p for p in diff_pairs[1:]]
        if self.declined_best:
            # Not a refusal: a second 2mFo-DFc pair is legitimate in a file
            # holding more than one map. It is recorded because the pair that
            # was not used cannot otherwise be recovered from the result.
            self.ambiguity_note = (
                "more than one 2mFo-DFc pair is present: "
                + "/".join(best) + " was sampled, "
                + "; ".join("/".join(p) for p in self.declined_best)
                + " was not")
        else:
            self.ambiguity_note = None

        self.best = mtz.transform_f_phi_to_map(*best, sample_rate=sample_rate)
        self._bm, self._bs = self._scale(self.best, "/".join(best), mtz_path)
        self.diff_refused = None
        if diff:
            self.diff = mtz.transform_f_phi_to_map(*diff, sample_rate=sample_rate)
            try:
                self._dm, self._ds = self._scale(self.diff, "/".join(diff),
                                                 mtz_path)
            except ValueError as exc:
                # The difference map is optional and is its own measurement,
                # so a degenerate one disables that measurement rather than
                # refusing the whole assessment. The refusal is recorded,
                # because a missing mFo-DFc column and a refused one are
                # different states and both end with worst_fofc_sigma unset.
                self.diff = None
                self.diff_refused = str(exc)
        else:
            self.diff = None

    @staticmethod
    def _scale(grid, label: str, mtz_path: str) -> tuple[float, float]:
        """The (mean, sd) that puts this map on the sigma scale, or refuse.

        Every value this module reports is (value - mean) / sd, so the sd is
        the unit. A map with no usable variance has no sigma scale, and
        substituting 1.0 for a zero sd would not supply one: every sampled
        value would become a fixed offset from the mean, passed to rules
        whose thresholds are in sigma, and a map of all-zero amplitudes
        would give every residue the verdict "not in density". Such a map is
        refused, as is one containing a non-finite value.
        """
        import numpy as _np
        arr = _np.asarray(grid.array)
        n_bad = int((~_np.isfinite(arr)).sum())
        if n_bad:
            raise ValueError(
                f"the map computed from {label} in {mtz_path} contains "
                f"{n_bad} non-finite value(s) of {arr.size}, so it cannot be "
                f"put on a sigma scale and nothing was sampled.")
        mean, sd = float(arr.mean()), float(arr.std())
        # sd is the only test needed: a constant array gives deviations of
        # exactly zero and so an sd of exactly zero. A nearly constant map
        # passes, with a tiny sd and correspondingly inflated sigma values.
        # No threshold is applied to it: this check covers the degenerate
        # case and not low contrast.
        if not math.isfinite(sd) or sd <= 0.0:
            raise ValueError(
                f"the map computed from {label} in {mtz_path} has no usable "
                f"variance (sd {sd!r} over {arr.size} points, range "
                f"{float(arr.min()):.6g} to {float(arr.max()):.6g}), so there "
                f"is no sigma scale to measure against and nothing was "
                f"sampled. Check that the coefficient columns carry "
                f"amplitudes and not a column of zeros.")
        return mean, sd

    def assert_matches_model(self, st, tol: float = 0.02,
                             model_path: str | None = None) -> dict:
        """Refuse a map that is not of this crystal.

        A map path alone carries no connection to a model. Sampling one
        crystal's coefficients at another crystal's coordinates returns a
        value for every atom and no error. The unit cell is compared edge
        by edge and angle by angle, and the space group by name where
        both carry one.

        `tol` is a fractional tolerance on each cell edge. The default of
        2% admits the rounding seen between a model header and the MTZ
        written from the same refinement. Each angle is compared to
        within 1.0 degree.
        """
        m = st.cell
        c = self.cell
        bad = []
        for name, a, b in (("a", m.a, c.a), ("b", m.b, c.b),
                           ("c", m.c, c.c)):
            if max(a, b) > 0 and abs(a - b) / max(a, b) > tol:
                bad.append(f"{name} {a:.2f} against {b:.2f}")
        for name, a, b in (("alpha", m.alpha, c.alpha),
                           ("beta", m.beta, c.beta),
                           ("gamma", m.gamma, c.gamma)):
            if abs(a - b) > 1.0:
                bad.append(f"{name} {a:.1f} against {b:.1f}")
        sg_model = getattr(st.find_spacegroup(), "hm", None)
        sg_map = getattr(self.spacegroup, "hm", None)
        if sg_model and sg_map and sg_model != sg_map:
            bad.append(f"space group {sg_model} against {sg_map}")
        if bad:
            raise ValueError(
                f"the map in {self.path} is not of this crystal: "
                + "; ".join(bad) + ". Nothing was sampled. A map of "
                f"another crystal returns a value at every atom and no "
                f"error, so this is checked before any density is read.")
        # THE MAP'S CURRENCY, where the model's path is known: whether
        # these coefficients were computed from these coordinates. A map
        # whose source model is identified and differs is refused; one
        # whose source cannot be identified is recorded and used.
        currency = None
        if model_path:
            from . import currency as _currency
            try:
                currency = _currency.map_currency(str(model_path),
                                                  str(self.path))
            except Exception as exc:                          # noqa: BLE001
                currency = {"verdict": (f"NOT MEASURED: the currency check "
                                        f"could not run: "
                                        f"{type(exc).__name__}: {exc}")}
            _cur = (currency.get("current") or {})
            if isinstance(_cur, dict) and _cur.get("value") is False:
                raise MapNotCurrentForModel(
                    f"the map in {self.path} was not computed from "
                    f"{model_path}: {currency.get('verdict')}. Nothing was "
                    f"sampled. A map of an earlier conformation returns a "
                    f"value at every atom and no error, so this is checked "
                    f"before any density is read.")
        self.currency = currency
        self._frame_checked = True
        return {"cell_model": [m.a, m.b, m.c, m.alpha, m.beta, m.gamma],
                "currency": (currency or {}).get("verdict"),
                "cell_map": [c.a, c.b, c.c, c.alpha, c.beta, c.gamma],
                "spacegroup_model": sg_model, "spacegroup_map": sg_map,
                "tolerance_fractional": tol}

    def declare_no_model_frame(self, reason: str) -> None:
        """Permit sampling where no model's crystal applies.

        This is the only alternative to the frame check. It requires a
        reason, which is stored as `no_model_frame_reason`. It applies
        where there is no model to compare against: measuring a map's
        own solvent, or building an empirical null from random
        positions.

        A caller that has a model calls `assert_matches_model` instead,
        because a value sampled in the wrong frame cannot be told from
        a correct one.
        """
        if not str(reason).strip():
            raise ValueError("a reason is required")
        self._frame_checked = True
        self.no_model_frame_reason = str(reason)

    def at(self, pos: gemmi.Position) -> tuple[float, float | None]:
        """(2mFo-DFc, mFo-DFc) in sigma at a point.

        Raises `UncheckedFrame` until either `assert_matches_model` has
        compared this map's crystal against a model, or
        `declare_no_model_frame` has recorded why no model applies.
        """
        if not self._frame_checked:
            raise UncheckedFrame(
                f"the map {self.path} has not been matched to a model, "
                "so sampling it would return a number for every "
                "position whether or not the map is of this crystal. "
                "Call assert_matches_model(st) first, or "
                "declare_no_model_frame(reason) where no model applies.")
        b = (self.best.interpolate_value(pos) - self._bm) / self._bs
        d = None
        if self.diff is not None:
            d = (self.diff.interpolate_value(pos) - self._dm) / self._ds
        return b, d


def residue_density(res: gemmi.Residue, maps: Maps) -> dict:
    """Per-atom density, split into main chain and side chain."""
    atoms = []
    for a in res:
        if a.element.name == "H":
            continue
        b, d = maps.at(a.pos)
        atoms.append({"atom": a.name, "b_iso": round(a.b_iso, 1),
                      "occ": round(a.occ, 2),
                      "map_2fofc_sigma": round(b, 2),
                      "map_fofc_sigma": round(d, 2) if d is not None else None,
                      "is_mainchain": a.name in MAINCHAIN})
    mc = [a for a in atoms if a["is_mainchain"]]
    sc = [a for a in atoms if not a["is_mainchain"]]
    f = lambda xs: (min(x["map_2fofc_sigma"] for x in xs) if xs else None)
    return {
        "residue": res.name, "seqid": res.seqid.num, "atoms": atoms,
        "mainchain_min_sigma": f(mc), "sidechain_min_sigma": f(sc),
        "mean_b": round(sum(a["b_iso"] for a in atoms) / len(atoms), 1) if atoms else None,
    }


def _conformers(res: gemmi.Residue) -> dict:
    """Side-chain atoms grouped by alternate conformation.

    An atom with a blank altloc belongs to every conformation, so each
    conformer is the blank atoms plus its own. A residue with no alternates
    has the single conformer "".

    Atoms are grouped by conformer before they are keyed by name. Keyed by
    name alone, one conformer's atom would overwrite another's and the verdict
    would depend on which row the file lists last: with ALA CB at 2.0 sigma in
    conformer A and 0.1 sigma in B, the order of the two rows would decide
    between well ordered and side chain absent.
    """
    blank = ("", " ", "\0")
    alts = sorted({a.altloc for a in res if a.altloc not in blank})
    if not alts:
        return {"": [a for a in res]}
    # Keyed upper-case. The evaluator's residue-name field is upper-cased
    # when the altloc is split off it, so a consumer looking a conformer up
    # by the evaluator's altloc searches for an upper-case key. Upper-casing
    # the key here lets a model written with a lower-case `label_alt_id` be
    # found by that lookup.
    return {al.upper(): [a for a in res
                         if a.altloc in blank or a.altloc == al]
            for al in alts}


def sidechain_support(res: gemmi.Residue, maps: Maps,
                      threshold: float = WEAK) -> dict:
    """Which side-chain atoms the map supports, per conformer, over the bonds.

    Returns observations, not an instruction. For each conformer: every
    heavy side-chain atom with its 2mFo-DFc value, whether it clears
    `threshold`, and whether it is joined to CB through supported atoms only.

    The connectivity is over `SIDECHAIN_BONDS`, so a weak atom bounds its own
    branch and no other, and a ring stays joined through its second path. A
    component with no bond table gets `bond_table = False` and every atom is
    reported with no connectivity claim (`joined_to_CB_through_density` is
    None).

    Atoms are read into a mapping keyed by name within each conformer and
    visited in the table's own order, so the order of rows in the coordinate
    file does not affect the result. A name occurring twice in one conformer
    is reported under `duplicate_atom_names`.
    """
    edges = SIDECHAIN_BONDS.get(res.name)
    out = {"residue": res.name, "threshold_sigma": threshold,
           "bond_table": edges is not None, "conformers": {}}
    for altloc, atoms in _conformers(res).items():
        rows, seen = {}, []
        for a in atoms:
            if a.element.name == "H" or a.name in MAINCHAIN:
                continue
            b, _d = maps.at(a.pos)
            if a.name in rows:
                seen.append(a.name)
            rows[a.name] = {"atom": a.name, "altloc": altloc,
                            "map_2fofc_sigma": round(b, 2),
                            "supported": bool(b >= threshold)}
        order = (SIDECHAIN_ORDER.get(res.name)
                 or sorted(rows))          # canonical, never the file's order
        listed = [n for n in order if n in rows]
        listed += sorted(n for n in rows if n not in order)
        reachable = set()
        if edges is not None and rows.get("CB", {}).get("supported"):
            adj = {}
            for x, y in edges:
                adj.setdefault(x, set()).add(y)
                adj.setdefault(y, set()).add(x)
            stack, reachable = ["CB"], {"CB"}
            while stack:
                cur = stack.pop()
                for nxt in sorted(adj.get(cur, ())):
                    if (nxt not in reachable and nxt in rows
                            and rows[nxt]["supported"]):
                        reachable.add(nxt)
                        stack.append(nxt)
        for n in listed:
            rows[n]["joined_to_CB_through_density"] = (
                n in reachable if edges is not None else None)
        unsupported = [n for n in listed if not rows[n]["supported"]]
        detached = [n for n in listed
                    if rows[n]["supported"] and edges is not None
                    and n not in reachable]
        out["conformers"][altloc] = {
            "atoms": [rows[n] for n in listed],
            "n_atoms": len(listed),
            # None where the component has no CB, which is a different fact
            # from a CB the map does not support. A nucleotide and an
            # unusual component both give None, so that an absent atom is
            # not read as an unsupported one.
            "cb_supported": (rows["CB"]["supported"] if "CB" in rows
                             else None),
            "any_atom_supported": any(rows[n]["supported"] for n in listed),
            "unsupported_atoms": unsupported,
            "supported_but_not_joined_to_CB": detached,
            "duplicate_atom_names": sorted(set(seen)),
        }
    return out


def assess(res: gemmi.Residue, maps: Maps, model_mean_b: float | None = None) -> dict:
    """What the density says about this residue.

    Returns a verdict and a recommendation with the measurement behind them.
    Nothing is applied here.
    """
    d = residue_density(res, maps)
    mc = d["mainchain_min_sigma"]
    support = sidechain_support(res, maps)
    confs = support["conformers"]
    has_sidechain = bool(SIDECHAIN_ORDER.get(res.name, ["x"]))
    # Summarised across conformers. A residue whose side chain is placed in
    # one conformation and not in another has a placed side chain, so the
    # summary takes the best-supported conformer and the per-conformer detail
    # is returned with it.
    cb_anywhere = any(c["cb_supported"] if c["cb_supported"] is not None
                      else c["any_atom_supported"]
                      for c in confs.values())
    unsupported = min((c["unsupported_atoms"] for c in confs.values()),
                      key=len, default=[])
    conformers_disagree = (
        len(confs) > 1
        and len({tuple(c["unsupported_atoms"]) for c in confs.values()}) > 1)

    neg = min((a["map_fofc_sigma"] for a in d["atoms"]
               if a["map_fofc_sigma"] is not None), default=None)
    b_flag = (model_mean_b is not None and d["mean_b"] is not None
              and d["mean_b"] > 2.0 * model_mean_b)

    if mc is None:
        verdict, action = "no_atoms", "nothing to assess"
    elif mc < WEAK:
        verdict = "backbone_not_in_density"
        action = ("The MAIN CHAIN is not supported by the map AT THESE "
                  "COORDINATES. That is a statement about where the atoms "
                  "currently sit, and it does not separate a misplaced main "
                  "chain from a disordered one: a backbone built into the "
                  "wrong density and a backbone with no density of its own "
                  "give the same reading here. Look at the region in the map "
                  "before deciding whether to rebuild it, move it or leave "
                  "it unmodelled.")
    elif has_sidechain and not cb_anywhere:
        verdict = "sidechain_absent"
        action = (f"Backbone is ordered ({mc:.1f} sigma) and no side-chain "
                  f"atom reaches {WEAK} sigma in any conformation present. "
                  f"Inspect the "
                  f"side chain in the map. Where the density genuinely stops "
                  f"at CA, modelling the side chain claims an observation the "
                  f"map does not carry, and straining the geometry to clear a "
                  f"flag on those atoms makes the model worse rather than "
                  f"better.")
    elif has_sidechain and unsupported:
        verdict = "sidechain_partly_unsupported"
        action = (f"{len(unsupported)} side-chain atom(s) below {WEAK} sigma: "
                  f"{', '.join(unsupported)}. The list is per atom and is "
                  f"taken over the side chain's bonds, so a weak atom bounds "
                  f"its own branch only and the other branch of an ILE, LEU, "
                  f"VAL or THR is reported on its own evidence. Inspect these "
                  f"atoms in the map. This measurement does not establish "
                  f"that they should be removed: a disordered terminal atom "
                  f"is normal at moderate resolution, and an atom in the "
                  f"wrong place reads the same way as one with no density. "
                  f"Where a conformation is genuinely unmodellable beyond an "
                  f"atom, SEQRES is unchanged by shortening it and wwPDB does "
                  f"not flag a shortened side chain.")
    elif mc >= ORDERED:
        verdict = "well_ordered"
        action = ("Ordered throughout. If flagged, real-space refine against the "
                  "density. Do NOT idealise the geometry: that pulls the model "
                  "out of density, which is how a cleared flag becomes a worse "
                  "model. Note that a well-ordered residue can still be a real "
                  "unusual conformation that should be left alone entirely.")
    else:
        verdict = "partially_ordered"
        action = ("Backbone present but weak. Real-space refine and re-measure; "
                  "treat any improvement in a validation metric as meaningless "
                  "unless the density fit improves with it.")

    notes = []
    if neg is not None and neg <= NEGATIVE:
        notes.append(f"difference density reaches {neg:.1f} sigma on at least one "
                     f"atom: the data actively contradicts an atom placed here.")
    if b_flag:
        notes.append(f"mean B {d['mean_b']} is more than twice the model mean "
                     f"({model_mean_b:.0f}): poorly determined region.")

    if conformers_disagree:
        notes.append(
            "the alternate conformations do not agree about which side-chain "
            "atoms the map supports, and each is reported separately under "
            "sidechain_support. The verdict above is the best-supported "
            "conformation.")
    if not support["bond_table"]:
        notes.append(
            f"no side-chain bond table for {res.name}, so each atom is "
            f"reported on its own density and no atom is called unsupported "
            f"on account of another.")

    return {**d, "verdict": verdict, "recommendation": action, "notes": notes,
            "sidechain_support": support,
            "unsupported_sidechain_atoms": unsupported,
            "conformers_disagree": conformers_disagree,
            "evidence": {"mainchain_min_sigma": mc,
                         "sidechain_min_sigma": d["sidechain_min_sigma"],
                         "worst_fofc_sigma": neg}}


def model_mean_b(st: gemmi.Structure) -> float:
    bs = [a.b_iso for ch in st[0] for r in ch for a in r if a.element.name != "H"]
    return sum(bs) / len(bs) if bs else 0.0
