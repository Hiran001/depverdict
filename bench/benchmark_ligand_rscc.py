#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the local ligand density measurement work, on real data?

The ligand density module promotes exactly one verdict to a blocker:
`unsupported`, a ligand that the map does not distinguish from empty solvent.
Every other verdict is reported as evidence for a person to weigh. The
measurement that licenses the blocker is therefore whether it separates a
deposited ligand from the same ligand placed where there is nothing.

Registered design. The two arms and the 1% bar were fixed before any entry
was fetched. The per-band floors were fixed later, before the code that
applies them was written. What was declared after the data was seen is marked
as such.

  Arm B, the one that licenses the blocker. For each deposited ligand, the
  local correlation and the per-atom verdict are computed in place, and then
  again after translating that same ligand into a solvent channel of the same
  crystal, found with a symmetry-aware neighbour search so that it is a real
  void and not a symmetry copy of a neighbour. The map is unchanged and only
  the ligand moves.

    pass    <= 1% of ligands in place come back `unsupported`, counted on that
            verdict alone, and no size band's detection rate below its
            registered floor. A false `unsupported` on a real ligand is a
            blocker raised against correct work, so it is the primary half.
    fail    anything else, reported as a fail, with a non-zero exit status.

  Two confounds in Arm B, both measured, neither removable within this
  design.

    The displacement half is shape matched to its own null: the null places
    this ligand's shape at random empty positions, and the positives are the
    same shape displaced into an empty position. So it measures specificity
    against empty space and little else, and a high detection rate is partly
    the arithmetic of the design. Detection is therefore a regression floor
    here and not a result.

    The false-blocker half assumes a deposited ligand is really present, while
    the model measured is a PDB-REDO re-refinement that may have refined it
    out. Measured: 14 of 543 in-place ligands have a mean B above their own
    entry's maximum polymer B, ten of them in one entry where all ten ligands
    sit at an identical B of 238.3 against a polymer maximum of 109.4. The rate
    is therefore reported twice, over all ligands and over those the
    re-refinement did not abandon, and neither figure is quoted alone. The
    second rate was declared after the data was seen. The pass criterion uses
    the first.

  Arm A, rank agreement with an independent measure. The wwPDB validation
  report carries an RSCC per residue, computed by the archive from the
  deposited data. The local value is computed on the PDB-REDO re-refinement of
  the same entry, because that is the only source of map coefficients that can
  be had without computing maps from amplitudes, which this package does not
  do (an error in bulk-solvent correction or scaling would carry into every
  judgement made from the map).

    Confound, registered before the result: the two numbers describe slightly
    different models. PDB-REDO re-refines, so a ligand can genuinely fit its
    re-refined position better than its deposited one. Disagreement therefore
    has two possible causes and this arm cannot separate them. It is reported
    as a rank correlation and read as "the instrument is not measuring
    something unrelated", never as calibration. No threshold on the local RSCC
    is set from it.

  Both arms are reported whatever their outcome.

  python bench/benchmark_ligand_rscc.py [--max-entries N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import random
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemmi                                                      # noqa: E402
from depverdict.diagnose.density import Maps                        # noqa: E402
from depverdict.diagnose.valreport import ValidationReport          # noqa: E402
from depverdict.ligand import density as dens                       # noqa: E402
from depverdict.ligand import inventory as inv                      # noqa: E402

CACHE = ROOT / "bench" / "redo"
REPORTS = ROOT / "bench" / "reports"
OUT = ROOT / "bench" / "ligand_rscc.json"
UA = {"User-Agent": "depverdict-benchmark/0.1 (research tooling)"}

from provenance import snapshot, stamp          # noqa: E402

# The code this run executes is digested at the start. A digest read at the
# end would record an edit made during the run as the code that produced the
# result.
SOURCE_DIGESTS = snapshot([
    ROOT / "bench" / "benchmark_ligand_rscc.py",
    ROOT / "depverdict" / "ligand" / "density.py",
    ROOT / "depverdict" / "ligand" / "report.py",
    ROOT / "depverdict" / "ligand" / "inventory.py",
    ROOT / "depverdict" / "diagnose" / "density.py"])

SEED = 20261007
VOID_CLEARANCE = 6.0        # Angstrom to the nearest atom of any symmetry copy
MIN_LIGAND_ATOMS = 6        # below this a "ligand" is an ion or a fragment
PASS_SENSITIVITY = 0.95
PASS_FALSE_BLOCKER = 0.01

# The criteria below were registered in writing before the code that applies
# them was written.
#
# The null is "this ligand's shape in this map's empty space". The Arm B
# positives are "this ligand's shape displaced into empty space". Those are
# close to the same distribution by construction, so a displaced ligand lands
# in the middle of its own null and is caught, and a high sensitivity is the
# arithmetic of the design rather than evidence that the rule discriminates.
# The criteria are ranked accordingly:
#
#   PRIMARY   false-blocker rate <= PASS_FALSE_BLOCKER on real ligands in
#             place. The shape-matched null has a heavier tail than a binomial
#             one, which can only raise this rate, so it is the half that can
#             fail.
#   FLOOR     per-band sensitivity must not fall below what the binomial null
#             achieved. This is a regression guard, not a result.
#   MECHANISM the dispersion ratio, measured in empty space alone, with no
#             displaced ligand and no verdict in it.
#
# The 0.95 sensitivity target (PASS_SENSITIVITY) is computed and printed,
# labelled as the demoted criterion. It is not part of the pass condition.
#
# Verdicts outside the blocker set. A ligand whose count test does not
# separate it from solvent and whose magnitude test does separate it reaches
# `evidence_conflicting` rather than `unsupported`, so it is reported and is
# not blocked. The ground is the meaning of the severity: a BLOCKER refuses a
# deposition, and two measurements pointing opposite ways have not decided.
# No figure from either arm is the reason, and neither arm adjudicates the
# rule.
#
# Registered prediction for that rule: neither headline figure moves. A
# displaced ligand sits in verified empty space by construction, so its mean
# density is the null's mean and the magnitude test cannot separate it. The
# one in-place ligand called `unsupported` has a magnitude p of 0.27243, above
# the 0.05 it would need, so it stays `unsupported`. A false-blocker rate that
# improved would mean the rule acts for a reason other than the one stated,
# and would be a warning rather than a result.
#
# The floors are the per-band sensitivities the binomial null achieved, each
# with the k of n it was measured on. A floor is the lower bound of the 95%
# interval of that measurement and not its point estimate: two of the point
# estimates are exactly 1.000, from 20 of 20 and 12 of 12, and an interval
# cannot sit above 1.000, so a comparison against the point could not pass. A
# band has regressed only if its own upper bound is below the floor, which
# separates a band that is worse from a floor that was not measured that
# precisely.
SENSITIVITY_FLOOR_SOURCE = {
    "6-12": (55, 56), "13-20": (20, 20), "21-30": (21, 24), "31+": (12, 12),
}


def _wilson_bounds(k, n, z=1.96):
    import math
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


SENSITIVITY_FLOOR = {
    k: round(_wilson_bounds(a, b)[0], 4)
    for k, (a, b) in SENSITIVITY_FLOOR_SOURCE.items()
}
SENSITIVITY_FLOOR_POINT = {
    k: round(a / b, 4) for k, (a, b) in SENSITIVITY_FLOOR_SOURCE.items()
}

# The registered falsification bar for the over-dispersion mechanism, fixed
# before the first run with the shape-matched null. If the median dispersion
# over real ligands is at or below 1.0, or the lower quartile is, the binomial
# is adequate and the mechanism is REFUTED, whatever the sensitivity.
DISPERSION_SUPPORTS_MECHANISM = 1.0
# A cap per entry, reported with every count it affects. An entry with many
# copies of one component would otherwise dominate a per-ligand rate, and
# copies within one entry are not independent observations.
MAX_LIGANDS_PER_ENTRY = 40
# Size bins. The pass criterion applies to every bin, because sensitivity
# depends on ligand size and a pooled figure can conceal a failing band.
SIZE_BINS = ((6, 12), (13, 20), (21, 30), (31, 10_000))
# Below this the archive's own measure says the ligand is not well fitted. The
# correlation is recomputed over that stratum, because agreement on ligands
# that both measures call well fitted does not test the measure where its
# answer matters.
HARD_CUTOFF = 0.90


def fetch(url: str, dest: pathlib.Path) -> pathlib.Path | None:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        if len(data) < 1000:
            return None
        dest.write_bytes(data)
        return dest
    except Exception:
        return None


def entry_ids() -> list:
    """Entry ids from the cached validation reports, so Arm A has a reference."""
    ids = sorted(p.stem.replace(".xml", "").upper()
                 for p in REPORTS.glob("*.xml.gz"))
    return ids


def find_void_for(st, ns, rng, inst, clearance: float = VOID_CLEARANCE,
                  tries: int = 6000):
    """A translation putting every atom of `inst` at least `clearance` from
    every atom of every symmetry copy.

    The condition is tested on every atom and not on the centroid alone. A
    centroid test does not hold for anything longer than the clearance
    radius: a 43-atom haem spans about 14 A, so a centroid 6 A from the
    protein can leave part of the ligand inside the protein.
    tests/make_ligand_fixture.py applies the same per-atom condition.

    Symmetry copies are included because a crystallographic map is periodic:
    a point outside the model's bounding box is usually on a neighbouring
    molecule rather than in solvent.
    """
    cx, cy, cz = inst.centroid
    rel = [(at.x - cx, at.y - cy, at.z - cz) for at in inst.heavy]
    for _ in range(tries):
        t = dens.random_cell_position(rng, st.cell)
        ok = True
        for dx, dy, dz in rel:
            q = gemmi.Position(t.x + dx, t.y + dy, t.z + dz)
            for mark in ns.find_atoms(q, "\0", radius=clearance):
                cra = mark.to_cra(st[0])
                if st.cell.find_nearest_pbc_image(
                        q, cra.atom.pos, mark.image_idx).dist() < clearance:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return t
    return None


def displaced_structure(st, instance, target: gemmi.Position):
    """A copy of `st` with one ligand translated to `target`. Rigid, no rotation."""
    new = st.clone()
    cx, cy, cz = instance.centroid
    tx, ty, tz = target.x - cx, target.y - cy, target.z - cz
    for ch in new[0]:
        if ch.name != instance.chain:
            continue
        for res in ch:
            if res.seqid.num != instance.seqid or res.name != instance.code:
                continue
            for atom in res:
                atom.pos = gemmi.Position(atom.pos.x + tx, atom.pos.y + ty,
                                          atom.pos.z + tz)
    return new


def spearman(xs: list, ys: list) -> float | None:
    n = len(xs)
    if n < 8:
        return None

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    return round(num / (dx * dy), 4) if dx and dy else None


def report_rscc(entry: str) -> dict:
    """ligand key -> RSCC from the wwPDB validation report, if present."""
    p = REPORTS / f"{entry.lower()}.xml.gz"
    if not p.is_file():
        return {}
    try:
        v = ValidationReport(str(p))
    except Exception:
        return {}
    out = {}
    for r in v.residues():
        if r.get("rscc") is None:
            continue
        out[(str(r.get("chain", "")), r.get("resnum"),
             (r.get("resname") or "").upper())] = r["rscc"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-entries", type=int, default=15,
                    help="entries fetched from PDB-REDO. Every number is "
                         "reported with this n: a capped scan is a lower "
                         "bound, not a total.")
    ap.add_argument("--clearance", type=float, default=VOID_CLEARANCE)
    a = ap.parse_args()

    rng = random.Random(SEED)
    ids = entry_ids()
    rng.shuffle(ids)

    in_place, displaced, paired = [], [], []
    per_entry, done, skipped_total = [], 0, 0
    t0 = time.time()

    for entry in ids:
        if done >= a.max_entries:
            break
        low = entry.lower()
        cif = fetch(f"https://pdb-redo.eu/db/{entry}/{low}_final.cif",
                    CACHE / f"{low}_final.cif")
        mtz = fetch(f"https://pdb-redo.eu/db/{entry}/{low}_final.mtz",
                    CACHE / f"{low}_final.mtz")
        if not cif or not mtz:
            continue
        try:
            st = gemmi.read_structure(str(cif))
            st.setup_entities()
            maps = Maps(str(mtz))
        except Exception:
            continue
        ligands = [i for i in inv.inventory(st) if i.n_heavy >= MIN_LIGAND_ATOMS]
        if not ligands:
            continue
        n_available = len(ligands)
        if n_available > MAX_LIGANDS_PER_ENTRY:
            ligands = rng.sample(ligands, MAX_LIGANDS_PER_ENTRY)
        skipped_total += n_available - len(ligands)
        done += 1
        try:
            # The map is compared with this entry's model before anything
            # is sampled, as the package's own ligand assessment does
            # (`depverdict.ligand.assess`): cell and space group, and, with
            # the model's path, whether the coefficients can be shown to
            # come from other coordinates. A refusal is recorded as this
            # entry's error and nothing in it is judged. The displaced
            # copies below are clones of this model and keep its cell and
            # space group, so the frame established here holds for them.
            frame = maps.assert_matches_model(st, model_path=str(cif))
            calc = dens.calculated_map(st, maps.best, maps.resolution)
            base = dens.residue_baseline(st, maps, calc)
            solvent = dens.solvent_baseline(st, maps)
            # One EmptySpace per entry, passed to both the in-place and the
            # displaced assessment. The null is a property of this map's empty
            # space and of the ligand's shape, not of where the copy under test
            # sits, so giving the two assessments different nulls would make
            # their verdicts incomparable.
            empty = dens.EmptySpace(st)
        except Exception as e:
            per_entry.append({"entry": entry, "error": f"{type(e).__name__}: {e}"})
            continue
        thr, p_solvent, thr_how = dens.atom_threshold(solvent)
        # The entry's own polymer B maximum, so that a ligand the
        # re-refinement abandoned is identified without an absolute B
        # cut-off.
        poly_b = [a.b_iso for ch in st[0] for res in ch for a in res
                  if a.element.name != "H"
                  and gemmi.find_tabulated_residue(res.name) is not None
                  and gemmi.find_tabulated_residue(res.name).is_amino_acid()]
        polymer_max_b = max(poly_b) if len(poly_b) >= 100 else None

        ref = report_rscc(entry)
        ns = gemmi.NeighborSearch(st[0], st.cell, a.clearance + 1.0).populate()

        rows, n_voids = [], 0
        for lig in ligands:
            try:
                here = dens.assess_instance(lig, st, maps, calc, base,
                                            solvent, empty)
            except Exception:
                continue
            mean_b = (sum(a.b_iso for a in lig.heavy) / lig.n_heavy
                      if lig.n_heavy else None)
            in_place.append({"entry": entry, "ligand": lig.key,
                             "code": lig.code, "rscc": here["rscc"],
                             "verdict": here["verdict"],
                             "mean_b": round(mean_b, 1) if mean_b else None,
                             "entry_polymer_max_b": (round(polymer_max_b, 1)
                                                     if polymer_max_b else None),
                             "b_above_entry_polymer_max": bool(
                                 mean_b is not None and polymer_max_b is not None
                                 and mean_b > polymer_max_b),
                             "mean_2fofc_sigma": here.get("mean_2fofc_sigma"),
                             "magnitude_p": (here.get("magnitude_test") or {}
                                             ).get("p_value"),
                             "blocker_decided_by": here.get("blocker_decided_by"),
                             "n_heavy": lig.n_heavy,
                             "n_above_threshold":
                                 len(here.get("atoms_above_threshold", [])),
                             "solvent_p_value":
                                 (here.get("solvent_test") or {}).get("p_value"),
                             "null_method":
                                 (here.get("solvent_test") or {}).get("method"),
                             "null_dispersion":
                                 (here.get("solvent_cluster_null") or {})
                                 .get("dispersion"),
                             "null_mean":
                                 (here.get("solvent_cluster_null") or {})
                                 .get("mean"),
                             "null_placements":
                                 (here.get("solvent_cluster_null") or {})
                                 .get("placements")})
            key = (lig.chain, lig.seqid, lig.code.upper())
            if key in ref and here["rscc"] is not None:
                paired.append({"entry": entry, "ligand": lig.key,
                               "local": here["rscc"], "wwpdb": ref[key]})
            # Every atom of the displaced copy must be in empty space, not only
            # its centroid. A ligand that still overlaps the protein does not
            # test the no-density case.
            void = find_void_for(st, ns, rng, lig, a.clearance)
            if void is None:
                rows.append(lig.key)
                continue
            n_voids += 1
            moved = displaced_structure(st, lig, void)
            try:
                mcalc = dens.calculated_map(moved, maps.best, maps.resolution)
                minst = [i for i in inv.inventory(moved)
                         if i.key == lig.key][0]
                there = dens.assess_instance(minst, moved, maps, mcalc, base,
                                             solvent, empty)
            except Exception:
                there = None
            if there is not None:
                displaced.append({
                    "entry": entry, "ligand": lig.key, "code": lig.code,
                    "rscc": there["rscc"], "verdict": there["verdict"],
                    "n_heavy": lig.n_heavy,
                    "n_above_threshold":
                        len(there.get("atoms_above_threshold", [])),
                    "solvent_p_value":
                        (there.get("solvent_test") or {}).get("p_value"),
                    "null_method":
                        (there.get("solvent_test") or {}).get("method"),
                    "null_dispersion":
                        (there.get("solvent_cluster_null") or {})
                        .get("dispersion")})
            rows.append(lig.key)
        per_entry.append({
            "entry": entry, "resolution": round(maps.resolution, 2),
            "map_frame": frame,
            "n_ligands": len(rows), "n_ligands_available": n_available,
            "ligands_capped_at": MAX_LIGANDS_PER_ENTRY,
            "n_displaced_into_verified_voids": n_voids,
            "baseline_median": base.get("median"),
            "solvent_threshold_sigma": round(thr, 3),
            "solvent_threshold_source": thr_how,
            "solvent_exceedance_p": p_solvent,
            "solvent_q99": solvent.get("q99"),
            "empty_space_origins": len(empty.origins),
            "empty_space_usable": empty.usable,
            "solvent_p_above_constant": solvent.get("p_above_weak_constant")})

    def med(vals):
        v = sorted(x for x in vals if x is not None)
        return round(v[len(v) // 2], 4) if v else None

    # Only `unsupported` counts as a catch. `ligand/report.py` promotes that
    # verdict to a BLOCKER and no other, and `atoms_absent` emits no finding
    # at any severity, so counting it as a catch would overstate the
    # sensitivity of the blocker.
    BLOCKER_VERDICT = "unsupported"
    n_disp = len(displaced)
    caught = sum(1 for d in displaced if d["verdict"] == BLOCKER_VERDICT)
    n_place = len(in_place)
    false_blockers = [x for x in in_place
                      if x["verdict"] == BLOCKER_VERDICT]

    sens = caught / n_disp if n_disp else None
    fb = len(false_blockers) / n_place if n_place else None

    def _bin_label(n):
        for lo, hi in SIZE_BINS:
            if lo <= n <= hi:
                return f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        return "other"

    by_size, by_entry = {}, {}
    for d in displaced:
        for key, store in ((_bin_label(d["n_heavy"]), by_size),
                           (d["entry"], by_entry)):
            rec = store.setdefault(key, {"n": 0, "caught": 0})
            rec["n"] += 1
            rec["caught"] += int(d["verdict"] == BLOCKER_VERDICT)
    def wilson(k, n, z=1.96):
        """95% Wilson interval on a proportion.

        Reported with every band because the bands are small. In a band of
        24, 0.875 and 0.9583 are 21 and 23 of 24, and their intervals overlap
        over most of their width.
        """
        import math
        if n == 0:
            return [None, None]
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]

    for store in (by_size, by_entry):
        for rec in store.values():
            rec["sensitivity"] = round(rec["caught"] / rec["n"], 4)
            rec["ci95"] = wilson(rec["caught"], rec["n"])

    # Declared post hoc, not pre-registered. The false-blocker denominator
    # assumes every in-place ligand is present. These models are PDB-REDO
    # re-refinements, and when PDB-REDO judges a ligand unsupported it
    # inflates its B factor. All ten ligands in 1BVR sit at exactly B = 238.3
    # with zero spread, against an entry polymer maximum of 109.4, and the one
    # ligand called `unsupported` among 543 in place is one of them. Calling
    # such a ligand `unsupported` agrees with the re-refinement, so a second
    # rate is computed over the ligands it did not abandon.
    #
    # The rule uses the entry's own polymer B distribution, so no absolute
    # cut-off is borrowed, and it is applied to every ligand. Both rates are
    # always reported and neither is quoted alone. The primary criterion stays
    # the rate over all in-place ligands.
    abandoned = [x for x in in_place if x.get("b_above_entry_polymer_max")]
    kept = [x for x in in_place if not x.get("b_above_entry_polymer_max")]
    fb_kept = [x for x in kept if x["verdict"] == BLOCKER_VERDICT]
    fb_rate_kept = (len(fb_kept) / len(kept)) if kept else None

    fb_by_size = {}
    for x in in_place:
        rec = fb_by_size.setdefault(_bin_label(x["n_heavy"]),
                                    {"n": 0, "false_blockers": 0})
        rec["n"] += 1
        rec["false_blockers"] += int(x["verdict"] == BLOCKER_VERDICT)
    for rec in fb_by_size.values():
        rec["rate"] = round(rec["false_blockers"] / rec["n"], 4)

    # The criterion applies to every size bin, not the pooled figure. A bin
    # with too few ligands to judge is reported as underpowered and is left
    # out of the judgement.
    MIN_PER_BIN = 5
    judged = {k: v for k, v in by_size.items() if v["n"] >= MIN_PER_BIN}
    underpowered = {k: v for k, v in by_size.items() if v["n"] < MIN_PER_BIN}
    worst_bin = (min(judged.items(), key=lambda kv: kv[1]["sensitivity"])
                 if judged else None)

    # The demoted criterion: computed and reported, not part of the pass
    # condition.
    target_met = bool(
        judged
        and all(v["sensitivity"] >= PASS_SENSITIVITY for v in judged.values()))

    # The regression guard. A band with no registered floor cannot regress
    # and is not judged here. The comparison is interval based: a band has
    # regressed only if its 95% upper bound is below the floor. The floors
    # were measured on 112 ligands in all, so a point comparison against a run
    # of another size would count sampling noise as a regression, and a point
    # of 1.000 from 20 of 20 is one any later measurement can fall below. The
    # point comparison is recorded beside the interval one.
    #
    # The interval form was registered after a run had been scored on the
    # point form, and it was not applied to that run's verdict.
    regressions = {k: {"now": v["sensitivity"], "ci95": v["ci95"],
                       "floor": SENSITIVITY_FLOOR[k]}
                   for k, v in judged.items()
                   if k in SENSITIVITY_FLOOR
                   and v["ci95"][1] is not None
                   and v["ci95"][1] < SENSITIVITY_FLOOR[k]}
    regressions_point = {k: {"now": v["sensitivity"],
                             "floor": SENSITIVITY_FLOOR[k]}
                         for k, v in judged.items()
                         if k in SENSITIVITY_FLOOR
                         and v["sensitivity"] < SENSITIVITY_FLOOR[k]}

    # The mechanism, measured in empty space alone.
    disp = sorted(x["null_dispersion"] for x in in_place
                  if x.get("null_dispersion") is not None)
    def _q(vals, f):
        return round(vals[min(len(vals) - 1, int(f * (len(vals) - 1)))], 3) \
            if vals else None
    n_empirical = sum(1 for x in in_place
                      if (x.get("null_method") or "").startswith("empirical"))
    n_binomial = sum(1 for x in in_place
                     if (x.get("null_method") or "").startswith("binomial"))
    disp_median, disp_q25 = _q(disp, 0.5), _q(disp, 0.25)
    mechanism = ("not measurable, no ligand got an empirical null"
                 if not disp else
                 ("supported" if (disp_median > DISPERSION_SUPPORTS_MECHANISM
                                  and disp_q25 > DISPERSION_SUPPORTS_MECHANISM)
                  else "REFUTED"))

    # PRIMARY criterion: the false-blocker rate, plus no regression.
    arm_b_pass = bool(n_place and fb is not None
                      and fb <= PASS_FALSE_BLOCKER
                      and not regressions)

    # A band whose 95% lower bound does not exceed the registered floor
    # cannot distinguish the shape-matched null from the binomial one. Its
    # record says so beside the sensitivity, so that a small band is not read
    # as a measurement of the difference.
    for k, v in by_size.items():
        floor = SENSITIVITY_FLOOR.get(k)
        lo, hi = v["ci95"]
        v["can_discriminate_from_floor"] = bool(
            floor is not None and lo is not None and lo > floor)
        v["note"] = ("the interval still contains the registered floor, so "
                     "this band cannot tell the new rule from the old one"
                     if floor is not None and lo is not None and lo <= floor
                     else "")

    rho = spearman([p["local"] for p in paired], [p["wwpdb"] for p in paired])
    hard = [p for p in paired if p["wwpdb"] < HARD_CUTOFF]
    rho_hard = spearman([p["local"] for p in hard], [p["wwpdb"] for p in hard])

    result = {
        # Provenance: the command, the versions, and the digests of the code
        # run and of every file read. Entry names alone do not identify the
        # bytes measured, and without the versions a later run that disagrees
        # cannot be told apart from a changed dependency.
        "provenance": stamp(
            source_digests=SOURCE_DIGESTS,
            inputs=sorted(str(q) for e in per_entry
                          for q in (CACHE / f"{e['entry'].lower()}_final.cif",
                                    CACHE / f"{e['entry'].lower()}_final.mtz")),
            extra={"entries": [e["entry"] for e in per_entry],
                   "max_ligands_per_entry": MAX_LIGANDS_PER_ENTRY,
                   "seed": SEED}),
        "seed": SEED,
        "entries_used": done,
        "entries_requested": a.max_entries,
        "entries_available_as_reports": len(ids),
        "seconds": round(time.time() - t0, 1),
        "clearance_A": a.clearance,
        "min_ligand_heavy_atoms": MIN_LIGAND_ATOMS,
        "max_ligands_per_entry": MAX_LIGANDS_PER_ENTRY,
        "ligands_skipped_by_cap": skipped_total,
        "arm_b_displacement": {
            "blocker_verdict": BLOCKER_VERDICT,
            "what_counts_as_a_catch": (
                "ONLY the verdict that ligand/report.py promotes to a BLOCKER. "
                "atoms_absent emits no finding at any severity and is not a "
                "detection."),
            "n_in_place": n_place,
            "n_displaced": n_disp,
            "median_rscc_in_place": med([x["rscc"] for x in in_place]),
            "median_rscc_displaced": med([d["rscc"] for d in displaced]),
            "displaced_blocked": caught,
            "sensitivity_pooled": round(sens, 4) if sens is not None else None,
            "sensitivity_by_size": by_size,
            "sensitivity_by_entry": by_entry,
            "size_bins_underpowered": underpowered,
            "min_per_bin_to_judge": MIN_PER_BIN,
            "worst_judged_bin": ({"bin": worst_bin[0], **worst_bin[1]}
                                 if worst_bin else None),
            "in_place_called_unsupported": len(false_blockers),
            "false_blocker_rate": round(fb, 4) if fb is not None else None,
            "false_blocker_rate_excluding_abandoned": (
                round(fb_rate_kept, 4) if fb_rate_kept is not None else None),
            "n_abandoned_by_re_refinement": len(abandoned),
            "abandoned_rule": (
                "mean ligand B above the entry's own MAXIMUM polymer B. "
                "PDB-REDO inflates B when it judges a ligand unsupported, so "
                "agreement with it would be counted as a false blocker. "
                "DECLARED POST-HOC, derived from 1BVR, applied uniformly. "
                "Both rates are reported and the PRIMARY criterion remains "
                "the rate over ALL in-place ligands."),
            "abandoned": [{k: v for k, v in x.items()
                           if k in ("entry", "ligand", "code", "mean_b",
                                    "entry_polymer_max_b", "verdict", "rscc")}
                          for x in abandoned],
            "false_blocker_rate_by_size": fb_by_size,
            "false_blockers": false_blockers[:10],
            "pre_registered_pass": arm_b_pass,
            "pre_registered_criterion": (
                f"PRIMARY is false-blocker rate <= "
                f"{PASS_FALSE_BLOCKER} on real ligands in place, counted on "
                f"{BLOCKER_VERDICT} alone, AND no size band below its "
                f"registered sensitivity floor {SENSITIVITY_FLOOR}. "
                f"Displacement sensitivity is a regression floor, not a "
                f"result: the null is this ligand's shape in empty space and "
                f"the displaced positives are the same shape in empty space, "
                f"so a high value is the arithmetic of the design. Registered "
                f"in writing before this code was written."),
            "sensitivity_regressions_below_floor": regressions,
            "sensitivity_below_floor_on_the_point_estimate": regressions_point,
            "regression_rule": (
                "A band has regressed only if its 95% UPPER bound "
                "is below the registered floor. The point comparison is still "
                "reported alongside it, because a point comparison across "
                "different sample sizes is what makes the guard fire on "
                "noise."),
            "sensitivity_floor_registered": SENSITIVITY_FLOOR,
            "sensitivity_floor_source_k_of_n": SENSITIVITY_FLOOR_SOURCE,
            "sensitivity_floor_point_estimates": SENSITIVITY_FLOOR_POINT,
            "sensitivity_floor_rule": (
                "the floor is the LOWER bound of the 95% interval of what the "
                "binomial rule achieved, with the k of n it came from. The "
                "point estimates are kept beside it: two of them are exactly "
                "1.000, from 20 of 20 and 12 of 12, and comparing an interval "
                "against those could never pass."),
            "demoted_criterion_sensitivity_target": PASS_SENSITIVITY,
            "demoted_criterion_met": target_met,
            "demoted_criterion_note": (
                "Computed and reported, and NOT the pass condition. The null "
                "is shape matched to the positives, so this arm is easy by "
                "construction and meeting the target is not evidence that the "
                "rule discriminates."),
            "mechanism_over_dispersion": {
                "verdict": mechanism,
                "bar": (f"median AND lower quartile of the dispersion ratio "
                        f"> {DISPERSION_SUPPORTS_MECHANISM}, registered before "
                        f"the first run of this null"),
                "n_with_empirical_null": n_empirical,
                "n_fell_back_to_binomial": n_binomial,
                "dispersion_median": disp_median,
                "dispersion_q25": disp_q25,
                "dispersion_q75": _q(disp, 0.75),
                "dispersion_min": disp[0] if disp else None,
                "dispersion_max": disp[-1] if disp else None,
                "what_it_is": (
                    "var(k) / (n p (1-p)) over placements of this ligand's own "
                    "shape at random empty positions, where p is the per-point "
                    "exceedance measured on the same placements. Computed from "
                    "empty space alone: no displaced ligand, no in-place "
                    "ligand and no verdict enter it, so it cannot be circular "
                    "with either arm."),
                "interpretation_near_one": (
                    "A ratio at about 1 means the binomial is adequate and "
                    "spatial correlation does not account for the difference "
                    "between the two rules."),
            },
            "verdict_counts_in_place": _counts(in_place),
            "verdict_counts_displaced": _counts(displaced),
            "rows_in_place": in_place,
            "rows_displaced": displaced,
        },
        "arm_a_rank_agreement": {
            "n_paired_ligands": len(paired),
            "spearman_local_vs_wwpdb": rho,
            "spearman_excluding_well_fitted": rho_hard,
            "n_excluding_well_fitted": len(hard),
            "well_fitted_cutoff_wwpdb_rscc": HARD_CUTOFF,
            "spread_local": _spread([p["local"] for p in paired]),
            "spread_wwpdb": _spread([p["wwpdb"] for p in paired]),
            "confound": ("The local value is computed on the PDB-REDO "
                         "re-refinement and the wwPDB value on the deposited "
                         "model. Disagreement has two possible causes and this "
                         "arm cannot separate them. No threshold is set from "
                         "it."),
            "range_restriction": (
                "Both measures are compressed against their ceiling: most "
                "deposited ligands fit well, so most of the pairs sit in a "
                "narrow high band and a rank correlation over them is mostly "
                "ranking noise. The spreads are reported so a reader can see "
                "how much of the scale is actually in use, and the correlation "
                "is recomputed over the ligands that are NOT well fitted by "
                "the archive's own measure, which is the stratum where the "
                "question is real."),
            "pairs": paired,
        },
        "per_entry": per_entry,
    }
    OUT.write_text(json.dumps(result, indent=2))

    b = result["arm_b_displacement"]
    print(f"entries used {done} of {a.max_entries} requested "
          f"({len(ids)} reports cached), {result['seconds']}s\n")
    print("ARM B, displacement control (self-contained, no external metric)")
    print(f"  catch = the BLOCKER verdict only ({b['blocker_verdict']})")
    print(f"  ligands in place        {b['n_in_place']:>5}   "
          f"median local RSCC {b['median_rscc_in_place']}")
    print(f"  same ligands displaced  {b['n_displaced']:>5}   "
          f"median local RSCC {b['median_rscc_displaced']}")
    print(f"  ligands skipped by the per-entry cap of "
          f"{MAX_LIGANDS_PER_ENTRY}: {skipped_total}")
    print(f"  pooled sensitivity      {b['sensitivity_pooled']}  "
          f"(NOT the headline: a pooled figure conceals a failing band)")
    print(f"  {'size bin':<10}{'n':>5}{'blocked':>9}{'sensitivity':>13}"
          f"{'false blockers':>16}")
    for lo, hi in SIZE_BINS:
        k = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        v = b["sensitivity_by_size"].get(k)
        f_ = b["false_blocker_rate_by_size"].get(k, {})
        if v is None:
            print(f"  {k:<10}{'-':>5}")
            continue
        flag = "" if v["n"] >= b["min_per_bin_to_judge"] else "  (underpowered)"
        ci = v.get("ci95") or [None, None]
        print(f"  {k:<10}{v['n']:>5}{v['caught']:>9}{v['sensitivity']:>13}"
              f"{str(f_.get('rate')):>16}  "
              f"[{ci[0]}, {ci[1]}]"
              f"{'' if v.get('can_discriminate_from_floor') else '  CANNOT discriminate from floor'}"
              f"{flag}")
    print(f"  worst judged bin: {b['worst_judged_bin']}")
    print(f"  sensitivity is a REGRESSION FLOOR, not a result: the null is "
          f"this\n    ligand's shape in empty space and the displaced "
          f"positives are the same\n    shape in empty space, so a high value "
          f"is the design's arithmetic.")
    print(f"  floor registered {b['sensitivity_floor_registered']}")
    print(f"  bands BELOW their floor: "
          f"{b['sensitivity_regressions_below_floor'] or 'none'}")
    print(f"  demoted 0.95-in-every-band target met: "
          f"{b['demoted_criterion_met']}  (demoted, not a promotion)")
    print(f"\n  PRIMARY: false-blocker rate {b['false_blocker_rate']} "
          f"({b['in_place_called_unsupported']} of {b['n_in_place']}), "
          f"bar <= {PASS_FALSE_BLOCKER}")
    print(f"  and excluding the {b['n_abandoned_by_re_refinement']} ligands "
          f"PDB-REDO itself abandoned (mean B above the entry's polymer max): "
          f"{b['false_blocker_rate_excluding_abandoned']}")
    print(f"    BOTH are reported. Neither may be quoted alone. The primary "
          f"criterion is the first.")
    m = b["mechanism_over_dispersion"]
    print(f"\n  MECHANISM, measured in empty space alone")
    print(f"    empirical null used for {m['n_with_empirical_null']} ligands, "
          f"binomial fallback for {m['n_fell_back_to_binomial']}")
    print(f"    dispersion var(k)/(n p (1-p)):  q25 {m['dispersion_q25']}  "
          f"median {m['dispersion_median']}  q75 {m['dispersion_q75']}  "
          f"(min {m['dispersion_min']}, max {m['dispersion_max']})")
    print(f"    registered bar: {m['bar']}")
    print(f"    OVER-DISPERSION MECHANISM: {m['verdict']}")
    if m["verdict"] == "REFUTED":
        print(f"    {m['interpretation_near_one']}")
    print(f"  verdicts in place  {b['verdict_counts_in_place']}")
    print(f"  verdicts displaced {b['verdict_counts_displaced']}")
    print(f"  PRE-REGISTERED PASS: {b['pre_registered_pass']}")
    print(f"    criterion: {b['pre_registered_criterion']}\n")
    print("ARM A, rank agreement with the wwPDB validation report")
    aa = result["arm_a_rank_agreement"]
    print(f"  paired ligands {aa['n_paired_ligands']}   Spearman "
          f"{aa['spearman_local_vs_wwpdb']}")
    print(f"  within the stratum the archive calls poorly fitted "
          f"(RSCC < {HARD_CUTOFF}): n {aa['n_excluding_well_fitted']}, "
          f"Spearman {aa['spearman_excluding_well_fitted']}")
    print(f"  spread local  {aa['spread_local']}")
    print(f"  spread wwpdb  {aa['spread_wwpdb']}")
    print(f"\nwritten to {OUT}")
    # The exit status carries the verdict. A run that does not meet the
    # pre-registered criterion exits non-zero, so nothing chained to this
    # program can treat it as a pass.
    return 0 if b["pre_registered_pass"] else 1


def _spread(vals: list) -> dict:
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {}
    def q(f):
        return round(v[int(f * (len(v) - 1))], 4)
    return {"n": len(v), "min": q(0.0), "q1": q(0.25), "median": q(0.5),
            "q3": q(0.75), "max": q(1.0), "iqr": round(q(0.75) - q(0.25), 4)}


def _counts(rows: list) -> dict:
    out: dict = {}
    for r in rows:
        out[r["verdict"]] = out.get(r["verdict"], 0) + 1
    return out


if __name__ == "__main__":
    sys.exit(main())
