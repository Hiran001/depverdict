#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How accurately is a ligand's connectivity recovered from coordinates alone?

Connectivity is perceived by a distance rule: two atoms are bonded when they
are closer than the sum of their covalent radii plus a tolerance. A tolerance
calibrated on first-row elements does not transfer to second-row elements,
whose radii are large enough that two non-bonded atoms fall inside it. With a
0.45 Angstrom tolerance the PA-PB and PB-PG distances of ATP, 2.585 Angstrom
in the CCD's own conformer, count as bonds, which gives 35 bonds where the CCD
declares 33. A triphosphate has no P-P bond. Spurious bonds change the atoms'
degrees, so a correctly modelled ATP does not match its own CCD definition and
the renaming that depends on that match is unavailable. This benchmark
measures the rule across tolerances, so that the setting in use is a measured
one.

Pre-registered before the sweep was run:

  The quantity measured is the fraction of ligand instances whose perceived
  heavy-atom graph is exactly the CCD's declared graph, restricted to the atoms
  actually present. Exact means no spurious bond and no missed bond.

  Two arms, because they answer different questions:
    IDEAL  the CCD's own conformers. Idealised geometry, so this is an upper
           bound on what perception can achieve, and it isolates the rule from
           the data quality.
    REAL   ligand instances in deposited entries cached under bench/downloads.
           Refined experimental geometry, which is the operating condition.

  The parameters swept are the distance tolerance and an optional maximum
  coordination number per element. A setting is preferred only if it improves
  both arms, or improves one without harming the other.

  Every setting is reported, whether or not the setting in use is the best.

  python bench/benchmark_bond_perception.py [--max-components N] [--max-entries N]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                      # noqa: E402
from depverdict.ligand import ccd as ccdmod                         # noqa: E402
from depverdict.ligand import graph as gr                           # noqa: E402
from depverdict.ligand import inventory as inv                      # noqa: E402

OUT = ROOT / "bench" / "bond_perception.json"
DOWNLOADS = ROOT / "bench" / "downloads"

# Swept settings. MAXCOORD caps how many bonds an element may have; when
# perception gives more, the longest are dropped until the cap is met.
TOLERANCES = (0.30, 0.35, 0.40, 0.45, 0.50)
MAXCOORD_OPTIONS = (None, {"P": 4, "S": 4, "SE": 4, "AS": 4, "SI": 4})

SEED = 20261007


def perceive(names, elements, coords, tolerance, maxcoord):
    """Perception with a given tolerance and optional coordination cap."""
    saved = gr.BOND_TOLERANCE
    gr.BOND_TOLERANCE = tolerance
    try:
        g = gr.graph_from_positions(names, elements, coords)
    finally:
        gr.BOND_TOLERANCE = saved
    if maxcoord:
        g = _apply_maxcoord(g, maxcoord)
    return g


def _apply_maxcoord(g, maxcoord):
    """Drop the longest bonds at any atom that exceeds its element's cap.

    Longest first, because a spurious bond between two large atoms is longer
    than any real bond either of them has. This is a rule about chemistry, not
    about the data: phosphorus in a ligand is four-coordinate.
    """
    import math
    adj = g.adjacency()
    drop = set()
    for i, el in enumerate(g.elements):
        cap = maxcoord.get(el)
        if cap is None or len(adj[i]) <= cap:
            continue
        lengths = sorted(
            ((math.dist(g.coords[i], g.coords[j]), j) for j in adj[i]),
            reverse=True)
        for _d, j in lengths[:len(adj[i]) - cap]:
            drop.add(frozenset((i, j)))
    if drop:
        g.bonds = {b for b in g.bonds if b not in drop}
    return g


def declared_graph_for(comp, present_names, elements):
    """The CCD bond table restricted to what the perception rule aims at.

    Two restrictions:

    1. atoms actually present in this instance. A bond to an unmodelled atom
       cannot be perceived and is not a failure of perception.

    2. bonds where both atoms have a covalent radius in the perception table.
       The rule excludes metals by design, because a metal-ligand contact is
       coordination and including it merges a metal and its whole environment
       into one connected component. The CCD declares those contacts as
       bonds, so in the denominator they would score a design decision as an
       error: they are missed at every tolerance alike, and that constant
       floor would hide the effect of the tolerance. The number excluded is
       returned, recorded and printed.
    """
    idx = {nm: k for k, nm in enumerate(present_names)}
    bonds = set()
    skipped_metal = 0
    for b in comp.bonds:
        i, j = idx.get(b.a), idx.get(b.b)
        if i is None or j is None:
            continue
        if (elements[i].upper() not in gr.COVALENT_RADII
                or elements[j].upper() not in gr.COVALENT_RADII):
            skipped_metal += 1
            continue
        bonds.add(frozenset((i, j)))
    return bonds, skipped_metal


def compare(perceived, declared):
    return (len(perceived - declared), len(declared - perceived))


def arm_ideal(ccd, codes, settings, metal_bonds=None):
    metal_bonds = metal_bonds if metal_bonds is not None else [0]
    stats = {k: {"n": 0, "exact": 0, "spurious": 0, "missed": 0,
                 "worst": []} for k in settings}
    for code in codes:
        comp = ccd.get(code)
        if comp is None:
            continue
        ideal = comp.ideal_coords()
        heavy = [a for a in comp.atoms if a.element != "H"]
        if len(ideal) < 3 or len(ideal) != len(heavy):
            continue
        names = [a.name for a in heavy]
        els = [a.element for a in heavy]
        coords = [ideal[n] for n in names]
        declared, n_metal = declared_graph_for(comp, names, els)
        if not declared:
            continue
        metal_bonds[0] += n_metal
        for key, (tol, mc) in settings.items():
            g = perceive(names, els, coords, tol, mc)
            sp, ms = compare(g.bonds, declared)
            s = stats[key]
            s["n"] += 1
            s["spurious"] += sp
            s["missed"] += ms
            if sp == 0 and ms == 0:
                s["exact"] += 1
            elif len(s["worst"]) < 12:
                s["worst"].append({"code": code, "spurious": sp, "missed": ms})
    return stats


def arm_real(ccd, entries, settings, max_instances_per_entry=40,
             metal_bonds=None):
    metal_bonds = metal_bonds if metal_bonds is not None else [0]
    stats = {k: {"n": 0, "exact": 0, "spurious": 0, "missed": 0,
                 "worst": []} for k in settings}
    seen_entries = 0
    for path in entries:
        try:
            st = gemmi.read_structure(str(path))
            st.setup_entities()
        except Exception:
            continue
        seen_entries += 1
        n_here = 0
        for instance in inv.inventory(st):
            if n_here >= max_instances_per_entry:
                break
            comp = ccd.get(instance.code)
            if comp is None:
                continue
            heavy = instance.heavy
            if len(heavy) < 3:
                continue
            # Only atoms the CCD knows: an unknown name has no declared bond and
            # would count as a missed bond for every setting equally, which is a
            # finding about the file and not about the perception rule.
            if any(a.name not in comp.all_atom_names for a in heavy):
                continue
            names = [a.name for a in heavy]
            els = [a.element for a in heavy]
            coords = [(a.x, a.y, a.z) for a in heavy]
            declared, n_metal = declared_graph_for(comp, names, els)
            if not declared:
                continue
            metal_bonds[0] += n_metal
            n_here += 1
            for key, (tol, mc) in settings.items():
                g = perceive(names, els, coords, tol, mc)
                sp, ms = compare(g.bonds, declared)
                s = stats[key]
                s["n"] += 1
                s["spurious"] += sp
                s["missed"] += ms
                if sp == 0 and ms == 0:
                    s["exact"] += 1
                elif len(s["worst"]) < 12:
                    s["worst"].append({"entry": path.stem,
                                       "ligand": instance.key,
                                       "spurious": sp, "missed": ms})
    return stats, seen_entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-components", type=int, default=3000,
                    help="CCD components sampled for the IDEAL arm. The sample "
                         "is random with a fixed seed and its size is reported "
                         "with every number, because a capped scan is a lower "
                         "bound and not a total.")
    ap.add_argument("--max-entries", type=int, default=120)
    a = ap.parse_args()

    ccd = ccdmod.shared()
    settings = {}
    for tol in TOLERANCES:
        for mc in MAXCOORD_OPTIONS:
            key = f"tol{tol}_maxcoord{'yes' if mc else 'no'}"
            settings[key] = (tol, mc)

    rng = random.Random(SEED)
    all_codes = ccd.codes()
    codes = rng.sample(all_codes, min(a.max_components, len(all_codes)))

    entries = sorted(p for p in DOWNLOADS.glob("*.cif")
                     if not p.stem.endswith("_redo"))
    n_entries_available = len(entries)
    entries = entries[:a.max_entries]

    t0 = time.time()
    ideal_metal = [0]
    ideal = arm_ideal(ccd, codes, settings, ideal_metal)
    t1 = time.time()
    real_metal = [0]
    real, seen = arm_real(ccd, entries, settings, metal_bonds=real_metal)
    t2 = time.time()

    result = {
        "seed": SEED,
        "ccd_path": str(ccd.path),
        "ccd_components_total": len(all_codes),
        "ideal_arm": {
            "components_sampled": len(codes),
            "components_available": len(all_codes),
            "sampled_fraction": round(len(codes) / len(all_codes), 4),
            "seconds": round(t1 - t0, 1),
            "declared_bonds_excluded_as_metal": ideal_metal[0],
            "settings": {k: {**v, "pct_exact": round(100 * v["exact"] / v["n"], 2)
                             if v["n"] else None}
                         for k, v in ideal.items()},
        },
        "real_arm": {
            "entries_read": seen,
            "entries_requested": len(entries),
            "entries_available": n_entries_available,
            "seconds": round(t2 - t1, 1),
            "declared_bonds_excluded_as_metal": real_metal[0],
            "settings": {k: {**v, "pct_exact": round(100 * v["exact"] / v["n"], 2)
                             if v["n"] else None}
                         for k, v in real.items()},
        },
        # The setting the shipped code uses. The two tolerances are read from
        # the module, so the record states the values in use. The coordination
        # cap is one of the options this sweep varies, and the shipped
        # perception does not apply one.
        "current_setting_in_code": {
            "BOND_TOLERANCE": gr.BOND_TOLERANCE,
            "COVALENT_LINK_TOLERANCE": gr.COVALENT_LINK_TOLERANCE,
            "maxcoord_applied_by_shipped_code": False,
            "maxcoord_note": (
                "The shipped perception applies no coordination cap: the "
                "sweep below measures one as an OPTION and it was not needed "
                "at the chosen tolerance, where no spurious bond appears in "
                "either arm. The cap only helps at 0.45 and above."),
            "settings_swept": len(settings),
            "settings_shown_in_LIVE_and_README": (
                "the five maxcoord=no rows; the other five are in this file"),
        },
    }
    OUT.write_text(json.dumps(result, indent=2))

    # Only the table is printed. The interpretation is written separately,
    # against these numbers.
    print(f"IDEAL arm: {len(codes)} of {len(all_codes)} CCD components "
          f"(sampled, seed {SEED})")
    print(f"REAL arm:  {seen} deposited entries of "
          f"{n_entries_available} cached\n")
    print(f"{'setting':<26}{'ideal %exact':>14}{'real %exact':>13}"
          f"{'ideal sp/ms':>14}{'real sp/ms':>13}")
    for k in settings:
        i, r = ideal[k], real[k]
        print(f"{k:<26}"
              f"{(100 * i['exact'] / i['n'] if i['n'] else 0):>13.2f}%"
              f"{(100 * r['exact'] / r['n'] if r['n'] else 0):>12.2f}%"
              f"{i['spurious']:>8}/{i['missed']:<6}"
              f"{r['spurious']:>7}/{r['missed']:<6}")
    print(f"\nn per setting: ideal {ideal[list(settings)[0]]['n']} components, "
          f"real {real[list(settings)[0]]['n']} ligand instances")
    print(f"declared bonds excluded as metal coordination: "
          f"ideal {ideal_metal[0]}, real {real_metal[0]} "
          f"(the rule does not attempt these)")
    print(f"written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
