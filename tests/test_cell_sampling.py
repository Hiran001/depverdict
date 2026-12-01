#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Empty-space proposals are uniform over the cell, not over its bounding box.

Every density null in this package rests on a sample of empty points: the
per-atom threshold comes from a solvent baseline, and the cluster and
magnitude nulls come from ligand-shaped placements at sampled origins. All of
them assume the proposals are uniform over the crystal.

Drawing Cartesian coordinates on [0, a] x [0, b] x [0, c] gives that only
when the axes are orthogonal. In an oblique cell the box overlaps the cell
partially, and the emptiness test is periodic, so every proposal still lands
somewhere and the bias is silent.

Both directions are asserted. The fractional sampler is required to be
uniform in four cell classes, and a box sampler is required to be measurably
biased in an oblique one, which shows that the measurement detects the bias
it is there to exclude.

Run: ./.venv/bin/python -I tests/test_cell_sampling.py
"""
from __future__ import annotations

import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                     # noqa: E402
from depverdict.ligand.density import (EmptySpace,                 # noqa: E402
                                     random_cell_position,
                                     solvent_baseline)

results = []

N = 50000
BINS = 10
# A chi-square bound at 9 degrees of freedom. 27.88 is the 0.999 point, so a
# uniform sampler exceeds it once in a thousand runs and the seeds here are
# fixed, which makes the test deterministic rather than merely unlikely to
# flake.
CHI2_999_DF9 = 27.88

CELLS = {
    "orthorhombic": (61.0, 72.0, 83.0, 90.0, 90.0, 90.0),
    "monoclinic": (61.0, 72.0, 83.0, 90.0, 104.0, 90.0),
    "hexagonal": (61.0, 61.0, 83.0, 90.0, 90.0, 120.0),
    "triclinic": (61.0, 72.0, 83.0, 71.0, 84.0, 103.0),
}
# The oblique cell for which `random_cell_position` documents the measured
# bias, so the figure quoted there is the figure this control measures.
OBLIQUE = (50.0, 50.0, 50.0, 90.0, 90.0, 120.0)
STRIP = 0.15470


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def chi2_uniform(fracs) -> float:
    """Chi-square of a fractional coordinate against a flat histogram."""
    counts = [0] * BINS
    for f in fracs:
        counts[min(BINS - 1, int(f * BINS))] += 1
    exp = len(fracs) / BINS
    return sum((c - exp) ** 2 / exp for c in counts)


def wrapped_fractional(cell, positions):
    out = []
    for p in positions:
        f = cell.fractionalize(p)
        out.append((f.x % 1.0, f.y % 1.0, f.z % 1.0))
    return out


def box_positions(cell, n, seed=0):
    """A box draw, kept so the instrument is shown to detect the bias."""
    rng = random.Random(seed)
    return [gemmi.Position(rng.uniform(0, cell.a), rng.uniform(0, cell.b),
                           rng.uniform(0, cell.c)) for _ in range(n)]


def one_atom_structure(cell_params):
    """A cell containing a single atom, so emptiness rejects almost nothing.

    The fixture exposes the distribution of the proposals that the package's
    own code paths make, which a crowded structure would hide behind its
    exclusion mask.
    """
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(*cell_params)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name = "ALA"
    res.seqid = gemmi.SeqId(1, " ")
    at = gemmi.Atom()
    at.name = "CA"
    at.element = gemmi.Element("C")
    at.pos = gemmi.Position(1.0, 1.0, 1.0)
    at.occ = 1.0
    at.b_iso = 20.0
    res.add_atom(at)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    return st


class RecordingMaps:
    """A stand-in for `Maps` that records where it was asked to sample.

    `solvent_baseline` uses exactly one thing from a map, which is its value
    at a point. Supplying a recorder rather than a real map makes the sampled
    positions readable, which is the quantity under test.
    """

    def __init__(self):
        self.seen = []

    def at(self, pos):
        self.seen.append(gemmi.Position(pos.x, pos.y, pos.z))
        return 0.0, 0.0


def main() -> int:
    # 1. The helper is uniform in every cell class.
    for name, params in CELLS.items():
        cell = gemmi.UnitCell(*params)
        rng = random.Random(7)
        pts = [random_cell_position(rng, cell) for _ in range(N)]
        fr = wrapped_fractional(cell, pts)
        worst = max(chi2_uniform([f[i] for f in fr]) for i in range(3))
        check(f"uniform over a {name} cell", worst < CHI2_999_DF9,
              f"worst chi-square {worst:.1f} over {BINS} bins, "
              f"bound {CHI2_999_DF9}")

    # 2. The negative control. A box sampler is shown to be biased by the
    #    same measurement, on the oblique cell.
    cell = gemmi.UnitCell(*OBLIQUE)
    rng = random.Random(7)
    uni = wrapped_fractional(cell, [random_cell_position(rng, cell)
                                    for _ in range(N)])
    box = wrapped_fractional(cell, box_positions(cell, N, seed=7))
    f_uni = sum(1 for f in uni if f[1] < STRIP) / N
    f_box = sum(1 for f in box if f[1] < STRIP) / N
    check("a box sampler IS biased on an oblique cell",
          f_box > 0.20,
          f"fractional-y strip [0, {STRIP}) takes {f_box:.3%} of box "
          f"proposals against the {STRIP:.2%} its volume is owed")
    check("the fractional sampler is not biased on the same cell",
          abs(f_uni - STRIP) < 0.01,
          f"the same strip takes {f_uni:.3%}")

    # 3. The two call sites in the package, through their own code, on an
    #    oblique cell.
    st = one_atom_structure(OBLIQUE)
    rec = RecordingMaps()
    solvent_baseline(st, rec, sample=4000, seed=3)
    fr = wrapped_fractional(st.cell, rec.seen)
    worst = max(chi2_uniform([f[i] for f in fr]) for i in range(3))
    check("solvent_baseline samples the cell", worst < CHI2_999_DF9,
          f"{len(rec.seen)} points, worst chi-square {worst:.1f}")

    es = EmptySpace(st, n=4000, seed=3)
    fr = wrapped_fractional(st.cell, es.origins)
    worst = max(chi2_uniform([f[i] for f in fr]) for i in range(3))
    check("EmptySpace samples the cell", worst < CHI2_999_DF9,
          f"{len(es.origins)} origins, worst chi-square {worst:.1f}")

    # 4. Emptiness is decided with symmetry, whichever way the proposals are
    #    drawn: every origin kept passes the clearance test.
    kept = all(es.is_empty(p) for p in es.origins)
    check("every origin kept clears every symmetry copy", kept,
          f"{len(es.origins)} origins at {es.clearance} A")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether the exclusion mask is right, "
          "or what the sampling does to any reported detection "
          "rate. It checks the proposal distribution before exclusions and "
          "that exclusions still run.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
