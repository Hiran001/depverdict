#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two density measurements that disagree produce one verdict, not two.

A ligand is judged against this map's own empty space by two statistics. The
count test asks whether more of its atoms clear the per-atom threshold than
empty space would put there. The magnitude test asks whether its mean density
is above what empty space gives. They answer different questions and they can
point opposite ways.

When they disagree the verdict is `evidence_conflicting`. Its message states
both measurements and carries no categorical conclusion, and it is reported
as a review finding. Failing to reject a solvent null is not a demonstration
that a ligand is absent, and a `BLOCKER` is the severity that refuses a
deposition, so a blocker does not rest on a disagreement.

Both directions are covered. The blocker still fires where the two
measurements agree that nothing separates the ligand from empty space, so
the verdict is bounded and not removed.

Run: ./.venv/bin/python -I tests/test_density_conflict.py
"""
from __future__ import annotations

import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gemmi                                                     # noqa: E402
from depverdict.ligand import density as LD                        # noqa: E402

results = []

CATEGORICAL = ["so it IS present", "Nothing in the experiment places it"]


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def instance(sigmas):
    cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    grid = gemmi.FloatGrid(30, 30, 30)
    grid.set_unit_cell(cell)
    grid.spacegroup = gemmi.SpaceGroup("P 1")
    st = gemmi.Structure()
    st.cell, st.spacegroup_hm = cell, "P 1"
    model, chain = gemmi.Model("1"), gemmi.Chain("L")
    res = gemmi.Residue()
    res.name, res.seqid = "ATP", gemmi.SeqId(1, " ")
    heavy = []
    for i, _s in enumerate(sigmas):
        a = gemmi.Atom()
        a.name, a.element = f"C{i}", gemmi.Element("C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.occ, a.b_iso = 1.0, 30.0
        res.add_atom(a)
        heavy.append(types.SimpleNamespace(name=a.name, element="C",
                                           x=float(i), y=0.0, z=0.0,
                                           occ=1.0, b_iso=30.0))
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    inst = types.SimpleNamespace(key="L/ATP1", code="ATP", heavy=heavy,
                                 occupancies=[1.0], mean_b=30.0,
                                 chain="L", seqid=1)

    class Maps:
        def __init__(self):
            self.best = self.diff = grid

        def at(self, pos):
            return sigmas[int(round(pos.x))], 0.0

    return inst, st, Maps(), grid


def fake_tests(count_p, mag_p, mag_mean, null_mean):
    """Controlled statistics, so the branch under test is the one exercised.

    The two nulls need an EmptySpace built from a real map to be measured, and
    the question here is what the code does with a given pair of answers.
    """
    LD.consistent_with_solvent = lambda n, k, p, alpha=0.05, null=None: {
        "consistent": bool(count_p > 0.05), "p_value": count_p,
        "expected_above": 0.4, "observed_above": k, "alpha": 0.05,
        "method": "planted for this control"}
    LD.distinguishable_from_solvent = lambda obs, null: {
        "usable": True, "consistent": bool(mag_p > 0.05), "p_value": mag_p,
        "observed_mean": mag_mean, "null_mean_of_means": null_mean,
        "placements": 300, "null_max": null_mean + 0.1,
        "z_against_null": 4.0}


def main() -> int:
    real_count, real_mag = (LD.consistent_with_solvent,
                            LD.distinguishable_from_solvent)
    try:
        # 1. The two statistics disagree: count p = 1.0, magnitude
        #    p = 0.00332.
        fake_tests(1.0, 0.00332, 0.9, 0.2)
        inst, st, maps, grid = instance([0.1] * 10)
        got = LD.assess_instance(inst, st, maps, grid)
        check("a disagreement is its own verdict",
              got["verdict"] == "evidence_conflicting",
              f"verdict {got['verdict']}")
        rec = got["recommendation"]
        said = [c for c in CATEGORICAL if c in rec]
        check("and the message carries no categorical conclusion",
              not said, "; ".join(said))
        check("and it states both measurements",
              "1.0" in rec and "0.00332" in rec,
              rec[:90])

        sev = _severity_of(got)
        check("and it is reported as a review finding, not a blocker",
              sev == "WARNING", f"severity {sev}")

        # 2. Both measurements agree that nothing is there: still a blocker.
        fake_tests(1.0, 0.9, 0.21, 0.2)
        got = LD.assess_instance(*instance([0.1] * 10))
        check("agreement that nothing separates it is still unsupported",
              got["verdict"] == "unsupported", f"verdict {got['verdict']}")
        check("and that is still a blocker",
              _severity_of(got) == "BLOCKER",
              f"severity {_severity_of(got)}")
        check("and it says a failure to distinguish is not a demonstration",
              "not a demonstration that nothing is there"
              in got["recommendation"],
              got["recommendation"][:110])

        # 2b. A disagreement that also carries negative difference density
        #     keeps the difference map in the message. `refuted` is tested
        #     after the conflict branch, so the conflict message itself
        #     carries what the difference map says.
        fake_tests(1.0, 0.00332, 0.9, 0.2)
        inst, st, maps, grid = instance([0.1] * 10)

        class NegMaps:
            def __init__(self, inner):
                self.inner = inner
                self.best = inner.best
                self.diff = inner.diff

            def at(self, pos):
                b, _d = self.inner.at(pos)
                return b, (-4.0 if int(round(pos.x)) < 3 else 0.0)

        got = LD.assess_instance(inst, st, NegMaps(maps), grid)
        check("a disagreement carrying negative difference density says so",
              got["verdict"] == "evidence_conflicting"
              and "difference map ALSO contradicts" in got["recommendation"]
              and len(got["refuted_atoms"]) == 3,
              f"verdict {got['verdict']}, refuted {got['refuted_atoms']}")

        # 3. Both agree the ligand is there: no finding of either kind.
        fake_tests(0.001, 0.001, 1.9, 0.2)
        got = LD.assess_instance(*instance([3.0] * 10))
        check("a ligand both measurements support is neither",
              got["verdict"] not in ("unsupported", "evidence_conflicting"),
              f"verdict {got['verdict']}")
    finally:
        LD.consistent_with_solvent = real_count
        LD.distinguishable_from_solvent = real_mag

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether either statistic is the right "
          "one, or how often real ligands reach each branch. The two tests "
          "are planted here so that the branch is what is measured.")
    return 0 if all(results) else 1


def _severity_of(assessment) -> str:
    """The severity the program gives this verdict, read from the program.

    `report.density_finding` is the mapping `full_report` uses, so this calls
    it rather than holding a copy of the mapping under test.
    """
    from depverdict.ligand.report import density_finding
    f = density_finding(assessment, "model.cif")
    return "none" if f is None else f["severity"]


if __name__ == "__main__":
    raise SystemExit(main())
