#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The conformation grouping keeps the claim the paper makes of a group.

The claim: "A correction is proposed where a strict majority of the scored
copies agree, within 20 degrees in every torsion." That is a statement
about every pair of members in a group, so the join condition is a bounded
diameter: a copy joins a group only when it agrees with every member.

Single linkage, in which a copy joins the first group holding any member
within the tolerance, does not keep the claim. Under it three copies at 0,
20 and 40 degrees form one group spanning 40 degrees in that order and two
groups in the order 0, 40, 20, so the partition depends on the order the
chains appear in the coordinate file, which is not a property of the
crystal. That triple is the case that distinguishes the two contracts.

The control requires that:
  1. the partition does not depend on the input order, on the case that
     distinguishes the two contracts;
  2. no group spans more than SAME_CONFORMER_DEG in any torsion;
  3. a bridged chain is split rather than merged, on the case that single
     linkage merges into one group;
  4. copies that agree are still grouped, so the control is not satisfied
     by a rule that refuses everything;
  5. the wrap at 0/360 is still one conformation;
  6. the docstring of `group_copies` states the bounded diameter and does
     not describe the grouping as single linkage, so that the contract
     stated in prose is the one implemented.

Run: ./.venv/bin/python -I tests/test_grouping_contract.py
Exit 0 every case holds, 1 any fails.
"""
from __future__ import annotations

import itertools
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def copy(chain, chis, outlier=False, sigma=1.0):
    return {"chain": chain, "altloc": "", "chis": list(chis),
            "score_pct": 0.0, "outlier": outlier, "sigma": sigma}


def partition(groups):
    """The grouping as a frozenset of frozensets of chain names.

    Frozen on both levels so a partition is itself hashable and two of them
    can be compared as members of a set.
    """
    return frozenset(frozenset(g["chains"]) for g in groups)


def main() -> int:
    from depverdict.geometry import rotamer as R
    D = R.SAME_CONFORMER_DEG

    bridged = [copy("A", (0.0, 0.0)), copy("B", (D, 0.0)),
               copy("C", (2 * D, 0.0))]

    # 1. Order independence, on the case that separates the contracts.
    seen = {partition(R.group_copies(list(p), 2))
            for p in itertools.permutations(bridged)}
    check("the partition is the same under every input order",
          len(seen) == 1, f"{len(seen)} distinct partitions: {seen}")

    # 3. The bridge does not merge the two ends into one group.
    g = R.group_copies(bridged, 2)
    check("a bridged chain of copies is split rather than merged",
          partition(g) == frozenset({frozenset({"A", "B"}),
                                      frozenset({"C"})})
          or partition(g) == frozenset({frozenset({"A"}),
                                        frozenset({"B", "C"})}),
          f"{partition(g)}")

    # 2. The claim, on sets built to break it.
    #
    # The diameter is computed here from the copies this control built
    # rather than read from the group's own `within_spread_deg`. A check
    # on the reported figure alone would follow from the join condition
    # and from `_circ_spread`, and an understated spread would satisfy it
    # on a group that spans more. Both figures are checked: the measured
    # diameter against the tolerance, and the reported spread against the
    # measured diameter.
    def diameter(group, copies, ndim=2):
        """The widest pairwise disagreement among a group's members."""
        members = [c for c in copies if c["chain"] in group["chains"]]
        return max((R._circ_delta(a["chis"][i], b["chis"][i])
                    for a in members for b in members
                    for i in range(ndim)), default=0.0)

    wide = [copy(c, (i * 7.0, 0.0)) for i, c in enumerate("ABCDEFGH")]
    for case, name in ((bridged, "the bridged triple"),
                       (wide, "a ladder of eight copies 7 degrees apart")):
        gs = R.group_copies(case, 2)
        measured = max((diameter(x, case) for x in gs), default=0.0)
        check(f"no group spans more than {D} degrees, on {name}, measured "
              f"from the copies rather than read from the group",
              measured <= D + 1e-6,
              f"widest group spans {measured:.3f} by measurement")
        reported = max((max(x["within_spread_deg"] or [0.0]) for x in gs),
                       default=0.0)
        check(f"and the spread the group reports is not an understatement "
              f"of that, on {name}",
              reported >= measured - 1e-6,
              f"reported {reported:.3f} against a measured diameter of "
              f"{measured:.3f}, so the figure a reader sees is smaller "
              f"than the thing it describes")

    # 3b. The postcondition in `group_copies` compares at the precision
    # the figure is reported at. `within_spread_deg` is rounded to one
    # decimal, so an exact comparison against the measured diameter would
    # fire on the rounding alone: copies 5.302 degrees apart report a
    # spread of 5.3, which is agreement and not an understatement.
    near = [copy("A", (0.0, 0.0)), copy("B", (5.302, 0.0))]
    try:
        gs = R.group_copies(near, 2)
        check("a diameter that rounds to the reported spread does not "
              "trip the understatement assertion",
              True)
        check("and the two copies are one group reporting that spread",
              len(gs) == 1 and max(gs[0]["within_spread_deg"])
              == round(5.302, R.SPREAD_DECIMALS),
              f"{len(gs)} group(s), spread "
              f"{gs[0]['within_spread_deg'] if gs else None}")
    except AssertionError as e:
        check("a diameter that rounds to the reported spread does not "
              "trip the understatement assertion", False, str(e)[:150])
        check("and the two copies are one group reporting that spread",
              False, "the assertion fired first")

    # 4. Copies that agree are still grouped.
    tight = [copy(c, (180.0 + d, 60.0)) for c, d in
             zip("ABCDEF", (0.0, 1.0, -1.5, 2.0, -0.5, 1.2))]
    gt = R.group_copies(tight, 2)
    check("six copies agreeing to 3.5 degrees form one group",
          len(gt) == 1 and gt[0]["n"] == 6,
          f"{len(gt)} group(s), sizes {[x['n'] for x in gt]}")

    # 5. The wrap at 0/360.
    wrapped = [copy("A", (359.0, 10.0)), copy("B", (1.0, 350.0)),
               copy("C", (2.0, 5.0))]
    gw = R.group_copies(wrapped, 2)
    check("copies either side of the 0/360 wrap are one group",
          len(gw) == 1, f"{len(gw)} group(s)")
    check("and the target is a real member rather than an average",
          gw[0]["target_chis"] in [c["chis"] for c in wrapped],
          str(gw[0]["target_chis"]))

    # 6. The docstring states the contract the code implements.
    doc = R.group_copies.__doc__ or ""
    check("the docstring does not claim single linkage",
          "single linkage" not in doc.lower()
          or "written as single linkage" in doc.lower(),
          "the contract in the docstring is not the one implemented")
    check("and it states the bounded diameter",
          "bounded diameter" in doc.lower(), doc[:80])

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that 20 degrees is the right "
          "tolerance, or that a group is a set of copies in the same "
          "conformation. It establishes that the grouping keeps the claim "
          "made of it and does not depend on the order the file lists "
          "chains in.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
