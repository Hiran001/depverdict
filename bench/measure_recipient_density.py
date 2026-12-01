#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is a proposed side-chain conformation better or worse supported than the
one it replaces, at the recipient site?

The rotamer decision selects a flagged copy that is weak in density and
takes its target from a copy that is better supported. Requiring the moved
atoms to land in ordered density would ask a site chosen for being weak to
be strong. The measurement is therefore comparative: at the recipient site,
is the proposed conformation better supported than the current one, worse,
or neither? Better support in a different copy is a reason to consider a
candidate. It is not evidence that the recipient site supports it.

For each entry a zero-cycle REFMAC run makes the map, the rotamer proposal
is made from that map, and the proposal is passed to
`depverdict.geometry.fix.apply`. The comparison is taken from the operations
`fix.apply` declines: each records the density at the weakest moved atom
before and after the move, in sigma. A proposal that is applied is not
part of the comparison.

Scope. The comparison is of the density at the atoms each conformation
places, on one map. It does not establish which conformation is chemically
correct, and a worse-supported proposal is not shown to be wrong: at a
site whose density is near zero either way, a fraction of a sigma is
within the noise of the map. The changes are reported as counts and as a
minimum, median and maximum.

An entry that cannot be measured is named in the record under
`entries_not_measured`. The zero-cycle refinement that makes the map
refuses a model carrying a component with no restraint dictionary, so such
an entry contributes nothing in either direction.

Usage: measure_recipient_density.py ENTRY [ENTRY ...]

Reads bench/rotamer_case_series_candidates.json and writes
bench/recipient_density.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.geometry import fix, rotamer                   # noqa: E402
from depverdict.refine import refmac                           # noqa: E402

CANDS = ROOT / "bench" / "rotamer_case_series_candidates.json"


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    cands = {c["entry"]: c for c in
             json.loads(CANDS.read_text())["candidates"]}
    out, blocked = [], []
    for code in argv:
        c = cands.get(code)
        if c is None:
            print(f"{code} is not in the candidate list. NOT A PASS.")
            return 2
        with tempfile.TemporaryDirectory(prefix=f"recip_{code}_") as td:
            work = pathlib.Path(td)
            try:
                res = refmac.run(c["model"], c["structure_factors"],
                                 str(work / "maps"), ncyc=0)
            except Exception as exc:                          # noqa: BLE001
                blocked.append({"entry": code,
                                "why": f"{type(exc).__name__}: "
                                       f"{str(exc)[:160]}"})
                print(f"  {code}: no map, not measured "
                      f"({type(exc).__name__})")
                continue
            maps = res.get("mapout") or res.get("hklout")
            prop = rotamer.propose(c["model"], maps)
            ops = prop["operations"]
            if not ops:
                print(f"  {code}: no proposal, nothing to compare")
                continue
            try:
                rec = fix.apply(c["model"], ops, str(work / "fixed"),
                                f"{code}.cif", sf=maps)
                declines = rec["operations_declined"]
            except fix.AllDeclined as e:
                declines = e.record["operations_declined"]
            for d in declines:
                b = d.get("density_weakest_before")
                a = d.get("density_weakest_after")
                if b is None or a is None:
                    continue
                out.append({"entry": code, "chain": d.get("chain"),
                            "seqid": d.get("seqid"), "before": b,
                            "after": a, "delta": round(a - b, 2),
                            "outcome": d.get("density_outcome")})
                print(f"  {code} {d.get('chain')}/{d.get('seqid')}: "
                      f"weakest {b:.2f} -> {a:.2f} sigma "
                      f"({a - b:+.2f})  {d.get('density_outcome')}")
    if not out:
        print("\nno proposal carried a before and an after sample, so "
              "nothing was compared. NOT A PASS.")
        return 2
    better = sum(1 for r in out if r["delta"] > 0)
    worse = sum(1 for r in out if r["delta"] < 0)
    same = len(out) - better - worse
    deltas = sorted(r["delta"] for r in out)
    n = len(deltas)
    print(f"\n  {n} proposal(s) compared at the recipient site")
    print(f"  better supported after the move : {better}")
    print(f"  worse supported after the move  : {worse}")
    print(f"  unchanged                       : {same}")
    print(f"  change in the weakest atom: min {deltas[0]:+.2f}, "
          f"median {deltas[n // 2]:+.2f}, max {deltas[-1]:+.2f} sigma")
    print("\n  WHAT THIS DOES NOT ESTABLISH: that a better-supported "
          "conformation is the right one. It compares the density at the "
          "atoms each conformation puts there, on one map, and says "
          "nothing about which is chemically correct.")
    if blocked:
        print(f"\n  {len(blocked)} entry(ies) could not be measured and "
              f"contribute nothing in either direction:")
        for b in blocked:
            print(f"    {b['entry']}: {b['why'][:90]}")
    rec = {"what_this_is": ("the density at the atoms each conformation "
                            "puts at the recipient site, before and after "
                            "the proposed move, on the map the proposal "
                            "was made from"),
           "comparisons": out,
           "entries_measured": sorted({r["entry"] for r in out}),
           "entries_not_measured": blocked,
           "better": better, "worse": worse, "unchanged": same,
           "delta_min": deltas[0], "delta_median": deltas[n // 2],
           "delta_max": deltas[-1],
           "what_this_does_not_establish": (
               "that a better-supported conformation is the right one, or "
               "that a worse-supported one is wrong. At a site whose "
               "density is near zero either way a fraction of a sigma is "
               "within the map's noise.")}
    (ROOT / "bench" / "recipient_density.json").write_text(
        json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"\n  wrote bench/recipient_density.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
