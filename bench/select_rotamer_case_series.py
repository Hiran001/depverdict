#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Released entries on which the rotamer decision can be exercised.

The decision's three conditions were written after the conformation
grouping of one structure had been examined, so that structure
demonstrates the rule and does not test it. The entries selected here are
the test. They are released, so the record of the measurement can be
distributed with the package.

The selection rule is stated before any entry is scored and is applied
uniformly:

  1. both coordinates and structure factors are present locally;
  2. the experimental method is X-ray diffraction;
  3. the model holds at least `MIN_CHAINS` polymer chains, because a
     consensus across copies cannot exist without copies. A chain counts
     when it holds more than 20 residues other than water and sulfate;
  4. the rotamer evaluator reports at least one outlier.

Every entry meeting all four is reported. None is dropped for scoring
badly and none is preferred for scoring well, because choosing an entry by
its result is outcome selection, even where the result is the one a rule
predicts. Resolution is recorded and is not a selection criterion.

Scope. The set is not a sample of the archive. It is drawn from the
entries held locally in `bench/cohort_files`, so it inherits that cohort's
own selection, and the count of entries examined is reported beside the
count that qualified.

Usage: ./.venv/bin/python -I bench/select_rotamer_case_series.py [--limit N]

Writes bench/rotamer_case_series_candidates.json unless --out names another
path.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                   # noqa: E402
from depverdict.geometry import rotamer                          # noqa: E402

FILES = HERE / "cohort_files"
OUT = HERE / "rotamer_case_series_candidates.json"

#: A consensus needs copies. Four is the smallest number for which a strict
#: majority can exceed a single dissenting copy by more than one, so it is
#: the smallest at which the majority condition says anything.
MIN_CHAINS = 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many entries have been EVALUATED. "
                         "A capped run is labelled as capped in the record "
                         "and its counts are lower bounds.")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    if not FILES.is_dir():
        print(f"{FILES} is absent. NOT A PASS: nothing was examined.")
        return 2

    pairs = []
    for sf in sorted(FILES.glob("*-sf.cif")):
        model = FILES / f"{sf.name[:-len('-sf.cif')]}.cif"
        if model.is_file():
            pairs.append((model, sf))
    if not pairs:
        print(f"no entry in {FILES} has both coordinates and structure "
              f"factors. NOT A PASS: nothing was examined.")
        return 2

    examined = 0
    rejected: dict = {}
    candidates = []
    errors = []
    for model, sf in pairs:
        entry = model.stem
        try:
            st = gemmi.read_structure(str(model))
            st.setup_entities()
        except Exception as e:                              # noqa: BLE001
            errors.append({"entry": entry, "stage": "read",
                           "error": f"{type(e).__name__}: {e}"[:120]})
            continue
        # gemmi's info map is not a dict and has no `get`. Read the key
        # only when it is present, so an entry that states no method falls
        # through to the remarks rather than raising.
        method = " ".join(st.raw_remarks) if st.raw_remarks else ""
        if "_exptl.method" in st.info:
            method = st.info["_exptl.method"] or method
        method = method.upper()
        if "X-RAY" not in method:
            rejected["not_x_ray"] = rejected.get("not_x_ray", 0) + 1
            continue
        polymer_chains = [ch for ch in st[0]
                          if sum(1 for r in ch if r.name not in
                                 ("HOH", "SO4")) > 20]
        if len(polymer_chains) < MIN_CHAINS:
            rejected["too_few_chains"] = rejected.get("too_few_chains", 0) + 1
            continue
        if a.limit and examined >= a.limit:
            rejected["not_evaluated_cap_reached"] = (
                rejected.get("not_evaluated_cap_reached", 0) + 1)
            continue
        examined += 1
        try:
            ev = rotamer.evaluate(str(model))
        except rotamer.EvaluatorFailed as e:
            errors.append({"entry": entry, "stage": "evaluator",
                           "error": str(e)[:160]})
            continue
        out = [k for k, v in ev["rows"].items() if v["outlier"]]
        if not out:
            rejected["no_rotamer_outlier"] = (
                rejected.get("no_rotamer_outlier", 0) + 1)
            continue
        candidates.append({
            "entry": entry,
            "model": str(model), "structure_factors": str(sf),
            "polymer_chains": len(polymer_chains),
            "residues_scored": len(ev["rows"]),
            "rotamer_outliers": len(out),
            "outlier_positions": sorted({k[1] for k in out}),
            "resolution": st.resolution or None,
        })

    res = {
        "selection_rule": [
            "coordinates and structure factors both present locally",
            "experimental method is X-ray diffraction",
            f"at least {MIN_CHAINS} polymer chains",
            "at least one rotamer outlier per molprobity.rotalyze",
        ],
        "min_chains": MIN_CHAINS,
        "pairs_available": len(pairs),
        "entries_evaluated_with_the_evaluator": examined,
        "capped": bool(a.limit),
        "limit": a.limit or None,
        "rejected_counts": rejected,
        "errors": errors,
        "candidates": sorted(candidates,
                             key=lambda c: (-c["polymer_chains"],
                                            -c["rotamer_outliers"])),
        "n_candidates": len(candidates),
        "what_this_does_not_establish": (
            "that this set is representative of the archive. It is what an "
            "earlier cohort fetch left on this machine, so it inherits that "
            "cohort's selection. Resolution, R and R-free were recorded and "
            "were not selection criteria, and every entry meeting all four "
            "stated conditions is listed rather than a subset chosen by "
            "its result."),
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))

    print(f"  {len(pairs)} entry(ies) with coordinates and structure factors")
    print(f"  {examined} evaluated with the rotamer evaluator"
          + (f" (CAPPED at {a.limit}; the counts below are LOWER BOUNDS)"
             if a.limit else ""))
    print(f"  rejected: {json.dumps(rejected)}")
    if errors:
        print(f"  {len(errors)} error(s): "
              f"{[e['entry'] for e in errors][:8]}")
    print(f"\n  {len(candidates)} candidate(s):")
    print(f"    {'entry':>6s} {'chains':>7s} {'scored':>7s} "
          f"{'outliers':>9s} {'positions':>10s} {'resol':>7s}")
    for c in res["candidates"]:
        print(f"    {c['entry']:>6s} {c['polymer_chains']:>7d} "
              f"{c['residues_scored']:>7d} {c['rotamer_outliers']:>9d} "
              f"{len(c['outlier_positions']):>10d} "
              + f"{(format(c['resolution'], '.2f') if c['resolution'] else '-'):>7s}")
    print(f"\n  wrote {a.out}")
    print("  WHAT THIS DOES NOT ESTABLISH: that this set represents the "
          "archive. Every entry meeting the four stated conditions is "
          "listed; none was chosen by its result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
