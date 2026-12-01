#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How often does each check fire on an already-released entry?

A released entry passed wwPDB annotation and is presumed correct. A check
that fires on one is therefore a candidate false positive, and the rate at
which it does decides whether this package saves a depositor time or costs
it: a check that fires on correct work teaches its reader to discount the
warnings that matter.

**This is a candidate rate, not a confirmed false-positive rate.** A released
entry can still carry a real defect, and some checks report a missing
annotation that the archive supplies elsewhere. Each check's rate is a
ceiling on its true false-positive rate, and the ones worth repairing are
those that fire on a large fraction.

**An INFO finding is not a candidate false positive.** `format.parses`
reporting "model parsed: 2 chains" and `data.cell_and_symmetry` reporting
"model and data agree" are confirmations, and counting them as firings
makes several checks read as 100% while they are saying that nothing is
wrong. The rate that answers the question is the actionable rate: the
fraction of entries for which the check produced at least one BLOCKER,
REQUIRED or WARNING, which is what would cost a depositor time. Both are
reported, because a check that says nothing at all is also worth seeing.

**The denominator is per check, and the era matters.** Experimental data
became mandatory for new depositions in 2008, so an entry released before
then may carry no structure factors at all. A check that requires them
cannot run on those entries, and a check that demands them fires on every
one, so a single pooled rate would measure the cohort's age. The era split
is therefore printed beside every rate.

Usage:
  ./.venv/bin/python -I bench/measure_false_positives.py [--dir bench/downloads]
                                                         [--sf-dir DIR]
                                                         [--limit N]

Writes bench/false_positives.json. No cap is applied unless --limit is given,
and when it is, the output records it and the figure is a lower bound on the
population examined.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import (consistency, data, entity, format as fmt,  # noqa: E402,F401
                             metadata, numbers)
from depverdict.checks.registry import Context, _REGISTRY, unmet  # noqa: E402
from depverdict.run import read_reflections  # noqa: E402

FAMILIES = ("format", "entity", "metadata", "data", "numbers", "consistency")
# What would cost a depositor time. INFO is a confirmation, not a finding
# to act on, and counting it inflates several checks to 100%.
ACTIONABLE = ("BLOCKER", "REQUIRED", "WARNING")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "bench" / "downloads"))
    ap.add_argument("--sf-dir", default="",
                    help="where the <id>-sf.cif reflection files live. "
                         "Defaults to --dir. Without reflection data the "
                         "data family CANNOT RUN, and this script records "
                         "that as not-run rather than as not-fired.")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the number of files. A capped run is a LOWER "
                         "BOUND and is labelled as one in the output.")
    a = ap.parse_args()

    d = pathlib.Path(a.dir)
    if not d.is_dir():
        print(f"no such directory: {d}")
        print("NOT A PASS: nothing was compared, so nothing was established.")
        return 2

    sfd = pathlib.Path(a.sf_dir) if a.sf_dir else d

    # The era of each entry, from the selection record rather than from the
    # file, so that the stratum is the one the cohort was sampled on.
    era_of = {}
    cohort_json = HERE / "cohort.json"
    if cohort_json.exists():
        cj = json.loads(cohort_json.read_text())
        for cell in (cj.get("cells") or {}).values():
            for pdbid in cell.get("selected", []):
                era_of[pdbid.upper()] = cell.get("era", "")
    files = sorted(p for p in d.glob("*.cif")
                   if "_redo" not in p.name and not p.stem.endswith("-sf"))
    total_available = len(files)
    if a.limit:
        files = files[:a.limit]
    if not files:
        print(f"no .cif files in {d}")
        print("NOT A PASS: nothing was compared, so nothing was established.")
        return 2

    checks = [(n, f, rq) for n, f, rq in _REGISTRY
              if n.split(".")[0] in FAMILIES]
    fired = Counter()
    actionable = Counter()       # BLOCKER / REQUIRED / WARNING only
    could_run = Counter()        # the denominator, per check
    not_run = Counter()
    by_era = defaultdict(lambda: defaultdict(Counter))  # check -> era -> n
    sev = defaultdict(Counter)
    examined = 0
    with_sf = 0
    unreadable = []
    sf_unreadable = []
    per_file = {}

    for p in files:
        try:
            st = gemmi.read_structure(str(p))
            st.setup_entities()
            ctx = Context(model_path=str(p), st=st, cif=Cif(str(p)))
        except Exception as e:
            unreadable.append({"file": p.name,
                               "error": f"{type(e).__name__}: {e}"[:120]})
            continue
        # The reflection file is read through the package's own reader, so
        # that the benchmark measures the package and not a second
        # implementation of it.
        sfp = sfd / f"{p.stem}-sf.cif"
        if sfp.exists():
            ctx.sf_path = str(sfp)
            ctx.mtz, ctx.sf_format, errs = read_reflections(sfp)
            if ctx.mtz is None:
                ctx.sf_unreadable = [{"path": str(sfp), "errors": errs}]
                sf_unreadable.append({"file": sfp.name, "errors": errs})
            else:
                with_sf += 1
        examined += 1
        hits = []
        for name, fn, rq in checks:
            # A check that could not run is counted apart from one that
            # ran and did not fire. Several data checks return an empty list
            # when ctx.mtz is None, which is indistinguishable from
            # "examined and found nothing", and counting those as silence
            # would report a false-positive rate of zero for a family that
            # never ran.
            if unmet(ctx, rq):
                not_run[name] += 1
                continue
            could_run[name] += 1
            try:
                got = fn(ctx) or []
            except Exception as e:
                sev[name]["CRASH"] += 1
                hits.append({"check": name, "severity": "CRASH",
                             "summary": f"{type(e).__name__}: {e}"[:100]})
                continue
            era = era_of.get(p.stem.upper(), "unknown")
            by_era[name][era]["could_run"] += 1
            if got:
                fired[name] += 1
                by_era[name][era]["fired"] += 1
                if any(g.severity in ACTIONABLE for g in got):
                    actionable[name] += 1
                    by_era[name][era]["actionable"] += 1
                for g in got:
                    sev[name][g.severity] += 1
                hits.append({"check": name, "severity": got[0].severity,
                             "summary": got[0].summary[:120]})
        per_file[p.name] = hits

    out = {"directory": str(d),
           "sf_directory": str(sfd),
           # What the driver put in every context, stated in the record so
           # that it need not be inferred from the counts. An archive
           # coordinate file comes with no accompanying notes, so a check
           # that requires them cannot run on this cohort, and the record
           # says which inputs were supplied so that its coverage can be
           # read later. tests/test_cohort_coverage.py asserts the two agree.
           "context_inputs_supplied": ["cif", "st", "sf_path", "mtz"],
           "context_inputs_absent": ["notes", "notes_text", "notes_paths",
                                     "report"],
           "files_available": total_available,
           "files_examined": examined,
           "files_with_reflection_data": with_sf,
           "capped": bool(a.limit),
           "cap": a.limit or None,
           "unreadable": unreadable,
           "sf_unreadable": sf_unreadable,
           "checks_run": [n for n, _, _ in checks],
           "fired": dict(fired),
           "actionable": dict(actionable),
           "actionable_severities": list(ACTIONABLE),
           "could_run": dict(could_run),
           "not_run": dict(not_run),
           "by_era": {k: {e: dict(c) for e, c in v.items()}
                      for k, v in by_era.items()},
           "severities": {k: dict(v) for k, v in sev.items()},
           "per_file": per_file}
    (HERE / "false_positives.json").write_text(json.dumps(out, indent=1))

    print(f"directory      : {d}")
    print(f"files available: {total_available}")
    print(f"files examined : {examined}"
          + (f"   CAPPED at {a.limit}, so every figure below is a LOWER BOUND"
             if a.limit else ""))
    print(f"with reflections: {with_sf}   "
          f"({examined - with_sf} have none, so the data family cannot run "
          f"on them)")
    print(f"unreadable     : {len(unreadable)} (counted, not skipped silently)")
    print(f"reflection files supplied and unreadable: {len(sf_unreadable)}")
    print(f"checks run     : {len(checks)} over {len(FAMILIES)} families")
    print()
    print("EACH RATE IS AGAINST THE ENTRIES THAT CHECK COULD RUN ON, which "
          "is not the same number for every check.")
    print()
    print(f"{'check':34} {'act.':>5} {'of':>5} {'rate':>7}   "
          f"{'pre08':>7} {'from08':>7}   {'any':>5}  severities")
    for name, _, _ in checks:
        act = actionable.get(name, 0)
        den = could_run.get(name, 0)
        s = ", ".join(f"{k} {v}" for k, v in sorted(sev[name].items())) or "-"
        r = f"{act / den:7.1%}" if den else "      -"

        def era_rate(e):
            c = by_era[name].get(e) or {}
            d2 = c.get("could_run", 0)
            return f"{c.get('actionable', 0) / d2:7.1%}" if d2 else "      -"

        print(f"{name:34} {act:5} {den:5} {r}   "
              f"{era_rate('pre_2008')} {era_rate('from_2008')}   "
              f"{fired.get(name, 0):5}  {s}")
    print()
    print("  act. = entries with at least one BLOCKER, REQUIRED or WARNING. "
          "any = entries with any finding, INFO included, which is a "
          "confirmation and not something to act on.")

    print("\nWHAT THIS DOES NOT ESTABLISH: that a firing check is WRONG. A "
          "released entry can carry a real defect, so each rate is a CEILING "
          "on that check's false-positive rate, not a measurement of it. It "
          "also says nothing about checks that stay silent when they should "
          "fire, which is a different experiment.")
    print("\nA check with a denominator of 0 was never run on this cohort, "
          "so it has NO rate here. That is a statement about this run's "
          "inputs, not about the check.")
    if examined == 0:
        print("NOT A PASS: no file was examined.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
