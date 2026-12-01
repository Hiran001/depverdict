# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The new check `ligand.declared_link` over the 200-entry released cohort:
how many findings, of which severity, on which entries. The cohort is
`bench/cohort.json`'s selected entries; models from `bench/cohort_files`.
Writes bench/declared_link_cohort.json. Prints the counts.

Every declared disulfide is measured as well, with the measurement the
check makes (`state.declared_links`), and the record carries how many
were measured, how many lie past the sulfur radii sum and past the
bonding bar, and the longest. `checks.ligand.DISULFIDE_COHORT_LONGEST_A`
is that longest separation, and the stretched-disulfide window is
derived from it.

Exit 0 every entry was read, 3 the cohort's model files are absent here
(nothing is written, so a complete record is not replaced by an empty
one), 1 an entry could not be read (the record is written, naming it)."""
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict import run
from depverdict.checks import ligand as L
from depverdict.orchestrate import state as S

BENCH = ROOT / "bench"
cohort = json.loads((BENCH / "cohort.json").read_text())
ids = [i for cell in cohort["cells"].values() for i in cell["selected"]]
assert len(ids) == len(set(ids)) == 200, (len(ids), len(set(ids)))
out, by_sev, unread = [], collections.Counter(), []
disulfides = []
for pid in ids:
    m = BENCH / "cohort_files" / f"{pid}.cif"
    if not m.is_file():
        unread.append({"id": pid, "why": "no model file"})
        continue
    try:
        ctx = run.build_context(str(m))
        f = L.declared_link(ctx)
        rows = (S.declared_links(ctx.st, str(m))["rows"]
                if ctx.st is not None else [])
    except Exception as exc:                                  # noqa: BLE001
        unread.append({"id": pid, "why": f"{type(exc).__name__}: {exc}"[:300]})
        continue
    for x in f:
        by_sev[x.severity] += 1
        out.append({"id": pid, "severity": x.severity, "summary": x.summary})
    for r in rows:
        if r.get("type") == "disulfide" and r.get("distance_A") is not None:
            disulfides.append({"id": pid, "link": r.get("id"),
                               "distance_A": r["distance_A"],
                               "radii_sum_A": round(
                                   r["bar_A"] - S.DECLARED_LINK_SLACK_A, 3),
                               "bonded": r.get("bonded")})
missing = [u for u in unread if u["why"] == "no model file"]
if missing:
    print(f"NOT A PASS: {len(missing)} of {len(ids)} cohort model files are "
          f"absent under {BENCH / 'cohort_files'}; nothing was measured and "
          f"nothing was written. Fetch the cohort with bench/fetch_cohort.py.")
    sys.exit(3)
rec = {"entries": len(ids), "read": len(ids) - len(unread),
       "unread": unread, "findings_by_severity": dict(by_sev),
       "entries_with_a_blocker": sorted({o["id"] for o in out
                                         if o["severity"] == "BLOCKER"}),
       "findings": out,
       "declared_disulfides": {
           "measured": len(disulfides),
           "past_the_radii_sum": sum(1 for d in disulfides
                                     if d["distance_A"] > d["radii_sum_A"]),
           "past_the_bonding_bar": sorted(
               (d for d in disulfides if d["bonded"] is False),
               key=lambda d: -d["distance_A"]),
           "longest": (max(disulfides, key=lambda d: d["distance_A"])
                       if disulfides else None)}}
(BENCH / "declared_link_cohort.json").write_text(
    json.dumps(rec, indent=2))
print(json.dumps({k: rec[k] for k in ("entries", "read",
                                      "findings_by_severity",
                                      "entries_with_a_blocker")}))
print("declared disulfides:", json.dumps(
    {k: v for k, v in rec["declared_disulfides"].items()
     if k != "past_the_bonding_bar"}))
print("unread:", len(unread), unread[:3])
sys.exit(1 if unread else 0)
