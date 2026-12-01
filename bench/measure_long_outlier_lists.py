#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How many retained reports declare fewer outliers than the reader matches.

The registered condition refuses a report whose outlier list is LONG, on
the ground that the reader cannot determine which of the matched rows are
the list. Whether that condition costs anything depends on how many real
reports produce it, which is what this script measures.

The reader is called in its default mode. In that mode
`valreport_pdf.outliers` raises `ReportUnreadable` for a report with a list
that does not reconcile with its declared count, LONG or SHORT. Such a
report is recorded here as unreadable, with the reader's message, and the
per-list states are tallied over the reports the reader returns.

The set is de-duplicated on content. A corpus assembled from a filesystem
counts a copy twice, and a document duplicated under two paths would be
counted as two independent reports. The digest of the bytes decides, and
the collapsed paths are printed.

Run: python3 -I bench/measure_long_outlier_lists.py
Exit 0 measured, 2 an input or the reader was unavailable.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: The validation-report series is read from a `depverdict-paper` checkout,
#: looked for beside this repository and then in the home directory.
#: `DEPVERDICT_PAPER` overrides both. An absent record is reported as absent
#: and the run is NOT A PASS: the script measures a corpus, and whether the
#: corpus is present is a property of the checkout.
def _series_record() -> pathlib.Path:
    env = os.environ.get("DEPVERDICT_PAPER")
    roots = ([pathlib.Path(env).expanduser()] if env else []) + [
        ROOT.parent / "depverdict-paper",
        pathlib.Path("~/depverdict-paper").expanduser(),
    ]
    rel = pathlib.Path("artefacts") / "series" / "validation_series.json"
    for r in roots:
        if (r / rel).is_file():
            return r / rel
    return roots[0] / rel


SERIES = _series_record()
OUT = ROOT / "bench" / "long_outlier_lists.json"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    try:
        from depverdict.diagnose import valreport_pdf as vp
    except ImportError as exc:
        print(f"could not import the reader: {exc}. NOT A PASS.")
        return 2
    if not SERIES.exists():
        print(f"{SERIES} is absent, so the retained set cannot be named "
              f"and nothing was measured. NOT A PASS.")
        return 2
    rows = json.loads(SERIES.read_text())["reports"]

    seen: dict = {}
    collapsed: dict = {}
    missing = []
    for r in rows:
        p = pathlib.Path(r["path"])
        if not p.exists():
            missing.append(r["path"])
            continue
        dg = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        if dg in seen:
            collapsed.setdefault(dg, []).append(r["path"])
            continue
        seen[dg] = r

    print(f"  retained set: {len(rows)} path(s) named, {len(missing)} "
          f"absent, {sum(len(v) for v in collapsed.values())} collapsed "
          f"as a duplicate of another by content, {len(seen)} distinct "
          f"report(s) measured")
    for dg, paths in collapsed.items():
        print(f"    duplicate of {seen[dg]['label']}: "
              f"{', '.join(pathlib.Path(x).name for x in paths)}")
    for m in missing:
        print(f"    ABSENT, so not measured: {m}")
    if not seen:
        print("  no report was readable, so this establishes nothing about "
              "the condition. NOT A PASS.")
        return 2

    out, states = [], {}
    for dg, r in sorted(seen.items(), key=lambda kv: kv[1]["label"]):
        rec = {"label": r["label"], "path": r["path"], "digest": dg}
        try:
            res = vp.outliers(r["path"])
            acc = res.get("accounting") or {}
            rec["accounting"] = acc
            rec["readable"] = True
            for k, v in acc.items():
                st = v.get("state")
                states[st] = states.get(st, 0) + 1
                if st and st != "OK":
                    rec.setdefault("not_ok", []).append(
                        {"list": k, **{kk: v[kk] for kk in sorted(v)}})
        except Exception as exc:                            # noqa: BLE001
            rec["readable"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"    {r['label']}: UNREADABLE TODAY, {rec['error'][:90]}")
        out.append(rec)

    n_long = sum(1 for r in out
                 for d in (r.get("not_ok") or []) if d["list"] and
                 d.get("state") == "LONG")
    lists_long = [(r["label"], d["list"], d.get("declared"),
                   d.get("rows_past_the_declared_count"))
                  for r in out for d in (r.get("not_ok") or [])
                  if d.get("state") == "LONG"]
    n_unreadable = sum(1 for r in out if not r.get("readable"))

    print(f"\n  list states across {len(out)} report(s): "
          + ", ".join(f"{k} {v}" for k, v in sorted(states.items())))
    print(f"  reports unreadable by the current reader: {n_unreadable}")
    print(f"  lists in state LONG: {len(lists_long)}")
    for lab, which, decl, surplus in lists_long:
        print(f"    {lab}: {which} declares {decl}, "
              f"{surplus} row(s) past it")

    payload = {"reports": out,
               "n_paths_named": len(rows),
               "n_distinct_by_content": len(seen),
               "n_collapsed_as_duplicates":
                   sum(len(v) for v in collapsed.values()),
               "n_absent": len(missing),
               "n_unreadable_today": n_unreadable,
               "lists_by_state": states,
               "lists_long": [list(x) for x in lists_long],
               "what_this_establishes":
                   "how many of the retained validation reports this reader "
                   "finds more matching rows in than the report declares. "
                   "It does NOT establish that a LONG list is a reading "
                   "artefact rather than a property of the report: that "
                   "needs the surplus rows inspected, and the surplus rows "
                   "are recorded here for that purpose."}
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    # The closing statement is chosen by what was measured. The registered
    # condition is kept as it stands only when no retained list is LONG.
    if lists_long:
        print(f"  => the registered condition needs narrowing: "
              f"{len(lists_long)} "
              f"list(s) in {len({x[0] for x in lists_long})} real report(s) "
              f"are LONG, so the condition would refuse work in hand.")
    else:
        print(f"  => no list in a report the reader returned is LONG, so the "
              f"condition refuses nothing among them. Constructed cases "
              f"are not run here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
