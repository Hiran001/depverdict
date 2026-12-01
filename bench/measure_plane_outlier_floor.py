#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Where the archive's side-chain planarity flags begin, as an RMS deviation.

The wwPDB validation schema (v6.06, element `plane-outlier`, type
`sidechain`) flags a side-chain or base planar group where an atom lies
more than six times further from the fitted plane than an expected
distance the wwPDB pre-calculated in 2012, and it reports the group's RMS
deviation from that plane as `planeRMSD`. The expected distances are not
published with the schema, so the archive's rule cannot be reproduced from
it. A released report does carry the RMS deviation of every side-chain
group it flagged, and the lowest of those is where the archive's flags
begin. That figure is what this script measures.

The report prints `planeRMSD` to two decimals, so the floor is a rounded
value: a group recorded at the floor sat within half a unit of the last
digit of it.

Read from validation XML already on disk; nothing is fetched. Each report
file is read once, by content digest, so a copy kept under a second name is
not counted twice. A report that does not parse is named and counted.

    python3 -I bench/measure_plane_outlier_floor.py -d COHORT_DIR [-o OUT]

Writes `bench/plane_outlier_floor.json` by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "bench" / "plane_outlier_floor.json"


def measure(cohort: pathlib.Path) -> dict:
    files = sorted(cohort.glob("*.xml"))
    by_digest: dict = {}
    duplicates: dict = {}
    for f in files:
        d = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        if d in by_digest:
            duplicates.setdefault(by_digest[d].name, []).append(f.name)
            continue
        by_digest[d] = f
    unreadable: dict = {}
    types: dict = {}
    by_resname: dict = {}
    rows = []
    for d, f in sorted(by_digest.items(), key=lambda kv: kv[1].name):
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError as exc:
            unreadable[f.name] = f"{type(exc).__name__}: {exc}"
            continue
        for m in root.iter("ModelledSubgroup"):
            for o in m.findall("plane-outlier"):
                t = o.get("type") or "unstated"
                types[t] = types.get(t, 0) + 1
                if t != "sidechain" or o.get("planeRMSD") is None:
                    continue
                v = float(o.get("planeRMSD"))
                name = m.get("resname") or "?"
                by_resname.setdefault(name, []).append(v)
                rows.append({"report": f.name, "chain": m.get("chain"),
                             "resnum": m.get("resnum"), "resname": name,
                             "plane_rmsd_A": v})
    values = sorted(r["plane_rmsd_A"] for r in rows)
    return {
        "generator": "bench/measure_plane_outlier_floor.py",
        "cohort_directory_name": cohort.name,
        "reports_found": len(files),
        "reports_read": len(by_digest) - len(unreadable),
        "reports_unreadable": unreadable,
        "duplicate_copies_collapsed": duplicates,
        "report_digests_sha256_16": {f.name: d
                                     for d, f in sorted(by_digest.items())},
        "plane_outliers_by_type": dict(sorted(types.items())),
        "n_sidechain_rows": len(rows),
        "lowest_plane_rmsd_A": values[0] if values else None,
        "highest_plane_rmsd_A": values[-1] if values else None,
        "n_rows_at_the_lowest": sum(1 for v in values if values
                                    and v == values[0]),
        "by_resname": {k: {"n": len(v), "min": min(v), "max": max(v)}
                       for k, v in sorted(by_resname.items())},
        "rows": rows,
        "what_this_is": (
            "the planeRMSD of every side-chain plane-outlier in the reports "
            "read, and the lowest of them, which is where the archive's "
            "side-chain planarity flags begin on this set. It is not the "
            "archive's rule, which is per atom against expected distances "
            "the schema does not publish, and the reports list only groups "
            "that were flagged, so how many groups above this figure the "
            "archive did NOT flag is not measured here"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-d", "--cohort", required=True,
                    help="a directory of wwPDB validation XML files")
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    cohort = pathlib.Path(a.cohort)
    if not cohort.is_dir():
        print(f"{cohort} is not a directory", file=sys.stderr)
        return 2
    rec = measure(cohort)
    if not rec["reports_read"]:
        print("no report could be read, so nothing was measured",
              file=sys.stderr)
        return 2
    pathlib.Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"{rec['reports_read']} report(s) read, {rec['n_sidechain_rows']} "
          f"side-chain plane outlier(s), lowest planeRMSD "
          f"{rec['lowest_plane_rmsd_A']} A at {rec['n_rows_at_the_lowest']} "
          f"row(s); written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
