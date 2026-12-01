#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What do the archive's own validation reports say is normal?

An empirical distribution is used because the sources consulted publish
no acceptance threshold for these metrics. The wwPDB flags a residue
above RSRZ 2 as a poor fit and converts each chain's percentage into a
percentile against the archive, but publishes no acceptable percentage. A
journal's data table asks for completeness and mean I/sigma figures and
says nothing about geometry outlier counts. So "what is normal" is
measured, from the material the archive publishes for the purpose: a
validation report per entry, in the same format as the reports the
package reads.

Counted per entry, from the same fields the package reads:

  * the four kinds of the non-negotiable tier, covalent geometry:
    bond-outlier, angle-outlier, chiral-outlier and plane-outlier, as
    counts, because a standard of zero is a statement about a count;
  * percent-RSRZ-outliers, clashscore, percent-rota-outliers,
    percent-rama-outliers and DataCompleteness, as the report states
    them;
  * symm-clash, because a report can state none for a model that has
    contacts across symmetry images, so the archive-wide rate of a
    reported zero is recorded.

An entry whose report cannot be read is named and counted in the record,
so that the distribution states the set of entries it covers.

No upload: every request is a GET of a public archive file.

    python3 -I bench/measure_archive_standards.py --cache DIR
        [-d COHORT_DIR] [-n N] [-o OUT]
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import statistics
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The archive's own validation reports. The second is the fallback and
#: serves uncompressed XML.
URLS = (
    "https://files.rcsb.org/pub/pdb/validation_reports/"
    "{mid}/{low}/{low}_validation.xml.gz",
    "https://www.ebi.ac.uk/pdbe/entry-files/download/{low}_validation.xml",
)

#: Counted as counts, because a standard of zero is about a count.
COUNT_KINDS = ("bond-outlier", "angle-outlier", "chiral-outlier",
               "plane-outlier", "symm-clash")
#: Read from the Entry element as the report states them.
ENTRY_FIELDS = ("percent-RSRZ-outliers", "clashscore",
                "percent-rota-outliers", "percent-rama-outliers",
                "DataCompleteness", "PDB-resolution", "PDB-Rfree",
                "absolute-percentile-percent-RSRZ-outliers")


def fetch(pdbid: str, cache: pathlib.Path) -> bytes | None:
    low = pdbid.lower()
    dest = cache / f"{low}_validation.xml"
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    for tmpl in URLS:
        url = tmpl.format(low=low, mid=low[1:3])
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                raw = fh.read()
        except (urllib.error.URLError, OSError):
            continue
        if raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                continue
        if raw.lstrip()[:5] != b"<?xml":
            continue
        dest.write_bytes(raw)
        return raw
    return None


def parse(raw: bytes) -> dict:
    root = ET.fromstring(raw)
    e = root.find("Entry")
    if e is None:
        raise ValueError("no Entry element")
    out = {"counts": {k: sum(1 for _ in root.iter(k))
                      for k in COUNT_KINDS}}
    for f in ENTRY_FIELDS:
        v = e.get(f)
        try:
            out[f] = float(v)
        except (TypeError, ValueError):
            out[f] = None
    return out


def summarise(vals, name):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return {"quantity": name, "status": "NOT MEASURED", "n": 0,
                "reason": "no report stated this field"}
    q = statistics.quantiles(vals, n=100) if len(vals) >= 100 else None
    return {"quantity": name, "status": "MEASURED", "n": len(vals),
            "min": vals[0], "max": vals[-1],
            "median": statistics.median(vals),
            "p50": statistics.median(vals),
            "p75": round(q[74], 3) if q else None,
            "p90": round(q[89], 3) if q else None,
            "p95": round(q[94], 3) if q else None,
            "p99": round(q[98], 3) if q else None,
            "n_zero": sum(1 for v in vals if v == 0),
            "fraction_zero": round(sum(1 for v in vals if v == 0)
                                   / len(vals), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", default="bench/cohort_files")
    ap.add_argument("-n", type=int, default=0,
                    help="stop after N entries; 0 means all")
    ap.add_argument("-o", "--out", dest="out",
                    default="bench/archive_standards.json")
    ap.add_argument("--cache",
                    default=None,
                    help="directory of cached validation reports. "
                         "Required: there is no sensible default, a "
                         "path on one machine being nobody else's")
    a = ap.parse_args()

    cache = pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted({p.name.split("-")[0].split(".")[0].upper()
                  for p in pathlib.Path(a.d).glob("*.cif")})
    if a.n:
        ids = ids[: a.n]

    rows, failed = {}, {}
    for i, pid in enumerate(ids, 1):
        raw = fetch(pid, cache)
        if raw is None:
            failed[pid] = "could not be downloaded"
        else:
            try:
                rows[pid] = parse(raw)
            except Exception as exc:                       # noqa: BLE001
                failed[pid] = f"{type(exc).__name__}: {exc}"
        if i % 25 == 0:
            print(f"  {i}/{len(ids)}, {len(failed)} unreadable",
                  flush=True)

    rec = {"generator": str(pathlib.Path(__file__).resolve().relative_to(ROOT)), "entries_requested": len(ids),
           "entries_read": len(rows),
           "entries_unreadable": failed,
           "counts": {}, "fields": {}, "entries": rows,
           "what_this_does_not_establish": (
               "that these figures are a requirement. They are what the "
               "archive contains, which answers 'is this unusual' and "
               "not 'is this acceptable'. No source consulted publishes "
               "an acceptable percentage for any of them.")}
    for k in COUNT_KINDS:
        rec["counts"][k] = summarise([r["counts"][k] for r in rows.values()],
                                     f"{k} count")
    for f in ENTRY_FIELDS:
        rec["fields"][f] = summarise([r[f] for r in rows.values()], f)

    pathlib.Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")

    print(f"\n{len(rows)} reports read, {len(failed)} unreadable")
    print("\nTHE FOUR HELD NON-NEGOTIABLE, plus symmetry clashes, as COUNTS")
    print(f"{'kind':>16} {'n':>5} {'zero':>12} {'median':>7} {'p90':>7} "
          f"{'p99':>8} {'max':>8}")
    for k in COUNT_KINDS:
        s = rec["counts"][k]
        if s["status"] != "MEASURED":
            print(f"{k:>16}  NOT MEASURED: {s['reason']}")
            continue
        print(f"{k:>16} {s['n']:>5} {s['n_zero']:>5} "
              f"({100*s['fraction_zero']:>4.1f}%) {s['median']:>7.1f} "
              f"{(s['p90'] or 0):>7.1f} {(s['p99'] or 0):>8.1f} "
              f"{s['max']:>8.0f}")
    print("\nAS THE REPORT STATES THEM")
    print(f"{'field':>42} {'n':>5} {'median':>8} {'p75':>8} {'p90':>8} "
          f"{'p95':>8}")
    for f in ENTRY_FIELDS:
        s = rec["fields"][f]
        if s["status"] != "MEASURED":
            print(f"{f:>42}  NOT MEASURED")
            continue
        print(f"{f:>42} {s['n']:>5} {s['median']:>8.2f} "
              f"{(s['p75'] or 0):>8.2f} {(s['p90'] or 0):>8.2f} "
              f"{(s['p95'] or 0):>8.2f}")
    print(f"\nwrote {a.out}")
    if failed:
        print(f"unreadable: {sorted(failed)[:8]}"
              + (" ..." if len(failed) > 8 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
