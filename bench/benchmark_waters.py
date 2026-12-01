#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Calibrate the water-triage thresholds across many deposited entries.

One entry cannot show whether a threshold is sound. If the rule flags a
similar modest fraction across a spread of resolutions, it is behaving like a
filter. If it flags most waters in some entry, the threshold is wrong rather
than the structure. The verdict printed is "too aggressive" when any entry
loses 50% or more of its waters.

The script downloads public validation reports for public entries and uploads
nothing.
"""
import gzip, json, pathlib, sys, urllib.request, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from depverdict.diagnose.valreport import ValidationReport
from depverdict.refine import waters

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "downloads" / "valreports"
CACHE.mkdir(parents=True, exist_ok=True)

ENTRIES = """1ONH 1EJG 3NIR 1US0 2VB1 5D8V 1W0N 4RDY 1BYI 1GWE
1X6Z 2FMA 3A0M 1F9Y 1I0T 2HXS 3B7Q 4EUL 5E5V 6C6L
1AHO 1CBN 2P74 3IP0 4LZT 5NW3 1MC2 2QXW 3PYP 4G5X""".split()


def report_for(pdb: str) -> ValidationReport | None:
    pdb = pdb.lower()
    dst = CACHE / f"{pdb}.xml"
    if not dst.exists():
        url = ("https://files.rcsb.org/pub/pdb/validation_reports/"
               f"{pdb[1:3]}/{pdb}/{pdb}_validation.xml.gz")
        try:
            with urllib.request.urlopen(url, timeout=40) as fh:
                dst.write_bytes(gzip.decompress(fh.read()))
        except Exception:
            return None
        time.sleep(0.3)
    try:
        return ValidationReport(str(dst))
    except Exception:
        return None


def main() -> int:
    rows = []
    print(f"  {'pdb':6} {'res(A)':>7} {'waters':>7} {'keep':>6} {'review':>7} "
          f"{'remove':>7} {'%rm':>6}")
    for pdb in ENTRIES:
        vr = report_for(pdb)
        if vr is None:
            continue
        res = vr.residues()
        v = waters.triage(res)
        if not v:
            continue
        s = waters.summarise(v)
        resn = (vr.entry or {}).get("resolution") if hasattr(vr, "entry") else None
        rows.append({"pdb": pdb, "resolution": resn, **s})
        print(f"  {pdb:6} {str(resn or '?'):>7} {s['n_waters']:7} {s['keep']:6} "
              f"{s['review']:7} {s['remove']:7} {s['pct_removed']:5.1f}%")

    if not rows:
        print("  no entries retrieved")
        return 1
    pct = sorted(r["pct_removed"] for r in rows)
    n = len(pct)
    med = pct[n // 2]
    print(f"\n  n = {n} entries, {sum(r['n_waters'] for r in rows)} waters total")
    print(f"  percent removed: min {pct[0]:.1f}, median {med:.1f}, max {pct[-1]:.1f}")
    worst = max(rows, key=lambda r: r["pct_removed"])
    print(f"  worst case: {worst['pdb']} at {worst['pct_removed']}% "
          f"of {worst['n_waters']} waters")
    verdict = ("thresholds behave like a filter"
               if pct[-1] < 50 else
               "THRESHOLDS TOO AGGRESSIVE: an entry loses most of its waters")
    print(f"  -> {verdict}")
    (HERE / "waters_calibration.json").write_text(json.dumps(rows, indent=1))
    print(f"  saved {HERE/'waters_calibration.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
