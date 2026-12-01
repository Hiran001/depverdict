#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Where the surplus rows of a long outlier list come from.

A list is LONG when the validation-report reader matches more rows than the
report declares. The registered condition refuses such a list. Applied as
registered it refuses seven of the eight retained reports, so the cause is
measured before the condition is narrowed. Two causes are distinguishable
and they call for opposite actions:

  INTERLEAVED  the surplus rows sit among the declared ones, so truncating
               to the declared count returns the wrong rows and the reader
               is wrong about which residues the report listed.
  BEYOND       the surplus rows sit after the table ends, so truncating to
               the declared count returns exactly the table and the LONG
               state is an artefact of how far the scan window reaches.

The scan window runs from a list's declaration to the next declaration, and
to the end of the text when there is none, so a report's last list reaches
every table below it. The row pattern for a residue list is
"mol chain resnum resname", which matches the leading columns of several
other tables.

For each retained report the script prints the line number of every
matching row, the declared count, and whether the rows past it are
contiguous with the declared block or separated from it. The spacing of
rows inside the declared block is recorded beside the gap to the first
surplus row, for comparison.

Scope. A BEYOND result holds for the reports measured, not for every
report.

Run: python3 -I bench/measure_long_list_cause.py
Exit 0 measured, 2 an input or the reader was unavailable.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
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
OUT = ROOT / "bench" / "long_list_cause.json"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    try:
        from depverdict.diagnose import valreport_pdf as vp
    except ImportError as exc:
        print(f"could not import the reader: {exc}. NOT A PASS.")
        return 2
    if not SERIES.exists():
        print(f"{SERIES} is absent. NOT A PASS: nothing was measured.")
        return 2
    rows = json.loads(SERIES.read_text())["reports"]
    seen: dict = {}
    for r in rows:
        p = pathlib.Path(r["path"])
        if not p.exists():
            continue
        seen.setdefault(hashlib.sha256(p.read_bytes()).hexdigest()[:16], r)

    out = []
    for dg, r in sorted(seen.items(), key=lambda kv: kv[1]["label"]):
        try:
            text = vp.to_text(r["path"])
        except Exception as exc:                            # noqa: BLE001
            print(f"\n### {r['label']}: COULD NOT EXTRACT TEXT, "
                  f"{type(exc).__name__}. Not measured.")
            out.append({"label": r["label"], "digest": dg,
                        "measured": False,
                        "why": f"{type(exc).__name__}: {exc}"})
            continue
        lines = text.splitlines()
        for name, (dec_pat, row_pat, fields) in vp.DECLARED.items():
            dm = re.search(dec_pat, text)
            if not dm:
                continue
            declared = int(dm.group(1))
            start = next((i for i, ln in enumerate(lines)
                          if re.search(dec_pat, ln)), None)
            if start is None:
                continue
            end = len(lines)
            window_closed_by = "the end of the text"
            for j in range(start + 1, len(lines)):
                if vp.ANY_DECLARATION.search(lines[j]):
                    end = j
                    window_closed_by = (f"the next declaration at line {j}: "
                                        f"{lines[j].strip()[:60]}")
                    break
            rx = re.compile(row_pat)
            hits = []
            rest = lines[start + 1:end]
            for n, line in enumerate(rest):
                joined = line + " " + (rest[n + 1] if n + 1 < len(rest)
                                       else "")
                m = rx.search(line) or rx.search(joined)
                if m:
                    row = dict(zip(fields, m.groups()))
                    if row in [h[1] for h in hits]:
                        continue
                    hits.append((start + 1 + n, row))
            if len(hits) <= declared:
                continue
            kept = hits[:declared]
            surplus = hits[declared:]
            last_kept = kept[-1][0]
            first_surplus = surplus[0][0]
            gap = first_surplus - last_kept
            # The declared block is contiguous if no surplus row's line
            # falls inside its span.
            interleaved = [s for s in surplus if s[0] < last_kept]
            # The spacing inside the declared block, which is what a
            # threshold on the gap has to be separated from. A row pushed
            # out of the list by a contaminated line sits immediately after
            # the block, so the spacing shows how close "immediately" is.
            internal = [kept[i][0] - kept[i - 1][0]
                        for i in range(1, len(kept))]
            rec = {"label": r["label"], "digest": dg, "list": name,
                   "internal_gaps_max": max(internal) if internal else None,
                   "internal_gaps_p90": (
                       sorted(internal)[int(0.9 * (len(internal) - 1))]
                       if internal else None),
                   "internal_gaps_median": (
                       sorted(internal)[len(internal) // 2]
                       if internal else None),
                   "declared": declared, "matched": len(hits),
                   "surplus": len(surplus),
                   "window_closed_by": window_closed_by,
                   "last_declared_row_line": last_kept,
                   "first_surplus_row_line": first_surplus,
                   "lines_between": gap,
                   "surplus_rows_inside_the_declared_span":
                       len(interleaved),
                   "cause": ("INTERLEAVED" if interleaved else "BEYOND"),
                   "surplus_examples": [s[1] for s in surplus[:4]],
                   "measured": True}
            out.append(rec)
            print(f"\n### {r['label']}  {name}")
            print(f"    declares {declared}, matched {len(hits)}, surplus "
                  f"{len(surplus)}")
            print(f"    scan window closed by {window_closed_by}")
            print(f"    last declared row at line {last_kept}, first "
                  f"surplus at {first_surplus}, {gap} line(s) apart")
            print(f"    surplus rows inside the declared span: "
                  f"{len(interleaved)}  =>  {rec['cause']}")
            for s in surplus[:4]:
                print(f"      line {s[0]:5d}  {s[1]}")

    causes = {}
    for r in out:
        if r.get("measured") and r.get("cause"):
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    payload = {"lists": out, "causes": causes,
               "what_this_establishes":
                   "for each list longer than its declaration, whether the "
                   "surplus rows fall inside the span of the declared rows "
                   "or after it. INTERLEAVED means truncating to the "
                   "declared count returns the wrong rows. BEYOND means it "
                   "returns the table and the surplus is outside it. It "
                   "does NOT establish that a BEYOND surplus is harmless "
                   "for every report, only for these."}
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    print(f"  causes: " + (", ".join(f"{k} {v}" for k, v in sorted(
        causes.items())) or "none, no list was long"))
    if causes.get("INTERLEAVED"):
        print(f"  => {causes['INTERLEAVED']} list(s) have surplus rows "
              f"INSIDE the declared span, so the rows the reader returns "
              f"for those are not the report's list.")
    elif causes.get("BEYOND"):
        print(f"  => every long list's surplus falls AFTER the declared "
              f"rows, so the reader returns the table and the LONG state "
              f"reports how far the scan window reaches rather than a "
              f"defect in the report.")
    else:
        print("  => no list was long, so nothing was diagnosed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
