#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which numerator reproduces the archive's DataCompleteness, and what the
completeness target costs in false positives over released entries.

`data.completeness` raises UPSTREAM when a figure falls below its target.
A check that raises on correct released work costs its user more than it
gives, so the rate at which the target fires is measured over the
benchmark cohort, for each candidate numerator separately.

Three candidate numerators, over the unique set generated from the cell
and the space group out to the limit the deposition states:

  intensity   a reflection counts where its intensity is positive
  amplitude   a reflection counts where its amplitude is positive
  rows        every usable row counts

The measurement is independent of the package. The numerator and the
denominator are built here from `gemmi` directly, so a defect in the
package's own selection cannot hide in it. Where a cached wwPDB
validation report is available, the intensity and amplitude candidates
are compared against the archive's own `DataCompleteness` for that
entry, which is the external standard available. The comparison is made
only on entries that carry both quantities and on which the two counts
differ by at least 0.5 points.

The script also counts the entries whose own stated completeness is below
the journal disclosure thresholds, and writes
`bench/completeness_numerator.json`.

Scope. The archive's convention is inferred from agreement with its
reported figure over the entries here, not read from a specification. An
entry where the two candidates coincide is evidence for neither and is
excluded from the tally. A rate over this cohort is not a rate over the
archive.

Exit 0 when the measurement ran, 2 when the cohort or its structure
factors are absent or nothing was measurable.
"""
from __future__ import annotations

import gzip
import json
import math
import pathlib
import re
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"
OUT = ROOT / "bench" / "completeness_numerator.json"

#: Cached validation reports, if a previous run fetched any. Absent is
#: normal and is reported rather than treated as a failure.
VALXML = [ROOT / "bench" / "valxml"]

#: The target `data.completeness` applies. Read from the module rather
#: than retyped, so this measurement cannot disagree with the check.
sys.path.insert(0, str(ROOT))
from depverdict.checks.data import COMPLETENESS_TARGET_PCT as TARGET  # noqa

#: Two candidates within this many points are not distinguishable on this
#: entry, so it is no evidence for either.
TIE_PTS = 0.5


def reported(entry: str):
    for d in VALXML:
        g = d / f"{entry.lower()}.xml.gz"
        if not g.is_file():
            continue
        try:
            t = gzip.open(g, "rt", errors="replace").read()
        except OSError:
            continue
        m = re.search(r'DataCompleteness="([\d.]+)"', t)
        if m:
            return float(m.group(1))
    return None


def measure(sfp: pathlib.Path):
    entry = sfp.name[:-7]
    cp = COHORT / f"{entry}.cif"
    if not cp.is_file():
        return None
    try:
        rb = gemmi.as_refln_blocks(gemmi.cif.read(str(sfp)))[0]
        blk = gemmi.cif.read(str(cp)).sole_block()
    except Exception:                                        # noqa: BLE001
        return None
    # The depositor's own stated figures. They are the quantity a
    # journal's data-collection table reports, and therefore the quantity
    # its disclosure threshold applies to, and they are distinct from
    # anything computed here from the reflections.
    def _f(tag):
        v = blk.find_value(tag)
        try:
            return float(v) if v not in (None, ".", "?") else None
        except ValueError:
            return None
    stated_all = _f("_reflns.percent_possible_obs")
    stated_outer = None
    try:
        tab = blk.find("_reflns_shell.", ["?d_res_high",
                                          "?percent_possible_all",
                                          "?percent_possible_obs"])
        best = None
        for row in tab:
            try:
                d = float(row[0])
            except Exception:                                # noqa: BLE001
                continue
            for i in (1, 2):
                try:
                    pv = float(row[i])
                except Exception:                            # noqa: BLE001
                    continue
                if best is None or d < best[0]:
                    best = (d, pv)
                break
        stated_outer = best[1] if best else None
    except Exception:                                        # noqa: BLE001
        stated_outer = None

    dmin = blk.find_value("_refine.ls_d_res_high")
    try:
        dmin = float(dmin) if dmin not in (None, ".", "?") else None
    except ValueError:
        dmin = None
    cell, sg = rb.cell, rb.spacegroup
    if dmin is None or cell is None or sg is None:
        return None

    labs = rb.column_labels()
    has_i = "intensity_meas" in labs
    has_f = "F_meas_au" in labs
    if not (has_i or has_f):
        return None

    try:
        hkl = [tuple(int(x) for x in r) for r in rb.make_miller_array()]
        dd = [cell.calculate_d(h) for h in hkl]
        denom = len(gemmi.make_miller_array(cell, sg, dmin, 0.0))
    except Exception:                                        # noqa: BLE001
        return None
    if not denom:
        return None

    def positive(value_tag, sigma_tag):
        try:
            v = list(rb.make_float_array(value_tag, float("nan")))
        except Exception:                                    # noqa: BLE001
            return None
        try:
            sgm = list(rb.make_float_array(sigma_tag, float("nan")))
        except Exception:                                    # noqa: BLE001
            sgm = [1.0] * len(v)
        n = sum(1 for d, a, s in zip(dd, v, sgm)
                if d >= dmin and math.isfinite(a) and a > 0
                and (not math.isfinite(s) or s > 0))
        return round(100 * n / denom, 2)

    cand = {}
    if has_i:
        cand["intensity"] = positive("intensity_meas", "intensity_sigma")
    if has_f:
        cand["amplitude"] = positive("F_meas_au", "F_meas_sigma_au")
    cand["rows"] = round(100 * sum(1 for d in dd if d >= dmin) / denom, 2)
    cand = {k: v for k, v in cand.items() if v is not None}
    if not cand:
        return None

    return {"entry": entry, "d_min": dmin, "predicted_unique": denom,
            "stated_overall": stated_all, "stated_outer": stated_outer,
            "has_intensities": has_i, "has_amplitudes": has_f,
            "candidates": cand, "archive_reported": reported(entry)}


def main() -> int:
    if not COHORT.is_dir():
        print(f"NOT A PASS: {COHORT} is absent, so nothing was measured. "
              f"The cohort is fetched by bench/fetch_cohort.py and is not "
              f"part of this repository.")
        return 2
    sfs = sorted(COHORT.glob("*-sf.cif"))
    if not sfs:
        print(f"NOT A PASS: no structure factors under {COHORT}, so "
              f"nothing was measured.")
        return 2

    rows = [r for r in (measure(p) for p in sfs) if r]
    print(f"  cohort structure-factor files : {len(sfs)}")
    print(f"  measured                      : {len(rows)}")
    print(f"  not measurable                : {len(sfs) - len(rows)}")
    if not rows:
        print("NOT A PASS: nothing was measurable, so nothing is "
              "established.")
        return 2

    both = [r for r in rows if r["has_intensities"] and r["has_amplitudes"]]
    print(f"  carrying BOTH quantities      : {len(both)}")

    # Which candidate agrees with the archive, counted only over entries
    # where the candidates differ.
    judged = [r for r in rows if r["archive_reported"] is not None]

    # Only a file carrying both quantities can separate intensity from
    # amplitude. On a file carrying one, the only difference available is
    # the positive count against every usable row, which is a different
    # question. Pooling the two kinds of file reverses the answer: over
    # the pooled set intensity leads 19 of 36 against amplitude's 12, and
    # over the dual-quantity files alone amplitude leads 11 of 12 against
    # none. The tally is therefore taken over the dual-quantity files,
    # which are the ones that can discriminate.
    disc, agree = [], {}
    for r in judged:
        c = r["candidates"]
        if not (r["has_intensities"] and r["has_amplitudes"]):
            continue
        if "intensity" not in c or "amplitude" not in c:
            continue
        if abs(c["intensity"] - c["amplitude"]) < TIE_PTS:
            continue
        disc.append(r)
        pair = {k: c[k] for k in ("intensity", "amplitude")}
        best = min(pair, key=lambda k: abs(pair[k] - r["archive_reported"]))
        within = abs(pair[best] - r["archive_reported"]) <= 0.3
        agree[best] = agree.get(best, 0) + (1 if within else 0)
    print(f"  with a cached archive figure  : {len(judged)}")
    print(f"  DISCRIMINATING for the convention: {len(disc)} "
          f"(carry BOTH quantities, and the two counts differ by more "
          f"than {TIE_PTS} points)")
    if disc:
        for k in sorted(agree):
            print(f"      {k:<10} matches the archive within 0.3 pts on "
                  f"{agree[k]} of {len(disc)}")
    else:
        print("      NO VERDICT on the convention: no entry here "
              "distinguishes the candidates, so this run is no evidence "
              "for any of them.")

    # The false-positive rate of the target, per candidate.
    print(f"\n  the target is {TARGET} per cent. Entries it would put "
          f"below target, by numerator:")
    for name in ("intensity", "amplitude", "rows"):
        have = [r for r in rows if name in r["candidates"]]
        if not have:
            print(f"      {name:<10} no entry carries it")
            continue
        fires = [r for r in have if r["candidates"][name] < TARGET]
        print(f"      {name:<10} {len(fires):3d} of {len(have):3d} "
              f"({100 * len(fires) / len(have):5.1f} per cent)")

    # The rate under the package's own selector, amplitudes where
    # present, which is the rate a user meets.
    picked = []
    for r in rows:
        kind = ("amplitude" if r["has_amplitudes"]
                else "intensity" if r["has_intensities"] else None)
        if kind and kind in r["candidates"]:
            picked.append((r["entry"], kind, r["candidates"][kind]))
    fires = [p for p in picked if p[2] < TARGET]
    print(f"\n  UNDER THE PACKAGE'S SELECTOR (amplitudes where present): "
          f"{len(fires)} of {len(picked)} below target "
          f"({100 * len(fires) / len(picked):.1f} per cent)")
    for e, k, v in sorted(fires, key=lambda x: x[2])[:8]:
        print(f"      {e}  {k:<10} {v}")

    # The journal condition, on the quantity it applies to.
    #
    # Acta Crystallographica Section F asks for a written explanation in
    # the data table where completeness is below 93 per cent overall or
    # below 70 per cent in the outer shell. That table reports the
    # depositor's processing figures, so the condition is measured here
    # against `_reflns.percent_possible_obs` and the outermost
    # `_reflns_shell` row, not against anything computed from the
    # reflections.
    print("\n  THE JOURNAL DISCLOSURE CONDITION, on the depositor's own "
          "stated figures:")
    have_all = [r for r in rows if r.get("stated_overall") is not None]
    have_out = [r for r in rows if r.get("stated_outer") is not None]
    if have_all:
        lo = [r for r in have_all if r["stated_overall"] < 93.0]
        print(f"      stated overall below 93  : {len(lo)} of "
              f"{len(have_all)} ({100 * len(lo) / len(have_all):.1f} "
              f"per cent)")
    else:
        print("      stated overall           : NO VERDICT, no entry "
              "here carries _reflns.percent_possible_obs")
    if have_out:
        lo = [r for r in have_out if r["stated_outer"] < 70.0]
        print(f"      stated outer shell below 70: {len(lo)} of "
              f"{len(have_out)} ({100 * len(lo) / len(have_out):.1f} "
              f"per cent)")
    else:
        print("      stated outer shell       : NO VERDICT, no entry "
              "here carries an outermost _reflns_shell percentage")
    print(f"      entries carrying NEITHER stated figure: "
          f"{len(rows) - len({id(r) for r in have_all} | {id(r) for r in have_out})}")

    # The counts for the journal condition are written to the record,
    # so that a figure quoted from them in shipped source rests on an
    # artefact. Their denominator is a subset of the cohort: the entries
    # that state a processing completeness.
    _have_all = [r for r in rows if r.get("stated_overall") is not None]
    _below = [r for r in _have_all if r["stated_overall"] < 93.0]
    OUT.write_text(json.dumps(
        {"target_pct": TARGET, "tie_points": TIE_PTS,
         "journal_overall_threshold_pct": 93.0,
         "entries_stating_overall_completeness": len(_have_all),
         "entries_below_the_journal_overall_threshold": len(_below),
         "cohort_files": len(sfs), "measured": len(rows),
         "carrying_both": len(both),
         "with_archive_figure": len(judged),
         "discriminating": len(disc),
         "agreement_within_0.3pts": agree,
         "below_target_under_selector": len(fires),
         "selector_denominator": len(picked),
         "rows": rows}, indent=1) + "\n")
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    print("  WHAT THIS DOES NOT ESTABLISH: the archive's convention is "
          "INFERRED from agreement over the entries here and is not read "
          "from a specification, an entry where two candidates coincide is "
          "evidence for neither and is excluded from the tally, and a "
          "false-positive rate over this cohort is not a rate over the "
          "archive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
