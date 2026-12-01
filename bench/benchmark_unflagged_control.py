#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Post hoc control for the density-vs-geometry result.

The pre-registered analysis measures the fraction of geometry-flagged residues
that sit in poor density, of which the headline is 33.4% for Ramachandran
outliers. That fraction can only be judged against the same fraction among
unflagged residues: if a third of all residues sat in poor density, it would
carry no information.

This script computes the identical binary (RSCC < 0.70 or RSRZ > 2.0) for
residues the validation report does not flag, over the same 220 entries and
the same cached reports, and reports the enrichment.

Declared post hoc: the control is not part of the pre-registration. The
threshold is the pre-registered one, fixed before any report was fetched, so
the comparison group is the only addition and the criterion is unchanged.
"""
import gzip, json, math, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict.diagnose.valreport import ValidationReport      # noqa: E402

CACHE = ROOT / "bench" / "reports"
POOR_RSCC, POOR_RSRZ = 0.70, 2.0
FLAGS = ("ramachandran", "rotamer", "clash")


def is_poor(rscc, rsrz):
    return ((rscc is not None and rscc < POOR_RSCC) or
            (rsrz is not None and rsrz > POOR_RSRZ))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (max(0.0, c-h), min(1.0, c+h))


def main() -> int:
    files = sorted(CACHE.glob("*.xml.gz"))
    print(f"  reading {len(files)} cached validation reports\n")
    flagged_poor = flagged_n = 0
    unflagged_poor = unflagged_n = 0
    per_flag = {f: [0, 0] for f in FLAGS}
    entries = 0
    # Reports that parsed and reports that contributed are counted
    # separately. An entry whose validation run did not attempt the
    # electron-density step carries no per-residue RSCC or RSRZ, so it
    # supplies no residue to either arm, and `entries` alone would be a
    # denominator larger than the set compared.
    entries_with_a_fit_value = 0
    entries_with_no_fit_value = []

    for f in files:
        try:
            tmp = ROOT / "bench" / "_tmp.xml"
            tmp.write_bytes(gzip.decompress(f.read_bytes()))
            vr = ValidationReport(str(tmp))
            rows = vr.residues()
        except Exception:
            continue
        entries += 1
        _contributed = 0
        for r in rows:
            rscc, rsrz = r.get("rscc"), r.get("rsrz")
            if rscc is None and rsrz is None:
                continue
            reasons = []
            if r.get("rama") == "OUTLIER":
                reasons.append("ramachandran")
            if r.get("rota") == "OUTLIER":
                reasons.append("rotamer")
            if r.get("n_clashes"):
                reasons.append("clash")
            poor = is_poor(rscc, rsrz)
            if reasons:
                flagged_n += 1
                flagged_poor += poor
                for x in reasons:
                    per_flag[x][1] += 1
                    per_flag[x][0] += poor
            else:
                unflagged_n += 1
                unflagged_poor += poor
            _contributed += 1
        if _contributed:
            entries_with_a_fit_value += 1
        else:
            entries_with_no_fit_value.append(f.name.split(".")[0])
    (ROOT / "bench" / "_tmp.xml").unlink(missing_ok=True)

    ur = unflagged_poor / unflagged_n if unflagged_n else 0
    fr = flagged_poor / flagged_n if flagged_n else 0
    ulo, uhi = wilson(unflagged_poor, unflagged_n)
    print(f"  entries parsed: {entries}\n")
    print(f"  {'group':22} {'poor':>8} {'n':>9} {'rate':>7}  95% CI")
    print(f"  {'UNFLAGGED (control)':22} {unflagged_poor:8,} {unflagged_n:9,} "
          f"{ur:6.1%}  [{ulo:.1%}, {uhi:.1%}]")
    flo, fhi = wilson(flagged_poor, flagged_n)
    print(f"  {'any geometry flag':22} {flagged_poor:8,} {flagged_n:9,} "
          f"{fr:6.1%}  [{flo:.1%}, {fhi:.1%}]")
    for f in FLAGS:
        k, n = per_flag[f]
        lo, hi = wilson(k, n)
        rr = (k/n)/ur if ur and n else float("nan")
        print(f"  {f:22} {k:8,} {n:9,} {k/max(n,1):6.1%}  "
              f"[{lo:.1%}, {hi:.1%}]   enrichment {rr:4.1f}x")

    print(f"\n  entries that parsed          : {entries}")
    print(f"  entries supplying a fit value: {entries_with_a_fit_value}")
    print(f"  entries supplying none       : "
          f"{len(entries_with_no_fit_value)}")
    out = {"threshold": {"rscc_lt": POOR_RSCC, "rsrz_gt": POOR_RSRZ},
           "entries": entries,
           "entries_parsed": entries,
           "entries_supplying_a_fit_value": entries_with_a_fit_value,
           "entries_supplying_no_fit_value":
               len(entries_with_no_fit_value),
           "entries_supplying_no_fit_value_examples":
               sorted(entries_with_no_fit_value)[:8],
           "denominator": (
               "every rate here is over the residues of the "
               f"{entries_with_a_fit_value} entries that supply at least one "
               f"residue with RSCC or RSRZ. The other "
               f"{len(entries_with_no_fit_value)} parsed and contributed "
               "nothing: their validation run did not attempt the "
               "electron-density step, which the report records in "
               "`attemptedValidationSteps`, and they carry no `DCC_R` "
               "either. They are therefore not a random subset, and "
               "`entries` below is the number of reports read rather than "
               "the number compared."),
           "unflagged": {"poor": unflagged_poor, "n": unflagged_n,
                         "rate": ur, "ci": [ulo, uhi]},
           "flagged_any": {"poor": flagged_poor, "n": flagged_n, "rate": fr},
           "by_flag": {f: {"poor": per_flag[f][0], "n": per_flag[f][1],
                           "rate": per_flag[f][0]/max(per_flag[f][1], 1),
                           "enrichment_vs_unflagged":
                               (per_flag[f][0]/max(per_flag[f][1],1))/ur if ur else None}
                       for f in FLAGS},
           "declared": "post-hoc control; threshold unchanged from pre-registration"}
    (ROOT / "bench" / "unflagged_control.json").write_text(json.dumps(out, indent=1))
    print(f"\n  saved bench/unflagged_control.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
