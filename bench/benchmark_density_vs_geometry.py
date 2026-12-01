#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does a geometry flag mean the geometry is wrong, or that the density is poor?

The rule under test, on which the diagnostic approach rests:

  before acting on a geometry outlier, check whether its atoms are in density,
  because if they are not, changing the geometry is the wrong response

The standard is the wwPDB validation report itself, which carries both halves per
residue: the geometry flags (rama, rota, clash) and wwPDB's own density fit
(rsrz, rscc, EDIAm). No third-party heuristic sits in between. The comparison
uses RSCC and RSRZ.

Pre-registered before any report was fetched:

  H1 (association)  residues carrying a geometry flag have worse density fit
                    than unflagged residues. Reported as medians with
                    bootstrap CIs, plus a rank-sum p.

  H2 (base rate)    The primary measure. Among residues with a geometry flag,
                    what fraction sit in poor density (RSCC < 0.7 or RSRZ > 2)?

                      >= 20%   the check is load-bearing: a substantial minority
                               of geometry flags should not be fixed geometrically
                      5-20%    worth running, a real but uncommon case
                      < 5%     the check is not worth its cost; geometry flags
                               are almost never a density problem

A low base rate would mean the density check, however sound as a measurement,
rarely changes a decision. The rate is recorded whichever band it falls in.
"""
import gzip, json, math, pathlib, random, statistics, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict.diagnose.valreport import ValidationReport          # noqa: E402

CACHE = ROOT / "bench" / "reports"
UA = {"User-Agent": "depverdict-benchmark/0.1 (research tooling)"}
POOR_RSCC, POOR_RSRZ = 0.70, 2.0


def fetch_report(pdb_id: str) -> pathlib.Path | None:
    pid = pdb_id.lower()
    dest = CACHE / f"{pid}.xml.gz"
    if dest.exists() and dest.stat().st_size > 2000:
        return dest
    url = (f"https://files.rcsb.org/pub/pdb/validation_reports/"
           f"{pid[1:3]}/{pid}/{pid}_validation.xml.gz")
    try:
        data = urllib.request.urlopen(
            urllib.request.Request(url, headers=UA), timeout=45).read()
        if len(data) < 2000:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        time.sleep(0.15)
        return dest
    except Exception:
        return None


def boot_ci(xs, f=statistics.median, n=2000, seed=11):
    if len(xs) < 5:
        return (None, None)
    rng = random.Random(seed)
    vals = sorted(f(rng.choices(xs, k=len(xs))) for _ in range(n))
    return (round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n)], 4))


def ranksum_p(a, b):
    """Normal-approximation Mann-Whitney, adequate at these sample sizes."""
    if len(a) < 10 or len(b) < 10:
        return 1.0
    merged = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i = {}, 0
    r = [0.0] * len(merged)
    while i < len(merged):
        j = i
        while j + 1 < len(merged) and merged[j + 1][0] == merged[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[k] = avg
        i = j + 1
    ra = sum(r[k] for k in range(len(merged)) if merged[k][1] == 0)
    na, nb = len(a), len(b)
    u = ra - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sd = math.sqrt(na * nb * (na + nb + 1) / 12.0)
    if sd == 0:
        return 1.0
    return math.erfc(abs(u - mu) / sd / math.sqrt(2))


def main() -> int:
    ids_file = ROOT / "bench" / "downloads"
    ids = sorted({p.stem.replace("_redo", "") for p in ids_file.glob("*.cif")}) \
        if ids_file.exists() else []
    if len(sys.argv) > 1:
        ids = ids[:int(sys.argv[1])]
    if not ids:
        print("no cached entry ids found; run the other benchmark first")
        return 1
    print(f"{len(ids)} entries\n")

    flagged_rscc, unflagged_rscc = [], []
    flagged_rsrz, unflagged_rsrz = [], []
    poor, total_flagged = 0, 0
    by_flag = {}
    used = 0

    for pid in ids:
        p = fetch_report(pid)
        if not p:
            continue
        try:
            v = ValidationReport(str(p))
            rows = v.residues()
        except Exception:
            continue
        if not rows:
            continue
        used += 1
        for r in rows:
            geom = []
            if r["rama"] == "OUTLIER":
                geom.append("ramachandran")
            if r["rota"] == "OUTLIER":
                geom.append("rotamer")
            if r["n_clashes"]:
                geom.append("clash")
            rscc, rsrz = r["rscc"], r["rsrz"]
            if rscc is None and rsrz is None:
                continue
            if geom:
                total_flagged += 1
                if rscc is not None:
                    flagged_rscc.append(rscc)
                if rsrz is not None:
                    flagged_rsrz.append(rsrz)
                bad = ((rscc is not None and rscc < POOR_RSCC) or
                       (rsrz is not None and rsrz > POOR_RSRZ))
                if bad:
                    poor += 1
                for g in geom:
                    d = by_flag.setdefault(g, [0, 0])
                    d[1] += 1
                    if bad:
                        d[0] += 1
            else:
                if rscc is not None:
                    unflagged_rscc.append(rscc)
                if rsrz is not None:
                    unflagged_rsrz.append(rsrz)

    print(f"entries used: {used}")
    print(f"residues with a geometry flag: {total_flagged}")
    print(f"residues without:              {len(unflagged_rscc)}\n")

    print("H1  density fit, flagged vs unflagged (median [95% bootstrap CI])")
    for name, fl, un, better in (("RSCC", flagged_rscc, unflagged_rscc, "higher"),
                                 ("RSRZ", flagged_rsrz, unflagged_rsrz, "lower")):
        if not fl or not un:
            continue
        mf, mu = statistics.median(fl), statistics.median(un)
        print(f"  {name} ({better} is better): flagged {mf:.4f} {boot_ci(fl)}   "
              f"unflagged {mu:.4f} {boot_ci(un)}   p={ranksum_p(fl, un):.2e}")

    print(f"\nH2  BASE RATE, the one that matters")
    rate = poor / total_flagged if total_flagged else 0.0
    print(f"  geometry-flagged residues also in poor density "
          f"(RSCC<{POOR_RSCC} or RSRZ>{POOR_RSRZ}): {poor}/{total_flagged} = {rate:.1%}")
    for g, (b, t) in sorted(by_flag.items()):
        print(f"    {g:14} {b:5d}/{t:6d} = {b/t:.1%}" if t else "")
    print()
    if rate >= 0.20:
        print("  LOAD-BEARING: a substantial minority of geometry flags sit in poor")
        print("  density and should not be fixed by changing geometry.")
    elif rate >= 0.05:
        print("  WORTH RUNNING: a real but uncommon case.")
    else:
        print("  NOT WORTH ITS COST: geometry flags are almost never a density")
        print("  problem, so the check would rarely change a decision.")

    (ROOT / "bench" / "density_vs_geometry.json").write_text(json.dumps(
        {"entries": used, "flagged": total_flagged, "poor": poor, "rate": rate,
         "by_flag": by_flag}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
