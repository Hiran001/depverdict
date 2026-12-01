#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Held-out benchmark for the NCS-systematic detector.

Independent ground truth: PDB-REDO re-refines and rebuilds deposited entries.
Where it changed a residue's backbone conformation, the original was fixable.
Where it left one alone, the residue was real or not fixable. That label comes
from an expert system that is independent of the detector's rule.

The benchmark downloads public results for public entries and uploads nothing.

Pre-registered hypothesis, fixed before any entry was fetched:

  Residues the detector calls systematic ("leave alone") are left unchanged
  by PDB-REDO more often than residues it calls isolated ("worth examining").

  signal     systematic residues are left alone at a higher rate than isolated
             ones, two-proportion test p < 0.05
  no signal  rates statistically indistinguishable -> the classification does
             not predict what an expert system does, and the rule is not
             validated
  inverted   isolated residues are left alone more often -> the rule is backwards

A null result means the rule is not validated and the layer stays advisory.
The outcome is recorded whichever of the three it is.

  python bench/benchmark_ncs.py [n_entries]
"""
import json, math, pathlib, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gemmi                                                    # noqa: E402
from depverdict.diagnose import ncs                               # noqa: E402

CACHE = ROOT / "bench" / "downloads"
UA = {"User-Agent": "depverdict-benchmark/0.1 (research tooling)"}
CHANGED_DEG = 30.0        # backbone move counted as a real change


def get(url: str, dest: pathlib.Path) -> pathlib.Path | None:
    if dest.exists() and dest.stat().st_size > 5000:
        return dest
    try:
        data = urllib.request.urlopen(
            urllib.request.Request(url, headers=UA), timeout=60).read()
        if len(data) < 5000:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        time.sleep(0.2)
        return dest
    except Exception:
        return None


def search_multicopy(n: int) -> list[str]:
    """Current X-ray entries, 2.0-3.0 A, with several copies of one chain."""
    q = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "exptl.method", "operator": "exact_match",
                "value": "X-RAY DIFFRACTION"}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.resolution_combined",
                "operator": "range", "value": {"from": 2.0, "to": 3.0}}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count",
                "operator": "range", "value": {"from": 4, "to": 12}}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "equals", "value": 1}},
        ]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": n},
                            "results_content_type": ["experimental"]},
    }
    url = ("https://search.rcsb.org/rcsbsearch/v2/query?json="
           + urllib.parse.quote(json.dumps(q)))
    try:
        d = json.loads(urllib.request.urlopen(
            urllib.request.Request(url, headers=UA), timeout=60).read())
        return [r["identifier"] for r in d.get("result_set", [])]
    except Exception as e:
        print(f"  search failed: {e}")
        return []


def phi_psi_map(path: pathlib.Path) -> dict:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return ncs._phi_psi(st), st


def ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided two-proportion z test."""
    if n1 == 0 or n2 == 0:
        return 1.0
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def main() -> int:
    import urllib.parse
    globals()["urllib"].parse = urllib.parse
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    ids = search_multicopy(n)
    if not ids:
        print("no entries returned by search")
        return 1
    print(f"{len(ids)} candidate entries: {', '.join(ids[:10])}...\n")

    tally = {"systematic": [0, 0], "isolated": [0, 0], "poorly_determined": [0, 0]}
    used = 0
    for pid in ids:
        orig = get(f"https://files.rcsb.org/download/{pid}.cif", CACHE / f"{pid}.cif")
        redo = get(f"https://pdb-redo.eu/db/{pid.lower()}/{pid.lower()}_final.cif",
                   CACHE / f"{pid}_redo.cif")
        if not orig or not redo:
            continue
        try:
            pp_o, st_o = phi_psi_map(orig)
            pp_r, _ = phi_psi_map(redo)
            cls = ncs.systematic_outliers(st_o)
        except Exception:
            continue
        if not cls["systematic"] and not cls["isolated"]:
            continue
        used += 1
        for kind in ("systematic", "isolated", "poorly_determined"):
            for pos in cls[kind]:
                for ch in pos["chains"]:
                    key = (ch, pos["seqid"])
                    if key in pp_o and key in pp_r:
                        moved = (ang_diff(pp_o[key][0], pp_r[key][0]) > CHANGED_DEG or
                                 ang_diff(pp_o[key][1], pp_r[key][1]) > CHANGED_DEG)
                        tally[kind][1] += 1
                        if not moved:
                            tally[kind][0] += 1
        print(f"  {pid}: systematic {len(cls['systematic'])}, "
              f"isolated {len(cls['isolated'])}, "
              f"poorly determined {len(cls['poorly_determined'])}")

    print(f"\n{'='*66}\nentries usable: {used}")
    print(f"{'class':22} {'left alone':>12} {'total':>8} {'rate':>8}")
    for k, (kept, tot) in tally.items():
        rate = f"{kept/tot:.3f}" if tot else "n/a"
        print(f"  {k:20} {kept:12d} {tot:8d} {rate:>8}")

    ks, ns = tally["systematic"]
    ki, ni = tally["isolated"]
    p = two_prop_p(ks, ns, ki, ni)

    def wilson(k, n, z=1.96):
        if n == 0:
            return (0.0, 1.0)
        pr = k / n
        d = 1 + z * z / n
        c = (pr + z * z / (2 * n)) / d
        h = z * math.sqrt(pr * (1 - pr) / n + z * z / (4 * n * n)) / d
        return (max(0.0, c - h), min(1.0, c + h))

    print("\n95% Wilson intervals:")
    for k, (kept, tot) in tally.items():
        lo, hi = wilson(kept, tot)
        print(f"  {k:20} [{lo:.3f}, {hi:.3f}]  n={tot}")
    print(f"\ntwo-proportion p = {p:.4f}")

    # The minimum detectable effect is reported for the n available, not the n
    # that the observed difference would need. The second is circular: a
    # near-zero effect always "requires" an enormous sample, which makes every
    # genuine null look underpowered. The informative quantities are the size
    # of effect this test could have found and whether the interval excludes
    # effects of practical size.
    if ns and ni:
        p1, p2 = ks / ns, ki / ni
        pp = (ks + ki) / (ns + ni)
        se = math.sqrt(pp * (1 - pp) * (1 / ns + 1 / ni)) if ns and ni else 0.0
        mde = (1.96 + 0.8416) * se
        lo, hi = (p1 - p2) - 1.96 * se, (p1 - p2) + 1.96 * se
        print(f"observed difference {p1 - p2:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
        print(f"minimum detectable effect at 80% power with n={ns}/{ni}: "
              f"{mde:.4f} ({mde*100:.1f} percentage points)")
        if mde > 0.05:
            print("*** UNDERPOWERED: this test could not find an effect worth "
                  "caring about. The null is uninformative. ***")
        else:
            print(f"    informative: effects larger than "
                  f"{max(abs(lo), abs(hi))*100:.1f} percentage points are excluded")

    if ns and ni:
        if p < 0.05 and ks / ns > ki / ni:
            print("SIGNAL: systematic residues are left alone more often, as predicted.")
        elif p < 0.05:
            print("INVERTED: the rule is backwards. Do not ship this layer.")
        else:
            print("NO SIGNAL: the classification does not predict what PDB-REDO does.")
            print("The rule is NOT validated. The layer stays advisory and must")
            print("not be presented as evidence-based.")
    (ROOT / "bench").mkdir(parents=True, exist_ok=True)
    (ROOT / "bench" / "result.json").write_text(
        json.dumps({"tally": tally, "p": p, "entries_used": used}, indent=1))
    return 0


if __name__ == "__main__":
    import urllib.parse
    sys.exit(main())
