#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How much does dropping the anisotropic records move the sampled density?

`bench/run_rotamer_case_series.py` writes a copy of each model with
`_atom_site_anisotrop` removed before computing map coefficients, because
REFMAC's mmCIF reader cannot reconcile that loop with `_atom_site` in
several released entries. The removal is not neutral, even at zero cycles:
anisotropic displacement parameters enter the calculated structure factors
through the Debye-Waller factor, and a 2mFo-DFc map is computed from them,
so dropping them changes the map. This script measures by how much.

On one entry whose anisotropic loop REFMAC accepts, the map is computed both
ways from the same reflections and the same protocol, and the quantity the
decision reads is compared: the minimum 2mFo-DFc value over a side chain, in
sigma, for every side-chain conformer sampled in both arms. Two figures are
reported:

  * the distribution of the absolute change in that value (median, 90th
    centile, maximum);
  * how many copies change side of `diagnose.density.WEAK`, which is
    condition 3 of the decision.

Scope. One entry is measured, and only the density condition of the
decision is examined. The four entries whose loops REFMAC refuses have no
with-anisotropic arm, so the effect on them is not measured. The result
bounds the effect for an entry where both arms exist.

Run: ./.venv/bin/python -I bench/measure_anisou_map_sensitivity.py ENTRY
     [--out bench/anisou_map_sensitivity.json]
Exit 0 measured and no copy crosses `WEAK`, 1 at least one copy crosses it,
2 could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: The bar this reports against, fixed before the measurement: a change that
#: moves no copy across `WEAK` and leaves every condition's answer unchanged
#: is an effect on the number and not on the decision. It is not a claim
#: that the effect is negligible in general. The exit status tests the
#: crossing of `WEAK`.
DECISION_UNCHANGED = "no copy crosses WEAK and no condition changes answer"


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def strip_anisou(model: pathlib.Path, dest: pathlib.Path):
    """A copy with `_atom_site_anisotrop` removed, or None if absent."""
    import gemmi
    doc = gemmi.cif.read(str(model))
    block = doc.sole_block()
    if not block.find_loop("_atom_site_anisotrop.id"):
        return None
    block.find_mmcif_category("_atom_site_anisotrop.").erase()
    doc.write_file(str(dest))
    return dest


def maps_for(model: pathlib.Path, sf: pathlib.Path, out: pathlib.Path):
    """Zero-cycle map coefficients for one model, or (None, reason)."""
    from depverdict.refine import refmac
    try:
        res = refmac.run(str(model), str(sf), str(out), ncyc=0,
                         require_ligands_preserved=False)
    except Exception as exc:                                # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"[:300]
    return pathlib.Path(res["hklout"]), ""


def sidechain_minima(model: pathlib.Path, maps: pathlib.Path) -> dict:
    """{(chain, seqid, icode, altloc, comp): min side-chain sigma}."""
    import gemmi
    from depverdict.diagnose import density as D
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    dm = D.Maps(str(maps))
    out = {}
    for ch in st[0]:
        for res in ch:
            if res.name not in D.SIDECHAIN_BONDS:
                continue
            s = D.sidechain_support(res, dm)
            for altloc, conf in s["conformers"].items():
                vals = [a["map_2fofc_sigma"] for a in conf["atoms"]]
                if not vals:
                    continue
                key = (ch.name, res.seqid.num,
                       (res.seqid.icode or "").strip(),
                       altloc.strip().upper(), res.name.strip().upper())
                out[key] = min(vals)
    return out


def _rel(p) -> str:
    """A path relative to the repository where it sits inside it."""
    p = pathlib.Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("entry", help="a candidate entry code, e.g. 4ZMT")
    ap.add_argument("--out", default=str(ROOT / "bench"
                                         / "anisou_map_sensitivity.json"))
    ap.add_argument("--candidates",
                    default=str(ROOT / "bench"
                               / "rotamer_case_series_candidates.json"))
    a = ap.parse_args(argv)

    from depverdict.diagnose import density as D

    cp = pathlib.Path(a.candidates)
    if not cp.exists():
        print(f"{cp} is absent. NOT A PASS: nothing was measured.")
        return 2
    cand = json.loads(cp.read_text())
    rows = cand.get("candidates") or cand.get("rows") or []
    row = next((r for r in rows if r.get("entry") == a.entry), None)
    if row is None:
        print(f"{a.entry} is not in the candidate list. NOT A PASS.")
        return 2
    model, sf = pathlib.Path(row["model"]), pathlib.Path(row["structure_factors"])
    if not model.exists() or not sf.exists():
        print(f"the entry's files are not on this machine. NOT A PASS.")
        return 2

    with tempfile.TemporaryDirectory(prefix="anisou_") as tmp:
        tmpd = pathlib.Path(tmp)
        # The stripped copy is an input, so it is written to a directory of
        # its own, outside both output trees. The package refuses to write
        # into a directory that holds one of its inputs, which is the
        # guarantee that a run cannot overwrite the model it was given, so
        # an input placed beside the refinement arms would stop the
        # without-anisotropic arm from running.
        (tmpd / "input").mkdir()
        stripped = strip_anisou(model, tmpd / "input" / "stripped.cif")
        if stripped is None:
            print(f"{a.entry} carries no _atom_site_anisotrop, so there is "
                  f"nothing to drop and no comparison to make. SILENT: this "
                  f"is not a failure, it is the wrong entry for this test.")
            return 2
        with_m, why_w = maps_for(model, sf, tmpd / "arm_with")
        without_m, why_o = maps_for(stripped, sf, tmpd / "arm_without")
        if with_m is None or without_m is None:
            print(f"a refinement arm did not run, so nothing was compared.\n"
                  f"  with anisotropic   : {why_w or 'ok'}\n"
                  f"  without            : {why_o or 'ok'}\n"
                  f"NOT A PASS.")
            return 2
        a_with = sidechain_minima(model, with_m)
        a_without = sidechain_minima(stripped, without_m)

        shared = sorted(set(a_with) & set(a_without))
        if not shared:
            print("no residue was sampled in both arms, so nothing was "
                  "compared. NOT A PASS.")
            return 2
        deltas = [(k, a_with[k], a_without[k], a_without[k] - a_with[k])
                  for k in shared]
        crossed = [(k, w, o) for k, w, o, _d in deltas
                   if (w >= D.WEAK) != (o >= D.WEAK)]
        absd = sorted(abs(d) for *_x, d in deltas)
        n = len(absd)
        rec = {
            "entry": a.entry,
            # Recorded relative to the repository, so that the record holds
            # no home directory and no account name. The digest beside it
            # identifies the file.
            "model": _rel(model), "model_sha256_16": sha(model),
            "structure_factors_sha256_16": sha(sf),
            "weak_sigma": D.WEAK,
            "side_chains_compared": n,
            "median_abs_change_sigma": round(absd[n // 2], 4),
            "p90_abs_change_sigma": round(absd[int(0.9 * (n - 1))], 4),
            "max_abs_change_sigma": round(absd[-1], 4),
            "copies_crossing_weak": len(crossed),
            "copies_crossing_weak_named": [
                {"key": list(k), "with_anisotropic": round(w, 3),
                 "without": round(o, 3)} for k, w, o in crossed[:40]],
            "what_this_establishes": (
                "the size of the change in the quantity the decision reads, "
                "on one entry whose anisotropic loop REFMAC accepts, with "
                "the reflections and the protocol held fixed. It does not "
                "establish the effect on the entries whose loops REFMAC "
                "refuses: those have no with-anisotropic arm, which is why "
                "they were stripped."),
            "why_the_map_changes": (
                "Anisotropic displacement parameters enter the calculated "
                "structure factors and therefore the map, so removing the "
                "anisotropic records changes the map coefficients at zero "
                "cycles as well."),
        }
        pathlib.Path(a.out).write_text(json.dumps(rec, indent=1,
                                                  sort_keys=True))
    print(f"  {a.entry}: {n} side-chain conformer(s) sampled in both arms")
    print(f"  |change| in the minimum side-chain sigma: median "
          f"{rec['median_abs_change_sigma']}, 90th centile "
          f"{rec['p90_abs_change_sigma']}, max "
          f"{rec['max_abs_change_sigma']}")
    print(f"  copies changing side of WEAK = {D.WEAK}: "
          f"{rec['copies_crossing_weak']} of {n}")
    for c in rec["copies_crossing_weak_named"][:6]:
        print(f"    {c['key']}: {c['with_anisotropic']} -> {c['without']}")
    print(f"  wrote {a.out}")
    print(f"  WHAT THIS DOES NOT ESTABLISH: {rec['what_this_establishes']}")
    return 1 if crossed else 0


if __name__ == "__main__":
    raise SystemExit(main())
