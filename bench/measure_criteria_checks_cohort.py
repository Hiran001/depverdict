#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the four validation-criteria checks do to 200 released entries.

A released entry has passed wwPDB annotation and is presumed correct, so a
check that fires on one is a candidate false positive, and that rate
decides whether a check is worth running. The script runs the four
validation-criteria checks over every model file in `bench/cohort_files`,
without a cap, and records how many entries each accuses.

The checks, and what counts as an accusation for each:

  entity.atom_connectivity   a WARNING, which says a heavy atom is modelled
                             with nothing bonded to it
  entity.chain_connectivity  a BLOCKER, which says the declared sequence
                             and the coordinates contradict each other
  geometry.close_contacts    nothing is an accusation: the check is INFO
                             only, and the figure recorded is how many
                             entries carry a pair under the archive's own
                             2.2 Angstrom trigger, which is a property of
                             released entries rather than a defect
  ligand.chirality           a WARNING, either hand or planarity

Two comparisons use a standard the package did not produce. The archive's
own annotation pipeline enumerates every unmodelled atom in
`_pdbx_unobs_or_zero_occ_atoms`, so the absences this package computes are
compared against that list. Rows flagged `occupancy_flag 1` are the ones
absent from the coordinates. The local close-contact scan is compared in
the same way against the archive's `_pdbx_validate_close_contact` and
`_pdbx_validate_symm_contact` rows.

The independent clashscore arm is not run here, because it shells out to
`reduce` per entry and this script measures the local arm. The record
states that it was not run.

Usage: ./.venv/bin/python -I bench/measure_criteria_checks_cohort.py
         [--dir bench/cohort_files] [--limit N]
Writes bench/criteria_checks_cohort.json. With --limit the run is capped:
it writes bench/criteria_checks_cohort_capped.json instead, the record
says so, and every figure is a lower bound.
Exit 0 the measurement ran, 1 an entry raised, 2 nothing was measured.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                # noqa: E402

import depverdict.run as R                                    # noqa: E402
from depverdict.checks import contacts, entity, ligand        # noqa: E402

OUT = HERE / "criteria_checks_cohort.json"
#: A capped run writes here and never to `OUT`, so that a `--limit` run
#: cannot replace the record of the full cohort, which the controls read.
OUT_CAPPED = HERE / "criteria_checks_cohort_capped.json"


def unobs_atoms(path: pathlib.Path) -> tuple:
    """The archive's own list of atoms absent from the coordinates.

    Returns (rows flagged absent, whether the category is present). The
    category is written by the annotation pipeline, so a released entry
    carries it and a depositor's own file does not, and the two states are
    not the same.
    """
    doc = gemmi.cif.read(str(path))
    blk = doc.sole_block()
    want = ["?auth_asym_id", "?auth_comp_id", "?auth_seq_id",
            "?auth_atom_id", "?occupancy_flag"]
    tab = blk.find("_pdbx_unobs_or_zero_occ_atoms.", ["id"] + want)
    rows = []
    for r in tab:
        flag = (r.str(5) if r.has(5) else "").strip()
        rows.append({
            "chain": r.str(1) if r.has(1) else "",
            "comp": r.str(2) if r.has(2) else "",
            "seq": r.str(3) if r.has(3) else "",
            "atom": (r.str(4) if r.has(4) else "").strip(),
            "flag": flag})
    present = "_pdbx_unobs_or_zero_occ_atoms." in path.read_text(
        errors="replace")
    return [x for x in rows if x["flag"] == "1"], present


def archive_contacts(path: pathlib.Path) -> dict:
    """The archive's own too-close-contact annotation for one entry.

    The external standard for `geometry.close_contacts`: these rows are
    written by the archive's annotation pipeline and not by this package,
    and they are what the local arm is measured against. A category that
    is named in the file and yields no parsable row raises rather than
    counting as zero. gemmi returns an empty table when a requested column
    does not exist, and an empty table would read as an entry with no
    contact.
    """
    doc = gemmi.cif.read(str(path))
    blk = doc.sole_block()
    text = path.read_text(errors="replace")
    out = {"close": 0, "symm": 0, "rows": [], "min_dist": None}
    for cat, extra in (("_pdbx_validate_close_contact.", "close"),
                       ("_pdbx_validate_symm_contact.", "symm")):
        cols = ["id", "dist", "auth_atom_id_1", "auth_asym_id_1",
                "auth_seq_id_1", "auth_atom_id_2", "auth_asym_id_2",
                "auth_seq_id_2"]
        got = list(blk.find(cat, cols))
        if cat in text and not got:
            raise ValueError(f"{path.name} names {cat} and no row of it "
                             f"could be read, so nothing was compared")
        out[extra] = len(got)
        for r in got:
            d = float(r.str(1))
            out["rows"].append({"dist": d,
                                "a": [r.str(3), r.str(4), r.str(2).strip()],
                                "b": [r.str(6), r.str(7), r.str(5).strip()],
                                "symmetry": extra == "symm"})
            if out["min_dist"] is None or d < out["min_dist"]:
                out["min_dist"] = d
    return out


def computed_absences(ctx) -> set:
    """(chain, seq, comp, atom) for every heavy atom this package calls absent."""
    from depverdict.ligand import ccd as ccdmod
    ccd = ccdmod.shared()
    out = set()
    for ch in ctx.st[0]:
        for res in ch:
            code = res.name.strip().upper()
            if code in entity._SOLVENT:
                continue
            comp = ccd.get(code)
            if comp is None:
                continue
            got = entity.classify_absence(
                comp, entity.present_heavy(res, ""))
            for nm in got["absent"]:
                out.add((ch.name, str(res.seqid.num), code, nm))
    return out


def one(path: pathlib.Path) -> dict:
    rec = {"entry": path.stem}
    ctx = R.build_context(str(path))
    t0 = time.time()

    ac = [f for f in entity.atom_connectivity(ctx)]
    rec["atom_connectivity"] = {
        "warnings": sum(1 for f in ac if f.severity == "WARNING"),
        "unchecked": sum(1 for f in ac if f.severity == "UNCHECKED"),
        "summaries": [f.summary for f in ac],
        "evidence": [f.evidence[:400] for f in ac
                     if f.severity == "WARNING"]}

    cc = entity.measure_polymer_links(ctx)
    rec["chain_connectivity"] = {
        "verdict": cc["verdict"], "pairs": cc["pairs"],
        "states": cc["states"], "findings": cc["findings"],
        "peptide_min": cc["peptide_min"], "peptide_max": cc["peptide_max"],
        "blockers": sum(1 for f in entity.chain_connectivity(ctx)
                        if f.severity == "BLOCKER")}

    arch_c = archive_contacts(path)
    rec["archive_close_contacts"] = arch_c
    try:
        sc = contacts.scan_close_contacts(ctx)
        rec["close_contacts"] = {
            "n_pairs": sc["n_pairs"], "worst_A": sc["worst_A"],
            "n_symmetry_pairs": sc["n_symmetry_pairs"],
            "counts": sc["counts"],
            "heavy_atoms_examined": sc["heavy_atoms_examined"],
            "declared_link_source": sc["declared_link_source"]}
        # How much of the archive's own list the local arm recovers, which
        # is the figure the arm's lower-bound declaration rests on. Matched
        # on (chain, residue number, atom name) at both ends, in either
        # order, because the archive writes the pair in its own order.
        mine = {tuple(sorted([(e1[0], str(e1[1]), e1[3]),
                              (e2[0], str(e2[1]), e2[3])]))
                for (e1, e2), _sym in sc["pairs"]}
        theirs, with_h = set(), 0
        for row in arch_c["rows"]:
            a = (row["a"][0], str(row["a"][1]), row["a"][2])
            b = (row["b"][0], str(row["b"][1]), row["b"][2])
            key = tuple(sorted([a, b]))
            theirs.add(key)
            if a[2].startswith(("H", "D")) or b[2].startswith(("H", "D")):
                with_h += 1
        missed = theirs - mine
        missed_with_h = [k for k in missed
                         if any(e[2].startswith(("H", "D")) for e in k)]
        rec["close_contacts"]["against_the_archive"] = {
            "archive_rows": len(theirs),
            "archive_rows_naming_a_hydrogen": with_h,
            "recovered": len(theirs & mine),
            "missed": len(missed),
            "missed_naming_a_hydrogen": len(missed_with_h),
            "missed_naming_no_hydrogen": sorted(
                [list(map(list, k)) for k in missed
                 if k not in set(map(tuple, missed_with_h))])[:8],
            "extra": len(mine - theirs)}
    except Exception as e:                                   # noqa: BLE001
        rec["close_contacts"] = {"raised": f"{type(e).__name__}: {e}"}

    ch = ligand.chirality(ctx)
    rec["ligand_chirality"] = {
        "warnings": sum(1 for f in ch if f.severity == "WARNING"),
        "unchecked": sum(1 for f in ch if f.severity == "UNCHECKED"),
        "summaries": [f.summary for f in ch]}

    # The external control: the archive's own absence list.
    arch, present = unobs_atoms(path)
    mine = computed_absences(ctx)
    theirs = {(x["chain"], x["seq"], x["comp"], x["atom"]) for x in arch}
    rec["annotation_agreement"] = {
        "category_present": present,
        "archive_rows_absent_flag": len(arch),
        "computed_absences": len(mine),
        "archive_rows_this_package_also_calls_absent": len(theirs & mine),
        "archive_rows_this_package_does_not": sorted(theirs - mine)[:12],
        "n_archive_rows_this_package_does_not": len(theirs - mine)}
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="bench/cohort_files")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = ROOT / a.dir
    files = sorted(p for p in d.glob("*.cif") if "-sf" not in p.name)
    if not files:
        print(f"no model file in {d}")
        print("NOT A PASS: nothing was measured.")
        return 2
    capped = bool(a.limit)
    if capped:
        files = files[:a.limit]
    out, failed = [], []
    for p in files:
        try:
            out.append(one(p))
        except Exception as e:                               # noqa: BLE001
            failed.append({"entry": p.stem,
                           "error": f"{type(e).__name__}: {e}",
                           "trace": traceback.format_exc()[-800:]})
            print(f"  RAISED {p.stem}: {type(e).__name__}: {e}")
    tot = Counter()
    for r in out:
        tot["entries"] += 1
        if r["atom_connectivity"]["warnings"]:
            tot["accused_atom_connectivity"] += 1
        if r["chain_connectivity"]["blockers"]:
            tot["accused_chain_connectivity"] += 1
        if r["ligand_chirality"]["warnings"]:
            tot["accused_ligand_chirality"] += 1
        cc = r["close_contacts"]
        if cc.get("raised"):
            tot["close_contacts_raised"] += 1
        elif cc.get("n_pairs"):
            tot["entries_with_a_close_contact"] += 1
        if r["chain_connectivity"]["verdict"] != "MEASURED":
            tot["chain_connectivity_not_measured"] += 1
        ag = r["annotation_agreement"]
        tot["archive_absence_rows"] += ag["archive_rows_absent_flag"]
        tot["archive_absence_rows_matched"] += \
            ag["archive_rows_this_package_also_calls_absent"]
        tot["archive_absence_rows_unmatched"] += \
            ag["n_archive_rows_this_package_does_not"]
        if ag["category_present"]:
            tot["entries_carrying_the_archive_absence_list"] += 1
        ac = r["archive_close_contacts"]
        tot["archive_close_contact_rows"] += ac["close"] + ac["symm"]
        ag2 = (r["close_contacts"] or {}).get("against_the_archive")
        if ag2:
            tot["archive_rows_compared"] += ag2["archive_rows"]
            tot["archive_rows_recovered"] += ag2["recovered"]
            tot["archive_rows_missed"] += ag2["missed"]
            tot["archive_rows_missed_naming_a_hydrogen"] += \
                ag2["missed_naming_a_hydrogen"]
            tot["local_pairs_not_in_the_archive_list"] += ag2["extra"]
        if ac["close"] or ac["symm"]:
            tot["entries_the_archive_annotates_a_contact_in"] += 1
        else:
            tot["entries_the_archive_annotates_no_contact_in"] += 1
    rec = {"generator": "bench/measure_criteria_checks_cohort.py",
           "capped": capped, "limit": a.limit or None,
           "files_examined": len(files), "entries_read": len(out),
           "entries_that_raised": len(failed), "failed": failed,
           "clashscore_arm": "NOT RUN here; this script measures the local "
                             "arm, and the independent arm shells out to "
                             "reduce per entry",
           "totals": dict(tot), "entries": out}
    dest = OUT_CAPPED if capped else OUT
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rec, indent=1, default=str))
    print(f"\nread {len(out)} of {len(files)} model files, "
          f"{len(failed)} raised -> {dest}")
    if capped:
        print(f"  CAPPED at {a.limit}: every figure above is a LOWER "
              f"BOUND, and {OUT.name} was left alone.")
    for k in sorted(tot):
        print(f"  {k:48s} {tot[k]}")
    worst = [(r["entry"], r["atom_connectivity"]["summaries"])
             for r in out if r["atom_connectivity"]["warnings"]]
    print("\n  entries accused by entity.atom_connectivity:")
    for e, sm in worst:
        print(f"    {e}: {sm}")
    print("\n  entries accused by entity.chain_connectivity:")
    for r in out:
        if r["chain_connectivity"]["blockers"]:
            print(f"    {r['entry']}: {r['chain_connectivity']['findings']}")
    print("\n  entries accused by ligand.chirality:")
    for r in out:
        if r["ligand_chirality"]["warnings"]:
            print(f"    {r['entry']}: {r['ligand_chirality']['summaries']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
