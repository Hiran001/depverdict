#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The rotamer decision over every released candidate entry.

The decision's three conditions were formulated after the conformations of
one structure had been examined, so that structure demonstrates the rule
and does not test it. The entries processed here are released, are selected
by a rule stated before any of them was scored
(`bench/select_rotamer_case_series.py`), and every entry meeting that rule
is processed rather than a subset chosen by its result.

Per entry, the deposited structure factors are converted and a refinement
program is run for zero cycles to obtain map coefficients, because the
decision rests on what the density says at each copy and a deposited entry
carries amplitudes rather than a map. Then come the decision, the
operation, and the evaluator on the written model.

A run is resumable. An entry already in the record with a state that is an
answer, written by the same code, is carried and not re-run. The record
states how many of the candidates were processed, how many failed and at
which stage, and how many were not reached. A capped run is reported as
capped and its totals are lower bounds. The record is rewritten after every
entry and carries `complete: false` until the run has finished.

Usage:
  ./.venv/bin/python -I bench/run_rotamer_case_series.py [--limit N]
                                                        [--max-residues N]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from depverdict.geometry import fix, rotamer                     # noqa: E402
from depverdict.refine import refmac                             # noqa: E402

CANDIDATES = HERE / "rotamer_case_series_candidates.json"
OUT = HERE / "rotamer_case_series.json"


def process_digest() -> str:
    """A digest of every module a row's content depends on.

    Carried rows are comparable with fresh ones only if the same code made
    them. A resume that mixed versions would give totals that are
    internally consistent and wrong, so every row records this digest and
    a row written under a different one is recomputed.

    The digest covers `process` and the modules that produce a row's
    content: `rotamer`, `rotamer_lib`, `fix` and the refinement wrapper.
    It is taken over their source text, so an edit to a comment in any of
    them changes it.
    """
    import hashlib
    import inspect
    from depverdict.geometry import fix as _fix
    from depverdict.geometry import rotamer as _rot
    from depverdict.geometry import rotamer_lib as _lib
    from depverdict.refine import refmac as _refmac
    h = hashlib.sha256()
    h.update(inspect.getsource(process).encode())
    for mod in (_rot, _lib, _fix, _refmac):
        h.update(inspect.getsource(mod).encode())
    return h.hexdigest()[:16]


def _without_anisou(model: str, workdir: pathlib.Path):
    """A copy of the model with `_atom_site_anisotrop` removed, or None.

    None when the category is absent, so the caller uses the original file
    and nothing is copied for no reason. The input is never modified.
    """
    import gemmi
    doc = gemmi.cif.read(str(model))
    changed = False
    for block in doc:
        if block.find_mmcif_category("_atom_site_anisotrop."):
            block.find_mmcif_category("_atom_site_anisotrop.").erase()
            changed = True
    if not changed:
        return None
    # The stripped copy has its own directory, apart from the refinement's
    # output. It is an input to the refinement, and the package refuses to
    # write output inside an input's directory tree (WouldModifyInput),
    # which is where the output directory would be if the copy sat beside
    # it.
    out = workdir / "stripped" / "no_anisou.cif"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(out))
    return str(out)


def key5(chain, seqid, icode, altloc, comp) -> tuple:
    """The residue key, with the evaluator's own five fields.

    Chain, number, insertion code, altloc and component. A key of four
    fields would differ in shape from every member of the evaluator's
    outlier set: a set difference would return its left operand whatever
    the model says and an intersection would be empty, so the clearance
    comparison could not report a failure to clear. The altloc is the
    fifth field.
    """
    return (str(chain), int(seqid), (icode or "").strip(),
            (altloc or "").strip().upper(), str(comp).strip().upper())


def clearance(targeted, before_outliers, after_rows) -> dict:
    """The clearance comparison, as data in and data out.

    One definition with two callers. `process` calls it, and
    `tests/test_clearance_cannot_pass_unearned.py` loads it from this file,
    so the control exercises the arithmetic the generator uses and a change
    to it here is a change the control sees.

    `targeted` and `before_outliers` are sets of five-field keys.
    `after_rows` maps a five-field key to the evaluator's row for it, which
    carries `outlier`.

    Three states are counted apart from the clearance rather than folded
    into it, because a target in any of them has not been shown to clear:

      not_outliers_before  the target set and the evaluator disagree
      not_scored_after     the residue could not be scored afterwards
      still_flagged        the correction was applied and did not clear

    `denominator_is_the_target_set` is false when a judged target is not a
    member of the target set. By construction that cannot happen, and the
    field records that it did not.
    """
    targeted = set(targeted)
    before_outliers = set(before_outliers)
    after_keys = set(after_rows)
    oa = {k for k, v in after_rows.items() if v["outlier"]}
    judged = targeted & before_outliers & after_keys
    return {
        "n_targeted": len(targeted),
        "n_judged": len(judged),
        "n_cleared": len(judged - oa),
        "still_flagged": sorted("/".join(str(x) for x in k)
                                for k in (judged & oa)),
        "cleared_keys": sorted("/".join(str(x) for x in k)
                               for k in (judged - oa)),
        "not_scored_after": sorted("/".join(str(x) for x in k)
                                   for k in (targeted - after_keys)),
        "not_outliers_before": sorted("/".join(str(x) for x in k)
                                      for k in (targeted - before_outliers)),
        "new_outliers": sorted("/".join(str(x) for x in k)
                               for k in (oa - before_outliers)),
        "denominator_is_the_target_set": judged <= targeted,
    }


def _decline_row(d: dict) -> dict:
    """One declined operation as a row, with its figures as fields.

    `why` is capped at 200 characters, so that a row naming several contact
    pairs cannot dominate the record, and `why_truncated` says when the
    message was cut. The figures a later claim rests on are therefore
    carried as fields of their own and not only inside the message.

    The structured fields are whatever the operation recorded, so a decline
    carrying none is a row with none rather than a row of zeros.
    """
    row = {"chain": d.get("chain"), "seqid": d.get("seqid"),
           "op": d.get("op"),
           "why": str(d.get("declined"))[:200],
           "why_truncated": len(str(d.get("declined"))) > 200}
    for k in ("clash_pairs", "worst_overlap_before", "worst_overlap_after",
              "pairs_with_no_overlap_before",
              "would_decline_on_the_worst_overlap_alone"):
        if d.get(k) is not None:
            row[k] = d[k]
    return row


def process(entry: dict, workdir: pathlib.Path) -> dict:
    """One entry, or a row saying at which stage it stopped."""
    row = {"entry": entry["entry"], "polymer_chains": entry["polymer_chains"],
           "residues_scored": entry["residues_scored"],
           "resolution": entry["resolution"],
           "report_free_rotamer_outliers": entry["rotamer_outliers"],
           "process_digest": process_digest()}
    t0 = time.time()
    # Zero cycles: the map is wanted, not a refinement. Refining first would
    # change the coordinates the decision is about.
    #
    # The anisotropic loop is dropped before the zero-cycle refinement,
    # wherever a model carries one. The refinement program cannot
    # reconcile the `_atom_site_anisotrop` of some deposited files with
    # their `_atom_site` (`rdaniso_cif: auth auth_seq_id mismatch`), and
    # without the loop a map can be computed for those entries. Anisotropic
    # displacement parameters do enter the calculated structure factors,
    # and so the map; the size of that change in the quantity the decision
    # reads is measured by bench/measure_anisou_map_sensitivity.py. The row
    # records that the loop was dropped. The original file is untouched:
    # the stripped copy is written into the work directory.
    model_for_maps = entry["model"]
    try:
        stripped = _without_anisou(entry["model"], workdir)
        if stripped is not None:
            model_for_maps = stripped
            row["anisotropic_records_dropped_for_the_map"] = True
    except Exception as e:                                  # noqa: BLE001
        row["anisou_strip_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        res = refmac.run(model_for_maps, entry["structure_factors"],
                         str(workdir / "maps"), ncyc=0)
    except Exception as e:                                  # noqa: BLE001
        row.update(state="map_failed", stage="refmac",
                   error=f"{type(e).__name__}: {e}"[:200])
        return row
    maps = res.get("mapout") or res.get("hklout")
    if not maps or not pathlib.Path(maps).exists():
        row.update(state="map_failed", stage="map_absent",
                   error=f"the refinement produced no map coefficients; "
                         f"keys were {sorted(res)}")
        return row
    try:
        prop = rotamer.propose(entry["model"], maps)
    except Exception as e:                                  # noqa: BLE001
        row.update(state="decision_failed", stage="propose",
                   error=f"{type(e).__name__}: {e}"[:200])
        return row
    row.update(flags_considered=prop["considered_chain_residues"],
               accounting_entries=prop["accounting_entries"],
               accounting_complete=prop[
                   "accounting_covers_every_considered_flag"],
               cases=prop["cases"],
               n_proposed=len(prop["operations"]))
    if not prop["operations"]:
        row.update(state="nothing_proposed", seconds=round(time.time() - t0))
        return row
    try:
        # The acceptance is given the same map the proposal was made
        # against. `fix.apply` measures every operation against the
        # density at its new coordinates, and a different map would
        # judge a proposal by evidence it was not made from. `maps` is
        # the zero-cycle output above, which `rotamer.propose` read.
        out = fix.apply(entry["model"], prop["operations"],
                        str(workdir / "fixed"), f"{entry['entry']}.cif",
                        sf=maps)
    except fix.AllDeclined as e:
        # A result and not a failure: every proposal was refused by an
        # acceptance condition. It has a state of its own, apart from
        # `apply_failed`, which is an error in the apply layer, and its
        # declines are taken from the exception's record so that they
        # enter the declined total.
        rec = e.record
        row.update(state="all_proposals_declined", stage="apply",
                   n_applied=0, n_declined=len(rec["operations_declined"]),
                   declines=[_decline_row(d)
                             for d in rec["operations_declined"]],
                   seconds=round(time.time() - t0))
        return row
    except Exception as e:                                  # noqa: BLE001
        row.update(state="apply_failed", stage="apply",
                   error=f"{type(e).__name__}: {e}"[:200])
        return row
    try:
        before = rotamer.evaluate(entry["model"])["rows"]
        after = rotamer.evaluate(out["output"])["rows"]
    except rotamer.EvaluatorFailed as e:
        row.update(state="verdict_unavailable", stage="evaluate",
                   error=str(e)[:200],
                   n_applied=len(out["operations_applied"]),
                   n_declined=len(out["operations_declined"]))
        return row
    ob = {k for k, v in before.items() if v["outlier"]}
    oa = {k for k, v in after.items() if v["outlier"]}
    _key5 = key5
    proposed_keys = {_key5(r["chain"], r["seqid"], r.get("icode", ""),
                           r.get("altloc", ""), r["comp"])
                     for r in prop["accounting"] if r["case"] == "proposed"}
    # Only the proposals that were applied can have cleared anything. A
    # decline is matched on the four fields an operation carries, the
    # component not being among them.
    declined_keys = {(str(d.get("chain")), int(d.get("seqid")),
                      (d.get("icode", "") or "").strip(),
                      (d.get("altloc", "") or "").strip().upper())
                     for d in out["operations_declined"]}
    targeted = {k for k in proposed_keys if k[:4] not in declined_keys}
    # A target the evaluator did not score is not a cleared flag. Two
    # states are counted apart from the clearance rather than folded into
    # it: a target that was not an outlier in the before set, which means
    # the target set and the evaluator disagree, and a target absent from
    # the after set, which means the residue could not be scored on the
    # written model. The comparison itself is `clearance`, called here
    # and loaded by the control from this same file.
    cl = clearance(targeted, ob, after)
    targets_not_outliers_before = cl["not_outliers_before"]
    targets_not_scored_after = cl["not_scored_after"]
    after_keys = set(after)
    judged = targeted & ob & after_keys
    # The denominator of a clearance rate is what was applied. A declined
    # operation moved no atom, so its flag was not addressed, and counting
    # it here would mix the acceptance rate into the clearance rate.
    applied_keys = {(str(o.get("chain")), int(o.get("seqid")),
                     (o.get("icode", "") or "").strip(),
                     (o.get("altloc", "") or "").strip().upper())
                    for o in out["operations_applied"]}
    row.update(
        state="done",
        n_applied=len(out["operations_applied"]),
        n_declined=len(out["operations_declined"]),
        n_applied_keys=len(applied_keys),
        declines=[_decline_row(d) for d in out["operations_declined"]],
        atoms_moved=out["atoms_moved"],
        library_outliers_before=out["outliers_before"],
        library_outliers_after=out["outliers_after"],
        library_unchanged=out["outliers_before"] == out["outliers_after"],
        evaluator_before=len(ob), evaluator_after=len(oa),
        n_proposed_keys=len(proposed_keys),
        n_targeted=cl["n_targeted"],
        n_judged=cl["n_judged"],
        targets_not_outliers_before=targets_not_outliers_before,
        targets_not_scored_after=targets_not_scored_after,
        n_cleared=cl["n_cleared"],
        still_flagged=cl["still_flagged"],
        cleared_keys=cl["cleared_keys"],
        targeted_keys=sorted("/".join(str(x) for x in k) for k in targeted),
        new_outliers=cl["new_outliers"],
        clearance_denominator_is_the_target_set_row=cl[
            "denominator_is_the_target_set"],
        seconds=round(time.time() - t0))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most this many entries. A capped run "
                         "is labelled capped and its totals are lower bounds")
    ap.add_argument("--max-residues", type=int, default=0,
                    help="skip entries larger than this, counted and named")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    if not CANDIDATES.exists():
        print(f"{CANDIDATES} is absent. NOT A PASS: nothing was processed. "
              f"Run bench/select_rotamer_case_series.py.")
        return 2
    cand = json.loads(CANDIDATES.read_text())["candidates"]
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as e:
        print(f"{e}\nNOT A PASS: nothing was processed.")
        return 2

    outp = pathlib.Path(a.out)
    prior = {}
    if outp.exists():
        try:
            prior = {r["entry"]: r
                     for r in json.loads(outp.read_text()).get("rows", [])}
        except (ValueError, KeyError):
            prior = {}

    # Smallest first, so that a capped run covers many entries rather than
    # one very large one. The order is recorded, because it decides which
    # entries a capped run reports on.
    order = sorted(cand, key=lambda c: c["residues_scored"])
    rows, skipped_size, not_reached = [], [], []
    carried, recomputed = [], []
    done = 0
    for c in order:
        # A row in one of these states is an answer and is carried on a
        # resume. An entry that proposed nothing, or whose map could not
        # be computed from a reflection file with no identifiable
        # amplitude column, has been answered as surely as one that was
        # corrected, and repeating it would cost a refinement for no new
        # information.
        TERMINAL = ("done", "nothing_proposed", "map_failed",
                    "apply_failed", "verdict_unavailable",
                    "decision_failed")
        stale_code = (c["entry"] in prior
                      and prior[c["entry"]].get("process_digest")
                      != process_digest())
        if (c["entry"] in prior
                and prior[c["entry"]].get("state") in TERMINAL
                and not stale_code):
            rows.append(prior[c["entry"]])
            carried.append(c["entry"])
            continue
        if stale_code and c["entry"] in prior:
            recomputed.append(c["entry"])
        if a.max_residues and c["residues_scored"] > a.max_residues:
            skipped_size.append(c["entry"])
            continue
        if a.limit and done >= a.limit:
            not_reached.append(c["entry"])
            continue
        with tempfile.TemporaryDirectory(prefix=f"rcs_{c['entry']}_") as t:
            row = process(c, pathlib.Path(t))
        rows.append(row)
        done += 1
        print(f"  {row['entry']:>6s} {row.get('state','?'):<20s} "
              f"flags {row.get('flags_considered','-'):>4} "
              f"proposed {row.get('n_proposed','-'):>3} "
              f"cleared {row.get('n_cleared','-'):>3} "
              f"new {len(row.get('new_outliers', [])) if 'new_outliers' in row else '-':>3} "
              f"{row.get('seconds','-')}s", flush=True)
        # The record is written after every entry, so that an interrupted
        # run leaves its results on disk.
        write_record(outp, {**_summary(rows, cand, skipped_size,
                                       not_reached, a, carried,
                                       recomputed),
                            "complete": False,
                            "do_not_quote": "this record was written while "
                            "the run was still going. Its totals are the "
                            "entries finished so far and nothing in it may "
                            "be quoted until `complete` is true."})

    res = {**_summary(rows, cand, skipped_size, not_reached, a,
                      carried, recomputed),
           "complete": True}
    write_record(outp, res)
    t = res["totals"]
    print(f"\n  {res['entries_processed']} of {res['candidates']} "
          f"candidate(s) processed"
          + (", CAPPED, so every total below is a LOWER BOUND"
             if res["capped"] else ""))
    print(f"  states: {json.dumps(res['states'])}")
    if carried:
        print(f"  {len(carried)} entry(ies) carried from a previous run "
              f"with a terminal state and not re-run")
    if recomputed:
        print(f"  {len(recomputed)} entry(ies) re-run because the code that "
              f"computes a row changed since they were written")
    print(f"  every row from this code: {res['every_row_from_this_code']} "
          f"(digest {res['process_digest']})")
    print(f"  acceptance: {t['applied']} of {t['proposed']} proposal(s) "
          f"applied, {t['declined']} declined by the conditions"
          + ("" if t["applied_plus_declined_equals_proposed"]
             else "   <- THESE DO NOT CLOSE, so one is summed over a "
                  "different set and none may be quoted"))
    if t["proposed_all_rows"] != t["proposed"]:
        print(f"  {t['proposed_all_rows'] - t['proposed']} further "
              f"proposal(s) were made on entries that did not finish and "
              f"are in neither figure above")
    print(f"  flags considered {t['flags_considered']}, "
          f"proposed {t['proposed']}, applied {t['applied']}, "
          f"declined {t['declined']}")
    print(f"  clearance: {t['cleared']} of {t['judged']} JUDGED "
          f"correction(s) cleared their flag, out of {t['targeted']} "
          f"applied, new outliers {t['new_outliers']}")
    if not t["clearance_denominator_is_the_target_set"]:
        print(f"  <- THE CLEARANCE DENOMINATOR IS NOT THE TARGET SET: "
              f"{t['targets_not_outliers_before']} target(s) were not "
              f"outliers in the before set and "
              f"{t['targets_not_scored_after']} were not scored on the "
              f"written model, so the rate above is over a subset and may "
              f"not be quoted as a rate over the applied corrections")
    print(f"  entries whose restraint-library counts were unchanged: "
          f"{t['library_unchanged']} of {t['entries_with_an_applied_op']}")
    print(f"  wrote {outp}")
    print("  WHAT THIS DOES NOT ESTABLISH: that a validation report agrees. "
          "The evaluator here is the same program the archive's pipeline "
          "runs, on a different build, and no report was obtained for any "
          "corrected model.")
    # The exit status carries two conditions: accounting that is short of
    # the flags considered, and a clearance denominator that is not the
    # target set. In either case the record describes a subset, and the
    # run exits 1.
    short = [r["entry"] for r in res["rows"]
             if r.get("accounting_complete") is False]
    if short:
        print(f"  {len(short)} entry(ies) carry fewer accounting entries "
              f"than flags considered: {short}. The case distribution "
              f"describes a subset.")
    if short or not t["clearance_denominator_is_the_target_set"]:
        return 1
    return 0


def write_record(path: pathlib.Path, payload: dict) -> None:
    """Write the record so that a concurrent reader never sees half of it.

    The record is rewritten after every entry, so that an interrupted run
    leaves its results on disk. It is written to a temporary name and
    renamed, which is atomic within a filesystem. The caller sets
    `complete`, so that a reader can tell a record written during a run
    from a finished one and decline to quote the former.
    """
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    tmp.replace(path)


def _summary(rows, cand, skipped_size, not_reached, a, carried=(),
             recomputed=()) -> dict:
    states: dict = {}
    for r in rows:
        states[r.get("state", "?")] = states.get(r.get("state", "?"), 0) + 1
    done = [r for r in rows if r.get("state") == "done"]
    reached_apply = [r for r in rows
                     if r.get("state") in ("done", "all_proposals_declined")]
    applied = [r for r in done if r.get("n_applied")]
    tot = {
        "flags_considered": sum(r.get("flags_considered", 0) for r in rows),
        # Summed over the same rows as `applied` and `declined`, so that
        # the three close. `proposed_all_rows` keeps the figure over every
        # row, under its own name.
        "proposed": sum(r.get("n_proposed", 0) for r in reached_apply),
        "proposed_all_rows": sum(r.get("n_proposed", 0) for r in rows),
        # Summed over every row that reached the apply step: the finished
        # rows and those whose proposals were all declined. An entry whose
        # every proposal was declined therefore counts in `proposed` and
        # in `declined`.
        "applied": sum(r.get("n_applied", 0) for r in reached_apply),
        "declined": sum(r.get("n_declined", 0) for r in reached_apply),
        # `targeted` is the applied operations, so `cleared / targeted` is
        # a clearance rate. The acceptance rate is `applied / proposed` and
        # is a separate quantity reported beside it.
        "targeted": sum(r.get("n_targeted", 0) for r in done),
        # The clearance denominator is what was judged: the targets the
        # evaluator scored as outliers before the edit and scored again
        # afterwards. A target missing from either side is counted in the
        # two fields below and is not credited as cleared.
        "judged": sum(r.get("n_judged", 0) for r in done),
        "targets_not_outliers_before": sum(
            len(r.get("targets_not_outliers_before") or []) for r in done),
        "targets_not_scored_after": sum(
            len(r.get("targets_not_scored_after") or []) for r in done),
        "cleared": sum(r.get("n_cleared", 0) for r in done),
        "new_outliers": sum(len(r.get("new_outliers", [])) for r in done),
        "entries_with_an_applied_op": len(applied),
        "library_unchanged": sum(1 for r in applied
                                 if r.get("library_unchanged")),
    }
    # Every proposal on an entry that reached the apply step was either
    # applied or declined, so the three totals have to close. The identity
    # is computed and recorded: where it fails, one of the three is summed
    # over a different set.
    tot["applied_plus_declined_equals_proposed"] = (
        tot["applied"] + tot["declined"] == tot["proposed"])
    # Every target has to be judged, or the rate describes a subset. The
    # clearance test compares the target set against the evaluator's
    # outlier set on the written model, so a target absent from either is
    # outside the comparison and the figure is over fewer flags than it
    # names.
    tot["clearance_denominator_is_the_target_set"] = (
        tot["judged"] == tot["targeted"])
    cases: dict = {}
    for r in rows:
        for k, v in (r.get("cases") or {}).items():
            cases[k] = cases.get(k, 0) + v
    return {
        "candidates": len(cand),
        "entries_processed": len(rows),
        "capped": bool(a.limit) or bool(a.max_residues),
        "limit": a.limit or None,
        "max_residues": a.max_residues or None,
        "entries_skipped_for_size": skipped_size,
        "entries_carried_from_a_previous_run": len(carried),
        "entries_recomputed_because_the_code_changed": len(recomputed),
        "process_digest": process_digest(),
        "every_row_from_this_code": all(
            r.get("process_digest") == process_digest() for r in rows),
        "entries_not_reached": not_reached,
        "order": "ascending by residues scored",
        "states": states,
        "decision_cases": cases,
        "totals": tot,
        "rows": rows,
        "what_this_does_not_establish": (
            "that a validation report agrees with the evaluator run here. "
            "No report was obtained for any corrected model, and the "
            "evaluator is the same program the archive's pipeline runs on a "
            "different build. Map coefficients were computed with a "
            "zero-cycle refinement from the deposited structure factors, so "
            "they are this package's maps rather than the depositor's. "
            "Flags are not independent within an entry, the molecule being "
            "present in several copies."),
    }


if __name__ == "__main__":
    raise SystemExit(main())
