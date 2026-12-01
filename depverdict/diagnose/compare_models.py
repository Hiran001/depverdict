# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Compare two depositions of one protein against each other.

A series of constructs from one depositor is the only independent witness,
within the files, to the sequence assignment. Every other operation in this
package compares a model against its own validation report or against its
own restraint library, so an error made consistently within one model is
not visible to them.

Worked example, which `compare_depositions` reproduces. Two depositions of
one protein assign different residue types to four consecutive residue
numbers, and every other shared residue number carries the same name in
both. It is not a numbering shift: an offset scan matches nearly every
residue at offset 0 and few at any other offset from -3 to +3. In both
structures the model fits its density worst in that window. At least one of the two assignments is
therefore wrong, and a side chain modelled as the wrong residue type is one
reading of the density profile both reports show. Which assignment is right
is settled by the construct sequence and by nothing in either file.

`compare_depositions`:

  1. Compares the two models' polymer sequences by residue number and
     reports every disagreement.
  2. Runs an offset scan, so that a numbering shift is distinguished from
     a sequence difference. Without the scan a shift would be reported as
     N substitutions.
  3. Where a validation report is supplied for either model, reports the
     per-residue real-space fit across the disagreeing window, with its
     flanks, for each. A disagreement alone says the files differ; the
     fit indicates which file to doubt. The fit is not a refit target:
     where the residue type is wrong the flag is correct, and an
     operation that lowers it by moving the atoms of the wrong side chain
     is cosmetic.

Scope:

  * **Which assignment is right is not decided.** Both are reported, with
    the fit of each to its own map. The construct sequence settles it and
    neither model carries it.
  * **Residue names are compared, not coordinates.** Two models with the
    same sequence and entirely different conformations agree here.
  * **Only the polymer is read.** Waters, ligands and cryoprotectants are
    numbered on their own scale in each file, so comparing them by number
    pairs unrelated molecules. They are counted and named as excluded.
  * **An agreement is not an identification.** Two unrelated files can
    agree at every shared number if they share few numbers, so the
    denominator is reported beside every count and the offset scan
    reports how many positions it could compare at each offset.

Usage:

    from depverdict.diagnose.compare_models import compare_depositions
    rec = compare_depositions("full.cif", "truncated.cif",
                              report_a="full_val.xml",
                              report_b="trunc_val.xml")
    rec["disagreements"]["value"]        # every differing residue number
    rec["numbering_shift"]["value"]      # {"A:B": offset, ...}, or None
                                         # when no offset aligns a pair
    rec["verdict"]                       # one derived sentence

or from a shell, for a caller that cannot import Python. The exit status
is 0 where the two models agree, 1 where they do not, 3 where nothing was
measured and 2 on a usage error:

    python -m depverdict.diagnose.compare_models MODEL_A MODEL_B \\
        [REPORT_A] [REPORT_B]

Every measurement in the returned record is

    {"status": "MEASURED",     "value": ..., "measured_by": ...}
    {"status": "NOT MEASURED", "value": None, "reason": ...,
     "what_would_supply_it": ...}

and nothing else, which is the shape `depverdict.orchestrate.state` uses. No
value is bare, and `not_measured` at the top lists by path every
measurement that could not be made.
"""
from __future__ import annotations

import datetime
import json
import pathlib

import gemmi

from ..safety import ReadOnlyGuard
from ..orchestrate.state import (NOT_MEASURED, measured, not_measured,
                                 not_measured_index)
from . import binding
from .valreport import ValidationReport

__all__ = ["compare_depositions", "OFFSET_RANGE", "WINDOW_PAD_RESIDUES",
           "ALIGNMENT_MIN_FRACTION"]

# ------------------------------------------------------------- the bars
# Every threshold applied here is named, carries where it came from, and is
# printed in the record it produces. None of them is a published standard.

#: Offsets scanned, as +/- this many residues. This project's choice: the
#: scan in the worked example above runs -3 to +3. A shift larger than this
#: is reported as "no offset aligns these chains" and not as a sequence
#: difference.
OFFSET_RANGE = 3

#: How far either side of a disagreement the real-space fit is reported.
#: This project's choice, taken from the worked example above, where the
#: four disagreements are read with six residues on either side.
WINDOW_PAD_RESIDUES = 6

#: The best offset must match at least this fraction of the shorter
#: chain's polymer residues before the two chains are called aligned at
#: all. This project's choice. Below it the record states that no offset
#: in the range aligns them, which is a different claim from a sequence
#: difference. In the worked example the aligning offset scores above
#: 0.95, and every other offset scores below 0.1.
ALIGNMENT_MIN_FRACTION = 0.5

#: A validation report whose residue names contradict the model's at this
#: many positions or more is not a report of that model, and its
#: real-space figures are NOT MEASURED rather than quoted. One contradiction
#: is enough: a residue name that contradicts the model shows the report
#: was made from other coordinates, and its figures would then describe
#: the wrong residues.
REPORT_BINDING_MAX_DISAGREEMENTS = 1


# --------------------------------------------------------------- reading

def _polymer_sequence(path: str) -> dict:
    """Polymer residues of model 0, by chain, keyed by (number, icode).

    Waters, ligands and cryoprotectants are excluded and counted: they are
    numbered on their own scale in each file, so comparing them by number
    pairs molecules that have nothing to do with each other.
    """
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    chains: dict = {}
    excluded: dict = {}
    ambiguous: list = []
    for ch in st[0]:
        names: dict = {}
        for res in ch:
            info = gemmi.find_tabulated_residue(res.name)
            is_polymer = bool(info and (info.is_amino_acid()
                                        or info.is_nucleic_acid()))
            if not is_polymer:
                excluded[res.name] = excluded.get(res.name, 0) + 1
                continue
            k = (res.seqid.num, (res.seqid.icode or "").strip())
            names.setdefault(k, []).append(res.name)
        seq = {}
        for k, found in names.items():
            # One number modelled as more than one residue type is
            # microheterogeneity, and it is legitimate. It is not compared,
            # because a comparison keyed on the number alone would answer
            # about whichever copy was read last. It is named and counted
            # instead, so the denominator of everything below is visible.
            if len(set(found)) > 1:
                ambiguous.append({"chain": ch.name, "resnum": k[0],
                                  "icode": k[1], "names": sorted(set(found))})
                continue
            seq[k] = found[0]
        if seq:
            chains[ch.name] = seq
    return {"chains": chains, "excluded_components": excluded,
            "ambiguous": ambiguous, "n_models": len(st)}


def _report_rows(path: str) -> list:
    """Every modelled residue row of a validation report."""
    return [r for r in ValidationReport(path).residues()
            if r.get("resnum") is not None]


# --------------------------------------------------------- the comparing

def _runs(numbers: list) -> list:
    """Consecutive integers grouped into runs."""
    out: list = []
    for n in sorted(numbers):
        if out and n == out[-1][-1] + 1:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _offset_scan(seq_a: dict, seq_b: dict, offset_range: int) -> dict:
    """How many residue names agree when B's numbering is shifted.

    Two denominators are reported at every offset: how many positions
    could be compared at that offset, and how many polymer residues the
    shorter chain has. The best offset is the one with the most matches,
    a tie going to the smaller shift, and `fraction_of_shorter_chain` is
    the match count over the shorter chain, so that an extreme offset
    overlapping three residues and agreeing on all three does not score
    as an alignment.
    """
    len_a, len_b = len(seq_a), len(seq_b)
    shorter = min(len_a, len_b) or 1
    rows = []
    for off in range(-offset_range, offset_range + 1):
        compared = matches = 0
        for (num, icode), name in seq_a.items():
            other = seq_b.get((num + off, icode))
            if other is None:
                continue
            compared += 1
            if other == name:
                matches += 1
        rows.append({"offset": off, "matches": matches,
                     "positions_compared": compared,
                     "fraction_of_shorter_chain": round(matches / shorter, 4)})
    best = max(rows, key=lambda r: (r["matches"], -abs(r["offset"])))
    rest = [r for r in rows if r is not best]
    second = max(rest, key=lambda r: r["matches"]) if rest else None
    return {"rows": rows, "best": best, "second_best": second,
            "chain_a_residues": len_a, "chain_b_residues": len_b,
            "shorter_chain_residues": shorter}


def _compare_chain(seq_a: dict, seq_b: dict, offset_range: int) -> dict:
    shared = sorted(set(seq_a) & set(seq_b))
    disagree = [{"resnum": n, "icode": i, "name_a": seq_a[(n, i)],
                 "name_b": seq_b[(n, i)]}
                for (n, i) in shared if seq_a[(n, i)] != seq_b[(n, i)]]
    scan = _offset_scan(seq_a, seq_b, offset_range)
    best = scan["best"]
    aligned = (best["fraction_of_shorter_chain"] >= ALIGNMENT_MIN_FRACTION)
    offset = best["offset"] if aligned else None
    shifted: list = []
    if aligned and offset:
        for (num, icode), name in sorted(seq_a.items()):
            other = seq_b.get((num + offset, icode))
            if other is not None and other != name:
                shifted.append({"resnum_a": num, "icode": icode,
                                "resnum_b": num + offset,
                                "name_a": name, "name_b": other})
    return {
        "residues_a": len(seq_a), "residues_b": len(seq_b),
        "shorter_chain_residues": scan["shorter_chain_residues"],
        "shared_numbers": len(shared),
        "agree_at_offset_0": len(shared) - len(disagree),
        "disagreements": disagree,
        "disagreeing_numbers": [d["resnum"] for d in disagree],
        "runs": _runs([d["resnum"] for d in disagree]),
        "offset_scan": scan["rows"],
        "best_offset": best, "second_best_offset": scan["second_best"],
        "aligned": aligned, "numbering_shift": offset,
        "disagreements_at_best_offset": shifted,
    }


# -------------------------------------------------------- the fit column

def _bind_report(model_path: str, rows: list) -> dict:
    """Does this report describe this model? Residue names are the key.

    Uses `depverdict.diagnose.binding.compare_resnames`, the one place in
    this package where that comparison is defined. Agreement is a
    rejection filter that did not fire, never an identification: two
    refinement rounds of one structure satisfy it and carry different
    real-space figures.
    """
    st = gemmi.read_structure(str(model_path))
    st.setup_entities()
    # The residue number is cast to int before it is used as a key.
    # `ValidationReport.residues()` returns it as a float and
    # `binding.key` compares numbers as text, so without the cast `10.0`
    # would not match the model's `10` and no residue name would be
    # compared. `ValidationReport.key_of` casts for the same reason.
    cmp = binding.compare_resnames(
        binding.model_residue_names(st),
        [{"chain": r["chain"], "resnum": int(r["resnum"]),
          "icode": r["icode"], "resname": r["resname"]} for r in rows])
    return {"agrees": cmp["agrees"], "disagrees": cmp["disagrees"],
            "absent_from_model": cmp["absent_from_model"],
            "status": cmp["status"], "refusal": cmp["refusal"],
            "rows_compared": len(rows), "examples": cmp["examples"],
            "examples_absent": cmp["examples_absent"],
            "what_agreement_establishes":
                binding.WHAT_AGREEMENT_ESTABLISHES}


#: The report's per-residue real-space figures, with what each one is, so
#: a reader of the table does not have to know the report's vocabulary.
FIT_FIELDS = {
    "rsrz": "the report's real-space R Z-score for this residue. Higher is "
            "a worse fit; the report's own outlier bar is 2.0",
    "rscc": "the real-space correlation coefficient for this residue",
    "rsr": "the report's real-space R for this residue. Lower is a better "
           "fit, and it is not the global R of the refinement",
    "ediam": "the report's EDIAm for this residue. A RESIDUE-LEVEL "
             "quantity: the usual 0.8 bar is not transferable to a "
             "single-atom species such as a water",
}


def _fit_window(rows: list, chain: str, numbers: list, pad: int) -> dict:
    """Per-residue real-space fit across a disagreeing window and flanks.

    Every figure is a node with its own status, not a bare number. A
    report that carries no EDIAm for a residue gives a NOT MEASURED node
    beside a measured RSRZ in the same row, so that an absent figure is
    not read as a zero. Absent figures are also counted per window, under
    `figures_absent_from_the_report`.
    """
    lo, hi = min(numbers) - pad, max(numbers) + pad
    inside = set(numbers)
    table, flank_rsrz, window_rsrz = [], [], []
    absent = dict.fromkeys(FIT_FIELDS, 0)
    for r in sorted(rows, key=lambda d: d["resnum"]):
        if r["chain"] != chain or not (lo <= r["resnum"] <= hi):
            continue
        in_window = int(r["resnum"]) in inside
        row = {"resnum": int(r["resnum"]), "resname": r["resname"],
               "disagreeing": in_window}
        for field, what in FIT_FIELDS.items():
            if r.get(field) is None:
                absent[field] += 1
                row[field] = not_measured(
                    f"the report carries no {field} for this residue. It is "
                    f"absent from the report, which is not a statement that "
                    f"the fit is good",
                    f"a report that assesses {field} at this position")
            else:
                row[field] = measured(r[field],
                                      f"the wwPDB report: {what}")
        table.append(row)
        if r["rsrz"] is not None:
            (window_rsrz if in_window else flank_rsrz).append(
                (r["rsrz"], int(r["resnum"]), r["resname"]))
    worst_in = max(window_rsrz) if window_rsrz else None
    worst_out = max(flank_rsrz) if flank_rsrz else None
    return {"chain": chain, "from": lo, "to": hi, "rows": table,
            "worst_rsrz_in_disagreeing": worst_in,
            "worst_rsrz_in_flanks": worst_out,
            "n_rsrz_in_disagreeing": len(window_rsrz),
            "n_rsrz_in_flanks": len(flank_rsrz),
            "figures_absent_from_the_report": absent}


# -------------------------------------------------------------- the call

def compare_depositions(model_a: str, model_b: str,
                        report_a: str | None = None,
                        report_b: str | None = None,
                        chain_map: dict | None = None,
                        offset_range: int = OFFSET_RANGE,
                        window_pad: int = WINDOW_PAD_RESIDUES) -> dict:
    """Compare two depositions of one protein by residue number.

    `model_a`, `model_b`   the two coordinate files.
    `report_a`, `report_b` their wwPDB validation reports, when available.
                   Each is bound to its own model by residue name before
                   anything is read from it; a report that does not
                   describe its model supplies NOT MEASURED, not figures.
    `chain_map`    {chain in A: chain in B}. Left out, chains are paired by
                   name and a chain present in only one file is named as
                   uncompared rather than dropped.
    `offset_range` offsets scanned, +/- this many residues.
    `window_pad`   how far either side of a disagreement the fit is read.

    Reads only. Writes nothing.
    """
    guard = ReadOnlyGuard()
    a_p, b_p = guard.register(model_a), guard.register(model_b)
    ra_p = guard.register(report_a) if report_a else None
    rb_p = guard.register(report_b) if report_b else None

    record: dict = {
        "what_this_is": "two depositions of one protein, compared against "
                        "each other by residue number",
        "what_is_compared": (
            "polymer residue NAMES at matching residue numbers, plus an "
            "offset scan so a numbering shift is distinguished from a "
            "sequence difference. Not coordinates, not conformation"),
        "what_it_cannot_establish": (
            "which assignment is correct. It reports both, and the fit of "
            "each model to its own map where a validation report is "
            "supplied. The construct sequence settles it and neither model "
            "carries it. Agreement between two files is a rejection filter "
            "that did not fire, not an identification. AND A POOR FIT "
            "REPORTED HERE IS NOT A REFIT TARGET: if the residue type is "
            "wrong, the flag is CORRECT and no amount of moving the atoms "
            "of the wrong side chain will clear it, so an operation that "
            "drives it down would be cosmetic"),
        "thresholds": {
            "offset_range": {
                "value": offset_range,
                "provenance": "this project's choice, the range scanned "
                              "in its worked case (-3 to +3). A shift "
                              "outside the range is reported as no "
                              "alignment, never as a sequence difference"},
            "window_pad_residues": {
                "value": window_pad,
                "provenance": "this project's choice: the window its "
                              "worked case is read over, 6 residues either "
                              "side"},
            "alignment_min_fraction": {
                "value": ALIGNMENT_MIN_FRACTION,
                "provenance": "this project's choice. Below it the record "
                              "states that no offset aligns the chains, "
                              "which is not a sequence difference"},
            "report_binding_max_disagreements": {
                "value": REPORT_BINDING_MAX_DISAGREEMENTS,
                "provenance": "this project's choice, and it is one: a "
                              "residue name contradicting the model is "
                              "decisive evidence the report is of another "
                              "model"}},
        "model_a": str(a_p), "model_a_digest": guard.digest(a_p)[:12],
        "model_b": str(b_p), "model_b_digest": guard.digest(b_p)[:12],
        "report_a": str(ra_p) if ra_p else None,
        "report_b": str(rb_p) if rb_p else None,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    seq_a, seq_b = _polymer_sequence(a_p), _polymer_sequence(b_p)
    for label, seq in (("a", seq_a), ("b", seq_b)):
        record[f"excluded_from_model_{label}"] = measured(
            seq["excluded_components"],
            "gemmi's component table: a residue that is neither an amino "
            "acid nor a nucleotide is not polymer and is not compared, "
            "because each file numbers its solvent and ligands on its own "
            "scale",
            n_instances=sum(seq["excluded_components"].values()))

    for label, seq in (("a", seq_a), ("b", seq_b)):
        record[f"ambiguous_positions_in_model_{label}"] = measured(
            seq["ambiguous"],
            "residue numbers carrying more than one residue type, which is "
            "microheterogeneity and is legitimate",
            n_positions=len(seq["ambiguous"]),
            note="THESE WERE NOT COMPARED, because a comparison keyed on "
                 "the residue number alone would answer about whichever "
                 "copy was read last. They are excluded from every count "
                 "below and listed here so the denominator is visible")

    pairs = (list(chain_map.items()) if chain_map else
             [(c, c) for c in sorted(set(seq_a["chains"])
                                     & set(seq_b["chains"]))])
    only_a = sorted(set(seq_a["chains"]) - {p[0] for p in pairs})
    only_b = sorted(set(seq_b["chains"]) - {p[1] for p in pairs})
    record["chains_uncompared"] = measured(
        {"only_in_a": only_a, "only_in_b": only_b},
        "chain names present in one model and not paired with a chain in "
        "the other",
        note="a chain here was NOT compared. Pair it explicitly with "
             "`chain_map` if the two files name one chain differently")

    if not pairs:
        why = ("the two models share no chain name, so no chain pair was "
               f"compared. Model A carries {sorted(seq_a['chains'])} and "
               f"model B carries {sorted(seq_b['chains'])}")
        supply = ("a `chain_map` naming which chain of A corresponds to "
                  "which chain of B")
        for key in ("chains_compared", "disagreements", "numbering_shift",
                    "offset_scan"):
            record[key] = not_measured(why, supply)
        # `real_space_fit` is a dict keyed by model on every branch, so
        # that a consumer reads one shape whichever branch produced it.
        record["real_space_fit"] = {
            label: not_measured(
                "no chain pair was compared, so there is no disagreeing "
                "window to read a fit across", supply)
            for label in ("a", "b")}
        record["verdict"] = f"NOT MEASURED: {why}"
        record["not_measured"] = not_measured_index(record)
        return record

    per_chain: dict = {}
    unresolved: list = []
    for ca, cb in pairs:
        if ca not in seq_a["chains"] or cb not in seq_b["chains"]:
            missing = [n for n, present in
                       ((f"{ca} in model A", ca in seq_a["chains"]),
                        (f"{cb} in model B", cb in seq_b["chains"]))
                       if not present]
            unresolved.append(f"{ca}:{cb} ({', '.join(missing)} carries no "
                              f"polymer residue)")
            continue
        per_chain[f"{ca}:{cb}"] = _compare_chain(
            seq_a["chains"][ca], seq_b["chains"][cb], offset_range)

    if not per_chain:
        # An empty comparison is not a pass. No pair named could be
        # resolved, so nothing was compared and every measurement is
        # NOT MEASURED.
        why = ("no chain pair could be resolved, so NOTHING was compared: "
               + "; ".join(unresolved)
               + f". Model A carries polymer chains "
                 f"{sorted(seq_a['chains'])} and model B carries "
                 f"{sorted(seq_b['chains'])}")
        for key in ("chains_compared", "disagreements", "numbering_shift",
                    "offset_scan"):
            record[key] = not_measured(
                why, "a `chain_map` naming chains that both models carry")
        record["real_space_fit"] = {
            label: not_measured(
                "no chain pair was compared, so there is no disagreeing "
                "window to read a fit across", "a resolved chain pair")
            for label in ("a", "b")}
        record["verdict"] = f"NOT MEASURED: {why}"
        record["not_measured"] = not_measured_index(record)
        return record

    record["chain_pairs_unresolved"] = measured(
        unresolved, "chain pairs named by `chain_map` that one of the two "
                    "models does not carry",
        note="a pair here was NOT compared")

    by = (f"polymer residue names at matching numbers, "
          f"{a_p.name} against {b_p.name}")
    record["chains_compared"] = measured(
        [{"chain_a": k.split(":")[0], "chain_b": k.split(":")[1],
          "residues_a": v["residues_a"], "residues_b": v["residues_b"],
          "shared_numbers": v["shared_numbers"],
          "agree_at_offset_0": v["agree_at_offset_0"],
          "disagreements": len(v["disagreements"])}
         for k, v in per_chain.items()], by)

    all_disagree = sorted({d["resnum"] for v in per_chain.values()
                           for d in v["disagreements"]})
    record["disagreements"] = measured(
        all_disagree,
        f"{by}; every residue number whose name differs between the two "
        f"models, over all chain pairs compared",
        per_chain={k: v["disagreements"] for k, v in per_chain.items()},
        runs=_runs(all_disagree))

    record["offset_scan"] = measured(
        {k: {"rows": v["offset_scan"], "best": v["best_offset"],
             "second_best": v["second_best_offset"],
             "aligned": v["aligned"],
             "chain_a_residues": v["residues_a"],
             "chain_b_residues": v["residues_b"],
             "shorter_chain_residues": v["shorter_chain_residues"]}
         for k, v in per_chain.items()},
        "residue names of A compared against B's at every offset in "
        f"[-{offset_range}, +{offset_range}], with the number of positions "
        f"compared and the fraction of the shorter chain reported at each")

    shifts = {k: v["numbering_shift"] for k, v in per_chain.items()}
    unaligned = [k for k, v in per_chain.items() if not v["aligned"]]
    if unaligned:
        record["numbering_shift"] = not_measured(
            f"chain pair(s) {unaligned} do not align at any offset in "
            f"[-{offset_range}, +{offset_range}]: the best offset matches "
            f"below {ALIGNMENT_MIN_FRACTION:.0%} of the shorter chain. "
            f"Whether a shift exists is therefore UNKNOWN, and the "
            f"disagreements above must NOT be read as substitutions",
            "a wider offset range, an explicit chain_map, or a check that "
            "these are two models of the same protein",
            # A single node cannot be half measured, so the whole key is
            # NOT MEASURED when any pair fails to align. Each pair's best
            # offset is still carried here, labelled as not accepted.
            per_chain_best_offset_not_accepted={
                k: v["best_offset"] for k, v in per_chain.items()},
            pairs_that_did_align=[k for k, v in per_chain.items()
                                  if v["aligned"]] or None)
    else:
        record["numbering_shift"] = measured(
            shifts,
            "the offset at which each chain pair's names agree best, "
            f"accepted only above {ALIGNMENT_MIN_FRACTION:.0%} of the "
            f"shorter chain",
            per_chain_disagreements_after_shift={
                k: v["disagreements_at_best_offset"]
                for k, v in per_chain.items()})

    # ---- the real-space fit across the disagreeing window
    fit: dict = {}
    for label, rpath, mpath in (("a", ra_p, a_p), ("b", rb_p, b_p)):
        if rpath is None:
            fit[label] = not_measured(
                f"no validation report was supplied for model {label}, so "
                f"nothing is known here about how that model fits its "
                f"density. A disagreement on its own says the two files "
                f"differ and never which one to doubt",
                f"the wwPDB validation report for model {label}, as "
                f"`report_{label}`")
            continue
        try:
            rows = _report_rows(rpath)
        except Exception as exc:                              # noqa: BLE001
            fit[label] = not_measured(
                f"the report at {rpath} could not be read: "
                f"{type(exc).__name__}: {exc}",
                "a wwPDB validation report in XML form")
            continue
        bind = _bind_report(mpath, rows)
        if (bind["disagrees"] >= REPORT_BINDING_MAX_DISAGREEMENTS
                or bind["status"] == binding.DISAGREES):
            fit[label] = not_measured(
                f"the report at {rpath} contradicts model {label}: "
                f"{bind['disagrees']} of {bind['rows_compared']} residue "
                f"row(s) name a different residue and "
                f"{bind['absent_from_model']} name a residue the model does "
                f"not carry (e.g. "
                f"{(bind['examples'] or bind['examples_absent'])[:3]}), so "
                f"it is a report of a different model and nothing was read "
                f"from it",
                "the validation report generated from THIS coordinate file",
                binding=bind)
            continue
        if bind["status"] == binding.UNCHECKED:
            # Nothing was compared, so the report is not shown to describe
            # the model and nothing is read from it.
            fit[label] = not_measured(
                f"the report at {rpath} carries {bind['rows_compared']} "
                f"residue row(s) and none of them supplied a residue name "
                f"this model could be compared against, so it was NOT shown "
                f"to describe model {label} and nothing was read from it",
                "a validation report carrying per-residue rows for this "
                "model",
                binding=bind)
            continue
        if not all_disagree:
            fit[label] = not_measured(
                "the two models disagree nowhere, so there is no window to "
                "read a fit across. This is a fact about the comparison and "
                "not about the model's density",
                "two models that disagree somewhere")
            continue
        windows = []
        for key, v in per_chain.items():
            ca, cb = key.split(":")
            nums = v["disagreeing_numbers"]
            if not nums:
                continue
            chain = ca if label == "a" else cb
            for run in _runs(nums):
                windows.append(_fit_window(rows, chain, run, window_pad))
        fit[label] = measured(
            windows,
            f"wwPDB per-residue real-space figures from {pathlib.Path(rpath).name}, "
            f"read across each disagreeing run and {window_pad} residues "
            f"either side",
            report=str(rpath), report_digest=guard.digest(rpath)[:12],
            binding=bind,
            note="rsrz, rscc and EDIAm are the report's own numbers for "
                 "this model against its own map. They are comparable "
                 "between the two structures only as a statement about "
                 "each model's own fit, never as one map against another. "
                 "Each figure in a row carries its own status, and an "
                 "absent one does NOT appear in this record's top-level "
                 "not_measured index because it is data inside one "
                 "measurement: `figures_absent_from_the_report` counts "
                 "them per window",
            fit_fields=dict(FIT_FIELDS))
    record["real_space_fit"] = fit

    # ---- the verdict, derived from the measurements above. One sentence
    # for the comparison (no alignment, numbering shift, no disagreement or
    # sequence difference), one per fit window or per model whose fit is
    # NOT MEASURED, and one for unpaired chains.
    parts = []
    if unaligned:
        parts.append(
            f"NO ALIGNMENT: chain pair(s) {unaligned} match below "
            f"{ALIGNMENT_MIN_FRACTION:.0%} of the shorter chain at every "
            f"offset in [-{offset_range}, +{offset_range}]. The "
            f"disagreements are NOT substitutions and these may not be two "
            f"models of one protein")
    elif any(s for s in shifts.values()):
        moved = {k: s for k, s in shifts.items() if s}
        after = sum(len(v["disagreements_at_best_offset"])
                    for v in per_chain.values())
        parts.append(
            f"NUMBERING SHIFT: {moved}. The names agree best when B's "
            f"numbering is shifted, so the {len(all_disagree)} "
            f"disagreement(s) at offset 0 are a numbering difference and "
            f"not substitutions. After the shift, {after} residue(s) still "
            f"disagree")
    elif not all_disagree:
        parts.append(
            f"NO DISAGREEMENT: every one of "
            f"{sum(v['shared_numbers'] for v in per_chain.values())} shared "
            f"residue number(s) across {len(per_chain)} chain pair(s) "
            f"carries the same residue name, and offset 0 is the best "
            f"alignment")
    else:
        best_other = max((v["second_best_offset"]["matches"]
                          for v in per_chain.values()
                          if v["second_best_offset"]), default=0)
        parts.append(
            f"SEQUENCE DIFFERENCE at residue number(s) {all_disagree}: "
            f"{sum(v['agree_at_offset_0'] for v in per_chain.values())} of "
            f"{sum(v['shared_numbers'] for v in per_chain.values())} shared "
            f"numbers agree at offset 0, and no other offset in "
            f"[-{offset_range}, +{offset_range}] matches more than "
            f"{best_other}, so this is NOT a numbering shift")
    for label in ("a", "b"):
        node = fit[label]
        if node["status"] == NOT_MEASURED:
            parts.append(f"Fit for model {label}: NOT MEASURED, "
                         f"{node['reason'][:120]}")
            continue
        for w in node["value"]:
            win, fl = w["worst_rsrz_in_disagreeing"], w["worst_rsrz_in_flanks"]
            if win is None or fl is None:
                parts.append(
                    f"Model {label} chain {w['chain']} {w['from']}-{w['to']}: "
                    f"the report carries RSRZ for "
                    f"{w['n_rsrz_in_disagreeing']} disagreeing and "
                    f"{w['n_rsrz_in_flanks']} flanking residue(s), so the "
                    f"two cannot be compared")
            elif win[0] > fl[0]:
                parts.append(
                    f"Model {label} chain {w['chain']}: the worst real-space "
                    f"fit in {w['from']}-{w['to']} is INSIDE the disagreeing "
                    f"residues, {win[2]}{win[1]} at RSRZ {win[0]}, against "
                    f"{fl[2]}{fl[1]} at {fl[0]} in the flanks")
            else:
                parts.append(
                    f"Model {label} chain {w['chain']}: the worst real-space "
                    f"fit in {w['from']}-{w['to']} is OUTSIDE the "
                    f"disagreeing residues, {fl[2]}{fl[1]} at RSRZ {fl[0]}, "
                    f"against {win[2]}{win[1]} at {win[0]} inside")
    unpaired = record["chains_uncompared"]["value"]
    if unpaired["only_in_a"] or unpaired["only_in_b"]:
        parts.append(
            f"NOT COMPARED: chain(s) {unpaired['only_in_a']} of model A and "
            f"{unpaired['only_in_b']} of model B were paired with nothing, "
            f"so no statement above covers them")
    record["verdict"] = " ".join(parts)
    record["not_measured"] = not_measured_index(record)
    return record


# ------------------------------------------------------------------ main

def _main(argv) -> int:
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[0])
        print("\nusage: python -m depverdict.diagnose.compare_models "
              "MODEL_A MODEL_B [REPORT_A] [REPORT_B]")
        return 2
    rec = compare_depositions(argv[1], argv[2],
                              argv[3] if len(argv) > 3 else None,
                              argv[4] if len(argv) > 4 else None)
    print(json.dumps(rec, indent=2, default=str))
    print("\n" + rec["verdict"])
    node = rec["disagreements"]
    # The exit status lets a caller chain on the result: 0 the two models
    # agree, 1 they do not, 3 NOT MEASURED, which is neither.
    if node["status"] == NOT_MEASURED:
        return 3
    return 1 if node["value"] else 0


if __name__ == "__main__":                                    # pragma: no cover
    import sys
    raise SystemExit(_main(sys.argv))
