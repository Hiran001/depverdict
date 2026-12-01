# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The loop: the validation report says what is flagged, the density says
what to do.

    report ---> flagged residues ---> density at those atoms ---> recommendation

The report is the standard a deposition is measured against. The density is the
experiment. Neither this module nor anything it calls modifies a model: it
measures and states what the measurement implies, with the numbers attached so
that the recommendation can be checked.

Everything here runs locally on the machine holding the files. The validation
report is read as a local file, which the user obtains from the wwPDB
validation server or a OneDep session. This module has no network code;
obtaining a report is the separate, consent-gated `depverdict.fetch_report`.
"""
from __future__ import annotations
import pathlib
import gemmi
from . import binding
from .density import Maps, assess, model_mean_b
from .valreport import ValidationReport
from ..safety import ReadOnlyGuard


class ReportModelMismatch(ValueError):
    """The validation report was not generated from the model supplied.

    Raised rather than warned: every residue-level verdict downstream is
    keyed on chain and residue number, so a mismatched report would attach
    each verdict to a different residue.
    """


# --------------------------------------------------------------- identity
# Which model a report describes. A wwPDB session identifier does not
# answer this: one deposition series accumulates many reports under a single
# identifier, the identifier does not order them, and a composition change
# made mid-series (a phosphate reassigned to sulfate, say) leaves reports on
# both sides of the change carrying the same identifier. Filename and date
# order no better, because a report is often re-downloaded after the
# coordinates move on.
#
# Three quantities in the report itself do answer it, and they are compared
# here against the coordinates:
#
#   residue names     cheap, but only for positions the report flags, so a
#                     clean report gives nothing to compare
#   atom count        per residue and in total, from NatomsEDS
#   component types   the set of chemical component names the report lists
#
# Each is reported with its own coverage. A quantity the report does not
# carry is UNCHECKED, never a pass: a cryo-EM report omits NatomsEDS
# entirely, so for those the atom count is not compared and the result
# states it.

#: Per-residue atom count in a wwPDB validation report. It counts atoms as
#: deposited: hydrogens included when the depositor modelled them, every
#: alternate conformer of one residue name merged into one total, and that
#: total repeated on each altcode subgroup of the residue. The model-side
#: mirror is therefore len(residue) over the first model, which counts
#: hydrogens and alternate conformers the same way. A model with hydrogens
#: stripped, or with waters removed, therefore does not match a report
#: generated before that edit.
_NATOMS = "NatomsEDS"


def _subgroups_of_first_model(root):
    """The report's residue entries for its lowest-numbered model.

    A report on an ensemble carries every model. The coordinate side of every
    comparison below is the first model of the file, so one model is selected
    on the report side too rather than summing across all of them.
    """
    subs = root.findall(".//ModelledSubgroup")
    nums = set()
    for s in subs:
        v = s.attrib.get("model")
        if v is None:
            continue
        try:
            nums.add(int(float(v)))
        except ValueError:
            pass
    first = min(nums) if nums else None
    if first is None:
        return subs, None
    out = []
    for s in subs:
        v = s.attrib.get("model")
        if v is None:
            out.append(s)
            continue
        try:
            if int(float(v)) == first:
                out.append(s)
        except ValueError:
            pass
    return out, first


def _report_composition(root) -> dict:
    """Atom count per residue and the component set, as the report has them.

    A residue group is keyed on (chain, resnum, icode, resname). The residue
    name is part of the key because microheterogeneity puts two component
    names at one residue number, each with its own atom count.

    A group whose atom count the report does not carry, or whose entries
    disagree about it, is kept with a value of None and counted, so that an
    unreadable count is not read as agreement.
    """
    subs, model_id = _subgroups_of_first_model(root)
    seen: dict[tuple, set] = {}
    components: set[str] = set()
    unkeyable = 0
    for s in subs:
        a = s.attrib
        rn = (a.get("resname") or "").strip().upper()
        if rn:
            components.add(rn)
        try:
            num = int(float(a.get("resnum")))
        except (TypeError, ValueError):
            unkeyable += 1
            continue
        key = (a.get("chain", ""), num, (a.get("icode") or "").strip(), rn)
        try:
            n = int(float(a.get(_NATOMS)))
        except (TypeError, ValueError):
            n = None
        seen.setdefault(key, set()).add(n)

    atoms: dict[tuple, int | None] = {}
    inconsistent = []
    for key, vals in seen.items():
        real = {v for v in vals if v is not None}
        if len(real) == 1:
            atoms[key] = real.pop()
        else:
            if len(real) > 1:
                inconsistent.append(key)
            atoms[key] = None
    return {"atoms": atoms, "components": components,
            "inconsistent": inconsistent, "unkeyable": unkeyable,
            "subgroups": len(subs), "model": model_id}


def _model_composition(st) -> dict:
    """Atom count per residue and the component set, from the coordinates.

    Keyed and counted to mirror _report_composition exactly: first model,
    all atoms present including hydrogens and every alternate conformer.
    """
    groups: dict[tuple, int] = {}
    components: set[str] = set()
    for ch in st[0]:
        for res in ch:
            nm = res.name.strip().upper()
            components.add(nm)
            key = (ch.name, res.seqid.num, (res.seqid.icode or "").strip(), nm)
            groups[key] = groups.get(key, 0) + len(res)
    return {"groups": groups, "components": components,
            "atoms": sum(groups.values())}


def _compare_atom_count(rep: dict, mod: dict) -> tuple[dict, list[str]]:
    """Does the report account for the atoms the model holds?

    Two comparisons, because the report's coverage of NatomsEDS can be
    partial and a partial total is a lower bound on the model's atoms:

      per residue group, over the groups common to both, which must agree
      exactly; and

      the report's total against the model's total, where the report can
      only be smaller, never larger. A report accounting for more atoms than
      the model holds describes something else.
    """
    readable = {k: v for k, v in rep["atoms"].items() if v is not None}
    shared = [k for k in readable if k in mod["groups"]]
    rep_shared = sum(readable[k] for k in shared)
    mod_shared = sum(mod["groups"][k] for k in shared)
    rep_total = sum(readable.values())
    per_group = [f"{k[0]}/{k[3]}{k[1]}: report counts {readable[k]} atom(s), "
                 f"model has {mod['groups'][k]}"
                 for k in shared if readable[k] != mod["groups"][k]]
    complete = (len(readable) == len(rep["atoms"]) and not rep["unkeyable"]
                and not rep["inconsistent"])

    out = {
        "groups_in_report": len(rep["atoms"]),
        "groups_with_an_atom_count": len(readable),
        "groups_compared": len(shared),
        "groups_absent_from_model": len(readable) - len(shared),
        "subgroups_without_a_residue_number": rep["unkeyable"],
        "groups_with_conflicting_atom_counts": len(rep["inconsistent"]),
        "report_atoms_over_compared_groups": rep_shared,
        "model_atoms_over_compared_groups": mod_shared,
        "report_atoms_total": rep_total,
        "model_atoms_total": mod["atoms"],
        "coverage_complete": complete,
        # Which model of the report the figures above come from. None where
        # the report carries no model number, in which case every residue
        # entry in it was used.
        "report_model": rep["model"],
        "examples": per_group[:5],
    }
    if not rep["atoms"]:
        out["status"] = "UNCHECKED"
        out["reason"] = ("the report lists no modelled residues, so there is "
                         "no atom count in it to compare")
        return out, []
    if not readable:
        out["status"] = "UNCHECKED"
        out["reason"] = (
            f"the report carries no per-residue atom count ({_NATOMS}) for any "
            f"of its {len(rep['atoms'])} residue group(s). Cryo-EM reports omit "
            f"it. Nothing was compared, which is not agreement")
        return out, []
    if not shared:
        out["status"] = "UNCHECKED"
        out["reason"] = (
            f"none of the {len(readable)} residue group(s) carrying an atom "
            f"count is present in the model under the same chain, number and "
            f"name, so no atom count could be compared")
        return out, []

    refusals = []
    if per_group:
        refusals.append(
            f"{len(per_group)} of {len(shared)} compared residue group(s) hold "
            f"a different number of atoms in the model than the report counts: "
            + "; ".join(per_group[:3]) + ".")
    if rep_shared != mod_shared:
        refusals.append(
            f"over the {len(shared)} residue group(s) common to both, the "
            f"report counts {rep_shared} atom(s) and the model has "
            f"{mod_shared}.")
    if rep_total > mod["atoms"]:
        refusals.append(
            f"the report accounts for {rep_total} atom(s) across "
            f"{len(readable)} residue group(s) while the model holds "
            f"{mod['atoms']} atom(s) in total, so the report describes atoms "
            f"the model does not contain.")
    if refusals:
        out["status"] = "disagrees"
    elif complete:
        out["status"] = "agrees"
    else:
        out["status"] = "agrees_partial_coverage"
    return out, refusals


def _compare_components(rep: dict, mod: dict) -> tuple[dict, list[str]]:
    """Does the report name the same chemical component types as the model?

    The quantity is the set of component names the report lists, waters and
    ligands included, which is what catches a composition change (a
    phosphate reassigned to sulfate) in a report where nothing is flagged.

    This is not wwPDB's entity-based count of "unique types of molecules":
    an entity count read from coordinates is not stable across file formats,
    where the same model gives one count as mmCIF and another as PDB. A
    component-name set is computed identically from either.
    """
    rep_c, mod_c = rep["components"], mod["components"]
    only_report = sorted(rep_c - mod_c)
    only_model = sorted(mod_c - rep_c)
    out = {"report_component_types": len(rep_c),
           "model_component_types": len(mod_c),
           "in_report_not_in_model": only_report,
           "in_model_not_in_report": only_model}
    if not rep_c:
        out["status"] = "UNCHECKED"
        out["reason"] = ("the report names no modelled component, so its "
                         "composition could not be compared")
        return out, []
    def _some(names: list[str]) -> str:
        """Up to five names, with the count of the rest, so a wholly
        different composition does not bury the numbers in a name list."""
        return (", ".join(names[:5])
                + (f" and {len(names) - 5} more" if len(names) > 5 else ""))

    refusals = []
    if only_report or only_model:
        refusals.append(
            f"the report names {len(rep_c)} component type(s) and the model "
            f"contains {len(mod_c)}"
            + (f", with {len(only_report)} in the report but not the model "
               f"({_some(only_report)})" if only_report else "")
            + (f", with {len(only_model)} in the model but not the report "
               f"({_some(only_model)})" if only_model else "") + ".")
    out["status"] = "disagrees" if refusals else "agrees"
    return out, refusals


def bind_report_to_model(st, vr, flagged: dict) -> dict:
    """Whether this report is compatible with this model. Raises when it
    is not.

    What agreement establishes. The three keys are residue names at flagged
    positions, the deposited atom total and the component types present.
    Each is a rejection filter: a disagreement proves the report was made
    from a different model, which is the decision this function makes.
    Agreement is the weaker statement that nothing here distinguishes them.

    Two rounds of the same refinement have identical composition, identical
    residue identities and the same atom total while differing in every
    coordinate, occupancy and B factor, so they pass all three keys and
    carry different validation outliers. Exact pairing needs provenance the
    report does not carry: record the submitted coordinate and reflection
    digests against the returned report digest. For a report with no such
    record, identity is unverified, and an action resting on residue-level
    evidence from it rests on an unverified pairing.

    The pairing is decided in this one place, so that every operation
    acting on report-derived evidence, the water triage included, applies
    the same test before it classifies or writes anything.

    `flagged` is the report's flagged positions keyed by (chain, resnum,
    icode), which the caller has already built. Returns the comparison, and
    raises `ReportModelMismatch` when any key refuses.
    """
    # Whether this report describes this model. The join below is by
    # chain, residue number and insertion code, without the residue name,
    # so a report produced from a different model would attach every flag
    # to whatever residue carries that number. A wwPDB session identifier
    # does not identify a model: one identifier can cover several reports
    # made from models that differ by thousands of atoms. The residue name
    # the report gives is the cheapest independent witness, so it is
    # compared before anything is judged.
    #
    # Names alone are a weak key, for two reasons: they are available
    # only at positions the report flags, so a clean report offers
    # nothing to compare, and they agree between any two models of the
    # same sequence however far apart those models are in atom count. The
    # atom count and the component types are therefore compared as well,
    # each with its own coverage, and the verdict is taken after coverage.
    #
    # The residue-name key comes from the shared policy in `binding`,
    # which also decides the PDF triage path.
    model_names = binding.model_residue_names(st)
    names = binding.compare_resnames(
        model_names,
        [{"chain": c, "resnum": n, "icode": ic,
          "resname": r.get("resname")} for (c, n, ic), r in flagged.items()])
    agree, disagree = names["agrees"], names["examples"]
    absent = names["absent_from_model"]
    refusals = [names["refusal"]] if names["refusal"] else []
    # The key sets are the per-position classification and are for a caller
    # that quarantines rather than refuses. This one refuses, so they are
    # dropped from the returned comparison rather than carried as unused
    # state a reader would have to interpret.
    names = {k: v for k, v in names.items()
             if k not in ("contradicted_keys", "absent_keys", "refusal",
                          "what_agreement_establishes")}

    rep_comp = _report_composition(vr.root)
    mod_comp = _model_composition(st)
    atoms, atom_refusals = _compare_atom_count(rep_comp, mod_comp)
    comps, comp_refusals = _compare_components(rep_comp, mod_comp)
    refusals += atom_refusals + comp_refusals

    checked = {"resnames": names["status"], "atom_count": atoms["status"],
               "component_types": comps["status"]}
    if "UNCHECKED" in checked.values():
        status = "UNCHECKED"
    elif any(v.endswith("partial_coverage") for v in checked.values()):
        status = "agrees_partial_coverage"
    else:
        status = "agrees"

    match = {
        # The overall status is computed after coverage: a key the report
        # cannot supply leaves the whole comparison UNCHECKED rather
        # than passing on the keys that were available.
        "status": "disagrees" if refusals else status,
        # Carried with the result, so that a consumer reading `status`
        # alone does not take a rejection filter that did not fire for a
        # positive identification. Two refinement rounds of one structure
        # satisfy every key here and carry different outliers.
        "what_agreement_establishes": binding.WHAT_AGREEMENT_ESTABLISHES,
        "keys": checked,
        "resnames": names, "atom_count": atoms, "component_types": comps,
        # Flat copies of the residue-name figures, which name the key
        # they come from so a reader cannot mistake them for the whole
        # comparison.
        "flagged_positions": len(flagged), "resname_agrees": agree,
        "resname_disagrees": names["disagrees"], "absent_from_model": absent,
        "examples": names["examples"],
    }
    if refusals:
        raise ReportModelMismatch(
            "the validation report does not describe this model. "
            + " ".join(refusals)
            + " Nothing was judged. A wwPDB session identifier does not "
              "identify a model, so match the report to the coordinates "
              "it was generated from rather than by session or filename. "
              "Atom counts are compared as deposited, hydrogens and "
              "alternate conformers included, so a model with hydrogens "
              "stripped or waters removed will not match a report made "
                  "before that edit.")
    return match


def diagnose(model: str, maps_mtz: str = "", report: str = "",
             only_flagged: bool = True, limit: int = 0) -> dict:
    """Assess the residues a validation report flags.

    With no report, every residue is assessed, which takes longer and
    returns more rows, and is available before a report exists. Waters are
    not assessed. `limit`, where non-zero, caps the number of rows.
    """
    guard = ReadOnlyGuard()
    mp = guard.register(model)
    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    mean_b = model_mean_b(st)

    # A rejected map is not assigned. The candidate is held in a separate
    # name and promoted only once it has been shown to describe this
    # crystal, so that no sampling below can run against a map that was
    # refused and a result never carries both a refusal and a density
    # verdict.
    maps = None
    map_error = ""
    if maps_mtz:
        guard.register(maps_mtz)
        try:
            candidate = Maps(maps_mtz)
            candidate.assert_matches_model(st)
        except Exception as e:
            map_error = f"{type(e).__name__}: {e}"
        else:
            maps = candidate

    flagged, summary = {}, {}
    match = None          # bound here, because it is read below whether or
                          # not a report was supplied
    if report:
        guard.register(report)
        vr = ValidationReport(report)
        summary = vr.summary()
        # Keyed with the insertion code, and conformers are merged rather
        # than overwritten. A report carries one row per alternate
        # conformation of a position, and those rows share a key. The flags
        # are unioned and the worse figure kept, so the result does not
        # depend on the order of the rows, and the number of rows is
        # recorded so that a reader can see the position carried more than
        # one.
        for r in vr.flagged():
            if r["resnum"] is None:
                continue
            k = vr.key_of(r)
            prev = flagged.get(k)
            if prev is None:
                flagged[k] = {**r, "report_rows": 1}
                continue
            merged = dict(prev)
            merged["report_rows"] = prev.get("report_rows", 1) + 1
            merged["flags"] = sorted(set(prev.get("flags", []))
                                     | set(r.get("flags", [])))
            for field, worse in (("rsrz", max), ("rscc", min)):
                a_, b_ = prev.get(field), r.get(field)
                merged[field] = (b_ if a_ is None else
                                 a_ if b_ is None else worse(a_, b_))
            alts = {x for x in (prev.get("altcode"), r.get("altcode")) if x}
            merged["altcodes"] = sorted(alts)
            flagged[k] = merged

        match = bind_report_to_model(st, vr, flagged)

    rows = []
    for ch in st[0]:
        for res in ch:
            if res.name == "HOH":
                continue
            key = (ch.name, res.seqid.num, (res.seqid.icode or "").strip())
            fl = flagged.get(key)
            if only_flagged and report and not fl:
                continue
            item = {"chain": ch.name, "seqid": res.seqid.num,
                    "icode": (res.seqid.icode or "").strip(),
                    "resname": res.name,
                    "report_flags": (fl or {}).get("flags", []),
                    "report_rows_for_this_position":
                        (fl or {}).get("report_rows"),
                    "report_altcodes": (fl or {}).get("altcodes"),
                    "report_rsrz": (fl or {}).get("rsrz"),
                    "report_rscc": (fl or {}).get("rscc")}
            if maps is not None:
                a = assess(res, maps, mean_b)
                item.update({"density_verdict": a["verdict"],
                             "recommendation": a["recommendation"],
                             "mainchain_min_sigma": a["evidence"]["mainchain_min_sigma"],
                             "sidechain_min_sigma": a["evidence"]["sidechain_min_sigma"],
                             "worst_fofc_sigma": a["evidence"]["worst_fofc_sigma"],
                             "mean_b": a["mean_b"], "notes": a["notes"]})
            elif map_error:
                # A map that was supplied and refused is reported
                # separately from no map: the recommendation names the
                # refusal, which directs the depositor to the file supplied
                # rather than to a second one.
                item["density_verdict"] = "map_refused"
                item["recommendation"] = (
                    f"No density verdict: the map coefficients supplied were "
                    f"refused and nothing was sampled from them. "
                    f"{map_error} Supply coefficients computed from THIS "
                    f"model's refinement, or re-run without --maps to get "
                    f"the report-only assessment.")
            else:
                item["density_verdict"] = "no_maps_supplied"
                item["recommendation"] = (
                    "Supply map coefficients (--maps) to judge this. Without "
                    "them a validation flag cannot be told from a real feature, "
                    "and acting on it is guesswork.")
            rows.append(item)
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["density_verdict"]] = counts.get(r["density_verdict"], 0) + 1

    do_not_fix = [r for r in rows if r["density_verdict"] in
                  ("backbone_not_in_density", "sidechain_absent")]

    return {
        "model": str(mp), "maps": maps_mtz or None, "report": report or None,
        "map_error": map_error or None,
        "report_summary": summary,
        # Present whether or not a report was supplied, so that a reader
        # can tell "the report was checked against the model and agrees"
        # from "no report was supplied", which an absent key cannot
        # distinguish.
        "report_matches_model": match,
        "model_mean_b": round(mean_b, 1),
        "residues_assessed": len(rows),
        # What the assessed set is, recorded rather than left to be inferred
        # from the presence of a flag. `only_flagged` restricts the set only
        # when a report was read, so without a report --all-residues has no
        # effect. The scope states which case applied, and every renderer
        # reads it from here.
        "residue_scope": (
            "report-flagged residues only" if (report and only_flagged)
            else "every residue in the model" if report
            else "every residue in the model; NO REPORT WAS SUPPLIED, so "
                 "restricting to flagged residues was not possible and "
                 "--all-residues had no effect"),
        "report_was_read": bool(report),
        "verdict_counts": counts,
        "do_not_fix_geometrically": len(do_not_fix),
        # The count has a different meaning in each scope, which the key
        # name does not carry. With a report it covers the report-flagged
        # residues whose atoms the data do not place. Without one it covers
        # every such residue in the model, which is a larger set.
        "do_not_fix_geometrically_scope": (
            "residues the report flags, whose atoms the map does not place"
            if report else
            "every residue whose atoms the map does not place. NOT a count of "
            "flagged residues: no report was read"),
        "residues": rows,
        "inputs_intact": guard.verify_unchanged()["intact"],
        "scope": (
            "Density separates 'there is nothing there to fix' from 'there is "
            "something there'. It does NOT separate a real, unusual, "
            "density-supported feature from a genuine modelling error in good "
            "density. A residue reported as well ordered may still be one that "
            "should be left alone. This is a filter, not an oracle."),
    }


def text_report(d: dict, verbose: bool = False) -> str:
    BAR = "=" * 78
    L = [BAR, "DENSITY-ANCHORED DIAGNOSIS", BAR, "",
         f"model   {d['model']}"]
    if d.get("maps"):
        L.append(f"maps    {d['maps']}")
    if d.get("report"):
        L.append(f"report  {d['report']}")
    if d.get("map_error"):
        L.append(f"\n!! map coefficients could not be read: {d['map_error']}")
    s = d.get("report_summary") or {}
    if s:
        L += ["", f"entry {s.get('pdb_id','')}  resolution {s.get('resolution')}  "
                  f"R-free {s.get('r_free')}  clashscore {s.get('clashscore')}"]
    m = d.get("report_matches_model")
    if m:
        # Each key is printed with its status, so that an UNCHECKED key is
        # visible to a caller who sees only this text. A disagreement does
        # not reach this point: it raises.
        L += ["", f"report describes this model: {m['status']}"]
        a, c, n = m["atom_count"], m["component_types"], m["resnames"]
        L.append(f"  residue names      {n['status']}: {n['agrees']} of "
                 f"{n['flagged_positions']} flagged position(s) compared, "
                 f"{n['disagrees']} disagree")
        if a["status"] == "UNCHECKED":
            L.append(f"  atom count         UNCHECKED: {a['reason']}")
        else:
            L.append(f"  atom count         {a['status']}: "
                     f"{a['report_atoms_over_compared_groups']} atom(s) over "
                     f"{a['groups_compared']} of {a['groups_in_report']} "
                     f"residue group(s) in the report; "
                     f"{a['groups_in_report'] - a['groups_with_an_atom_count']}"
                     f" group(s) carry no atom count")
        if c["status"] == "UNCHECKED":
            L.append(f"  component types    UNCHECKED: {c['reason']}")
        else:
            L.append(f"  component types    {c['status']}: "
                     f"{c['report_component_types']} type(s) in the report, "
                     f"{c['model_component_types']} in the model")
    L += ["", f"residues assessed        {d['residues_assessed']}",
          f"scope                    {d['residue_scope']}",
          f"model mean B             {d['model_mean_b']}", ""]
    for k, v in sorted(d["verdict_counts"].items(), key=lambda kv: -kv[1]):
        L.append(f"  {k:28} {v}")
    if d.get("report_was_read"):
        L += ["", BAR,
              f"DO NOT FIX GEOMETRICALLY: {d['do_not_fix_geometrically']}",
              BAR,
              "These are residues the report flags, on atoms the data does "
              "not place.",
              "Changing geometry to clear the flag strains the model to "
              "satisfy a report.", ""]
    else:
        L += ["", BAR,
              f"ATOMS THE DATA DOES NOT PLACE: "
              f"{d['do_not_fix_geometrically']} residue(s)",
              BAR,
              "NO VALIDATION REPORT WAS READ, so nothing here is flagged by "
              "one. This is",
              "a count over EVERY residue in the model, not over the ones a "
              "report raises.",
              "Supply --report to restrict it to what a report actually "
              "raises, which is",
              "the question this count is usually read as answering.", ""]

    show = [r for r in d["residues"]
            if verbose or r["density_verdict"] in
            ("backbone_not_in_density", "sidechain_absent", "partially_ordered")]
    for r in show[:80]:
        L += ["", f"  {r['chain']}/{r['resname']}{r['seqid']}  "
                  f"[{r['density_verdict']}]"
                  + (f"  report: {', '.join(r['report_flags'])}"
                     if r["report_flags"] else "")]
        if r.get("mainchain_min_sigma") is not None:
            L.append(f"      main {r['mainchain_min_sigma']} sigma"
                     f"   side {r['sidechain_min_sigma']} sigma"
                     f"   B {r['mean_b']}"
                     + (f"   worst mFo-DFc {r['worst_fofc_sigma']}"
                        if r.get("worst_fofc_sigma") is not None else ""))
        L.append("      -> " + r["recommendation"])
        for n in r.get("notes", []):
            L.append(f"      NOTE: {n}")
    if len(show) > 80:
        L.append(f"\n  ... {len(show)-80} more")

    L += ["", BAR, "SCOPE", BAR] + [d["scope"]]
    L += ["", "inputs verified unmodified" if d["inputs_intact"]
          else "WARNING: an input changed during the run", BAR]
    return "\n".join(L)
