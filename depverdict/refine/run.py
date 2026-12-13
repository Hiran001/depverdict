# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The composition layer for the refinement-side tools.

`waters.triage` decides, `contacts` and `diagnose.valreport` supply evidence,
and `waters.prune` builds the pruned copy. This module decides nothing itself.
It assembles the evidence a verdict needs and asserts the properties the
pieces cannot assert on their own:

* The evidence used is reported. A water verdict from contacts alone is a
  different claim from one that also used the density, so the result names
  its sources and states whether density was applied. `waters.triage` takes
  the density as a callable, and `contacts.as_report_residues` records the
  sampled values in each row, so `_lookup_from_rows` builds the callable
  from the rows.

* Pruning is diffed, and a non-water loss raises. The pruned copy is compared
  against the input on the ligand inventory and on the polymer residue count,
  and the number of waters removed must equal the number condemned.

* Inputs are never written to. The output directory is refused if it sits
  under an input, and the inputs are verified byte-identical afterwards.
"""
from __future__ import annotations

import pathlib

from ..safety import ReadOnlyGuard, safe_destination
from . import contacts, waters
from ..triage.run import _as_resnum


class WaterPruneError(RuntimeError):
    """The pruned copy does not differ from the input in only the way asked."""


def _polymer_residue_count(st) -> int:
    return sum(1 for ch in st[0] for r in ch
               if not waters._is_water(r.name))


def _lookup_from_rows(rows: list[dict]):
    """A `maps_lookup` over density already sampled into the rows.

    Returns None when no row carries a sampled value, so that triage applies
    no density criterion rather than applying one to nothing. A row whose
    sampling failed raises from the lookup, which triage records as
    `density_not_available` and does not read as density that said nothing.
    """
    have = {(r["chain"], r["resnum"]): r for r in rows
            if "_map_2fofc" in r or "_map_error" in r}
    if not have:
        return None

    def lookup(chain, resnum):
        r = have.get((chain, resnum))
        if r is None:
            return None, None
        if "_map_error" in r:
            raise RuntimeError(r["_map_error"])
        return r.get("_map_2fofc"), r.get("_map_fofc")

    return lookup


def _prune_in_place(model_path, verdicts, remove_review: bool,
                    target, also_remove=()) -> dict:
    """Delete the condemned waters from the model's own mmCIF document.

    `also_remove` is the `(chain, seqid)` pairs `waters.prune` removes by
    explicit instruction, the ions a caller named. Their rows are
    deleted from the same document, so the file written and the
    structure the counts were taken from hold the same residues.

    Returns a record saying whether the source document was preserved, which
    categories it carried, and how many rows were removed. When the input is
    not mmCIF there is no document to preserve, the caller rebuilds, and the
    record states that.

    A removed water's `_atom_site_anisotrop` record goes with it, so no
    record is left naming an atom that is not there; the written file is
    refused if one is. Where that removes the last record, the
    `_atom_site_anisotrop` category goes too, and the record says so.
    """
    import gemmi
    from ..ligand.edit import AtomSiteEditor, EditError
    doomed = [v for v in verdicts
              if v["verdict"] == "REMOVE"
              or (remove_review and v["verdict"] == "REVIEW")]
    out = {"preserved_source_document": False,
           "waters_condemned": len(doomed)}
    try:
        doc = gemmi.cif.read(str(model_path))
        block = doc.sole_block()
        ed = AtomSiteEditor(block)
    except Exception as exc:                                # noqa: BLE001
        out["why"] = (f"the input carries no editable mmCIF atom loop "
                      f"({type(exc).__name__}), so the output is rebuilt "
                      f"from the model and carries only what the structure "
                      f"object holds")
        return out

    before_cats = sorted({t.split(".", 1)[0].lstrip("_")
                          for item in block for t in _tags_of(item)})
    orphans_before = set(ed.anisotrop_orphans())
    rows = []
    for v in doomed:
        got = ed.select(str(v["chain"]), v["resnum"])
        rows += [r for r in got
                 if (ed.value(r, "label_comp_id")
                     or ed.value(r, "auth_comp_id")).upper()
                 in ("HOH", "DOD", "WAT")]
    named_rows = 0
    for chain, seqid in (also_remove or ()):
        got = ed.select(str(chain), int(seqid))
        named_rows += len(got)
        rows += list(got)
    out["named_residue_rows"] = named_rows
    try:
        removed_rows = ed.delete(sorted(set(rows))) if rows else 0
    except EditError as exc:
        out["why"] = f"the row edit refused: {exc}"
        return out
    new_orphans = sorted(set(ed.anisotrop_orphans()) - orphans_before)
    if new_orphans:
        raise WaterPruneError(
            f"{len(new_orphans)} anisotropic record(s) would name an atom "
            f"the prune removed (ids {new_orphans[:3]}), and the next atom "
            f"given that id would be read with its tensor. Nothing was "
            f"written.")
    doc.write_file(str(target))

    after_cats = sorted({t.split(".", 1)[0].lstrip("_")
                         for item in gemmi.cif.read(str(target)).sole_block()
                         for t in _tags_of(item)})
    lost = sorted(set(before_cats) - set(after_cats))
    # The anisotropic category is the one loss that follows from the edit
    # itself: when every record in it named a removed water, it has no
    # rows left and is not written.
    emptied = bool(ed.anisotrop_rows_removed) and not ed.anisotrop_ids()
    if emptied:
        lost = [c for c in lost if c != "atom_site_anisotrop"]
    out.update({"preserved_source_document": True,
                "atom_rows_removed": removed_rows,
                "anisotropic_rows_removed": ed.anisotrop_rows_removed,
                "anisotropic_category_emptied": emptied,
                "categories_in_input": len(before_cats),
                "categories_in_output": len(after_cats),
                "categories_lost": lost})
    if lost:
        raise WaterPruneError(
            f"pruning waters lost {len(lost)} mmCIF category(ies) from the "
            f"deposition file: {', '.join(lost)}. Nothing about the output "
            f"can be trusted as a deposition file.")
    return out


def _tags_of(item):
    """Every mmCIF tag an item carries, loop or pair."""
    if item.loop is not None:
        return list(item.loop.tags)
    pair = item.pair
    return [pair[0]] if pair else []


#: The removal rules of `review_waters`. `triage` deletes the waters the
#: triage calls REMOVE. `report_flagged` deletes every water carrying one
#: of `waters.REMOVAL_GROUNDS` and names each with its position under
#: `removed_waters`, so that the caller can judge the vacated sites on the
#: map recomputed without them: the decision loop keeps such a deletion
#: only where every vacated site is empty (`driver.vacated_water_sites`).
WATER_REMOVAL_RULES = ("triage", "report_flagged")


#: The largest displacement, in Angstrom, at which an atom counts as
#: unmoved between the model a report scored and the current model.
UNMOVED_A = 0.001


def report_rows_still_describe(report: str, scored_model: str, st,
                               soi: dict) -> dict:
    """The report-flagged additives of `report` (which scored
    `scored_model`) that still describe the current structure `st`: the
    additive's atoms, and the atoms of every residue named by a contact
    the report records for it, are all present in `st` within `UNMOVED_A`
    of where they were in `scored_model`, and no atom has been added to
    those residues. Returns `refine.additives.candidates`' record over
    those rows, with `not_carried` listing each flagged additive left out
    and why, and `carried_from` naming the report and the scored model.
    Raises where the report does not describe `scored_model`.
    """
    import gemmi
    from . import additives as _additives_mod
    from ..diagnose.valreport import ValidationReport
    from ..diagnose.run import bind_report_to_model
    st0 = gemmi.read_structure(str(scored_model))
    st0.setup_entities()
    vr = ValidationReport(str(report))
    flagged = {vr.key_of(r): r
               for r in vr.flagged() if r.get("resnum") is not None}
    bind_report_to_model(st0, vr, flagged)
    _full = vr.rows()
    _node = _full.get("rows") if isinstance(_full, dict) else None
    rows = (_node["value"] if isinstance(_node, dict)
            and _node.get("status") == "MEASURED" else vr.residues())

    def atoms(structure):
        out = {}
        for ch in structure[0]:
            for r in ch:
                key = (ch.name, r.seqid.num)
                for a in r:
                    alt = a.altloc if a.altloc not in ("\0", " ") else ""
                    out.setdefault(key, {})[(a.name, alt)] = a.pos
        return out

    before, now = atoms(st0), atoms(st)

    def unmoved(key) -> str | None:
        a, b = before.get(key), now.get(key)
        if a is None:
            return "not in the scored model"
        if b is None:
            return "no longer in the model"
        if set(a) != set(b):
            return "its atoms differ from the scored model's"
        far = max((a[k].dist(b[k]) for k in a), default=0.0)
        return (None if far <= UNMOVED_A else
                f"an atom has moved by {far:.3f} A since the report")

    by_cid: dict = {}
    for r in rows or []:
        for cid in r.get("clash_ids") or []:
            by_cid.setdefault(cid, []).append(r)
    rec = _additives_mod.candidates(rows, soi)
    keep, not_carried = [], []
    for c in rec["candidates"]:
        row = next((r for r in rows if str(r.get("chain")) == str(c["chain"])
                    and r.get("resnum") == c["resnum"]), {})
        partners = {(str(p.get("chain")), p.get("resnum"))
                    for cid in row.get("clash_ids") or []
                    for p in by_cid.get(cid, []) if p is not row}
        why = unmoved((str(c["chain"]), int(c["resnum"])))
        if why is None:
            for pk in sorted(partners, key=str):
                if pk[1] is None:
                    continue
                w = unmoved((pk[0], int(pk[1])))
                if w is not None:
                    why = f"its contact partner {pk[0]}/{pk[1]}: {w}"
                    break
        if why is None:
            keep.append(c)
        else:
            not_carried.append({**c, "why": why})
    rec["candidates"] = keep
    rec["not_carried"] = not_carried
    rec["carried_from"] = {
        "report": str(report), "scored_model": str(scored_model),
        "rule": (f"the report scored an earlier model; a flagged additive "
                 f"is a candidate only where it and the residues its "
                 f"flagged contacts name are unmoved (every atom within "
                 f"{UNMOVED_A} A, none added or lost)")}
    return rec


def review_waters(model: str, maps: str = "", validation_report: str = "",
                  out_dir: str = "", remove_review: bool = False,
                  guard: ReadOnlyGuard | None = None,
                  ions_to_remove=(), remove_waters: bool = True,
                  removal_rule: str = "triage",
                  keep_residues=(), remove_additives: bool = False,
                  report_scored_model: str = "") -> dict:
    """Triage every ordered water, and optionally write a pruned copy.

    Evidence comes from whichever of three sources are available, and the
    result says which were used:

      * the model's own geometry, always, through a symmetry-aware neighbour
        search for clashes;
      * `maps`, when given: 2mFo-DFc and mFo-DFc sampled at each water;
      * `validation_report`, when given: the wwPDB report's own per-residue
        RSRZ, RSCC, EDIAm and clash figures.

    With `out_dir`, a copy of the model with the REMOVE waters deleted is
    written there. `remove_review` additionally deletes the REVIEW waters and
    is off by default, because a REVIEW verdict means the evidence did not
    decide.

    `ions_to_remove` names monatomic ions, as `(chain, seqid)` pairs, that
    the caller has already decided may go, and they are deleted from the
    copy as well. Only a one-atom residue whose element is not C, N, O, S,
    H or D is exempt from the ligand-preservation check, so a named
    residue that is not such an ion is refused and nothing is written.
    `remove_waters=False` keeps every water: the triage is reported and
    the copy differs from the input by the named ions alone.

    `removal_rule` is one of `WATER_REMOVAL_RULES`. Under
    `report_flagged` the waters deleted are those carrying a report-flagged
    removal ground (`waters.REMOVAL_GROUNDS`), whatever their triage
    verdict, and `remove_review` must be off. `keep_residues` names
    residues, as `chain/resnum`, that are never deleted by this call; the
    decision loop passes those whose vacated site an earlier cycle found
    occupied. Under either rule every deleted water is listed under
    `removed_waters` with its atoms' positions in the input.

    `remove_additives`, under `report_flagged` and with a validation
    report, also deletes the crystallization additives the report flags
    (`refine.additives.candidates`, with its subject-of-investigation
    veto), each listed under `removed_additives` with its atoms'
    positions. No other non-water residue is deleted by it.

    `report_scored_model` is the model `validation_report` scored, given
    where `model` has changed since. The report then describes atoms some
    of which have moved, so the waters are triaged as without a report,
    and the report's rows are used for one thing only: an additive it
    flags is a candidate where its own atoms and the atoms of every
    residue its flagged contacts name are where they were in the scored
    model (`report_rows_still_describe`). Any other flagged additive is
    listed under `not_carried`, with the reason, and is not a candidate.
    The vacated-site judgement that decides a removal reads the map and is
    unchanged by this.
    """
    import gemmi

    if removal_rule not in WATER_REMOVAL_RULES:
        raise ValueError(
            f"removal_rule {removal_rule!r} is not one of "
            f"{WATER_REMOVAL_RULES}")
    if removal_rule == "report_flagged" and remove_review:
        raise ValueError(
            "remove_review deletes REVIEW verdicts, which the "
            "report_flagged rule does not read; the two are not combined")
    _keep = {str(k) for k in (keep_residues or ())}

    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    st = gemmi.read_structure(str(mp))
    st.setup_entities()

    sources = ["model geometry"]
    maps_obj = None
    if maps:
        from ..diagnose.density import Maps
        maps_obj = Maps(str(guard.register(maps)))
        maps_obj.assert_matches_model(st)
        sources.append("map coefficients")

    rows, rows_from, binding, _all_rows = None, "", None, []
    # A report about an earlier model reaches only the additive arm, and
    # only for residues that have not moved (`report_scored_model`).
    _carried_report = validation_report if report_scored_model else ""
    if report_scored_model:
        validation_report = ""
    if validation_report:
        from ..diagnose.valreport import ValidationReport
        from ..diagnose.run import bind_report_to_model
        vr = ValidationReport(str(guard.register(validation_report)))
        # The report has to describe this model. The rows below are joined
        # to the model by chain and residue number, so a report from another
        # model would attach its RSCC and its clash to whatever water
        # carries that number, and that water could be removed on evidence
        # about a different structure. The comparison the diagnosis path
        # makes is required here, and it raises, because this path writes.
        flagged = {vr.key_of(r): r
                   for r in vr.flagged() if r.get("resnum") is not None}
        binding = bind_report_to_model(st, vr, flagged)
        # The report's full rows, the form `refine.waters.triage` takes,
        # with every attribute the report declares.
        _full = vr.rows()
        _node = _full.get("rows") if isinstance(_full, dict) else None
        if isinstance(_node, dict) and _node.get("status") == "MEASURED":
            rows = [r for r in _node["value"]
                    if r.get("is_water")
                    or waters._is_water(r.get("resname", ""))]
        else:
            rows = [r for r in vr.residues()
                    if waters._is_water(r.get("resname", ""))]
        rows_from = "wwPDB validation report"
        sources.append(rows_from)
        # Every row of the report, polymer included, for the additive
        # candidates: a clash partner is identified by the contact id the
        # report records under both partners.
        _all_rows = (_node["value"] if isinstance(_node, dict)
                     and _node.get("status") == "MEASURED" else
                     vr.residues())
        if maps_obj is not None:
            # The report carries no map values, so sample them here and key
            # them the way the local path does.
            local = {(r["chain"], r["resnum"]): r
                     for r in contacts.as_report_residues(st, maps=maps_obj)}
            for r in rows:
                src = local.get((r.get("chain"), r.get("resnum")))
                if src:
                    for k in ("_map_2fofc", "_map_fofc", "_map_error"):
                        if k in src:
                            r[k] = src[k]
                    r.setdefault("n_clashes", src["n_clashes"])
                    r.setdefault("worst_clash", src["worst_clash"])
    else:
        rows = contacts.as_report_residues(st, maps=maps_obj)
        rows_from = "the model itself"

    from ..diagnose.density import model_mean_b
    verdicts = waters.triage(rows, model_mean_b=model_mean_b(st),
                             maps_lookup=_lookup_from_rows(rows))
    out = {
        "model": str(mp),
        "n_waters_in_model": sum(1 for ch in st[0] for r in ch
                                 if waters._is_water(r.name)),
        "evidence_used": sources,
        "per_water_records_from": rows_from,
        # The comparison that bound the report to this model, carried in the
        # result so that a reader can see which keys were available and
        # which could not be compared.
        "report_matches_model": binding,
        "density_applied": _lookup_from_rows(rows) is not None,
        "verdicts": verdicts,
        "summary": waters.summarise(verdicts),
        "what_this_is_not": (
            "A verdict is not a decision. REVIEW means the evidence did not "
            "decide and a person has to look at the partner, because removing "
            "a water always clears a clash whether or not the water was the "
            "atom in the wrong place. Waters carry no SEQRES, so a deleted "
            "water leaves no record that it was ever modelled."),
    }
    # What the evidence supplied can decide. REMOVE needs either negative
    # difference density, where the map indicates that no atom belongs at
    # the site, or a serious clash together with the report's own
    # real-space metrics. Sitting below 1 sigma in 2mFo-DFc is not counted
    # as weak density for this purpose: it is common at a real water and is
    # not decisive. With maps and no validation report, a water can
    # therefore reach REMOVE only through negative difference density.
    has_report = bool(validation_report)
    out["remove_reachable_from"] = (
        ["negative difference density",
         "a serious clash together with the report's real-space metrics"]
        if has_report else ["negative difference density"])
    if not has_report:
        out["coverage"] = (
            "No validation report was supplied, so the only route to a REMOVE "
            "verdict here is negative difference density. A water that "
            "clashes badly and sits in weak positive density reaches REVIEW "
            "and not REMOVE, because the real-space metrics that would settle "
            "it come from the report.")

    if not out["density_applied"]:
        out["density_note"] = (
            "No density was applied, so no verdict here rests on the map. "
            "Supply maps= to use it." if not maps else
            "Maps were supplied and no water could be sampled from them. "
            "That is a failure, not an absence of evidence; see the rows.")

    if out_dir:
        od = guard.assert_outside_inputs(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        # Ions the caller has already decided may go.
        #
        # `ions_to_remove` is `(chain, seqid)` pairs settled by
        # `orchestrate.phases.ion_is_removable`, which needs the
        # depositor's list and the difference density. This function
        # does not judge them: a declared structural ion is never
        # removable whatever the map says, and that rule is kept outside
        # the water routine.
        # `remove_waters=False` passes no verdict to the prune, so the
        # waters are triaged and reported and none is deleted.
        if not remove_waters:
            _acting = []
        elif removal_rule == "report_flagged":
            _acting = [
                {**v, "verdict": (
                    "REMOVE" if v.get("removal_grounds")
                    and f"{v.get('chain')}/{v.get('resnum')}" not in _keep
                    else "KEEP")} for v in verdicts]
        else:
            _acting = [v if f"{v.get('chain')}/{v.get('resnum')}"
                       not in _keep else {**v, "verdict": "KEEP"}
                       for v in verdicts]
        # Each water this call deletes, with its atoms' positions in the
        # input, so the vacated sites can be judged on a map computed
        # without them.
        _going = {(str(v.get("chain")), v.get("resnum")): v
                  for v in _acting if v["verdict"] == "REMOVE"
                  or (remove_review and v["verdict"] == "REVIEW")}
        _removed_waters = [
            {"where": f"{ch.name}/{res.seqid.num}",
             "chain": ch.name, "resnum": res.seqid.num,
             "positions": [[round(a.pos.x, 3), round(a.pos.y, 3),
                            round(a.pos.z, 3)] for a in res],
             "grounds": list(_going[(ch.name, res.seqid.num)].get(
                 "removal_grounds") or []),
             "triage_verdict": next(
                 (w["verdict"] for w in verdicts
                  if (str(w.get("chain")), w.get("resnum"))
                  == (ch.name, res.seqid.num)), None)}
            for ch in st[0] for res in ch
            if waters._is_water(res.name)
            and (ch.name, res.seqid.num) in _going]
        _pairs = [(str(c), int(n)) for c, n in (ions_to_remove or ())]
        # THE REPORT-FLAGGED ADDITIVES, under the report-flagged rule with
        # a report and with the file's subject-of-investigation veto.
        _additives = None
        _add_pairs: list = []
        if remove_additives and removal_rule == "report_flagged":
            from . import additives as _additives_mod
            if _carried_report:
                from .tls_restart import _coordinate_block
                _soi = _additives_mod.subject_of_investigation(
                    _coordinate_block(gemmi.cif.read(str(mp))))
                _additives = report_rows_still_describe(
                    str(guard.register(_carried_report)),
                    str(guard.register(report_scored_model)), st, _soi)
                _additives["subject_of_investigation"] = _soi
                _additives["kept_by_the_caller"] = [
                    c["where"] for c in _additives["candidates"]
                    if c["where"] in _keep]
                _add_pairs = [(str(c["chain"]), int(c["resnum"]))
                              for c in _additives["candidates"]
                              if c["where"] not in _keep]
            elif not validation_report:
                _additives = {"candidates": [], "vetoed": [],
                              "why_none": "no validation report was "
                                          "supplied, so no additive is "
                                          "flagged"}
            else:
                from .tls_restart import _coordinate_block
                _soi = _additives_mod.subject_of_investigation(
                    _coordinate_block(gemmi.cif.read(str(mp))))
                _additives = _additives_mod.candidates(_all_rows, _soi)
                _additives["subject_of_investigation"] = _soi
                _additives["kept_by_the_caller"] = [
                    c["where"] for c in _additives["candidates"]
                    if c["where"] in _keep]
                _add_pairs = [(str(c["chain"]), int(c["resnum"]))
                              for c in _additives["candidates"]
                              if c["where"] not in _keep]
        # The density each named ion sits in, on the map this call
        # sampled, so the record of a removal carries the measurement
        # at the site.
        _named_ions = []
        for c, n in _pairs:
            _hit = next((res for ch in st[0] if ch.name == c for res in ch
                         if res.seqid.num == n), None)
            _row = {"where": f"{c}/{n}",
                    "comp": _hit.name if _hit is not None else None}
            if _hit is not None and maps_obj is not None and len(_hit):
                _b, _d = maps_obj.at(_hit[0].pos)
                _row["map_2fofc_sigma"] = round(_b, 2)
                _row["map_fofc_sigma"] = (round(_d, 2) if _d is not None
                                          else None)
            _named_ions.append(_row)
        _removed_additives = [
            {"where": f"{ch.name}/{res.seqid.num}", "chain": ch.name,
             "resnum": res.seqid.num, "comp": res.name,
             "positions": [[round(a.pos.x, 3), round(a.pos.y, 3),
                            round(a.pos.z, 3)] for a in res],
             "grounds": next((c["grounds"] for c in
                              (_additives or {}).get("candidates") or []
                              if c["where"] == f"{ch.name}/{res.seqid.num}"),
                             [])}
            for ch in st[0] for res in ch
            if (ch.name, res.seqid.num) in set(_add_pairs)]
        pruned, removed, removed_ions = waters.prune(
            st, _acting, remove_review=remove_review,
            also_remove=_pairs + _add_pairs)
        # The explicit removals are the ions and the additives; the ions
        # are counted below as before.
        removed_ions -= len(_removed_additives)
        expect = sum(1 for v in _acting if v["verdict"] == "REMOVE"
                     or (remove_review and v["verdict"] == "REVIEW"))
        if removed != expect:
            raise WaterPruneError(
                f"{expect} water(s) were condemned and {removed} were "
                f"removed. Nothing is written.")
        # The ions are counted separately, because the two have
        # different authorities: a water goes on this module's own
        # verdict and an ion goes on the depositor's statement or on
        # the difference map. Separate counts let the record say which
        # authority removed what.
        if removed_ions != len(set(_pairs)):
            raise WaterPruneError(
                f"{len(set(_pairs))} ion(s) were named "
                f"for removal and {removed_ions} were removed. "
                f"Nothing is written.")

        from ..ligand import inventory as inv
        from ..orchestrate import phases as _phases
        # The named ions are the intended change, so they are set aside
        # from both inventories, and only where each is a monatomic ion.
        # Every other ligand is compared as before.
        before, _ions_out = _phases.set_aside_named_ions(
            inv.inventory(st), _pairs)
        after, _ = _phases.set_aside_named_ions(inv.inventory(pruned),
                                                _pairs)
        # The removed additives are the intended change too, set aside by
        # their own key and component, so any other loss is still a loss.
        _add_keys = {(str(a["chain"]), int(a["resnum"]), a["comp"])
                     for a in _removed_additives}
        before = [i for i in before
                  if (str(i.chain), int(i.seqid), str(i.code)) not in
                  _add_keys]
        if len(_removed_additives) != len(set(_add_pairs)):
            raise WaterPruneError(
                f"{len(set(_add_pairs))} additive(s) were named for removal "
                f"and {len(_removed_additives)} were found. Nothing is "
                f"written.")
        if len(_ions_out) != len(set(_pairs)):
            raise WaterPruneError(
                f"{len(set(_pairs))} residue(s) were named in "
                f"ions_to_remove and {len(_ions_out)} of them are "
                f"monatomic ions; only an ion leaves by name here. "
                f"Nothing is written.")
        d = inv.diff(before, after)
        if d["preserved"] is not True:
            raise WaterPruneError(
                f"pruning waters changed the ligands, which it must never do: "
                f"{inv.summarise_diff(d)}. Nothing is written.")
        # The count is over every residue that is not a water, so the
        # named ions, established above to be exactly the monatomic ions
        # named, are taken off it before the comparison.
        pb, pa = _polymer_residue_count(st), _polymer_residue_count(pruned)
        if pb - removed_ions - len(_removed_additives) != pa:
            raise WaterPruneError(
                f"pruning waters changed the polymer: {pb} residues before, "
                f"{pa} after, of which {removed_ions} were ions named for "
                f"removal. Nothing is written.")

        name = pathlib.Path(model).stem + "_waters_pruned.cif"
        target = safe_destination(od, name, guard)
        # The annotation is carried through the prune. Rebuilding the file
        # from the gemmi structure writes what gemmi models and nothing
        # else, which omits categories such as the diffraction source, the
        # detector, the wavelength, the crystallisation conditions, the
        # expression system and the refinement statistics.
        #
        # The original document is therefore edited where there is one, by
        # deleting the condemned atom rows from its own `_atom_site` loop,
        # and every other category is carried untouched. A model that is
        # not mmCIF has no such document. That path rebuilds, and the
        # record says so.
        carried = _prune_in_place(mp, _acting, remove_review, target,
                                  also_remove=_pairs + _add_pairs)
        out["annotation"] = carried
        if not carried["preserved_source_document"]:
            pruned.setup_entities()
            pruned.make_mmcif_document().write_file(str(target))
        out["output"] = str(target)
        out["waters_removed"] = removed
        out["removal_rule"] = removal_rule
        out["removed_waters"] = _removed_waters
        out["removed_additives"] = _removed_additives
        out["additives"] = _additives
        out["kept_by_the_caller"] = sorted(_keep)
        # Recorded separately from the waters, for the reason given above.
        out["ions_removed"] = removed_ions
        out["ions_removed_on_whose_authority"] = (
            None if not removed_ions else
            "the caller, which must have settled each one through "
            "orchestrate.phases.ion_is_removable: a declared "
            "structural ion is never removable, and an undeclared one "
            "only where the difference map refutes it below -3 sigma")
        out["ions_named"] = _named_ions
        out["waters_removal"] = (
            "requested" if remove_waters else
            "not requested: the triage above is reported and no water "
            "was deleted, so the copy differs from the input by the "
            "named ions alone")
        out["ligands_preserved"] = inv.summarise_diff(d)
        out["polymer_residues"] = pb

    out["inputs_unchanged"] = guard.verify_unchanged()
    return out


def text(r: dict) -> str:
    """Render a water review. Every figure is read from `r`."""
    s = r["summary"]
    L = [f"{r['n_waters_in_model']} water(s) in {r['model']}",
         f"evidence: {', '.join(r['evidence_used'])}",
         f"per-water records from: {r['per_water_records_from']}", ""]
    L.append(f"  KEEP   {s['keep']:5d}")
    L.append(f"  REVIEW {s['review']:5d}   the evidence did not decide")
    L.append(f"  REMOVE {s['remove']:5d}   {s['pct_removed']}% of waters")
    if r.get("density_note"):
        L.append("")
        L.append(r["density_note"])
    L.append("")
    L.append("REMOVE is reachable here from: "
             + "; ".join(r["remove_reachable_from"]))
    if r.get("coverage"):
        L.append(r["coverage"])
    flagged = [v for v in r["verdicts"] if v["verdict"] != "KEEP"]
    if flagged:
        L.append("")
        L.append(f"{len(flagged)} water(s) not KEEP:")
        for v in flagged[:40]:
            ev = ", ".join(f"{k}={v['evidence'][k]}" for k in
                           ("rscc", "ediam", "map_2fofc_sigma",
                            "map_fofc_sigma", "b_iso")
                           if k in v["evidence"])
            cl = v["evidence"].get("clash")
            if cl:
                ev = (f"clashes={cl['n']} worst={cl['worst_overlap_A']} A"
                      + (f", {ev}" if ev else ""))
            # The two report readers differ on the type of a residue
            # number: the XML reader gives a float. The number is formatted
            # as text through the coercion the triage path uses, so `213.0`
            # prints as `213`.
            L.append(f"  {v['verdict']:6s} "
                     f"{v['chain']}/{_as_resnum(v['resnum']):<6s} {ev}")
        if len(flagged) > 40:
            L.append(f"  ... and {len(flagged) - 40} more")
    if r.get("output"):
        L.append("")
        L.append(f"wrote {r['output']}")
        L.append(f"  waters removed   : {r['waters_removed']}")
        L.append(f"  ligands          : {r['ligands_preserved']}")
        L.append(f"  polymer residues : {r['polymer_residues']} unchanged")
    L.append("")
    L.append(f"inputs unmodified: {r['inputs_unchanged']['intact']}")
    L.append("")
    L.append("WHAT THIS IS NOT: " + r["what_this_is_not"])
    return "\n".join(L)
