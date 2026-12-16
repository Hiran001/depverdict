# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The questions a run leaves for the depositor, presented as choices.

The loop decides what it can measure and leaves the rest. What it leaves
is put to the depositor through `depverdict.advise.present`: the question,
the evidence that raised it, at least two options with what each costs,
and whose decision it is. Nine are raised here:

  * which modelled ions are structural, where no list was given, so no
    ion was declared and each was reviewed against its own difference
    density in the solvent phase;
  * whether metal-like density the water placement refused is an ion,
    since density does not separate sodium, magnesium and a water;
  * whether ordered waters belong at the unmodelled peaks of the run's
    final map that satisfy a water picker's bars, which the decision
    loop does not fill itself (`water_sites_question`);
  * what is wrong at a report-flagged water or crystallization additive
    the loop removed and put back because density remained at its vacated
    site (`occupied_water_sites_question`);
  * what to do with side-chain planes the loop could not correct;
  * which is right where a ligand's modelled hand differs from its
    dictionary at a stereocentre (`ligand.stereo`), or from the code the
    user named for it where one was named;
  * which is right where a standard residue's CA still reads the D hand
    in the run's final model (`geometry.ca_hand`), whether the loop's
    correction was rolled back, refused or never proposed;
  * whether a hand correction the loop kept is right where its corrected
    atoms read lower on the refined omit map than the atoms it replaced,
    where the corrected model carries more contacts in MolProbity's own
    list than its paired twin, or where it carries more clash contacts at
    the atoms it moved than its twin (`kept_correction_density_questions`);
  * whether to supply what R-free needs, where the R-free of the run's
    input or of the model every cycle is compared with was not measured
    for a cause whose remedy the depositor holds, naming any component
    REFMAC stopped on for want of a restraint dictionary or for not
    matching its library's description of the code.

ON NOTHING: a run that leaves none of these raises no question. An empty
list says none of these is open, not that nothing is.
"""
from __future__ import annotations

import json
import pathlib

from ..advise import present as P
from . import phases as _phases


def modelled_ions(model: str) -> list:
    """`chain/seqid NAME` of every monatomic ion residue.

    The definition is the phase gate's, `phases._is_monatomic_ion`: one
    atom whose element is not C, N, O, S, H or D. The question therefore
    names the ions the density review covers.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    out = []
    for ch in st[0]:
        for r in ch:
            if _phases._is_monatomic_ion(r):
                out.append(f"{ch.name}/{r.seqid.num} {r.name}")
    return out


def ions_removed_by_the_review(rows: list) -> list:
    """`CHAIN/SEQID` of each ion a kept cycle removed by name.

    Read from each row's `ligands_preserved.ions.removed_as_decided`,
    which the driver records from the two models' inventories, on rows
    whose cycle was kept.
    """
    out = []
    for r in rows or []:
        if r.get("kept") is not True:
            continue
        ions = ((r.get("ligands_preserved") or {}).get("ions") or {})
        out += [str(w) for w in ions.get("removed_as_decided") or ()]
    return out


def ion_question(model: str, structural_ions, rows=None) -> dict | None:
    """Raised where ions are modelled, or were removed by the density
    review, and no list of structural ions was given (`structural_ions`
    is None).

    With no list no ion is declared, so the loop reviewed each one in
    the solvent phase against its own difference density and removed
    those the map refutes. The question says so, names what the review
    removed, and asks which ions the depositor holds to be structural,
    because a declared ion is never removed.
    """
    if structural_ions is not None:
        return None
    ions = modelled_ions(model)
    removed = ions_removed_by_the_review(rows)
    if not ions and not removed:
        return None
    bar = _phases.ION_REFUTED_SIGMA
    return P.choice(
        "Which of the modelled ions are part of the structure?",
        whose="the depositor",
        why_asked=[
            f"{len(ions)} ion(s) are modelled at the end of the run"
            + (f" ({', '.join(ions[:12])}"
               f"{' and more' if len(ions) > 12 else ''})" if ions else "")
            + f" and no list of structural ions was given, so none was "
            f"declared. Each ion was reviewed in the solvent phase "
            f"against its own difference density and removed only where "
            f"mFo-DFc at its position fell below {bar} sigma"
            + (f". The review removed {len(removed)}: "
               f"{', '.join(removed[:12])}" if removed else
               ". The review removed none")],
        facts=[P.fact("ions modelled at the end of the run", len(ions),
                      by="depverdict.orchestrate.phases, one-atom residues "
                         "whose element is not C, N, O, S, H or D"),
               P.fact("ions the density review removed", len(removed),
                      by="the run's decision log, kept cycles that "
                         "removed an ion by name"),
               P.fact("the mFo-DFc below which an undeclared ion is "
                      "removed", bar, unit="sigma", cited=True,
                      by="depverdict.orchestrate.phases.ION_REFUTED_SIGMA")],
        options=[
            P.option("declare",
                     "Name the structural ions with --structural-ions "
                     "CHAIN/SEQID,... (or none). A declared ion is never "
                     "removed by the loop, whatever its density. Every "
                     "ion the list does not name is reviewed in the "
                     "solvent phase against its own difference density "
                     "and removed only where the map refutes it",
                     costs=[P.cost(
                         "declared ions the loop removes", 0,
                         by="depverdict.orchestrate.phases.ion_is_removable, "
                            "which refuses a declared ion whatever the "
                            "density",
                         direction="none is removed, so a declared ion "
                                   "the density refutes stays in the "
                                   "model until it is corrected by "
                                   "hand")]),
            P.option("leave_undeclared",
                     "Supply no list, the default. Every ion is reviewed "
                     "in the solvent phase against its own difference "
                     "density and removed only where the map refutes it",
                     costs=[P.cost(
                         "ions the density review removed in this run",
                         len(removed),
                         by="the run's decision log",
                         direction="each was refuted by its own "
                                   "difference density. A structural "
                                   "ion modelled at a higher occupancy "
                                   "than the site holds, or as the "
                                   "wrong element, can read as refuted "
                                   "and is removed")]),
        ],
        recommendation="declare",
        because=("the coordinates and the density do not separate a "
                 "structural metal from a buffer ion: a structural zinc "
                 "modelled at full occupancy in a partly occupied site "
                 "reads as refuted. Which ions belong to the protein is "
                 "known to the depositor, and a declared ion is never "
                 "removed"),
        not_measured_but_bears_on_it=[{
            "label": "whether an ion is structural",
            "reason": ("no measurement here separates a coordinating "
                       "metal from one carried in from the "
                       "crystallisation conditions. The density review "
                       "decides only whether an atom belongs at the "
                       "site")}],
        default_if_unanswered="leave_undeclared")


def _placement_records(rows: list) -> list:
    out = []
    for r in rows or []:
        if (r.get("decision") or {}).get("operation_id") != \
                "refine.place_waters":
            continue
        rec = (r.get("operation") or {}).get("record")
        try:
            out.append(json.loads(pathlib.Path(str(rec)).read_text()))
        except (OSError, ValueError, TypeError):
            continue
    return out


def ion_density_question(rows: list,
                         sites_assessment: dict | None = None
                         ) -> dict | None:
    """Raised where the water placement refused density with a metal-like
    coordination shell, or where the classification of the run's final
    map (`water_sites`, `sites_assessment`) found such density and no
    placement ran to report it."""
    n, sites = 0, []
    for rec in _placement_records(rows):
        res = rec.get("result") if isinstance(rec.get("result"), dict) \
            else rec
        n += int((res.get("counts_by_class") or {}).get("ion_suspect") or 0)
        sites += list(res.get("ion_suspect_sites") or [])
    if n <= 0 and (sites_assessment or {}).get("assessed"):
        n = int(sites_assessment.get("ion_suspect") or 0)
        sites = list(sites_assessment.get("ion_suspect_sites") or [])
    if n <= 0:
        return None
    where = [s.get("nearest_modelled") or s.get("position") for s in sites]
    return P.choice(
        "Is the metal-like density at these sites an ion?",
        whose="the depositor",
        why_asked=[
            f"{n} unmodelled positive difference lobe(s) have a "
            f"coordination shell like a metal's and were not filled with "
            f"water" + (f": near {', '.join(str(w) for w in where[:8])}"
                        if where else "")],
        facts=[P.fact("metal-like lobes", n,
                      by="depverdict.refine.place_waters classification")],
        options=[
            P.option("model_ion",
                     "Model an ion at the site, of a species the depositor "
                     "names from the crystallisation conditions",
                     costs=[P.cost("species established by the density",
                                   None, reason=(
                                       "density does not separate species "
                                       "that differ by one or two "
                                       "electrons"))]),
            P.option("leave",
                     "Leave the density unmodelled and say so in the "
                     "remarks",
                     costs=[P.cost("unmodelled lobes left", n,
                                   by="depverdict.refine.place_waters",
                                   direction="each stays as positive "
                                             "difference density")]),
        ],
        default_if_unanswered="leave")


#: What a water site named for the depositor is and is not.
WATER_SITES_MEAN = (
    "unmodelled positive mFo-DFc lobes of the run's final map that satisfy "
    "the bars a published water picker applies (peak height, 2mFo-DFc, a "
    "polar partner within hydrogen-bonding distance, no atom closer than "
    "the floor, no metal-like shell), classified by "
    "depverdict.refine.place_waters.assess, which writes nothing. A site "
    "is a candidate, not an observed water: its position is a grid point "
    "of the map and nothing was refined")


def water_sites(model: str, maps: str | None) -> dict:
    """The final model's unmodelled lobes, classified and not filled.

    `place_waters.assess` on `model` and its map coefficients `maps`,
    which writes nothing. Returns `assessed: False` with `why_not` where
    there is no map, or where the classification refused (a map not
    computed from this model, data beyond the water picker's resolution
    limit, or any other refusal); that is not a count of zero.
    """
    out = {"what_this_is": WATER_SITES_MEAN, "model": str(model),
           "map": str(maps) if maps else None}
    if not maps:
        return {**out, "assessed": False,
                "why_not": "no map coefficients reached the end of the "
                           "run, so no lobe was classified"}
    try:
        from ..refine import place_waters as _pw
        a = _pw.assess(str(model), str(maps))
    except Exception as exc:                                  # noqa: BLE001
        return {**out, "assessed": False,
                "why_not": f"{type(exc).__name__}: {str(exc)[:300]}"}
    cls = a.get("counts_by_class") or {}
    keep = ("position", "peak_sigma", "map_2fofc_sigma", "nearest_modelled")
    return {**out, "assessed": True,
            "lobes_classified": a.get("lobes_classified"),
            "counts_by_class": cls,
            "water_candidate": int(cls.get(_pw.CLASS_WATER_CANDIDATE) or 0),
            "ion_suspect": int(cls.get(_pw.CLASS_ION_SUSPECT) or 0),
            "water_candidate_sites": [
                {k: c.get(k) for k in keep}
                for c in (a.get("candidates") or [])],
            "ion_suspect_sites": [
                {k: c.get(k) for k in keep}
                for c in (a.get("classified") or [])
                if c.get("class") == _pw.CLASS_ION_SUSPECT]}


def water_sites_question(sites_assessment: dict | None) -> dict | None:
    """Raised where the run's final map has unmodelled lobes that satisfy
    a water picker's bars. The decision loop does not add waters
    (`policy._s15`), so these are the depositor's to add or leave."""
    a = sites_assessment or {}
    n = int(a.get("water_candidate") or 0) if a.get("assessed") else 0
    if n <= 0:
        return None
    where = [(s.get("nearest_modelled") or {}) for s in
             a.get("water_candidate_sites") or []]
    near = [f"{w.get('chain')}/{w.get('resnum')} {w.get('atom')}"
            for w in where if w.get("chain") is not None]
    return P.choice(
        "Do ordered waters belong at these unmodelled peaks?",
        whose="the depositor",
        why_asked=[
            f"{n} unmodelled positive difference lobe(s) in the run's final "
            f"map satisfy a water picker's bars, and the decision loop "
            f"does not add waters itself"
            + (f": near {', '.join(near[:8])}" if near else "")],
        facts=[P.fact("candidate water sites", n,
                      by="depverdict.refine.place_waters.assess")],
        options=[
            P.option("add_in_refinement",
                     "Add waters at the sites in the depositor's own "
                     "refinement, where each water's position, B and "
                     "occupancy are refined, and keep those the refined "
                     "map supports",
                     costs=[P.cost("position, B and occupancy of each "
                                   "water", None, reason=(
                                       "a site is a grid point of this "
                                       "map and nothing here refines it, "
                                       "so each is the refinement's to "
                                       "settle"))]),
            P.option("leave",
                     "Leave the peaks unmodelled",
                     costs=[P.cost("unmodelled lobes left", n,
                                   by="depverdict.refine.place_waters",
                                   direction="each stays as positive "
                                             "difference density")]),
        ],
        default_if_unanswered="leave")


def occupied_water_sites_question(rows: list) -> dict | None:
    """Raised where the loop removed report-flagged waters or
    crystallization additives and put them back because the map
    recomputed without them still showed density at their sites
    (`driver.vacated_water_sites`)."""
    seen, why = [], {}
    for r in rows or []:
        vs = (r or {}).get("vacated_sites")
        if not isinstance(vs, dict):
            continue
        for a in vs.get("assessed") or []:
            if a.get("state") == "occupied" and a.get("where") not in seen:
                seen.append(a.get("where"))
                why[a.get("where")] = a.get("grounds") or []
    if not seen:
        return None
    return P.choice(
        "What is wrong at these report-flagged waters or additives?",
        whose="the depositor",
        why_asked=[
            f"{len(seen)} water(s) or additive(s) carry a report flag (a "
            f"clash, poor real-space correlation, or negative difference "
            f"density) and still show density at their site once removed, "
            f"so the loop kept them: {', '.join(seen[:8])}"
            + (" ..." if len(seen) > 8 else "")],
        facts=[P.fact("flagged residues with density at their site",
                      len(seen),
                      by="depverdict.orchestrate.driver.vacated_water_sites")],
        options=[
            P.option("check_partner",
                     "Check the clash partner: the density at the site "
                     "says something is there, so the partner may be the "
                     "atom out of place",
                     costs=[P.cost("residues removed by this package", 0,
                                   by="depverdict.orchestrate.driver."
                                      "vacated_water_sites",
                                   direction="none: each stays modelled "
                                             "until its partner is "
                                             "checked")]),
            P.option("partial_or_other",
                     "Model the site as a partially occupied or alternate "
                     "residue, or as another species",
                     costs=[P.cost("species established by the density",
                                   None, reason=(
                                       "density at a single site does not "
                                       "separate a water from a light ion "
                                       "or an alternate"))]),
            P.option("leave",
                     "Leave the waters as modelled",
                     costs=[P.cost("flags left in the report", len(seen),
                                   by="depverdict.orchestrate.driver."
                                      "vacated_water_sites",
                                   direction="each flag stays in the next "
                                             "validation report")]),
        ],
        default_if_unanswered="leave")


def planarity_question(left: list) -> dict | None:
    """Raised where the loop tried a side-chain plane and did not keep the
    correction."""
    where = [x.get("where") for x in left or [] if x.get("where")]
    if not where:
        return None
    return P.choice(
        "What should be done with the side-chain planes the run could not "
        "correct?",
        whose="the depositor",
        why_asked=[f"the plane correction at {', '.join(where)} was tried "
                   f"and not kept"],
        facts=[P.fact("planes left", len(where),
                      by="the run's decision log")],
        options=[
            P.option("by_hand", "Correct them by hand, for example in Coot",
                     costs=[P.cost("planes corrected", None, reason=(
                         "a correction made by hand is not measured here"))]),
            P.option("leave", "Leave them as modelled and state it in the "
                              "remarks",
                     costs=[P.cost("planes flagged in the report",
                                   len(where), by="the run's decision log",
                                   direction="each stays flagged")]),
        ],
        default_if_unanswered="leave")


def summary_lines(questions) -> list:
    """The questions a run left, one line each, for a transport's prose.

    Each line is the question itself; the options, their costs and the
    evidence are in the readable log, which the same reply names. A
    question that could not be built is listed with its reason.

    ON NOTHING: an empty list says the run left none of these questions
    open. `None` says the run recorded no list, which is stated rather
    than read as no question.
    """
    if questions is None:
        return ["questions for the depositor: not recorded by this run"]
    if not questions:
        return ["no question for the depositor"]
    out = [f"questions for the depositor ({len(questions)}), each set out "
           f"in full in DECISION_LOG.md:"]
    for q in questions:
        ch = (q or {}).get("choice") or {}
        if ch.get("question"):
            out.append(f"  - {ch['question']}")
        elif (q or {}).get("error"):
            out.append(f"  - a question could not be built: {q['error']}")
        else:
            first = next((ln.lstrip("# ").strip()
                          for ln in str((q or {}).get("text") or "")
                          .splitlines() if ln.strip()), "")
            out.append(f"  - {first or 'a question with no text'}")
    return out


def _first_clause(reason: str) -> str:
    """A NOT MEASURED reason up to its pointer to a log, on one line.

    The tail of a program's log quoted in a reason carries timings and
    paths that are not figures this question rests on.
    """
    text = str(reason or "").split("\n")[0]
    for cut in (" See ", " Last lines"):
        if cut in text:
            text = text.split(cut)[0]
    return text.strip()[:300]


def r_free_question(unmeasured, rows=None) -> dict | None:
    """Raised where an R-free the run owed was not measured for a cause
    whose remedy is an input the depositor holds.

    `unmeasured` is the run record's `r_free_not_measured`
    (`driver.r_free_not_measured`). An entry is put to the depositor where
    its `put_to_the_depositor` is true (`state.R_FREE_CAUSES`): REFMAC
    named a component it has no restraint dictionary for, or one whose
    atoms do not match its library's description of the code, the
    refinement reported no R-free for want of a free-set flag, the model
    declares a covalent link whose modifications no dictionary states, or
    the reflection file does not state its test set. The
    question names each component as REFMAC's own log names it, with its
    remedy. An entry whose cause is not an input the depositor holds, a
    REFMAC that is absent or killed or a reflection file whose observation
    is ambiguous, is not put to them: its reason and remedy stay in the
    run record and the readable log, for whoever runs the package.

    ON NOTHING: None or an empty list raises no question, because no
    R-free owed went unmeasured or none was owed. A list whose entries are
    none of them the depositor's to supply raises none either.
    """
    entries = [u for u in (unmeasured or []) if isinstance(u, dict)
               and u.get("put_to_the_depositor")]
    if not entries:
        return None
    codes = list(dict.fromkeys(
        c for u in entries for c in (u.get("no_restraint_dictionary_for")
                                     or [])))
    mismatched = list(dict.fromkeys(
        c for u in entries
        for c in (u.get("library_description_does_not_match") or [])))
    free_set = any(u.get("cause") == "no_r_free_in_the_log"
                   for u in entries)
    links = list(dict.fromkeys(
        c for u in entries if u.get("cause") == "covalent_link_not_described"
        for c in (u.get("covalent_link_to") or ["a ligand"])))
    test_set = any(u.get("cause") == "test_set_not_identified"
                   for u in entries)
    said = list(dict.fromkeys(
        x for u in entries for x in (u.get("refmac_said") or [])))
    roles = {"compared_with": "the model every cycle is compared with",
             "run_input": "this run's input"}
    not_compared = sum(
        1 for r in rows or []
        if (r.get("verdict") or {}).get("against_input_not_compared"))
    why = []
    for u in entries:
        who = " and ".join(roles.get(x, x) for x in u.get("roles") or [])
        named = []
        if u.get("no_restraint_dictionary_for"):
            named.append(
                f"names {', '.join(u['no_restraint_dictionary_for'])} as "
                f"having no restraint dictionary")
        if u.get("library_description_does_not_match"):
            named.append(
                f"names "
                f"{', '.join(u['library_description_does_not_match'])} as "
                f"not matching its library's description of the code")
        why.append(
            f"R-free was not measured for {who}: "
            + (f"REFMAC stopped the zero-cycle refinement that "
               f"recalculates it and " + " and ".join(named)
               if named else _first_clause(u.get("reason"))))
    if said:
        why.append("REFMAC said: " + "; ".join(said[:6]))
    what, remedies, because = [], [], []
    if codes:
        what.append(f"no restraint dictionary defines {', '.join(codes)}")
        remedies.append(
            f"a restraint dictionary for {', '.join(codes)}, the one the "
            f"model was refined with or one generated from the compound's "
            f"chemistry (the server's `ligand_restraints` runs AceDRG from "
            f"a SMILES), given with --libin DICTIONARY "
            f"(restraint_dictionary on the server)")
        because.append("A restraint dictionary describes the compound, "
                       "which the depositor knows and nothing here can "
                       "choose.")
    if mismatched:
        what.append(f"the atoms modelled for {', '.join(mismatched)} do "
                    f"not match the monomer library's description of that "
                    f"code")
        remedies.append(
            f"atom names for {', '.join(mismatched)} that are the "
            f"library's (fix_ligands with rename_atoms derives them from "
            f"the CCD entry for the code), the correct code, or a "
            f"restraint dictionary for the component as modelled given "
            f"with --libin DICTIONARY (restraint_dictionary on the "
            f"server)")
        because.append("Which compound was modelled, and so its code and "
                       "atom names, is the depositor's to state.")
    if free_set:
        what.append("the refinement reported no R-free, which needs a "
                    "free-set flag in the reflection file")
        remedies.append("the reflection file carrying the free-set flag "
                        "the model was refined against")
        because.append("The free set is fixed when the data are first "
                       "refined, so only the depositor's own reflection "
                       "file carries it.")
    if links:
        what.append(f"the model declares a covalent link to "
                    f"{', '.join(links)} whose modifications no dictionary "
                    f"states")
        remedies.append(
            f"a restraint dictionary that defines the covalent link to "
            f"{', '.join(links)} with its modifications (`_chem_link` and "
            f"the atoms the bond removes), given with --libin DICTIONARY "
            f"(restraint_dictionary on the server)")
        because.append("Which atoms a covalent bond removes is the "
                       "chemistry of the compound, which the depositor "
                       "knows and nothing here can choose.")
    if test_set:
        what.append("the reflection file does not state which of its "
                    "reflections are the test set")
        remedies.append("a reflection file that states its test set: the "
                        "structure-factor file the archive returns, whose "
                        "`_refln.status` marks it 'f', or an MTZ whose flag "
                        "the refinement reads in its own convention")
        because.append("The test set is fixed when the data are first "
                       "refined, so only the depositor's files state it.")
    if codes and not mismatched and not free_set and not links \
            and not test_set:
        question = (f"No restraint dictionary defines {', '.join(codes)}, "
                    f"so R-free could not be measured: will you supply "
                    f"one?")
    else:
        question = ("R-free could not be measured because "
                    + "; and ".join(what)
                    + ": will you supply what it needs?")
    supply = "Supply " + "; and ".join(remedies) + ", and run again"
    return P.choice(
        question,
        whose="the depositor",
        why_asked=why,
        facts=[P.fact("components REFMAC names as having no restraint "
                      "dictionary", len(codes),
                      by="depverdict.refine.refmac.no_restraint_dictionary_"
                         "for, from REFMAC's own log"),
               P.fact("components REFMAC names as not matching its "
                      "library's description of their code",
                      len(mismatched),
                      by="depverdict.refine.refmac.library_description_"
                         "mismatch_for, from REFMAC's own log"),
               P.fact("cycles whose R-free comparison with the input was "
                      "NOT COMPARED", not_compared,
                      by="the run's decision log, each row's verdict "
                         "`against_input_not_compared`")],
        options=[
            P.option("supply", supply,
                     costs=[P.cost(
                         "R-free on the run repeated with it", None,
                         reason=("a run that has not been made is not "
                                 "measured here"))]),
            P.option("leave_unmeasured",
                     "Leave R-free unmeasured, as this run did. Every "
                     "comparison with the input is NOT COMPARED, which is "
                     "not a pass, and a cycle is kept only where its rule "
                     "allows R-free unmeasured",
                     costs=[P.cost(
                         "cycles whose R-free comparison with the input "
                         "was not made", not_compared,
                         by="the run's decision log",
                         direction="each comparison owed to the input "
                                   "was not made, and none of them is a "
                                   "pass")]),
        ],
        recommendation="supply",
        because=("R-free is the only measure here of the fit to the "
                 "reflections the refinement did not use, and without it "
                 "no cycle of this run or a later round is compared with "
                 "the input on the data. " + " ".join(because)),
        default_if_unanswered="leave_unmeasured")


def for_run(model: str, structural_ions, rows: list,
            planarity_left: list, ligand_identity: dict | None = None,
            r_free_not_measured: list | None = None,
            sites_assessment: dict | None = None) -> list:
    """Every question this run leaves, each as its choice and its text.

    `ligand_identity` maps `chain/seqid` to a code the user named, and
    reaches the hand question (`stereochemistry_questions`).
    `r_free_not_measured` is the run record's list of the same name, and
    reaches `r_free_question`. `sites_assessment` is `water_sites` of the
    run's final model and map, and reaches the water-site and ion-density
    questions.
    """
    out = []
    for build in (lambda: ion_question(model, structural_ions, rows),
                  lambda: ion_density_question(rows, sites_assessment),
                  lambda: water_sites_question(sites_assessment),
                  lambda: occupied_water_sites_question(rows),
                  lambda: planarity_question(planarity_left),
                  lambda: stereochemistry_questions(
                      model, named=ligand_identity, rows=rows),
                  lambda: ca_hand_questions(model, rows),
                  lambda: kept_correction_density_questions(rows),
                  lambda: r_free_question(r_free_not_measured, rows)):
        try:
            got = build()
        except Exception as exc:                              # noqa: BLE001
            out.append({"error": f"{type(exc).__name__}: {exc}"})
            continue
        for ch in (got if isinstance(got, list) else [got]):
            if ch is not None:
                out.append({"choice": ch, "text": P.render(ch)})
    return out


#: Who rebuilds a centre the depositor confirms is at the wrong hand. The
#: decision loop proposes `ligand.rebuild_hand` for a component whose
#: identity is settled, and keeps it on the criteria version 10 rule; a
#: question left after the run is one the loop did not settle.
REBUILT_BY = ("each is rebuilt from the component's definition: by the "
              "decision loop's ligand.rebuild_hand where it proposes and "
              "keeps that, otherwise by hand")

#: The same, where the loop tried the rebuild at that site and did not
#: keep it: what remains is a rebuild by hand.
REBUILT_BY_HAND_AFTER = ("each is rebuilt from the component's definition "
                         "by hand: the decision loop's ligand.rebuild_hand "
                         "was tried at this site and not kept, for the "
                         "reasons given")


def _tried_at(rows, operation_id: str, where: str) -> list:
    """The cycles of `rows` that ran `operation_id` at `where`."""
    return [r for r in rows or []
            if (r.get("decision") or {}).get("operation_id") == operation_id
            and str((r.get("decision") or {}).get("where")) == str(where)
            and "outcome" in r and "would_have_been_iteration" not in r]


def _finite(v) -> bool:
    import math
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _local_contact_evidence(lc, tag: str) -> tuple:
    """`(why, facts, gaps)` for one cycle's `local_contacts` record (the
    clash contacts at the atoms the correction moved, criteria version
    10): where counted, the count on the corrected model and on its paired
    twin as two facts, and every member on both with its overlap where
    either carries one; where the record exists and was not counted, one
    gap with the judge's reason.

    ON NOTHING: no record (an earlier criteria version) returns three
    empty lists.
    """
    why, facts, gaps = [], [], []
    if isinstance(lc, dict) and lc.get("counted"):
        for side, label in (("corrected", "corrected model"),
                            ("twin", "paired twin")):
            facts.append(P.fact(
                f"clash contacts at the atoms the correction moved, "
                f"{label}, {tag}", lc[side]["n"],
                by="MolProbity's own contact list, the judge's copy",
                means=str(lc.get("what_this_is") or "")))
        if lc["corrected"]["pairs"] or lc["twin"]["pairs"]:
            why.append(
                f"{tag}: {lc['corrected']['n']} clash contact(s) at the "
                f"atoms the correction moved on the corrected model "
                f"against {lc['twin']['n']} on its paired twin (the "
                f"rule allows at most {lc.get('bar')} more), in "
                f"MolProbity's own list (atoms, overlap in A). On the "
                f"corrected model: "
                + ("; ".join(f"{' - '.join(p['atoms'])} "
                             f"{p['overlap_A']}"
                             for p in lc["corrected"]["pairs"])
                   or "none")
                + ". On the twin: "
                + ("; ".join(f"{' - '.join(p['atoms'])} "
                             f"{p['overlap_A']}"
                             for p in lc["twin"]["pairs"])
                   or "none"))
    elif isinstance(lc, dict):
        gaps.append({
            "label": f"clash contacts at the atoms the correction "
                     f"moved, {tag}",
            "reason": str(lc.get("why_not")
                          or "the judge did not count them")})
    return why, facts, gaps


def attempt_evidence(tried: list) -> tuple:
    """`(why, facts, gaps)` for the hand-correction cycles `tried`: per
    cycle, its outcome with the judge's failing criteria and reason, any
    AT_THE_BAR label, the contacts the corrected model carries in
    MolProbity's own list and its paired twin does not (`paired_twin.
    contacts`, from `driver.contact_difference`), and the refined omit
    reading at each corrected atom's original and corrected position
    (`density_reported`). Where the judge counted the clash contacts at
    the atoms the correction moved (`local_contacts`, criteria version
    10), every such pair on the corrected model and on its twin is listed
    with its overlap, so a cycle rolled back on that count names the
    clashing atom pairs.

    ON NOTHING: a reading that was not made, a value that is not a finite
    number, and a contact list that was not recorded or not counted are
    each named under `gaps`, never read as agreeing or as none added.
    """
    why, facts, gaps = [], [], []
    for r in tried:
        it = r.get("iteration")
        tag = f"cycle {it}" if it is not None else "a cycle"
        reason = r.get("why") or "; ".join(
            (r.get("verdict") or {}).get("reasons") or [])
        failed = (r.get("verdict") or {}).get("failed_criteria") or []
        why.append(
            f"{tag} ({r.get('outcome')}): "
            + (f"criteria not met: {', '.join(map(str, failed))}. "
               if failed else "")
            + (str(reason) if reason else "the judge gave no reason"))
        if r.get("at_the_bar"):
            why.append(f"{tag} was decided AT_THE_BAR on "
                       f"{', '.join(map(str, r['at_the_bar']))}, so it may "
                       f"not repeat on identical input")
        tw = r.get("paired_twin")
        if isinstance(tw, dict):
            ct = tw.get("contacts") or {}
            if ct.get("listed"):
                added = ct.get("added_against_twin") or []
                facts.append(P.fact(
                    f"contacts added against the paired twin, {tag}",
                    len(added),
                    by="MolProbity's own contact list, the judge's copy",
                    means="pairs on the corrected model and not on the "
                          "twin, the same refinement without the "
                          "correction"))
                facts.append(P.fact(
                    f"contacts gone against the paired twin, {tag}",
                    len(ct.get("gone_against_twin") or []),
                    by="MolProbity's own contact list, the judge's copy"))
                if added:
                    why.append(
                        f"{tag} added {len(added)} contact(s) against its "
                        f"paired twin, in MolProbity's own list (atoms, "
                        f"overlap in A): " + "; ".join(
                            f"{' - '.join(map(str, c.get('atoms') or []))} "
                            f"{c.get('overlap_A')}" for c in added))
            else:
                gaps.append({
                    "label": f"contacts added against the paired twin, "
                             f"{tag}",
                    "reason": str(ct.get("why_not") or tw.get("why_not")
                                  or "the cycle recorded no contact list")})
        _w, _f, _g = _local_contact_evidence(r.get("local_contacts"), tag)
        why += _w
        facts += _f
        gaps += _g
        dr = r.get("density_reported") or {}
        per = dr.get("per_atom") or {}
        if dr.get("ran") and per:
            unread = []
            for atom in sorted(per):
                for pos in ("original", "corrected"):
                    v = (per[atom] or {}).get(pos)
                    if not _finite(v):
                        unread.append(f"{atom} {pos}")
                        continue
                    facts.append(P.fact(
                        f"refined omit density at {atom}, {pos} "
                        f"position, {tag} (sigma)", v,
                        by="depverdict.refine.local.refined_omit_reading",
                        means=str(dr.get("definition") or "")))
            if unread:
                gaps.append({
                    "label": f"refined omit density, {tag}, at "
                             f"{', '.join(unread)}",
                    "reason": "the reading is absent or not a finite "
                              "number, so it is not reported as a value"})
        else:
            gaps.append({
                "label": f"refined omit density at the corrected "
                         f"atoms, {tag}",
                "reason": (dr.get("why_not")
                           or "the cycle reported no refined omit "
                              "reading, and the density bears on "
                              "whether the site is placed right")})
    return why, facts, gaps


def stereochemistry_questions(model: str, named: dict | None = None,
                              rows=None) -> list:
    """One question per component whose modelled hand differs from its
    dictionary at a stereocentre (`ligand.stereo.assess`).

    `named` maps `chain/seqid` to a CCD code the user states a component
    is. Such a component is compared with the named code, and asked
    about where the model is not that code as built
    (`named_identity_question`), not about the code the file carries.

    `rows` are the run's cycles. Where the loop tried `ligand.rebuild_hand`
    at the component and the final model still carries the modelled hand,
    the question names each attempt as the C-alpha question does
    (`attempt_evidence`): the cycle, its outcome and why, the contacts it
    added against its paired twin and the refined omit reading per atom;
    the rebuild left is then by hand (`REBUILT_BY_HAND_AFTER`).
    """
    import gemmi
    from ..ligand import stereo as _stereo
    st = gemmi.read_structure(str(model))
    named = {str(k).strip(): str(v).strip().upper()
             for k, v in (named or {}).items() if str(v).strip()}
    out = []
    for ch in st[0]:
        for r in ch:
            if r.is_water() or len([a for a in r if a.element.name != "H"]) < 4:
                continue
            info = gemmi.find_tabulated_residue(r.name)
            if info and (info.is_amino_acid() or info.is_nucleic_acid()):
                continue
            _named = named.get(f"{ch.name}/{r.seqid.num}")
            _tried = _tried_at(rows, "ligand.rebuild_hand",
                               f"{ch.name}/{r.seqid.num}")
            if _named:
                got = named_identity_question(_stereo.assess(
                    str(model), ch.name, r.seqid.num, r.name,
                    supplied=_named), tried=_tried)
                if got is not None:
                    out.append(got)
                continue
            h = _stereo.assess(str(model), ch.name, r.seqid.num, r.name)
            if not h.get("assessed") or not h.get("differ_at"):
                continue
            iso = h.get("stereoisomers_in_the_dictionary") or []
            exact = h.get("modelled_stereoisomer_in_the_dictionary") or []
            nearest = iso[0] if iso else None
            _why, _facts, _gaps = attempt_evidence(_tried)
            out.append(P.choice(
                f"The modelled hand of {h['where']} {h['code']} differs from "
                f"its dictionary at {', '.join(h['differ_at'])}: which is "
                f"right?",
                whose="the depositor",
                why_asked=[h.get("reading") or
                           f"the coordinates and the dictionary disagree at "
                           f"{', '.join(h['differ_at'])}"]
                + _attempt_summary(_tried) + _why,
                facts=[P.fact("centres that differ", len(h["differ_at"]),
                              by="depverdict.ligand.stereo, from the "
                                 "coordinates on the dictionary's graph")]
                + _facts,
                not_measured_but_bears_on_it=_gaps,
                options=[
                    P.option("rebuild",
                             f"The compound is {h['code']}: rebuild the "
                             f"model with the dictionary's hand at those "
                             f"centres",
                             costs=[P.cost(
                                 "centres to rebuild", len(h["differ_at"]),
                                 by="depverdict.ligand.stereo",
                                 direction=(REBUILT_BY_HAND_AFTER if _tried
                                            else REBUILT_BY))]),
                    P.option("recode",
                             (f"The compound is the modelled stereoisomer: "
                              f"change the code to {', '.join(exact)}"
                              if exact else
                              "The compound is the modelled stereoisomer, "
                              "which the dictionary does not hold: define "
                              "a new component"
                              + (f" (the nearest held is {nearest['code']}, "
                                 f"differing at "
                                 f"{', '.join(nearest['differs_from_the_model_at'])})"
                                 if nearest else "")),
                             costs=[P.cost(
                                 "new component definitions owed",
                                 0 if exact else 1,
                                 by="depverdict.ligand.stereo",
                                 direction="a new definition is reviewed "
                                           "by the archive")]),
                ],
                default_if_unanswered="rebuild"))
    return out


def ca_hand_questions(model: str, rows=None) -> list:
    """One question per standard residue whose CA reads the D hand in
    `model`, the run's final model (`geometry.ca_hand.measure`).

    Raised from the final state, so a residue the loop corrected and kept
    raises none, and one whose correction was rolled back or refused, or
    never proposed, raises one; the cycles that tried the residue
    (`protein.fix_ca_hand` rows of `rows`) are named in the question with
    their outcomes, the judge's reason for each outcome, and the refined
    omit reading the cycle reported at each corrected atom's original and
    corrected position (`density_reported`). A cycle that reported no
    such reading is named under `not_measured_but_bears_on_it`. A residue
    declared D is not measured, so it raises none.

    ON NOTHING: a model whose every measured CA reads the declared hand
    raises none. A model the library cannot measure raises
    `library.LibraryUnavailable`, which `for_run` records as an error
    rather than as no question.
    """
    from ..geometry import ca_hand as _ca
    got = _ca.measure(str(model))
    out = []
    for site in got.get("rows") or []:
        where, code = site["where"], site["resname"]
        tried = [r for r in rows or []
                 if (r.get("decision") or {}).get("operation_id")
                 == "protein.fix_ca_hand"
                 and str((r.get("decision") or {}).get("where")) == where]
        outcomes = [str(r.get("outcome")) for r in tried]
        why = [f"the CA of {where} {code} reads the D hand in the final "
               f"model (signed volume {site['volume_A3']:+.3f} A^3 over "
               f"{', '.join(site.get('over') or [])}), and {code} "
               f"declares L"]
        from .driver import ACCEPTED as _kept
        kept = _kept in outcomes
        why.append(
            f"the decision loop tried protein.fix_ca_hand there "
            f"{len(tried)} time(s), with outcome(s) "
            f"{', '.join(outcomes)}"
            + (", and the final model no longer carries the kept "
               "correction" if kept else ", and kept none")
            if tried else
            "the decision loop did not correct it in this run")
        facts = [P.fact("signed chiral volume at CA (A^3)",
                        site["volume_A3"],
                        by="depverdict.geometry.ca_hand.measure, over the "
                           "monomer library's chiral row")]
        _why, _facts, gaps = attempt_evidence(tried)
        why.extend(_why)
        facts.extend(_facts)
        out.append(P.choice(
            f"The CA of {where} {code} reads the D hand: which is right?",
            whose="the depositor",
            why_asked=why,
            facts=facts,
            not_measured_but_bears_on_it=gaps,
            options=[
                P.option("rebuild",
                         f"The residue is L-{code}, as its code declares: "
                         f"rebuild it with the L hand by hand, for example "
                         f"in Coot. A wrong hand at CA can be the mark of "
                         f"a misplaced main chain, which the loop does not "
                         f"rebuild",
                         costs=[P.cost("residues to rebuild", 1,
                                       by="depverdict.geometry.ca_hand",
                                       direction="a correction made by hand "
                                                 "is not measured here")]),
                P.option("recode",
                         f"The residue is the D amino acid: change its code "
                         f"to the dictionary's D form of {code}",
                         costs=[P.cost("residue codes changed", 1,
                                       by="the depositor's statement",
                                       direction="the sequence the archive "
                                                 "is told changes at this "
                                                 "residue")]),
            ],
            default_if_unanswered="rebuild"))
    return out


#: The hand corrections whose kept cycles are read for contrary density,
#: with the words a question names each by.
HAND_CORRECTIONS = {"protein.fix_ca_hand": "C-alpha hand correction",
                    "ligand.rebuild_hand": "ligand hand rebuild"}


def kept_correction_density_questions(rows=None) -> list:
    """One question per hand correction the loop KEPT
    (`HAND_CORRECTIONS`, outcome `driver.ACCEPTED`) whose corrected atoms
    read lower on the refined omit map than the atoms it replaced, whose
    corrected model carries more contacts in MolProbity's own list than
    its paired twin, or which carries more clash contacts at the atoms it
    moved than its twin.

    Density: the mean of the cycle's per-atom readings at the corrected
    positions is below the mean at the original positions
    (`density_reported`, from `refine.local.refined_omit_reading`, over
    the atoms read at both positions as finite numbers). Contacts: the
    corrected model's list is longer than the twin's
    (`paired_twin.contacts.net_against_twin` above zero, from
    `driver.contact_difference`), and the added contacts are named.
    Contacts at the moved atoms: the judge's count on the corrected model
    exceeds the count on the twin (`local_contacts`, counted, with a
    `difference` above zero), which a correction kept at or under the
    rule's bar can do while the whole list does not grow. Wherever the
    question is raised and the judge counted them, the two counts are
    facts and every member on both models is listed with its overlap
    (`_local_contact_evidence`, as for a correction that was not kept).

    The correction stays: the declared chemistry decides what is kept
    (criteria version 10), and the density and the contacts are reported
    to the depositor, who weighs them. So every per-atom reading is
    carried, with the number of atoms that read lower one by one, which
    the mean can hide, and every added contact with its overlap.

    A kept correction whose refined omit reading was not measured raises
    the question as well, with the reading named under
    `not_measured_but_bears_on_it`: the density was then not reported,
    which is not the same as it agreeing. So does one whose row carries a
    paired twin without a contact list. An atom whose reading is absent or
    not a finite number is named there too, and not read.

    ON NOTHING: rows with no kept hand correction raise none, and a kept
    correction whose corrected atoms read as high as or higher than the
    original ones on average, which added no net contact against its twin
    (or whose row carries no paired twin), and which carries no more clash
    contacts at the atoms it moved than its twin (or whose row carries no
    counted local contacts), raises none.
    """
    from .driver import ACCEPTED as _kept
    out = []
    for r in rows or []:
        op = (r.get("decision") or {}).get("operation_id")
        if op not in HAND_CORRECTIONS or r.get("outcome") != _kept:
            continue
        where = str((r.get("decision") or {}).get("where"))
        it = r.get("iteration")
        tag = f"cycle {it}" if it is not None else "a cycle"
        what = HAND_CORRECTIONS[op]
        dr = r.get("density_reported") or {}
        per = dr.get("per_atom") or {}
        pairs = {a: v for a, v in per.items()
                 if isinstance(v, dict)
                 and _finite(v.get("original"))
                 and _finite(v.get("corrected"))}
        unread = sorted(a for a in per if a not in pairs)
        tw = r.get("paired_twin")
        ct = (tw.get("contacts") or {}) if isinstance(tw, dict) else {}
        listed = bool(ct.get("listed"))
        added = list(ct.get("added_against_twin") or []) if listed else []
        net = int(ct.get("net_against_twin") or 0) if listed else 0
        _lc = r.get("local_contacts")
        local_added = (isinstance(_lc, dict) and bool(_lc.get("counted"))
                       and int(_lc.get("difference") or 0) > 0)
        contacts_raise = ((isinstance(tw, dict) and (not listed or net > 0))
                          or local_added)
        facts, gaps, why = [], [], []
        density_lower = False
        if dr.get("ran") and pairs:
            orig = sum(v["original"] for v in pairs.values()) / len(pairs)
            corr = sum(v["corrected"] for v in pairs.values()) / len(pairs)
            density_lower = corr < orig
        if dr.get("ran") and pairs and not density_lower \
                and not contacts_raise and not unread:
            continue
        if dr.get("ran") and pairs and density_lower:
            lower = sorted(a for a, v in pairs.items()
                           if v["corrected"] < v["original"])
            why.append(
                f"the {what} at {where} was kept in {tag} because the "
                f"model then agrees with its declared component, and its "
                f"corrected atoms read lower on the refined omit map than "
                f"the atoms it replaced: mean {round(corr, 3)} against "
                f"{round(orig, 3)} sigma over {len(pairs)} atom(s), "
                f"{len(lower)} of them lower one by one")
            facts.append(P.fact(
                "atoms reading lower at the corrected position",
                len(lower), by="depverdict.refine.local.refined_omit_reading",
                means=str(dr.get("definition") or "")))
            for atom in sorted(pairs):
                for pos in ("original", "corrected"):
                    facts.append(P.fact(
                        f"refined omit density at {atom}, {pos} position, "
                        f"{tag} (sigma)", pairs[atom][pos],
                        by="depverdict.refine.local.refined_omit_reading",
                        means=str(dr.get("definition") or "")))
        elif dr.get("ran") and pairs:
            why.append(
                f"the {what} at {where} was kept in {tag} because the "
                f"model then agrees with its declared component; its "
                f"corrected atoms read as high as or higher than the atoms "
                f"it replaced on the refined omit map: mean {round(corr, 3)} "
                f"against {round(orig, 3)} sigma over {len(pairs)} atom(s)")
            for atom in sorted(pairs):
                for pos in ("original", "corrected"):
                    facts.append(P.fact(
                        f"refined omit density at {atom}, {pos} position, "
                        f"{tag} (sigma)", pairs[atom][pos],
                        by="depverdict.refine.local.refined_omit_reading",
                        means=str(dr.get("definition") or "")))
        else:
            why.append(
                f"the {what} at {where} was kept in {tag} because the "
                f"model then agrees with its declared component, and the "
                f"density at its corrected atoms was not measured")
            gaps.append({
                "label": f"refined omit density at the corrected atoms, "
                         f"{tag}",
                "reason": (dr.get("why_not")
                           or "the cycle reported no refined omit reading")})
        if unread:
            gaps.append({
                "label": f"refined omit density, {tag}, at "
                         f"{', '.join(unread)}",
                "reason": "the reading is absent or not a finite number at "
                          "one or both positions, so it is not reported as "
                          "a value and does not enter the mean"})
        if isinstance(tw, dict) and listed:
            facts.append(P.fact(
                f"contacts added against the paired twin, {tag}",
                len(added),
                by="MolProbity's own contact list, the judge's copy",
                means="pairs on the corrected model and not on the twin, "
                      "the same refinement without the correction"))
            facts.append(P.fact(
                f"net change in contacts against the paired twin, {tag}",
                net, by="MolProbity's own contact list, the judge's copy"))
            if net > 0:
                why.append(
                    f"the corrected model carries {net} more contact(s) in "
                    f"MolProbity's own list than its paired twin, the same "
                    f"refinement without the correction; added (atoms, "
                    f"overlap in A): " + "; ".join(
                        f"{' - '.join(map(str, c.get('atoms') or []))} "
                        f"{c.get('overlap_A')}" for c in added))
        elif isinstance(tw, dict):
            gaps.append({
                "label": f"contacts added against the paired twin, {tag}",
                "reason": str(ct.get("why_not") or tw.get("why_not")
                              or "the cycle recorded no contact list")})
        _w, _f, _g = _local_contact_evidence(_lc, tag)
        why += _w
        facts += _f
        gaps += _g
        _reason = r.get("why")
        if _reason:
            why.append(f"{tag} ({r.get('outcome')}): {_reason}")
        _weak = (dr.get("ran") and pairs and density_lower)
        _unmeasured = not (dr.get("ran") and pairs)
        _clash = listed and net > 0
        title = (
            f"The {what} kept at {where} "
            + " and ".join(p for p in (
                "sits in weaker density than the model it replaced"
                if _weak else "",
                "sits in density not measured" if _unmeasured else "",
                "adds contacts its paired twin does not have"
                if _clash else "",
                "adds clash contacts at the atoms it moved"
                if local_added else "",
                "carries contacts not listed"
                if isinstance(tw, dict) and not listed else "",
                "carries readings not reported" if unread and not _unmeasured
                else "") if p)
            + ": is it right there?")
        out.append(P.choice(
            title,
            whose="the depositor",
            why_asked=why,
            facts=facts,
            not_measured_but_bears_on_it=gaps,
            options=[
                P.option("keep",
                         "The corrected model stands: the site is the "
                         "declared residue or component, and the density "
                         "or the contacts reported are weak or disordered "
                         "density, or contacts to settle by hand",
                         costs=[P.cost("sites left as corrected", 1,
                                       by="the depositor's statement",
                                       direction="the density reading and "
                                                 "the contacts are "
                                                 "reported, not acted "
                                                 "on")]),
                P.option("rebuild",
                         "The surroundings are misplaced: rebuild the site "
                         "and its neighbours by hand, for example in Coot, "
                         "keeping the declared hand",
                         costs=[P.cost("sites to rebuild", 1,
                                       by="the depositor's statement",
                                       direction="a rebuild made by hand is "
                                                 "not measured here")]),
            ],
            default_if_unanswered="keep"))
    return out


def _attempt_summary(tried: list) -> list:
    """One line naming the loop's rebuild attempts, or none."""
    if not tried:
        return []
    return [f"the decision loop tried ligand.rebuild_hand there "
            f"{len(tried)} time(s), with outcome(s) "
            f"{', '.join(str(r.get('outcome')) for r in tried)}, and the "
            f"final model carries the modelled hand"]


def named_identity_question(h: dict, tried=()) -> dict | None:
    """The hand question for a component the user named.

    `h` is `ligand.stereo.assess` with `supplied` set to the named code.
    A question is raised where the model's hand differs from the named
    code at a declared centre; None where it agrees, and None where the
    comparison could not be made, which the identification record
    states with its reason. `tried` are the run's `ligand.rebuild_hand`
    cycles at the component, named with their evidence
    (`attempt_evidence`).
    """
    if not h.get("assessed") or not h.get("differ_at"):
        return None
    named, code, centres = h["compared_with"], h["code"], h["differ_at"]
    tried = list(tried or [])
    _why, _facts, _gaps = attempt_evidence(tried)
    return P.choice(
        f"{h['where']} {code} was named as {named}, and its modelled hand "
        f"differs from {named} at {', '.join(centres)}: which is right?",
        whose="the depositor",
        why_asked=[
            f"the coordinates, read on {named}'s graph, differ from "
            f"{named}'s dictionary at {', '.join(centres)}, so the model "
            f"is not {named} as built"
            + ("" if tried else " and was not recoded to it")]
        + _attempt_summary(tried) + _why,
        facts=[P.fact("centres that differ from the named code",
                      len(centres),
                      by="depverdict.ligand.stereo, from the coordinates on "
                         "the named code's graph")] + _facts,
        not_measured_but_bears_on_it=_gaps,
        options=[
            P.option("rebuild",
                     f"The compound is {named}, as named: rebuild the "
                     f"model with {named}'s hand at those centres"
                     + (f" and change the code to {named}"
                        if named != code else ""),
                     costs=[P.cost("centres to rebuild", len(centres),
                                   by="depverdict.ligand.stereo",
                                   direction=(REBUILT_BY_HAND_AFTER if tried
                                              else REBUILT_BY))]),
            P.option("keep",
                     f"The compound is what was modelled, so {named} "
                     f"does not describe it and the code stays {code}",
                     costs=[P.cost("named identities withdrawn", 1,
                                   by="the depositor's statement",
                                   direction="the identity given to the "
                                             "run is not used")]),
        ],
        default_if_unanswered="rebuild")
