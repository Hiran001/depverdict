#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Offer the ligand-geometry remedy as a decision the depositor owns.

A report saying "11 bond length outliers" on a ligand has two possible
causes with opposite remedies, which a severity cannot distinguish:

  rebuild, because an atom is in the wrong place
  change the dictionary, because the targets disagree with the archive's
  reference and the atoms are where they were restrained to be

`depverdict.ligand.reference` measures which it is. This module presents
the answer to the depositor as a decision with its costs, because the
course of action remains theirs once the kind is known: refining against
a different dictionary is work, and depositing with an explanation is
legitimate and sometimes right.

Scope: nothing here refines, and the next report is not predicted. An
option is recommended when the measurement is unambiguous, with the
reasoning stated so that a depositor who knows more about the sample can
overrule it.
"""
from __future__ import annotations

from ..ligand import reference as _ref
from .present import choice, cost, fact, option


def geometry_remedy_choice(outliers: dict, own_dictionary, *,
                           candidate=None, candidate_name: str = "",
                           torsion_outliers: list | None = None,
                           component: str = "the ligand"):
    """A Choice over what to do about flagged ligand geometry, or None.

    `outliers` is `{"bond": [...], "angle": [...]}` as
    `ValidationReport.geometry_outliers` returns, filtered to the
    component in question by the caller. `own_dictionary` is the
    dictionary the model was refined against. `candidate` is optional: a
    second dictionary to compare, so that "a different dictionary might
    help" becomes a measured claim.

    Returns None when the report flagged no bond or angle for this
    component, since there is then nothing to decide. None is not a
    statement that the component is clean, and `advise_from_report` says
    so in its output.
    """
    bond_rows = list(outliers.get("bond") or ())
    angle_rows = list(outliers.get("angle") or ())
    if not bond_rows and not angle_rows:
        return None

    classified, facts, why = {}, [], []
    for kind, rows in (("bond", bond_rows), ("angle", angle_rows)):
        if not rows:
            continue
        classified[kind] = _ref.classify(rows, own_dictionary, kind=kind)
        c = classified[kind]
        why.append(f"the report flags {c['examined']} {kind}(s) on "
                   f"{component}, and {c['reading']}")
        facts.append(fact(f"flagged {kind}s", c["examined"],
                          "depverdict.ligand.reference.classify over the "
                          "report's own outlier rows",
                          means=f"how many {kind}s the archive called "
                                f"outliers on this component"))
        if c["classified"]:
            facts.append(fact(
                f"{kind}s satisfying the model's own dictionary",
                c["counts"][_ref.REFERENCE_DISAGREEMENT],
                "depverdict.ligand.reference.classify, comparing each "
                "against the target and esd in the dictionary supplied",
                means=("the model is where these were restrained to be, so "
                       "rebuilding them would move them away from their "
                       "own restraints")))
            # The reading quoted in the evidence above can state the worst
            # sigma, so it is recorded as a fact and the gate in `verify`
            # finds a source for it.
            worst = max(abs(r["z_vs_own_dictionary"]) for r in c["rows"]
                        if r["z_vs_own_dictionary"] is not None)
            facts.append(fact(
                f"worst {kind} deviation from the model's own target",
                round(worst, 2),
                "depverdict.ligand.reference.classify",
                unit="sigma",
                means=("how far the furthest flagged item sits from the "
                       "target it was refined against. Small means the "
                       "model obeyed its restraints")))

    # The bar is a convention and not an instrument's output, so it is
    # recorded as cited. It is the archive's own bar against its own
    # reference and is used unchanged.
    facts.append(fact("the bar for satisfying a target", _ref.OWN_BAR,
                      "the archive's own threshold for calling a geometry "
                      "outlier, applied here against the model's own "
                      "dictionary so the two halves are commensurable",
                      unit="sigma", cited=True,
                      means=("an item within this of its own target is "
                             "taken to satisfy the restraint it was "
                             "refined against")))

    verdicts = {k: v["verdict"] for k, v in classified.items()}
    any_model_problem = _ref.MODEL_PROBLEM in verdicts.values()
    all_reference = (bool(verdicts)
                     and all(v == _ref.REFERENCE_DISAGREEMENT
                             for v in verdicts.values()))

    # The candidate, if one was given, makes "try another dictionary" a
    # measured option. A category the candidate cannot be compared on is
    # declared as a gap and the other category is still compared: a
    # candidate that defines bonds and no angles yields the bond
    # comparison. A candidate for a different molecule cannot be compared
    # on anything, so the `CannotCompare` that `map_atoms` raises is passed
    # to the caller.
    cand, cand_unavailable = {}, {}
    if candidate is not None:
        for kind, rows in (("bond", bond_rows), ("angle", angle_rows)):
            if not rows:
                continue
            try:
                cand[kind] = _ref.compare_candidate(
                    rows, own_dictionary, candidate, kind=kind)
            except _ref.CannotCompare as e:
                if "isomorphism" in str(e) or "same molecule" in str(e):
                    raise
                cand_unavailable[kind] = str(e)

    gaps = [{"label": f"the candidate's {kind} targets",
              "reason": (f"{why_not}, so the {kind}s the report flagged "
                         f"could not be compared against it and the "
                         f"benefit of changing is unmeasured for that "
                         f"category"),
              "what_would_supply_it": (f"a candidate dictionary that "
                                       f"declares {kind}s")}
            for kind, why_not in sorted(cand_unavailable.items())]
    gaps += [{"label": "where a refined model would land",
             "reason": ("nothing here refines, so no option's effect on the "
                        "next validation report is measured. A target "
                        "closer to the archive's expected value moves a "
                        "refined model toward it by an amount the density, "
                        "the contacts and the occupancies decide"),
             "what_would_supply_it": ("a refinement against each dictionary "
                                      "and a fresh validation report")}]

    # Torsions are a separate category, and the archive's per-ligand
    # geometry column reads five. They are reported when supplied and
    # declared as a gap otherwise, because a copy can exceed the column's
    # bar on torsions alone with clean bonds and angles.
    if torsion_outliers:
        t = _ref.decompose_torsions(torsion_outliers)
        facts.append(fact("torsion outliers", t["outliers"],
                          "depverdict.ligand.reference.decompose_torsions",
                          means=t["reading"]))
        facts.append(fact("distinct rotations they describe", t["rotations"],
                          "depverdict.ligand.reference.decompose_torsions",
                          means=("a count of torsion outliers overstates how "
                                 "many things are wrong, because several "
                                 "atom quartets can describe one rotation")))
        why.append(f"and the report flags {t['outliers']} torsion(s) on "
                   f"{component}, which are {t['rotations']} rotation(s). "
                   f"No dictionary repairs a conformation, so those are not "
                   f"addressed by any option below")
    else:
        gaps.append({
            "label": "torsions, chiral centres and rings",
            "reason": ("the archive's per-ligand geometry column reads five "
                       "categories and no torsion outlier was passed in, so "
                       "three of the five are unexamined here. A copy can "
                       "exceed the column's bar on torsions alone with "
                       "clean bonds and angles"),
            "what_would_supply_it": ("the report's torsion outlier rows for "
                                     "this component")})

    options = []

    # 1. the dictionary
    dict_costs = []
    if cand:
        for kind, c in cand.items():
            if c["mean_deviation_candidate"] is None:
                continue
            dict_costs.append(cost(
                f"mean {kind} deviation from the archive's expected value, "
                f"{candidate_name or 'the candidate'}",
                c["mean_deviation_candidate"],
                by="depverdict.ligand.reference.compare_candidate",
                unit="Angstrom" if kind == "bond" else "degrees",
                direction=("lower is closer to the reference the archive "
                           "judges against")))
            dict_costs.append(cost(
                f"mean {kind} deviation, the dictionary supplied",
                c["mean_deviation_supplied"],
                by="depverdict.ligand.reference.compare_candidate",
                unit="Angstrom" if kind == "bond" else "degrees",
                direction=("lower is closer to the reference the archive "
                           "judges against; this is the one in force now")))
            dict_costs.append(cost(
                f"{kind}s where the candidate is closer", 
                c["closer_to_the_report"]["candidate"],
                by="depverdict.ligand.reference.compare_candidate",
                direction=("higher favours the candidate; the count it is "
                           "out of is the flagged items the candidate "
                           "defines")))
    else:
        dict_costs.append(cost(
            "how much closer another dictionary would be", None,
            reason=("no candidate dictionary was supplied, so the benefit "
                    "of changing is unmeasured. Changing on the strength of "
                    "an unmeasured benefit is how a deposition acquires a "
                    "second reference disagreement"),
            what_would_supply_it=("a second dictionary for this component, "
                                  "passed as the candidate")))
    dict_costs.append(cost(
        "refinement cycles", None,
        reason=("re-refining and resubmitting is work this package does not "
                "estimate"),
        what_would_supply_it="the depositor's own account of the time"))
    options.append(option(
        "new_dictionary",
        "Re-refine against a dictionary whose targets come from the same "
        "kind of source as the archive's reference",
        costs=dict_costs,
        what_it_asserts=("that the atoms were where they were restrained to "
                         "be and the restraints were the thing to change"),
        reviewer_may_say=("that the geometry changed between rounds, which "
                          "it did, and the dictionary the model was refined "
                          "against is the reason to give")))

    # 2. rebuild
    options.append(option(
        "rebuild",
        "Rebuild or re-refine the geometry at the flagged atoms",
        costs=[
            cost("flagged items the model does not satisfy its own "
                 "dictionary at, and that are not closer to the archive "
                 "than that target",
                 sum(v["counts"][_ref.MODEL_PROBLEM]
                     for v in classified.values()),
                 by="depverdict.ligand.reference.classify",
                 direction=("higher favours this option; at zero there is "
                            "nothing here for a rebuild to correct, and "
                            "moving an atom away from its own restraint is "
                            "how a round makes a report worse")),
            cost("items it would move that are already on their target",
                 sum(v["counts"][_ref.REFERENCE_DISAGREEMENT]
                     for v in classified.values()),
                 by="depverdict.ligand.reference.classify",
                 direction=("higher is worse for this option: these are "
                            "atoms a rebuild would pull off a target they "
                            "currently satisfy")),
            # The third category is a cost of this option and not a reason
            # for it. An item outside its own target and on the archive's
            # side of it has already moved the way the archive wants, and a
            # rebuild against the same dictionary pulls it back.
            cost("items it would pull BACK toward a target they are "
                 "already further from the archive than",
                 sum(v["counts"][_ref.MODEL_BETWEEN_REFERENCES]
                     for v in classified.values()),
                 by="depverdict.ligand.reference.classify",
                 direction=("higher is worse for this option: these sit "
                            "between their own target and the archive's "
                            "expected value, so the refinement already "
                            "moved them the way the archive wants")),
        ],
        what_it_asserts="that one or more atoms are in the wrong place",
        reviewer_may_say=("that the density supports the previous "
                          "conformation, which is answerable only with the "
                          "map")))

    # 3. deposit and explain
    options.append(option(
        "explain",
        "Deposit as it stands and state the reference disagreement in the "
        "deposition",
        costs=[
            cost("flagged items that remain flagged",
                 sum(v["examined"] for v in classified.values()),
                 by="depverdict.ligand.reference.classify",
                 direction=("higher is worse for this option; the report "
                            "will say the same thing next time")),
            cost("geometry changed", 0,
                 by="this option changes no coordinate and no restraint",
                 direction=("zero, which is the point: nothing is moved on "
                            "the strength of a reference disagreement")),
        ],
        what_it_asserts=("that the model is correct and the disagreement is "
                         "between two references, which the deposition "
                         "should record rather than resolve by moving "
                         "atoms"),
        reviewer_may_say=("that the outliers are still there, and the answer "
                          "is the measurement above: they satisfy the "
                          "restraints the model was refined against")))

    between = sum(v["counts"][_ref.MODEL_BETWEEN_REFERENCES]
                  for v in classified.values())
    if between:
        why.append(
            f"{between} flagged item(s) sit OUTSIDE the model's own target "
            f"and BETWEEN it and the archive's expected value, so the "
            f"refinement moved them the way the archive wants and a rebuild "
            f"against the same dictionary would pull them back")
        facts.append(fact("items between the two references", between,
                          "depverdict.ligand.reference.classify",
                          means=("outside their own target and on the "
                                 "archive's side of it, which a correct "
                                 "dictionary brings into line and a rebuild "
                                 "does not")))

    rec, because = "", ""
    if any_model_problem:
        rec = "rebuild"
        because = (f"at least one flagged item is more than "
                   f"{_ref.OWN_BAR} sigma from the model's own target AND "
                   f"not between that target and the archive's expected "
                   f"value, so the geometry does not satisfy the restraints "
                   f"it was refined against there, and no change of "
                   f"dictionary repairs that")
    elif all_reference and cand and not cand_unavailable and all(
            c["closer_to_the_report"]["candidate"]
            > c["closer_to_the_report"]["supplied"] for c in cand.values()):
        rec = "new_dictionary"
        because = ("every flagged item satisfies the model's own dictionary, "
                   "so no atom is in the wrong place, and the candidate is "
                   "closer to the archive's expected value on more items "
                   "than the dictionary in force. A rebuild would move "
                   "atoms that are already on their targets")
    elif all_reference and cand and cand_unavailable:
        rec = ""
        because = ""
        why.append(
            "a candidate dictionary was supplied and could be compared on "
            + ", ".join(sorted(cand))
            + " but not on " + ", ".join(sorted(cand_unavailable))
            + ", so no option is recommended: the benefit of changing is "
              "measured for part of what the report flagged and unmeasured "
              "for the rest")
    elif all_reference:
        rec = "explain"
        because = ("every flagged item satisfies the model's own "
                   "dictionary, so nothing is in the wrong place, and no "
                   "candidate dictionary was measured. Depositing with the "
                   "disagreement stated asserts only what has been "
                   "measured; changing dictionaries on an unmeasured "
                   "benefit does not")

    return choice(
        f"The archive flagged geometry on {component}. Is the model wrong, "
        f"or is its dictionary?",
        whose="the depositor",
        why_asked=why,
        facts=facts,
        options=options,
        recommendation=rec,
        because=because,
        default_if_unanswered=("nothing. No option is applied by this "
                               "package and the deposition stands as it is"),
        not_measured_but_bears_on_it=gaps)


def report_text(path):
    """A validation report's text, from a PDF or a text file, or None.

    A PDF is detected by its magic bytes rather than its extension,
    because a forwarded report is often renamed. A PDF is read with
    `pdftotext`, and None is returned when that program is absent.
    """
    import shutil
    import subprocess
    try:
        with open(path, "rb") as fh:
            head = fh.read(5)
    except OSError:
        return None
    if head.startswith(b"%PDF"):
        exe = shutil.which("pdftotext")
        if not exe:
            return None
        try:
            out = subprocess.run([exe, "-layout", str(path), "-"],
                                 capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 and out.stdout else None
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def advise_from_report(valreport, own_dictionary, *,
                       candidate_dictionary: str = "",
                       component: str = "",
                       input_names: tuple = ("--validation-report",
                                             "--ligand-dictionary",
                                             "--component")) -> tuple:
    """The whole action, as `(prose, status)`. Writes nothing.

    The command line and the server both call this function, so the two
    transports give one answer to one question.

    `status` follows the package's own codes: 0 answered, 1 answered but a
    figure in the prose has no stated source, 2 could not run. The command
    line returns it as its exit status and the server returns the prose.

    `input_names` gives the names the calling transport uses for its own
    inputs, so that a refusal names something its reader can supply: a
    command-line user is told `--ligand-dictionary` and a server caller
    `ligand_dictionary`.
    """
    from ..diagnose.valreport import ValidationReport
    from . import render, verify

    report_name, dict_name, comp_name = input_names
    if not valreport or not own_dictionary:
        return (f"This action needs {report_name} and {dict_name}. Without "
                f"the report there is nothing flagged to explain, and "
                f"without the dictionary the model was refined against "
                f"there is no way to tell an atom in the wrong place from "
                f"a target the archive disagrees with: an answer from one "
                f"of them alone would be a guess with a number on it.", 2)

    comp = (component or "").strip().upper()
    # The XML is preferred and the PDF is accepted, because OneDep returns
    # the PDF by default and it is the form usually forwarded. On the text
    # route each sigma is recovered from the printed Z and the rows come
    # from a layout-extracted table, and the output says so. That route
    # covers one category more, because the PDF lists torsion outliers and
    # the XML reader does not expose them.
    torsions, how = None, ""
    try:
        vr = ValidationReport(valreport)
        geo = vr.geometry_outliers()
        how = "the report's XML, with each sigma read from it"

        def _keep(rows):
            if not comp:
                return list(rows)
            return [r for r in rows
                    if (r.get("resname") or "").strip().upper() == comp]

        rows = {"bond": _keep(geo["bond"]), "angle": _keep(geo["angle"])}
    except Exception as xml_error:
        if not comp:
            return (f"This report could not be read as XML "
                    f"({type(xml_error).__name__}), so its text is the only "
                    f"route, and that needs {comp_name}: the text table is "
                    f"matched per component code and without one no row "
                    f"can be attributed. Nothing was established.", 2)
        # Named `raw` rather than `text`, which `depverdict.cli` imports at
        # module level as a function.
        raw = report_text(valreport)
        if raw is None:
            return (f"This report could not be read as XML "
                    f"({type(xml_error).__name__}) and its text could not "
                    f"be extracted either. Nothing was established. If it "
                    f"is a PDF, install poppler-utils for pdftotext, or ask "
                    f"OneDep for the XML, which is the better input.", 2)
        t = _ref.rows_from_report_text(raw, comp)
        rows = {"bond": t["bond"], "angle": t["angle"]}
        torsions = t["torsion"] or None
        how = (f"the report's TEXT, {t['counts']['bond']} bond, "
               f"{t['counts']['angle']} angle and "
               f"{t['counts']['torsion']} torsion row(s) read. Each sigma "
               f"is RECOVERED as (observed - expected) / z because the "
               f"table does not print it, and a row whose |z| is below 0.5 "
               f"carries none rather than a large wrong one")

    out = [f"Read from: {how}.\n"]
    try:
        ch = geometry_remedy_choice(
            rows, own_dictionary,
            candidate=(candidate_dictionary or None),
            candidate_name=("the candidate dictionary"
                            if candidate_dictionary else ""),
            torsion_outliers=torsions,
            component=(comp or "the ligand"))
    except _ref.CannotCompare as e:
        return ("\n".join(out) + f"\nCOULD NOT COMPARE: {e}\n\nNothing was "
                f"established. This is not a statement about the model.", 2)

    if ch is None:
        return ("\n".join(out)
                + f"\nThis report flags no bond or angle on "
                f"{comp or 'any ligand'}, so there is nothing to decide "
                f"here.\n\nThat is NOT a statement that the geometry is "
                f"clean: a report that assessed nothing and a report that "
                f"found nothing look the same from its outlier rows, and "
                f"the archive reads three further categories this does "
                f"not.", 0)

    prose = render(ch)
    out.append(prose)
    # The dictionary's own uncertainties are reported as well, because a
    # dictionary of placeholder esds restrains nothing while appearing
    # complete.
    for label, path in (("the dictionary supplied", own_dictionary),
                        ("the candidate", candidate_dictionary)):
        if not path:
            continue
        e = _ref.esd_profile(path)
        # Two separate sentences, because a loose esd and a uniform one are
        # different findings and only the first means the dictionary will
        # not restrain.
        if e["esds_too_loose_to_restrain"]:
            out.append(f"\nWARNING on {label}: {e['too_loose_why']}. "
                       f"{e['too_loose_reading']}")
        if e["esds_are_uniform"]:
            out.append(f"\nNOTE on {label}: {e['uniform_why']}. "
                       f"{e['uniform_reading']}")

    v = verify(ch, prose)
    if not v.get("ok", True):
        out.append(f"\nNOT A PASS: a figure in that text has no stated "
                   f"source: {v.get('unsupported')}")
        return ("\n".join(out), 1)
    return ("\n".join(out), 0)
