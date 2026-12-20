#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Command-line entry point.

  depverdict model.cif
  depverdict model.cif --sf data.mtz --notes methods.md remarks.md \
          --reference-sequence construct.fasta
  depverdict model.cif --json
"""
from __future__ import annotations
import argparse, pathlib, sys
import json
import pathlib
from .run import run
from .checks import contacts as _contacts
from .report import text, as_json


def _cycle_budget(raw: str) -> int:
    """`--max-cycles`, refusing a value that is not a budget.

    A negative value is refused. The loop registers the budget it is
    given and reports a stop on it as `budget`, so a negative number
    would be recorded as the budget of a run that did nothing. Zero is
    accepted: stopping before the first cycle is a meaningful arm, and
    the loop reports it as `budget`.

    ON NOTHING: an empty or blank value is refused rather than read as
    the default. Omitting the option requests the registered default,
    and an empty value may equally be an unset shell variable.
    """
    try:
        n = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{raw!r} is not a whole number of cycles")
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"{n} is not a budget. Pass 0 to stop before the first "
            f"cycle, a positive number to allow that many, or omit "
            f"--max-cycles for the registered default.")
    return n


def _r_free_max_rise(raw: str) -> float:
    """`--r-free-max-rise`, refusing a value outside the allowed range.

    The range and the precision are `cycle.resolve_r_free_max_rise`'s, so
    the command line refuses what every other route refuses, before
    anything is read or written. An empty value is refused rather than
    read as the default: omitting the option requests the default, and an
    empty value may equally be an unset shell variable.
    """
    from .refine import cycle as _cycle
    try:
        return _cycle.resolve_r_free_max_rise(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _refine_text(res: dict, refused=None) -> str:
    """Render a refinement result. Every number is read from `res`; nothing
    about whether the refinement was an improvement is asserted here."""
    L = []
    L.append(f"refined with {res['refmac']} ({res['ran_via']})")
    cols = res.get("columns", {})
    named = ", ".join(f"{k}={cols[k]}" for k in ("FP", "SIGFP", "FREE")
                      if k in cols)
    L.append(f"columns detected: {named}")
    L.append("")

    have = all(k in res for k in ("r_initial", "r_final",
                                  "rfree_initial", "rfree_final"))
    if have:
        L.append(f"{'':12s}{'before':>9s}{'after':>9s}{'change':>9s}")
        L.append(f"{'R':12s}{res['r_initial']:9.4f}{res['r_final']:9.4f}"
                 f"{res['delta_r']:+9.4f}")
        L.append(f"{'R-free':12s}{res['rfree_initial']:9.4f}"
                 f"{res['rfree_final']:9.4f}{res['delta_rfree']:+9.4f}")
        gap = res["rfree_final"] - res["r_final"]
        L.append(f"{'R-free - R':12s}{'':9s}{gap:9.4f}")
    else:
        # Absent numbers are reported as absent. A refinement whose R-factors
        # could not be read is not a refinement with an R-factor of zero.
        L.append("R-FACTORS NOT READ from the log. The refinement ran and the "
                 "numbers could not be parsed, so none is reported.")
    if res.get("parse_warning"):
        L.append(f"PARSE WARNING: {res['parse_warning']}")
    if res.get("cycles"):
        L.append(f"({len(res['cycles'])} cycle(s) recorded in the log)")
    L.append("")

    lig = res.get("ligands") or {}
    pres = lig.get("preserved")
    if pres is True:
        L.append(f"ligands: {lig.get('summary', '')}")
    elif pres is False:
        L.append(f"LIGANDS DID NOT SURVIVE: {lig.get('summary', '')}")
    else:
        L.append(f"LIGANDS NOT COMPARED, which is not a pass: "
                 f"{lig.get('why', 'no reason recorded')}")
    L.append(f"restraint dictionary: {res.get('libin') or 'none supplied'}")
    L.append("")

    L.append(f"model       {res['xyzout']}")
    L.append(f"reflections {res['hklout']}")
    L.append(f"log         {res['log']}")
    L.append(f"inputs unmodified: {res.get('inputs_unchanged')}")
    L.append("")
    L.append("WHAT THESE NUMBERS ARE NOT: " + res.get("caveat", ""))
    if refused is not None:
        L.append("")
        L.append("REFUSED: " + str(refused))
    return "\n".join(L)


def _commercial_file() -> str:
    """Where COMMERCIAL.md is: beside the package in a checkout, or among
    the installed distribution's licence files."""
    import pathlib
    here = pathlib.Path(__file__).resolve().parent.parent / "COMMERCIAL.md"
    if here.is_file():
        return str(here)
    try:
        from importlib import metadata
        for f in metadata.distribution("depverdict").files or ():
            if f.name == "COMMERCIAL.md":
                return str(f.locate())
    except Exception:                                         # noqa: BLE001
        pass
    return "COMMERCIAL.md in the source distribution"


def _version_text() -> str:
    """The version, the licence, and where commercial use is answered."""
    from . import __version__
    return (f"DepVerdict {__version__}\n"
            "Licence: PolyForm Noncommercial License 1.0.0 "
            "(SPDX: PolyForm-Noncommercial-1.0.0)\n"
            f"commercial use requires a licence: see {_commercial_file()}")


class _VersionAction(argparse.Action):
    """Print `_version_text()` line for line and exit 0.

    argparse's own `version` action passes the text through the help
    formatter, which joins the three lines into one paragraph.
    """

    def __init__(self, option_strings, dest=argparse.SUPPRESS,
                 default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings=option_strings, dest=dest,
                         default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        print(_version_text())
        parser.exit(0)


def main(argv: list[str] | None = None) -> int:
    from .refine import cycle as _cycle_bar
    from .refine import refmac as _refmac_choices
    ap = argparse.ArgumentParser(
        # Abbreviated flags are disabled. argparse otherwise accepts
        # any unique prefix, and the consent flag is long so that it
        # cannot be typed by accident.
        allow_abbrev=False,
        prog="depverdict",
        description="Check a crystal structure for deposition readiness. "
                    "Reads only; never modifies the files you point it at.")
    ap.add_argument("model", nargs="?", default="",
                    help="coordinate file (mmCIF preferred, PDB accepted)")
    ap.add_argument("--version", action=_VersionAction,
                    help="print the version and the licence, and exit")
    ap.add_argument("--aggregate", metavar="DIR", default="",
                    help="summarise depverdict reports collected in a directory. "
                         "For a maintainer: shows what users actually hit, what "
                         "blocks them, and which checks look like false positives.")
    ap.add_argument("--doctor", action="store_true",
                    help="check this machine has what depverdict needs")
    ap.add_argument("--register", action="store_true",
                    help="show how to connect depverdict to an AI assistant")
    ap.add_argument("--write", action="store_true",
                    help="with --register, write the client config file")
    ap.add_argument("--diagnose-tls", dest="diagnose_tls",
                    action="store_true",
                    help="decide how a TLS-refined model must be fixed: "
                         "whether the deposited B factors are residual, so "
                         "the TLS contribution must be written in, or "
                         "already totals, so the records must be removed. "
                         "Three witnesses, and UNDECIDED rather than a "
                         "guess when they disagree. --sf adds the data's "
                         "own preference.")
    ap.add_argument("--diagnose", action="store_true",
                    help="density-anchored diagnosis: judge validation flags "
                         "against the electron density. Needs --maps, and "
                         "--report to restrict it to what is actually flagged.")
    ap.add_argument("--maps", default="",
                    help="map coefficients MTZ (FWT/PHWT and DELFWT/PHDELWT, as "
                         "written by REFMAC and friends)")
    ap.add_argument("--clashscore", action="store_true",
                    help="also run molprobity.clashscore, which is the "
                         "program the archive's own validation pipeline "
                         "uses and which had no part in choosing any edit "
                         "this tool makes. Needs CCP4 and adds seconds to "
                         "minutes per model, which is why it is not on by "
                         "default; without it the contact check reports "
                         "that the instrument was not run rather than "
                         "passing quietly")
    ap.add_argument("--validation-report", dest="valreport", default="",
                    help="wwPDB validation report. Supply one you "
                         "obtained yourself, or let --fetch-report "
                         "obtain one, which transfers your model and "
                         "refuses unless --i-am-sending-this-to-wwpdb "
                         "is also given. The "
                         "flag routes (--triage, the geometry and rotamer "
                         "targets) read the PDF or the XML, dispatched on "
                         "the file's content; the density routes "
                         "(--diagnose, --prune-waters) read the XML")
    ap.add_argument("--all-residues", action="store_true",
                    help="with --diagnose, assess every residue, not only the "
                         "flagged ones")
    ap.add_argument("--ligands", action="store_true",
                    help="ligand report: inventory, chemistry against the "
                         "Chemical Component Dictionary, and restraint "
                         "coverage. Add --maps for the density assessment.")
    ap.add_argument("--expect-smiles", default="",
                    help="with --ligands, the compound you believe is in the "
                         "crystal. Resolved to a CCD code and compared with "
                         "each modelled ligand on the heavy-atom skeleton. "
                         "Bond order, tautomer and protonation are NOT "
                         "compared: the experiment does not observe them.")
    ap.add_argument("--expect-code", default="",
                    help="with --ligands, the CCD code you expected")
    ap.add_argument("--expect-heavy-atoms", type=int, default=0,
                    help="with --ligands --maps, the heavy-atom count of the "
                         "compound you are looking for. Each unmodelled blob "
                         "is then compared against it, in the one direction "
                         "that comparison runs: too small is reported as "
                         "below the capacity bar, large enough supports "
                         "nothing. The bar is not calibrated.")
    ap.add_argument("--ligand", default="",
                    help="restrict ligand output to one instance key, as "
                         "--ligands prints it (for example L/ATP1)")
    ap.add_argument("--archive-geometry", action="store_true",
                    help="measure standard geometry with the instrument the "
                         "ARCHIVE uses, Phenix MolProbity with the "
                         "conformation-dependent library, and report both "
                         "the outliers past its bar and the population "
                         "sitting just under it. CCP4's "
                         "molprobity.mp_validate_bonds is NOT a substitute: "
                         "it reads the refinement library's targets and "
                         "reports no outlier on models the archive flags "
                         "above 7 sigma. Needs Phenix; absence is reported "
                         "as not assessed, never as clean.")
    ap.add_argument("--declared-standards", metavar="REPORT.pdf",
                    default=None,
                    help="read the standards a validation report DECLARES "
                         "on its first page and compare them with what is "
                         "installed here. The report states its ideal "
                         "geometry reference outright; the XML does NOT "
                         "carry it, so this reads the PDF.")
    ap.add_argument("--build-package", dest="build_package", default="",
                    metavar="OUT.zip",
                    help="write the package a depositor receives: the "
                         "model, the reflections, any restraint "
                         "dictionary and the notes, with a manifest "
                         "naming each member and its digest. Runs the "
                         "same refusals as --check-delivery first and "
                         "writes nothing if any of them fires, so a "
                         "package that exists has passed them. A "
                         "deliverable goes back as one archive rather "
                         "than loose files so the set can be tracked "
                         "on the receiving side.")
    ap.add_argument("--what-changed", dest="what_changed", default="",
                    help="one line recorded in the package's manifest "
                         "saying what this iteration changed. Written "
                         "into the manifest rather than left to an "
                         "email, so the package carries its own "
                         "account of itself.")
    # The help lists the steps in the order `endtoend.chain` runs them. The
    # local checks are step 1 and the fetch is step 2, so a package carrying
    # a blocker or no structure factors transfers nothing.
    #
    # The independence statement is bounded on two axes. The first report is
    # passed into the decision loop, so four of the six judged metrics are
    # target-selected and only `DCC_R` and `DCC_Rfree` appear nowhere in the
    # policy (`endtoend.SELECTED_FROM_FIRST_REPORT`). What an applied
    # operation optimises is a second axis and is not a property of the
    # metric, so `endtoend.primary_endpoints` drops `DCC_R` wherever a kept
    # operation refines against the data.
    #
    # scripts/gen_capabilities.py renders the first sentence into
    # CAPABILITIES.md, truncated at 200 characters, so that sentence is kept
    # under that length and complete on its own.
    ap.add_argument("--end-to-end", action="store_true",
                    dest="end_to_end",
                    help="the whole chain in order: the deposition "
                         "check and the structure-factor test FIRST, "
                         "then a report fetched for the input, the "
                         "decision loop to saturation, then a second "
                         "report where the model changed. A package "
                         "carrying a blocking finding, or carrying no "
                         "structure factors, transfers nothing at all, "
                         "because the checks that can stop the chain "
                         "run before any transfer. One blocking finding "
                         "is an exception: atoms at occupancy zero "
                         "(format.occupancy) are a readiness item for "
                         "the depositor, reported and not stopped on, "
                         "because they add nothing to the structure "
                         "factors and the loop holds them fixed. With "
                         "consent such a package is sent. Bounded at 2 "
                         "fetches. The SECOND report is read by nothing "
                         "that chooses an operation, and the chain is "
                         "one round rather than an iteration, so "
                         "nothing is tuned against the judge's own "
                         "output. The FIRST report IS passed into the "
                         "decision loop, whose policy reads its "
                         "rotamer, RSRZ, clash and Ramachandran rows to "
                         "choose targets, so four of the six judged "
                         "metrics are target-selected and a movement in "
                         "those establishes that the intended change "
                         "reaches the intended classification rather "
                         "than that the structure is better. Only "
                         "DCC_R and DCC_Rfree appear nowhere in the "
                         "policy, so those two are the only "
                         "candidates. DCC_R is dropped from the "
                         "comparison wherever a kept operation "
                         "refines against the data, and wherever "
                         "the applied operations were not stated, "
                         "since R-work is what a reciprocal-space "
                         "refinement minimises. That leaves "
                         "DCC_Rfree as the sole endpoint no selection "
                         "reads. The archive recalculates it on the "
                         "same free reflections the loop uses to keep "
                         "or refuse a change, so it is an external "
                         "cross-check and not a blind test. "
                         "REFUSED unless --i-am-sending-this-to-wwpdb. "
                         "Use --improve for the same loop with no "
                         "transfer at all.")
    ap.add_argument("--fetch-report", action="store_true",
                    help="obtain a wwPDB validation report for MODEL by "
                         "sending it to the validation service. REFUSED "
                         "unless --i-am-sending-this-to-wwpdb is also "
                         "given. Supply --sf for data-related metrics. "
                         "Writes the XML beside --out-dir and prints its "
                         "path; every reader in this package takes that "
                         "file.")
    ap.add_argument("--i-am-sending-this-to-wwpdb", action="store_true",
                    dest="i_am_sending_this_to_wwpdb",
                    help="permit the transfer that --fetch-report "
                         "performs. Without this nothing leaves the "
                         "machine. Named at length because it authorises "
                         "unreleased coordinates to go to a third party.")
    ap.add_argument("--what-would-be-sent", action="store_true",
                    help="list every file --fetch-report would transfer "
                         "and exit. Opens no connection, so it is safe "
                         "to run before deciding.")
    ap.add_argument("--check-delivery", action="store_true",
                    help="everything that must hold before a package is "
                         "handed to a depositor: the deposition checks, the "
                         "archive's own geometry, and the integrity of the "
                         "inputs. Exits non-zero on any refusal.")
    ap.add_argument("--deposited-model", dest="deposited_model",
                    default="",
                    help="the archive's own coordinates for this entry. "
                         "With --check-delivery, reports what the package "
                         "changed OUTSIDE its declared work. Compared "
                         "against the deposited model rather than against "
                         "the previous iteration, because a change older "
                         "than the last iteration is invisible to a "
                         "comparison with it.")
    ap.add_argument("--intended-component", dest="intended_component",
                    default="",
                    help="the component code this package meant to "
                         "change, for --deposited-model. Everything "
                         "carrying another name is reported as "
                         "unintended. Without it every change is "
                         "reported, which is the right default for a "
                         "caller who has not said what they meant.")
    ap.add_argument("--maps-model", dest="maps_model", default="",
                    help="the model the maps were computed FROM. Without "
                         "it a map cannot be shown to belong to this "
                         "model, and a density judgement then rests on "
                         "an assumption.")
    ap.add_argument("--omit-site", dest="omit_site", nargs=3,
                    metavar=("BEFORE", "CHAIN", "SEQID"),
                    help="is a removed site still occupied? Takes the "
                         "model that STILL HAS the residue, its chain "
                         "and its residue number, and judges the site "
                         "against --maps, which must be computed from a "
                         "model that no longer contains it. Read-only. "
                         "Removing a component and finding its density "
                         "gone proves nothing when the map was computed "
                         "with it in: an omit map is the only form of "
                         "this question that can answer no.")
    ap.add_argument("--improve", dest="improve", action="store_true",
                    help="run the decision loop: measure, choose an "
                         "operation, apply it, re-measure, and KEEP OR "
                         "ROLL BACK on the judging quantities. Repeats "
                         "until a registered stop condition fires, which "
                         "is one of budget, caller_stopped, converged, "
                         "routes_exhausted (the end of the package's own "
                         "policy), "
                         "decision_refused, "
                         "declined_on_evidence, environment_failed, "
                         "maps_stale, "
                         "not_judged, operation_failed, oscillating, "
                           "phases_exhausted or "
                         "rejected. "
                         "--sf, and --maps for any density-gated "
                         "operation. Writes into --out-dir and never "
                         "beside an input. This is not a refinement "
                         "program: it chooses among this package's own "
                         "operations, each of which must be licensed by "
                         "evidence before it writes.")
    # The map policy is chosen explicitly. `stage_specific` is the default
    # and judges a promoted model against a map of that model.
    # `common_reference` sends one supplied map to both requests as a
    # declared fixed reference, for a protocol that calls for one.
    ap.add_argument("--maps-policy", dest="maps_policy",
                    choices=("stage_specific", "common_reference"),
                    default=None,
                    help="which map each archive request carries. "
                         "stage_specific (default) sends a map of the "
                         "model being judged; common_reference sends "
                         "the supplied map to both as a declared fixed "
                         "reference. Only meaningful with --end-to-end.")
    ap.add_argument("--max-cycles", dest="max_cycles",
                    type=_cycle_budget,
                    default=None, metavar="N",
                    help="stop after N cycles of the local decision "
                         "loop that wrote a model that was kept, which is "
                         "what --improve runs and what --end-to-end runs "
                         "between its two reports. A cycle declined on "
                         "evidence and a write rolled back do not count, "
                         "and all cycles together are capped at a fixed "
                         "multiple of N. "
                         "The default is the registered budget. A run "
                         "that stops on the budget says so, which is "
                         "different from converging.")
    # The first sentence carries no figure, because scripts/
    # gen_capabilities.py renders it into CAPABILITIES.md from the constant
    # parts of this text and appends the figures from the code.
    ap.add_argument("--r-free-max-rise", dest="r_free_max_rise",
                    type=_r_free_max_rise, default=None, metavar="VALUE",
                    help="the most a cycle of the decision loop that "
                         "--improve and --end-to-end run may raise the "
                         "R-free of the run's input and still be kept, "
                         "where the package's own REFMAC measures both. "
                         f"The default is "
                         f"{_cycle_bar.R_FREE_AGAINST_INPUT_MAX_RISE:.4f}; "
                         f"a value from 0 to "
                         f"{_cycle_bar.r_free_max_rise_ceiling():.4f} is "
                         f"accepted, at no more than "
                         f"{_cycle_bar.R_FREE_DECIMALS} decimals, and "
                         f"anything else is refused before anything runs, "
                         f"as is the option on any other action. "
                         f"Where either R-free is not measured the "
                         f"comparison is not made, which is not a pass. "
                         f"For a poorly refined model the bar may be "
                         f"relaxed up to "
                         f"{_cycle_bar.r_free_max_rise_ceiling():.4f}, the "
                         f"tolerance within which the program's own "
                         f"comparison of two archive reports treats an "
                         f"R-free change as noise. A relaxed bar can keep "
                         f"more cycles, and a rise allowed here can be "
                         f"reported by the archive's own recalculation as "
                         f"a larger one. The bar is measured against the "
                         f"run's input, so once a whole-model refinement "
                         f"is kept it rarely decides a later cycle. Near "
                         f"the bar a decision may not repeat: repeat runs "
                         f"of one input have kept a cycle at the bar in "
                         f"one run and rolled the same cycle back in "
                         f"another. The value is "
                         f"recorded in the run record and on every row of "
                         f"the decision log, and the summary states it "
                         f"where it differs from the default.")
    ap.add_argument("--free-set", dest="free_set",
                    choices=_refmac_choices.FREE_SET_CHOICES, default=None,
                    help="which test set the decision loop of --improve "
                         "and --end-to-end holds out where the reflection "
                         "file names two. A structure-factor mmCIF whose "
                         "status column (_refln.status) and free-flag "
                         "column name different test sets needs it: "
                         "status for the reflections the status column "
                         "marks 'f', flag for the test set the free-flag "
                         "column names on its own. Such a file without "
                         "this option stops the run before anything is "
                         "written or sent, and the message names both "
                         "sets with their sizes. A file whose "
                         "two columns agree is read exactly as without it. "
                         "A missing flag is not a disagreement: a measured "
                         "reflection marked 'f' without a flag is held out "
                         "whatever the choice. "
                         "The choice is recorded in the run record and on "
                         "every row of the decision log, and the summary "
                         "states it where it was applied.")
    ap.add_argument("--what-do-i-need", dest="what_needed",
                    action="store_true",
                    help="list what a depositor still has to supply, "
                         "divided by who can close it: a file depverdict "
                         "can use, a question only you can answer, or a "
                         "file you already have such as an image header. "
                         "Read-only. It is not a verdict: a model that "
                         "supplies every item can still be refused on "
                         "its own merits.")
    ap.add_argument("--fix-real-space", dest="fix_real_space",
                    action="store_true",
                    help="apply what --real-space measures, into "
                         "--out-dir. A side chain is moved only where "
                         "rotating its torsions gains at least "
                         "--min-gain sigma on its WEAKEST atom and the "
                         "MolProbity gate accepts the result, so a move "
                         "that improves the fit and worsens the "
                         "clashscore is refused. Needs --maps. Unlike "
                         "--fix-rotamers this needs no second copy of "
                         "the chain, so it is the route for a structure "
                         "with one or two copies in the asymmetric "
                         "unit.")
    ap.add_argument("--min-gain", dest="min_gain", type=float,
                    default=0.3, metavar="SIGMA",
                    help="the gain on a side chain's weakest atom below "
                         "which --fix-real-space leaves it alone "
                         "(default 0.3).")
    ap.add_argument("--retarget-dictionary", dest="retarget", nargs=2,
                    metavar=("CANDIDATE", "REFERENCE"),
                    help="rename CANDIDATE's atoms to REFERENCE's own, "
                         "into --out-dir, so a refinement can read it. "
                         "REFMAC matches a restraint to an atom BY NAME, "
                         "and two generators name one molecule "
                         "differently, so a better dictionary whose "
                         "names the model does not use is worse than "
                         "none: it looks like a remedy. This is the "
                         "step that makes such a dictionary usable. It "
                         "asserts the two files describe the same "
                         "molecule, not that either's targets are "
                         "better.")
    ap.add_argument("--drop-zero-occupancy", dest="drop_zero_occ",
                    action="store_true",
                    help="remove every atom at occupancy 0, into "
                         "--out-dir. These contribute NOTHING to the "
                         "calculated structure factors, so R and R-free "
                         "are unchanged and no re-refinement is owed: "
                         "measured on one entry at zero cycles, R and "
                         "R-free identical either side of the removal. "
                         "Refinement programs write occupancy 0 for a "
                         "hydroxyl hydrogen whose orientation the data "
                         "does not determine, and those reach a "
                         "deposition unless taken out. Hydrogens at "
                         "occupancy 1 are KEPT: they do contribute, and "
                         "removing them would move R off the refined "
                         "value.")
    ap.add_argument("--decline", dest="decline", action="append",
                    default=[], metavar="INPUT",
                    help="an input you will supply yourself, so depverdict "
                         "stops asking for it: `--decline sequence` where "
                         "the sequence is entered at deposition. The "
                         "decline is RECORDED, so a waived input can be "
                         "told from one nobody considered. Repeatable. "
                         "An input the purpose cannot proceed without is "
                         "refused rather than waived.")
    # The help names all eight outcomes as the tuple `OUTCOMES` in
    # `depverdict/triage/run.py` defines them. `resolved_verified` and
    # `applied_awaiting_verification` are kept apart, so that an applied
    # edit is not counted as a cleared flag: a verified resolution needs a
    # measurement under the criterion the flag was raised under, which no
    # local instrument supplies.
    #
    # CAPABILITIES.md carries the first sentence, truncated at 200
    # characters, so the whole enumeration is kept inside it.
    ap.add_argument("--triage", action="store_true",
                    help="each flag lands in one of 8 outcomes: "
                         "resolved_verified, "
                         "applied_awaiting_verification, "
                         "declined_would_damage, not_assessed, "
                         "not_supported_by_data, needs_judgement, "
                         "no_operation, unchecked. An APPLIED operation "
                         "is not a RESOLVED flag: resolved_verified "
                         "needs a measurement under the criterion the "
                         "flag was raised under, which for a wwPDB flag "
                         "means a new report, so an accepted edit "
                         "reports applied_awaiting_verification until a "
                         "report says otherwise. Every flag the report "
                         "reader returns is placed in exactly one of "
                         "them. Reads the PDF or the XML, dispatched on "
                         "content. How much of the REPORT was read is a "
                         "separate figure and is UNMEASURED with an XML "
                         "report. Needs --validation-report; add --maps "
                         "for the density evidence")
    ap.add_argument("--geometry", action="store_true",
                    help="covalent geometry against the restraint library: "
                         "bond lengths, bond angles and planarity, with the "
                         "operations that would correct each outlier. Reads "
                         "only; proposes and applies nothing")
    # Moving coordinates requires density evidence. --fix-geometry reads the
    # map from --sf and measures every accepted operation against it at the
    # operation's new coordinates. A run with no map declares itself with
    # this flag, because a geometry-only result is a different claim and the
    # output alone does not distinguish the two.
    ap.add_argument("--geometry-only", action="store_true",
                    help="apply geometry operations WITHOUT measuring them "
                         "against the experimental data. The result is "
                         "measured against the restraint library alone and "
                         "is not a statement that the data supports it.")
    ap.add_argument("--fix-geometry", metavar="OPS.json", nargs="?",
                    const="-", default="",
                    help="apply geometry operations, into --out-dir. Give a "
                         "JSON operation list, or no argument to apply what "
                         "--geometry proposes. Each operation is accepted or "
                         "DECLINED on its own evidence and the declines are "
                         "in the record")
    ap.add_argument("--real-space", action="store_true",
                    help="refit each flagged side chain to the DENSITY by "
                         "rotating its torsions continuously, and report "
                         "what the map says about the result. Needs "
                         "--maps. Reads only; proposes and applies "
                         "nothing. Unlike --rotamers this needs no second "
                         "copy of the chain, and unlike a rotamer-library "
                         "search it can stop between the library's modes, "
                         "which is where a refined side chain sits")
    ap.add_argument("--rotamers", action="store_true",
                    help="side-chain torsions the rotamer evaluator flags, "
                         "with the decision for each: corrected, or left "
                         "alone with the condition it failed. Needs --maps. "
                         "Reads only; proposes and applies nothing")
    ap.add_argument("--fix-rotamers", action="store_true",
                    help="apply what --rotamers proposes, into --out-dir. A "
                         "torsion is moved only where a strict majority of "
                         "the NCS copies agree on a conformation the "
                         "evaluator accepts, that conformation's density "
                         "beats the flagged copy's, and the flagged copy is "
                         "itself unsupported by the map")
    ap.add_argument("--targets-from-report", action="store_true",
                    help="with --geometry, take the targets from the "
                         "validation report given to --validation-report "
                         "rather than from the restraint library. The "
                         "library then supplies only the value to move "
                         "toward. The two lists differ, because the "
                         "library's standard deviations are tighter, so a "
                         "bond can be an outlier against one and not the "
                         "other")
    ap.add_argument("--identify", action="store_true",
                    help="identify every modelled component from its "
                         "composition, ring state and connectivity, and "
                         "propose the code and atom-name corrections. "
                         "Read-only. With --out-dir the corrections that "
                         "could be mapped atom for atom are applied to a "
                         "copy there; nothing is moved.")
    ap.add_argument("--compare-reports", metavar="REPORT", nargs="+",
                    default=None,
                    help="compare wwPDB validation reports issue by issue. "
                         "Give them in order, the input's report first and "
                         "the latest last. Reports which issues the latest "
                         "no longer flags, still flags and flags for the "
                         "first time, against the previous report and "
                         "against the first, and whether the latest round "
                         "still cleared more than it introduced, which is "
                         "saturation. Reports computed against different "
                         "reflection data are not compared. Needs no model.")
    ap.add_argument("--ligand-identity", metavar="CHAIN/SEQID=CODE",
                    action="append", default=[],
                    help="with --identify or --end-to-end: the CCD code "
                         "a modelled component is, as the user knows it. "
                         "That component is not identified; its code is "
                         "taken as given and its hand is compared with "
                         "it. The end-to-end chain recodes the component "
                         "to it before the first report only where the "
                         "model is that stereoisomer exactly, and "
                         "otherwise asks the depositor. Repeat for "
                         "several.")
    ap.add_argument("--ligand-name", metavar="CHAIN/SEQID=NAME",
                    action="append", default=[],
                    help="with --identify or --end-to-end: the name a "
                         "modelled component is known by, for example "
                         "A/301=caffeine. The released components the "
                         "local Chemical Component Dictionary names so, by "
                         "name or synonym, are the candidates, and the "
                         "modelled atoms decide among them. Where exactly "
                         "one holds the modelled skeleton with no atom "
                         "absent but leaving atoms at a covalent link, and "
                         "no fuller dictionary copy on this machine is left "
                         "unused (a copy older than the age bar is recorded "
                         "as a warning), the component is "
                         "recoded to it with --out-dir and its hand is "
                         "reported at every centre; otherwise nothing is "
                         "written and the depositor is asked, naming the "
                         "candidates, the absent atoms, or the dictionary "
                         "copy and its date. The end-to-end chain writes "
                         "the recode before the first report where the "
                         "model is that stereoisomer exactly, or is it but "
                         "for an inverted hand at declared centres, which "
                         "the loop's ligand.rebuild_hand then rebuilds, "
                         "and otherwise asks the depositor; a blocker the "
                         "name resolves is checked again on the recoded "
                         "copy. Repeat for several. With --identify, "
                         "exits 1 where a name does not resolve to one "
                         "component or, with --out-dir, its recode is not "
                         "written. Read by --identify and --end-to-end "
                         "only, and refused on any other action.")
    ap.add_argument("--fix-ligands", metavar="OPS.json", default="",
                    help="apply ligand operations from a JSON file to a COPY "
                         "of the model. Needs --out-dir. Nothing is decided by "
                         "depverdict: it applies what the file says and records "
                         "what it did.")
    ap.add_argument("--waters", action="store_true",
                    help="triage every ordered water against clashes and, "
                         "with --maps or --validation-report, against the "
                         "density. Reports a verdict per water and writes "
                         "nothing unless --prune-waters is given.")
    ap.add_argument("--prune-waters", action="store_true",
                    help="with --waters, write a copy of the model with the "
                         "REMOVE waters deleted. Needs --out-dir.")
    ap.add_argument("--remove-review", action="store_true",
                    help="with --prune-waters, also delete the REVIEW waters. "
                         "Off by default: a REVIEW verdict means the evidence "
                         "did not decide.")
    ap.add_argument("--refine", action="store_true",
                    help="refine the model against --sf with REFMAC5, writing "
                         "only inside --out-dir. Reports R and R-free before "
                         "and after, and refuses the run if a ligand instance "
                         "or atom did not survive it.")
    ap.add_argument("--diagnose-hand", dest="diagnose_hand",
                    action="store_true",
                    help="decide which hand of an enantiomorphic space "
                         "group pair the data support, and which file "
                         "disagrees. Needs --sf, and --out-dir for the "
                         "refinement arms. Indexing and scaling cannot "
                         "tell such a pair apart, so a model and its "
                         "reflection file can disagree with neither "
                         "being obviously wrong.")
    ap.add_argument("--amplitudes", default="",
                    help="with --diagnose-hand, a file carrying "
                         "amplitudes where --sf holds intensities only, "
                         "as a scaling output does. The fit is measured "
                         "over these and the shared observations are "
                         "reported.")
    ap.add_argument("--relabel-space-group", dest="relabel_sg", default="",
                    help="rewrite a reflection file's space group, and "
                         "ONLY that. Refused unless every reflection "
                         "already lies in the asymmetric unit of the new "
                         "group, which is the difference between a "
                         "relabel and a reindex. Needs --out-dir.")
    ap.add_argument("--carry-free-set", dest="carry_free", default="",
                    help="copy the free-R flag from this file into --sf, "
                         "matched on Miller index. A free set is never "
                         "regenerated: a fresh one puts refined "
                         "reflections into the test set. Needs --out-dir.")
    # An input rather than an action, like `--refinement-script` below. It
    # is declared in the transport-parity table's input exemption and backed
    # by a server parameter, which that table's companion arm verifies.
    ap.add_argument("--structural-ions", dest="structural_ions",
                    default="",
                    help="which modelled ions are part of the "
                         "structure, as a comma-separated list of "
                         "CHAIN/SEQID, for example A/301,B/301. A "
                         "COORDINATING ion is part of the protein's "
                         "chemistry and is never deleted to clear a "
                         "validation flag; a CRYSTALLOGRAPHIC one came "
                         "out of the buffer or the cryoprotectant and "
                         "is a candidate for removal like any other "
                         "unsupported solvent. NOTHING HERE CAN TELL "
                         "THEM APART: a coordination distance cannot "
                         "distinguish a zinc held by three cysteines "
                         "from a sodium that happens to sit near three "
                         "carbonyls. A declared ion is never removed. "
                         "Every other modelled ion, all of them without "
                         "this list, is reviewed against its own "
                         "difference density and removed only where the "
                         "map refutes it. An EMPTY list is not the "
                         "same as no list: pass --structural-ions none "
                         "to say that none of them is structural.")
    ap.add_argument("--compare-to", dest="compare_to", default="",
                    metavar="MODEL",
                    help="with --improve or --end-to-end: the model an "
                         "earlier round started from. Every cycle's R-free "
                         "is compared with it on the paired free-set "
                         "interval, so a drift across rounds is caught. "
                         "Without it the run's own input is used. Where "
                         "its R-free cannot be measured the run proceeds, "
                         "that comparison is NOT COMPARED on every cycle, "
                         "and the run record says why; where the remedy is "
                         "the depositor's, such as a restraint dictionary "
                         "for a component REFMAC names, so do the "
                         "questions for the depositor.")
    ap.add_argument("--refinement-script", dest="refinement_script",
                    default="",
                    help="the refinement program's own command script or "
                         "log from the final round. PDB-REDO writes one "
                         "as `*.refmac`; a REFMAC log echoes the same "
                         "keywords at its head. It states four things no "
                         "coordinate file does: whether B factors are "
                         "isotropic or anisotropic, whether TLS was "
                         "used, the restraint weight and the solvent "
                         "probe radii. Without it, whether the deposited "
                         "displacement parameters are residual to a TLS "
                         "contribution or total is undecided, and a "
                         "re-refinement that guesses wrong raised R-free "
                         "by 0.027 on a measured package.")
    ap.add_argument("--unmerged", default="",
                    help="read CC-half and the data-collection "
                         "annotations from unmerged observations, an XDS "
                         "ASCII file or an unmerged mmCIF. CC-half is "
                         "what most datasets are cut on and a merged "
                         "file does not carry it.")
    ap.add_argument("--scaling-log", dest="scaling_log", default="",
                    help="with --unmerged, a scaling log whose own "
                         "CC-half is preferred over the value computed "
                         "here: an AIMLESS log or an XDS CORRECT.LP.")
    ap.add_argument("--expand-tls", dest="expand_tls", action="store_true",
                    help="write the TLS contribution into the "
                         "displacement parameters, which DECLARES that "
                         "the deposited B factors are residual. Refused "
                         "on a file stating they are total. Needs "
                         "--out-dir.")
    ap.add_argument("--remove-tls", dest="remove_tls", action="store_true",
                    help="remove the TLS records, which DECLARES that "
                         "the deposited B factors are already total. "
                         "Refused on a file stating they are residual. "
                         "Needs --out-dir. Prefer --expand-tls where the "
                         "evidence is thin: it can be undone and this "
                         "cannot.")
    ap.add_argument("--paired-refinement", dest="paired", nargs=2,
                    type=float, metavar=("COARSE", "FINE"), default=None,
                    help="settle a resolution-limit question. Refines the "
                         "model twice against --sf, at the two limits "
                         "given with the COARSER one first, keeping one "
                         "free set, then scores both refined models over "
                         "the reflections common to the two. Needs "
                         "--out-dir. Exit 0 whatever the verdict: this "
                         "reports a comparison and refuses nothing.")
    ap.add_argument("--restraint-sigma", type=float, default=None,
                    help="with --restrain-from-report, override the sigma "
                         "the report states for EVERY restrained angle. The "
                         "report's own sigma weights the restraint against "
                         "the X-ray term as the archive would; a tighter "
                         "value forces the angle harder and takes the atoms "
                         "further from their density, so whatever is used "
                         "must be recorded beside the result.")
    ap.add_argument("--observation", choices=("amplitude", "intensity"),
                    default="",
                    help="which observation to refine against, where the "
                         "reflection file states BOTH amplitudes and "
                         "intensities, as an aimless output does. Refining "
                         "against one is a different measurement from the "
                         "other, so --refine refuses such a file rather than "
                         "choosing; this is how a caller chooses. Record "
                         "which was used beside any number that comes out.")
    ap.add_argument("--libin", default="",
                    help="a restraint dictionary (as AceDRG writes). With "
                         "--refine, without one, a component absent from the "
                         "monomer library is the usual reason a ligand does "
                         "not survive a refinement. The deposition check, "
                         "--what-do-i-need, --ligands, --check-delivery and "
                         "--build-package compare its bond orders with the "
                         "formula the model states.")
    ap.add_argument("--ncyc", type=int, default=None,
                    help="with --refine, number of refinement cycles "
                         "(default 10)")
    ap.add_argument("--allow-ligand-loss", action="store_true",
                    help="with --refine, do not refuse when a ligand does not "
                         "survive. Use only when a ligand was deliberately "
                         "removed; the loss is still reported.")
    ap.add_argument("--out-dir", default="",
                    help="where writes go. Refused if it is inside an input's "
                         "directory tree.")
    ap.add_argument("--brief", action="store_true",
                    help="emit a briefing to paste into any assistant")
    ap.add_argument("--report", nargs="?", const="redacted", default="",
                    choices=["redacted", "full"],
                    help="write a shareable report about how the checks behaved. "
                         "Nothing is sent: it writes a file for you to read and "
                         "decide about. Default is redacted.")
    ap.add_argument("--sf", "--structure-factors", dest="sf", default="",
                    help="reflection file (MTZ)")
    ap.add_argument("--notes", nargs="*", default=[],
                    help="methods draft, deposition remarks, processing "
                         "logs, as PLAIN TEXT or Markdown. Used to "
                         "cross-check facts against the model. A Word, "
                         "OpenDocument, PDF or RTF file is named and "
                         "refused rather than read, because decoding one "
                         "as text compares nothing and reads as agreement.")
    ap.add_argument("--advise-ligand-geometry", action="store_true",
                    dest="advise_ligand_geometry",
                    help="when a validation report flags a ligand's bonds "
                         "or angles, report whether the MODEL disagrees "
                         "with its own restraints or the DICTIONARY "
                         "disagrees with the archive's reference, as a "
                         "DECISION with its options and their measured "
                         "costs. The two have opposite remedies and no "
                         "severity carries the difference. Needs "
                         "--validation-report and --ligand-dictionary; "
                         "--candidate-dictionary makes the benefit of "
                         "changing measured rather than assumed. Nothing "
                         "is written and no option is applied.")
    ap.add_argument("--ligand-dictionary", dest="ligand_dictionary",
                    default="",
                    help="the restraint dictionary the model was REFINED "
                         "AGAINST, for --advise-ligand-geometry. This is "
                         "the one the comparison needs: without it there "
                         "is no way to tell an atom in the wrong place "
                         "from a target the archive disagrees with.")
    ap.add_argument("--candidate-dictionary", dest="candidate_dictionary",
                    default="",
                    help="a second dictionary to compare, for "
                         "--advise-ligand-geometry. Its atoms may be named "
                         "differently; the comparison maps them by graph "
                         "and refuses if it cannot.")
    ap.add_argument("--component", dest="component", default="",
                    help="restrict --advise-ligand-geometry to one "
                         "component code. Without it every flagged ligand "
                         "row in the report is taken together, which mixes "
                         "components when a report flags more than one.")
    ap.add_argument("--advise-unsupported", action="store_true",
                    dest="advise_unsupported",
                    help="report the atoms the density does not "
                         "support as a DECISION with its options and "
                         "their measured costs, rather than as a "
                         "finding. Needs --maps. Nothing is written "
                         "and no option is applied.")
    ap.add_argument("--restrain-from-report", action="store_true",
                    dest="restrain_from_report",
                    help="correct the angles a validation report flags by "
                         "REFINING under the report's own target and "
                         "sigma for each, rather than by rotating each "
                         "one onto the restraint library's ideal. The "
                         "refinement moves many atoms cooperatively, so "
                         "it reaches angles a per-operation rotation is "
                         "refused on. Runs a control arm with no "
                         "external restraint and names the simpler arm "
                         "if that one also works. Needs "
                         "--validation-report, --sf and --out-dir. "
                         "Nothing is applied: it reports which arm to "
                         "take.")
    ap.add_argument("--apply-unsupported", metavar="OPTION", default=None,
                    dest="apply_unsupported",
                    choices=("trim", "truncate"),
                    help="carry out one of the options "
                         "--advise-unsupported sets out. `trim` shortens "
                         "each partly unsupported side chain at the "
                         "deepest atom whose branch covers its "
                         "unsupported atoms; `truncate` does the same for "
                         "a side chain unsupported throughout. Needs "
                         "--maps and --out-dir. No main-chain atom is "
                         "removed by either and SEQRES is untouched.")
    ap.add_argument("--rsrz-outliers", type=int, default=None,
                    dest="rsrz_outliers",
                    help="the real-space outlier count a validation "
                         "report gives, used only to state the "
                         "contrast with the unsupported-atom count. "
                         "Optional, and the contrast is omitted rather "
                         "than invented when it is absent.")
    ap.add_argument("--reference-sequence", nargs="*", default=[],
                    dest="reference_sequence",
                    help="the construct's own sequence as FASTA, to "
                         "compare the deposition against something it "
                         "did not produce. A file's SEQRES and its "
                         "modelled residues come from the same "
                         "model-building and agree even when both are "
                         "wrong. Two files are two references and the "
                         "first readable one is used.")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="also list the checks that passed")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero on warnings as well as blockers")
    a = ap.parse_args(argv)
    # Several restraint dictionaries, separated by commas, become the one
    # file every consumer takes.
    if "," in str(getattr(a, "libin", "") or ""):
        from . import dictionaries as _dicts
        try:
            _given = a.libin
            a.libin = _dicts.one_libin(a.libin)
            print(f"depverdict: --libin: {len(_given.split(','))} "
                  f"dictionaries merged into {a.libin}", file=sys.stderr)
        except Exception as e:                               # noqa: BLE001
            print(f"depverdict: --libin could not be merged: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            return 2

    # A directory is refused. The positional argument is a coordinate file,
    # and a directory gives every reader nothing to read, so the run stops
    # with status 2 rather than report over an empty input.
    _m = getattr(a, "model", None)
    if _m and pathlib.Path(_m).is_dir():
        print(f"depverdict: {_m} is a directory, and the model argument is a "
              f"coordinate FILE.", file=sys.stderr)
        print(f"depverdict: nothing was read. Name the model, and pass the "
              f"reflections with --sf.", file=sys.stderr)
        return 2

    # One action runs per invocation, and a second is an error. The branches
    # below are tried in order and the first that matches returns, so
    # without this table a second action would be skipped under a zero exit
    # status. Each action writes or answers a different question, and they
    # are run in sequence.
    _ACTIONS = {
        "--end-to-end": bool(getattr(a, "end_to_end", False)),
        "--fetch-report": bool(getattr(a, "fetch_report", False)),
        "--what-would-be-sent": bool(
            getattr(a, "what_would_be_sent", False)),
        "--triage": a.triage, "--geometry": a.geometry,
        "--fix-geometry": bool(a.fix_geometry), "--rotamers": a.rotamers,
        "--fix-rotamers": a.fix_rotamers,
        "--fix-ligands": bool(a.fix_ligands), "--ligands": a.ligands,
        "--identify": bool(getattr(a, "identify", False)),
        "--compare-reports": bool(getattr(a, "compare_reports", None)),
        "--waters": a.waters, "--refine": a.refine,
        "--paired-refinement": bool(a.paired),
        "--diagnose-hand": a.diagnose_hand,
        "--relabel-space-group": bool(a.relabel_sg),
        "--carry-free-set": bool(a.carry_free),
        # `--unmerged` is an action alone and an input to the delivery
        # check, which reads unmerged data when it is given. It is not
        # counted as an action beside `--check-delivery`, so that the
        # pair is accepted.
        "--unmerged": (bool(a.unmerged)
                       and not getattr(a, "check_delivery", False)),
        # `--refinement-script` has no row. It is an input, read by
        # whichever action runs, so it combines with any of them.
        # `--unmerged` above has a row because it also triggers work of
        # its own.
        "--expand-tls": a.expand_tls, "--remove-tls": a.remove_tls,
        "--diagnose": a.diagnose, "--diagnose-tls": a.diagnose_tls,
        "--aggregate": bool(a.aggregate),
        "--doctor": a.doctor, "--register": a.register, "--brief": a.brief,
        # Every action has a row. The dispatch runs in source order and
        # returns on the first match, so an action without a row would
        # take precedence over every action declared below it, and the
        # other would not run.
        "--improve": bool(getattr(a, "improve", False)),
        "--what-do-i-need": bool(getattr(a, "what_needed", False)),
        "--fix-real-space": bool(getattr(a, "fix_real_space", False)),
        "--retarget-dictionary": bool(getattr(a, "retarget", None)),
        "--drop-zero-occupancy": bool(getattr(a, "drop_zero_occ", False)),
        "--omit-site": bool(getattr(a, "omit_site", None)),
        "--check-delivery": bool(getattr(a, "check_delivery", False)),
        "--build-package": bool(getattr(a, "build_package", "")),
        "--real-space": bool(getattr(a, "real_space", False)),
        "--archive-geometry": bool(getattr(a, "archive_geometry", False)),
        "--declared-standards": bool(
            getattr(a, "declared_standards", None)),
        # These four are dispatched last. Their rows make a second
        # action beside any of them an error, where the earlier branch
        # would otherwise run alone.
        "--restrain-from-report": bool(
            getattr(a, "restrain_from_report", False)),
        "--apply-unsupported": bool(getattr(a, "apply_unsupported", None)),
        "--advise-ligand-geometry": bool(
            getattr(a, "advise_ligand_geometry", False)),
        "--advise-unsupported": bool(
            getattr(a, "advise_unsupported", False)),
    }
    # A reporting form and its writing form are one action: `--geometry
    # --fix-geometry` and `--rotamers --fix-rotamers` are the documented way
    # to apply what was just proposed.
    if a.fix_geometry:
        _ACTIONS["--geometry"] = False
    if a.fix_rotamers:
        _ACTIONS["--rotamers"] = False
    # `--decline` is refused on any action that does not read it. It is
    # consumed by --check-delivery alone, which records the waiver, while
    # argparse accepts it on every route. Refusing it elsewhere keeps a
    # recorded decline distinguishable from one that had no effect.
    if getattr(a, "decline", None) and not getattr(a, "check_delivery",
                                                   False):
        print("depverdict: --decline is read by --check-delivery, which "
              "records the waiver against the purpose, and by no other "
              "action. Nothing was done. Pass it to --check-delivery.",
              file=sys.stderr)
        return 2
    # `--ligand-name` and `--ligand-identity` are read by --identify and
    # --end-to-end. Elsewhere they would be accepted and have no effect,
    # so they are refused, as `--decline` is, and a name or a code given
    # is never one silently unused. The decision loop (--improve) takes a
    # stated identity through the model: --identify recodes a copy, and
    # --improve runs on that copy.
    for _flag, _dest in (("--ligand-name", "ligand_name"),
                         ("--ligand-identity", "ligand_identity")):
        if (getattr(a, _dest, None)
                and not getattr(a, "identify", False)
                and not getattr(a, "end_to_end", False)):
            print(f"depverdict: {_flag} is read by --identify and "
                  f"--end-to-end, and by no other action. Nothing was "
                  f"done. Pass it to one of those; for the decision loop, "
                  f"run --identify with it and --out-dir, then --improve "
                  f"on the copy it writes.", file=sys.stderr)
            return 2
    # `--r-free-max-rise` is the decision loop's bar, read by --improve and
    # --end-to-end. Elsewhere it would be accepted and have no effect, so
    # it is refused, as `--decline` is. Zero is a value, so the test is
    # against None.
    if (getattr(a, "r_free_max_rise", None) is not None
            and not getattr(a, "improve", False)
            and not getattr(a, "end_to_end", False)):
        print("depverdict: --r-free-max-rise is the decision loop's bar on "
              "R-free against the run's input, read by --improve and "
              "--end-to-end, and by no other action. Nothing was done. "
              "Pass it to one of those.", file=sys.stderr)
        return 2
    # `--free-set` is the decision loop's choice of test set, read by
    # --improve and --end-to-end. Elsewhere it would be accepted and have
    # no effect, so it is refused, as `--r-free-max-rise` is.
    if (getattr(a, "free_set", None) is not None
            and not getattr(a, "improve", False)
            and not getattr(a, "end_to_end", False)):
        print("depverdict: --free-set is the decision loop's choice of test "
              "set, read by --improve and --end-to-end, and by no other "
              "action. Nothing was done. Pass it to one of those.",
              file=sys.stderr)
        return 2
    _chosen = sorted(k for k, v in _ACTIONS.items() if v)
    if len(_chosen) > 1:
        print(f"depverdict: {', '.join(_chosen)} are separate actions and "
              f"only one runs per invocation. Nothing was done. Run them in "
              f"sequence, passing the output of one to the next where that "
              f"is what you want.", file=sys.stderr)
        return 2

    from . import setup_cmd
    if a.aggregate:
        from .aggregate import aggregate, text as agg_text
        # An absent directory is refused rather than summarised, so that
        # a summary over nothing cannot read as a directory of reports
        # in which nothing fired.
        _dir = pathlib.Path(a.aggregate).expanduser()
        if not _dir.is_dir():
            print(f"depverdict: {a.aggregate} is not a directory, so no "
                  f"report was read and nothing was summarised. Give "
                  f"--aggregate the directory the reports were written "
                  f"to.", file=sys.stderr)
            return 2
        res = aggregate(a.aggregate)
        print(json.dumps(res, indent=2) if a.json else agg_text(res))
        # An empty directory is a legitimate state. It is reported with
        # the could-not-run status rather than success, so that a caller
        # chaining an action to this can tell it from a summary over
        # reports that all passed.
        _n = res.get("reports") or res.get("n_reports") or 0
        if isinstance(_n, (list, tuple, dict)):
            _n = len(_n)
        if not _n:
            print(f"depverdict: no report was found in {a.aggregate}, so "
                  f"the summary above is over nothing.", file=sys.stderr)
            return 2
        return 0
    if getattr(a, "compare_reports", None):
        from .diagnose import report_issues as _ri
        try:
            got = _ri.series(a.compare_reports)
        except Exception as e:                               # noqa: BLE001
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(got, indent=2, default=str))
        else:
            for label, c in (("latest against previous",
                              got["latest_against_previous"]),
                             ("latest against input",
                              got["latest_against_input"])):
                print(f"{label}: {c['round']}. {c['why']}")
                for cls, row in (c.get("by_class") or {}).items():
                    if not row.get("compared"):
                        print(f"  {cls:15s} not compared: {row['why']}")
                    elif row["before"] or row["after"]:
                        print(f"  {cls:15s} {row['before']:4d} -> "
                              f"{row['after']:4d}   cleared "
                              f"{row['cleared']}, remaining "
                              f"{row['remaining']}, new {row['new']}")
            print(f"saturated: {got['saturated']}. {got['saturation_why']}")
            last = got["latest_against_previous"]
            for k in ("new", "remaining"):
                rows = last.get(k) or []
                print(f"\n{k.upper()} in the latest report ({len(rows)}):")
                for x in rows:
                    print(f"  {x['class']:15s} {x['where']}  {x['detail']}")
            print(f"\nWHAT THIS DOES NOT ESTABLISH: "
                  f"{got['what_this_does_not_establish']}")
        return 2 if got["saturated"] is None else 0
    if a.doctor:
        return setup_cmd.doctor(as_json=a.json)
    if a.register:
        return setup_cmd.register(write=a.write)
    if a.brief:
        return setup_cmd.brief(a.model, a.sf, ",".join(a.notes))
    if not a.model:
        ap.error("a model file is required (or use --doctor / --register / --brief)")

    if getattr(a, "what_would_be_sent", False):
        from . import fetch_report as _fr
        plan = _fr.what_would_be_sent(a.model, a.sf or "", a.maps or "")
        if a.json:
            print(json.dumps(plan, indent=2))
            return 0
        print(f"--fetch-report would send {plan['file_count']} file(s) "
              f"to {plan['destination']}:")
        for k in ("model", "structure_factors", "maps"):
            if plan[k]:
                print(f"  {k:18s} {plan[k]}")
        print(f"\n{plan['note']}")
        av = _fr.available()
        if av["usable"]:
            print(f"\nthe fetcher is available: {av['program']}")
        else:
            print(f"\nNOT AVAILABLE here: {av['why']}")
        print(f"\nto permit the transfer, add "
              f"--{_fr.CONSENT_ARG.replace('_', '-')}")
        return 0

    if getattr(a, "end_to_end", False):
        from . import endtoend as _e2e
        from . import fetch_report as _fr
        # A component the user names, as for --identify.
        _named_ids = {}
        for _item in (getattr(a, "ligand_identity", None) or []):
            _w, _sep, _c = str(_item).partition("=")
            if not _sep or not _w.strip() or not _c.strip():
                print(f"depverdict: --ligand-identity takes "
                      f"CHAIN/SEQID=CODE, given {_item!r}", file=sys.stderr)
                return 2
            _named_ids[_w.strip()] = _c.strip()
        from .ligand import by_name as _bn
        try:
            _names = _bn.assignments(getattr(a, "ligand_name", None) or [])
        except ValueError as exc:
            print(f"depverdict: --ligand-name: {exc}", file=sys.stderr)
            return 2
        try:
            # The cycle budget is passed to the loop, so the stop reason
            # a run reports belongs to the budget the caller asked for.
            got = _e2e.chain(
                a.model, a.out_dir or ".",
                structure_factors=a.sf or "", maps=a.maps or "",
                notes=list(a.notes or []),
                observation=getattr(a, "observation", None),
                max_cycles=a.max_cycles,
                libin=(getattr(a, "libin", "") or None),
                structural_ions=getattr(a, "structural_ions", None),
                refinement_script=(getattr(a, "refinement_script", "")
                                   or None),
                compare_to=(getattr(a, "compare_to", "") or None),
                report_before=(getattr(a, "valreport", "") or ""),
                ligand_identity=_named_ids or None,
                ligand_name=_names or None,
                # None when not given, which is the default bar.
                r_free_max_rise=getattr(a, "r_free_max_rise", None),
                # None when not given: a file whose two descriptions of
                # its test set differ then stops the chain.
                free_set=getattr(a, "free_set", None),
                # Omitted when not given, so the module's own default
                # stays the single place the default is declared.
                **({} if not getattr(a, "maps_policy", None)
                   else {"maps_policy": a.maps_policy}),
                **{_fr.CONSENT_ARG: bool(
                    getattr(a, _fr.CONSENT_ARG, False))})
        except _fr.UploadRefused as exc:
            print(f"depverdict: REFUSED. {exc}", file=sys.stderr)
            return 1
        except _e2e.ChainRefused as exc:
            print(f"depverdict: {exc}", file=sys.stderr)
            return 1
        if a.json:
            print(json.dumps(got, indent=2))
        else:
            print(f"VERDICT: {got['verdict']}")
            print(f"  {got['why']}")
            # Four questions are answered separately: whether the run
            # completed, whether coordinates moved, whether anything
            # judged the result, and how many reports were obtained. A
            # single headline cannot distinguish a failure from a
            # completed run that changed nothing.
            print(f"\n  execution           : {got.get('execution')}")
            print(f"  coordinates changed : "
                  f"{got.get('coordinates_changed')}")
            print(f"  adjudicated by      : {got.get('adjudicated')}")
            print(f"  reports obtained    : "
                  f"{got.get('reports_obtained')}")
            print(f"\narchive fetches: {got['fetches_performed']} of "
                  f"{got['fetch_bound']} permitted")
            for st in got.get("steps", []):
                print(f"  {st}")
            _bar_said = _cycle_bar.r_free_max_rise_statement(
                (got.get("local_loop") or {}).get("r_free_max_rise"))
            if _bar_said:
                print(f"  {_bar_said}")
            from .orchestrate import driver as _drv_fs
            _free_said = _drv_fs.free_set_statement(
                (got.get("local_loop") or {}).get("free_set"))
            if _free_said:
                print(f"  {_free_said}")
            if (got.get("local_loop") or {}).get("ran"):
                from .orchestrate import questions as _questions
                print()
                for _ln in _questions.summary_lines(
                        got.get("questions_for_the_depositor")):
                    print(_ln)
            arch = got.get("archive")
            if arch:
                print("\nwhat the ARCHIVE measured, worse first:")
                for m in arch["metrics"]:
                    print(f"  {m['direction']:9s} {m['metric']:24s} "
                          f"{m['before']} -> {m['after']}")
                if arch["unreadable"]:
                    print(f"  not readable from both reports: "
                          f"{', '.join(arch['unreadable'])}")
            if got.get("what_this_does_not_establish"):
                print(f"\nWHAT THIS DOES NOT ESTABLISH: "
                      f"{got['what_this_does_not_establish']}")
        # The exit status is the record's own `exit`, which the chain
        # sets from the verdict (`endtoend.EXIT_FOR`) and from the run's
        # execution status, so a caller chaining on the exit code can
        # tell an operational failure from a completed run. `EXIT_FOR`
        # alone is the fallback for a record that carries no `exit`.
        return int(got.get("exit", _e2e.EXIT_FOR.get(
            got["verdict"], 1)))

    if getattr(a, "fetch_report", False):
        from . import fetch_report as _fr
        od = a.out_dir or "."
        try:
            got = _fr.fetch(
                a.model, od, structure_factors=a.sf or "",
                maps=a.maps or "",
                **{_fr.CONSENT_ARG: bool(
                    getattr(a, _fr.CONSENT_ARG, False))})
        except _fr.UploadRefused as exc:
            print(f"depverdict: REFUSED. {exc}", file=sys.stderr)
            return 1
        except _fr.InputNotAccepted as exc:
            print(f"depverdict: {exc}", file=sys.stderr)
            return 1
        except _fr.FetchUnavailable as exc:
            print(f"depverdict: COULD NOT RUN. {exc}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(got, indent=2))
            return 0
        print(f"report written: {got['report_xml']}")
        if got["report_pdf"]:
            print(f"pdf written   : {got['report_pdf']}")
        print(f"sent {got['sent']['file_count']} file(s) via "
              f"{got['program']}")
        print(f"\nnext: depverdict {a.model} --validation-report "
              f"{got['report_xml']} --triage")
        return 0

    if a.omit_site:
        if not a.maps:
            print("depverdict: --omit-site needs --maps, and the map must "
                  "come from a model that NO LONGER contains the "
                  "residue. A map computed with it in will show its "
                  "density whether or not the site is really occupied, "
                  "so the question could not be answered. Nothing was "
                  "read.", file=sys.stderr)
            return 2
        import gemmi as _g
        from .diagnose import density as _D, omit_site as _om
        before, chain, seqid = a.omit_site
        try:
            st_before = _g.read_structure(before)
            st_before.setup_entities()
            st_after = _g.read_structure(a.model)
            st_after.setup_entities()
            st_after.setup_cell_images()
            pos = _om.removed_positions(st_before, str(chain), int(seqid))
            if not pos:
                print(f"depverdict: no residue {chain}/{seqid} in {before}, "
                      f"so there is no site to judge. Nothing was read.",
                      file=sys.stderr)
                return 2
            r = _om.assess_removal(pos, _D.Maps(a.maps), st_after)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=2, default=str) if a.json
              else "\n".join(f"  {k}: {v}" for k, v in r.items()
                              if not isinstance(v, (list, dict))))
        return 0

    if a.improve:
        if not a.out_dir:
            print("depverdict: --improve needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        if not a.sf:
            print("depverdict: --improve needs --sf. Every cycle is judged "
                  "on quantities recomputed from the data, and without "
                  "it nothing could be judged, so nothing is attempted.",
                  file=sys.stderr)
            return 2
        from .orchestrate import driver as _drv, policy as _pol

        # The chooser is the package's own policy. `driver.run` takes it
        # as an argument because a caller may make the decision itself;
        # on the command line the registered policy decides, and each
        # decision row names it under `chosen_by`.
        #
        # `policy.chooser()` wraps `decide_next` and declares its end, so
        # a run that reaches the end of the policy stops on
        # `routes_exhausted`. It keeps the policy's own statement of why
        # nothing was proposed, from `decide`'s `empty_because` or a
        # composed sentence, in `_choose.why`. The server and the
        # end-to-end chain use the same chooser.
        _choose = _pol.chooser()
        _why = _choose.why

        try:
            # The observation choice is passed to the loop. A file
            # stating both amplitudes and intensities makes every
            # internal refinement refuse rather than choose, and without
            # the choice the loop would accept an edit and then stop at
            # `maps_stale` with a changed model it cannot judge.
            res = _drv.run(a.model, _choose, a.out_dir,
                           refinement_script=(getattr(
                               a, "refinement_script", "") or None),
                           compare_to=(getattr(a, "compare_to", "")
                                       or None),
                           reflections=a.sf, maps=a.maps,
                           report=a.valreport,
                           observation=getattr(a, "observation", None),
                           max_cycles=a.max_cycles,
                           structural_ions=getattr(
                               a, "structural_ions", None),
                           # The depositor's restraint dictionary is passed
                           # on, so that a refinement proposed by the loop
                           # has it for a component the monomer library
                           # lacks.
                           libin=(getattr(a, "libin", "") or None),
                           # None when not given, which is the default bar.
                           r_free_max_rise=getattr(a, "r_free_max_rise",
                                                   None),
                           # None when not given: a file whose two
                           # descriptions of its test set differ then
                           # stops the run before anything is written.
                           free_set=getattr(a, "free_set", None))
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except _drv.DecisionRefused as e:
            # A decision refused before execution exits 1. A run that
            # could not be performed exits 2.
            print(f"depverdict: the decision was refused before anything "
                  f"was applied: {e}", file=sys.stderr)
            return 1
        except _drv.DriverError as e:
            print(f"depverdict: the run could not be performed: {e}",
                  file=sys.stderr)
            return 2
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        # The execution state and the exit status come from the table
        # the end-to-end chain reports through, so one stop reason and
        # one list of failed operations exit the same way on both routes.
        from . import endtoend as _e2e
        _status = _e2e.loop_status(res)
        if a.json:
            print(json.dumps({**res, "status": _status}, indent=2,
                             default=str))
        else:
            print(f"stopped: {res.get('stop_reason', 'NOT STATED')}")
            if res.get("stop_detail"):
                print(f"  {res['stop_detail']}")
            if _why.get("because"):
                print(f"  WHY: {_why['because']}")
            _bar_said = _cycle_bar.r_free_max_rise_statement(
                res.get("r_free_max_rise"))
            if _bar_said:
                print(f"  {_bar_said}")
            _free_said = _drv.free_set_statement(res.get("free_set"))
            if _free_said:
                print(f"  {_free_said}")
            print(f"  execution       : {_status['execution']}")
            if _status.get("execution_why"):
                print(f"    {_status['execution_why']}")
            for _f in res.get("operations_failed") or []:
                print(f"  RAISED: cycle {_f.get('iteration')} "
                      f"{_f.get('operation_id')} {_f.get('raised')}: "
                      f"{_f.get('reason')}")
            print(f"  cycles run      : {res.get('cycles_run', 0)}")
            print(f"  cycles accepted : {res.get('cycles_accepted', 0)}")
            print(f"  model changed   : {res.get('model_changed')}")
            for k in ("model_out", "readable_log", "decision_log"):
                if res.get(k):
                    print(f"  {k}: {res[k]}")
            # Where no decision log was written, the reason is printed
            # in its place, so the output accounts for every file the
            # documentation lists.
            if res.get("decision_log_absent_because"):
                print(f"  decision_log: not written. "
                      f"{res['decision_log_absent_because']}")
            from .orchestrate import questions as _questions
            for _ln in _questions.summary_lines(
                    res.get("questions_for_the_depositor")):
                print(f"  {_ln}")
            if res.get("what_this_does_not_establish"):
                print(f"\n  WHAT THIS DOES NOT ESTABLISH: "
                      f"{res['what_this_does_not_establish']}")
        # The exit status is `endtoend.loop_status`'s: `2` where the run
        # could not complete (`operation_failed`, `environment_failed`,
        # `maps_stale`, or a stop reason nobody registered), `3` where it
        # stopped before a
        # verdict of its own or nothing judged its proposals (`budget`,
        # `caller_stopped`, `decision_refused`, `phases_exhausted`,
        # `not_judged`) or carried on past an operation that raised, and
        # `0` for a completed run, `routes_exhausted` among them.
        return int(_status["exit"])

    if a.what_needed:
        from . import needs as _needs
        n = [x.strip() for x in a.notes.split(",")] if isinstance(
            a.notes, str) else list(a.notes or [])
        try:
            r = run(a.model, a.sf, n, maps=a.maps,
                    restraint_dictionaries=(
                        [a.libin] if a.libin else None))
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        d = _needs.needs(r.get("findings") or [])
        print(json.dumps(d, indent=2) if a.json else _needs.text(d))
        return 0

    if a.fix_real_space:
        if not a.maps:
            print("depverdict: --fix-real-space needs --maps. The decision "
                  "is what the density says at each conformation, so "
                  "without a map there is nothing to decide and nothing "
                  "was written.", file=sys.stderr)
            return 2
        if not a.out_dir:
            print("depverdict: --fix-real-space needs --out-dir. Nothing "
                  "is ever written beside an input.", file=sys.stderr)
            return 2
        from .geometry import real_space as _rs
        # The report selects the targets here as it does for
        # --real-space, so the writing form responds to the report's rows
        # and not to every residue carrying a torsion.
        _rs_targets = None
        if a.valreport:
            from .triage.run import flags_from_report
            try:
                _flags, _rd = flags_from_report(str(a.valreport))
            except Exception as exc:                      # noqa: BLE001
                print(f"depverdict: the validation report could not be "
                      f"read: {type(exc).__name__}: {exc}. Nothing was "
                      f"written.", file=sys.stderr)
                return 2
            _rs_targets = {(str(f["chain"]), int(f["resnum"]))
                           for f in _flags
                           if f.get("kind") in ("rotamer", "rsrz")}
            if not _rs_targets:
                print(f"depverdict: {a.valreport} raises no rotamer or "
                      f"real-space outlier, so there is nothing for this "
                      f"route to respond to. Nothing was written.",
                      file=sys.stderr)
                return 0
        try:
            r = _rs.apply_fits(a.model, a.maps, a.out_dir,
                               targets=_rs_targets,
                               min_gain=a.min_gain,
                               molprobity_gate=True)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=2, default=str) if a.json
              else "\n".join(f"  {k}: {v}" for k, v in r.items()
                              if not isinstance(v, (list, dict))))
        return 0

    if a.retarget:
        if not a.out_dir:
            print("depverdict: --retarget-dictionary needs --out-dir. "
                  "Nothing is ever written beside an input.",
                  file=sys.stderr)
            return 2
        from .ligand import retarget as _rt
        from .safety import ReadOnlyGuard, UnsafeDestination, \
            safe_destination
        import os as _os
        _os.makedirs(a.out_dir, exist_ok=True)
        _guard = ReadOnlyGuard()
        for _p in (a.retarget[0], a.retarget[1]):
            _guard.register(_p)
        try:
            out = str(safe_destination(a.out_dir, "retargeted.cif",
                                       _guard))
        except UnsafeDestination as e:
            print(f"depverdict: refusing to write there: {e}",
                  file=sys.stderr)
            return 2
        try:
            r = _rt.retarget(a.retarget[0], a.retarget[1], out)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except AssertionError as e:
            print(f"depverdict: the write did not verify: {e}",
                  file=sys.stderr)
            return 1
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=2, default=str) if a.json
              else "\n".join(f"  {k}: {v}" for k, v in r.items()))
        return 0

    if a.drop_zero_occ:
        # Nothing is written beside an input, so --out-dir is required,
        # as it is for every other write in this tool.
        if not a.out_dir:
            print("depverdict: --drop-zero-occupancy needs --out-dir. "
                  "Nothing is ever written beside an input.",
                  file=sys.stderr)
            return 2
        from .model import drop_zero_occupancy as _dz
        from .safety import ReadOnlyGuard, UnsafeDestination, \
            safe_destination
        import os as _os
        _os.makedirs(a.out_dir, exist_ok=True)
        # Every writer resolves its destination through
        # `safe_destination`. An approved output directory does not
        # protect `directory / name`: an input carrying the fixed output
        # name inside that directory would otherwise be overwritten.
        _guard = ReadOnlyGuard()
        _guard.register(a.model)
        try:
            out = str(safe_destination(a.out_dir,
                                       "zero_occupancy_removed.cif",
                                       _guard))
        except UnsafeDestination as e:
            print(f"depverdict: refusing to write there: {e}",
                  file=sys.stderr)
            return 2
        try:
            r = _dz.apply(a.model, out)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except AssertionError as e:
            # A postcondition failed, so the written file is not what
            # was intended and is not reported as a result.
            print(f"depverdict: the write did not verify: {e}",
                  file=sys.stderr)
            return 1
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(r, indent=2, default=str))
        else:
            if r.get("state") == "NOTHING TO DO":
                print(f"NOTHING TO DO: {r['why']}. "
                      f"{r['n_atoms']} atom(s) examined.")
            else:
                print(f"removed {r['removed']} atom(s) at occupancy 0: "
                      f"{r['n_zero_hydrogen']} hydrogen(s), "
                      f"{r['n_zero_other']} other")
                print(f"  by residue: {r['by_residue']}")
                print(f"  {r['n_atoms']} -> {r['n_atoms_after']} atoms")
                print(f"  {r['verified']}")
                print(f"  R and R-free: {r['fcalc_effect']}")
                print(f"  NOT DONE: {r['not_done']}")
                print(f"  wrote {r['written']}")
        return 0

    if a.waters:
        from .refine.run import review_waters, text as water_text, \
            WaterPruneError
        if a.prune_waters and not a.out_dir:
            print("depverdict: --prune-waters needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        from .safety import UnsafeDestination, WouldModifyInput
        try:
            r = review_waters(a.model, maps=a.maps,
                              validation_report=a.valreport,
                              out_dir=a.out_dir if a.prune_waters else "",
                              remove_review=a.remove_review)
        except (UnsafeDestination, WouldModifyInput) as e:
            # A refusal is printed as a message. `WouldModifyInput` is a
            # RuntimeError, which the (OSError, ValueError) arm below does
            # not catch, so it is caught here. The status is the one this
            # package reserves for a run it could not perform, which
            # distinguishes it from a blocking finding at exit 1.
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        except WaterPruneError as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 1
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=2, default=str) if a.json
              else water_text(r))
        return 0

    if a.refine:
        from .refine import refmac as _refmac
        from .ligand.inventory import LigandLost
        from .safety import (InputCorrupted, UnsafeDestination,
                             WouldModifyInput)
        if not a.sf:
            print("depverdict: --refine needs --sf (the reflection file to "
                  "refine against).", file=sys.stderr)
            return 2
        if not a.out_dir:
            print("depverdict: --refine needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        # The depositor's script, where given: the refinement runs under
        # its protocol lines and the record compares the run with it.
        _script = getattr(a, "refinement_script", "") or ""
        _script_kw = None
        if _script:
            from .refine import protocol as _protocol
            try:
                _script_kw = _protocol.refinement_keywords(
                    _script)["keywords"]
            except (OSError, ValueError) as e:
                print(f"depverdict: --refinement-script could not be read as "
                      f"a refinement protocol, so nothing was refined: {e}",
                      file=sys.stderr)
                return 2
        lost = None
        try:
            res = _refmac.run(a.model, a.sf, a.out_dir, libin=a.libin,
                              ncyc=a.ncyc, observation=a.observation,
                              require_ligands_preserved=not a.allow_ligand_loss,
                              keywords=_script_kw,
                              refinement_script=_script)
        except LigandLost as e:
            # The output files exist and are worth having. The exception
            # carries the result so they can be found, and the exit status
            # carries the refusal.
            lost, res = e, getattr(e, "result", None)
            if res is None:
                print(f"depverdict: {e}", file=sys.stderr)
                return 1
        except InputCorrupted as e:
            # Terminal, and the result is withheld. The outputs may exist,
            # but they were computed from a file that is no longer the file
            # that was registered, so they are not named here. The record is
            # printed as evidence.
            print(f"depverdict: {e}", file=sys.stderr)
            print(json.dumps({"inputs_unchanged": e.record}, indent=2),
                  file=sys.stderr)
            return 1
        except (UnsafeDestination, WouldModifyInput) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 1
        except (_refmac.RefmacNotFound, _refmac.RefmacFailed) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except OSError as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        if a.json:
            out = dict(res)
            out["ligands_refused"] = str(lost) if lost else None
            print(json.dumps(out, indent=2, default=str))
        else:
            print(_refine_text(res, lost))
        if lost:
            return 1
        fsv = res.get("free_set_verdict") or {}
        if not fsv.get("accept", True):
            print(f"\ndepverdict: {fsv.get('reading')}", file=sys.stderr)
            return 1
        return 0

    if a.triage:
        from .triage import triage as _triage
        if not a.valreport:
            print("depverdict: --triage needs --validation-report. Without a "
                  "report there is no flag set to place, and triaging this "
                  "package's own measurement would answer a different "
                  "question.", file=sys.stderr)
            return 2
        try:
            t = _triage(a.model, a.valreport, maps=a.maps or "")
        except Exception as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            # A refusal still prints the ligand-geometry coverage it
            # measured, as the served tool does. The ligand-coverage tables
            # are accounted separately from the outlier lists the refusal
            # concerns, and this denominator is one the PDF alone can
            # supply.
            _cov = getattr(e, "ligand_geometry_coverage", None)
            if _cov is not None:
                from .triage.run import ligand_line as _lig
                print("depverdict: the ligand-geometry coverage WAS measured "
                      "and does not depend on that list:", file=sys.stderr)
                print(f"depverdict: {_lig(_cov)}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(t, indent=2))
            return 0
        print(f"model   {t['model']}")
        # `report_is_preliminary` is three-valued. The PDF states it on
        # its face; the XML carries no such marker, so None is printed
        # as not determined rather than left to read as a full report.
        _prelim = t["report_is_preliminary"]
        print(f"report  {t['report']}"
              + ("  (PRELIMINARY)" if _prelim
                 else ("  (preliminary: NOT DETERMINED)"
                       if _prelim is None else "")))
        print(f"maps    {t['maps'] or 'none supplied'}")
        acc = t["reader_accounting"]
        if acc:
            print("\nflags read, each list checked against the count the "
                  "report states for it:")
            for k, v in acc.items():
                print(f"  {k:14} {str(v['declared']):>4} declared, "
                      f"{v['parsed']:>4} read   {v['state']}")
        else:
            # No accounting is distinct from a clean one. A reader that
            # reconciles nothing has not shown its lists are complete,
            # so the absence is stated rather than printed as an empty
            # table.
            print("\nflags read. NO LIST WAS RECONCILED against a "
                  "declared count:")
            print("  " + (t.get("reader_accounting_absent_because")
                          or "this reader supplied no accounting, so a "
                             "short read would not have been detected"))
        print(f"\n{t['flags_read']} flag(s), every one placed:")
        for k, v in t["counts"].items():
            if v:
                print(f"  {k:24} {v}")
        print(f"\nby flag class:")
        for kind, d in sorted(t["by_flag_class"].items()):
            print(f"  {kind:14} "
                  + ", ".join(f"{n} {o.replace('_', ' ')}"
                              for o, n in sorted(d.items())))
        # The denominators are formatted by `denominator_lines`, which
        # the server also calls, so both surfaces state them
        # identically. The figure over the flags the reader returned is
        # labelled apart from the report-level one, which is UNMEASURED
        # with an XML report.
        print("")
        from .triage.run import denominator_lines as _den
        for _line in _den(t):
            print(_line)
        if t["not_supported_by_data_total"]:
            print(f"\nNOT SUPPORTED BY THE DATA: "
                  f"{t['not_supported_by_data_total']} flag(s), of which "
                  f"{t['not_supported_by_data_on_independent_evidence']} "
                  f"rest on evidence independent of the flag itself.")
            print("  An RSRZ flag is a real-space fit statistic, so a "
                  "density verdict at one restates it rather than\n"
                  "  corroborating it. The independent count is the one to "
                  "read.")
        print(f"\n{t['scope']}")
        return 0

    if getattr(a, "declared_standards", None):
        import json as _json

        from .diagnose import declared_standards as _ds
        _d = _ds.read(str(a.declared_standards))
        if _d.get("state") != "read":
            print(f"depverdict: the report's front matter could not be read: "
                  f"{_d.get('why')}", file=sys.stderr)
            return 2
        _c = _ds.compare_with_local(_d)
        if a.json:
            # The exit status is the same in both output formats: 1 where a
            # declared standard differs from what is installed.
            print(_json.dumps({"declared": _d, "comparison": _c}, indent=2))
            return 1 if _c["mismatches"] else 0
        print("The standards this report DECLARES on its first page:\n")
        for k, v in _d["declared"].items():
            print(f"  {k:<32}{v}")
        print("\nAgainst what is installed here:\n")
        for r in _c["rows"]:
            mark = {True: "agrees", False: "DIFFERS",
                    None: "noted"}[r["agrees"]]
            print(f"  {r['standard']:<28}{mark}")
            print(f"      archive: {r['archive']}")
            print(f"      here:    {r['local']}")
            print(f"      {r['why']}")
        print("\nWHAT THIS DOES NOT CHECK: that the declared standard is "
              "the one a refinement here actually used. It reports what the "
              "archive used and what is installed, and the refinement's own "
              "library is named in its log.")
        return 1 if _c["mismatches"] else 0

    if getattr(a, "archive_geometry", False):
        import json as _json

        from .diagnose import archive_geometry as _ag
        _r = _ag.assess(str(a.model), a.libin or "")
        if a.json:
            # `not_assessed` exits 2 in both output formats. That is the
            # status this package reserves for a run it could not perform,
            # and it keeps an absent Phenix installation distinct from a
            # BLOCKER, which exits 1.
            print(_json.dumps(_r, indent=2, default=str))
            if _r.get("state") == "not_assessed":
                return 2
            return 0 if _r.get("state") == "clean" else 1
        if _r.get("state") == "not_assessed":
            print(f"depverdict: standard geometry was NOT assessed: "
                  f"{_r.get('why')}", file=sys.stderr)
            return 2
        print(f"standard geometry, measured with the archive's own "
              f"instrument\n")
        print(f"  above the archive's bar of {_ag.ARCHIVE_BAR}: "
              f"{len(_r['above_bar'])}")
        for row in _r["above_bar"]:
            print(f"      {row['chain']}/{row['resname']}{row['resnum']:<6}"
                  f"{'-'.join(row['atoms']):<14}{row['sigmas']:.1f} sigma   "
                  f"ideal {row['ideal']}   conformation-dependent="
                  f"{row['conformation_dependent']}")
        print(f"\n  between {_ag.NEAR_BAR} and {_ag.ARCHIVE_BAR}, which NO "
              f"validation report shows you: {len(_r['near_bar_rows'])}")
        for row in _r["near_bar_rows"]:
            print(f"      {row['chain']}/{row['resname']}{row['resnum']:<6}"
                  f"{'-'.join(row['atoms']):<14}{row['sigmas']:.1f} sigma")
        print(f"\n  clashscore {_r.get('clashscore')}   rotamer outliers "
              f"{_r.get('rotamer_outliers')}   MolProbity score "
              f"{_r.get('molprobity_score')}")
        print(f"\n  DO: {_r['decision']['do']}")
        return 0 if _r["state"] == "clean" else 1

    if getattr(a, "build_package", ""):
        # The package is written only if the refusals pass. `build` runs
        # the same conditions `--check-delivery` reports and raises
        # `DeliveryRefused` rather than writing, so a package that
        # exists on disk has passed them.
        from . import deliver as _dlv
        if not a.model:
            print("depverdict: --build-package needs a model.",
                  file=sys.stderr)
            return 2
        # The arguments are read under the names --check-delivery uses.
        # `a.libin` is the attribute the parser stores the restraint
        # dictionary under. Only names the parser defines are read,
        # because a `getattr` default would turn a misnamed one into an
        # absent argument.
        #
        # No flag relaxes the refusals here. `require_geometry` stays
        # true and no blocker is authorised: a package is the artefact a
        # depositor receives, so the surface that writes it carries no
        # way to waive the conditions. --check-delivery reports what was
        # refused.
        try:
            _res = _dlv.build(
                model=a.model, out_zip=a.build_package,
                structure_factors=a.sf or "",
                restraint_dictionary=a.libin or "",
                what_changed=getattr(a, "what_changed", "") or "",
                notes=list(a.notes or []),
                require_geometry=True)
        except _dlv.DeliveryRefused as exc:
            print(f"depverdict: nothing was written. {exc}",
                  file=sys.stderr)
            return 1
        except OSError as exc:
            print(f"depverdict: the package could not be written: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(_res, indent=2) if a.json
              else f"wrote {a.build_package}")
        return 0

    if getattr(a, "check_delivery", False):
        import json as _json

        from . import deliver as _dl
        try:
            _m = _dl.check_before_delivery(
                str(a.model), structure_factors=a.sf or "",
                restraint_dictionary=a.libin or "",
                deposited_model=getattr(a, "deposited_model", "") or "",
                maps_path=str(getattr(a, "maps", "") or ""),
                unmerged=getattr(a, "unmerged", "") or "",
                refinement_script=getattr(a, "refinement_script", "")
                or "",
                maps_model=getattr(a, "maps_model", "") or "",
                declined_inputs=tuple(getattr(a, "decline", []) or ()),
                intended_component=getattr(a, "intended_component", "")
                or "",
                notes=list(a.notes or []))
        except _dl.DeliveryRefused as _e:
            if a.json:
                print(_json.dumps(_e.manifest, indent=2, default=str))
            else:
                print("REFUSED. This package must not be sent as it "
                      "stands:\n", file=sys.stderr)
                for _r2 in _e.manifest["refusals"]:
                    print(f"  - {_r2}", file=sys.stderr)
            return 1
        if a.json:
            print(_json.dumps(_m, indent=2, default=str))
        else:
            print("every check that gates a delivery passed")
            # What this package changed against the deposited model is
            # printed in the text output as well as carried in the JSON.
            if _m.get("unintended_change_summary"):
                print()
                print("what this package changed, against the "
                      "deposited model:")
                for _ln in _m["unintended_change_summary"].splitlines():
                    print(f"  {_ln}")
                print()
            for _k in _m.get("not_assessed", []):
                print(f"  NOT ASSESSED: {_k}")
            for _w in _m["what_this_does_not_establish"]:
                print(f"  this does not establish: {_w}")
        return 0

    if getattr(a, "real_space", False):
        import json as _json

        from .diagnose import density as _D
        from .geometry import library as _lib, real_space as _rs
        if not a.maps:
            print("depverdict: --real-space needs --maps. The whole decision "
                  "is what the density says at each conformation, and "
                  "without a map there is nothing to score. Nothing was "
                  "read.", file=sys.stderr)
            return 2
        import gemmi as _g
        _st = _g.read_structure(str(a.model))
        _st.setup_entities()
        _st.setup_cell_images()
        _maps = _D.Maps(str(a.maps))
        _maps.assert_matches_model(_st)
        _L = _lib.restraints({r.name for ch in _st[0] for r in ch})

        # The report selects the targets where one is given, as it does
        # for the covalent route. Without one every residue carrying a
        # torsion is a target, which is a different and much larger
        # question, and the output states which it answered.
        want = None
        if a.valreport:
            from .triage.run import flags_from_report
            try:
                _flags, _rd = flags_from_report(str(a.valreport))
            except Exception as exc:                      # noqa: BLE001
                print(f"depverdict: the validation report could not be "
                      f"read: {type(exc).__name__}: {exc}. Nothing was "
                      f"measured.", file=sys.stderr)
                return 2
            want = {(str(f["chain"]), int(f["resnum"])) for f in _flags
                    if f.get("kind") in ("rotamer", "rsrz")}
            print(f"targets from {pathlib.Path(a.valreport).name}: "
                  f"{len(want)} residue(s) the report flags as a rotamer "
                  f"or real-space outlier")
        else:
            print("no --validation-report given, so every residue "
                  "carrying a side-chain torsion is a target. That is a "
                  "different question from responding to a report, and a "
                  "larger one.")

        rows = []
        for ch in _st[0]:
            for res in ch:
                if want is not None and (ch.name, res.seqid.num) not in want:
                    continue
                comp = _L.get(res.name)
                if comp is None:
                    continue
                r = _rs.refine_residue(_st, res, comp.rt, _maps,
                                       chain_name=ch.name,
                                       seqid=res.seqid.num)
                if r.get("weakest_before") is None:
                    continue
                rows.append(r)
        gain = [r for r in rows if r.get("applied")]
        print(f"\n{'residue':>12} {'comp':<5} {'weakest':>16} "
              f"{'moved':>8}  verdict")
        for r in sorted(rows, key=lambda x: -(x.get("gain_sigma") or 0)):
            print(f"{r['chain']}/{r['seqid']:<9} {r['comp']:<5} "
                  f"{r['weakest_before']:>6.2f} ->{r['weakest_after']:>6.2f} "
                  f"{r['largest_torsion_change_deg']:>7.1f}d  "
                  f"{'would improve' if r.get('applied') else 'under the bar'}")
        print(f"\n{len(gain)} of {len(rows)} side chain(s) gain at least "
              f"{_rs.MIN_GAIN_SIGMA} sigma on their weakest atom by "
              f"rotating torsions alone.")
        print("Only torsions move, so bond lengths and angles are "
              "preserved to the coordinate file's own three decimals: "
              "measured over one structure's refits, the largest change "
              "was 0.000882 A and no restraint crossed |Z| 4 or 5. NOTHING "
              "WAS WRITTEN: this reports what the map says and applies "
              "nothing.")
        print("WHAT THIS DOES NOT ESTABLISH: that a conformation it "
              "prefers is correct, nor that moving it would lower a "
              "report's real-space score, which is computed over the "
              "whole residue including backbone this does not move.")
        if a.out_dir:
            _d = pathlib.Path(a.out_dir)
            _d.mkdir(parents=True, exist_ok=True)
            _p = _d / "real_space.json"
            _p.write_text(_json.dumps(
                {"model": str(a.model), "maps": str(a.maps),
                 "targets_from_report": bool(want),
                 "n_measured": len(rows), "n_would_improve": len(gain),
                 "min_gain_sigma": _rs.MIN_GAIN_SIGMA,
                 "window_deg": _rs.WINDOW_DEG, "step_deg": _rs.STEP_DEG,
                 "residues": rows}, indent=1, default=str) + "\n")
            print(f"record {_p}")
        return 0

    if a.rotamers or a.fix_rotamers:
        import json as _json
        from .geometry import rotamer as _rota, fix as _rfix
        if not a.maps:
            print("depverdict: --rotamers needs --maps. The decision rests on "
                  "what the density says at each copy of a flagged residue, "
                  "and without a map there is nothing to compare. Nothing "
                  "was read.", file=sys.stderr)
            return 2
        # The report can select the targets, as it does for the covalent
        # route. Otherwise the selector is the local evaluator's own
        # outlier list, which is a superset of what a report raises and
        # answers a different question from "respond to this report".
        # The output names the list a result rests on.
        flags = None
        if a.valreport:
            from .triage.run import flags_from_report
            try:
                rows, _acct = flags_from_report(a.valreport)
            except Exception as e:                          # noqa: BLE001
                print(f"depverdict: the validation report could not be read: "
                      f"{type(e).__name__}: {e}", file=sys.stderr)
                return 2
            flags = [(r["chain"], int(r["resnum"]), r.get("icode", ""), "",
                      r["resname"])
                     for r in rows if r["kind"] == "rotamer"]
            if not flags:
                print(f"depverdict: {a.valreport} raises no non-rotameric "
                      f"side chain, so there is nothing for this route to "
                      f"respond to. Nothing was read.", file=sys.stderr)
                return 0
        try:
            res = _rota.propose(a.model, a.maps, flags=flags)
        except _rota.EvaluatorFailed as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        except ValueError as e:
            # The map/model pairing guard raises this. A map of another
            # crystal returns a value at every atom and no error, so the
            # refusal is the result.
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        # `--json` emits exactly one document. The payload is assembled
        # here and printed once, at the end of whichever path runs, and
        # the prose below is printed only in the text form.
        doc = {"proposal": res,
               "targets_from": (a.valreport if flags is not None
                                else "the local evaluator's own outliers")}
        if not a.json:
            print(f"rotamer decisions for {a.model}")
            print(f"  evaluator  {res['evaluator']}, entered via "
                  f"{res['ccp4_entry']}")
            print(f"  targets    "
                  + (f"the {len(flags)} non-rotameric side chain(s) "
                     f"{a.valreport} raises" if flags is not None
                     else "every outlier the local evaluator finds, which "
                          "is a superset of what a report raises"))
            print(f"  {res['chains_in_model']} chain(s), "
                  f"{res['outlier_chain_residues']} flagged chain-residue(s)")
            print()
            for row in res["accounting"]:
                tag = (f"{row.get('chain', '?')} {row['seqid']}"
                       f"{row.get('icode', '') or ''} {row['comp']}")
                print(f"  {tag:<16s} {row['case']}")
                print(f"    {row['why']}")
            print()
            print(f"  cases: {_json.dumps(res['cases'])}")
            print(f"  every flagged chain-residue carries exactly one case: "
                  f"{res['accounting_covers_every_considered_flag']} "
                  f"({res['accounting_entries']} entry(ies) for "
                  f"{res['considered_chain_residues']} flag(s))")
            print(f"\n  WHAT THIS DOES NOT ESTABLISH: {res['what_this_does_not_establish']}")
        if not a.fix_rotamers:
            if a.json:
                print(_json.dumps(doc, indent=1, sort_keys=True))
            elif res["operations"]:
                print(f"\nNothing was written. Apply with --fix-rotamers "
                      f"--out-dir DIR.")
            return 0
        if not res["operations"]:
            doc["applied"] = None
            doc["why_nothing_was_applied"] = (
                "the decision abstained on every flagged torsion. This is "
                "not a failure and it is not a pass; the condition each "
                "flag failed is in the accounting.")
            if a.json:
                print(_json.dumps(doc, indent=1, sort_keys=True))
            else:
                print("\nNothing to apply: the decision abstained on every "
                      "flagged torsion. This is not a failure and it is not "
                      "a pass; the condition each flag failed is above.")
            return 0
        if not a.out_dir:
            print("depverdict: --fix-rotamers needs --out-dir. Nothing is "
                  "ever written beside an input.", file=sys.stderr)
            return 2
        # The writer is given the map the decision was made from. This
        # route refuses to propose without --maps, and the writer
        # measures each accepted operation against that map at the
        # operation's new coordinates.
        out = _rfix.apply(a.model, res["operations"], a.out_dir,
                          "rotamers_corrected.cif", sf=a.maps)
        doc["applied"] = out
        if not a.json:
            print(f"\nwrote {out['output']}")
            print(f"  {len(out['operations_applied'])} applied, "
                  f"{len(out['operations_declined'])} declined, "
                  f"{out['atoms_moved']} atom(s) moved")
            print(f"  restraint library {out['outliers_before']} -> "
                  f"{out['outliers_after']} over "
                  f"{out['restraints_evaluated']} restraint(s)")
            for d in out["operations_declined"]:
                print(f"  DECLINED {d.get('chain')} {d.get('seqid')}: "
                      f"{d.get('declined')}")
        # The evaluator is run on the written model. The preceding steps
        # can agree with one another and still be wrong; this applies
        # the criterion the depositor is judged on to the file that was
        # produced.
        try:
            after = _rota.evaluate(out["output"])["rows"]
            before = _rota.evaluate(a.model)["rows"]
        except _rota.EvaluatorFailed as e:
            doc["evaluator_on_the_written_model"] = None
            doc["why_no_verdict"] = str(e)
            if a.json:
                print(_json.dumps(doc, indent=1, sort_keys=True))
            else:
                print(f"\n  the evaluator could not be re-run on the "
                      f"written model, so NOTHING here says a flag "
                      f"cleared: {e}")
            # NOT A PASS. The written model carries no evaluator
            # verdict, so the run exits 2.
            return 2
        ob = {k for k, v in before.items() if v["outlier"]}
        oa = {k for k, v in after.items() if v["outlier"]}
        doc["evaluator_on_the_written_model"] = {
            "outliers_before": len(ob), "outliers_after": len(oa),
            "cleared": sorted("/".join(str(x) for x in k)
                              for k in (ob - oa)),
            "new": sorted("/".join(str(x) for x in k) for k in (oa - ob)),
            "what_this_is": (
                "the same program the archive's pipeline uses, on a "
                "different build. A validation report is the authority."),
        }
        if a.json:
            print(_json.dumps(doc, indent=1, sort_keys=True))
        else:
            print(f"\n  evaluator on the written model: "
                  f"{len(ob)} outlier(s) -> {len(oa)}")
            print(f"    cleared     {sorted('/'.join(str(x) for x in k) for k in (ob - oa))}")
            print(f"    NEW         {sorted('/'.join(str(x) for x in k) for k in (oa - ob))}")
            print("    This is the same program the archive's pipeline "
                  "uses, on a different build. A validation report is the "
                  "authority.")
        # A new outlier on the written model exits 1, as `--fix-ligands`
        # does on its equivalent, so a caller chaining on the status
        # does not promote a model the evaluator faults. The same status
        # covers an accounting short of its flags, in which case the
        # case distribution above describes a subset.
        new_outliers = sorted(oa - ob)
        short = not res["accounting_covers_every_considered_flag"]
        if new_outliers:
            print(f"\ndepverdict: the written model carries "
                  f"{len(new_outliers)} outlier(s) the input did not. The "
                  f"file is kept so it can be inspected, and the inputs are "
                  f"unchanged.", file=sys.stderr)
        if short:
            print(f"depverdict: {res['accounting_entries']} accounting "
                  f"entry(ies) for {res['considered_chain_residues']} "
                  f"flag(s), so the case distribution above describes a "
                  f"subset of them.", file=sys.stderr)
        return 1 if (new_outliers or short) else 0

    if a.geometry or a.fix_geometry:
        import json as _json
        import gemmi
        from .geometry import fix as _gfix, library as _glib
        from .geometry import measure as _gmeas
        try:
            _glib.chosen()
        except _glib.LibraryUnavailable as e:
            # NOT A PASS. Without a library there is no ideal value and no
            # standard deviation, so nothing can be measured or proposed,
            # and the run exits 2.
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        st = gemmi.read_structure(a.model)
        st.setup_entities()
        m = _gmeas.measure(st)

        # The list that selects the targets is a choice, and the output
        # names it. The library decides what is an outlier by its own
        # standard deviations, which are tighter than a report's; the
        # report decides by what the archive flagged. The two differ, so
        # a result is reproducible only with the list stated.
        target_source = "the restraint library's own measurement"
        report_targets = None
        if a.targets_from_report:
            if not a.valreport:
                print("depverdict: --targets-from-report needs "
                      "--validation-report. Nothing was proposed.",
                      file=sys.stderr)
                return 2
            targets, report_targets = _gfix.targets_from_report(
                a.valreport, st)
            ops = _gfix.propose(targets, st=st,
                                zone_refinement=bool(a.sf)
                                and not a.geometry_only)
            target_source = f"the validation report {a.valreport}"
        else:
            ops = _gfix.propose(m["outliers"], st=st,
                                zone_refinement=bool(a.sf)
                                and not a.geometry_only)
        if not a.fix_geometry:
            if a.json:
                print(json.dumps({**m, "proposed_operations": ops,
                                  "targets_selected_by": target_source,
                                  "report_target_accounting": report_targets},
                                 indent=2))
            else:
                lib = m["library"]
                print(f"targets from      {target_source}")
                if report_targets is not None:
                    rt = report_targets
                    print(f"                   {rt['rows_read']} row(s) in "
                          f"the correctable classes, {rt['converted']} "
                          f"converted")
                    for k, what in (
                            ("skipped_residue_not_in_model",
                             "residue absent from the model"),
                            ("skipped_alternate_conformation",
                             "residue modelled in more than one conformer, "
                             "which a report row cannot name"),
                            ("planarity_as_whole_component",
                             "planarity row, idealised as a whole "
                             "component because the row names a group")):
                        if rt[k]:
                            print(f"                   {rt[k]} {what}")
                print(f"restraint library  {lib['path']}")
                print(f"                   {lib['components']} component(s), "
                      f"selected by {lib['source']}")
                print(f"residues examined  {m['residues_examined']}")
                print(f"restraints read    "
                      f"{m['restraints_evaluated']} evaluated, "
                      + ", ".join(f"{v} skipped ({k.replace('_', ' ')})"
                                  for k, v in
                                  m["restraints_skipped"].items() if v))
                c = m["counts"]
                print(f"\noutliers           "
                      f"{c['bond_outliers']} bond, "
                      f"{c['angle_outliers']} angle, "
                      f"{c['plane_outliers']} planarity")
                bd = m["bond_deviation_angstroms"]
                print(f"bond deviation     median {bd['p50']} A, "
                      f"99th centile {bd['p99']} A, max {bd['max']} A; "
                      f"{bd['over_0.10A']} past 0.10 A")
                print(f"\n{len(ops)} operation(s) proposed:")
                for o in ops[:40]:
                    print(f"  {o['op']:9} {o['chain']}/{o['seqid']}"
                          f"{o.get('icode') or ''} "
                          f"{'-'.join(o['atoms']) if o.get('atoms') else 'whole group'}"
                          f"  {o.get('because', '')}")
                if len(ops) > 40:
                    print(f"  ... and {len(ops) - 40} more; use --json for "
                          f"the list")
                # The closing advice depends on which list selected the
                # targets, so it describes this run: the library's note
                # where the library selected them, and the contrast between
                # the two lists where the report did.
                if report_targets is None:
                    print(f"\n{m['counts_are_not_a_report']}")
                else:
                    print("\nThe counts above are the LIBRARY's and the "
                          "operations are the REPORT's. The library's "
                          "standard deviations are tighter than the "
                          "archive's, so the outlier counts printed here "
                          "will not match the row counts the report "
                          "declares; the library supplied only the value "
                          "to move toward.")
                print("\nNothing was written. Apply with --fix-geometry "
                      "--out-dir DIR, which accepts or declines each "
                      "operation on its own evidence.")
            return 0

        if not a.out_dir:
            print("depverdict: --fix-geometry needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        if a.fix_geometry != "-":
            try:
                given = _json.loads(pathlib.Path(a.fix_geometry).read_text())
            except Exception as e:
                print(f"depverdict: could not read {a.fix_geometry}: {e}",
                      file=sys.stderr)
                return 2
            ops = (given.get("operations", [])
                   if isinstance(given, dict) else given)
        try:
            rec = _gfix.apply(a.model, ops, a.out_dir, sf=a.sf or "",
                              geometry_only=bool(a.geometry_only))
        except Exception as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(rec, indent=2))
        else:
            print(f"wrote {rec['output']}")
            print(f"record {rec['record']}")
            print(f"\n{len(rec['operations_applied'])} applied, "
                  f"{len(rec['operations_declined'])} declined, "
                  f"{rec['atoms_moved']} atom(s) moved")
            b, af = rec["outliers_before"], rec["outliers_after"]
            for k in ("bond_outliers", "angle_outliers", "plane_outliers"):
                print(f"  {k.replace('_', ' '):18} {b[k]} -> {af[k]}")
            if rec["operations_declined"]:
                print("\nDECLINED, each with the measurement that declined "
                      "it:")
                for d in rec["operations_declined"][:20]:
                    print(f"  {d['op']:9} {d.get('chain')}/{d.get('seqid')} "
                          f"{'-'.join(d['atoms']) if d.get('atoms') else ''}")
                    print(f"      {d.get('declined')}")
                    if d.get("identity_in_question"):
                        print(f"      {d['identity_in_question']}")
                if len(rec["operations_declined"]) > 20:
                    print(f"  ... and {len(rec['operations_declined']) - 20} "
                          f"more; use --json")
            for line in _gfix.zone_report_lines(rec):
                print(line)
            print(f"\ninputs unchanged: "
                  f"{rec['inputs_unchanged']['intact']}")
            print(f"\n{rec['scope']}")
        return 0

    if getattr(a, "identify", False):
        from .ligand import identify as _ident
        try:
            _named = {}
            for _item in (getattr(a, "ligand_identity", None) or []):
                _w, _sep, _c = str(_item).partition("=")
                if not _sep or not _w.strip() or not _c.strip():
                    print(f"depverdict: --ligand-identity takes "
                          f"CHAIN/SEQID=CODE, given {_item!r}",
                          file=sys.stderr)
                    return 2
                _named[_w.strip()] = _c.strip()
            from .ligand import by_name as _bn
            _names = _bn.assignments(getattr(a, "ligand_name", None) or [])
            got = _ident.advise(a.model, apply_to=(a.out_dir or None),
                                supplied=_named or None,
                                names=_names or None)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except Exception as e:                               # noqa: BLE001
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(got, indent=2, default=str))
        else:
            for _line in _bn.describe(got.get("by_name")):
                print(_line)
            print(f"{len(got['proposals'])} correction(s) proposed, "
                  f"{len(got['undecided'])} component(s) not decided")
            for h in got.get("stereochemistry") or []:
                if not h.get("assessed"):
                    print(f"  {h['where']} {h['code']}: stereochemistry "
                          f"not assessed: {h.get('why')}")
                elif h.get("differ_at"):
                    print(f"  {h['where']} {h['code']}: "
                          + (h.get("reading") or (
                              f"hand differs from {h['compared_with']} at "
                              f"{', '.join(h['differ_at'])}")))
                elif h.get("planar_in_model"):
                    print(f"  {h['where']} {h['code']}: "
                          + str(h.get("planar_reading") or (
                              f"planar at "
                              f"{', '.join(h['planar_in_model'])}")))
                elif not h.get("n_centres"):
                    print(f"  {h['where']} {h['code']}: no declared "
                          f"stereocentre to judge"
                          + (f" ({len(h['not_judged'])} declared and not "
                             f"judged)" if h.get("not_judged") else ""))
                else:
                    print(f"  {h['where']} {h['code']}: hand agrees with "
                          f"{h['compared_with']} at all {h['n_centres']} "
                          f"judged centre(s)"
                          + (f"; {len(h['not_judged'])} declared and not "
                             f"judged" if h.get("not_judged") else ""))
            for q in got["proposals"]:
                print(f"  {q['chain']}/{q['seqid']}: {q['from']} -> "
                      f"{q['to']} (separated by {q.get('separated_by')})"
                      + (f"; NOT APPLIED: {q['not_applied_because']}"
                         if q.get("not_applied_because") else ""))
            for u in got["undecided"]:
                print(f"  {u['chain']}/{u['seqid']}: {u['declared']} not "
                      f"decided; candidates {u['candidates']}")
            if got.get("applied"):
                print(f"wrote {got['applied']}")
            elif a.out_dir:
                print(("identification of the other components wrote "
                       "nothing: " if got.get("by_name") else
                       "nothing was written: ")
                      + got.get("not_applied_because",
                                "no correction was proposed"))
            print(f"\nWHAT THIS DOES NOT ESTABLISH: "
                  f"{got['what_this_does_not_establish']}")
        return _bn.status(got.get("by_name"))

    if a.fix_ligands:
        import json as _json
        from .ligand import edit as _edit
        if not a.out_dir:
            print("depverdict: --fix-ligands needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        try:
            ops = _json.loads(pathlib.Path(a.fix_ligands).read_text())
        except Exception as e:
            print(f"depverdict: could not read {a.fix_ligands}: {e}",
                  file=sys.stderr)
            return 2
        if isinstance(ops, dict):
            ops = ops.get("operations", [])
        try:
            rec = _edit.apply(a.model, ops, a.out_dir)
        except Exception as e:
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(rec, indent=2))
        else:
            print(f"wrote {rec['output']}")
            print(f"record {rec['record']}")
            for n in rec["notes"]:
                print(f"  {n}")
            dd = rec["ligand_diff"]
            if dd.get("losses_were_requested") \
                    and dd.get("renames_were_requested"):
                print(f"\nligands: {dd['n_instances_before']} -> "
                      f"{dd['n_instances_after']} instance(s), "
                      f"{dd['n_heavy_atoms_before']} -> "
                      f"{dd['n_heavy_atoms_after']} heavy atoms; "
                      f"every loss and renaming was one you asked for")
            if not dd.get("losses_were_requested"):
                print(f"\nUNEXPECTED LIGAND LOSS, which you did not ask for: "
                      f"{dd.get('unexpected_losses')} "
                      f"{dd.get('unexpected_atom_losses')}")
            if not dd.get("renames_were_requested"):
                print(f"\nUNEXPECTED LIGAND RENAMING, which you did not ask "
                      f"for: {dd.get('unexpected_renames')}")
            print(f"inputs unmodified: {rec['inputs_unchanged']['intact']}")
            print("\n" + rec["what_this_is_not"])
        # The exit status is computed from the record, so the text and
        # --json transports cannot disagree. An unexpected ligand loss
        # or renaming is the outcome this operation exists to prevent,
        # and it exits 1.
        if not (rec["ligand_diff"].get("losses_were_requested")
                and rec["ligand_diff"].get("renames_were_requested")):
            print("depverdict: ligand atoms were lost or renamed that you did "
                  "not ask to change. The written file is kept so it can be "
                  "inspected, and the inputs are unchanged.",
                  file=sys.stderr)
            return 1
        return 0

    if a.ligands:
        from .ligand import report as _ligrep
        try:
            out = _ligrep.full_report(a.model, maps=a.maps,
                                      smiles=a.expect_smiles,
                                      expect_code=a.expect_code,
                                      ligand=a.ligand,
                                      expect_heavy_atoms=a.expect_heavy_atoms,
                                      restraint_dictionary=a.libin or "")
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except OSError as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        print(json.dumps(out, indent=2) if a.json else _ligrep.text(out))
        return 1 if out.get("blockers") else 0

    if a.paired:
        from .refine import paired as _paired
        if not a.model or not a.sf:
            print("depverdict: --paired-refinement needs a model and --sf.",
                  file=sys.stderr)
            return 2
        if not a.out_dir:
            print("depverdict: --paired-refinement needs --out-dir. Nothing "
                  "is ever written beside an input.", file=sys.stderr)
            return 2
        try:
            out = _paired.run(a.model, a.sf, a.out_dir,
                              coarse=a.paired[0], fine=a.paired[1],
                              ncyc=a.ncyc if a.ncyc is not None else 20,
                              libin=a.libin)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(out, indent=2))
        else:
            sc = out["scored_over_common"]
            print(f"\n  both arms scored over the "
                  f"{sc['coarse']['reflections']} reflections common to "
                  f"them, which are those to {out['limits']['coarse']} A")
            for name in ("coarse", "fine"):
                print(f"  {name:7s} refined to "
                      f"{out['limits'][name]:>5} A   R "
                      f"{sc[name]['r']:.4f}   R-free {sc[name]['rfree']:.4f}")
            print(f"\n  difference in R-free, fine minus coarse: "
                  f"{out['delta_rfree_fine_minus_coarse']:+.4f}  "
                  f"(bar {out['rfree_bar']})")
            print(f"  VERDICT: {out['verdict']}")
            print(f"  {out['reading']}")
            print(f"\n  WHAT THIS DOES NOT ESTABLISH: "
                  f"{out['what_this_does_not_establish']}")
        # The status is 0 whatever the verdict. This reports a
        # comparison between two limits and refuses nothing, so a
        # non-zero status would present a measurement as a failure.
        return 0

    if a.diagnose_hand:
        from .diagnose import hand as _hand
        if not a.model:
            print("depverdict: --diagnose-hand needs a model.",
                  file=sys.stderr)
            return 2
        try:
            out = _hand.diagnose(a.model, a.sf, a.out_dir,
                                 amplitudes=a.amplitudes)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        print(json.dumps(out, indent=2, default=str) if a.json
              else _hand.render(out) if hasattr(_hand, "render")
              else json.dumps(out, indent=2, default=str))
        # UNDECIDED exits 1, as it does for --diagnose-tls: a diagnosis
        # that did not decide is not a pass, and a caller chaining an
        # action to it must not proceed.
        return 1 if out.get("verdict") == "UNDECIDED" else 0

    if a.unmerged:
        from .data import unmerged as _un
        try:
            out = _un.unmerged_evidence(a.unmerged,
                                        scaling_log=a.scaling_log or None)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        print(json.dumps(out, indent=2, default=str) if a.json
              else _un.render(out))
        return 0

    if a.relabel_sg or a.carry_free:
        from .data import reflections as _refl
        if not a.sf:
            print("depverdict: this needs --sf, the reflection file to "
                  "operate on.", file=sys.stderr)
            return 2
        if not a.out_dir:
            print("depverdict: this needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        try:
            out = (_refl.relabel(a.sf, a.out_dir, a.relabel_sg)
                   if a.relabel_sg else
                   _refl.carry_free_set(a.sf, a.carry_free, a.out_dir))
        except (OSError, ValueError, RuntimeError) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 1
        print(json.dumps(out, indent=2, default=str))
        return 0

    if a.expand_tls or a.remove_tls:
        from .fix import tls as _ftls
        from .diagnose import tls as _dtls
        if not a.model:
            print("depverdict: this needs a model.", file=sys.stderr)
            return 2
        if not a.out_dir:
            print("depverdict: this needs --out-dir. Nothing is ever "
                  "written beside an input.", file=sys.stderr)
            return 2
        try:
            # The refinement script and the observation choice are
            # passed to the diagnosis the repair acts on. Without the
            # script a file that states nothing is undecided and cannot
            # be repaired.
            d = _dtls.diagnose(
                a.model, a.sf,
                observation=getattr(a, "observation", "") or "",
                refinement_script=getattr(a, "refinement_script", "") or "")
            out = (_ftls.expand_tls_into_adp(a.model, a.out_dir,
                                             diagnosis=d)
                   if a.expand_tls else
                   _ftls.remove_tls_records(a.model, a.out_dir, sf=a.sf,
                                            diagnosis=d))
        except Exception as e:                               # noqa: BLE001
            print(f"depverdict: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(json.dumps(out, indent=2, default=str))
        return 0

    if a.diagnose_tls:
        from .diagnose import tls as _tls
        if not a.model:
            print("depverdict: --diagnose-tls needs a model.", file=sys.stderr)
            return 2
        try:
            out = _tls.diagnose(
                a.model, a.sf,
                observation=getattr(a, "observation", "") or "",
                refinement_script=getattr(a, "refinement_script", "") or "")
        except (OSError, ValueError) as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        if a.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"\n  model            : {out['model']}")
            print(f"  TLS groups       : {out['n_tls_groups']}")
            # The file's own statement is printed first, because it
            # decides and the inferences below it are for comparison.
            pr = out.get("program_record_witness")
            if pr:
                print(f"  the file STATES  : {pr['says'].upper()}")
                print(f"     {pr.get('why', '')}")
                for tag, val in (pr.get("stated") or {}).items():
                    print(f"     {tag} = {val!r}")
            if out["n_tls_groups"]:
                bw = out["b_factor_witness"]
                print(f"  B factors        : {bw['says'].upper()}")
                print(f"     {bw.get('reading', bw.get('why'))}")
                ic = out["implied_contribution"]
                print(f"  implied B        : {ic.get('reading')}")
                dw = out["data_witness"]
                print(f"  the data         : {dw['says'].upper()}")
                print(f"     {dw.get('reading', dw.get('why'))}")
            print(f"\n  VERDICT: {out['verdict']}")
            print(f"  {out['why']}")
            if out.get("what_holds_either_way"):
                print(f"\n  EITHER WAY: {out['what_holds_either_way']}")
        # UNDECIDED is not a pass: the file still cannot be deposited.
        return 0 if out["verdict"] in (_tls.VERDICT_NOT_APPLICABLE,
                                       _tls.VERDICT_DROP,
                                       _tls.VERDICT_EXPAND) else 1

    if a.diagnose:
        from .diagnose.run import diagnose, text_report
        if not a.maps:
            print("depverdict: --diagnose needs --maps (map coefficients MTZ).\n"
                  "Without the density a validation flag cannot be told from a "
                  "real feature, and acting on it is guesswork.", file=sys.stderr)
            return 2
        try:
            d = diagnose(a.model, a.maps, a.valreport,
                         only_flagged=not a.all_residues)
        except FileNotFoundError as e:
            print(f"depverdict: no such file: {e}", file=sys.stderr)
            return 2
        except OSError as e:
            print(f"depverdict: {e}", file=sys.stderr)
            return 2
        print(json.dumps(d, indent=2) if a.json else text_report(d, verbose=a.verbose))
        # A refused map exits 2. With `map_error` set every residue
        # carries `map_refused` and no density was sampled, so the
        # headline count is over an empty measurement. The status
        # matches this branch's refusal when --maps is absent, which is
        # the same statement about coverage.
        return 2 if d.get("map_error") else 0

    try:
        if getattr(a, "restrain_from_report", False):
            from depverdict.geometry.fix import targets_from_report
            from depverdict.refine.external import solve as _solve
            import gemmi as _g
            if not (a.valreport and a.sf and a.out_dir):
                print("--restrain-from-report needs --validation-report, "
                      "--sf and --out-dir. The report supplies the target "
                      "and sigma this route restrains, the reflections "
                      "are what it refines against, and nothing is ever "
                      "written beside an input.")
                return 2
            _st = _g.read_structure(a.model)
            _st.setup_entities()
            _t, _acc = targets_from_report(a.valreport, _st)
            _ang = [x for x in _t if x.get("kind") == "angle"]
            if not _ang:
                print("this report flags no bond angle, so this route has "
                      "nothing to restrain. That is a measurement over "
                      "%d target(s) read, not a failure to run."
                      % len(_t))
                return 0
            _r = _solve(a.model, a.sf, _ang, a.out_dir,
                        observation=a.observation,
                        ncyc=a.ncyc or 10,
                        sigma=a.restraint_sigma,
                        libin=a.libin or "")
            _p = pathlib.Path(a.out_dir) / "external_solve.json"
            _p.write_text(json.dumps(_r, indent=2, default=str) + "\n")
            if a.json:
                # The exit status is the same in both output formats: 2
                # where the refinement did not run, 1 where neither arm
                # ships, and 0 otherwise.
                print(json.dumps(_r, indent=2, default=str))
                if not _r.get("ran"):
                    return 2
                return 0 if _r.get("ships") else 1
            _b = _r.get("restraints") or {}
            print("angles the report flags      : %d" % len(_ang))
            print("restraints sent              : %s" % _b.get("n_sent"))
            for _s2 in (_b.get("skipped") or [])[:8]:
                print("   skipped %-10s %s" % (_s2["where"], _s2["why"]))
            if not _r.get("ran"):
                print("\nNOT RUN: %s" % _r.get("why"))
                print(_r.get("what_this_means", ""))
                return 2
            _c1 = _r.get("C1") or {}
            print("C1, REFMAC's own count       : %s (sent %s, imposed %s)"
                  % (_c1.get("verdict"), _c1.get("sent"),
                     _c1.get("imposed")))
            if _c1.get("why"):
                print("   %s" % _c1["why"])
            for _n, _arm in (_r.get("arms") or {}).items():
                if not _arm.get("ran"):
                    print("%-11s DID NOT RUN: %s"
                          % (_n, str(_arm.get("why"))[:200]))
                    continue
                _pt = _arm["per_target"]
                print("%-11s cleared %d of %d on the report's own scale, "
                      "gate %s, R %s to %s, R-free %s to %s"
                      % (_n, _pt["cleared"], _pt["n"],
                         "PASS" if _arm["gate"]["passes"] else "FAIL",
                         _arm.get("r_work_before"), _arm.get("r_work"),
                         _arm.get("r_free_before"), _arm.get("r_free")))
                for _w in (_arm["gate"].get("reasons") or []):
                    print("              - %s" % _w)
            print("\nSHIPS: %s" % _r.get("ships"))
            print(_r.get("why"))
            print("\n%s" % _r.get("what_this_does_not_establish"))
            print("wrote %s" % _p)
            return 0 if _r.get("ships") else 1

        if getattr(a, "apply_unsupported", None):
            # The decision is the caller's and this carries it out. The plan
            # is rebuilt here from the model and the map rather than read
            # from a file, so what is applied is what the current inputs
            # support.
            from depverdict.diagnose.density import Maps
            from depverdict.geometry.sidechain import (
                plan_truncations, truncate)
            from depverdict.ligand.density import (
                atom_threshold, solvent_baseline)
            from depverdict.safety import ReadOnlyGuard
            import gemmi as _gemmi
            import os as _os
            import pathlib as _pathlib
            import shutil as _shutil
            if not a.maps:
                print("--apply-unsupported needs --maps: nothing can be "
                      "removed on the strength of a density comparison "
                      "that was never made.")
                return 2
            if not a.out_dir:
                print("--apply-unsupported needs --out-dir. Nothing is "
                      "ever written beside an input.")
                return 2
            # The carried model is copied byte for byte to
            # `carry/current.cif` and read back as mmCIF, and
            # `geometry.sidechain.truncate` accepts mmCIF only. A model
            # whose name does not end in `.cif` or `.mmcif` is therefore
            # refused here, with the reason, before anything is written.
            if not str(a.model).lower().endswith((".cif", ".mmcif")):
                print("--apply-unsupported needs an mmCIF model. The edit "
                      "is a row delete inside the file that was read, so "
                      "that the header a deposition needs cannot be lost. "
                      "Convert first: gemmi convert in.pdb out.cif. "
                      "Nothing was written.", file=sys.stderr)
                return 2
            # This guard repeats the one above, which has already returned
            # for any model not named `.cif` or `.mmcif`.
            if not str(a.model).lower().endswith((".cif", ".mmcif")):
                print("--apply-unsupported needs an mmCIF model. The edit "
                      "is a row delete inside the file that was read, so "
                      "that the header a deposition needs cannot be lost. "
                      "Convert first: gemmi convert in.pdb out.cif. "
                      "Nothing was written.", file=sys.stderr)
                return 2
            _maps = Maps(a.maps)
            _st = _gemmi.read_structure(a.model)
            _st.setup_entities()
            _maps.assert_matches_model(_st)
            _bar, _step, _how = atom_threshold(solvent_baseline(_st, _maps))
            _plan = plan_truncations(_st, _maps, _bar)
            _rows = _plan["plan"]
            if a.apply_unsupported == "truncate":
                # The wholly unsupported case is the subset whose cut
                # lands on CB, which is what "unsupported throughout"
                # means once CB itself is always kept.
                _rows = [r for r in _rows if r["keep_through"] == "CB"]
            _out = _pathlib.Path(a.out_dir)
            _out.mkdir(parents=True, exist_ok=True)
            _carry = _out / "carry"
            _steps = _out / "steps"
            _carry.mkdir(exist_ok=True)
            _steps.mkdir(exist_ok=True)
            _cur = str(_carry / "current.cif")
            _shutil.copy(a.model, _cur)
            _before = sum(1 for ch in _st[0] for r in ch for at in r
                          if at.element != _gemmi.Element("H"))
            _done, _refused = [], []
            for _i, _r in enumerate(_rows, 1):
                try:
                    _rec = truncate(_cur, str(_steps / ("step_%03d" % _i)),
                                    chain=_r["chain"], seqid=_r["seqid"],
                                    keep_through=_r["keep_through"],
                                    icode=_r.get("icode", ""),
                                    maps=_maps,
                                    out_name="step_%03d.cif" % _i,
                                    guard=ReadOnlyGuard())
                except Exception as _exc:              # noqa: BLE001
                    _refused.append({**_r, "refused": "%s: %s"
                                     % (type(_exc).__name__, _exc)})
                    continue
                _f = next((_rec[k] for k in
                           ("model_out", "out_model", "written", "model",
                            "out", "path", "output")
                           if isinstance(_rec.get(k), str)
                           and _rec[k].endswith((".cif", ".mmcif"))), None)
                if not _f or not _os.path.exists(_f):
                    _refused.append({**_r, "refused":
                                     "the operation returned no readable "
                                     "model"})
                    continue
                _shutil.copy(_f, _cur)
                _done.append(_r)
            _final = _out / (_pathlib.Path(a.model).stem + ".trimmed.cif")
            _shutil.copy(_cur, str(_final))
            _st2 = _gemmi.read_structure(str(_final))
            _st2.setup_entities()
            _after = sum(1 for ch in _st2[0] for r in ch for at in r
                         if at.element != _gemmi.Element("H"))
            _expected = _before - sum(r["n_removed"] for r in _done)
            _record = {
                "option": a.apply_unsupported,
                "model_in": _os.path.abspath(a.model),
                "model_out": str(_final),
                "maps": _os.path.abspath(a.maps),
                "threshold_sigma": _bar,
                "threshold_derivation": _how,
                "residues_in_the_plan": len(_rows),
                "residues_applied": len(_done),
                "residues_refused": len(_refused),
                "residues_no_cut_could_express": len(_plan["skipped"]),
                "atoms_before": _before, "atoms_after": _after,
                "atoms_removed": _before - _after,
                "counts_agree": _after == _expected,
                "supported_atoms_removed": sum(
                    r["supported_atoms_removed"] for r in _done),
                "applied": _done, "refused": _refused,
                "skipped": _plan["skipped"],
                "what_this_does_not_do": (
                    "refine. Every atom that stays keeps the coordinate, "
                    "B factor and occupancy it was refined with while the "
                    "removed atoms were present."),
            }
            (_out / "unsupported_applied.json").write_text(
                json.dumps(_record, indent=2, default=float) + "\n")
            print("option                    : %s" % a.apply_unsupported)
            print("threshold                 : %.4f sigma (%s)"
                  % (_bar, _how))
            print("residues in the plan      : %d" % len(_rows))
            print("applied                   : %d" % len(_done))
            print("refused                   : %d" % len(_refused))
            print("no cut could express      : %d" % len(_plan["skipped"]))
            print("atoms                     : %d -> %d, removed %d"
                  % (_before, _after, _before - _after))
            print("of those, already supported: %d"
                  % _record["supported_atoms_removed"])
            if _rows and not _done:
                # NOT A PASS. With nothing applied the atom count agrees
                # trivially, so the arithmetic check below would pass over
                # an operation that did nothing at all.
                print("NOT A PASS: %d residue(s) were in the plan and "
                      "every one was refused, so the written model is a "
                      "copy of the input. The reasons are in the record."
                      % len(_rows))
                return 1
            if not _record["counts_agree"]:
                print("COUNTS DISAGREE: expected %d, got %d. The record "
                      "says so and this model should not be used until "
                      "it is explained." % (_expected, _after))
                return 1
            if _refused:
                print("NOT COMPLETE: %d of %d residue(s) in the plan were "
                      "refused and the rest were applied. The written "
                      "model carries the ones that worked."
                      % (len(_refused), len(_rows)))
            print("the atom count after equals the count before minus "
                  "what the applied operations removed.")
            print("wrote %s" % _final)
            print("wrote %s" % (_out / "unsupported_applied.json"))
            print()
            print("WHAT THIS DOES NOT ESTABLISH: what the next validation "
                  "report will say about the real-space fit. A truncated "
                  "residue is rescored over the atoms that remain and "
                  "nothing local predicts that.")
            return 0

        if getattr(a, "advise_ligand_geometry", False):
            # A decision rather than a finding, and it writes nothing. The
            # server calls the same implementation, so the two transports
            # cannot answer one question differently.
            from depverdict.advise.reference import advise_from_report
            prose, status = advise_from_report(
                a.valreport, a.ligand_dictionary,
                candidate_dictionary=a.candidate_dictionary,
                component=a.component,
                input_names=("--validation-report", "--ligand-dictionary",
                             "--component"))
            print(prose)
            return status
        if getattr(a, "advise_unsupported", False):
            # A decision rather than a finding, and it writes nothing.
            from depverdict.advise import render, verify
            from depverdict.advise.unsupported import unsupported_choice
            from depverdict.run import build_context
            if not a.maps:
                print("--advise-unsupported needs --maps: without map "
                      "coefficients nothing was compared against the "
                      "density, and an empty answer here would read as "
                      "a model with no unsupported atom.")
                return 2
            _ctx = build_context(a.model, a.sf, a.notes, maps=a.maps)
            try:
                ch = unsupported_choice(_ctx, a.rsrz_outliers)
            finally:
                from depverdict.run import release as _release
                _release(_ctx)
            if ch is None:
                print("Every modelled atom is supported at this map's "
                      "own bar, so there is nothing to decide.")
                return 0
            prose = render(ch)
            print(prose)
            v = verify(ch, prose)
            if not v.get("ok", True):
                print(f"\nNOT A PASS: a figure in that text has no "
                      f"stated source: {v.get('unsupported')}")
                return 1
            return 0
        result = run(a.model, a.sf, a.notes,
                     reference_sequence=a.reference_sequence,
                     maps=a.maps,
                     restraint_dictionaries=(
                         [a.libin] if a.libin else None),
                     standards=({_contacts.RUN_CLASHSCORE: True}
                                if a.clashscore else None))
    except FileNotFoundError as e:
        print(f"depverdict: no such file: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"depverdict: {e}", file=sys.stderr)
        return 2

    print(as_json(result) if a.json else text(result, verbose=a.verbose))

    if a.report:
        # The report is written into --out-dir where one is given, and
        # otherwise into the working directory. The name is resolved
        # through the one writer gate, so a name carrying a path or
        # climbing out of the directory is refused rather than written.
        # A report that was asked for and could not be written exits 2,
        # the status this package reserves for an invocation that did
        # not complete.
        from . import feedback
        from .safety import UnsafeDestination, safe_destination
        _rpath = ""
        if a.out_dir:
            _rdir = pathlib.Path(a.out_dir)
            try:
                _rdir.mkdir(parents=True, exist_ok=True)
                _token = feedback.build(result)["structure_token"]
                _rpath = str(safe_destination(
                    _rdir, f"depverdict-report-{_token}.json"))
            except (UnsafeDestination, OSError) as e:
                print(f"depverdict: the report could not be written to "
                      f"{a.out_dir}: {type(e).__name__}: {e}",
                      file=sys.stderr)
                return 2
        try:
            # Under `--json` stdout carries one document. The report
            # notice is prose about a file that was written, so it goes
            # to stderr there, which keeps stdout parseable.
            print(feedback.write(result, out_path=_rpath,
                                 full=(a.report == "full")),
                  file=(sys.stderr if a.json else sys.stdout))
        except OSError as e:
            print(f"depverdict: the report could not be written: "
                  f"{type(e).__name__}: {e}. Give --out-dir a directory "
                  f"that can be written to.", file=sys.stderr)
            return 2

    # The exit status carries the coverage as well as the findings. A status
    # that ignored coverage would let `depverdict model.cif && upload` proceed
    # over a package whose checks could not run, with the absence of a
    # finding read as a pass. A separate code keeps an unexamined package
    # distinguishable from a refused one.
    #
    #   0  nothing to fix, and coverage was complete
    #   1  a BLOCKER or a REQUIRED, or a WARNING under --strict
    #   2  the program could not run: usage, a missing file, a tool absent
    #   3  INCOMPLETE: the checks that ran found nothing to fix, and some
    #      could not run, so the report says nothing about what they cover
    #
    # An integrity failure exits 2, with the program's own failures. It is
    # not a finding about the deposition: an input changed while the run was
    # reading it, so there is no result to grade.
    #
    # The status is a function of the state. It is read from
    # `report.EXIT_FOR_STATE` for the state `report.verdict` returns, so the
    # printed verdict and the exit status follow one rule, and a state with
    # no status raises rather than exiting 0.
    c = result.get("counts", {})
    from . import report as _report
    state = _report.verdict(result)["state"]
    status = _report.EXIT_FOR_STATE.get(state)
    if status is None:
        raise KeyError(
            f"the readiness state {state!r} has no exit status in "
            f"report.EXIT_FOR_STATE, so `depverdict model.cif && upload` "
            f"would proceed on a verdict nothing graded. Add it there.")
    # --strict is the one thing the status carries that the state does not:
    # it asks for a point to review to be treated as a refusal, which is
    # the caller's policy and not a property of the deposition.
    if a.strict and status == 0 and c.get("WARNING"):
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
