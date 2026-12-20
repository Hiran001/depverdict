#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""MCP server: crystallographic deposition tooling for an AI assistant.

The division of labour:

  The assistant proposes and explains. The deterministic checks decide.

An assistant is fast at reading validation reports, correlating facts across
files, chasing provenance and assembling deposition metadata. Its conclusions
can be confidently wrong, so its judgement is not what accepts a change: this
server exposes checks whose answers do not depend on the assistant's
reasoning, plus the instruction set that says which flags to leave alone.

No tool modifies an input. Every operation that reads a depositor's file
registers it and reports, beside its result, whether those files were
unchanged afterwards; the tools that serve documentation read no such file.

Many tools write. A tool that declares an `out_dir` parameter can produce a
changed model. Each of them writes to a new file inside the directory the
caller names, refuses to write beside an input, and raises rather than
resolving an ambiguous target. The current set is listed in the
write-capability inventory of the orchestration brief, which is generated
from the operation catalogue and from this file. Ask for it with
`orchestration_brief`.

What a write does to the model differs by route. The geometry, rotamer,
water, real-space and refinement routes move atoms, under an acceptance
condition matched to what the operation asserts. The ligand route moves no
existing atom: its annotation operations change a component code, an atom
name, an occupancy, a B factor or an altloc label, and `add_instance` and
the two removals add atoms at a caller-supplied position or delete them.
"""
from __future__ import annotations
import pathlib
import json, pathlib, shutil, subprocess, sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path[:] = [p for p in sys.path
               if p not in ("", ".", str(pathlib.Path(__file__).resolve().parent))]

try:
    from mcp.server.mcpserver import MCPServer as _Server
except ModuleNotFoundError as _e:
    if _e.name and not _e.name.startswith("mcp"):
        raise
    from mcp.server.fastmcp import FastMCP as _Server

# Every import in this file is absolute, including the ones inside tool
# bodies. The registration this package writes launches server.py as a
# top-level script, where __package__ is empty and a relative import raises
# ImportError at call time. No source-reading check can see that, because the
# same imports resolve whenever the module is imported instead.
from depverdict.run import run as _run
from depverdict.triage.run import ligand_line as _ligand_line
from depverdict.checks import contacts as _contacts                      # noqa: E402
from depverdict.report import text as _text                 # noqa: E402
from depverdict.report import as_json as _as_json          # noqa: E402
from depverdict.safety import ReadOnlyGuard                 # noqa: E402

# The server reports the package version as `serverInfo.version`. A
# server class that takes no version is constructed without one.
from depverdict import __version__ as _version  # noqa: E402
try:
    mcp = _Server("depverdict", version=_version)
except TypeError:
    mcp = _Server("depverdict")

# This module holds no CCP4 installation locator of its own. It relies on
# `depverdict/ccp4.py`: `root()` for the installation and `find_program(name)`
# for a binary inside it, so that a run takes its binaries and its monomer
# library from one installation. Code here that needs the installation calls
# the locator at the point of use rather than through a module constant
# resolved at import, which cannot see a later change to the environment.


def _guidance(name: str) -> str:
    """The guidance document, from package data first.

    An editable install can read the source tree and a wheel cannot, so
    the document ships as package data and that copy is preferred.
    """
    try:
        from importlib import resources
        f = resources.files("depverdict") / "guidance" / name
        if f.is_file():
            return f.read_text(encoding="utf8")
    except Exception:                                   # noqa: BLE001
        pass
    f2 = _ROOT / name
    if f2.exists():
        return f2.read_text()
    return (f"{name} is not available in this installation. It ships as "
            f"package data under depverdict/guidance/; a build that omits "
            f"it leaves the server unable to describe itself.")


def _clashscore_standards(clashscore: bool) -> dict | None:
    """Turn the tool's boolean into the standards mapping `run` expects.

    The tools that take the option share this one translation, so the
    server states the mapping in one place.

    `None` rather than an empty mapping when the option is off, because that
    is what the command line passes and the two transports must reach `run`
    with the same argument.
    """
    return {_contacts.RUN_CLASHSCORE: True} if clashscore else None



def _one_libin(value):
    """Several dictionaries, separated by commas, as the one file every
    consumer takes (`dictionaries.one_libin`)."""
    from depverdict import dictionaries as _dicts
    return _dicts.one_libin(value) if value else value


def _restraint_dictionaries(value):
    """`run`'s `restraint_dictionaries` from the server's
    `restraint_dictionary` parameter: None where none was given,
    otherwise the one file several comma-separated dictionaries are
    merged into, as every other consumer takes them."""
    return [_one_libin(value)] if value else None

@mcp.tool()
def check_deposition(model: str, structure_factors: str = "",
                     notes: str = "", verbose: bool = False,
                     reference_sequence: str = "",
                     maps: str = "", clashscore: bool = False,
                     maps_model: str = "", decline: str = "",
                     purpose: str = "deposit",
                     restraint_dictionary: str = "") -> str:
    """Check a structure for deposition readiness. Read-only.

    The inputs are inspected before anything is judged. A reflection file
    carrying a whole refinement is not a deposition's observations, and
    a model stating no sequence cannot be deposited as one. Both are
    reported against the input, naming the file to supply instead,
    rather than against the structure: the two call for different
    actions and a check verdict cannot distinguish them.

    `maps_model`: the model the supplied maps were computed from, where
    that is not the model being checked. Map coefficients from one
    structure do not bear on another, and a comparison that assumes
    they do reports a difference that is an accounting artefact.

    `decline`: a comma-separated list of inputs the caller is handling
    themselves, for example `sequence`. A decline is recorded rather
    than obeyed silently, so a waived input can be told from one that was
    not considered. An input the purpose cannot proceed without is refused
    rather than waived.

    Reports what OneDep will reject, which mandatory annotations are missing,
    where the files contradict each other, and which numbers cannot have come
    from a refinement of this model.

    `notes` is a comma-separated list of methods drafts, deposition remarks or
    processing logs. Supplying them enables the cross-file checks, which is where
    the most easily missed problems are: a fact corrected in the prose and left
    stale in the coordinate file.

    `reference_sequence` is a comma-separated list of FASTA files giving
    the construct's own sequence. Supplying one enables the comparison
    against a sequence the deposition did not produce: a file's SEQRES
    and its modelled residues come from the same model-building and
    agree even when both are wrong. Without it that check reports that
    it did not run, and the verdict is INCOMPLETE rather than READY.

    `restraint_dictionary` is the restraint dictionary the refinement
    used, or several separated by commas. Its bond orders are compared
    with the formula the model states, at equal formal charge. Without
    it that comparison reports that it did not run.

    Returns a readable report. Nothing is modified.
    """
    n = [s.strip() for s in notes.split(",") if s.strip()]
    ref = [s.strip() for s in reference_sequence.split(",") if s.strip()]
    declined = tuple(x.strip() for x in decline.split(",") if x.strip())

    # The inputs are inspected first, so that a defect in what was
    # supplied is reported against the file rather than against the
    # structure. The problems are prepended rather than returned alone,
    # because a supplied file can be wrong for a deposition and still
    # support every other check.
    head = []
    try:
        from depverdict import inputs as _in
        # The purpose comes from the caller, so the scoping in
        # `inputs.PURPOSES` and `_DEFECT_SCOPE` applies: a ligand fit
        # is not asked for the construct's sequence, and a refinement's
        # own MTZ is accepted for a job that wants exactly it. An
        # unknown name is refused by `inspect` with the known ones
        # named.
        ins = _in.inspect(model, purpose=purpose,
                          structure_factors=structure_factors,
                          maps=maps, maps_model=maps_model,
                          declined=declined)
    except Exception as exc:                             # noqa: BLE001
        # An inspection that did not run is reported. An absent INPUT:
        # block would otherwise read the same as one where every input
        # was inspected and found clean.
        ins = None
        head.append(f"INPUT: the inputs were NOT inspected: "
                    f"{type(exc).__name__}: {exc}")
        head.append("       Nothing below rests on the supplied files "
                    "being the right files.")
    if ins and ins.get("state") == "NOT RUN":
        return f"NOT RUN: {ins.get('why')}"
    if ins:
        # A problem dict from the input layer carries `ask`,
        # `declinable`, `detail` and `what`. `ask` is the remedy, printed
        # under the problem as on the command line. `what` is the label
        # a reader recognises (`input` is the internal name), so an
        # absence line names, for example, the merged observations or
        # the free-set flag.
        for pr in ins.get("problems", ()):
            head.append(f"INPUT: {pr['what']}")
            if pr.get("ask"):
                head.append(f"       {pr['ask']}")
        for ms in ins.get("missing", ()):
            head.append(f"INPUT: {ms['what']} is not supplied. "
                        f"{ms.get('ask', '')}".rstrip())
        for wv in ins.get("waived", ()):
            head.append(f"INPUT: {wv['what']} was declined by the "
                        f"caller and is recorded as waived, not checked.")

    try:
        r = _run(model, structure_factors, n,
                 reference_sequence=ref, maps=maps,
                 standards=_clashscore_standards(clashscore),
                 restraint_dictionaries=_restraint_dictionaries(
                     restraint_dictionary))
    except FileNotFoundError as e:
        return f"No such file: {e}"
    body = _text(r, verbose=verbose)
    return ("\n".join(head) + "\n\n" + body) if head else body


@mcp.tool()
def restrain_from_report(model: str, structure_factors: str,
                         validation_report: str, out_dir: str,
                         ncyc: int = 10,
                         observation: str = "",
                         restraint_sigma: float = 0.0,
                         restraint_dictionary: str = "") -> str:
    """Correct the angles a report flags by refining under its targets.

    The other route, `fix_geometry`, rotates one component's bond graph
    onto the restraint library's ideal. That drags a single atom, and on
    a model whose atoms cannot move individually the density refuses it
    and the flags stay. This route restrains the report's own target and
    sigma for each flagged angle and refines, so many atoms move
    cooperatively toward the same angle.

    It runs a control arm with the same residues and no external
    restraint, and names the simpler arm when that one also works, so a
    correction is never credited to a mechanism it did not need.

    REFMAC accepts several restraint syntaxes in silence, so its own
    count of external restraints is checked against the number sent and
    reported either way.

    `structure_factors` must carry amplitudes. A file of intensities is
    named and refused rather than converted, because the conversion is a
    data-reduction step with its own choices. Where the file states both,
    `observation` chooses which to refine against.

    `restraint_sigma` overrides the report's own sigma for every target.
    The report's value is the default because it is the scale the flag was
    raised on; a tighter one pulls harder on the flagged angle and can
    drive neighbouring geometry the other way, so whatever is used belongs
    recorded beside the result.

    Applies nothing. It reports which arm to take and where that model
    is; which model to submit is the depositor's decision.
    """
    import subprocess as _sp
    import sys as _sys
    cmd = [_sys.executable, "-m", "depverdict.cli", model,
           "--sf", structure_factors,
           "--validation-report", validation_report,
           "--restrain-from-report", "--out-dir", out_dir,
           "--ncyc", str(int(ncyc))]
    if restraint_dictionary:
        cmd += ["--libin", restraint_dictionary]
    if observation:
        cmd += ["--observation", observation]
    if restraint_sigma:
        cmd += ["--restraint-sigma", str(float(restraint_sigma))]
    r = _sp.run(cmd, capture_output=True, text=True)
    return _with_child_status(r)


def _with_child_status(r) -> str:
    """The child's output with the status it exited on.

    On a subprocess-backed route the exit status is the verdict: the
    command line distinguishes 0, 1, 2 and 3 through
    `report.EXIT_FOR_STATE`. The status is stated first, so that a
    traceback is not read as a result, and a child that printed nothing
    is reported as such rather than returned as an empty string.
    """
    body = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    head = f"EXIT STATUS: {r.returncode}"
    if r.returncode != 0:
        head += ("  (non-zero: this route did not complete as a pass. "
                 "Read the text below before acting on it.)")
    if not body.strip():
        body = ("The command printed nothing, so nothing can be "
                "concluded from this run.")
    return head + "\n\n" + body


@mcp.tool()
def apply_unsupported(model: str, maps: str, option: str,
                      out_dir: str,
                      structure_factors: str = "") -> str:
    """Carry out one of the options `advise_unsupported` sets out.

    `option` is `trim`, which shortens each partly unsupported side
    chain at the deepest atom whose branch covers its unsupported
    atoms, or `truncate`, which does the same where the side chain is
    unsupported throughout. No main-chain atom is removed by either and
    SEQRES is untouched, so the deposition still declares the residue.

    The plan is rebuilt from the model and the map on every call rather
    than read from a record, so what is applied is what the current
    inputs support.

    `out_dir` is required and must lie outside the input's own
    directory. Nothing is ever written beside a file this reads.

    Not established: what the next validation report will say about the
    real-space fit. A truncated residue is rescored over the atoms that
    remain and nothing local predicts that.
    """
    import subprocess as _sp
    import sys as _sys
    if option not in ("trim", "truncate"):
        return (f"option must be 'trim' or 'truncate', not {option!r}. "
                f"Run advise_unsupported first to see what each costs.")
    cmd = [_sys.executable, "-m", "depverdict.cli", model,
           "--maps", maps, "--apply-unsupported", option,
           "--out-dir", out_dir]
    if structure_factors:
        cmd += ["--sf", structure_factors]
    r = _sp.run(cmd, capture_output=True, text=True)
    return _with_child_status(r)


@mcp.tool()
def advise_unsupported(model: str, maps: str,
                       structure_factors: str = "",
                       rsrz_outliers: int = 0) -> str:
    """What to do with atoms the density does not support. A decision
    for the caller.

    Read-only, and it applies nothing. It returns the options with
    their measured costs so the caller chooses, because the right
    action depends on what the component is and this package does not
    distinguish a crystallisation additive from a ligand the depositor
    introduced.

    `maps` is required: without map coefficients nothing is compared
    against the density, and an empty answer would read as a model with
    no unsupported atom.

    `rsrz_outliers` is the real-space outlier count a validation report
    gives, used only to state the contrast with the unsupported-atom
    count. The two are different measurements and acting on the first
    removes far more than the experiment licenses. Pass 0 to omit the
    contrast rather than have one invented.
    """
    from depverdict.advise import render, verify
    from depverdict.advise.unsupported import unsupported_choice
    from depverdict.run import build_context, release
    try:
        ctx = build_context(model, structure_factors, [], maps=maps)
    except FileNotFoundError as e:
        return f"No such file: {e}"
    try:
        ch = unsupported_choice(ctx,
                                rsrz_outliers if rsrz_outliers else None)
    finally:
        release(ctx)
    if ch is None:
        return ("Every modelled atom is supported at this map's own "
                "bar, so there is nothing to decide.")
    prose = render(ch)
    v = verify(ch, prose)
    if not v.get("ok", True):
        return (prose + "\n\nNOT A PASS: a figure above has no stated "
                f"source: {v.get('unsupported')}")
    return prose


@mcp.tool()
def advise_ligand_geometry(validation_report: str, ligand_dictionary: str,
                           candidate_dictionary: str = "",
                           component: str = "") -> str:
    """Why a ligand's bonds or angles are flagged. A decision for the
    caller.

    A report saying "11 bond length outliers" on a ligand has two causes
    with opposite remedies, and no severity carries the difference: the
    model may disagree with its own restraints, which is rebuilt, or the
    dictionary may disagree with the archive's CSD-derived reference,
    which is changed. This measures which, against the archive's own bar
    of 2.0 sigma, and returns the options with their measured costs.

    Read-only. It applies nothing and refines nothing.

    `ligand_dictionary` is required and is the dictionary the model was
    refined against. Without it there is no way to tell an atom in the
    wrong place from a target the archive disagrees with.

    `candidate_dictionary` is optional and is what turns "a different
    dictionary might help" into a measured claim. Its atoms may be named
    differently; they are mapped by graph and the comparison refuses
    rather than guessing if it cannot.

    `component` restricts the answer to one component code. Without it
    every flagged ligand row is taken together, which mixes components
    when a report flags more than one. It is required when the report can
    only be read as text, because the text table is matched per code.
    """
    from depverdict.advise.reference import advise_from_report
    prose, _status = advise_from_report(
        validation_report, ligand_dictionary,
        candidate_dictionary=candidate_dictionary,
        component=component,
        # The server's own parameter names, so that a refusal names an
        # input that exists on this transport.
        input_names=("validation_report", "ligand_dictionary", "component"))
    return prose


@mcp.tool()
def check_deposition_json(model: str, structure_factors: str = "",
                          notes: str = "",
                          reference_sequence: str = "",
                          maps: str = "", clashscore: bool = False,
                          restraint_dictionary: str = "") -> str:
    """Same checks as check_deposition, returned as JSON for programmatic use."""
    n = [s.strip() for s in notes.split(",") if s.strip()]
    ref = [s.strip() for s in reference_sequence.split(",") if s.strip()]
    try:
        # The same serialiser the command line uses, so both interfaces
        # return the same object, including the computed verdict. A
        # programmatic consumer reads readiness from it rather than
        # inferring it from the counts.
        return _as_json(_run(model, structure_factors, n,
                             reference_sequence=ref, maps=maps,
                             standards=_clashscore_standards(clashscore),
                             restraint_dictionaries=_restraint_dictionaries(
                                 restraint_dictionary)))
    except FileNotFoundError as e:
        return json.dumps({"error": f"no such file: {e}"})


@mcp.tool()
def inspect_model(model: str) -> str:
    """Summarise a coordinate file: chains, composition, cell, symmetry, B-factors.

    Use before proposing anything, so a suggestion is grounded in what the model
    actually contains rather than in what the filename suggests.
    """
    import gemmi
    guard = ReadOnlyGuard()
    p = guard.register(model)
    st = gemmi.read_structure(str(p))
    st.setup_entities()
    out = {"file": str(p), "name": st.name,
           "spacegroup": st.spacegroup_hm,
           "cell": [round(v, 3) for v in (st.cell.a, st.cell.b, st.cell.c,
                                          st.cell.alpha, st.cell.beta, st.cell.gamma)],
           "resolution_header": st.resolution or None, "models": len(st), "chains": []}
    bs, het = [], {}
    for ch in st[0]:
        poly = sum(1 for r in ch if r.het_flag != "H")
        for r in ch:
            if r.het_flag == "H" and r.name != "HOH":
                het[r.name] = het.get(r.name, 0) + 1
            for a in r:
                bs.append(a.b_iso)
        out["chains"].append({"id": ch.name, "residues": len(ch), "polymer_residues": poly})
    out["heteroatoms"] = het
    out["waters"] = sum(1 for ch in st[0] for r in ch if r.name == "HOH")
    out["atoms"] = len(bs)
    if bs:
        bs.sort()
        out["b_factor"] = {"min": round(bs[0], 1), "median": round(bs[len(bs)//2], 1),
                           "max": round(bs[-1], 1),
                           "mean": round(sum(bs)/len(bs), 1)}
    out["integrity"] = guard.verify_unchanged()
    return json.dumps(out, indent=2)


@mcp.tool()
def toolchain() -> str:
    """What this machine can do, not merely what is installed.

    depverdict itself needs only Python, gemmi and numpy: it reads and measures.
    REFMAC and Coot are what a user needs to act on a recommendation, so a
    step the machine cannot run is reported as unavailable rather than
    proposed.

    Phaser solves structures by molecular replacement. It is not part of the
    correction loop and is reported only for completeness.
    """
    from depverdict.setup_cmd import doctor_data
    d = doctor_data()
    out = {"can_act_on_recommendations": d["can_act_on_recommendations"],
           "capabilities": d["capabilities"],
           "ccp4_bin": d["ccp4_bin"], "phenix": d["phenix"],
           "phenix_environment": d.get("phenix_environment"),
           "reference_chemistry": d.get("reference_chemistry"),
           "notes": d["notes"]}

    # Which of the archive's own measurements this machine can take
    # itself. That is a different question from what is installed, and
    # it decides whether a structure with no validation report can be
    # worked on.
    #
    # Three answers are kept apart. `can`: the program is here and
    # depverdict calls it. `not_wired`: the program is here and nothing
    # in this package calls it. `cannot`: the program is absent. The
    # middle state is reported separately so that it reads as neither
    # available nor impossible.
    try:
        from depverdict import standards as _standards
        # `what_can_be_measured` is given the preconditions by name,
        # which are the keys its `needs` lookups use. The doctor's
        # capability dict is keyed by prose labels such as "validate
        # locally" and is not a substitute.
        #
        # The input preconditions are assumed to hold, and the note
        # below says so. This surface answers what the machine can
        # generate when given the files; it is not given a model, so
        # reporting `cannot: needs model` here would describe the
        # query rather than the machine.
        _have = {
            "model": True, "map_coefficients": True,
            "ccd_codes": True, "standard_labels": True,
            "ccp4": bool(d.get("ccp4_bin")),
        }
        _m = _standards.what_can_be_measured(_have)
        out["standards_this_machine_can_generate"] = _m
        out["standards_note"] = (
            "`can` is measured here and used; `not_wired` means the "
            "program is present and depverdict does not call it, which "
            "is this package's gap and not the machine's; `cannot` "
            "means the program is absent. A structure with no "
            "validation report can only be worked on through `can`. "
            "THE INPUT PRECONDITIONS ARE ASSUMED HERE: this answers "
            "what the machine can generate WHEN GIVEN a model and map "
            "coefficients, because no files are supplied to this "
            "query")
    except Exception as exc:                                  # noqa: BLE001
        # The failure is reported with its reason. An absent answer
        # would read as "no standards can be generated", which this
        # failure does not show.
        out["standards_this_machine_can_generate"] = None
        out["standards_could_not_be_determined_because"] = str(exc)
    return json.dumps(out, indent=2)


@mcp.tool()
def diagnose_flags(model: str, maps: str, validation_report: str = "",
                   all_residues: bool = False, verbose: bool = False) -> str:
    """Judge validation flags against the electron density. Read-only.

    The wwPDB validation report says what is flagged; the density says what
    to do about it.

    `maps` is a map-coefficients MTZ (FWT/PHWT, DELFWT/PHDELWT) from your
    refinement. `validation_report` is the XML you download yourself from the
    wwPDB validation server or your OneDep session; nothing is uploaded here.

    Without maps this cannot be answered at all: a flag cannot be told from a
    real feature without looking at the density, and acting on one is guesswork.

    Measured on 220 deposited entries: one Ramachandran outlier in three met a
    predefined poor-fit criterion, against 4.4% among residues the same
    reports do not flag. That is an association. It says where flags and poor
    fit coincide; it does not measure whether correcting, restraining,
    rebuilding or leaving a residue alone improves its interpretation.

    Scope: density separates "nothing there to fix" from "something there". It
    does not separate a real unusual conformation from a genuine error in good
    density, so a residue reported well ordered may still be one to leave
    alone.
    """
    from depverdict.diagnose.run import diagnose, text_report
    try:
        d = diagnose(model, maps, validation_report, only_flagged=not all_residues)
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return text_report(d, verbose=verbose)


@mcp.tool()
def triage_report(model: str, validation_report: str, maps: str = "") -> str:
    """Place every flag the report reader returns into one outcome. Read-only.

    `validation_report` is the PDF or XML you download yourself; nothing is
    uploaded. The format is dispatched on the file's content and the XML is
    preferred where it is what was supplied. `maps` is optional map
    coefficients, which add the density evidence; without them the flags that
    would have rested on it are counted as unassessed rather than passed.

    The two readers account for different things. The PDF reader checks each
    list against the count the report declares for it and reports which
    declared sections it has no handler for. The XML reader has neither a
    per-list count nor a section structure to count over, so with an XML
    report the question of how much of the report was read is UNMEASURED and
    the output says so. An absent accounting is not a clean one.

    Eight outcomes, each reached from a measurement: an applied operation and
    its before and after values, a refusal and the number behind it, a density
    verdict at those coordinates, or the absence of an operation for that
    class. You are reading a computed triage, not producing one: do not
    reassign an outcome, and do not present a count as a number of resolved
    report flags.

    Three denominators, and all three belong in anything you say about the
    result. Coverage is every flag placed over every flag the reader
    returned. Performance is the smaller set an operation in this package
    could address at all; a flag class with no operation is counted in the
    first and excluded from this one. How much of the report was read is the
    third and is neither of the others: it is a count over the report's
    declared sections, it is reported only where the reader can supply it,
    and it is UNMEASURED otherwise. A figure over the flags read is not a
    figure over the report.

    An accepted edit reports `applied_awaiting_verification`, never
    `corrected`. This package measures against a restraint library whose
    standard deviations are not the archive's, so satisfying it says nothing
    about whether the report would still raise the flag. Only a new
    validation report settles that.
    """
    from depverdict.triage import triage
    try:
        t = triage(model, validation_report, maps=maps)
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except Exception as e:
        # A refusal still carries the denominator it could measure. The PDF
        # reader refuses a report whose declared counts do not reconcile.
        # That refusal concerns the outlier lists; the ligand-coverage
        # tables are separately accounted and are read before it, so their
        # coverage, which only the PDF can supply, is appended to the
        # message.
        #
        # Keyed on the attribute and not on the exception type, so any
        # reader that attaches it is reported and a reader that cannot is
        # silent.
        msg = f"{type(e).__name__}: {e}"
        cov = getattr(e, "ligand_geometry_coverage", None)
        if cov is not None:
            msg += ("\n\nThe ligand-geometry coverage WAS measured and does "
                    "not depend on the list above:\n  "
                    + _ligand_line(cov))
        return msg
    lines = [f"model   {t['model']}",
             f"report  {t['report']}"
             + ("  (PRELIMINARY)" if t["report_is_preliminary"] else ""),
             f"maps    {t['maps'] or 'none supplied'}", ""]
    # The XML reader returns no accounting. An absent accounting is not a
    # clean one, so that case prints "no list was reconciled" with the
    # reader's reason instead of a header over an empty table.
    acc = t["reader_accounting"]
    if acc:
        lines.append("flags read, each list checked against the count the "
                     "report states for it:")
        for k, v in acc.items():
            lines.append(f"  {k:14} {str(v['declared']):>5} declared, "
                         f"{v['parsed']:>5} read   {v['state']}")
    else:
        lines.append("flags read. NO LIST WAS RECONCILED against a declared "
                     "count:")
        lines.append("  " + (t.get("reader_accounting_absent_because")
                             or "this reader supplied no accounting, so a "
                                "short read would not have been detected"))
    lines.append("")
    lines.append(f"{t['flags_read']} flag(s), every one placed:")
    for k, v in t["counts"].items():
        if v:
            lines.append(f"  {k:32} {v}")
    lines += ["", "by flag class:"]
    for kind, d in sorted(t["by_flag_class"].items()):
        lines.append(f"  {kind:14} "
                     + ", ".join(f"{n} {o.replace('_', ' ')}"
                                 for o, n in sorted(d.items())))
    # The denominator lines are built where the triage is, so this surface
    # and the command line cannot state them differently. The report-level
    # one is UNMEASURED with a reader that supplies no section accounting.
    from depverdict.triage.run import denominator_lines
    lines += [""] + denominator_lines(t) + [
              f"applied    {t['applied_awaiting_verification']}, awaiting a "
              f"new report",
              f"refusals   {t['justified_refusals']} justified",
              "", t["verification_requires"], "", t["scope"]]
    return "\n".join(lines)


@mcp.tool()
def fix_geometry(model: str, out_dir: str, operations_json: str = "",
                 validation_report: str = "", structure_factors: str = "",
                 geometry_only: bool = False) -> str:
    """Correct covalent geometry by rigid operations or a zone refinement.
    Writes a new file.

    Moving coordinates requires density evidence. `structure_factors` is
    the reflection file the map comes from, and every accepted operation
    is measured against that map at its new coordinates; only a
    `supported` outcome permits an automatic move. The exception is a
    bond or angle at a standard amino acid inside a polymer, which is
    corrected by refining the residues around it, stopping short of any
    residue that is not a standard amino acid, against the same map with
    coot-mini-rsr. No judge runs on this call, so the operation decides:
    the refinement is applied only where its target reaches the
    library's bar, no restraint or peptide-link restraint satisfied on
    the input is pushed past COLLATERAL_Z, and no contact of the zone,
    symmetry mates included, crosses or deepens past the clash bar;
    otherwise the zone is left as it was read and the operation is
    declined with the reason. The density at every moved atom is
    recorded and is not a condition. Where the engine cannot run, or an
    atom of the zone takes part in a declared covalent, disulfide, metal
    or unknown-type link, whatever the partner, the operation is listed
    as not run, and the call fails and says why where nothing else was
    applied.
    Three or more angle and plane rows at such a residue are not
    collapsed to idealisation when a map is given. A run with neither
    `structure_factors` nor `geometry_only=True` is refused, because a
    result measured against the restraint library alone is a different
    claim and a reader cannot tell the two apart unless the run says so.

    Writes into `out_dir`, never beside an input, and the inputs are
    re-digested afterwards. With no `operations_json`, the package measures
    the model against the restraint library and proposes the operations
    itself; give a path to a JSON list to apply a specific one.

    Give `validation_report` to let the report select the targets instead
    of the library. The library's standard deviations are not the
    archive's, so the two lists differ and a bond can be an outlier against
    one and not the other. With a report, the library supplies only the
    value to move toward. Report which list was used, because the result is
    not reproducible without it. A report row names no alternate
    conformation, so a residue modelled in more than one is skipped and
    counted rather than guessed at.

    Measuring against the library is not the same as reading the report, and
    the disagreement has no consistent sign, so neither count bounds the
    other. Measured both ways: an order of magnitude more bond lengths
    exceed five library standard deviations on one model than the report
    lists, the library being tighter; and on another an ASN CA-CB-CG angle
    is inside five by the library and beyond it by the report, the library's
    esd being 1.5 against the report's implied 1.0, so there the library is
    looser and misses what the report flags. Use `triage_report` to see what
    the report itself raises, and do not describe a library outlier as
    something the archive flagged, or a library pass as something the
    archive accepted.

    Every operation is accepted or declined on its own evidence, and a
    decline is a result rather than a failure. Report the declines and the
    measurement behind each. Nothing here is evidence that the fit to the
    data improved: that needs a refinement and a new validation report.
    """
    import json as _json
    from depverdict.geometry import fix as _gfix, measure as _gmeas
    import gemmi
    try:
        if operations_json:
            raw = _json.loads(pathlib.Path(operations_json).read_text())
            ops = raw.get("operations", []) if isinstance(raw, dict) else raw
        else:
            st = gemmi.read_structure(model)
            st.setup_entities()
            if validation_report:
                targets, rt = _gfix.targets_from_report(validation_report, st)
                ops = _gfix.propose(
                    targets, st=st,
                    zone_refinement=bool(structure_factors)
                    and not geometry_only)
                source = (f"the validation report: {rt['rows_read']} row(s) "
                          f"in the correctable classes, {rt['converted']} "
                          f"converted, "
                          f"{rt['skipped_alternate_conformation']} skipped "
                          f"for an alternate conformation, "
                          f"{rt['skipped_residue_not_in_model']} naming a "
                          f"residue absent from the model")
            else:
                ops = _gfix.propose(
                    _gmeas.measure(st)["outliers"], st=st,
                    zone_refinement=bool(structure_factors)
                    and not geometry_only)
                source = ("the restraint library's own measurement, whose "
                          "standard deviations are tighter than the "
                          "archive's")
        rec = _gfix.apply(model, ops, out_dir,
                          sf=structure_factors or "",
                          geometry_only=bool(geometry_only))
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    out = [f"wrote {rec['output']}", f"record {rec['record']}", "",
           f"targets selected by {source}" if not operations_json
           else "targets supplied as a JSON operation list", "",
           f"{len(rec['operations_applied'])} applied, "
           f"{len(rec['operations_declined'])} declined, "
           f"{rec['atoms_moved']} atom(s) moved"]
    b, a = rec["outliers_before"], rec["outliers_after"]
    for k in ("bond_outliers", "angle_outliers", "plane_outliers"):
        out.append(f"  {k.replace('_', ' '):18} {b[k]} -> {a[k]}")
    if rec["operations_declined"]:
        out.append("\nDECLINED, each with the measurement that declined it:")
        for d in rec["operations_declined"][:20]:
            out.append(f"  {d['op']:9} {d.get('chain')}/{d.get('seqid')} "
                       f"{'-'.join(d['atoms']) if d.get('atoms') else ''}")
            out.append(f"      {d.get('declined')}")
            if d.get("identity_in_question"):
                out.append(f"      {d['identity_in_question']}")
    out += _gfix.zone_report_lines(rec)
    out += ["", f"inputs unchanged: {rec['inputs_unchanged']['intact']}",
            "", rec["scope"]]
    return "\n".join(out)


@mcp.tool()
def real_space_fit(model: str, maps: str,
                   validation_report: str = "",
                   out_dir: str = "", min_gain: float = 0.3) -> str:
    """Refit each flagged side chain to the density by rotating its
    torsions continuously, and report what the map says about the result.

    With `out_dir` it applies, and without it reads only. A side chain
    is moved only where rotating its torsions gains at least
    `min_gain` sigma on its weakest atom and the MolProbity gate
    accepts the result, so a move that improves the fit and worsens
    the clashscore is refused.

    Needs a map: the whole decision is what the density says at each
    conformation.

    Compared with `rotamers`: that tool decides from an NCS consensus,
    so it needs more than one copy of the chain and returns nothing for
    a structure with one. A strict majority of the scored copies cannot
    exist at one or two copies, where a conformation every copy is
    accepted at would leave none of them flagged. This route needs no
    second copy and is the one for those structures. Unlike a search
    over a rotamer library's modes it can also stop between them, which
    is where a refined side chain sits: on a control that scrambles a
    well-ordered side chain and asks for it back, a mode search lands
    19.5 degrees from the answer, which is the library's spacing, and
    this lands 3.5.

    Only torsions move, so every bond length and bond angle is preserved
    exactly and nothing proposed here can fail a geometry check. A wrong
    bond length stays wrong: this is not a full real-space refinement,
    which would relax every coordinate against a restraint target.

    The target maximised is the sum of 2mFo-DFc over the side-chain heavy
    atoms. A conformation is taken only if the weakest atom gains, because
    a sum can be carried by a well-ordered base while the tip sits in
    noise. Hydrogens move with the fragment and are not scored: a riding
    hydrogen's position is a construction and not an observation.

    On the read-only path `validation_report` restricts the targets to
    the rotamer and real-space outliers that report raises. Without it
    every residue carrying a torsion is a target, which is a larger and
    different question, and the output says which it answered. With
    `out_dir` the report is not consulted: every residue carrying a
    torsion is a target, as with `--fix-real-space` on the command line.

    Without `out_dir` nothing is written.
    """
    import gemmi

    from depverdict.diagnose import density as D
    from depverdict.geometry import library as _lib, real_space as _rs

    # Apply, where an output directory is given. The read-only path
    # below scores conformations and writes nothing; this one writes
    # and carries the same gate the command line uses, so the two
    # transports cannot diverge on what they will move.
    if out_dir:
        import os
        try:
            os.makedirs(out_dir, exist_ok=True)
            _targets = None
            if validation_report:
                from depverdict.triage.run import flags_from_report
                _flags, _rd = flags_from_report(validation_report)
                _targets = {(str(f["chain"]), int(f["resnum"]))
                            for f in _flags
                            if f.get("kind") in ("rotamer", "rsrz")}
                if not _targets:
                    return (f"{validation_report} raises no rotamer or "
                            f"real-space outlier, so there is nothing for "
                            f"this route to respond to. Nothing was "
                            f"written.")
            r = _rs.apply_fits(model, maps, out_dir, targets=_targets,
                               min_gain=min_gain, molprobity_gate=True)
        except FileNotFoundError as e:
            return f"No such file: {e}"
        except (OSError, ValueError) as e:
            return f"{type(e).__name__}: {e}"
        return "\n".join(f"  {k}: {v}" for k, v in r.items()
                          if not isinstance(v, (list, dict)))

    st = gemmi.read_structure(model)
    st.setup_entities()
    st.setup_cell_images()
    m = D.Maps(maps)
    m.assert_matches_model(st)
    L = _lib.restraints({r.name for ch in st[0] for r in ch})

    want = None
    head = []
    if validation_report:
        from depverdict.triage.run import flags_from_report
        flags, _rd = flags_from_report(validation_report)
        want = {(str(f["chain"]), int(f["resnum"])) for f in flags
                if f.get("kind") in ("rotamer", "rsrz")}
        head.append(f"targets from the report: {len(want)} residue(s) "
                    f"flagged as a rotamer or real-space outlier")
    else:
        head.append("no validation report given, so every residue "
                    "carrying a side-chain torsion is a target. That is "
                    "a larger question than responding to a report.")

    rows = []
    for ch in st[0]:
        for res in ch:
            if want is not None and (ch.name, res.seqid.num) not in want:
                continue
            comp = L.get(res.name)
            if comp is None:
                continue
            r = _rs.refine_residue(st, res, comp.rt, m,
                                   chain_name=ch.name,
                                   seqid=res.seqid.num)
            if r.get("weakest_before") is not None:
                rows.append(r)

    if not rows:
        return ("\n".join(head) + "\n\nNo side chain could be measured: "
                "either none was targeted, or none carries a torsion this "
                "can rotate, or the density could not be read at any. "
                "THAT IS NOT A CLEAN BILL, it is an empty comparison.")

    gain = [r for r in rows if r.get("applied")]
    out = head + ["", f"{'residue':>12} {'comp':<5} {'weakest':>16} "
                      f"{'moved':>8}  verdict"]
    for r in sorted(rows, key=lambda x: -(x.get("gain_sigma") or 0)):
        out.append(
            f"{r['chain']}/{r['seqid']:<9} {r['comp']:<5} "
            f"{r['weakest_before']:>6.2f} ->{r['weakest_after']:>6.2f} "
            f"{r['largest_torsion_change_deg']:>7.1f}d  "
            f"{'would improve' if r.get('applied') else 'under the bar'}")
    out += ["",
            f"{len(gain)} of {len(rows)} side chain(s) gain at least "
            f"{_rs.MIN_GAIN_SIGMA} sigma on their weakest atom by "
            f"rotating torsions alone.",
            "NOTHING WAS WRITTEN.",
            "WHAT THIS DOES NOT ESTABLISH: that a conformation it prefers "
            "is correct, nor that moving it would lower a report's "
            "real-space score, which is computed over the whole residue "
            "including the backbone this does not move."]
    return "\n".join(out)


@mcp.tool()
def rotamers(model: str, maps: str, validation_report: str = "") -> str:
    """Decide, for every side chain a rotamer evaluator flags, whether the
    evidence supports moving it.

    Needs a map. The decision rests on what the density says at each copy of
    a flagged residue, and without one there is nothing to compare.

    A correction is proposed only where a strict majority of the copies the
    evaluator scored agree, within a stated tolerance in every torsion, on a
    conformation the evaluator accepts; where that conformation's side-chain
    density exceeds the flagged copy's; and where the flagged copy is itself
    below the value this package treats as placed by the map. Every other
    flag is returned with the condition it failed.

    The abstentions are the larger part of the answer. A position whose
    flagged copies hold the better-supported conformation is reported and
    left alone: moving it would take well-ordered model and change it to
    improve a percentile. Nothing is written by this tool.

    `validation_report` restricts the targets to the non-rotameric side
    chains that report raises. Without it the targets are every outlier the
    local evaluator finds, which is a superset and answers a different
    question from "respond to this report". The output names which list was
    used.
    """
    from depverdict.geometry import rotamer as _rota
    flags = None
    if validation_report:
        from depverdict.triage.run import flags_from_report
        try:
            rows, _acct = flags_from_report(validation_report)
        except Exception as e:                              # noqa: BLE001
            return (f"the validation report could not be read, so no "
                    f"target set was built and nothing was measured. "
                    f"{type(e).__name__}: {e}")
        flags = [(r["chain"], int(r["resnum"]), r.get("icode", ""), "",
                  r["resname"])
                 for r in rows if r["kind"] == "rotamer"]
        if not flags:
            return (f"{validation_report} raises no non-rotameric side "
                    f"chain, so there is nothing for this route to respond "
                    f"to. Nothing was measured.")
    try:
        res = _rota.propose(model, maps, flags=flags)
    except _rota.EvaluatorFailed as e:
        return f"NOTHING WAS MEASURED. {e}"
    except Exception as e:                                  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    lines = [f"{res['chains_in_model']} chain(s), "
             f"{res['outlier_chain_residues']} flagged chain-residue(s), "
             f"evaluator {res['evaluator']}",
             "targets: " + (f"the {len(flags)} non-rotameric side chain(s) "
                            f"{validation_report} raises"
                            if flags is not None else
                            "every outlier the local evaluator finds, which "
                            "is a superset of what a report raises"), ""]
    for row in res["accounting"]:
        tag = (f"{row.get('chain', '?')} {row['seqid']}"
               f"{row.get('icode', '') or ''} {row['comp']}")
        lines.append(f"{tag:<16s} {row['case']}")
        lines.append(f"    {row['why']}")
    lines += ["", f"cases: {res['cases']}",
              f"every flagged chain-residue carries exactly one case: "
              f"{res['accounting_covers_every_considered_flag']} "
              f"({res['accounting_entries']} entry(ies) for "
              f"{res['considered_chain_residues']} flag(s))",
              "",
              f"WHAT THIS DOES NOT ESTABLISH: "
              f"{res['what_this_does_not_establish']}"]
    if res["operations"]:
        lines.append("")
        lines.append(f"{len(res['operations'])} operation(s) proposed. "
                     f"Apply with fix_rotamers, which writes into a "
                     f"directory you name and never beside an input.")
    return "\n".join(lines)


@mcp.tool()
def fix_rotamers(model: str, maps: str, out_dir: str) -> str:
    """Apply what `rotamers` proposes, then re-run the evaluator on the file
    that was written.

    The decision and the operation can agree with each other and both be
    wrong, as a planarity correction can satisfy a restraint library whose
    planes stop at a monomer boundary while a validation report's span two
    residues. The written model is therefore judged by a separate
    instrument. The evaluator is the program the archive's own pipeline
    runs, so its verdict on the written model is the closest thing to a
    report obtainable without submitting one. It is not a report, and a
    report is the authority.

    The input is never modified and nothing is written beside it.
    """
    from depverdict.geometry import rotamer as _rota, fix as _rfix
    try:
        res = _rota.propose(model, maps)
    except _rota.EvaluatorFailed as e:
        return f"NOTHING WAS MEASURED AND NOTHING WRITTEN. {e}"
    except Exception as e:                                  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    if not res["operations"]:
        return ("Nothing to apply: the decision abstained on every flagged "
                "side chain. That is not a failure and it is not a pass. "
                "Run `rotamers` for the condition each flag failed.\n\n"
                f"cases: {res['cases']}")
    try:
        # The same map the decision was made from, as on the command line.
        out = _rfix.apply(model, res["operations"], out_dir,
                          "rotamers_corrected.cif", sf=maps)
    except Exception as e:                                  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    lines = [f"wrote {out['output']}",
             f"{len(out['operations_applied'])} applied, "
             f"{len(out['operations_declined'])} declined, "
             f"{out['atoms_moved']} atom(s) moved",
             f"restraint library {out['outliers_before']} -> "
             f"{out['outliers_after']} over "
             f"{out['restraints_evaluated']} restraint(s)"]
    for d in out["operations_declined"]:
        lines.append(f"  DECLINED {d.get('chain')} {d.get('seqid')}: "
                     f"{d.get('declined')}")
    try:
        before = _rota.evaluate(model)["rows"]
        after = _rota.evaluate(out["output"])["rows"]
    except _rota.EvaluatorFailed as e:
        lines += ["", f"The evaluator could not be re-run on the written "
                      f"model, so NOTHING here says a flag cleared: {e}"]
        return "\n".join(lines)
    ob = {k for k, v in before.items() if v["outlier"]}
    oa = {k for k, v in after.items() if v["outlier"]}
    lines += ["",
              f"evaluator on the written model: {len(ob)} outlier(s) -> "
              f"{len(oa)}",
              f"  cleared: {sorted('/'.join(str(x) for x in k) for k in (ob - oa))}",
              f"  NEW:     {sorted('/'.join(str(x) for x in k) for k in (oa - ob))}",
              "  This is the same program the archive's pipeline uses, on a "
              "different build. A validation report is the authority."]
    return "\n".join(lines)


@mcp.tool()
def end_to_end(model: str, out_dir: str, structure_factors: str = "",
               maps: str = "", timeout: int = 900,
               max_cycles: int = -1,
               maps_policy: str = "",
               restraint_dictionary: str = "",
               structural_ions: str = "",
               observation: str = "",
               validation_report: str = "",
               refinement_script: str = "",
               compare_to: str = "",
               ligand_identity: str = "",
               ligand_name: str = "",
               as_json: bool = False,
               i_am_sending_this_to_wwpdb: bool = False,
               r_free_max_rise: float | None = None,
               free_set: str | None = None) -> str:
    """The whole chain, judged by two archive metrics no target selection reads.

    `refinement_script` is the depositor's REFMAC script; the loop's
    refinement and measurements then run under its protocol.

    `r_free_max_rise` is the local loop's bar on R-free against the run's
    input, applied where both R-free values are measured, as `improve`
    takes it: omitted (null) for the default, otherwise
    a value from 0 up to the tolerance within which the program's own
    comparison of two archive reports treats an R-free change as noise.
    A value outside that range is refused before anything runs or is
    sent. The bar applied is in the record's `local_loop`, and the reply
    states it where it differs from the default.

    `free_set` is the test set the local loop uses where
    `structure_factors` is a structure-factor mmCIF whose status column
    and free-flag column name different test sets, as `improve` takes it:
    'status' or 'flag'. Such a file without a choice is refused before
    anything runs or is sent, with both sets and their sizes. The choice
    is in the record's `local_loop`, and the reply states it where it
    was applied.

    `as_json` returns the run's record as named fields, the record the
    command line's --json prints: `verdict` (the archive's), `execution`,
    `local_stop_reason`, `exit`, `coordinates_changed`, `adjudicated`,
    the steps and the reports. Without it the reply is prose whose first
    line states the execution state when the run did not complete.

    `restraint_dictionary` is needed for any model carrying a component
    the monomer library does not define, and `structural_ions` names the
    modelled ions that belong to the structure. Both reach the local
    loop exactly as `improve` passes them.

    Every modelled component is identified before the first report is
    requested, and recoded only where its coordinates are one current
    dictionary stereoisomer exactly; the readings are in the record's
    `identification`. `ligand_identity` names components the user knows,
    as "A/301=TAR,B/1=XYZ", the form `identify_components` takes: each
    is compared with the named code instead of being searched, recoded
    to it only on an exact match, and otherwise put to the depositor.
    `ligand_name` names components by the name they are known by, as
    "A/301=caffeine", the form `identify_components` takes: the name is
    resolved against the local dictionary's released components and the
    component is recoded before the first report only where it resolves
    to one component and the model is that stereoisomer exactly. A
    blocker the name resolves is checked again on the recoded copy, and a
    named component the name did not recode is not searched.

    Fetches a validation report for the input, runs the deposition
    check, runs the local decision loop until a registered stop
    condition fires, and where the model changed fetches a second
    report so that the archive measures the result.

    **Bounded at two fetches, and it is one round rather than an
    iteration.** The second report is read by nothing that chooses an
    operation, so no choice here is made by watching the verdict being
    reported. Iterating until the report stopped improving would make
    the archive the selector outright.

    **The first report steers the selection, so four of the six judged
    metrics are not independent evidence.** Its per-residue flags are
    what the policy reads to pick targets, which makes `clashscore`,
    `percent-RSRZ-outliers`, `percent-rama-outliers` and
    `percent-rota-outliers` target-selected: the instrument that chose
    the work also scores it, and a movement in those four is technical
    compatibility rather than independent benefit. Only `DCC_R` and
    `DCC_Rfree` are held out of the selection and carry the
    comparison. `depverdict.endtoend.SELECTED_FROM_FIRST_REPORT` is the
    per-metric record of which is which, and `PRIMARY_METRICS` beside
    it is exactly the held-out pair. Held out of the selection is not
    held out of the loop: the archive recalculates R-free on the same
    free reflections the loop uses to keep or refuse a change, so
    `DCC_Rfree` is an external cross-check and not a blind test.

    **The verdict is issued on the held-out endpoints only.** A gain
    confined to the four target-selected metrics returns
    `IMPROVED_ON_TARGETED_METRICS_ONLY` at a non-zero status, not
    `IMPROVED_ON_THE_ARCHIVE`, so a reader cannot take technical
    compatibility for benefit.

    **The pair narrows further on a run that refined.** `DCC_R` is
    the archive's own recalculation of R-work, which a refinement
    moves directly, so an operation that optimises the global fit
    drops `DCC_R` from the endpoints and leaves `DCC_Rfree` alone.
    `depverdict.endtoend.primary_endpoints` reports the pair actually in
    force for a run and which metric it dropped. An operation the
    catalogue does not carry, or carries with an empty `disturbs`
    field, counts as refining: an undeclared operation has not been
    shown to leave R-work alone.

    Requires `i_am_sending_this_to_wwpdb=true`, since it transfers.
    Given `validation_report`, a report already held for this model, the
    chain fetches no baseline, and without consent it makes no request
    at all and judges the result locally.
    Use `improve`, or the command line's `--improve`, for the same local
    loop with no transfer at all.

    Where the model changed and the second report could not be
    obtained, the verdict is NOT_JUDGED and the model must not be
    deposited on this run's evidence.
    """
    from depverdict import endtoend as _e2e
    from depverdict import fetch_report as _fr
    named = {}
    for item in [x for x in (ligand_identity or "").split(",") if x.strip()]:
        w, sep, c = item.partition("=")
        if not sep or not w.strip() or not c.strip():
            return (f"NOT RUN.\n\nligand_identity takes CHAIN/SEQID=CODE, "
                    f"given {item!r}")
        named[w.strip()] = c.strip()
    from depverdict.ligand import by_name as _bn
    try:
        names = _bn.assignments(ligand_name or "")
    except ValueError as exc:
        return f"NOT RUN.\n\nligand_name: {exc}"
    try:
        got = _e2e.chain(
            model, out_dir, structure_factors=structure_factors,
            maps=maps, timeout=timeout,
            # `-1` means the registered default and `0` means zero
            # cycles, as on the command line, which reports
            # `stop_reason: budget` for a zero-cycle arm. The `improve`
            # tool below takes `max_cycles: int = 0` and forwards
            # `max_cycles or None`, so there `0` selects the default.
            # A negative sentinel cannot collide with a real budget.
            **({} if max_cycles < 0 else {"max_cycles": max_cycles}),
            # `maps_policy` mirrors the command-line option. An empty
            # string means the module's declared default; an
            # unrecognised value is refused by `chain` and returned
            # below as NOT RUN.
            **({} if not maps_policy else {"maps_policy": maps_policy}),
            libin=_one_libin(restraint_dictionary) or None,
            refinement_script=refinement_script or None,
            compare_to=compare_to or None,
            structural_ions=structural_ions or None,
            observation=observation or None,
            report_before=validation_report or "",
            ligand_identity=named or None,
            ligand_name=names or None,
            r_free_max_rise=r_free_max_rise,
            free_set=free_set,
            # Consent is the literal `True`, not any truthy value.
            # `bool("false")`, `bool("no")` and `bool("0")` are all
            # True, so wrapping this in bool() would pass consent to
            # the gate downstream for a value that reads as refusal.
            # An in-process caller gets no schema coercion: the
            # decorator leaves a plain function.
            **{_fr.CONSENT_ARG: i_am_sending_this_to_wwpdb is True})
    except _fr.UploadRefused as exc:
        return f"REFUSED, and nothing was sent or run.\n\n{exc}"
    except _e2e.ChainRefused as exc:
        return f"NOT RUN.\n\n{exc}"
    # The execution state is printed before the verdict, because a
    # client reads the first line. Where an accepted edit is followed by
    # a failure, the comparison verdict is true of the last saved
    # coordinates and the run still did not finish, so the first line
    # states that the run did not complete and an intermediate model is
    # not taken for a completed run.
    if as_json:
        return json.dumps(got, indent=2, default=str)
    _ex = got.get("execution")
    _lead = []
    if _ex and _ex != "completed":
        _lead = [
            f"RUN DID NOT COMPLETE: execution={_ex}, "
            f"exit={got.get('exit')}, "
            f"local_stop_reason={got.get('local_stop_reason')}",
            f"  {got.get('execution_why') or 'see the steps below'}",
            "  The archive comparison below is a true observation about "
            "the last saved coordinates AND the run did not finish. Do "
            "not report it as a completed intervention.",
            "",
        ]
    lines = _lead + [f"VERDICT: {got['verdict']}", f"  {got['why']}", "",
             f"execution: {_ex}   exit: {got.get('exit')}   "
             f"coordinates_changed: {got.get('coordinates_changed')}   "
             f"adjudicated: {got.get('adjudicated')}",
             f"archive fetches: {got['fetches_performed']} of "
             f"{got['fetch_bound']} permitted"]
    lines += [f"  {s}" for s in got.get("steps", [])]
    from depverdict.refine import cycle as _cycle
    _bar_said = _cycle.r_free_max_rise_statement(
        (got.get("local_loop") or {}).get("r_free_max_rise"))
    if _bar_said:
        lines.append(f"  {_bar_said}")
    from depverdict.orchestrate import driver as _drv_fs
    _free_said = _drv_fs.free_set_statement(
        (got.get("local_loop") or {}).get("free_set"))
    if _free_said:
        lines.append(f"  {_free_said}")
    if (got.get("local_loop") or {}).get("ran"):
        from depverdict.orchestrate import questions as _questions
        lines.append("")
        lines += _questions.summary_lines(
            got.get("questions_for_the_depositor"))
    arch = got.get("archive")
    if arch:
        lines.append("")
        lines.append("what the ARCHIVE measured, worse first:")
        for m in arch["metrics"]:
            lines.append(f"  {m['direction']:9s} {m['metric']:24s} "
                         f"{m['before']} -> {m['after']}")
    if got.get("what_this_does_not_establish"):
        lines.append("")
        lines.append("WHAT THIS DOES NOT ESTABLISH: "
                     + got["what_this_does_not_establish"])
    return "\n".join(lines)


@mcp.tool()
def what_would_be_sent(model: str, structure_factors: str = "",
                       maps: str = "") -> str:
    """List every file a report fetch would transfer. Opens no connection.

    Call this before `fetch_validation_report` to see exactly what would
    leave the machine. It performs no network access, so it is safe to
    run on anything, and it reports whether the fetcher is available
    here.
    """
    from depverdict import fetch_report as _fr
    plan = _fr.what_would_be_sent(model, structure_factors, maps)
    av = _fr.available()
    out = [f"a fetch would send {plan['file_count']} file(s) to "
           f"{plan['destination']}:"]
    for k in ("model", "structure_factors", "maps"):
        if plan[k]:
            out.append(f"  {k:18s} {plan[k]}")
    out.append("")
    out.append(plan["note"])
    out.append("")
    if av["usable"]:
        out.append(f"the fetcher is available: {av['program']}")
    else:
        out.append(f"NOT AVAILABLE here, so a fetch would report "
                   f"could-not-run rather than a clean report: "
                   f"{av['why']}")
    out.append("")
    out.append(f"to permit the transfer, pass {_fr.CONSENT_ARG}=true to "
               f"fetch_validation_report")
    return "\n".join(out)


@mcp.tool()
def fetch_validation_report(
        model: str, out_dir: str, structure_factors: str = "",
        maps: str = "", timeout: int = 900,
        i_am_sending_this_to_wwpdb: bool = False) -> str:
    """Obtain a wwPDB validation report by sending the model to the service.

    **This transfers the model, and the structure factors when supplied,
    to the wwPDB validation service.** Those are unreleased coordinates
    unless the entry is already public, so the transfer is refused
    unless `i_am_sending_this_to_wwpdb=true`. Call
    `what_would_be_sent` first to see what would go; it opens no
    connection.

    Supply `structure_factors` as mmCIF to get the data-related and
    real-space metrics; without them the report carries neither.

    The XML this returns is the service's own artefact and is read
    unmodified by `read_validation_report`, `triage_report`,
    `diagnose_flags` and `restrain_from_report`.

    Where the fetcher is absent, this reports COULD NOT RUN rather than
    a clean report: nothing is established about the model.
    """
    from depverdict import fetch_report as _fr
    try:
        got = _fr.fetch(
            model, out_dir, structure_factors=structure_factors,
            maps=maps, timeout=timeout,
            # Consent is the literal `True`, not any truthy value.
            # `bool("false")`, `bool("no")` and `bool("0")` are all
            # True, so wrapping this in bool() would pass consent to
            # the gate downstream for a value that reads as refusal.
            # An in-process caller gets no schema coercion: the
            # decorator leaves a plain function.
            **{_fr.CONSENT_ARG: i_am_sending_this_to_wwpdb is True})
    except _fr.UploadRefused as exc:
        return f"REFUSED, and nothing was sent.\n\n{exc}"
    except _fr.InputNotAccepted as exc:
        return f"INPUT NOT ACCEPTED, and nothing was sent.\n\n{exc}"
    except _fr.FetchUnavailable as exc:
        return (f"COULD NOT RUN, so nothing is established about this "
                f"model.\n\n{exc}")
    lines = [f"report written: {got['report_xml']}"]
    if got["report_pdf"]:
        lines.append(f"pdf written   : {got['report_pdf']}")
    lines.append(f"sent {got['sent']['file_count']} file(s) via "
                 f"{got['program']} ({got['how']})")
    if got["phenix_version"]:
        lines.append(f"phenix: {got['phenix_version']}")
    lines.append("")
    lines.append(got["note"])
    lines.append("")
    lines.append(f"next: triage_report(model={model!r}, "
                 f"validation_report={got['report_xml']!r})")
    return "\n".join(lines)


@mcp.tool()
def read_validation_report(path: str, flagged_only: bool = True) -> str:
    """Parse a wwPDB validation report: the summary and what it complains about.

    This surface reads the report's XML, which carries the per-residue rows
    as data, and not the PDF. `triage_report` and the command line's
    `--triage` read either format and dispatch on the file's content; this one
    refuses a file that is not XML rather than returning a parser's message
    about it.

    Per residue the report carries the geometry flags (rama, rota, clashes) and
    wwPDB's own density fit (rsrz, rscc). Use it to see what is flagged; use
    diagnose_flags to decide what to do.

    The XML declares no per-list count and no section structure, so nothing
    here establishes that the whole report was read. That denominator comes
    from the PDF reader and is reported by `triage_report`.
    """
    from depverdict.diagnose.valreport import ValidationReport
    from depverdict.triage.run import looks_like_xml
    # An absent file is not a file in the wrong format, and the format test
    # answers False for both, so the two are separated before it runs.
    if not pathlib.Path(path).is_file():
        return (f"{path} is not a file, so nothing was read.")
    # The refusal names the format. An XML parser's "not well-formed" on a
    # PDF would read as a damaged report rather than as an intact report
    # given to the wrong tool.
    if not looks_like_xml(path):
        return (f"{path} is not XML, and this tool reads the validation "
                f"report's XML. Nothing was read. Use triage_report, which "
                f"dispatches on the file's content and reads the PDF a "
                f"depositor keeps, or supply the XML from the same "
                f"validation session.")
    try:
        v = ValidationReport(path)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    rows = v.flagged() if flagged_only else v.residues()
    out = [json.dumps(v.summary(), indent=2), "",
           f"{len(rows)} residue(s){' flagged' if flagged_only else ''}:"]
    for r in rows[:150]:
        out.append(f"  {r['chain']}/{r['resname']}{int(r['resnum'] or 0)}: "
                   f"{','.join(r.get('flags', [])) or '-'}  "
                   f"rsrz={r['rsrz']} rscc={r['rscc']} B={r['owab']}")
    if len(rows) > 150:
        out.append(f"  ... {len(rows)-150} more")
    return "\n".join(out)


@mcp.tool()
def ncs_consensus(model: str) -> str:
    """Compare a residue's conformation across NCS copies.

    Not validated as a predictor: on a held-out benchmark of 96 entries this
    classification does not predict whether an expert rebuilding system leaves
    a residue alone (0.925 vs 0.921). Disagreement between copies is
    informative about how well determined a region is, and the evidence status
    is returned with every result.

    Use it to decide where to look, not as a reason to act.
    """
    import gemmi
    from depverdict.diagnose import ncs
    try:
        st = gemmi.read_structure(model)
        st.setup_entities()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    r = ncs.systematic_outliers(st)
    lines = [r["evidence_banner"], "",
             f"NCS groups: {r['ncs_groups']} sizes {r.get('group_sizes')}", ""]
    for kind in ("systematic", "isolated", "poorly_determined"):
        lines.append(f"{kind} ({len(r[kind])}):")
        for p in r[kind][:25]:
            lines.append(f"  {p['residue']}{p['seqid']}  outlier in "
                         f"{p['n_outlier_copies']}/{p['n_copies']} copies, "
                         f"spread {p['phi_spread_deg']}/{p['psi_spread_deg']} deg")
        lines.append("")
    return "\n".join(lines)


@mcp.tool()
def check_ligands(model: str, maps: str = "", expect_smiles: str = "",
                  expect_code: str = "", ligand: str = "",
                  restraint_dictionary: str = "") -> str:
    """Ligands: identity against the CCD, density support, restraint coverage.

    Read-only. One report covering the four questions that matter about a
    ligand before deposition:

      is it the compound its code names   atom names and elements against the
                                          wwPDB Chemical Component Dictionary,
                                          read from a local copy; chirality
                                          against the CCD conformer
      is it supported by the experiment   per-atom density and a local
                                          correlation, needs `maps`
      is it declared properly             _chem_comp, the non-polymer entity,
                                          and any covalent link that the
                                          coordinates imply and _struct_conn
                                          does not state
      will refinement keep it             whether the component is in the
                                          monomer library REFMAC reads

    `expect_smiles` is the compound you believe is in the crystal. It is
    resolved to a CCD code through an InChIKey comparison and compared with
    each modelled ligand on the heavy-atom skeleton.

    Scope: bond order, aromaticity, tautomer and protonation are not observed
    by an ordinary X-ray experiment, so a SMILES cannot be verified against
    the density. What can be compared is the connectivity, the elements and,
    where the geometry supports it, the configuration at a stereocentre. The
    report says so with every comparison.

    `maps` is a map-coefficients MTZ from your refinement. Without it the
    chemistry and the annotations are still checked and the density is not,
    which is reported as unchecked rather than as a pass.
    """
    from depverdict.ligand.report import full_report, text as ligtext
    try:
        return ligtext(full_report(
            model, maps=maps, smiles=expect_smiles,
            expect_code=expect_code, ligand=ligand,
            restraint_dictionary=_one_libin(restraint_dictionary) or ""))
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


@mcp.tool()
def ligand_identity(model: str, smiles: str = "", expect_code: str = "",
                    ligand: str = "") -> str:
    """Resolve what the modelled ligands are, as JSON. Read-only.

    Use this to turn "here is the SMILES of my compound" into a CCD code and an
    atom-name mapping. The mapping is what makes renaming to CCD nomenclature
    possible, and it is withheld when several mappings differ in ways molecular
    symmetry does not explain, because renaming from a guess would permute atom
    names in a way that could not be checked afterwards.

    An ambiguity that is only molecular symmetry (the four oxygens of a
    sulfate, the methyls of a tert-butyl) is reported as such and does not
    block a renaming: the experiment cannot tell those atoms apart either, so
    the assignment among them is a naming convention.
    """
    from depverdict import ligand as L
    try:
        return json.dumps(L.identity(model, smiles=smiles,
                                     expect_code=expect_code, ligand=ligand),
                          indent=2)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def diagnose_tls(model: str, structure_factors: str = "",
                 refinement_script: str = "") -> str:
    """How a TLS-refined model must be fixed, decided from the file and data.

    Read-only. Nothing is written and nothing is uploaded.

    Use this when a deposition check reports `format.tls_needs_anisou`. That
    finding says the file states TLS groups and carries no anisotropic
    displacement parameters, which is refused at deposition, and that there
    are two repairs which are not interchangeable. This decides which.

    The two repairs answer a factual question, not a preference: are the
    deposited B factors residual, in which case the TLS contribution is
    missing from them and must be written in with TLSANL, or are they
    already total, in which case the records are redundant and must be
    dropped? Writing in a contribution the parameters already carry
    double-counts it; dropping records whose contribution is missing
    deposits an understated displacement.

    Three witnesses, each of which can decline. The B-factor distribution,
    which needs nothing but the model. The magnitude the translational
    tensors imply, which says how much the choice matters rather than which
    way it goes. And the data's own preference, from two zero-cycle
    refinements differing only in whether the records are present, which
    needs `structure_factors`.

    A verdict requires two witnesses that agree, and otherwise the answer is
    UNDECIDED with every reading attached. UNDECIDED is not permission to
    pick either repair: it means the cheap evidence does not settle which
    one is right, and the file still cannot be deposited as it stands.

    The data witness is structurally weak with one TLS group and declares so
    itself. A single group contributes close to a uniform B offset, which the
    overall anisotropic scale factor absorbs, so an unchanged R is
    uninformative rather than neutral. Measured on two structures: several
    groups moved R measurably, one group not at all, and the refinement log
    confirmed the tensors were read in both.

    `refinement_script` is a further witness and the only decisive one.
    A REFMAC script naming `tlsd` beside `refi bref ISOT` states that the
    file's displacement parameters are residual, which the coordinates
    themselves never say. Without it the two cheap witnesses can disagree
    and the verdict is then UNDECIDED, so supply the script that produced
    the model whenever it exists: it is read, not run.

    Returns the verdict, the witnesses and their readings as JSON.
    """
    try:
        from depverdict.diagnose import tls
        return json.dumps(
            tls.diagnose(model, structure_factors,
                         refinement_script=refinement_script),
            indent=2)
    except Exception as e:                                  # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def ligand_density(model: str, maps: str, ligand: str = "",
                   expect_heavy_atoms: int = 0,
                   blobs: bool = True) -> str:
    """Per-atom density for every ligand, plus unmodelled difference blobs.

    Read-only. `maps` is a map-coefficients MTZ (FWT/PHWT, and DELFWT/PHDELWT
    for the blobs) from your own refinement; nothing is uploaded.

    The verdict comes from the per-atom density, which names the atoms that are
    not supported. The local correlation is reported next to it with no
    threshold applied, and as a percentile of this entry's own residues rather
    than against a borrowed constant, because a cut-off taken from residue
    practice is measurably wrong for waters and ligands have the same problem
    with the opposite sign.

    No change is ever recommended because a fit statistic would improve.
    Deleting ligand atoms raises the correlation of the atoms that remain,
    because the deleted ones no longer contribute to it, and lowering
    occupancy scales the calculated density at the atom and can improve a fit
    statistic whether or not the lower occupancy is right.

    The blob report finds unmodelled density and does not fit anything into it.
    Volumes are given at three contour levels because a blob's volume is a
    function of where the contour is drawn. Each blob also carries the number
    of heavy atoms its volume could hold, and with `expect_heavy_atoms` the
    comparison against a specific compound is made directly.

    That comparison runs in one direction only. A blob too small for the
    compound is reported as below the capacity bar, which is not calibrated
    and is not a refutation. A blob large enough supports nothing, because
    disordered solvent, a cryoprotectant, a buffer component and a
    crystallisation additive all look the same and are all more common than
    the compound of interest.
    """
    from depverdict import ligand as L
    try:
        return json.dumps(L.assess(model, maps=maps, ligand=ligand,
                                   blobs=blobs,
                                   expect_heavy_atoms=expect_heavy_atoms),
                          indent=2)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def ligand_restraints(codes: str = "", model: str = "",
                      out_dir: str = "", smiles: str = "",
                      name: str = "") -> str:
    """Will REFMAC know these ligands, and generate the dictionary if not.

    With `codes` (comma separated) or `model`, this reports coverage and writes
    nothing. With `out_dir` plus either a single code or a `smiles`, it runs
    AceDRG into that directory and asserts the result: the dictionary must
    exist, parse, define atoms, and match the CCD's atom names when the CCD was
    the source.

    A component absent from the monomer library is the usual reason a ligand
    does not survive a refinement, which is why depverdict.refine.refmac
    compares the ligand inventory before and after every run and raises if
    anything was lost.
    """
    from depverdict.ligand import restraints as R
    try:
        if out_dir and (smiles or (codes and "," not in codes)):
            return json.dumps(R.generate(out_dir,
                                         code="" if smiles else codes.strip(),
                                         smiles=smiles, name=name), indent=2)
        if model:
            import gemmi
            st = gemmi.read_structure(model)
            st.setup_entities()
            return json.dumps(R.coverage(st), indent=2)
        return json.dumps(
            R.coverage([c.strip() for c in codes.split(",") if c.strip()]),
            indent=2)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def identify_components(model: str, out_dir: str = "",
                        ligand_identity: str = "",
                        ligand_name: str = "") -> str:
    """Identify every modelled component and propose the corrections.

    Read-only without `out_dir`. The composition decides the compound, the
    measured ring state the form, the bond topology the component, and a
    graph isomorphism maps the atom names. Where two candidates differ only
    in stereochemistry both are reported and neither is proposed.

    With `out_dir`, the corrections that could be mapped atom for atom are
    applied to a copy written there, as a code change and an atom rename
    together. No atom is moved and nothing is refined.

    It does not say whether the ligand is supported by the density; that
    is `ligand_density`.

    Every component's hand at each stereocentre is compared with its
    dictionary, and where they differ the dictionary's stereoisomers with
    the same connectivity are listed with how far each is from the model.
    `ligand_identity` names components the user knows, as
    "A/301=ATP,B/1=XYZ": those are taken as given and not identified.

    `ligand_name` names components by the name they are known by, as
    "A/301=caffeine,B/2=glucose"; a comma starts a new item only where
    `CHAIN/SEQID=` follows it, so a chemical name may carry commas. The
    released components the local dictionary names so are the candidates
    and the modelled atoms decide: where one holds the modelled skeleton
    with no atom absent but leaving atoms at a covalent link, and the
    dictionary copy is current, it is recoded with `out_dir`. Otherwise
    nothing is written, and the question for the depositor (the
    candidates, the absent atoms, or the dictionary copy and its date) is
    returned under `by_name`.
    """
    from depverdict.ligand import identify as _ident
    from depverdict.ligand import by_name as _bn
    try:
        named = {}
        for item in [x for x in (ligand_identity or "").split(",") if x.strip()]:
            w, sep, c = item.partition("=")
            if not sep:
                return json.dumps({"error": (
                    f"ligand_identity takes CHAIN/SEQID=CODE, given "
                    f"{item!r}")})
            named[w.strip()] = c.strip()
        names = _bn.assignments(ligand_name or "")
        return json.dumps(_ident.advise(model, apply_to=out_dir or None,
                                        supplied=named or None,
                                        names=names or None),
                          indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def compare_reports(reports: str) -> str:
    """Compare wwPDB validation reports issue by issue, and say whether the
    latest round still improved.

    `reports` is a JSON list of report XML paths, or a comma-separated
    list, in order: the input's report first and the latest last. Returns
    the latest report against the previous one and against the first: per
    class, which issues it no longer flags, still flags and flags for the
    first time. `saturated` is true when the latest round cleared no more
    issues than it introduced. Reports computed against different
    reflection data are not compared. A remaining issue can be an accurate
    description of weak data, so zero is not the target.
    """
    from depverdict.diagnose import report_issues as _ri
    try:
        s = reports.strip()
        paths = (json.loads(s) if s.startswith("[")
                 else [x.strip() for x in s.split(",") if x.strip()])
        return json.dumps(_ri.series(paths), indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def fix_ligands(model: str, operations: str, out_dir: str) -> str:
    """Apply ligand operations to a copy of the model, never in place.

    `operations` is a JSON list. Each entry names one operation and its target:

      {"op": "set_code", "chain": "L", "seqid": 1, "code": "UNL", "to": "ATP"}
      {"op": "rename_atoms", "chain": "L", "seqid": 1, "code": "ATP"}
      {"op": "set_occupancy", "chain": "L", "seqid": 1, "to": 0.8}
      {"op": "set_b_iso", "chain": "L", "seqid": 1, "to": 45.0}
      {"op": "set_altloc", "chain": "L", "seqid": 1, "to": "A"}
      {"op": "remove_atoms", "chain": "L", "seqid": 1, "atoms": ["O3G"]}
      {"op": "remove_instance", "chain": "L", "seqid": 9}
      {"op": "add_instance", "code": "ATP", "chain": "L",
       "centre": [12.3, 4.5, 6.7]}
      {"op": "add_instance", "code": "UNL", "chain": "L",
       "centre": [12.3, 4.5, 6.7], "smiles": "CC(=O)Nc1ccc(O)cc1"}

    depverdict decides nothing here: it applies what it is given, in order,
    all-or-nothing, to a new file in `out_dir`, and records the operations, the
    ligand inventory before and after and the digests of both files in
    `ligand_edits.json`. The record's `ligand_diff` reconciles every lost atom
    or ligand and every renamed atom with the operations:
    `losses_were_requested` or `renames_were_requested` is false where one was
    not asked for, and `unexpected_losses`, `unexpected_atom_losses` and
    `unexpected_renames` name them. Read both before using the output.

    Three things to know before proposing any of these.

    `remove_atoms` changes what the file claims. Truncating a protein side
    chain is safe because SEQRES still describes the residue. A ligand has no
    SEQRES, so what is left is either a partially modelled instance of the
    same component or a different component with its own code, and which it
    is has to be stated deliberately. Missing coordinates do not by
    themselves make it a different compound: a partially observed ligand
    keeps the code of the fully defined component, which is the archive's
    rule, so change the code only where independent chemical evidence
    supports a different species.

    `add_instance` places a conformer and does not fit it. No orientation is
    searched, no torsion adjusted, no map consulted. Fitting into density is
    Coot's job or phenix.ligandfit's.

    `add_instance` takes a conformer from one of three sources. `from_file` is
    coordinates you already have, and the only source with any relationship to
    the bound pose. `code` alone uses the CCD's own conformer for a known
    component, which carries the atom names deposition validates. `smiles`
    builds one with AceDRG for a compound that has no CCD entry, and returns
    the restraint dictionary from the same run because refinement needs it;
    its path is in the result's `generated` field, as data rather than prose.

    A SMILES that resolves to the code given uses the CCD's conformer instead.
    Resolution is by InChIKey, then its skeleton, then the heavy-atom formula,
    and it can fail to resolve a component that is in the dictionary (about 7
    percent on the exact key, and organometallics cannot be keyed at all).
    Failing to resolve gives a generated conformer, never a wrong one, and the
    record states which source was used.

    A conformer generated from a SMILES is one of many the molecule can adopt
    and bears no relationship to the one it adopts in the site. For anything
    with a rotatable bond it is a connectivity-correct starting object, not a
    pose. Say that when you offer it. The route is refused if the code
    already belongs to a different CCD component, because that would put a
    claim in the file the file does not support; UNL, UNK and UNX are exempt,
    since they assert nothing about identity.

    Nothing here has been refined, and no operation should be chosen because it
    would improve a statistic.
    """
    from depverdict.ligand import edit
    try:
        ops = json.loads(operations)
    except Exception as e:
        return json.dumps({"error": f"operations is not valid JSON: {e}"})
    if isinstance(ops, dict):
        ops = ops.get("operations", [])
    try:
        return json.dumps(edit.apply(model, ops, out_dir), indent=2)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def diagnose_hand(model: str, structure_factors: str = "",
                  out_dir: str = "", amplitudes: str = "") -> str:
    """Which hand of an enantiomorphic space-group pair the data support.

    When to call this. `check_deposition` reports that the model and the
    reflection file state different space groups. Where the two are an
    enantiomorphic pair, that is not a typo: the pair has identical
    systematic absences and identical Laue symmetry, so indexing and
    scaling cannot tell them apart and the label written at that stage is
    provisional. Only the structure solution settles it.

    What it measures. Three witnesses. Whether the two groups are a pair
    at all, derived from their symmetry operations. The fit, by refining
    the same coordinates against the same observations at zero cycles
    under each hand. And chirality, which is what makes the fit mean
    something: an enantiomorphic pair is by construction indifferent to
    the hand once the model is inverted too, so the fit alone cannot tell
    "the label is wrong" from "the model is inverted". A protein of
    L-amino acids inverted through the origin becomes D, and the monomer
    library says so.

    `amplitudes` is for the common case where the file carrying the
    disputed label holds intensities only, as a scaling output does.

    The verdict names a file, and it is usually the reflection file: the
    model is in the hand it was solved in. On a group with no
    enantiomorph it is NOT APPLICABLE, which is neither a pass nor a
    failure. With no reflection file, no refinement program or no monomer
    library it is UNDECIDED, naming what did not run, and UNDECIDED is
    not permission to pick a file.

    Not established: that the structure is correct, only which hand the
    data support. Nor whether anomalous columns assign their observations
    the right way round, which is a question about the indexing that a
    label does not answer.
    """
    from depverdict.diagnose import hand
    try:
        return json.dumps(hand.diagnose(model, structure_factors, out_dir,
                                        amplitudes=amplitudes),
                          indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def relabel_space_group(reflection_file: str, out_dir: str,
                        space_group: str) -> str:
    """Rewrite a reflection file's space group, and only that.

    Refused unless every reflection already lies in the asymmetric unit
    of the new group. That is the difference between a relabel, where no
    index moves, and a reindex, which is a different operation with
    different risks. The reflection count, every index, every intensity
    and every sigma are asserted unchanged, with the pattern of missing
    values compared separately because a missing number is NaN and NaN
    never equals itself.

    Not addressed: anomalous columns. Where the file carries them,
    whether `I(+)` and `I(-)` are the right way round in the new hand is
    a question about the indexing and is not answered here.
    """
    from depverdict.data import reflections
    try:
        return json.dumps(
            reflections.relabel(reflection_file, out_dir, space_group),
            indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def carry_free_set(intensities: str, flag_source: str,
                   out_dir: str) -> str:
    """Copy a free-R flag into a reflection file that has none.

    A deposition's structure-factor file should carry the observations
    and the test set the refinement withheld. Where those are in two
    files, the flag is copied, matched on Miller index.

    **A free set is never regenerated.** A fresh one puts reflections the
    refinement fitted into the test set, and every R-free computed
    afterwards is meaningless. A reflection the source does not cover is
    left missing, never guessed, and the count left unflagged is reported
    beside the count carried.
    """
    from depverdict.data import reflections
    try:
        return json.dumps(
            reflections.carry_free_set(intensities, flag_source, out_dir),
            indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def read_unmerged(observations: str = "", scaling_log: str = "") -> str:
    """CC-half and the data-collection annotations, from unmerged data.

    CC-half is the criterion most datasets are cut on and a merged
    reflection file does not carry it. Three sources, in order of
    preference: `_reflns_shell.pdbx_CC_half` in the model, which
    `check_deposition` already reads; a scaling log, an AIMLESS table or
    an XDS CORRECT.LP, whose value is the processing program's own; and
    the unmerged observations, from which it is computed here by
    splitting each reflection's observations into halves.

    A computed value is this package's own and carries a seed. A read
    value is the processing program's. The record says which, and a
    computed series should be run at several seeds before anything is
    read into its shape.

    The header of an unmerged file also records the wavelength,
    detector, oscillation range and frame range, several of which are
    deposition annotation a coordinate file often leaves unrecorded.
    """
    from depverdict.data import unmerged
    try:
        return json.dumps(
            unmerged.unmerged_evidence(observations or None,
                                       scaling_log=scaling_log or None),
            indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def repair_tls(model: str, out_dir: str, structure_factors: str = "",
               action: str = "expand", refinement_script: str = "",
               observation: str = "") -> str:
    """Repair a file that states TLS groups and carries no anisotropic U.

    Two repairs, and they are not interchangeable. `action="expand"`
    writes the TLS contribution into the displacement parameters, which
    declares that the deposited B factors are residual.
    `action="remove"` deletes the TLS records, which declares they are
    already total. Each is refused on a file stating the other, and the
    file's own statement outranks any inference from its numbers.

    Prefer `expand` where the evidence is thin. The two are not
    symmetric: expanding adds a quantity the file already describes and
    can be undone by subtracting it, while removing discards the tensors
    and cannot be undone.

    Neither moves an atom, and both assert it.

    `refinement_script` is the refinement program's own command script,
    where it is to hand. It states whether the parameters it wrote are
    residual or total, which is what decides between the two repairs on
    a file that does not say. `observation` is "amplitude" or
    "intensity" for a reflection file stating both.
    """
    from depverdict.diagnose import tls as diagnose_tls_mod
    from depverdict.fix import tls as fix_tls
    if action not in ("expand", "remove"):
        return json.dumps({"error": f"action must be 'expand' or "
                                    f"'remove', not {action!r}"})
    try:
        d = diagnose_tls_mod.diagnose(
            model, structure_factors, observation=observation,
            refinement_script=refinement_script)
        res = (fix_tls.expand_tls_into_adp(model, out_dir, diagnosis=d)
               if action == "expand" else
               fix_tls.remove_tls_records(model, out_dir,
                                          sf=structure_factors,
                                          diagnosis=d))
        return json.dumps(res, indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def paired_refinement(model: str, structure_factors: str, out_dir: str,
                      coarse_limit: float, fine_limit: float,
                      ncyc: int = 20,
                      restraint_dictionary: str = "") -> str:
    """Settle a resolution-limit question by comparing two limits properly.

    When to call this. `check_deposition` raises `data.resolution_supported`
    at UPSTREAM, or reports that no CC-half was supplied and the I/sigma
    trend is weak. That finding deliberately recommends no cutoff. This is
    what decides the particular case.

    Before calling it, look for CC-half. If the model states
    `_reflns_shell.pdbx_CC_half`, the check has already read it and the
    answer is in the finding. If it does not, ask for the scaling log:
    CC(1/2) in an AIMLESS table, CC1/2 in an XDS CORRECT.LP. That is
    cheaper than this and the archive wants those statistics anyway.

    What it does. Refines the same model twice, at `coarse_limit` and
    `fine_limit` in Angstroms with the coarser given first, carrying one
    free set through both, then scores both refined models at zero cycles
    over the reflections common to the two. Comparing each arm's R-free at
    its own limit is not a comparison: the numbers are over different
    reflections, and the finer arm's over weaker ones.

    What comes back. Both arms' R and R-free over the common set, the
    difference, a verdict of `the finer limit is supported`, `the coarser
    limit is preferred` or `not separated`, and the reading behind it. A
    difference smaller than 0.001 in R-free is reported as not separated,
    that being the precision REFMAC prints.

    Not established: where to cut. It compares the two limits given and
    says nothing about a third, and it is one model under one protocol.
    It refuses nothing and is not a gate.
    """
    from depverdict.refine import paired
    try:
        return json.dumps(
            paired.run(model, structure_factors, out_dir,
                       coarse=coarse_limit, fine=fine_limit, ncyc=ncyc,
                       libin=_one_libin(restraint_dictionary)),
            indent=2, default=str)
    except Exception as e:                                   # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def refine(model: str, structure_factors: str, out_dir: str,
           restraint_dictionary: str = "", ncyc: int | None = None,
           observation: str = "",
           allow_ligand_loss: bool = False,
           refinement_script: str = "") -> str:
    """Refine the model against the data with REFMAC5. Writes into `out_dir`.

    Returns the refinement's own numbers: the MTZ column labels that were
    detected, R and R-free before and after with their deltas, the cycle
    table, the ligand inventory across the run, the output paths, and whether
    the inputs are still byte-identical.

    Four constraints, which are why this is a tool rather than a shell
    command.

    `out_dir` is refused if it sits inside an input's directory tree, and
    every input is digested before the run and verified afterwards. A
    refinement that writes on an irreplaceable dataset is worse than no
    refinement.

    The MTZ column labels are detected, by name and then by type, not
    assumed. A refinement run against the wrong columns completes without
    error. A file stating both amplitudes and intensities, as an aimless
    output does, is refused rather than chosen between: refining against
    one is a different measurement from the other. `observation` is how a
    caller chooses, as `amplitude` or `intensity`, and which was used
    belongs beside any number that comes out.

    R-free is reported and is never a verdict. R-work is the fitted
    objective, so added parameters can lower it without the model being
    closer to the truth. R-free is computed on reflections withheld from
    refinement, so it can move either way and neither direction on its own
    establishes that a change was correct. Read it together with the local
    evidence at the atoms that changed, and keep the free set intact across
    every cycle.

    A ligand that did not survive the run refuses the result, as does a
    comparison that could not be made. The usual cause is a component with no
    entry in the monomer library: call `ligand_restraints` with an `out_dir` to
    generate one with AceDRG and pass it back here as
    `restraint_dictionary`. `allow_ligand_loss` is for a ligand that was
    deliberately removed, and the loss is still reported.

    `refinement_script` is the depositor's REFMAC script. Given, the
    refinement runs under its protocol lines (weights, B restraint,
    solvent, scaling), and the result's `refinement_script`,
    `protocol_difference` and `protocol_not_compared_because` say which
    script applied and how the run's keywords compare with it. `ncyc`
    sets the cycle count and, given, replaces the script's; omitted, the
    script's count applies, or 10 where there is no script.

    Not done here: rebuilding, refitting, adding or moving an atom by hand,
    picking waters, or deciding anything about the model. It runs one
    refinement with the keywords stated in `refmac_keywords.txt` beside the
    output and reports what changed.
    """
    from depverdict.refine import refmac
    from depverdict.ligand.inventory import LigandLost
    _script_kw = None
    if refinement_script:
        from depverdict.refine import protocol as _protocol
        try:
            _script_kw = _protocol.refinement_keywords(
                refinement_script)["keywords"]
        except (OSError, ValueError) as e:
            return json.dumps({"error": (
                f"the refinement script could not be read as a refinement "
                f"protocol, so nothing was refined: "
                f"{type(e).__name__}: {e}")})
    try:
        res = refmac.run(model, structure_factors, out_dir,
                         libin=_one_libin(restraint_dictionary), ncyc=ncyc,
                         observation=observation,
                         require_ligands_preserved=not allow_ligand_loss,
                         keywords=_script_kw,
                         refinement_script=refinement_script or "")
        return json.dumps(res, indent=2, default=str)
    except LigandLost as e:
        # The refusal and the result are returned together: the output files
        # exist, and the refusal is a field of the response rather than a line
        # of prose.
        out = {"refused": str(e),
               "why": "a ligand did not survive the refinement, or the "
                      "comparison could not be made",
               "result": getattr(e, "result", None)}
        return json.dumps(out, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def archive_geometry(model: str, restraint_dictionary: str = "") -> str:
    """Standard geometry measured with the instrument the archive uses.

    The wwPDB flags a bond or angle whose |Z| passes 5 against its own
    targets, and three things make that hard to anticipate locally.

    The refinement library and the archive can disagree. CCP4's monomer
    library targets `THR CA-CB-OG1` at 105.245; the archive validates it
    at 109.600 with sigma 1.500. A refinement against the library cannot
    clear such an outlier however well it converges, because it is being
    pulled to a different number from the one being scored.

    Some archive targets are conformation dependent. One report carries
    `GLN C-CA-CB` at both 110.630 and 110.080 for two instances of one
    angle in one model, so no fixed library value can match it.

    And a validation report shows only what crossed the bar. The
    restraints sitting just under it are invisible in the artefact a
    depositor receives, and they are what a refinement tips over.

    So this reports both the outliers and the near-bar population, and
    classifies each as conformation dependent or not, which decides
    whether a dictionary can address it at all.

    Requires Phenix. CCP4's `molprobity.mp_validate_bonds` is not a
    substitute: it reads the refinement library's targets and reports no
    outlier on a model the archive flags above 7 sigma. Where Phenix is
    absent this returns `not_assessed`, which is not a pass.

    `restraint_dictionary` is needed for any model carrying a component
    Phenix does not know, and without it Phenix refuses rather than
    guessing.
    """
    from depverdict.diagnose import archive_geometry as _ag
    try:
        return json.dumps(_ag.assess(model, restraint_dictionary),
                          indent=2, default=str)
    except Exception as e:                                # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def declared_standards(validation_report_pdf: str) -> str:
    """The standards a validation report declares, read from its page one.

    A report states the version of every program and dataset that
    produced it, including the one that decides whether a local
    refinement can reach its targets at all:

        Ideal geometry (proteins)  :  Engh & Huber (2001)

    The XML does not carry this. The machine-readable artefact declares
    eight programs with versions and omits the data standards entirely:
    no ideal-geometry reference, no CCP4 version, no density-fitness
    version. So a reader parsing only the XML cannot learn it, and this
    reads the PDF.

    Returns what the report declares beside what is installed here, so a
    mismatch is named before a refinement is spent on it. It decides
    nothing: which toolchain to run is the depositor's choice, and the
    value is in making it knowing the archive's.
    """
    from depverdict.diagnose import declared_standards as _ds
    try:
        d = _ds.read(validation_report_pdf)
        if d.get("state") != "read":
            return json.dumps(d, indent=2)
        return json.dumps({"declared": d,
                           "comparison": _ds.compare_with_local(d)},
                          indent=2, default=str)
    except Exception as e:                                # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def build_package(model: str, out_zip: str, structure_factors: str = "",
                  restraint_dictionary: str = "", notes: str = "",
                  what_changed: str = "") -> str:
    """Write the package a depositor receives. Writes one file.

    The model, the reflections, any restraint dictionary, the notes and
    a manifest naming each member with its digest, in one archive. A
    deliverable goes back as a single archive rather than loose files so
    the set can be tracked on the receiving side.

    Runs the delivery refusals first and writes nothing if any fires,
    so an archive that exists has passed them. The conditions are the
    ones `check_delivery` reports: any BLOCKER, any geometry outlier
    past the archive's bar, an input whose digest moved while it was
    read, and a required input that is absent.

    No argument relaxes them. A caller who needs to see what stands in
    the way runs `check_delivery`, which reports without writing.
    """
    from depverdict import deliver as _dlv
    try:
        res = _dlv.build(
            model=model, out_zip=out_zip,
            structure_factors=structure_factors,
            restraint_dictionary=_one_libin(restraint_dictionary),
            what_changed=what_changed,
            notes=[x.strip() for x in notes.split(",") if x.strip()]
            or None,
            require_geometry=True)
    except _dlv.DeliveryRefused as exc:
        return f"NOTHING WAS WRITTEN. {exc}"
    except FileNotFoundError as exc:
        return f"No such file: {exc}"
    except OSError as exc:
        return (f"the package could not be written: "
                f"{type(exc).__name__}: {exc}")
    import json as _json
    return _json.dumps(res, indent=2)


@mcp.tool()
def check_delivery(model: str, structure_factors: str = "",
                   restraint_dictionary: str = "", notes: str = "",
                   deposited_model: str = "",
                   intended_component: str = "",
                   maps: str = "", maps_model: str = "",
                   unmerged: str = "", decline: str = "",
                   accept_blocker: str = "",
                   require_geometry: bool = True) -> str:
    """Everything that must hold before a package is handed to a depositor.

    Runs the deposition checks and the archive's own standard-geometry
    check, and refuses on any BLOCKER, any geometry outlier past the
    archive's bar, or an input whose digest moved while it was read.

    It refuses rather than warns because each condition it tests is one
    that an upload rejection or a validation report would otherwise
    report back after the package has left, so the check sits on the
    delivery path rather than beside it.

    A check that could not run is reported under `not_assessed`, and
    for the standard-geometry arm it also refuses, under
    `require_geometry`. The other two arms record and do not refuse: an
    undeclined declinable input, and the comparison against the
    deposited model when none was supplied. So the refusal list is not
    a complete statement of coverage and `not_assessed` has to be read
    beside it: a manifest with `refusals: []` can carry "what this
    package altered outside its declared work was NOT checked".

    What the package changed beyond its brief. Give `deposited_model`
    the archive's own coordinates and `intended_component` the code the
    package meant to change, and the result carries what moved, what
    changed occupancy or B factor, and what was renamed outside that
    component.

    The comparison is against the deposited model, never against the
    previous iteration: a difference-from-last-iteration check cannot
    see a change older than the last iteration. Omitting
    `deposited_model` records the comparison as not assessed rather
    than skipping it, so a package that was not compared cannot read as
    one that changed nothing.

    Not decided here: whether a model is scientifically right, which
    the output also states. A component removal is a separate question
    for `diagnose.omit_site`, which needs the map of a model that no
    longer contains the component.
    """
    from depverdict import deliver as _dl
    n = [x.strip() for x in notes.split(",") if x.strip()]
    accept = {}
    for _row in accept_blocker.split(","):
        _row = _row.strip()
        if not _row:
            continue
        _name, _, _why = _row.partition("=")
        # A reason is required, and the delivery module raises without
        # one. The entry is only split here, so that refusal stays in
        # the delivery module and an entry with no reason is still
        # refused.
        accept[_name.strip()] = _why.strip()
    try:
        m = _dl.check_before_delivery(
            model, structure_factors=structure_factors,
            restraint_dictionary=_one_libin(restraint_dictionary), notes=n,
            deposited_model=deposited_model,
            intended_component=intended_component,
            maps_path=maps, unmerged=unmerged, maps_model=maps_model,
            declined_inputs=tuple(x.strip() for x in decline.split(",")
                                  if x.strip()),
            accept_blockers=accept or None,
            require_geometry=require_geometry)
        return json.dumps(m, indent=2, default=str)
    except _dl.DeliveryRefused as e:
        return json.dumps({"refused": str(e), "manifest": e.manifest},
                          indent=2, default=str)
    except Exception as e:                                # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def review_waters(model: str, maps: str = "", validation_report: str = "",
                  out_dir: str = "", prune: bool = False,
                  remove_review: bool = False) -> str:
    """Triage every ordered water, and optionally write a pruned copy.

    Ordered water is the easiest thing in a model to get wrong, and a global
    R factor is a poor instrument for one of them: every water adds
    parameters to the fitted objective, and R-free is computed on withheld
    reflections and may move either way. The evidence that can decide is the
    density the water sits in and what it collides with, and this reports
    both per water with a verdict attached.

    Three sources of evidence, and the result says which were used: the
    model's own geometry always, through a symmetry-aware neighbour search;
    `maps` when given; the wwPDB `validation_report` when given. With none of
    the optional two, verdicts rest on contacts alone and say so.

    The density criterion is relative to this structure's own waters, the
    bottom decile of their EDIAm, not an absolute cutoff. A fixed EDIAm < 0.4
    borrowed from residue-level practice removes a median of 22 percent and up
    to 47 percent of waters, measured over 26 entries and 8,980 waters, with
    the structures losing most sitting at 0.48 to 1.29 Angstrom, where waters
    are as well determined as they ever get. Waters score systematically lower
    than residues on a metric built for residues, so the borrowed rule's
    preconditions are not met.

    Three things not to do with this output. Do not treat REVIEW as a soft
    REMOVE: it means the evidence did not decide, and for a clash it means one
    of the two atoms is misplaced and it may not be the water. Deleting the
    water always clears the clash. Do not offer a water deletion because a
    statistic would improve. And do not report a KEEP as evidence that the
    density supports that water: with no maps and no report, KEEP means only
    that nothing argued against it.

    Writing a copy is its own decision and needs `prune`. With `out_dir` and
    `prune`, writes a copy of the model with the REMOVE waters deleted. The
    copy is checked against the input on the ligand inventory and the polymer
    residue count, and nothing is written if either changed. `out_dir` alone
    names a destination and writes nothing, which is what `--waters
    --out-dir` does on the command line: there the write needs
    `--prune-waters` as well. One argument means one thing on both
    transports.
    """
    from depverdict.refine.run import review_waters as _rw
    try:
        return json.dumps(_rw(model, maps=maps,
                              validation_report=validation_report,
                              out_dir=out_dir if prune else "",
                              remove_review=remove_review),
                          indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@mcp.tool()
def instructions() -> str:
    """The diagnostic rule set. Read this before proposing any change to a model.

    It encodes decisions measured on real structures: when an outlier is real and
    should be left alone, when a residue is data-limited and cannot be fixed,
    why local and wwPDB validators disagree, and why chasing validation metrics
    makes models worse.
    """
    return _guidance("INSTRUCTIONS.md")


@mcp.tool()
def orchestration_brief() -> str:
    """How to drive this toolset. Read this before your first call.

    What to call and in what order, the severity semantics, the measured limits
    to carry into every answer, and the actions to avoid.

    `instructions` is the other half: the diagnostic rule set for deciding
    which validation flags to leave alone. Read both.
    """
    return _guidance("AGENT_BRIEF.md")



@mcp.tool()
def retarget_dictionary(candidate: str, reference: str, out_dir: str,
                        comp_id: str = "") -> str:
    """Rename `candidate`'s atoms to `reference`'s own. Writes into `out_dir`.

    REFMAC matches a restraint to an atom by name, and two dictionary
    generators name one molecule differently: a model may call its
    atoms `O01`, `C02`, `S09` where the generator calls them `O1`,
    `C1`, `S1`. A dictionary whose names the model does not use cannot
    be refined against, whatever its targets.

    This asserts the two files describe the same molecule and that the
    atoms correspond one for one. It asserts nothing about whether
    either dictionary's targets are better, which is a separate
    question answered before this step.
    """
    import os
    from depverdict.ligand import retarget as _rt
    from depverdict.safety import (ReadOnlyGuard, UnsafeDestination,
                                 safe_destination)
    if not out_dir:
        return ("out_dir is required. Nothing is ever written beside an "
                "input.")
    try:
        os.makedirs(out_dir, exist_ok=True)
        guard = ReadOnlyGuard()
        for _p in (candidate, reference):
            guard.register(_p)
        dest = safe_destination(out_dir, "retargeted.cif", guard)
        r = _rt.retarget(candidate, reference, str(dest),
                         comp_id=comp_id)
    except UnsafeDestination as e:
        return f"REFUSED, nothing was written: {e}"
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except AssertionError as e:
        return (f"NOT DONE: the write did not verify, so the result must "
                f"not be used: {e}")
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return "\n".join(f"  {k}: {v}" for k, v in r.items())


@mcp.tool()
def omit_site(model_after: str, model_before: str, chain: str,
              seqid: int, maps: str) -> str:
    """Is a removed site still occupied? Read-only.

    `model_before` still has the residue and supplies its positions.
    `model_after` no longer does. `maps` must be computed from a model
    that does not contain it.

    The map decides this question. Removing a component and finding
    its density gone proves nothing if the map was computed with the
    component in: the calculated phases carry it, so density appears at
    the site whether or not anything is there. An omit map is the only
    form of this question that can answer no.

    The verdict is a comparison against this map's own empty space, not
    against a constant.
    """
    import gemmi
    from depverdict.diagnose import density as _D, omit_site as _om
    if not maps:
        return ("maps is required, and it must come from a model that no "
                "longer contains the residue. Without that the question "
                "cannot be answered and nothing was read.")
    try:
        st_before = gemmi.read_structure(model_before)
        st_before.setup_entities()
        st_after = gemmi.read_structure(model_after)
        st_after.setup_entities()
        st_after.setup_cell_images()
        pos = _om.removed_positions(st_before, str(chain), int(seqid))
        if not pos:
            return (f"no residue {chain}/{seqid} in {model_before}, so "
                    f"there is no site to judge. Nothing was read.")
        r = _om.assess_removal(pos, _D.Maps(maps), st_after)
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return "\n".join(f"  {k}: {v}" for k, v in r.items()
                     if not isinstance(v, (list, dict)))


@mcp.tool()
def what_do_i_need(model: str, structure_factors: str = "",
                   maps: str = "",
                   restraint_dictionary: str = "") -> str:
    """List what a depositor still has to supply. Read-only.

    Divided by who can close each item, because the items are not the
    same kind of thing:

      a file this package can use directly, such as the sequence;
      a question only the depositor can answer, such as the source
      organism, which no file on disk holds;
      a file they already have, such as an image header carrying the
      wavelength.

    The list is assembled from the findings a check run produced rather
    than recomputed, so it cannot disagree with the report beside it.

    It is not a verdict. A model that supplies every item here can
    still be refused on its own merits.
    """
    from depverdict import needs as _needs
    try:
        r = _run(model, structure_factors, [], maps=maps,
                 standards=_clashscore_standards(False),
                 restraint_dictionaries=_restraint_dictionaries(
                     restraint_dictionary))
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return _needs.text(_needs.needs(r.get("findings") or []))


@mcp.tool()
def improve(model: str, structure_factors: str, out_dir: str,
            maps: str = "", validation_report: str = "",
            max_cycles: int = 0, structural_ions: str = "",
            restraint_dictionary: str = "",
            observation: str = "",
            refinement_script: str = "",
            compare_to: str = "",
            r_free_max_rise: float | None = None,
            free_set: str | None = None) -> str:
    """Run the decision loop. Writes into `out_dir`.

    A PDB-format `model` (or `compare_to`) is converted to mmCIF inside
    `out_dir` before the first cycle, because every edit is a row edit to
    `_atom_site`; where the converter cannot run, nothing is written and
    the answer starts NOT RUN.

    `compare_to` is the model an earlier round started from; every
    cycle's R-free is compared with it as well as with the previous model.
    Where its R-free cannot be measured the run proceeds: that comparison
    is NOT COMPARED on every cycle, which is not a pass, and the run
    record's `r_free_not_measured` gives the reason. Where the remedy is
    the depositor's, the questions for the depositor give it too, naming
    any component REFMAC stopped on for want of a restraint dictionary or
    for not matching its library's description of the code.

    `refinement_script` is the depositor's REFMAC script. Given, the
    loop's whole-model refinement and its measurements run under its
    protocol (weights, B restraint, solvent, scaling).

    `r_free_max_rise` is the most a kept cycle may raise the R-free of the
    run's input (or of `compare_to`), where the package's own REFMAC
    measures both; where either is not measured the comparison is not
    made, which is not a pass. Omitted (null), the default applies,
    `refine.cycle.R_FREE_AGAINST_INPUT_MAX_RISE`. A value from 0 up to
    `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`, written to at most
    `refine.cycle.R_FREE_DECIMALS` decimals, is accepted, and anything else
    is refused before anything runs. `0` means no rise at all. For a poorly
    refined model the bar may be relaxed up to that tolerance, within which
    the program's own comparison of two archive reports treats an R-free
    change as noise. A relaxed bar can keep more cycles, and a rise allowed
    here can be reported by the archive's own recalculation as a larger
    one. The bar is measured against the run's input, so once a whole-model
    refinement is kept it rarely decides a later cycle. Near the bar a
    decision may not repeat: repeat runs of one input have kept a cycle at
    the bar in one run and rolled the same cycle back in another. The run
    record carries the bar under `r_free_max_rise`, every row of the
    decision log carries it, and the reply states it where it differs from
    the default.

    `free_set` is the test set to use where `structure_factors` is a
    structure-factor mmCIF whose status column and free-flag column name
    different test sets: 'status' for the reflections `_refln.status`
    marks 'f', 'flag' for the test set the free-flag column names on its
    own. Such a file without a choice stops the run before anything is
    written, and the answer names both sets with their sizes; so does
    'flag' where the free-flag column names no test set of its own. The
    run record carries the choice under `free_set`, every row of the
    decision log carries it, and the reply states it where it was applied.
    A file whose two columns agree is read exactly as without it. A missing
    flag is not a disagreement: a measured reflection marked 'f' without a
    flag is held out whatever the choice.

    `structural_ions` is a judgement the caller supplies. Name the
    modelled ions that are part of the structure, as a comma-separated
    list of `CHAIN/SEQID` such as `A/301,B/301`. A coordinating ion
    belongs to the protein's chemistry and is never deleted to clear a
    validation flag; a crystallographic one came out of the buffer or
    the cryoprotectant and is a candidate for removal like any other
    unsupported solvent. A coordination distance cannot separate a zinc
    held by three cysteines from a sodium that happens to sit near
    three carbonyls, so nothing here decides it. A declared ion is
    never removed. Every other modelled ion, all of them where the list
    is omitted, is reviewed against its own difference density and
    removed only where the map refutes it. Pass `none` to say that none
    of them is structural, which is a different statement from omitting
    it.

    `restraint_dictionary` is the depositor's own dictionary for a
    component the monomer library does not define. A refinement the loop
    proposes is given it; without one, such a component stops the
    refinement with "New ligand has been encountered".

    `observation` is `amplitude` or `intensity`. Where the reflection
    file states both and none is given, the amplitudes are used and the
    record says the default chose them. A file of intensities with no
    observed amplitude, or `observation='intensity'`, is converted once by
    the French-Wilson procedure in CCP4's ctruncate before anything reads
    it, and the run reads the converted file; `reflections_converted` in
    the record says with what and which checks the output passed.

    Each cycle measures the state, chooses an operation, applies it,
    re-measures, and keeps or rolls back on the judging quantities.
    Those are deliberately quantities this package's operations do not
    optimise, so a cycle that improves what it aimed at and worsens the
    structure is rolled back rather than kept.

    It stops on a registered condition and on no other:
    `converged`, `rejected`, `oscillating`, `budget`, `not_judged`,
    `maps_stale`, `declined_on_evidence`, `operation_failed`,
    `environment_failed`, `decision_refused`, `phases_exhausted`,
    `caller_stopped` or `routes_exhausted`, the end of the package's own
    policy, which is a completed run. A refusal names its scope: a site
    refused for a property of the site is declined and the run continues,
    an operation refused for a reason that holds anywhere in the model is
    closed for the rest of the run, and a tool that is absent or fails on
    a known-good input stops the run on `environment_failed`. The
    `execution` line reads the run as the end-to-end route does: a run that
    carried on past an operation that raised naming no scope is
    `completed_with_failures`, and each such operation is listed.
    `declined_on_evidence` is the one that separates
    an operation correctly refusing every site it was given, because
    the evidence did not license the move, from the operation failing.
    `max_cycles` bounds the number of cycles, and 0 selects the
    registered default.

    Supply the validation report. The policy decides from flagged rows,
    so without a report nothing is measured and no operation is
    proposed. That is a different state from "nothing is indicated",
    and the two are reported differently here.

    This is not a refinement program. It chooses among this package's
    own operations, each of which must be licensed by evidence before
    it writes.
    """
    from depverdict.orchestrate import driver as _drv, policy as _pol
    if not out_dir:
        return ("out_dir is required. Nothing is ever written beside an "
                "input.")
    if not structure_factors:
        return ("structure_factors is required: every cycle is judged on "
                "quantities recomputed from the data, so without it "
                "nothing could be judged and nothing is attempted.")
    # The bar is checked before anything runs, so a value outside the
    # allowed range writes nothing.
    from depverdict.refine import cycle as _cycle
    try:
        _cycle.resolve_r_free_max_rise(r_free_max_rise)
    except ValueError as e:
        return f"REFUSED, nothing was run or written: {e}"
    from depverdict.refine import refmac as _refmac_fs
    try:
        _refmac_fs.resolve_free_set(free_set)
    except ValueError as e:
        return f"REFUSED, nothing was run or written: {e}"
    # The package's own policy, through the chooser the command line and
    # the end-to-end chain use, so the three report one stop reason and
    # one statement of why nothing further was proposed.
    _choose = _pol.chooser()
    why = _choose.why

    try:
        res = _drv.run(model, _choose, out_dir,
                       reflections=structure_factors, maps=maps or None,
                       report=validation_report or None,
                       max_cycles=max_cycles or None,
                       structural_ions=structural_ions or None,
                       libin=_one_libin(restraint_dictionary) or None,
                       refinement_script=refinement_script or None,
                       compare_to=compare_to or None,
                       observation=observation or None,
                       r_free_max_rise=r_free_max_rise,
                       free_set=free_set)
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except _drv.DecisionRefused as e:
        return (f"REFUSED before anything was applied: {e}")
    except _drv.DriverError as e:
        return f"NOT RUN: the run could not be performed: {e}"
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"

    from depverdict import endtoend as _e2e
    _status = _e2e.loop_status(res)
    out = [f"stopped: {res.get('stop_reason', 'NOT STATED')}"]
    if res.get("stop_detail"):
        out.append(f"  {res['stop_detail']}")
    if why.get("because"):
        out.append(f"  WHY: {why['because']}")
    _bar_said = _cycle.r_free_max_rise_statement(res.get("r_free_max_rise"))
    if _bar_said:
        out.append(f"  {_bar_said}")
    _free_said = _drv.free_set_statement(res.get("free_set"))
    if _free_said:
        out.append(f"  {_free_said}")
    out.append(f"  execution       : {_status['execution']}   "
               f"exit: {_status['exit']}")
    if _status.get("execution_why"):
        out.append(f"    {_status['execution_why']}")
    for _f in res.get("operations_failed") or []:
        out.append(f"  RAISED: cycle {_f.get('iteration')} "
                   f"{_f.get('operation_id')} {_f.get('raised')}: "
                   f"{_f.get('reason')}")
    out += [
        f"  cycles run      : {res.get('cycles_run', 0)}",
        f"  cycles accepted : {res.get('cycles_accepted', 0)}",
        f"  model changed   : {res.get('model_changed')}",
    ]
    for k in ("model_out", "readable_log", "decision_log"):
        if res.get(k):
            out.append(f"  {k}: {res[k]}")
    from depverdict.orchestrate import questions as _questions
    out += [f"  {s}" for s in _questions.summary_lines(
        res.get("questions_for_the_depositor"))]
    if res.get("what_this_does_not_establish"):
        out.append(f"\n  WHAT THIS DOES NOT ESTABLISH: "
                   f"{res['what_this_does_not_establish']}")
    return "\n".join(out)


@mcp.tool()
def drop_zero_occupancy(model: str, out_dir: str) -> str:
    """Remove every atom at occupancy 0. Writes into `out_dir`.

    This write needs no map. An atom's contribution to the calculated
    structure factors is scaled by its occupancy, so an atom at 0
    contributes exactly nothing. Removing it leaves every calculated
    amplitude identical: R and R-free do not move and no re-refinement
    is owed. Measured on one entry at zero cycles, R and R-free were
    identical either side of the removal.

    Refinement programs write occupancy 0 for a hydroxyl hydrogen whose
    orientation the data does not determine, and those are carried into
    a deposition unless they are taken out.

    Hydrogens at occupancy 1 are kept. They do contribute, so removing
    them would move R away from the refined value and the deposited
    number would no longer belong to the deposited model.

    Every surviving atom is asserted identical in position, occupancy
    and B factor, read back from the written file.
    """
    import os
    from depverdict.model import drop_zero_occupancy as _dz
    from depverdict.safety import (ReadOnlyGuard, UnsafeDestination,
                                 safe_destination)
    if not out_dir:
        return ("out_dir is required. Nothing is ever written beside an "
                "input.")
    try:
        os.makedirs(out_dir, exist_ok=True)
        # The destination is resolved by `safe_destination`, because an
        # approved directory says nothing about `directory / name`: an
        # input carrying the fixed output name must not be overwritten.
        guard = ReadOnlyGuard()
        guard.register(model)
        dest = safe_destination(out_dir, "zero_occupancy_removed.cif",
                                guard)
        r = _dz.apply(model, str(dest))
    except UnsafeDestination as e:
        return f"REFUSED, nothing was written: {e}"
    except FileNotFoundError as e:
        return f"No such file: {e}"
    except AssertionError as e:
        return (f"NOT DONE: the write did not verify, so the result must "
                f"not be used: {e}")
    except (OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    if r.get("state") == "NOTHING TO DO":
        return (f"NOTHING TO DO: {r['why']}. {r['n_atoms']} atom(s) "
                f"examined, so this is a measured absence rather than a "
                f"run that did not happen.")
    return "\n".join([
        f"removed {r['removed']} atom(s) at occupancy 0: "
        f"{r['n_zero_hydrogen']} hydrogen(s), {r['n_zero_other']} other",
        f"  by residue: {r['by_residue']}",
        f"  {r['n_atoms']} -> {r['n_atoms_after']} atoms",
        f"  {r['verified']}",
        f"  R and R-free: {r['fcalc_effect']}",
        f"  NOT DONE: {r['not_done']}",
        f"  wrote {r['written']}",
    ])


@mcp.tool()
def verify_files(paths: str) -> str:
    """Record or confirm sha256 digests for files, so accidental modification is
    detectable. Comma-separated paths. Diffraction data cannot be re-collected;
    treat every input as irreplaceable."""
    import hashlib
    out = {}
    for s in [x.strip() for x in paths.split(",") if x.strip()]:
        p = pathlib.Path(s).expanduser()
        if not p.exists():
            out[s] = "missing"
            continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while (b := fh.read(1 << 20)):
                h.update(b)
        out[s] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size}
    return json.dumps(out, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
