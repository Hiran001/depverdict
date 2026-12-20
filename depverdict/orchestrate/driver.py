# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The driver: one chosen operation, applied, judged, and kept or rolled back.

`state` says what is true of a structure. `catalogue` says what can be
done to it and what each operation would assert. Neither moves an atom.
This module is the loop between them: it takes a decision its caller
made, turns it into a new state, and records what happened in a form a
person can read.

The driver does not choose. It holds no heuristic that picks an
operation, no mapping from a flag class to a route, and no ranking. The
caller supplies a decision; the driver executes it, measures the result
against quantities the operation does not optimise, and accepts or rolls
back. The command line, the server and the end-to-end chain pass the
package's own policy as the caller (`policy.chooser`), a deterministic
ranking of what the state implies; any other caller, an agent among them,
supplies decisions in the same shape. A decision rule inside the driver
would overrule the caller without saying so, so there is none.

What happens after an operation refuses is decided by the scope the
refusal names (`depverdict.refusal`), not by the operation's identity:
a site refusal declines that site, a route refusal closes that operation
for the rest of the run, an environment failure stops the run, and a
raise with no declared scope closes the operation and is listed as a
failure while the run continues.

The driver owns the arguments in `DRIVER_SUPPLIES` and refuses a
decision that supplies one:

  `model`       the operation runs on the model the driver is holding,
                so a decision is applied to the model it was taken
                against.
  `out_dir`     the operation writes into a new directory under the
                run, never beside an input. Every version of the model
                stays on disk, and a rollback is the pointer not
                advancing rather than a file being restored.
  `out_path`    for an operation that names its destination as a file,
                the filename is derived inside that same directory.
  `maps`        the map an operation is scored on is recomputed from the
                current coordinates. An Fc computed from an earlier
                conformation carries that conformation, so a search
                scored against it is biased toward its starting model.
  `sf`          the reflection file an operation measures its density
                evidence against is the run's, for the same reason.

The judge is independent of the selector. Every operation is chosen on
something it optimises: covalent geometry against the restraint library,
or 2mFo-DFc at the atoms it moves. A cycle is accepted on MolProbity's
clashscore and rotamer outlier percentage and on a recalculated R-free,
which no operation in this package optimises and which take no part in
choosing a target. On the two structures this was measured on, the two
MolProbity quantities reproduce the wwPDB archive's own verdict to
`0.11` and `0.00` of a clashscore unit.

Three rules roll a write back before the judge, whatever the operation,
and the row records each: the ligands survive it (`inventory.
MUST_NOT_HAPPEN`, with the deletions a decision names set aside), atoms at
occupancy zero are held where they were (`zero_occupancy_held`), and a
deletion of waters or crystallization additives is kept only where every
vacated site is empty in the map recomputed without them
(`vacated_water_sites`). They are rules of this driver, not criteria of
`refine.cycle`.

A cycle that was not measured is not kept. Where MolProbity cannot run,
the primary criteria are absent rather than null, `judge` reports them
as not evaluated, and the driver's outcome is `NOT_JUDGED`: the model is
not promoted, the loop stops, and the log names the missing criterion.

The decision log is the deliverable. Every iteration appends one row
carrying the state before, the decision and who made it, what moved, the
state after, the judge's verdict with its numbers, and whether the result
was kept. `DECISION_LOG.md` is rendered from those rows, so the readable
form cannot drift from the structured one.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib
import inspect
import json
import pathlib
import shutil
import time
import traceback

import gemmi

from .. import refusal as _refusal
from ..refine import cycle as _cycle
from ..refine import refmac as _refmac
from . import catalogue as _catalogue
from . import phases as _phases
from . import state as _state

# ------------------------------------------------------------ vocabulary

#: The result was measured on the primary criteria and none of them got
#: worse. The written model becomes the current model.
ACCEPTED = "ACCEPTED"

#: The result was measured and a criterion the operation does not
#: optimise got worse. The current model does not advance.
ROLLED_BACK = "ROLLED_BACK"

#: A criterion the driver requires was not measured, so nothing was
#: established about this cycle. The current model does not advance.
#: This is distinct from a rejection: a rejection is a measurement and
#: this is the absence of one.
NOT_JUDGED = "NOT_JUDGED"

#: The operation completed and wrote no model. Every proposal was
#: declined, or none was made. There is nothing to judge, and that is a
#: result rather than a failure.
#:
#: Also the outcome of a write that changed nothing. An operation that
#: writes a copy identical in content to its input has applied nothing.
#: The row then carries a `no_change` block naming the file and what
#: was compared, because a file was written although the structure is
#: unchanged.
NO_WRITE = "NO_WRITE"

#: The operation applied something and then refused its own write.
#: This is reported separately from `NO_WRITE`: no target qualifying
#: is a statement about the structure, and an operation's own
#: pre-write gate refusing is a statement about the model it just
#: built. `real_space.apply_fits` reaches this whenever its MolProbity
#: gate finds the staged model worse than its source.
REFUSED_BY_OPERATION = "REFUSED_BY_OPERATION"

#: The operation raised. Nothing is concluded from a cycle that did not
#: complete.
OPERATION_FAILED = "OPERATION_FAILED"

#: Every site the operation was given was refused by the evidence, or
#: it was given none to examine.
#:
#: A decline is not a failure. An operation that refuses because the
#: evidence does not license the move has worked as designed, so the
#: cycle is reported under this outcome rather than as
#: `OPERATION_FAILED`. It is assigned per cycle, from the type the
#: operation raised, so a run that continues past a decline lists it
#: in `outcomes`.
DECLINED_ON_EVIDENCE = "DECLINED_ON_EVIDENCE"

#: The operation refused at one site, for a property of that site (scope
#: SITE, `depverdict.refusal`): a declared metal or covalent link in a zone,
#: an engine that runs elsewhere and failed on this zone's input. Nothing
#: was written and the site is listed in the run record's `sites_declined`.
#: It is a decline, not a failure, and the run continues.
DECLINED_AT_SITE = "DECLINED_AT_SITE"

#: The operation refused for a reason that holds anywhere in this model
#: (scope ROUTE), or because the run's evidence cannot serve (scope
#: RUN_EVIDENCE). Nothing was written. The row's `closes_operations`
#: names what is closed for the rest of the run, which the package's
#: policy does not propose again, and the run continues.
ROUTE_CLOSED = "ROUTE_CLOSED"

#: The operations whose evidence is the run's map or the run's reflection
#: file read as density (`maps` or `sf`), read from the catalogue's own
#: declaration of each operation's evidence argument. A refusal of the
#: run's evidence closes these. A refinement, whose evidence argument is
#: the reflection file it refines against (`mtz`), is not among them: it
#: makes its own maps and refuses for itself.
MAP_READING_EVIDENCE = ("maps", "sf")


def map_reading_operations() -> list:
    return sorted(op.id for op in _catalogue.OPERATIONS
                  if getattr(op, "evidence_argument", "")
                  in MAP_READING_EVIDENCE)


#: The exception types that mean the operation examined the evidence and
#: found nothing it may write: `fix.AllDeclined` (every site refused),
#: `fix.NothingProposed` (given none) and `place_waters.NothingToPlace`
#: (every difference lobe classified as something other than a water).
#: Matched by type name, so the driver imports no operation module.
DECLINED_TYPES = ("AllDeclined", "NothingProposed", "NothingToPlace")

#: The hand corrections. Their refusals declare a scope
#: (`HandNotCorrectable` SITE, `HandCorrectionCouldNotRun` ROUTE), and any
#: other raise is UNDECLARED, as for every operation: the run continues,
#: the cycle is listed in `operations_failed` and the operation is closed.
CONTINUES_PAST_A_RAISE = ("protein.fix_ca_hand", "ligand.rebuild_hand")

#: Ligand routes whose write moves the one component the decision names
#: (`kwargs` `chain` and `seqid`). That write is held to the ligand
#: inventory like any other, with that component's position set aside:
#: every other ligand stays where it was, and the component itself keeps
#: its atoms, names, code and occupancy.
LIGAND_ROUTES_HOLDING_THE_REST = ("ligand_hand",)

#: What a refused decision is called where it is shown to the deciding
#: caller. It is not one of `OUTCOMES`: those describe a cycle that ran,
#: and a refused decision ran nothing.
DECISION_REFUSED = "DECISION_REFUSED"

#: The most decisions a run lets a caller have refused. A backstop, not
#: a budget: the same decision refused twice already ends the run, and
#: this bounds a caller that proposes a different inexecutable decision
#: every time. It is far above what a real state produces, where the
#: count is the number of distinct routes the caller holds.
MAX_DECISIONS_REFUSED = 25


def _refused_entry(decision: dict, exc: Exception, n: int) -> dict:
    """A refused decision, in the shape a deciding caller reads history in.

    It carries a `decision` block with the identity the caller gave,
    which is what `policy.decide_next` compares a proposal against, and
    `refusal_key`, which this module uses to notice the same decision
    being proposed again. The key is the caller's own `proposal_key`
    where it supplied one and is otherwise built from the operation, the
    site and the arguments, so two decisions differing only in an
    argument are two decisions.
    """
    d = dict(decision or {})
    key = d.get("proposal_key")
    if not (isinstance(key, str) and key):
        key = json.dumps([d.get("operation_id"), d.get("where"),
                          _jsonable(d.get("kwargs"))],
                         sort_keys=True, default=str)
    return {
        "what_this_is": ("a decision refused before anything was applied. "
                         "It is not a cycle"),
        "outcome": DECISION_REFUSED,
        "kept": False,
        "would_have_been_iteration": n,
        "refusal_key": key,
        "why": str(exc),
        "decision": {
            "operation_id": d.get("operation_id"),
            "where": d.get("where"),
            "kwargs_given": _jsonable(d.get("kwargs")),
            "proposal_key": d.get("proposal_key"),
            "route": d.get("route"),
        },
    }


#: How much of an operation's own reason is quoted in a log row. The
#: whole reason is kept in the row's `no_write` block and in the
#: operation's record; the sentence carries enough to say what stopped
#: the route.
OPERATION_REASON_MAX = 600

OUTCOMES = (ACCEPTED, ROLLED_BACK, NOT_JUDGED, NO_WRITE,
            DECLINED_ON_EVIDENCE, DECLINED_AT_SITE, ROUTE_CLOSED,
            REFUSED_BY_OPERATION, OPERATION_FAILED)

#: Arguments the driver supplies and a caller may not. The module
#: docstring gives the reason for each. A decision carrying one of these
#: is refused rather than silently overridden, because a caller that
#: passed `maps` believing it would be used holds a different picture of
#: the run from the one it would get.
#:
#: `out_path` is listed because the driver derives one for an operation
#: that names its destination as a file. `policy.decide_next` consults
#: this tuple to decide whether a recommendation can be driven, so such
#: an operation is offered only with the name present here. The driver
#: owns the directory; only the filename is derived.
DRIVER_SUPPLIES = ("model", "out_dir", "out_path", "maps", "sf")

#: Arguments the driver builds only where the caller supplies none.
#:
#: Unlike an argument in `DRIVER_SUPPLIES`, a caller may pass one of
#: these, and a decision that names its own `operations` runs with
#: them.
#:
#: `operations` is built here because the policy cannot build it. `R15`
#: recommends `geometry.apply` and supplies no list, since the list is
#: built by `geometry.fix.propose` and `policy` imports nothing from
#: the package. `policy.decide_next` reads this tuple, so a
#: recommendation that lacks only `operations` counts as drivable.
DRIVER_CAN_BUILD = ("operations",)

#: Arguments the driver fills from the run's own inputs, by name.
#:
#: Two catalogue operations (`refine.refmac` and `refine.paired`) call
#: the reflection file `mtz` and require it.
#: `_build_kwargs` fills it with the run's own reflections and refuses
#: a decision that names a different file, because the cycle is judged
#: on an R-free recalculated against the run's data.
#:
#: It is a third declaration because the rule differs. An argument in
#: `DRIVER_SUPPLIES` is owned outright and a caller is refused for
#: passing it at all; one in `DRIVER_CAN_BUILD` is constructed from the
#: state. This one is taken from the run, and a caller may repeat it
#: provided it names the same file.
#:
#: `policy.decide_next` reads this tuple, so an operation that requires
#: `mtz` counts as drivable.
DRIVER_FILLS_FROM_THE_RUN = ("mtz",)

#: The MolProbity copy an operation's own pre-write gate measures with.
#:
#: The cycle's judge measures with the copy `validate.molprobity.select`
#: chose for the run's report, and the state record names it under
#: `independent_quality.molprobity_copy`. The driver passes that record
#: to every operation whose signature declares this argument, so the
#: writer's gate and the judge measure one model with one copy. A
#: decision may not name its own: a second copy would put two builds of
#: MolProbity on one property in one cycle, which is what the selection
#: by the report's version exists to prevent.
DRIVER_PASSES_THE_JUDGE_S_COPY = "molprobity_copy"

#: The argument by which the driver tells a writer that the cycle's judge
#: follows the call. `geometry.fix.apply(judged=True)` then applies a zone
#: refinement wherever its engine ran and leaves the decision to the
#: judge, which reads the zone's recorded geometry and counts its
#: contacts; called without it, as both transports call it, the writer
#: refuses the zone itself. The driver passes it to every operation whose
#: signature declares it, and a decision may not name it: whether a
#: judge follows is a property of the driver, not of a decision.
DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED = "judged"

#: The operations that refine and are given the depositor's refinement
#: keywords where the run has them, so the refinement inside the cycle
#: runs under the protocol the cycle's R-free is measured under.
REFINE_UNDER_THE_PROTOCOL = ("refine.refmac", "ligand.rebuild_hand",
                             "protein.fix_ca_hand")

#: Every key an operation may name its written model under, read in
#: this order. Operations name their output differently: `written`,
#: `xyzout` and `output` are all in use. A model named under a key
#: absent from here is not taken up, and `iterate` reports a coordinate
#: file it finds under any other key as `UnrecognisedOutputKey`.
MODEL_OUTPUT_KEYS = ("output", "out", "written", "xyzout", "model_out",
                     "out_model", "model",
                     # The TLS restart's raw output, read only where
                     # no key before it names a model.
                     "xyzout_as_refmac_wrote_it")

#: A value under one of those keys is a path only if it is a string or
#: a path object. `written` is in the tuple because some operations
#: name their output there, and others use the same key for a flag:
#: `geometry.declash` returns `{"written": not reasons, "out":
#: out_path}`. Requiring a path-like value skips the flag, and the scan
#: reaches `out`.
def _is_a_path_value(v) -> bool:
    return isinstance(v, (str, pathlib.Path)) and str(v).strip() != ""

#: Suffixes that make a string worth testing as a coordinate file, used
#: only to turn an unrecognised output key into a refusal.
_COORD_SUFFIXES = (".cif", ".mmcif", ".pdb", ".ent")

#: The driver requires these to have been compared before it keeps a
#: cycle. Taken from `cycle`, not restated, so the two cannot disagree
#: about what the primary criteria are.
REQUIRE = _cycle.PRIMARY_CRITERIA


#: Arguments that turn an operation's own gate off, and what each
#: costs. A caller may legitimately pass one, and the row then records
#: it, so that a result written with a pre-write gate switched off is
#: not later read as gated.
GATE_SWITCHES = {
    "molprobity_gate": (
        False,
        "the operation's own pre-write MolProbity gate was switched off, "
        "so the operation wrote its candidate without comparing it with "
        "the model it came from. The DRIVER still judges the result, and "
        "that judgement is the only one this cycle had"),
    "geometry_only": (
        True,
        "the operation was declared geometry-only, so no move it made was "
        "measured against the experimental data and nothing in its record "
        "may be read as the data supporting the result"),
    "refine": (
        False,
        "the hand correction's own refinement was switched off, so the "
        "model judged is the edited model before any refinement, and its "
        "R-free and clashscore describe that and not a refined model"),
}


def _switched_off(kwargs: dict) -> list:
    """Which declared gates this decision turned off, with what it costs."""
    return [{"argument": k, "value": kwargs[k], "costs": why}
            for k, (off, why) in GATE_SWITCHES.items()
            if k in kwargs and kwargs[k] == off]


def restraint_dictionary_generation(unmeasured, generated) -> None:
    """Add to each unmeasured R-free entry what became of generating a
    restraint dictionary for each component it names.

    `generated` is the run record's `restraint_dictionaries_generated`,
    keyed by the code the model carries; `refmac.run` names components by
    that code too, so a component REFMAC read under a substitute is found.
    A code with no entry is reported as not attempted, with the record's
    own reason where it gives one."""
    gen = generated or {}
    for u in unmeasured or []:
        u["restraint_dictionary_generation"] = {
            str(c): (str(gen["could_not_run"][c])
                     if c in (gen.get("could_not_run") or {}) else
                     "generated" if c in (gen.get("generated") or {})
                     else str(gen.get("not_attempted")
                              or "not attempted for this component"))
            for c in (u.get("no_restraint_dictionary_for") or [])}


def measurement_form(state) -> str:
    """How a state's recalculated R-free was measured: the file form the
    refinement program read, and the displacement protocol. Two R-free
    values measured in different forms are not compared."""
    rec = _dig(state or {}, "global_fit.recalculated") or {}
    form = ("PDB-format copy" if (rec.get("read_from") or {}).get(
        "refmac_said_on_the_mmcif") else "model as given")
    if rec.get("displacement_protocol") == "tls_restart":
        form += ", through the TLS restart"
    return form


class DriverError(RuntimeError):
    """The run could not proceed, so nothing is concluded from it."""


class ReportDoesNotDescribeModel(DriverError):
    """The validation report names a different residue than the run's
    starting model carries at one or more positions, so it was produced
    from a different model and no row of it is read. Raised before the
    run's directory exists."""


def report_identity(model: str, report: str) -> dict:
    """Whether `report` describes `model`, by the package's one residue-name
    policy (`diagnose.binding.compare_resnames`), checked before any row of
    the report is read by the loop.

    Every residue row the report carries is compared, not only the flagged
    ones, because the loop reads every row: the per-residue real-space
    figures and the disordered regions as well as the flags. A position
    modeled with more than one residue name agrees with any of them.

    A row naming a residue the model does not carry is counted and does
    not refuse. A model whose waters and additives were removed after the
    report was made carries fewer residues than the report names, and a
    row at a position the model does not carry attaches to nothing the
    loop can edit. A row naming a DIFFERENT residue than the model carries
    at that position raises `ReportDoesNotDescribeModel`: the loop takes
    targets, regions and figures from every row and has no single filter
    through which all of them pass, so the run is refused rather than its
    rows, as `diagnose.run` and `diagnose.compare_models` refuse a report
    with any such row. A report NONE of whose rows is at a position the
    model carries raises it too, by the same policy's `all_absent` rule,
    which the triage applies: such a report describes something this file
    does not contain, for example a model whose chains were renamed.

    Returns the comparison: `status` (`agrees`, or `UNCHECKED` where no row
    named a residue the model carries), the counts, examples of rows at
    positions the model does not carry, and `could_not_read` where the
    model or the report could not be read here, in which case nothing was
    compared and the loop's own reading of the report stands.
    """
    from ..diagnose import binding
    from ..diagnose.valreport import ValidationReport
    rec = {"rule": ("every residue row of the report is compared with the "
                    "residue the model carries at that chain, number and "
                    "insertion code. A different residue name refuses the "
                    "run; a position the model does not carry does not, "
                    "unless no row of the report is at a position the "
                    "model carries"),
           "model": str(model), "report": str(report)}
    try:
        st = gemmi.read_structure(str(model))
        rows = ValidationReport(str(report)).residues()
    except Exception as exc:                                  # noqa: BLE001
        rec.update(status=binding.UNCHECKED, could_not_read=(
            f"{type(exc).__name__}: {exc}")[:400])
        return rec
    # `ValidationReport.residues()` returns the residue number as a float;
    # `binding.key` compares numbers as text, so it is cast first.
    positions = [{"chain": r.get("chain"),
                  "resnum": (int(r["resnum"]) if r.get("resnum") is not None
                             else None),
                  "icode": r.get("icode") or "",
                  "resname": r.get("resname")} for r in rows]
    cmp = binding.compare_resnames(binding.model_residue_name_sets(st),
                                   positions)
    rec.update({
        "rows_compared": cmp["flagged_positions"],
        "agrees": cmp["agrees"],
        "disagrees": cmp["disagrees"],
        "absent_from_model": cmp["absent_from_model"],
        "rows_with_no_residue_name": cmp["positions_with_no_residue_name"],
        "examples_absent": cmp["examples_absent"],
        "status": binding.AGREES if cmp["agrees"] else binding.UNCHECKED,
        "what_agreement_establishes": binding.WHAT_AGREEMENT_ESTABLISHES})
    if cmp["disagrees"]:
        raise ReportDoesNotDescribeModel(
            f"the validation report {report} does not describe the model "
            f"this run starts from ({model}): {cmp['disagrees']} of "
            f"{cmp['flagged_positions']} residue row(s) name a different "
            f"residue than the model carries at that position ("
            + "; ".join(cmp["examples"][:3])
            + f"), and {cmp['agrees']} agree. No row of the report was "
              f"read, nothing was run and no directory was created. Supply "
              f"the report generated from these coordinates.")
    if cmp["status"] == binding.DISAGREES:
        # The policy's `all_absent` rule: every row is at a position the
        # model does not carry.
        raise ReportDoesNotDescribeModel(
            f"the validation report {report} does not describe the model "
            f"this run starts from ({model}): none of its "
            f"{cmp['flagged_positions']} residue row(s) is at a chain, "
            f"residue number and insertion code the model carries (for "
            f"example " + "; ".join(cmp["examples_absent"][:3])
            + "). No row of the report was read, nothing was run and no "
              "directory was created. Supply the report generated from "
              "these coordinates.")
    return rec


class AnnotationNotCarried(DriverError):
    """A refinement's model could not be merged onto the model it was
    refined from, so its annotation (`_exptl`, `_struct_asym`, the
    declared links) would be lost. The cycle fails rather than keep a
    model a validation request would refuse. The same merge would be
    refused for any refinement of this model, so the scope is ROUTE."""
    scope = _refusal.ROUTE


class DecisionRefused(DriverError):
    """The decision as given cannot be executed. Nothing was applied."""


#: The stop reason for the end of the package's own policy. A chooser
#: that declares it, as `policy.chooser()` does through its `stops_with`
#: attribute, ends the run on it when it proposes nothing further, and
#: `caller_stopped` stays the reason for a caller that decides for itself.
ROUTES_EXHAUSTED = "routes_exhausted"


def _owner_index(verdict: dict, decision: dict, names: list) -> int:
    """The phase that owns a decision the gate refused, as an index.

    Read from the gate's verdict, which takes the subject from the model
    at the decision's site, so the phase order and the gate cannot
    disagree about whose work it is. Where the gate names owners the
    latest is returned, so work a later phase owns is never called late.
    A refusal that names no owner, the structural-ion protection's, is
    placed by `phases.phase_index` given the component the gate read
    from the model. `len(names)` means no phase owns it.
    """
    owners = verdict.get("owned_instead_by")
    if owners is not None:
        idx = [names.index(o) for o in owners if o in names]
        return max(idx) if idx else len(names)
    comp = verdict.get("comp")
    rec = dict(decision or {})
    if isinstance(comp, str) and comp.strip():
        rec["comp"] = comp
    return _phases.phase_index(rec)


def _failed_entry(row: dict) -> dict:
    """One cycle whose operation raised, as `operations_failed` lists it."""
    raised = (row.get("operation") or {}).get("raised") or {}
    if not isinstance(raised, dict):
        raised = {"type": type(raised).__name__, "message": str(raised)}
    msg = str(raised.get("message") or "").strip()
    first = msg.splitlines()[0] if msg else str(row.get("why") or "")
    return {"iteration": row.get("iteration"),
            "operation_id": (row.get("decision") or {}).get("operation_id"),
            "where": (row.get("decision") or {}).get("where"),
            "raised": raised.get("type"),
            "scope": raised.get("scope"),
            "reason": first[:300]}


#: How far a held zero-occupancy atom may be from its input position in a
#: written model, in Angstrom: the precision of a coordinate in the file.
ZERO_OCCUPANCY_HELD_A = 0.0015


def zero_occupancy_held(model_in: str, model_out: str) -> dict:
    """Whether every atom `model_in` carries at occupancy zero is in
    `model_out` at occupancy zero and within `ZERO_OCCUPANCY_HELD_A` of its
    input position. Returns `held`, the count, and `why` naming the first
    atom that was not."""
    def zeros(path, only=None):
        st = gemmi.read_structure(str(path))
        out = {}
        for ch in st[0]:
            for r in ch:
                ins = (r.seqid.icode or "").strip()
                for a in r:
                    alt = a.altloc if a.altloc not in ("\0", " ") else ""
                    k = (ch.name, r.seqid.num, ins, r.name, a.name, alt)
                    if (only is None and a.occ == 0.0) or \
                            (only is not None and k in only):
                        out[k] = (a.pos, a.occ)
        return out
    zin = zeros(model_in)
    rec = {"zero_occupancy_atoms_in_input": len(zin), "held": True,
           "tolerance_A": ZERO_OCCUPANCY_HELD_A}
    if not zin:
        return rec
    zout = zeros(model_out, only=set(zin))
    bad = []
    for k, (p, _o) in zin.items():
        if k not in zout:
            bad.append(f"{k[0]}/{k[1]}{k[2]} {k[3]} {k[4]} is not in the "
                       f"written model")
        elif zout[k][1] != 0.0:
            bad.append(f"{k[0]}/{k[1]}{k[2]} {k[3]} {k[4]} has occupancy "
                       f"{zout[k][1]} in the written model")
        elif zout[k][0].dist(p) > ZERO_OCCUPANCY_HELD_A:
            bad.append(f"{k[0]}/{k[1]}{k[2]} {k[3]} {k[4]} moved "
                       f"{zout[k][0].dist(p):.3f} A")
    if bad:
        rec.update({"held": False, "n_changed": len(bad),
                    "why": f"{len(bad)} of {len(zin)} changed; the first: "
                           + bad[0]})
    return rec


#: What the vacated-site judgement of a water deletion is.
VACATED_SITES_MEAN = (
    "each water or crystallization additive a deletion removed, judged on "
    "the mFo-DFc map the cycle "
    "recomputed from the model without them: its site is EMPTY where the "
    "mean difference density at its atoms is reached by this map's own "
    "empty space (diagnose.omit_site.assess_removal, an empirical null of "
    "the same shape placed in solvent). A deletion asserts that nothing "
    "belongs at the site, so the cycle is kept only where every vacated "
    "site is empty. A site whose mean difference density reaches "
    "VACATED_SITE_FLOOR_SIGMA is occupied whatever the null, and where no "
    "null could be formed. A residue whose "
    "site is occupied, or could not be assessed, is kept by every later "
    "proposal and reported")


#: The mean mFo-DFc, in sigma, at which a vacated site is occupied whatever
#: the empty-space null says. On 1,486 sites, in 176 of the 179
#: development entries the calibration read, whose omit density another
#: instrument reads at +3.0 sigma or more, the
#: null alone called 10 empty, all near that bar, where this map's sampling
#: reads a few tenths of a sigma lower; with this floor it calls none, and
#: 40 of 116 candidates that instrument reads below +3.0 are still empty.
VACATED_SITE_FLOOR_SIGMA = 2.5


def solvent_of_the_run_input(state: dict | None) -> dict:
    """The run input's ordered waters against its resolution, read from
    the state of the model the run started from, with the verdict of
    `refine.place_waters.under_watered` and whether that state's R-free
    was measured (the R-free bar against the run's input can decide a
    placement only where it was).

    ON NOTHING: a state that carries no count, no resolution or no
    polymer residue gives `under_watered` None with the reason, which the
    policy reads as no placement.
    """
    from ..refine import place_waters as _pw
    st = state or {}

    def val(path):
        node = _dig(st, path)
        if isinstance(node, dict):
            return node.get("value") if node.get("status") == \
                _state.MEASURED else None
        return node
    waters = val("what_is_modelled.waters")
    residues = val("what_is_modelled.polymer_residues")
    res = val("global_fit.header.resolution_A")
    rf = _dig(st, "global_fit.recalculated.r_free")
    out = _pw.under_watered(waters, residues, res)
    out["r_free_measured"] = bool(isinstance(rf, dict)
                                  and rf.get("status") == _state.MEASURED)
    out["read_from"] = ("the state of the run's input: "
                        "what_is_modelled.waters, "
                        "what_is_modelled.polymer_residues, "
                        "global_fit.header.resolution_A, "
                        "global_fit.recalculated.r_free")
    return out


def vacated_water_sites(removed: list, model_out: str,
                        maps_path: str | None) -> dict:
    """Whether the site of each water in `removed` (a deletion's
    `removed_waters`) is empty in `maps_path`, the map recomputed from
    `model_out`, the model without them.

    Returns per water its state (`unoccupied`, `occupied` or
    `not_assessed`) with the figures, and `kept`: the waters, as
    `chain/resnum`, that are occupied or could not be assessed. With no
    recomputed map every water is `not_assessed`, which is not a pass.
    """
    rec = {"what_this_is": VACATED_SITES_MEAN, "n_removed": len(removed),
           "map": maps_path, "floor_sigma": VACATED_SITE_FLOOR_SIGMA,
           "assessed": [], "unoccupied": [], "occupied": [],
           "not_assessed": []}
    if not removed:
        rec.update(kept=[], empty=True)
        return rec
    if not maps_path:
        rec["assessed"] = [{"where": w.get("where"), "state": "not_assessed",
                            "why": "no map was recomputed from the model "
                                   "without them: the run has no "
                                   "reflections to recompute one from, or "
                                   "the recomputation failed"}
                           for w in removed]
        rec["not_assessed"] = [w.get("where") for w in removed]
        rec.update(kept=list(rec["not_assessed"]), empty=False)
        return rec
    try:
        from ..diagnose import density as _D, omit_site as _om
        from ..ligand.density import EmptySpace
        st = gemmi.read_structure(str(model_out))
        st.setup_entities()
        maps = _D.Maps(str(maps_path))
        # A map of another crystal is refused before any site is read.
        maps.assert_matches_model(st)
        empty = EmptySpace(st)
    except Exception as exc:                                  # noqa: BLE001
        why = (f"the model or its map could not be read: "
               f"{type(exc).__name__}: {str(exc)[:200]}")
        rec["assessed"] = [{"where": w.get("where"), "state": "not_assessed",
                            "why": why} for w in removed]
        rec["not_assessed"] = [w.get("where") for w in removed]
        rec.update(kept=list(rec["not_assessed"]), empty=False)
        return rec
    for w in removed:
        pos = [gemmi.Position(*p) for p in (w.get("positions") or [])]
        try:
            a = _om.assess_removal(pos, maps, st, empty=empty)
        except Exception as exc:                              # noqa: BLE001
            a = {"state": "not_assessed",
                 "why": f"{type(exc).__name__}: {str(exc)[:200]}"}
        state = a.get("state")
        # THE FLOOR DECIDES BEFORE THE NULL. A site whose mean difference
        # density was measured at or above it is occupied whatever the
        # null says, and also where no null could be formed (no empty
        # position at the clearance in a packed cell): the measurement at
        # the site is there either way. A site whose density was not
        # measured at all (no difference map, an atom still present) stays
        # `not_assessed`.
        if state in ("unoccupied", "not_assessed") \
                and a.get("observed_mean") is not None \
                and a["observed_mean"] >= VACATED_SITE_FLOOR_SIGMA:
            state = "occupied"
            a["why"] = (f"mean mFo-DFc at the site is "
                        f"{a.get('observed_mean'):+.2f} sigma, at or above "
                        f"the {VACATED_SITE_FLOOR_SIGMA} sigma floor; "
                        + str(a.get("why")))
        rec["assessed"].append({
            "where": w.get("where"), "state": state, "why": a.get("why"),
            "positions": [list(p) for p in (w.get("positions") or [])],
            "observed_mean_sigma": a.get("observed_mean"),
            "null_bar_sigma": a.get("null_bar"),
            "null_max_sigma": a.get("null_max"),
            "grounds": w.get("grounds")})
        (rec["unoccupied"] if state == "unoccupied" else
         rec["occupied"] if state == "occupied" else
         rec["not_assessed"]).append(w.get("where"))
    rec["kept"] = rec["occupied"] + rec["not_assessed"]
    rec["empty"] = not rec["kept"]
    return rec


def removed_solvent_named(record: dict) -> str:
    """What a deletion removed, counted by kind: waters and
    crystallization additives, each named only where present."""
    n_w = len((record or {}).get("removed_waters") or [])
    n_a = len((record or {}).get("removed_additives") or [])
    return " and ".join(x for x in (f"{n_w} water(s)" if n_w else "",
                                    f"{n_a} additive(s)" if n_a else "")
                        if x) or "nothing"


def additives_set_aside(inventory: list, decision: dict,
                        record) -> tuple:
    """Split the input's ligand inventory into the instances still
    compared and the crystallization additives this deletion removed as
    decided.

    An instance is set aside only where the decision asked for additives
    (`remove_additives`), the operation's record names it under
    `removed_additives` by chain, number and code, AND its code is in
    `refine.additives.ADDITIVES`. A ligand outside that table stays in the
    comparison whatever the record says, so its loss is still a loss.
    Returns `(kept, set_aside)`.
    """
    if not ((decision or {}).get("kwargs") or {}).get("remove_additives") \
            or not isinstance(record, dict):
        return list(inventory or []), []
    from ..refine import additives as _additives
    named = set()
    for a in record.get("removed_additives") or []:
        try:
            named.add((str(a.get("chain")), int(a.get("resnum")),
                       str(a.get("comp")).strip().upper()))
        except (TypeError, ValueError):
            continue
    kept, aside = [], []
    for inst in inventory or []:
        key = (str(inst.chain), int(inst.seqid), str(inst.code).upper())
        (aside if key in named and key[2] in _additives.ADDITIVES
         else kept).append(inst)
    return kept, aside


#: The standard-geometry count of each model file this process has
#: counted, by content digest, so a cycle's input is counted once.
_SG_COUNTS: dict = {}


def standard_geometry_of(path: str, work_dir) -> dict:
    """`validate.standard_geometry.count` of one model, kept by digest."""
    from ..validate import standard_geometry as _sg
    key = digest(path)
    if key not in _SG_COUNTS:
        pathlib.Path(work_dir).mkdir(parents=True, exist_ok=True)
        _SG_COUNTS[key] = _sg.count(str(path), work_dir=str(work_dir))
    return {**_SG_COUNTS[key], "model": str(path), "sha256": key}


# ------------------------------------------------------------- utilities

def digest(path) -> str:
    """The full SHA-256 of a file, so a rollback can be asserted."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_new_directory(out: pathlib.Path, *inputs) -> None:
    """Nothing is written into a directory that holds an input.

    `ReadOnlyGuard` makes the same refusal inside each operation, and it
    makes it after the driver has already written the before-state and
    the log row into that directory. Checking here means the refusal
    arrives before anything is on disk, and it covers the driver's own
    files, which no operation's guard sees.
    """
    holder = {pathlib.Path(p).resolve().parent for p in inputs if p}
    here = out.resolve()
    for d in holder:
        if here == d or d in here.parents or here in d.parents:
            raise DriverError(
                f"{out} holds, or is held by, a directory carrying an "
                f"input to this run ({d}). Every version of the model and "
                f"every record of a decision is written into a NEW "
                f"directory, so that a rollback is the current model not "
                f"advancing rather than a file being restored, and so "
                f"that no run can overwrite what it was given. Nothing "
                f"was written.")


def _dig(record: dict, path: str):
    """Walk a dotted path into a record, or None if it is not there."""
    node = record
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


#: What an unmeasured R-free means for the run, per model it was owed for.
_R_FREE_UNMEASURED_MEANS = {
    "compared_with": (
        "every cycle's R-free comparison with this model is NOT COMPARED, "
        "which is not a pass and decides no cycle either way: each cycle "
        "is judged on what its own two models measure"),
    "run_input": (
        "where R-free stays unmeasured on a cycle's two models it is NOT "
        "EVALUATED, which is not a pass, so a cycle is kept only where its "
        "rule allows R-free unmeasured (a local or a standard-geometry "
        "correction) and a refinement, whose rule needs R-free on both "
        "models, is not judged and not kept"),
}


def input_test_set(state, reflections) -> tuple:
    """`(test_set, absent_because)` for the run's input, from its state.

    `test_set` is the record `state.recalculated_fit` carries: the
    deposited test set of a structure-factor mmCIF as the refinement
    identified it, whether it was rewritten into REFMAC's convention,
    and what REFMAC's log states. Where it is None, `absent_because`
    says why: no reflection file, an input whose R-free was not
    measured, a refinement that read an MTZ, or a measurement that
    carries no such record.
    """
    if not reflections:
        return None, ("no reflection file was given, so no test set "
                      "was read")
    rec = _dig(state or {}, "global_fit.recalculated")
    rec = rec if isinstance(rec, dict) else {}
    got = rec.get("test_set")
    if isinstance(got, dict):
        return got, None
    rf = rec.get("r_free")
    if not (isinstance(rf, dict) and rf.get("status") == _state.MEASURED):
        return None, ("the run's input has no measured R-free, so no "
                      "figure rests on a test set. r_free_not_measured "
                      "gives the reason")
    if str(reflections).lower().endswith(".mtz"):
        return None, ("the refinement read an MTZ, whose flag column it "
                      "reads in its own convention, so no test set was "
                      "identified or rewritten")
    return None, ("the measurement of the run's input carries no "
                  "test-set record")


def r_free_not_measured(owed: list, stopped: str | None = None) -> list:
    """Each model an R-free was owed for and not measured, with the reason.

    `owed` is `(role, model, state)` per model: `compared_with` for the
    model every cycle is compared with and `run_input` for the run's own
    input. A model whose R-free was measured is left out. A role whose
    state is None was never measured by this run, which stopped first
    (`stopped` names the stop), and is listed with that reason. Where both
    roles are one model it is listed once, under both roles.

    Each entry carries the NOT MEASURED node's reason and remedy, its
    `cause` (`state.R_FREE_CAUSES`), whether that remedy is an input the
    depositor holds (`put_to_the_depositor`), and, where REFMAC stopped on
    a component, the components its own log names
    (`refmac.no_restraint_dictionary_for`,
    `refmac.library_description_mismatch_for`).

    ON NOTHING: an empty list says every R-free owed was measured. The
    driver records None, not this list, where no reflection file was given
    and no R-free was owed.
    """
    out, by_model = [], {}
    for role, model, st in owed:
        if st is None:
            node = _state.not_measured(
                "this run measured no state for this model, because it "
                "stopped before the first measurement"
                + (f" ({stopped})" if stopped else ""),
                "a run that reaches its first cycle",
                cause="not_measured_by_this_run")
        else:
            node = _dig(st, "global_fit.recalculated.r_free")
            node = node if isinstance(node, dict) else {}
        if node.get("status") == _state.MEASURED \
                and node.get("value") is not None:
            continue
        key = str(model)
        if key in by_model:
            by_model[key]["roles"].append(role)
            by_model[key]["what_this_means"].append(
                _R_FREE_UNMEASURED_MEANS[role])
            continue
        cause = node.get("cause") or "not_recorded"
        depositor, cause_means = _state.R_FREE_CAUSES.get(
            cause, (False, "the record does not attribute the cause to an "
                           "input the depositor holds"))
        entry = {
            "model": key,
            "roles": [role],
            "reason": (node.get("reason")
                       or "the state carries no recalculated R-free"),
            "what_would_supply_it": node.get("what_would_supply_it"),
            "cause": cause,
            "put_to_the_depositor": depositor,
            "put_to_the_depositor_because": cause_means,
            "no_restraint_dictionary_for": list(
                node.get("no_restraint_dictionary_for") or []),
            "library_description_does_not_match": list(
                node.get("library_description_does_not_match") or []),
            "covalent_link_to": list(node.get("covalent_link_to") or []),
            "refmac_said": list(node.get("refmac_said") or []),
            "what_this_means": [_R_FREE_UNMEASURED_MEANS[role]],
        }
        by_model[key] = entry
        out.append(entry)
    return out


# --------------------------------------------------- what actually moved

def _content_unchanged(before_model: str, after_model: str,
                       moved_report: dict) -> dict:
    """Whether a written model is identical in content to its input.

    Four things must all agree: no atom only in the input, none only in
    the output, none moved, and no occupancy or B factor different.
    `moved` supplies the first three from coordinates. Occupancy and
    isotropic B are read here and compared to three decimal places,
    because an operation that resets either and moves nothing has still
    changed the model.

    A comparison that could not be made is not reported as unchanged. If
    either file cannot be read the answer is False, with the reason, so
    the cycle goes on to be judged in the ordinary way.
    """
    out = {"unchanged": False,
           "atoms_compared": (moved_report or {}).get("atoms_compared")}
    m = moved_report or {}
    if not m.get("comparable"):
        out["why_not_decided"] = (
            "the two files could not be compared: "
            + str(m.get("because")))
        return out
    if (m.get("atoms_moved") or m.get("atoms_only_in_before")
            or m.get("atoms_only_in_after")):
        return out

    def _occ_b(path):
        import gemmi
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        return {(c.name, r.seqid.num, r.seqid.icode, r.name, at.name,
                 at.altloc): (round(at.occ, 3), round(at.b_iso, 3))
                for c in st[0] for r in c for at in r}
    try:
        b, a = _occ_b(before_model), _occ_b(after_model)
    except Exception as exc:                                  # noqa: BLE001
        out["why_not_decided"] = (
            f"occupancies and B factors could not be read: "
            f"{type(exc).__name__}: {exc}")
        return out
    differing = sum(1 for k in b if k in a and b[k] != a[k])
    out["occupancy_or_b_differences"] = differing
    out["unchanged"] = differing == 0
    out["measured_by"] = (
        "a comparison of the two files: atom presence and position "
        "from `moved`, occupancy and isotropic B read here. It is "
        "independent of what the operation reported")
    return out


def moved(before_model: str, after_model: str) -> dict:
    """Which atoms and residues moved, measured from the two files.

    The operation's own record is not consulted. A record is the
    operation's account of itself, and a coordinate comparison is
    independent of any error in that account. It is also what the
    oscillation stop condition needs, which is defined over the set of
    residues moved rather than over what each operation chose to
    report.

    Atoms of the first model are matched by name within (chain, sequence
    number, insertion code, residue name, altloc), never by position in
    a list, so a reordered file compares atom for atom. An atom counts
    as moved when its position differs by more than 1e-9 A. A file
    carrying two atoms under one key cannot be matched and is reported
    as not comparable rather than as every atom having moved.
    """
    def index(path):
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        out = {}
        for ch in st[0]:
            for res in ch:
                for a in res:
                    key = (ch.name, res.seqid.num,
                           (res.seqid.icode or "").strip(),
                           res.name.strip().upper(), a.name,
                           (a.altloc or "").strip())
                    if key in out:
                        return None, (
                            f"{path} carries two atoms keyed "
                            f"{key}, so the two files cannot be matched "
                            f"atom by atom and nothing is reported")
                    out[key] = (a.pos.x, a.pos.y, a.pos.z)
        return out, None

    b, err_b = index(before_model)
    a, err_a = index(after_model)
    if err_b or err_a:
        return {"comparable": False, "because": err_b or err_a,
                "atoms_moved": None, "residues": None}
    only_b = sorted(b.keys() - a.keys())
    only_a = sorted(a.keys() - b.keys())
    common = b.keys() & a.keys()
    shifts, residues = [], {}
    for k in common:
        d = sum((x - y) ** 2 for x, y in zip(b[k], a[k])) ** 0.5
        if d > 1e-9:
            shifts.append(d)
            residues.setdefault(f"{k[0]}/{k[1]}{k[2]}", 0)
            residues[f"{k[0]}/{k[1]}{k[2]}"] += 1
    return {
        "comparable": True,
        "atoms_compared": len(common),
        "atoms_only_in_before": len(only_b),
        "atoms_only_in_after": len(only_a),
        "atoms_moved": len(shifts),
        "largest_shift_A": round(max(shifts), 4) if shifts else 0.0,
        "total_shift_A": round(sum(shifts), 4),
        "residues": sorted(residues),
        "atoms_moved_per_residue": residues,
        "measured_by": ("a coordinate comparison between the two files, "
                        "keyed on chain, sequence number, insertion code, "
                        "residue name, atom name and altloc. It is "
                        "independent of what the operation reported"),
    }


# ------------------------------------------------- resolving a decision

def resolve(operation_id: str) -> dict:
    """The catalogue's record for an operation, and the callable it names.

    Resolved through the catalogue rather than by importing a function
    the driver happens to know, so that the driver and the surface an
    agent reads cannot disagree about what a named operation is. An
    operation the catalogue does not carry is refused: the catalogue
    is the whole set a caller chooses from.
    """
    try:
        record = _catalogue.operation(operation_id)
    except KeyError as exc:
        raise DecisionRefused(
            f"{operation_id!r} is not in the operation catalogue, so "
            f"nothing was applied. `catalogue.index()` lists what can be "
            f"chosen.") from exc
    call = record.get("call") or {}
    module, function = call.get("module"), call.get("function")
    if not module or not function:
        raise DecisionRefused(
            f"the catalogue record for {operation_id!r} names no module "
            f"and function to call, so it cannot be driven. Nothing was "
            f"applied.")
    try:
        fn = getattr(importlib.import_module(module), function)
    except (ImportError, AttributeError) as exc:
        raise DecisionRefused(
            f"the catalogue says {operation_id!r} is "
            f"{module}.{function} and that could not be imported "
            f"({type(exc).__name__}: {exc}). The catalogue and the "
            f"package have drifted. Nothing was applied.") from exc
    return {"operation_id": operation_id, "record": record, "call": call,
            "callable": fn}


_SF_COEFFICIENTS = "coefficients"
_SF_OBSERVATIONS = "observations"


def _sf_kind(resolved: dict) -> str:
    """What `sf` must carry for the operation a decision resolved to.

    Keyed on the callable, not on the catalogue id: several catalogue
    rows share one function (`geometry.bond` and `geometry.angle` are
    both `depverdict.geometry.fix.apply`), and the policy declares
    `sf_is` per operation, which is per callable.

    An operation the policy's table does not carry gets observations.
    That is the safe default: a density builder handed amplitudes raises
    with the file named, while a refinement handed coefficients runs and
    writes a wrong model.
    """
    try:
        from . import policy as _pol
        call = resolved.get("call") or {}
        mod, fn = call.get("module"), call.get("function")
        for op in _pol.OPERATIONS:
            if op.module == mod and op.func == fn:
                return op.sf_is
    except Exception:                                         # noqa: BLE001
        pass
    return _SF_OBSERVATIONS


def _operations_from_state(state, call, decision=None, *, model=None,
                           zone_refinement: bool = False) -> tuple:
    """`operations` for a geometry edit, from the report's own rows.

    The rules have one source. `geometry.fix.propose` decides how an
    outlier row becomes an operation: it groups by residue, collapses
    a residue whose internal geometry has gone, and selects
    `geometry.tau` for an angle on N-CA-C because that row asserts
    something different. This function calls it rather than restating
    it.

    The rows are the report's, not the restraint library's. The two
    lists differ, the library's standard deviations being tighter, and
    a recommendation made from the report's bar is driven with the
    report's rows so that it corrects toward the target it was
    justified by.

    Where the report did not supply a class, or set its rows on a
    residue aside, this package's own rows of that class stand in,
    selected by `policy.local_geometry_stand_ins`, the rule the
    branches read through: bonds and angles from the archive's
    standard-geometry instrument run here, and planes from the
    restraint library's planar groups merged as the archive measures
    them.

    Rows the deciding branch declines are dropped, and a decision that
    names a residue gets the rows at that residue only.

    `model` is the file the operations will edit and `zone_refinement`
    says the writer is given a map. With both, `propose` keeps the rows
    of a standard amino acid apart rather than collapsing three or more
    to `idealise`, because the writer corrects that residue's bonds and
    angles by one zone refinement.

    Returns `(operations, why_not)`. Where the list is empty `why_not`
    gives the reason, which the caller reports as a refusal.
    """
    if not isinstance(state, dict):
        return [], ("no state record was passed to this cycle, so the "
                    "report's outlier rows were not available")
    flags = state.get("validation_flags") or {}
    from . import policy as _pol
    rows: list = []
    for cls in ("bond", "angle", "plane"):
        node = flags.get(cls) or {}
        items = (list(node.get("outliers") or [])
                 if node.get("status") == "MEASURED" else [])
        items += [o for _i, o in
                  _pol.local_geometry_stand_ins(state, cls)[0]]
        for o in items:
            if not isinstance(o, dict):
                continue
            row = dict(o)
            # The state carries the class as the node name rather than
            # as a field on the row, and `propose` filters on `kind`,
            # so the class is set on the row.
            row.setdefault("kind", cls)
            # The state names a residue as `where: "A/126"` and
            # `propose` keys on separate `chain` and `seqid`, so the
            # one field is split here. What becomes an operation is
            # still decided entirely by `propose`.
            if "chain" not in row or row.get("seqid") is None:
                where = str(row.get("where") or "")
                chain, _, rest = where.partition("/")
                num = "".join(c for c in rest if c.isdigit())
                icode = rest[len(num):].strip() if num else ""
                if chain and num:
                    row.setdefault("chain", chain)
                    row.setdefault("seqid", int(num))
                    row.setdefault("icode", icode)
            rows.append(row)

    # The deciding branch's own conditions are applied here too. `R15`
    # declines a row whose `still_past_the_report_s_bar` is False and a
    # row whose `library_correction_applicable` is False, so the list
    # built here leaves the same rows out. The conditions are read from
    # the row, not restated as thresholds, so each has one definition.
    dropped_by_condition = []
    kept = []
    for row in rows:
        if row.get("still_past_the_report_s_bar") is False:
            dropped_by_condition.append(
                (row.get("where"), "no longer past the report's bar"))
            continue
        if row.get("library_correction_applicable") is False:
            dropped_by_condition.append(
                (row.get("where"), "no library correction applies"))
            continue
        kept.append(row)
    rows = kept

    # The list is scoped to the residue the decision names. `R15` is
    # row-scope: it emits one recommendation per outlier row, so a
    # decision targets one residue and its operations name only that
    # residue. Every per-residue guarantee above this, including the
    # phase gate's rule that a ligand waits, depends on that. At a
    # standard amino acid the writer refines the polymer residues within
    # `fix.ZONE_HALF_WIDTH` of it as well, and never a ligand: the
    # refinement's input holds polymer residues and waters only.
    #
    # A decision that names no target gets the whole set, because a
    # state-scope branch proposes over the whole model.
    target = str((decision or {}).get("where") or "").strip()
    scoped_out = 0
    if target:
        before = len(rows)
        rows = [r for r in rows
                if str(r.get("where") or "").strip() == target]
        scoped_out = before - len(rows)
        if not rows:
            return [], (
                f"the decision names {target!r} and no remaining "
                f"outlier row is at that residue"
                + (f" ({len(dropped_by_condition)} row(s) were dropped "
                   f"by the branch's own conditions first)"
                   if dropped_by_condition else ""))

    if not rows:
        if dropped_by_condition:
            return [], (
                f"every one of the {len(dropped_by_condition)} outlier "
                f"row(s) was dropped by a condition the deciding branch "
                f"also applies: "
                + "; ".join(f"{w}: {r}"
                            for w, r in dropped_by_condition[:6])
                + (" ..." if len(dropped_by_condition) > 6 else ""))
        return [], ("the state record carries no bond, angle or plane "
                    "outlier rows, so there is nothing to propose")
    try:
        from ..geometry import fix as _fix
        _st = None
        if model is not None and zone_refinement:
            _st = gemmi.read_structure(str(model))
            _st.setup_entities()
        ops = _fix.propose(rows, st=_st,
                           zone_refinement=bool(zone_refinement
                                                and _st is not None))
    except Exception as exc:                                  # noqa: BLE001
        return [], (f"depverdict.geometry.fix.propose raised on "
                    f"{len(rows)} row(s): {type(exc).__name__}: {exc}")
    if not ops:
        return [], (f"propose returned nothing for {len(rows)} "
                    f"outlier row(s), so none of them is addressable "
                    f"by this operation")
    # The sub-operation must match the catalogue row. One function
    # implements bond, angle, tau and idealise, and the catalogue
    # carries a row per sub-operation, so driving the whole list under
    # one row would log edits under a claim that row does not make.
    want = (call.get("sub_operation") or "").strip()
    if want:
        ops = [o for o in ops if (o.get("op") or "").strip() == want]
        if not ops:
            return [], (f"no proposed operation is a {want!r}, which is "
                        f"the sub-operation this catalogue row stands "
                        f"for")
    return ops, ""


def _do_not_fit_spans(state) -> list:
    """`disordered_regions.do_not_fit` as (chain, first, last), or []."""
    node = ((state or {}).get("disordered_regions") or {}).get("do_not_fit")
    if not (isinstance(node, dict) and node.get("status") == "MEASURED"):
        return []
    out = []
    for seg in node.get("value") or []:
        try:
            ch, span = str(seg).split("/", 1)
            lo, hi = (int(x) for x in span.split("-", 1))
        except ValueError:
            continue
        out.append((ch, lo, hi))
    return out


def _rotamer_operations_from_state(state, *, model, maps,
                                   decision=None) -> tuple:
    """`operations` for `geometry.rotamer`, from the LOCAL outlier rows.

    What this joins. the state names the side chains this package's own
    evaluator calls rotamer outliers, under `local_validation.rotamer`.
    The writer, `geometry.fix.apply` with the `rotamer` sub-operation,
    takes a target torsion set per residue and decides nothing about
    which. `geometry.density_fit.fit_residue` scores the rotamer
    library's modes against the map and returns the one that beats the
    modelled conformation, or the figure that refused it. Each existed
    and nothing passed one to the next.

    The rules are the chooser's and the writer's, not restated here.
    Which mode is taken, the gain it must show and the clash comparison
    are `density_fit.fit_residue`'s. Whether the result is kept is the
    writer's evidence test and the cycle's judge. This function only
    carries rows from one to the other and accounts for every one.

    The map is this cycle's. `maps` is the coefficient file the state
    was computed with, which is the file the writer is handed as its
    evidence, so the chooser and the writer read one map.

    A residue in a segment the state calls do-not-fit is not offered.
    The record says those flags are correct and that driving them down
    models order that was not observed.

    RETURNS `(operations, why_not, accounting)`. The accounting carries
    one row per outlier examined, proposed or declined with the
    chooser's own reason, and its counts are asserted to close.
    """
    acct = {
        "what_this_is": (
            "one row per local rotamer outlier, saying whether a library "
            "rotamer was proposed for it and, where none was, the "
            "figure that refused it. Built by the driver because the "
            "writer takes its targets as an argument"),
        "source": "local_validation.rotamer in the state this cycle was "
                  "decided on",
        "chooser": "depverdict.geometry.density_fit.fit_residue",
        "writer": "depverdict.geometry.fix.apply, sub-operation rotamer",
        "maps": str(maps) if maps else None,
        "n_outliers_in_state": 0, "n_examined": 0, "n_proposed": 0,
        "n_declined": 0, "rows": []}
    if not isinstance(state, dict):
        return [], ("no state record was passed to this cycle, so the "
                    "local rotamer outliers were not available"), acct
    node = (state.get("local_validation") or {}).get("rotamer")
    if not isinstance(node, dict) or "status" not in node:
        return [], ("the state record carries no local_validation.rotamer "
                    "node, so no local rotamer outlier is named"), acct
    if node.get("status") != "MEASURED":
        return [], (f"local_validation.rotamer is NOT MEASURED: "
                    f"{node.get('reason')}"), acct
    outliers = [o for o in (node.get("outliers") or [])
                if isinstance(o, dict)]
    acct["n_outliers_in_state"] = len(outliers)
    if not outliers:
        return [], ("local_validation.rotamer is measured and the set is "
                    "empty, so there is nothing to propose"), acct
    if maps is None:
        return [], ("no map is available for the current coordinates, "
                    "and the target is chosen on the density"), acct

    from ..diagnose import density as _D
    from ..geometry import density_fit as _df
    from ..geometry import library as _lib

    st = gemmi.read_structure(str(model))
    st.setup_entities()
    st.setup_cell_images()
    maps_obj = _D.Maps(str(maps))
    maps_obj.assert_matches_model(st)
    lib = _lib.restraints({r.name.strip().upper()
                           for ch in st[0] for r in ch})
    spans = _do_not_fit_spans(state)
    target = str((decision or {}).get("where") or "").strip()

    ops, rows = [], []
    for o in outliers:
        where = str(o.get("where") or "")
        if target and where != target:
            continue
        chain, seqid = str(o.get("chain") or ""), o.get("seqid")
        icode = str(o.get("icode") or "").strip()
        altloc = str(o.get("altloc") or "").strip()
        row = {"where": where, "comp": o.get("resname"),
               "altloc": altloc, "score_pct": o.get("score_pct")}
        rows.append(row)
        res = None
        for ch in st[0]:
            if ch.name != chain:
                continue
            for r in ch:
                if r.seqid.num == seqid \
                        and (r.seqid.icode or "").strip() == icode:
                    res = r
                    break
        if res is None:
            row.update(outcome="declined", stage="lookup", why=(
                f"the state names {where} and the model on disk carries "
                f"no such residue, so nothing was scored for it"))
            continue
        inside = [s for s in spans
                  if s[0] == chain and s[1] <= int(seqid) <= s[2]]
        if inside:
            row.update(outcome="declined", stage="do_not_fit", why=(
                f"{where} lies in {chain}/{inside[0][1]}-{inside[0][2]}, "
                f"which the state record lists under "
                f"disordered_regions.do_not_fit: its flags describe "
                f"genuine disorder, so no conformation is proposed"))
            continue
        comp = lib.get(res.name.strip().upper())
        if comp is None:
            row.update(outcome="declined", stage="library", why=(
                f"the restraint library defines no {res.name}, so the "
                f"torsions cannot be turned and nothing was scored"))
            continue
        try:
            f = _df.fit_residue(st, res, comp.rt, maps_obj,
                                chain_name=chain, seqid=seqid,
                                altloc=altloc)
        except Exception as exc:                              # noqa: BLE001
            row.update(outcome="declined", stage="chooser_raised", why=(
                f"the chooser raised on this residue, so nothing is "
                f"proposed for it: {type(exc).__name__}: "
                f"{str(exc)[:300]}"))
            continue
        row.update(current_chis=f.get("current_chis"),
                   current_weakest_sigma=f.get("current_weakest_sigma"),
                   current_weakest_atom=f.get("current_weakest_atom"),
                   modes_tried=f.get("modes_tried"),
                   best=f.get("best"), gain_sigma=f.get("gain_sigma"))
        if not f.get("applied"):
            row.update(outcome="declined", stage="chooser",
                       why=str(f.get("declined") or "the chooser gave no "
                                                     "reason"))
            continue
        ops.append({"op": "rotamer", "chain": chain, "seqid": seqid,
                    "icode": icode, "altloc": altloc,
                    "chis": [float(x) for x in f["chis"]],
                    "because": f["because"],
                    "target_chosen_by":
                        "depverdict.geometry.density_fit.fit_residue"})
        row.update(outcome="proposed", stage="chooser",
                   chis=[float(x) for x in f["chis"]],
                   why=f["because"])

    n_prop = sum(1 for r in rows if r.get("outcome") == "proposed")
    n_decl = sum(1 for r in rows if r.get("outcome") == "declined")
    # The counts close, or nothing is proposed. a row with neither
    # outcome is an outlier nothing decided, and an accounting that
    # quietly excluded it would read as covering the set.
    if n_prop + n_decl != len(rows) or n_prop != len(ops):
        raise DriverError(
            f"the rotamer accounting does not close: {n_prop} proposed + "
            f"{n_decl} declined against {len(rows)} row(s) and "
            f"{len(ops)} operation(s). Nothing was applied. This is a "
            f"bug in depverdict, not in your file.")
    acct.update(n_examined=len(rows), n_proposed=n_prop, n_declined=n_decl,
                rows=rows, counts_close=True,
                scoped_to=(target or None))
    if ops:
        return ops, "", acct
    if not rows:
        return [], (f"the decision names {target!r} and no local rotamer "
                    f"outlier is at that residue"), acct
    return [], (f"{len(rows)} local rotamer outlier(s) were examined "
                f"against the density and no library rotamer was "
                f"proposed for any of them"), acct


def _declares_molprobity_copy(resolved: dict) -> bool:
    """Whether the operation names `molprobity_copy` in its signature.

    Read from the catalogue's declared arguments, then from the live
    signature. A signature that only takes `**kwargs` does not declare
    it, and is not passed one.
    """
    call = resolved.get("call") or {}
    if DRIVER_PASSES_THE_JUDGE_S_COPY in (call.get("optional") or {}):
        return True
    try:
        params = inspect.signature(resolved["callable"]).parameters
    except (KeyError, TypeError, ValueError):
        return False
    return DRIVER_PASSES_THE_JUDGE_S_COPY in params


def _declares(resolved: dict, name: str) -> bool:
    """Whether the operation's live signature names `name`. A signature
    that only takes `**kwargs` does not declare it."""
    try:
        params = inspect.signature(resolved["callable"]).parameters
    except (KeyError, TypeError, ValueError):
        return False
    return name in params


def _judge_s_copy_for(resolved: dict, state: dict | None) -> dict | None:
    """The copy the state's judge measured with, for an operation that
    declares `molprobity_copy`, or None."""
    if not _declares_molprobity_copy(resolved):
        return None
    copy = _dig(state or {}, "independent_quality.molprobity_copy")
    return copy if isinstance(copy, dict) and copy else None


def _judge_s_copy_absent_because(resolved: dict, state: dict | None) -> str:
    """Why no copy was passed, as the row records it."""
    if not _declares_molprobity_copy(resolved):
        return ("not passed: this operation declares no molprobity_copy, "
                "so any MolProbity gate of its own selects its copy itself")
    return ("not passed: the state record names no MolProbity copy, "
            "because its judge measured nothing, so the operation's gate "
            "selects its copy itself")


def _build_kwargs(resolved: dict, decision: dict, *, model: str,
                  out_dir: str, maps: str | None,
                  reflections: str | None,
                  observation: str | None = None,
                  state: dict | None = None,
                  report: str | None = None,
                  libin: str | None = None,
                  script_keywords: list | None = None,
                  refinement_script: str | None = None,
                  report_current: bool = True,
                  report_bound_to: str | None = None) -> dict:
    """The arguments the operation is called with, and the refusals.

    Refuses rather than overrides. A caller that passed `maps` believing
    it would be used holds a different picture of the run from the one
    it would get, and a refusal makes that visible.
    """
    call = resolved["call"]
    given = dict(decision.get("kwargs") or {})

    # `operations` is built here where the operation requires it and
    # the decision supplies none.
    # `R15` recommends `geometry.apply` without the list, which is
    # built by `depverdict.geometry.fix.propose`: that function groups by
    # residue, collapses a residue whose internal geometry has gone,
    # and picks `geometry.tau` for an N-CA-C angle. `policy` imports
    # nothing from the package, so it does not restate those rules. The
    # driver calls the function on the report's own outlier rows in the
    # state this cycle was decided on.
    # The rotamer targets, built from the local outlier rows.
    #
    # The generic builder below reads the REPORT's bond, angle and plane
    # rows, which carry nothing a rotamer operation can use, so
    # `geometry.rotamer` was refused on every state for want of
    # `operations`. Its targets come from the state's own
    # `local_validation.rotamer` rows, each scored against this cycle's
    # map by the function that already ranks library modes.
    #
    # Where every outlier was examined and none was proposed, the cycle
    # is a declination on the evidence and not a decision that could
    # not be executed. `declined_at_proposal` carries the accounting to
    # `iterate`, which records it the way it records a writer that
    # declined every site it was given.
    operations_built = None
    declined_at_proposal = None
    _built_by_driver = []
    _rotamer_route = (
        (call.get("sub_operation") or "").strip() == "rotamer"
        and "operations" in (call.get("required") or ())
        and "operations" not in given)
    if _rotamer_route:
        _ops, _why, operations_built = _rotamer_operations_from_state(
            state, model=model, maps=maps, decision=decision)
        if _ops:
            given["operations"] = _ops
            _built_by_driver.append("operations")
        elif operations_built.get("n_examined"):
            given["operations"] = []
            _built_by_driver.append("operations")
            declined_at_proposal = {
                "message": (
                    f"no operation was proposed, so no model was "
                    f"written. {operations_built['n_examined']} local "
                    f"rotamer outlier(s) were examined against the "
                    f"density and every one was declined before the "
                    f"writer was called: "
                    + "; ".join(
                        f"{r.get('where')} {r.get('comp')}: "
                        f"{str(r.get('why'))[:110]}"
                        for r in operations_built["rows"][:3])),
                "record": {
                    "model": str(model), "output": None,
                    "operations_applied": [],
                    "operations_declined": [
                        {"op": "rotamer", "where": r.get("where"),
                         "comp": r.get("comp"),
                         "stage": r.get("stage"),
                         "declined": r.get("why")}
                        for r in operations_built["rows"]],
                    "atoms_moved": 0,
                    "state": "all_proposals_declined_before_the_writer",
                    "what_this_is": (
                        "every local rotamer outlier was scored against "
                        "the map and none had a library rotamer the "
                        "density prefers by the chooser's own margin, "
                        "so the writer was not called. That is the "
                        "chooser's bar working rather than a failure. "
                        "No model was written because none was needed."),
                    "operations_built_by_driver": operations_built}}
        elif maps is not None:
            raise DecisionRefused(
                f"{resolved['operation_id']} requires `operations` and "
                f"the recommendation supplies none. The driver builds "
                f"it from the state's local rotamer outliers and could "
                f"not: {_why}")
        # with no map at all, the `sf` refusal below names the file

    if (not _rotamer_route
            and "operations" in (call.get("required") or ())
            and "operations" not in given):
        built_ops, why = _operations_from_state(
            state, call, decision=decision, model=model,
            zone_refinement=(maps is not None
                             and not given.get("geometry_only")))
        if built_ops:
            given["operations"] = built_ops
        elif why:
            # Where the list cannot be built and the density file the
            # operation needs is also absent, the refusal for the
            # density file is raised further down. The density file
            # is the input only the caller can supply, whereas
            # `operations` is the driver's to build, so that refusal
            # names what the caller has to provide.
            #
            # The condition is the one the later check uses, read
            # from the operation's declared `sf_is` rather than from
            # the required list: `sf` is optional on these operations,
            # so the required list does not show that density is
            # needed.
            _declared = _sf_kind(resolved)
            _needed_file = (maps if _declared == _SF_COEFFICIENTS
                            else reflections)
            _density_owed = (
                "sf" in (resolved.get("signature_args") or ())
                or "sf" in (call.get("optional") or {})
                or "sf" in (call.get("required") or ()))
            if (_density_owed and _needed_file is None
                    and not given.get("geometry_only")):
                pass            # the sf refusal below names the file
            else:
                raise DecisionRefused(
                    f"{resolved['operation_id']} requires `operations` "
                    f"and the recommendation supplies none. The driver "
                    f"builds it from the state's own outlier rows and "
                    f"could not: {why}")
    # The validation report is supplied where an operation declares
    # it. `solvent.prune` reads its clash and weak-density evidence
    # from the report's own residue rows and its refuting evidence
    # from the map, so with no report only the map arm can fire.
    #
    # `validation_report` is not in `DRIVER_SUPPLIES`. That tuple names
    # what the driver owns and refuses a caller for passing: `model`
    # and `out_dir` fix which file is operated on, and `maps` and `sf`
    # are recomputed each cycle. A report is an input to the run and is
    # not recomputed, so a decision may name its own.
    report_supplied_by_driver = False
    # THE REPORT DESCRIBES THE MODEL IT SCORED. It is supplied only while
    # the model is still that one; after a kept change it is withheld, so
    # an operation does not act on rows about atoms that have moved, and
    # uses its own measurements instead.
    report_withheld = bool(report) and not report_current and \
        "validation_report" in (call.get("optional") or {}) and \
        "validation_report" not in given
    if report and report_current \
            and "validation_report" in (call.get("optional") or {}) \
            and "validation_report" not in given:
        given["validation_report"] = str(report)
        report_supplied_by_driver = True
    # AN OPERATION THAT CAN RESTRICT ITSELF TO WHAT HAS NOT MOVED is given
    # the withheld report together with the model the report scored
    # (`report_scored_model`), and uses its rows only for residues that
    # are unchanged since (`refine.run.report_rows_still_describe`).
    report_carried = False
    if report_withheld and report_bound_to \
            and "report_scored_model" in (call.get("optional") or {}) \
            and "report_scored_model" not in given:
        given["validation_report"] = str(report)
        given["report_scored_model"] = str(report_bound_to)
        report_supplied_by_driver = True
        report_carried = True

    # The run's restraint dictionary is supplied to any operation that
    # declares `libin`, as standalone `--refine` forwards `--libin` to
    # REFMAC. A component only that dictionary defines can then be
    # refined through the loop.
    #
    # `libin` is not in `DRIVER_SUPPLIES`, for the same reason as the
    # report: a dictionary is an input to the run, and a decision may
    # name its own.
    libin_supplied_by_driver = False
    if libin and "libin" in (call.get("optional") or {}) \
            and "libin" not in given:
        given["libin"] = str(libin)
        libin_supplied_by_driver = True

    # THE DEPOSITOR'S PROTOCOL. Where the run was given the depositor's
    # refinement script, the whole-model refinement runs under its
    # keywords (weights, B restraint, solvent, scaling) rather than the
    # package defaults, because that is the protocol the model was
    # refined with. A decision naming its own keywords keeps them.
    keywords_supplied_by_driver = False
    if script_keywords \
            and resolved.get("operation_id") in REFINE_UNDER_THE_PROTOCOL \
            and "keywords" in (call.get("optional") or {}) \
            and "keywords" not in given:
        given["keywords"] = list(script_keywords)
        keywords_supplied_by_driver = True
    # The script goes with its keywords, so the refinement's own record
    # compares the run's keywords with the protocol the script states and
    # names the script that applied.
    script_supplied_by_driver = False
    if keywords_supplied_by_driver and refinement_script \
            and "refinement_script" in (call.get("optional") or {}) \
            and "refinement_script" not in given:
        given["refinement_script"] = str(refinement_script)
        script_supplied_by_driver = True

    if DRIVER_PASSES_THE_JUDGE_S_COPY in given:
        raise DecisionRefused(
            f"the decision supplies {DRIVER_PASSES_THE_JUDGE_S_COPY}. The "
            f"driver passes the copy of MolProbity the cycle's judge "
            f"measures with, so an operation's own gate and the judge "
            f"measure with one copy. Remove it from the decision. Nothing "
            f"was applied.")
    if DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED in given:
        raise DecisionRefused(
            f"the decision supplies {DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED}. "
            f"The driver passes it, because the cycle's judge follows "
            f"every call the driver makes. Remove it from the decision. "
            f"Nothing was applied.")
    clash = [k for k in DRIVER_SUPPLIES if k in given]
    if clash:
        raise DecisionRefused(
            f"the decision supplies {', '.join(clash)}, which the driver "
            f"owns. `model` and `out_dir` fix which file is operated on "
            f"and where the result goes; `maps` and `sf` are recomputed "
            f"from the current coordinates each cycle, so that no "
            f"operation is scored against an earlier conformation. "
            f"Remove them from the decision. Nothing was applied.")

    sig_args = set(call.get("required") or []) | set(
        (call.get("optional") or {}).keys())

    # An argument the operation cannot accept is refused by name, at the
    # boundary that owns the arguments, rather than raising a TypeError
    # from inside the call and being recorded as the operation failing.
    # A misspelled argument arrives here looking exactly like a real
    # one.
    #
    # The acceptable names are the catalogue's declared arguments
    # together with the live signature's own parameters. The catalogue
    # is the contract an agent chooses from and the signature is what
    # the call will accept, so an argument in neither is one the call
    # would reject.
    #
    # Not checked: an operation whose signature takes **kwargs accepts
    # any name, and a callable whose signature cannot be read is not
    # checked at all. `unknown_arguments_checked` in the returned
    # record says whether the check ran.
    accepts_any_name, live = False, set()
    try:
        sig = inspect.signature(resolved["callable"])
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        for p in sig.parameters.values():
            if p.kind is inspect.Parameter.VAR_KEYWORD:
                accepts_any_name = True
            elif p.kind is not inspect.Parameter.VAR_POSITIONAL:
                live.add(p.name)
    checked = sig is not None and not accepts_any_name
    if checked:
        unknown = sorted(k for k in given
                         if k not in sig_args and k not in live)
        if unknown:
            raise DecisionRefused(
                f"the decision supplies {', '.join(unknown)}, which "
                f"{resolved['operation_id']} does not accept: its "
                f"signature names {', '.join(sorted(live)) or 'nothing'} "
                f"and takes no further keyword arguments. Passing it "
                f"would raise inside the operation and be recorded as "
                f"the operation failing. "
                f"`catalogue.operation({resolved['operation_id']!r})` "
                f"names every argument. Nothing was applied.")

    # The driver's own two arguments are checked like any other, since
    # the sweep above reads only what the decision supplied. Most
    # operations take `model` and `out_dir`. One that names its
    # destination `out_path` (`model.drop_zero_occupancy`,
    # `geometry.declash`) is given a derived path below. One whose
    # signature lacks `model` or a destination (`refine.carry` and
    # `ligand.retarget` take two named inputs and no `model`) is
    # refused by name, before the call.
    kwargs = dict(given)
    _driver_args = {"model": str(model), "out_dir": str(out_dir)}
    # An operation that names `out_path` and no `out_dir` gets a file
    # path derived from the directory this loop owns, so that it can
    # be driven. Only the filename is derived
    # (`<model stem>_out<suffix>`), so an operation cannot write
    # outside the cycle's own directory and the before-and-after
    # comparison stays a comparison of two files this loop placed.
    if "out_path" in sig_args and "out_dir" not in sig_args:
        _stem = pathlib.Path(str(model)).stem
        _suffix = pathlib.Path(str(model)).suffix or ".cif"
        _od = pathlib.Path(str(out_dir))
        _od.mkdir(parents=True, exist_ok=True)
        _driver_args = {"model": str(model),
                        "out_path": str(_od / f"{_stem}_out{_suffix}")}
    if checked:
        _cannot = sorted(k for k in _driver_args
                         if k not in sig_args and k not in live)
        if _cannot:
            raise DecisionRefused(
                f"the driver supplies {', '.join(_cannot)} to every "
                f"operation and {resolved['operation_id']} does not "
                f"accept that: its signature names "
                f"{', '.join(sorted(live)) or 'nothing'}. This loop "
                f"drives one model into one output directory, and an "
                f"operation that names its destination or its inputs "
                f"differently cannot be driven by it. "
                f"`catalogue.operation({resolved['operation_id']!r})` "
                f"names every argument. Nothing was applied.")
    kwargs.update(_driver_args)
    supplied_by_driver = sorted(_driver_args)
    # An argument the driver built is the driver's, and the row says
    # so. It travels in `given` because that is where the call is
    # assembled, which is not a statement about who supplied it.
    supplied_by_driver.extend(_built_by_driver)
    if report_supplied_by_driver:
        # Recorded, so the run says where the report came from and a
        # verdict that rests on the report's clash rows can be
        # reproduced.
        supplied_by_driver.append("validation_report")
    if libin_supplied_by_driver:
        # Recorded likewise. A refinement restrained to a supplied
        # dictionary is a different measurement from one restrained to
        # the monomer library, and the record says which was run.
        supplied_by_driver.append("libin")
    if keywords_supplied_by_driver:
        supplied_by_driver.append("keywords")
    if script_supplied_by_driver:
        supplied_by_driver.append("refinement_script")

    if "maps" in sig_args:
        if maps is None:
            raise DecisionRefused(
                f"{resolved['operation_id']} is scored on a map and no "
                f"map is available for the current coordinates. Supply "
                f"`reflections` to the run so the map can be recomputed, "
                f"or supply `maps` to the run for the first cycle. "
                f"Nothing was applied.")
        kwargs["maps"] = str(maps)
        supplied_by_driver.append("maps")

    sf_chosen = None
    # `sf` is the density evidence for a coordinate edit, and
    # `geometry_only=True` is the declared way to run without it.
    # Passing both raises inside the operation, so the driver supplies
    # `sf` only where the caller has not declared the ungated run, and
    # the log says which.
    if "sf" in sig_args and not given.get("geometry_only"):
        # What the operation wants is read before any file is required,
        # so the refusal names the file the call would open. An
        # operation declaring `sf_is=coefficients` builds its density
        # from the map, so a run given maps and no reflections has
        # what that operation needs.
        _wants_early = _sf_kind(resolved)
        _needed = (maps if _wants_early == _SF_COEFFICIENTS
                   else reflections)
        if _needed is None:
            _which = ("map coefficients, which it builds its own density "
                      "from" if _wants_early == _SF_COEFFICIENTS
                      else "the merged reflections")
            _flag = ("`maps`" if _wants_early == _SF_COEFFICIENTS
                     else "`reflections`")
            raise DecisionRefused(
                f"{resolved['operation_id']} moves coordinates and "
                f"measures each move against the data. Its `sf` carries "
                f"{_which}, and the run was given none. Supply {_flag}, "
                f"or declare `geometry_only=True` in the decision and "
                f"accept that the record will say the data was not "
                f"consulted. Nothing was applied.")
        # Which file is the density evidence is taken from the
        # operation's own declaration, `Operation.sf_is`. The signature
        # cannot decide it. Among the operations that take `sf` and no
        # `maps`, `geometry.fix.apply` builds its own density from it
        # and wants coefficients, while a refinement hands it to the
        # refinement program as HKLIN and wants the observations.
        #
        # The default is observations because that is the safe
        # direction: a density builder handed amplitudes with no phases
        # raises with the file named, while a refinement handed
        # coefficients runs and writes a wrong model.
        _wants = _sf_kind(resolved)
        if _wants == _SF_COEFFICIENTS:
            if maps is None:
                raise DecisionRefused(
                    f"{resolved['operation_id']} builds its own density "
                    f"from `sf`, so `sf` must carry map coefficients. The "
                    f"run was given no map file. Supply `maps`, or declare "
                    f"`geometry_only=True`. Nothing was applied.")
            kwargs["sf"] = str(maps)
            # The entry is the bare argument name, so a consumer
            # testing for the argument `sf` matches it. Which file was
            # chosen is recorded beside it, in `sf_chosen`.
            supplied_by_driver.append("sf")
            sf_chosen = {"kind": _SF_COEFFICIENTS, "path": str(maps),
                         "why": ("this operation declares "
                                 "sf_is=coefficients, so `sf` carries the "
                                 "map coefficients it builds density from")}
        else:
            kwargs["sf"] = str(reflections)
            supplied_by_driver.append("sf")
            # The caller's choice between amplitudes and intensities
            # goes with the file. An operation refining against a
            # file that states both refuses rather than choosing, and
            # this is where the caller's answer reaches an operation
            # chosen by name. It is passed only where the operation
            # can accept it, since an argument a signature does not
            # take is refused above.
            if observation and ("observation" in sig_args
                                or "observation" in live
                                or accepts_any_name):
                kwargs["observation"] = observation
                supplied_by_driver.append("observation")
            sf_chosen = {"kind": _SF_OBSERVATIONS, "path": str(reflections),
                         "why": ("this operation declares "
                                 "sf_is=observations, so `sf` carries the "
                                 "reflections")}

    # The reflection file is the run's whatever the operation calls it.
    # `sf` is handled above. `refine.refmac` and `refine.paired` name
    # the same file `mtz` and require it, so a
    # decision's `mtz` is compared with the run's file and refused
    # where it differs: the judge recalculates R-free against the run's
    # `reflections`, and a second file with a regenerated free set
    # would be judged on a free set the refinement had in its working
    # set. Where the run has no reflections there is nothing to compare
    # against and nothing is recalculated, so the rule applies only
    # when it has them.
    if "mtz" in sig_args and reflections is not None:
        _given_mtz = given.get("mtz")
        if _given_mtz and (pathlib.Path(str(_given_mtz)).resolve()
                           != pathlib.Path(str(reflections)).resolve()):
            raise DecisionRefused(
                f"the decision supplies mtz={_given_mtz}, and the run's "
                f"reflection file is {reflections}. The file an operation "
                f"refines against is the run's, for the same reason `sf` "
                f"is: the cycle is judged on an R-free recalculated "
                f"against the run's reflections, so a second file with "
                f"its own free set would be judged on a free set the "
                f"refinement had seen. Remove `mtz` from the decision. "
                f"Nothing was applied.")
        kwargs["mtz"] = str(reflections)
        supplied_by_driver.append("mtz (the observations: the run's own "
                                  "reflection file)")
        # The observation goes with `mtz` as well. The run's reflection
        # file reaches an operation under one of two argument names,
        # `sf` or `mtz`, and the caller's choice between amplitudes and
        # intensities travels with both, so a whole-model refinement
        # driven by the loop can read a file that states both.
        if observation and "observation" not in kwargs and (
                "observation" in sig_args or "observation" in live
                or accepts_any_name):
            kwargs["observation"] = observation
            supplied_by_driver.append("observation")

    # The sub-operation must match what the decision named.
    # `geometry.angle` and `geometry.rotamer` are the same function with
    # different operation rows, and they assert different things: one
    # says a measured value should sit at its library ideal, the other
    # says the atoms belong somewhere else. A decision labelled as one
    # and carrying the other would be logged under a claim it does not
    # make.
    sub = call.get("sub_operation")
    if sub and "operations" in kwargs:
        rows = kwargs.get("operations") or []
        wrong = sorted({str(r.get("op")) for r in rows
                        if str(r.get("op")) != sub})
        if wrong:
            raise DecisionRefused(
                f"the decision names {resolved['operation_id']}, whose "
                f"sub-operation is {sub!r}, and its operation list also "
                f"carries {', '.join(wrong)}. Those assert different "
                f"things and the log would describe this cycle under the "
                f"wrong claim. Split them into separate decisions. "
                f"Nothing was applied.")

    missing = [k for k in (call.get("required") or []) if k not in kwargs]
    if missing:
        raise DecisionRefused(
            f"{resolved['operation_id']} requires {', '.join(missing)}, "
            f"which the decision did not supply and the driver does not "
            f"own. `catalogue.operation({resolved['operation_id']!r})` "
            f"names every argument. Nothing was applied.")

    # The driver's own additions are checked against the same signature.
    # The name check above reads the decision's arguments only, and the
    # driver adds `model`, the destination, `maps`, `sf` and the run's
    # other inputs after it. A name the callable does not take is
    # refused here, before anything runs, rather than raising a
    # TypeError inside the call and being recorded as the operation
    # failing.
    if checked:
        driver_unknown = sorted(k for k in kwargs
                                if k not in given and k not in live)
        if driver_unknown:
            raise DecisionRefused(
                f"the driver supplies {', '.join(driver_unknown)} to "
                f"every operation and {resolved['operation_id']} does "
                f"not accept "
                f"{'it' if len(driver_unknown) == 1 else 'them'}: its "
                f"signature names "
                f"{', '.join(sorted(live)) or 'nothing'}. Passing "
                f"{'it' if len(driver_unknown) == 1 else 'them'} would "
                f"raise inside the operation and be recorded as the "
                f"operation failing, so this operation cannot be driven "
                f"as it stands. "
                f"`catalogue.operation({resolved['operation_id']!r})` "
                f"names every argument it takes. Nothing was applied.")
    return {"kwargs": kwargs, "supplied_by_driver": supplied_by_driver,
            "validation_report_withheld": (
                ("the model has changed since the report scored it, so the "
                 "report was given with the model it scored and the "
                 "operation used its rows only for residues unchanged "
                 "since; for everything else it used its own measurements")
                if report_carried else
                "the model has changed since the report scored it, so the "
                "operation was not given it and used its own measurements"
                if report_withheld else None),
            "validation_report_carried_with_its_model": (
                str(report_bound_to) if report_carried else None),
            "supplied_by_caller": sorted(
                k for k in given if k not in _built_by_driver),
            # What the driver built an argument from, row by row, and
            # the declination where every row was declined before the
            # writer was called. None for every other operation.
            "operations_built": operations_built,
            "declined_at_proposal": declined_at_proposal,
            # Which file `sf` carries, where the driver supplied it.
            # None where the operation takes no `sf` or the caller
            # declared `geometry_only`.
            "sf_chosen": sf_chosen,
            # The coverage of the unknown-argument check, so a reader
            # can tell an argument list that was checked from one that
            # could not be. False means the operation accepts any
            # keyword name, or its signature could not be read.
            "unknown_arguments_checked": checked}


# --------------------------------------------------------- measurement

def measurement(brief: dict, model: str, *, secondary: bool = True) -> dict:
    """The quantities this cycle is judged on, pulled out of a state brief.

    Read by the paths the state brief itself declares, in
    `state.JUDGING_QUANTITIES`, rather than by paths written here. The
    two cannot then disagree about which quantities judge a decision,
    and adding one to the brief adds it here.

    A quantity the brief reports as not measured becomes an absent key,
    not a null and not a zero, with the brief's own reason recorded
    beside it. `judge` then reports it as a criterion that was not
    evaluated.

    Which absence stops a cycle depends on the quantity. The driver
    requires `cycle.PRIMARY_CRITERIA`, so an absent clashscore or
    rotamer percentage makes the cycle `NOT_JUDGED`. R-free is declared
    and not required, so its absence is reported and the cycle is still
    judged; a caller for whom it is mandatory passes it in `require`.
    See `cycle.CRITERIA['r_free_policy']`.

    The secondary counts are measured here because the state brief does
    not carry them: the local van der Waals pair count, the local
    rotamer evaluator's count, MolProbity's clash count and the
    Ramachandran outlier count. The first two name the pairs and the
    residues, which MolProbity's two scores do not.
    """
    values, absent = {}, {}
    for path in _state.JUDGING_QUANTITIES:
        key = path.rsplit(".", 1)[-1]
        node = _dig(brief, path)
        if node is None:
            absent[key] = (f"the state brief carries no node at {path}, "
                           f"so nothing was read for this criterion")
            continue
        if not isinstance(node, dict) or node.get("status") != _state.MEASURED:
            absent[key] = (f"{path}: "
                           f"{(node or {}).get('reason', 'NOT MEASURED')}")
            continue
        values[key] = node["value"]

    out = dict(values)
    out["model"] = str(model)
    out["criteria_version"] = _cycle.CRITERIA_VERSION
    # The MolProbity copy the brief's primary quantities came from, so
    # `cycle.judge` can refuse a before and an after made by different
    # copies. The secondary MolProbity counts below run the same copy.
    _copy = _dig(brief, "independent_quality.molprobity_copy")
    if isinstance(_copy, dict) and _copy:
        out["molprobity_copy"] = _copy
    else:
        _copy = None
    out["read_from"] = list(_state.JUDGING_QUANTITIES)
    out["not_measured"] = absent
    if secondary:
        # A secondary count that cannot be made is recorded as absent
        # and does not stop the cycle. The local rotamer evaluator
        # raises on a model carrying no rotameric residue, which is a
        # property of the model and not a fault in the toolchain, and
        # a cycle judged on the primary criteria does not depend on a
        # secondary one. The primary criteria are not caught here:
        # they come from the state brief, which reports its own
        # absences, and a cycle missing one is `NOT_JUDGED`.
        detail = {}
        for key, fn in (("clashing_pairs", _cycle.clashing_pairs),
                        ("rotamer_outliers", _cycle.rotamer_outliers),
                        ("molprobity_clashes", _cycle.molprobity_clashes),
                        ("ramachandran_outliers",
                         _cycle.ramachandran_outliers)):
            try:
                d = (fn(str(model), copy=_copy)
                     if _copy is not None and key != "clashing_pairs"
                     else fn(str(model)))
            except Exception as exc:                          # noqa: BLE001
                absent[key] = (
                    f"the local measure raised on this model, so this "
                    f"secondary criterion was not compared: "
                    f"{type(exc).__name__}: {str(exc)[:300]}")
                continue
            out[key] = d["n"]
            detail[key] = d
        out["secondary_detail"] = detail
        out["not_measured"] = absent
    else:
        out["secondary_not_measured_because"] = (
            "the caller asked for the primary criteria alone. The local "
            "pair and residue names are not in this record")
    return out


def _summary(brief: dict) -> dict:
    """The few lines of a state brief a log row carries inline."""
    def val(path):
        node = _dig(brief, path)
        if isinstance(node, dict) and node.get("status") == _state.MEASURED:
            return node["value"]
        return None
    return {
        "model_sha256_12": _dig(brief, "model.sha256_12"),
        "n_atoms": _dig(brief, "model.n_atoms"),
        "clashscore": val("independent_quality.clashscore"),
        "rotamer_outlier_percent":
            val("independent_quality.rotamer_outlier_percent"),
        "r_free_recalculated": val("global_fit.recalculated.r_free"),
        "r_work_recalculated": val("global_fit.recalculated.r_work"),
        "n_not_measured": brief.get("n_not_measured"),
        # The value, not the node, like every other entry here: None
        # where nothing was measured, an empty list where no segment
        # is excluded, and otherwise the segments that must not be
        # fitted.
        "do_not_fit": val("disordered_regions.do_not_fit"),
    }


def _maps_from(brief: dict) -> tuple:
    """The map coefficients the state brief just computed, or why not."""
    node = _dig(brief, "global_fit.recalculated.map_coefficients")
    if isinstance(node, dict) and node.get("status") == _state.MEASURED:
        return node["value"], None
    reason = ((node or {}).get("reason")
              if isinstance(node, dict) else
              "the state brief carries no recalculated map coefficients")
    return None, reason


# ---------------------------------------------------------- one cycle

def _which_set_the_model_reports(q: dict, model) -> dict:
    """The free-reflection count of the model's header set beside the two
    sets of the question `q`: `{"free_reflections", "equals", "says"}`.

    `equals` is 'status' or 'flag' where the count is exactly that set's
    size and not the other's, and None otherwise. It is information for the
    person who chooses. Nothing is chosen from it.
    """
    n = _refmac.free_reflections_the_model_reports(model) if model else None
    sizes = {"status": q.get("status_column_test_set"),
             "flag": q.get("flag_column_test_set")}
    same = [k for k, v in sizes.items() if n is not None and v == n]
    equals = same[0] if len(same) == 1 else None
    says = None
    if n is not None:
        says = (f"The model's header reports {n} free reflections, "
                + ({"status": "the size of the status column's set.",
                    "flag": "the size of the free-flag column's set."}[equals]
                   if equals else
                   "the size of both sets." if same else
                   "which is the size of neither set."))
    return {"free_reflections": n, "equals": equals, "says": says}


def free_set_for_the_run(reflections, free_set, model=None) -> dict:
    """The run record's `free_set` entry; `DriverError` where the run
    cannot start on its reflection file.

    Where `reflections` is a structure-factor mmCIF whose status column
    and free-flag column name different test sets
    (`refmac.free_set_question`), the run needs `free_set`. Without it,
    or with 'flag' where the free-flag column names no test set of its
    own, `DriverError` carries the reason, with both sets and their sizes,
    before anything is written. Elsewhere a choice has nothing to decide
    and the entry says so. Raises `ValueError` for a value other than
    None, 'status' or 'flag'.

    Where `model` is given, the number of free reflections its header
    reports is set beside the two sizes, in the reason and in the entry
    (`_which_set_the_model_reports`). It informs the choice and makes none.
    """
    choice = _refmac.resolve_free_set(free_set)
    entry = {"chosen": choice, "applied": False, "question": None}
    if not reflections:
        entry["why"] = "the run has no reflection file"
        return entry
    q = _refmac.free_set_question(str(reflections))
    if q is None:
        entry["why"] = ("no choice is needed: the reflection file is not a "
                        "structure-factor mmCIF whose status column and "
                        "free-flag column name different test sets")
        return entry
    entry["question"] = {k: q.get(k) for k in (
        "reflections_with_an_observation", "status_column_test_set",
        "flag_label", "flag_column_test_set", "flag_column_test_value",
        "flag_column_names_no_test_set_because")}
    reported = _which_set_the_model_reports(q, model)
    entry["question"]["model_header"] = reported
    if choice is None:
        raise DriverError(
            f"{q['message']} "
            + (f"{reported['says']} " if reported["says"] else "")
            + "The run stopped before anything was written.")
    if choice == "flag" and q.get("flag_column_test_set") is None:
        raise DriverError(
            f"free_set='flag' was chosen for {reflections}, and its "
            f"free-flag column does not name a test set on its own, "
            f"because {q.get('flag_column_names_no_test_set_because')}. "
            f"free_set='status' uses the {q['status_column_test_set']} "
            f"reflections `_refln.status` marks 'f'. The run stopped "
            f"before anything was written.")
    entry["applied"] = True
    entry["test_set"] = (q["status_column_test_set"] if choice == "status"
                         else q["flag_column_test_set"])
    entry["why"] = (
        "the status column and the free-flag column name different test "
        "sets, and the run reads the file with the "
        + ("status column's" if choice == "status"
           else "free-flag column's") + " test set, as chosen")
    return entry


def free_set_statement(entry) -> str | None:
    """The sentence a run's summary carries where a free-set choice was
    applied, read from the entry `free_set_for_the_run` returns; None
    where none was applied or no entry was given."""
    if not isinstance(entry, dict) or not entry.get("applied"):
        return None
    q = entry.get("question") or {}
    n = q.get("reflections_with_an_observation")
    if entry["chosen"] == "status":
        used = (f"the status column's test set, {entry.get('test_set')} of "
                f"{n} reflections with an observation")
        other = (f"the free-flag column's {q.get('flag_column_test_set')}"
                 if q.get("flag_column_test_set") is not None
                 else "the free-flag column, which names none of its own")
    else:
        used = (f"the free-flag column's test set, {entry.get('test_set')} "
                f"of {n} reflections with an observation")
        other = f"the status column's {q.get('status_column_test_set')}"
    return (f"the reflection file's status column and free-flag column "
            f"name different test sets; this run used {used} "
            f"(free_set='{entry['chosen']}'), not {other}")


def state_of(model: str, *, reflections=None, maps=None, report=None,
             work_dir=None, molprobity_timeout: int = 1800,
             observation: str | None = None,
             libin: str | None = None,
             keywords: list | None = None,
             report_bound_to: str | None = None) -> dict:
    """The state brief the driver records, with the maps recomputed.

    `maps` is passed only when there are no reflections to recompute
    from. With reflections the brief runs a zero-cycle refinement and
    uses the coefficients it writes, so the map belongs to the
    coordinates being measured and not to an earlier conformation.
    """
    return _state.state_brief(
        str(model), reflections=(str(reflections) if reflections else None),
        maps=(None if reflections else (str(maps) if maps else None)),
        report=(str(report) if report else None),
        work_dir=(str(work_dir) if work_dir else None),
        recalculate=bool(reflections),
        observation=observation,
        # One dictionary for the whole record: the recalculated fit and
        # the standard-geometry measurement both read it, so a
        # component only the depositor's dictionary defines is
        # measured against that dictionary in both.
        restraints=(str(libin) if libin else ""),
        keywords=keywords,
        report_bound_to=report_bound_to,
        molprobity_timeout=molprobity_timeout)



def pdb_input_refusal(*paths) -> str | None:
    """Why a PDB-format input to the loop cannot be converted, or None.

    Checked before the run's directory is made, so a run that could only
    fail at its first edit writes nothing. None where no path is PDB
    format, or where the converter (`depverdict.convert.available`) can run.
    """
    from .. import convert as _convert
    pdb = [str(p) for p in paths if p and _convert.is_pdb_format(str(p))]
    if not pdb:
        return None
    av = _convert.available()
    if av.get("usable"):
        return None
    return (f"{', '.join(pdb)} {'is' if len(pdb) == 1 else 'are'} PDB "
            f"format, and every edit the loop makes is a row edit to "
            f"mmCIF `_atom_site`, so the model is converted before the "
            f"first cycle. The converter cannot run here: "
            f"{av.get('why')} Convert the model to mmCIF first, or run "
            f"where CCP4 is installed. Nothing was written.")


def pdb_input_as_mmcif(model: str, dest) -> dict | None:
    """A PDB-format input as the mmCIF every writer edits.

    Every geometry, ligand and water write edits `_atom_site` rows, so a
    PDB-format model is converted once, before anything reads it, by the
    package's own converter (`depverdict.convert.to_mmcif`, which keeps the
    LINK records the depositor wrote), into `dest`. The end-to-end chain
    converts the same way before its loop, so a model it hands over is
    already mmCIF and passes through unchanged. Returns None for an input
    that is not PDB format, and otherwise `from`, `model` (the converted
    file), `program` and `note`. Raises `DriverError` where the converter
    cannot run, fails in any way, or writes no file.
    """
    from .. import convert as _convert
    if not _convert.is_pdb_format(str(model)):
        return None
    why = pdb_input_refusal(model)
    if why:
        raise DriverError(why)
    try:
        got = _convert.to_mmcif(str(model), out_dir=str(dest))
    except Exception as exc:                              # noqa: BLE001
        # Any failure, not only the converter's own refusal: the program
        # can time out, an installation can offer no POSIX setup script,
        # and a copy can fail. Each leaves no model the loop can edit.
        raise DriverError(
            f"{model} is PDB format and its conversion to mmCIF failed "
            f"({type(exc).__name__}), so no edit could be applied to it: "
            f"{exc}") from exc
    if not got.get("converted"):
        raise DriverError(
            f"{model} is PDB format and was not converted to mmCIF "
            f"({got.get('reason')}), so no edit could be applied to it")
    return {"from": str(model), "model": str(got["path"]),
            "program": got.get("program"), "note": got.get("note")}


def single_block_input(model: str, dest) -> dict | None:
    """A multi-block input as its coordinate block and its dictionary.

    A refinement program writes its restraint dictionary as further data
    blocks of the model's document. Every writer edits the `_atom_site`
    rows of a single-block document, so the run's input is reduced once:
    the coordinate block to `<stem>_coords.cif`, every other block to
    `<stem>_dictionary.cif`. Returns None for a single-block or non-mmCIF
    input. Raises where no block, or more than one, carries atoms, and
    where the reduced file does not carry every atom.
    """
    p = pathlib.Path(str(model))
    if p.suffix.lower() not in (".cif", ".mmcif"):
        return None
    doc = gemmi.cif.read(str(p))
    if len(doc) <= 1:
        return None
    coord = [i for i, b in enumerate(doc) if b.find_values("_atom_site.id")]
    if len(coord) != 1:
        raise DriverError(
            f"{p} holds {len(doc)} data blocks and {len(coord)} of them "
            f"carry atoms, so the model to edit cannot be identified")
    d = pathlib.Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    one, rest, names = gemmi.cif.Document(), gemmi.cif.Document(), []
    for i, b in enumerate(doc):
        if i == coord[0]:
            one.add_copied_block(b)
        else:
            rest.add_copied_block(b)
            names.append(b.name)
    m_out, d_out = d / f"{p.stem}_coords.cif", d / f"{p.stem}_dictionary.cif"
    one.write_file(str(m_out))
    rest.write_file(str(d_out))
    n_in = gemmi.read_structure(str(p))[0].count_atom_sites()
    n_out = gemmi.read_structure(str(m_out))[0].count_atom_sites()
    if n_in != n_out:
        raise DriverError(f"reducing {p} to its coordinate block changed the "
                          f"atom count from {n_in} to {n_out}")
    return {"from": str(p), "model": str(m_out), "dictionary": str(d_out),
            "blocks_set_aside": names, "atoms": n_out,
            "dictionary_used_as_libin": False}


def _has_method(block) -> bool:
    """Whether a block states `_exptl.method` with a value."""
    v = block.find_value("_exptl.method")
    return v is not None and gemmi.cif.as_string(v).strip() not in ("", "?", ".")


def _lost_exptl(model_out: pathlib.Path, model_in) -> tuple:
    """`(lost, why_not_compared)` for a single-block output: lost is True
    where the output states no `_exptl.method` and the model it was refined
    from does. The item decides, because the validation service refuses on
    the item. Where either side cannot be read the comparison is not made,
    lost is False and the reason is returned for the record."""
    try:
        out_has = _has_method(gemmi.cif.read(str(model_out)).sole_block())
        in_has = any(_has_method(b) for b in gemmi.cif.read(str(model_in)))
    except Exception as exc:                                  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"
    return (in_has and not out_has), None


#: The directory under a cycle's directory that holds the cycle's model,
#: named by iteration (`iterate(output_name=...)`), and nothing else.
CYCLE_MODEL_DIR = "cycle_model"


def _standard_geometry_not_gated(model) -> dict:
    """What the standard-geometry count does not gate in `model`
    (`validate.standard_geometry.not_gated`), never raising."""
    try:
        from ..validate import standard_geometry as _sg_mod
        return _sg_mod.not_gated(str(model))
    except Exception as exc:                                  # noqa: BLE001
        return {"counted": False,
                "why_not": f"{type(exc).__name__}: {str(exc)[:200]}"}


def one_block_model(model_out: str, model_in: str, out_dir) -> tuple:
    """`(path, note)`: a refinement program's model as one data block.

    A refinement program writes its restraint dictionary beside the
    coordinates, as further data blocks of the same mmCIF document, and
    drops the categories it does not use. The operations that follow a
    refinement edit `_atom_site` rows of a single-block document, so
    they cannot read that file, and the annotation a deposition needs
    is absent from it.

    Where `model_out` is a multi-block mmCIF, or a single-block mmCIF
    without the `_exptl` category the model it was refined from carries,
    it is merged onto that model by `depverdict.refine.carry`, which keeps
    every coordinate and writes one block. REFMAC writes a single block
    where there is no restraint dictionary to append, so the block count
    alone does not say whether the annotation survived. Where the merge is
    refused it raises `AnnotationNotCarried`, and the cycle fails: the
    coordinate block alone lacks `_exptl.method` and the rest of the
    annotation, and a validation request refuses it. Any other model is
    returned unchanged with no note.
    """
    p = pathlib.Path(str(model_out))
    if p.suffix.lower() not in (".cif", ".mmcif"):
        return str(model_out), None
    try:
        n_blocks = len(gemmi.cif.read(str(p)))
    except Exception:                                         # noqa: BLE001
        return str(model_out), None
    if n_blocks <= 1:
        lost, why_not = _lost_exptl(p, model_in)
        if why_not:
            return str(model_out), (f"the `_exptl.method` comparison with the "
                                    f"model it was refined from could not be "
                                    f"made ({why_not}); {p.name} is used as "
                                    f"written")
        if not lost:
            return str(model_out), None
    dest = pathlib.Path(out_dir) / "one_block"
    try:
        from ..refine import carry as _carry
        # The refined values are written into the rows of the model the
        # refinement started from, so label identifiers, formal charges
        # and the declared links stay as that model has them.
        rec = _carry.merge_values(str(p), str(model_in), str(dest),
                                  refined_is_an_intermediate=True)
        path, how = rec["output"], (
            f"its coordinates, occupancies and B factors were written "
            f"into the model it was refined from: {rec.get('atoms')} "
            f"atoms, {rec.get('links_carried_with_their_types')} declared "
            f"link(s) kept with their types")
    except Exception as exc:                                  # noqa: BLE001
        if n_blocks <= 1:
            # A single-block output was usable as written before the merge
            # existed, so a refused merge leaves it so, with the reason; a
            # validation request then states the missing `_exptl.method`.
            return str(model_out), (
                f"{p.name} lacks the `_exptl.method` of the model it was "
                f"refined from and the merge that would carry it was "
                f"refused ({type(exc).__name__}: {str(exc)[:200]}); the "
                f"output is used as written")
        raise AnnotationNotCarried(
            f"{p.name} could not be merged onto {pathlib.Path(model_in).name} "
            f"({type(exc).__name__}: {str(exc)[:300]}), so its "
            f"annotation would not be carried and the model is not "
            f"kept") from exc
    if len(gemmi.cif.read(str(path))) != 1:
        raise DriverError(
            f"{path} still carries more than one data block, so the "
            f"operations that follow cannot read it")
    what = (f"with {n_blocks} data blocks" if n_blocks > 1 else
            "as one block without the `_exptl` category of the model it "
            "was refined from")
    return str(path), (f"the operation wrote {p.name} {what}; " + how)


def iterate(model: str, decision: dict, out_dir: str, *,
            reflections=None, maps=None, report=None,
            state_before: dict | None = None,
            r_free_interval: float | None = None,
            secondary: bool = True,
            molprobity_timeout: int = 1800,
            iteration: int = 1, run_id: str = "",
        observation: str | None = None,
            libin: str | None = None,
            refinement_keywords: list | None = None,
            report_bound_to: str | None = None,
            state_input: dict | None = None,
            refinement_script: str | None = None,
            ions_admitted_for_removal=None,
            output_name: str | None = None,
            r_free_max_rise: float | None = None) -> dict:
    """One cycle: state, apply, recompute, state, judge, keep or roll back.

    Returns the log row. It does not raise on a failed operation: a
    failure is a result the loop records and stops on, and the returned
    row is that record. It raises `DecisionRefused` before anything is
    applied, when the decision itself cannot be executed, and
    `DriverError` when the output directory holds an input, when the
    state handed in describes a different model, or when the input
    changes while the operation runs.

    `ions_admitted_for_removal` is the phase gate's list of the ions,
    as `CHAIN/SEQID`, that the structural-ion protection admitted for
    this decision. The ligand-preservation check sets aside exactly the
    monatomic ions the decision names in `ions_to_remove` AND the gate
    admitted. With no list, as when the gate is off, no ion is set
    aside, so the loss of any ion rolls the cycle back.

    `output_name`, where given, is the file name (without its extension)
    the cycle's model is taken up under, in `CYCLE_MODEL_DIR` under
    `out_dir`. An operation names its output after its input, so without it
    each cycle's name carries every earlier one's and the path grows with
    the run. The directory holds that one file, because a directory holding
    a model is that model's input tree, and every measurement of the model
    writes beside it in `out_dir`.

    `r_free_max_rise` is the bar on R-free against the run's input the
    cycle is judged by (`cycle.resolve_r_free_max_rise`; `None` is the
    default). A value outside the allowed range raises `ValueError` before
    anything is applied. The row records the bar under `r_free_max_rise`.
    """
    _bar = _cycle.resolve_r_free_max_rise(r_free_max_rise)
    started = time.time()
    out = pathlib.Path(out_dir)
    model_in = str(model)
    _assert_new_directory(out, model_in, reflections, maps, report)
    out.mkdir(parents=True, exist_ok=True)
    sha_in = digest(model_in)

    resolved = resolve(decision["operation_id"])
    built = _build_kwargs(resolved, decision, model=model_in,
                          report_current=(
                              report_bound_to is None or
                              pathlib.Path(str(model_in)).resolve() ==
                              pathlib.Path(str(report_bound_to)).resolve()),
                          report_bound_to=(str(report_bound_to)
                                           if report_bound_to else None),
                          out_dir=str(out / "operation"),
                          maps=maps, reflections=reflections,
                          observation=observation,
                          state=state_before,
                          report=report, libin=libin,
                          script_keywords=refinement_keywords,
                          refinement_script=refinement_script)

    row: dict = {
        "iteration": iteration,
        # Which run this cycle belongs to. The decision log is appended
        # to and one directory may carry more than one run, so each row
        # names its run and the readable log can tell them apart.
        "run_id": run_id or "not stated by the caller of iterate()",
        "started": _now(),
        "criteria_version": _cycle.CRITERIA_VERSION,
        # The bar on R-free against the run's input this cycle is judged
        # by, on every row whether or not the judge was reached.
        "r_free_max_rise": _bar,
        # The test set the run's reflection file is read with where its
        # status column and free-flag column name different test sets:
        # the caller's choice in force (`refmac.free_set_choice`), None
        # where none was given.
        "free_set": _refmac.free_set_in_force(),
        "model_in": {"path": model_in, "sha256": sha_in},
        "maps_in": str(maps) if maps else None,
        "decision": {
            "operation_id": decision["operation_id"],
            "chosen_by": decision.get("chosen_by",
                                      "NOT STATED by the caller"),
            "because": decision.get("because",
                                    "NOT STATED by the caller"),
            "kwargs_given": {k: _jsonable(v)
                             for k, v in (decision.get("kwargs") or {}).items()},
            # What the deciding caller said is kept: the site, the rule
            # that fired, the measurements it fired on and what it
            # passed over. `chosen_by`, `because`, `branch` and
            # `override` default to a stated `NOT STATED by the caller`
            # rather than to null.
            "where": decision.get("where"),
            # The identity of the proposal, as the caller computed it.
            # A caller deciding what to run next compares against what
            # has already been run, so a key the caller supplied is
            # kept verbatim rather than rebuilt from this row's fields.
            "proposal_key": decision.get("proposal_key"),
            "branch": decision.get("branch", "NOT STATED by the caller"),
            "fired_on": _jsonable(decision.get("fired_on")),
            "route": decision.get("route"),
            "rank_within_route": _jsonable(
                decision.get("rank_within_route")),
            # What the caller passed over to get here. Without it a row
            # naming the second-ranked operation is indistinguishable
            # from a row naming the first.
            "skipped_above": _jsonable(decision.get("skipped_above")),
            # An override of a ranking, where the caller recorded one.
            # `policy.record_override` produces this: the caller's
            # choice beside the ranking it departed from, with
            # `departs_from_tree` computed rather than asserted. It is
            # not defaulted to null, because a null could not be told
            # from a writer that does not record overrides.
            "override": _jsonable(decision.get(
                "override", "NOT STATED by the caller")),
        },
        "operation": {
            "module": resolved["call"].get("module"),
            "function": resolved["call"].get("function"),
            "sub_operation": resolved["call"].get("sub_operation"),
            "asserts": resolved["record"].get("asserts"),
            "claim": resolved["record"].get("claim"),
            "cannot": resolved["record"].get("cannot"),
            "independently_tested":
                resolved["record"].get("independently_tested"),
            "arguments_supplied_by_driver": built["supplied_by_driver"],
            "validation_report_withheld":
                built.get("validation_report_withheld"),
            "validation_report_carried_with_its_model":
                built.get("validation_report_carried_with_its_model"),
            "arguments_supplied_by_caller": built["supplied_by_caller"],
            "sf_chosen": built.get("sf_chosen"),
            "operations_built_by_driver": _jsonable(
                built.get("operations_built")),
            "gates_the_caller_switched_off": _switched_off(
                decision.get("kwargs") or {}),
        },
    }

    # ---- 1. the state before
    if state_before is None:
        state_before = state_of(model_in, reflections=reflections, maps=maps,
                                observation=observation,
                                report=report, libin=libin,
                                keywords=refinement_keywords,
                                report_bound_to=report_bound_to,
                                work_dir=str(out / "state_before_refmac"),
                                molprobity_timeout=molprobity_timeout)
    else:
        # A reused state is valid only for the file it describes. The
        # previous cycle's after-state is reused to avoid measuring the
        # same file twice, which is sound only while the file has not
        # changed, so the digest is compared.
        prior = _dig(state_before, "model.sha256_12")
        if prior != sha_in[:12]:
            raise DriverError(
                f"the state handed in describes a model with digest "
                f"{prior}, and the model to operate on has {sha_in[:12]}. "
                f"A decision taken against one model and applied to "
                f"another is a decision about a file nobody looked at. "
                f"Nothing was applied.")
    (out / "state_before.json").write_text(
        json.dumps(state_before, indent=2) + "\n")
    # The judge's MolProbity copy goes to an operation that declares
    # `molprobity_copy`, so its own pre-write gate measures with it.
    _gate_copy = _judge_s_copy_for(resolved, state_before)
    if _gate_copy is not None:
        built["kwargs"][DRIVER_PASSES_THE_JUDGE_S_COPY] = _gate_copy
        row["operation"]["arguments_supplied_by_driver"] = sorted(
            set(row["operation"]["arguments_supplied_by_driver"])
            | {DRIVER_PASSES_THE_JUDGE_S_COPY})
    row["operation"]["molprobity_copy_for_its_own_gate"] = (
        _gate_copy.get("label") if _gate_copy is not None else
        _judge_s_copy_absent_because(resolved, state_before))
    # The cycle's judge follows this call, so a writer that declares
    # `judged` is told so and leaves its zone refinements to the judge.
    if _declares(resolved, DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED):
        built["kwargs"][DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED] = True
        row["operation"]["arguments_supplied_by_driver"] = sorted(
            set(row["operation"]["arguments_supplied_by_driver"])
            | {DRIVER_TELLS_THE_WRITER_IT_IS_JUDGED})
    before = measurement(state_before, model_in, secondary=secondary)
    row["state_before"] = {"path": str(out / "state_before.json"),
                           "summary": _summary(state_before)}

    # ---- 2. apply, into a new directory
    op_record_path = None
    try:
        if built.get("declined_at_proposal") is not None:
            # Every site was examined and none was proposed, so the
            # writer is not called with an empty list, which it would
            # report as having been given nothing to examine. The
            # writer's own exception for "everything was examined and
            # refused" is raised with the accounting as its record,
            # so the cycle is logged as a declination on the evidence
            # with each reason on disk.
            from ..geometry import fix as _fix_mod
            raise _fix_mod.AllDeclined(
                built["declined_at_proposal"]["message"],
                built["declined_at_proposal"]["record"])
        record = resolved["callable"](**built["kwargs"])
        raised = None
    except Exception as exc:                                   # noqa: BLE001
        # An exception in this package carries its record under one of
        # two names. `geometry.fix`, `fix.tls`, `refine.place_waters`
        # and `safety` attach `.record`; `refine.refmac`,
        # `refine.anchor` and `diagnose.omit_site` attach `.result`,
        # and those three raise after a model has been written. Both
        # names are read, so the row names the written model. The
        # outcome is the same either way: nothing is promoted and the
        # pointer does not advance.
        record = getattr(exc, "record", None)
        if record is None:
            record = getattr(exc, "result", None)
        raised = {"type": type(exc).__name__, "message": str(exc)[:2000],
                  "traceback": traceback.format_exc()[-2000:],
                  "scope": _refusal.scope_of(exc)}
    if isinstance(record, dict):
        op_record_path = str(out / "operation_record.json")
        pathlib.Path(op_record_path).write_text(
            json.dumps(_jsonable(record), indent=2) + "\n")
    row["operation"]["record"] = op_record_path
    # A density reading the operation reports and does not decide on is
    # carried onto the row, so the readable log shows what was measured.
    # A hand correction reports its refined omit reading; the map its
    # placement was chosen on is carried beside it under its own name.
    if isinstance(record, dict) \
            and isinstance(record.get("density_refined_omit"), dict) \
            and record["density_refined_omit"].get("decides") is False:
        row["density_reported"] = _jsonable(record["density_refined_omit"])
        if isinstance(record.get("density"), dict):
            row["placement_map_reading"] = _jsonable(record["density"])
    elif isinstance(record, dict) \
            and isinstance(record.get("density"), dict) \
            and record["density"].get("decides") is False:
        row["density_reported"] = _jsonable(record["density"])
    if isinstance(record, dict) \
            and isinstance(record.get("paired_baseline"), dict):
        row["paired_baseline"] = _jsonable(record["paired_baseline"])
    # A correction made by zone refinement reports the density at every
    # atom it moved and decides nothing on it. The readings are carried
    # per operation, with the target's geometry before and after and what
    # was recorded without deciding, so the readable log shows them.
    _zone_rows = ([r for r in (record.get("operations_applied") or [])
                   if isinstance(r, dict)
                   and r.get("correction_route") == _cycle.ZONE_ROUTE]
                  if isinstance(record, dict) else [])
    if _zone_rows:
        row["density_reported"] = {
            "decides": False,
            "per_operation": [_zone_density(r) for r in _zone_rows]}
        row["zone_corrections"] = [_zone_summary(r) for r in _zone_rows]
        row["operation"]["independently_tested_for_this_route"] = (
            (resolved["record"].get("independently_tested_by_route")
             or {}).get(_cycle.ZONE_ROUTE)
            or "not stated by the catalogue for this route")
    # Operations the writer could not run are carried whatever else the
    # call did, so a partial call does not hide them.
    if isinstance(record, dict) and record.get("operations_not_run"):
        row["operations_not_run"] = [
            {"where": f"{o.get('chain')}/{o.get('seqid')}"
                      f"{(o.get('icode') or '').strip()}",
             "op": o.get("op"), "atoms": o.get("atoms"),
             "why": o.get("could_not_run")}
            for o in record["operations_not_run"] if isinstance(o, dict)]
    # What the operation's refinement refined, as the program's own log
    # and the written model show it (`refmac.run(positions_only=True)`).
    if isinstance(record, dict) \
            and isinstance(record.get("refinement"), dict) \
            and isinstance(record["refinement"].get("positions_only"), dict):
        row["refined_parameters"] = _jsonable(
            record["refinement"]["positions_only"])

    model_out = None
    model_out_key = None
    if isinstance(record, dict):
        # Every key in `MODEL_OUTPUT_KEYS` is read, in order, because
        # operations name their written model differently.
        #
        # An output is not the input. Several operation records carry
        # the path they were given under `model`, which is in the key
        # list, so a value that resolves to the input is skipped. An
        # operation that refused its own write then reports no output
        # and the cycle can reach `REFUSED_BY_OPERATION`.
        def _is_the_input(v):
            try:
                return (pathlib.Path(str(v)).resolve()
                        == pathlib.Path(model_in).resolve())
            except (OSError, TypeError, ValueError):
                return False
        for _k in MODEL_OUTPUT_KEYS:
            _v = record.get(_k)
            if (_v and _is_a_path_value(_v)
                    and not _is_the_input(_v)):
                model_out, model_out_key = str(_v), _k
                break
        if model_out is None:
            # A record that names a coordinate file under some other
            # key is a write this driver cannot see. The record is
            # searched for any value that is a coordinate file on
            # disk inside this cycle's own directory, and finding one
            # is reported as `UnrecognisedOutputKey` rather than as a
            # cycle that wrote nothing.
            #
            # Only this cycle's directory is searched, because an
            # operation writes there and nowhere else. A record also
            # restates its inputs: the run's reflection file, which on
            # archive data is a `-sf.cif`, its restraint dictionary, a
            # model to compare with. Each is a file outside the cycle's
            # directory that the operation read and did not write.
            try:
                _cycle_dir = out.resolve()
            except OSError:
                _cycle_dir = out
            for _k, _v in record.items():
                if not isinstance(_v, str) or not _v:
                    continue
                if not _v.lower().endswith(_COORD_SUFFIXES):
                    continue
                # The input, under whatever key, is not an unrecognised
                # output either.
                if _is_the_input(_v):
                    continue
                try:
                    if not pathlib.Path(_v).resolve().is_relative_to(
                            _cycle_dir):
                        continue
                except (OSError, ValueError):
                    continue
                try:
                    if pathlib.Path(_v).is_file():
                        raised = raised or {
                            "scope": _refusal.UNDECLARED,
                            "type": "UnrecognisedOutputKey",
                            "message": (
                                f"the operation's record names the "
                                f"coordinate file {_v} under the key "
                                f"{_k!r}, which this driver does not read. "
                                f"Known keys: "
                                f"{', '.join(MODEL_OUTPUT_KEYS)}. The model "
                                f"was NOT taken up, and this cycle is not "
                                f"convergence. Add the key here or have the "
                                f"operation use a known one.")}
                        break
                except OSError:
                    continue
    if model_out and not pathlib.Path(model_out).is_file():
        # A record naming a file that is not there is not a write. It
        # is reported in the row as `MissingOutput` rather than falling
        # through to the "wrote nothing" branch, which would report it
        # as an operation whose acceptance conditions declined
        # everything.
        raised = raised or {
            "scope": _refusal.UNDECLARED,
            "type": "MissingOutput",
            "message": (f"the operation's record names {model_out} as its "
                        f"output and no such file exists, so nothing was "
                        f"written and nothing is concluded")}
        model_out = None
    if model_out and raised is None:
        # One block, before anything reads it. The judge, the next
        # cycle and the final model all take this path.
        try:
            _one, _note = one_block_model(model_out, model_in, out)
        except Exception as exc:                              # noqa: BLE001
            raised = {"type": type(exc).__name__, "message": str(exc),
                      "scope": _refusal.scope_of(exc)}
            model_out = None
        else:
            if _note:
                row["model_out_as_the_operation_wrote_it"] = model_out
                row["model_out_note"] = _note
                model_out = _one
    if model_out and raised is None and output_name:
        # NAMED BY ITERATION. The model is taken up under a name that does
        # not grow from cycle to cycle; the operation's own file is left
        # where it wrote it and named in the row.
        _named = (out / CYCLE_MODEL_DIR
                  / (str(output_name) + pathlib.Path(model_out).suffix))
        if pathlib.Path(model_out).resolve() != _named.resolve():
            _named.parent.mkdir(exist_ok=True)
            shutil.copy2(model_out, _named)
            row.setdefault("model_out_as_the_operation_wrote_it", model_out)
            row["model_out_named_by_iteration"] = str(_named)
            model_out = str(_named)
    # Set after the missing-output and one-block checks, either of
    # which can set `raised`, so a row whose outcome is
    # OPERATION_FAILED says what failed.
    row["operation"]["raised"] = raised
    row["model_out"] = model_out
    row["model_out_key"] = model_out_key

    # The input must be byte identical whatever happened. Asserted on
    # every cycle, not only on a rollback, because an operation that
    # edited its input in place would make every before-and-after
    # comparison in this record a comparison with itself.
    sha_in_after = digest(model_in)
    row["input_unchanged"] = {
        "sha256_before": sha_in, "sha256_after": sha_in_after,
        "unchanged": sha_in_after == sha_in}
    if sha_in_after != sha_in:
        raise DriverError(
            f"{model_in} changed while the operation ran. Every "
            f"before-and-after number in this run is now a comparison of "
            f"a file with a later version of itself. Stopping.")

    if raised is not None:
        # A decline on evidence is not a failure, and it is told apart
        # by the type the operation raised rather than by its message.
        # `fix.apply` raises `AllDeclined` when every site it was given
        # was refused by the data and `NothingProposed` when it was
        # given none. Both are the evidence gate working as designed,
        # so the cycle's outcome is `DECLINED_ON_EVIDENCE`, and a run
        # that continues past it lists that outcome.
        _rt = (raised or {}).get("type") if isinstance(raised, dict) \
            else type(raised).__name__
        if _rt in DECLINED_TYPES:
            if isinstance(raised, dict):
                raised.pop("scope", None)
                raised["scope_not_applied_because"] = (
                    "a decline on evidence, told apart by its type")
            _said = ((raised or {}).get("message")
                     if isinstance(raised, dict) else str(raised)) or ""
            # What was declined before the writer saw it, counted in the
            # Same sentence. the writer's message counts only the sites
            # it was given, so where the driver built that list the
            # outliers it declined first would be missing from the one
            # line a reader of the log sees.
            _ob = built.get("operations_built") or {}
            _built_note = (
                f" Before the writer was called the driver examined "
                f"{_ob.get('n_examined')} local outlier(s) against the "
                f"density, proposed {_ob.get('n_proposed')} and declined "
                f"{_ob.get('n_declined')}; each reason is in this row's "
                f"operations_built_by_driver."
                if _ob.get("n_examined") else "")
            row.update(_finish(
                row, started, DECLINED_ON_EVIDENCE,
                "every site the operation was given was refused by the "
                "evidence, which is the gate working and not a fault. "
                "What the operation said: " + str(_said)[:400]
                + _built_note))
            return row
        # THE SCOPE DECIDES WHAT HAPPENS NEXT (`depverdict.refusal`).
        _scope = (raised.get("scope") if isinstance(raised, dict)
                  else None)
        if not _refusal.valid(_scope):
            _scope = _refusal.UNDECLARED
        if isinstance(raised, dict):
            raised["scope"] = _scope
            raised["scope_means"] = _refusal.MEANS[_scope]
        _said = " ".join(str((raised or {}).get("message")
                             if isinstance(raised, dict) else raised)
                         .split())[:400]
        _oid = decision["operation_id"]
        if _scope == _refusal.SITE:
            row.update(_finish(
                row, started, DECLINED_AT_SITE,
                "the operation refused at this site, for a property of "
                "the site, which says nothing about any other site; "
                "nothing was written. What the operation said: " + _said))
            return row
        if _scope == _refusal.ROUTE:
            row["closes_operations"] = [_oid]
            row.update(_finish(
                row, started, ROUTE_CLOSED,
                f"the operation refused for a reason that holds anywhere "
                f"in this model, so {_oid} is closed for the rest of the "
                f"run; nothing was written. What the operation said: "
                + _said))
            return row
        if _scope == _refusal.RUN_EVIDENCE:
            # What this closes is decided by `run`, which knows whether the
            # maps were already refreshed once: the first refusal closes
            # nothing, so the operation may run again on refreshed maps.
            row["run_evidence_refused"] = True
            row.update(_finish(
                row, started, ROUTE_CLOSED,
                "the operation refused the run's map or reflections as "
                "evidence; nothing was written. What the operation said: "
                + _said))
            return row
        if _scope == _refusal.UNDECLARED:
            row["closes_operations"] = [_oid]
        row.update(_finish(row, started, OPERATION_FAILED,
                           "the operation raised, so nothing was written "
                           "and nothing is concluded from this cycle"
                           + (" (scope ENVIRONMENT: the run stops)"
                              if _scope == _refusal.ENVIRONMENT else
                              " (no scope declared: the operation is "
                              "closed, the run continues, and this cycle "
                              "is listed as a failure)")))
        return row
    if model_out is None:
        rec = record or {}
        declined = len(rec.get("operations_declined") or
                       rec.get("declined") or [])
        applied = len(rec.get("operations_applied") or [])
        row["moved"] = {"comparable": True, "atoms_moved": 0,
                        "residues": [],
                        "measured_by": "no model was written"}
        row["no_write"] = {
            "operations_applied": applied,
            "operations_declined": declined,
            "operation_state": rec.get("state"),
            "operations_own_gate": _jsonable(rec.get("molprobity")),
        }
        # Two different states. Nothing qualifying is a statement
        # about the structure. An operation that applied something in
        # memory and then refused to write it is a statement about the
        # model it just built, made by the operation's own pre-write
        # gate, and is reported as `REFUSED_BY_OPERATION` rather than
        # as convergence.
        if applied:
            gate = (rec.get("molprobity") or {}).get("why") or rec.get("state")
            row.update(_finish(
                row, started, REFUSED_BY_OPERATION,
                f"the operation applied {applied} change(s) in memory and "
                f"then REFUSED ITS OWN WRITE, so no model reached the "
                f"driver's judge: {gate}. This is the operation's gate, "
                f"not this one. Nothing qualifying and a refused write "
                f"are different states"))
            return row
        # The operation's own reason, where its record states one. An
        # operation that ran its whole procedure and kept nothing
        # knows why: every refit failed its density test, or neither
        # arm of a refinement passed its gate. The driver's sentence
        # says only that nothing was written, so the operation's
        # reason is quoted after it, up to `OPERATION_REASON_MAX`
        # characters, and kept whole in `no_write.operation_said`.
        said = rec.get("why")
        said = (" What the operation said: " + " ".join(str(said).split())
                [:OPERATION_REASON_MAX]
                if isinstance(said, str) and said.strip() else "")
        row["no_write"]["operation_said"] = (
            rec.get("why") if isinstance(rec.get("why"), str) else None)
        row.update(_finish(
            row, started, NO_WRITE,
            f"the operation completed and wrote no model. "
            f"{declined} proposal(s) were declined by the operation's own "
            f"acceptance conditions, which is those conditions working. "
            f"There is nothing to judge." + said))
        return row

    # ---- 3. what moved, measured from the files
    row["moved"] = moved(model_in, model_out)

    # A write that changed nothing is not a cycle. An operation that
    # writes a copy identical in content to its input has applied
    # nothing, and the outcome is `NO_WRITE` with a `no_change` block.
    #
    # Decided from the two files, never from the operation's record,
    # for the reason `moved` gives. Decided before the after-state is
    # computed, which also saves a refinement and a MolProbity run on
    # a model nothing touched.
    #
    # Not decided on the judging quantities. Those are the quantities
    # an operation does not optimise, so a targeted correction can
    # leave all of them where they were and still be a real change.
    _unchanged = _content_unchanged(model_in, model_out, row["moved"])
    if _unchanged["unchanged"]:
        row["no_change"] = _unchanged
        row.update(_finish(
            row, started, NO_WRITE,
            f"the operation wrote {pathlib.Path(model_out).name} and it "
            f"is IDENTICAL IN CONTENT to its input: "
            f"{_unchanged['atoms_compared']} atom(s) compared, none "
            f"added, none removed, none moved, and no occupancy or B "
            f"factor differs. Nothing was applied, so there is nothing "
            f"to judge and the copy is not taken up"))
        return row

    # THE LIGANDS SURVIVE EVERY WRITE. An operation outside the ligand's
    # own routes must leave every ligand present, with its atoms, names,
    # code and occupancy, and in place (`inventory.MUST_NOT_HAPPEN`). A
    # write that does not is rolled back here, before anything is
    # measured on it.
    #
    # The one exemption is an ion the decision names for removal in
    # `ions_to_remove` and the phase gate's structural-ion protection
    # admitted: that deletion is the intended change. Those ions are
    # set aside from both inventories, and every other ligand, ion
    # included, is compared as before.
    #
    # A route in `LIGAND_ROUTES_HOLDING_THE_REST` rebuilds the component
    # its decision names. Its write is checked here too, with only that
    # component's position set aside.
    _route = decision.get("route") or ""
    _rebuilt = set()
    if _route in LIGAND_ROUTES_HOLDING_THE_REST:
        _kw = decision.get("kwargs") or {}
        try:
            _rebuilt = {(str(_kw["chain"]), int(_kw["seqid"]))}
        except (KeyError, TypeError, ValueError):
            _rebuilt = set()
    if _route not in _phases.LIGAND_ROUTES \
            or _route in LIGAND_ROUTES_HOLDING_THE_REST:
        import gemmi as _gm
        from ..ligand import inventory as _inv
        _admitted = {str(x) for x in (ions_admitted_for_removal or ())}
        try:
            _named = _phases.ion_pairs(
                (decision.get("kwargs") or {}).get("ions_to_remove"))
        except ValueError:
            _named = []
        _exempt = [p for p in _named if f"{p[0]}/{p[1]}" in _admitted]
        _before_all = _inv.inventory(_gm.read_structure(str(model_in)))
        _after_all = _inv.inventory(_gm.read_structure(str(model_out)))
        _before, _aside = _phases.set_aside_named_ions(_before_all, _exempt)
        _after, _still = _phases.set_aside_named_ions(_after_all, _exempt)
        # A crystallization additive the deletion removed as decided is
        # that deletion's intended change, judged at its vacated site
        # below (`additives_set_aside`); every other ligand is compared.
        _before, _add_aside = additives_set_aside(_before, decision, record)
        _ions_record = {
            "named_in_ions_to_remove": [f"{c}/{n}" for c, n in _named],
            "admitted_by_the_structural_ion_protection": sorted(_admitted),
            "removed_as_decided": sorted(
                f"{i.chain}/{i.seqid}" for i in _aside
                if (i.chain, i.seqid) not in
                {(j.chain, j.seqid) for j in _still}),
            "named_and_still_present": sorted(
                f"{i.chain}/{i.seqid}" for i in _still),
        } if _named else None
        try:
            _pres = _preserved_except_positions(
                _before, _after, _rebuilt,
                what=f"the write by {decision.get('operation_id')}")
            row["ligands_preserved"] = {
                "preserved": True,
                "moved_beyond_tolerance": _pres.get(
                    "moved_beyond_tolerance") or []}
            if _route in LIGAND_ROUTES_HOLDING_THE_REST:
                row["ligands_preserved"]["position_set_aside_for"] = sorted(
                    f"{c}/{n}" for c, n in _rebuilt)
                row["ligands_preserved"]["relocation_set_aside"] = (
                    _pres.get("relocated_set_aside") or [])
            if _ions_record is not None:
                row["ligands_preserved"]["ions"] = _ions_record
            if _add_aside:
                row["ligands_preserved"]["additives_removed_as_decided"] = \
                    sorted(i.key for i in _add_aside)
        except _inv.LigandLost as exc:
            row["ligands_preserved"] = {"preserved": False, "why": str(exc)}
            if _ions_record is not None:
                row["ligands_preserved"]["ions"] = _ions_record
            row.update(_finish(
                row, started, ROLLED_BACK,
                f"the write did not preserve the ligands, so it is not "
                f"kept: {exc}"))
            return row

    # ZERO-OCCUPANCY ATOMS ARE HELD FIXED. An atom the cycle's input
    # carries at occupancy zero is one the depositor declared unobserved,
    # reported to them as a readiness item. A write that moves one, gives
    # it an occupancy or removes it is not kept.
    _zo = zero_occupancy_held(model_in, model_out)
    row["zero_occupancy_held"] = _zo
    if not _zo["held"]:
        row.update(_finish(
            row, started, ROLLED_BACK,
            "the write changed an atom the input carries at occupancy "
            "zero, which is held fixed for the depositor to decide on: "
            + _zo["why"]))
        return row

    # ---- 4. the state after, with the map recomputed from the new
    # coordinates
    state_after = state_of(model_out, reflections=reflections, maps=maps,
                           observation=observation,
                           report=report, libin=libin,
                           keywords=refinement_keywords,
                           report_bound_to=report_bound_to,
                           work_dir=str(out / "state_after_refmac"),
                           molprobity_timeout=molprobity_timeout)
    (out / "state_after.json").write_text(
        json.dumps(state_after, indent=2) + "\n")
    after = measurement(state_after, model_out, secondary=secondary)
    row["state_after"] = {"path": str(out / "state_after.json"),
                          "summary": _summary(state_after)}
    new_maps, maps_reason = _maps_from(state_after)
    row["maps_out"] = {
        "path": new_maps,
        "recomputed_from_the_new_coordinates": new_maps is not None,
        "not_recomputed_because": maps_reason,
        "why_this_matters": (
            "an Fc computed from the previous conformation carries that "
            "conformation, so a search scored on 2mFo-DFc against a "
            "pre-move map is partly chasing its own starting model"),
    }
    row["judging"] = {"before": _jsonable(before), "after": _jsonable(after)}

    # A WATER IS KEPT REMOVED ONLY WHERE ITS SITE IS EMPTY. A deletion
    # asserts that nothing belongs at the site, and the map this cycle just
    # recomputed from the model without the waters is the measurement that
    # bears on it. Where any vacated site is occupied, or could not be
    # assessed, the cycle is not kept; the waters concerned are kept by
    # every later proposal (`policy.residues_held_at_their_site`). A
    # removed crystallization additive is judged the same way.
    _removed_w = (((record.get("removed_waters") or [])
                   + (record.get("removed_additives") or []))
                  if isinstance(record, dict) else [])
    if _removed_w:
        # Only a map recomputed from the model without them can show the
        # sites empty. Without reflections the state carries the caller's
        # map, computed with them modelled, where mFo-DFc at the site
        # reports misfit, so no site is assessed on it. Nor on a map
        # computed without a refinement, which is what the state falls back
        # to where the zero-cycle refinement refused the model: R-free is
        # then unmeasured, so nothing else would guard the deletion.
        _mc_after = _dig(state_after or {},
                         "global_fit.recalculated.map_coefficients") or {}
        _omit_ok = bool(reflections) and _mc_after.get("route") != \
            "computed_without_refinement"
        _vac = vacated_water_sites(_removed_w, model_out,
                                   new_maps if _omit_ok else None)
        row["vacated_sites"] = _jsonable(_vac)
        if _vac["kept"]:
            row.update(_finish(
                row, started, ROLLED_BACK,
                f"the deletion is not kept: of "
                f"{removed_solvent_named(record)} removed, the site of {len(_vac['occupied'])} is occupied "
                f"and {len(_vac['not_assessed'])} could not be assessed in "
                f"the map recomputed without them "
                f"({', '.join(_vac['kept'][:8])}"
                + (" ..." if len(_vac["kept"]) > 8 else "")
                + "). They are kept by every later proposal"))
            return row

    # ---- 5. judge, on quantities the operation did not optimise
    # THE R-FREE BAR, from this free set. Where the run was given no
    # interval, the two models are compared on resampled free reflections,
    # both on the same indices (`refine.paired.free_set_interval`), and a
    # rise counts only past half the width of the 95 per cent interval.
    _rfi, _rfi_from = r_free_interval, "given by the caller"
    if _rfi is None:
        _rfi, _rfi_from = pair_interval(state_before, state_after)
    row["r_free_interval"] = {"value": _rfi, "source": _rfi_from}
    # AGAINST THE INPUT (decision 9): the same paired interval, between the
    # run's input and this cycle's result.
    _against = None
    if state_input is not None:
        _against = {"before": (_dig(state_input,
                                    "global_fit.recalculated.r_free") or {}
                               ).get("value"),
                    "after": (_dig(state_after or {},
                                   "global_fit.recalculated.r_free") or {}
                              ).get("value"),
                    "interval": None}
        try:
            _m0, _ = _maps_from(state_input)
            _ma2, _ = _maps_from(state_after or {})
            if _m0 and _ma2 and None not in (_against["before"],
                                             _against["after"]):
                from ..refine import paired as _paired
                _iv0 = _paired.free_set_interval(
                    _m0, _ma2, _against["before"], _against["after"])
                _against["by_definition"] = _iv0.get("by_definition")
                _against["free_flag"] = _iv0.get("free_flag")
                if _iv0.get("interval"):
                    _against["interval"] = round(
                        _iv0["ci95_width"] / 2.0, 5)
                    _against["ci95"] = _iv0["ci95"]
                else:
                    _against["why_no_interval"] = _iv0.get(
                        "undecided_because")
                    # The fallback, only where a definition was compared
                    # with the printed R-free and none reproduced it.
                    if fallback_applies(_iv0):
                        _fb = r_free_fallback_source(
                            _against["why_no_interval"],
                            _against["by_definition"])
                        _against["interval"] = _fb["bar"]
                        _against["interval_is_fallback"] = True
                        _against["interval_source"] = _fb
            elif None not in (_against["before"], _against["after"]):
                _against["why_no_interval"] = (
                    "the run's input or this cycle's model carries no map "
                    "coefficients")
        except Exception as exc:                              # noqa: BLE001
            # Not a fallback: the exception is recorded and the cycle is
            # NOT JUDGED below.
            _against["interval"] = None
            _against.pop("interval_is_fallback", None)
            _against["interval_source"] = interval_exception_source(exc)
            _against["why_no_interval"] = (
                _against["interval_source"]["not_judged_because"])
    # THE SAME FILE FORM AND THE SAME DISPLACEMENT PROTOCOL ON BOTH SIDES.
    # A model whose mmCIF anisotropic rows the refinement program refuses
    # is measured through a PDB-format copy (`state.recalculated_fit`,
    # `read_from`), and a TLS model is measured through a restart or as
    # its atom records stand (`displacement_protocol`). An input and a
    # result measured either way differently are not compared.
    if _against is not None:
        _forms = [measurement_form(b) for b in (state_input, state_after)]
        if _forms[0] != _forms[1]:
            _against["not_comparable"] = (
                f"the run's input was measured as the {_forms[0]} and this "
                f"cycle's result as the {_forms[1]}, so their R-free values "
                f"are not compared")
    row["r_free_against_input"] = _against
    # A CORRECTION TOWARD THE DECLARED COMPONENT is kept on the model's
    # agreement with that component, measured here on the file the cycle
    # wrote at the sites the operation's record names under
    # `corrects_toward`. The operation names the sites; whether they now
    # agree is measured, not taken from its record.
    _composition = None
    if _cycle.judged_as_declared_composition(
            resolved["record"].get("claim")):
        from ..refine import composition as _composition_mod
        _sites = (record.get("corrects_toward")
                  if isinstance(record, dict) else None)
        try:
            _composition = _composition_mod.agreement(model_out, _sites)
            _composition["before"] = _composition_mod.agreement(
                model_in, _sites).get("agrees")
        except Exception as exc:                              # noqa: BLE001
            _composition = {"agrees": None, "why": (
                f"the agreement could not be measured: "
                f"{type(exc).__name__}: {exc}")}
        if isinstance(record, dict) and isinstance(
                record.get("density_refined_omit"), dict):
            _composition["density"] = _jsonable(
                record["density_refined_omit"])
        elif isinstance(record, dict) and record.get("density") is not None:
            _composition["density"] = _jsonable(record.get("density"))
        row["declared_composition"] = _jsonable(_composition)
        # THE PAIRED TWIN (criteria version 10): the operation's paired
        # baseline, the cycle's input through the identical local
        # refinement without the correction, measured here by the judge's
        # own instruments on the file it wrote.
        _twin = paired_twin(
            record, model_in, out, state_before=state_before,
            state_after=state_after, before=before, after=after,
            secondary=secondary, reflections=reflections, maps=maps,
            observation=observation, report=report, libin=libin,
            keywords=refinement_keywords, report_bound_to=report_bound_to,
            molprobity_timeout=molprobity_timeout,
            r_free_interval=r_free_interval)
        row["paired_twin"] = _jsonable(_twin)
    else:
        _twin = None
    # THE CONTACTS AT A ZONE REFINEMENT'S MOVED ATOMS, symmetry mates
    # included, counted on this cycle's input and on its result.
    # The geometry the zone corrections recorded, read from the record.
    _zone_contacts = _zone_geometry = None
    if _cycle.zone_corrections_applied(record):
        _zone_contacts = _cycle.zone_contacts(model_in, model_out)
        row["zone_contacts"] = _jsonable(_zone_contacts)
        _zone_geometry = _cycle.zone_geometry(record)
        row["zone_geometry"] = _jsonable(_zone_geometry)
    # THE STANDARD-GEOMETRY COUNT (criteria version 13): every refinement
    # is counted on its input and its result by the local instrument, and
    # the criterion is required, so a count that could not be made leaves
    # the cycle NOT JUDGED rather than passing it.
    _is_refinement = (_composition is None and _cycle.judged_as_a_refinement(
        decision.get("operation_id"), resolved["record"].get("claim")))
    _sg_count = None
    _require = tuple(REQUIRE)
    if _is_refinement:
        from ..validate import standard_geometry as _sg_mod
        _sg_dir = out / "standard_geometry"
        _sg_count = _sg_mod.compare(standard_geometry_of(model_in, _sg_dir),
                                    standard_geometry_of(model_out, _sg_dir))
        row["standard_geometry_count"] = _jsonable(_sg_count)
        _require = _require + (_cycle.STANDARD_GEOMETRY_KEY,)
    verdict = _cycle.judge(
        before, after, r_free_interval=_rfi, require=_require,
        zone_contacts=_zone_contacts, zone_geometry=_zone_geometry,
        standard_geometry_count=_sg_count,
        refinement=_is_refinement,
        standard_geometry=_cycle.judged_as_standard_geometry(
            resolved["record"].get("claim")),
        against_input=_against,
        declared_composition=_composition,
        r_free_max_rise=_bar,
        **({"paired_twin": _twin} if _composition is not None else {}))
    row["verdict"] = verdict
    # Whether the bar on R-free against the run's input was applied to this
    # cycle (criteria version 14), carried on the row so that a kept cycle
    # judged without it can be counted from the log.
    row["r_free_against_input_bar"] = verdict.get("r_free_against_input_bar")
    # A bar that is the fallback is named among the reasons, because the
    # judge's sentences call every bar what the free set resolves.
    _fallbacks = [w for w, s in (
        ("this cycle's pair", _rfi_from),
        ("the run's input against this cycle's model",
         (_against or {}).get("interval_source")),
        ("the paired twin against the corrected model",
         (_twin or {}).get("interval_against_corrected_source")),
        ("the cycle's input against the paired twin",
         (_twin or {}).get("interval_against_input_source")))
        if _is_fallback(s)]
    if _fallbacks:
        row["r_free_bar_fallback"] = {
            "pairs": _fallbacks, "bar": r_free_fallback_bar(),
            "declared_as": R_FREE_FALLBACK_DECLARED_AS}
        verdict["reasons"].append(
            "R-free bar for %s: the FALLBACK of %.4f, the package's "
            "declared R-free tolerance (%s), because no calculated-"
            "amplitude definition reproduced the R-free the program "
            "printed for that pair; it is a fixed bar and not what the "
            "free set resolves"
            % ("; ".join(_fallbacks), r_free_fallback_bar(),
               R_FREE_FALLBACK_DECLARED_AS))
    # An exception inside an interval computation is not a fallback and is
    # not a bar: the cycle is NOT JUDGED, with the exception named, so that
    # an instrument failure is never decided on.
    _raised = [(w, _interval_exception(s)) for w, s in (
        ("this cycle's pair", _rfi_from),
        ("the run's input against this cycle's model",
         (_against or {}).get("interval_source")),
        ("the paired twin against the corrected model",
         (_twin or {}).get("interval_against_corrected_source")),
        ("the cycle's input against the paired twin",
         (_twin or {}).get("interval_against_input_source")))
        if _interval_exception(s)]
    if _raised:
        row["r_free_interval_exceptions"] = [
            {"pair": w, "exception": e} for w, e in _raised]
        _why_raised = (
            "the paired R-free interval raised for "
            + "; ".join(f"{w} ({e})" for w, e in _raised)
            + ". An exception inside the interval computation leaves the "
              "cycle NOT JUDGED; it is not given the fallback bar")
        verdict["not_judged"] = True
        verdict["accepted"] = False
        verdict["why_not_judged"] = _why_raised
        verdict["reasons"].append(_why_raised)
    if verdict.get("declared_composition"):
        row["at_the_bar"] = list(
            verdict["declared_composition"].get("at_the_bar") or [])
        row["local_contacts"] = ((verdict["declared_composition"]
                                  .get("paired_twin") or {})
                                 .get("local_contacts"))
    row["judged_on"] = {
        "primary": list(REQUIRE),
        "measured_by": ("MolProbity, which chose no target for this "
                        "operation: density and the validation report "
                        "choose what is attempted. On this project's "
                        "two structures it reproduces the wwPDB "
                        "archive's verdict to 0.11 and 0.00 of a "
                        "clashscore unit"),
        # Whether the operation already applied this test itself, read
        # from the operation's own record rather than asserted. Some
        # coordinate-writing operations, `real_space.apply_fits` among
        # them, refuse their own write on these two quantities. For
        # those the comparison below is a second reading of a test
        # already applied to the same pair of files.
        "operations_own_gate": _jsonable(
            (record or {}).get("molprobity")
            if isinstance(record, dict) else None),
        "optimised_by_the_operation": list(_state.OPTIMISED_QUANTITIES),
    }

    # ---- 6. accept or roll back
    if verdict.get("not_judged") and _is_refinement and not _raised and \
            set(verdict.get("required_but_not_compared") or []) == {
                _cycle.STANDARD_GEOMETRY_KEY}:
        # A refinement whose standard-geometry count could not be made is
        # not kept, and the same count would fail for every refinement of
        # this model, so the operation is closed and the run continues.
        row["closes_operations"] = [decision["operation_id"]]
        row["not_judged_closes_route"] = True
        outcome, why = NOT_JUDGED, (
            "the standard-geometry count was not made, so this "
            "refinement was not judged and not kept, and "
            f"{decision['operation_id']} is closed for the rest of the "
            "run: " + str((_sg_count or {}).get("why_not")))
    elif verdict.get("not_judged"):
        outcome, why = NOT_JUDGED, (
            "the primary criteria were not compared, so nothing was "
            "established about this cycle and the model was not kept: "
            + (verdict.get("why_not_judged") or ""))
    elif verdict["accepted"] and verdict.get("declared_composition"):
        outcome, why = ACCEPTED, _composition_why(verdict, True)
    elif verdict["accepted"]:
        # An accepted cycle is not divided by whether a judging
        # quantity moved. The judging quantities are the ones an
        # operation does not optimise, so none of them moving is the
        # normal signature of a targeted correction. A write that
        # changed nothing is detected from the two files at step 3.
        outcome, why = ACCEPTED, (
            "no criterion the operation does not optimise got worse. "
            "This is not a statement that the model improved")
    elif verdict.get("declared_composition"):
        outcome, why = ROLLED_BACK, _composition_why(verdict, False)
    else:
        outcome, why = ROLLED_BACK, (
            "a criterion the operation does not optimise got worse: "
            + "; ".join(failed_reasons(verdict)))
    if (row.get("r_free_bar_fallback") and outcome in (ACCEPTED, ROLLED_BACK)
            and "FALLBACK" not in why):
        _fbr = row["r_free_bar_fallback"]
        why = (why + ". The R-free bar for "
               + "; ".join(_fbr.get("pairs") or [])
               + " was the FALLBACK of %.4f (%s), the package's declared "
                 "R-free tolerance, because no calculated-amplitude "
                 "definition reproduced the R-free the program printed for "
                 "that pair: a fixed bar, not what the free set resolves"
               % (float(_fbr.get("bar")), _fbr.get("declared_as")))
    row.update(_finish(row, started, outcome, why))
    return row


def _zone_density(r: dict) -> dict:
    """One zone correction's density reading, for `density_reported`."""
    d = r.get("density") or {}
    return {"where": f"{r.get('chain')}/{r.get('seqid')}"
                     f"{(r.get('icode') or '').strip()}",
            "op": r.get("op"), "atoms": r.get("atoms"),
            "n_atoms_sampled": d.get("n_atoms_sampled"),
            "largest_fall_sigma": d.get("largest_fall_sigma"),
            "largest_fall_at": d.get("largest_fall_at"),
            "residues_the_restraint_rule_would_have_refused":
                d.get("residues_the_restraint_rule_would_have_refused"),
            "per_residue": [
                {"residue": p.get("residue"),
                 "outcome_under_the_restraint_rule":
                     p.get("outcome_under_the_restraint_rule")}
                for p in d.get("per_residue") or []]}


def _zone_summary(r: dict) -> dict:
    """One zone correction's target geometry and what it recorded."""
    unit = "length" if r.get("op") == "bond" else "angle"
    c = r.get("collateral") or {}
    return {"where": f"{r.get('chain')}/{r.get('seqid')}"
                     f"{(r.get('icode') or '').strip()}",
            "op": r.get("op"), "atoms": r.get("atoms"),
            "before": r.get(f"{unit}_before"), "after": r.get(f"{unit}_after"),
            "z_before": r.get("z_before"), "z_after": r.get("z_after"),
            "reaches_target_z": r.get("reaches_target_z"),
            "z_after_against_report": r.get("z_after_against_report"),
            "clears_the_report_threshold":
                r.get("clears_the_report_threshold"),
            "residues_refined": r.get("residues_refined"),
            "largest_shift_A": r.get("largest_shift_A"),
            "largest_shift_at": r.get("largest_shift_at"),
            "restraints_pushed_past_collateral_z": len(
                c.get("restraints_of_the_zone_pushed_past_collateral_z")
                or []),
            "peptide_link_restraints_pushed_past_collateral_z": len(
                c.get("peptide_link_restraints_pushed_past_collateral_z")
                or []),
            "contacts_worsened": len(r.get("contacts_worsened") or []),
            "recorded_not_deciding": r.get("recorded_not_deciding"),
            "for_the_cycle_judge": r.get("for_the_cycle_judge")}


def _name_of(key: str) -> str:
    for m in _cycle.MEASURES:
        if m["key"] == key:
            return m["name"]
    return key


def _reason_owner(reason: str):
    """The criterion a judge's reason is about: the one whose printed name
    the reason opens with, followed by a space or a colon. Where several
    names open it ("R-free" and "R-free against the run's input"), the
    longest is the owner. None where no name opens it."""
    best = None
    for m in _cycle.MEASURES:
        n = m["name"]
        if (reason.startswith(n + " ") or reason.startswith(n + ":")) \
                and (best is None or len(n) > len(best[1])):
            best = (m["key"], n)
    return best[0] if best else None


def failed_reasons(verdict: dict) -> list:
    """The printed reason of a rolled-back cycle: one entry for EVERY
    criterion that failed, so a cycle that failed several is not reported
    as failing only one.

    Each reason of the judge's whose owner (`_reason_owner`) is a failed
    criterion is taken, in the judge's order. A failed criterion that owns
    no reason is named by its key, after them. A reason owned by a
    criterion that did not fail is not taken, so the sentence of a
    criterion that passed, such as R-free against the run's input, is not
    printed among the failing ones. Every reason a failed criterion owns
    is taken, including the parts of it that passed: R-free's comparison
    with the run's input on the pair's interval is part of the R-free
    criterion and is printed with it."""
    failed = list(verdict.get("failed_criteria") or [])
    owners = [(r, _reason_owner(str(r))) for r in verdict.get("reasons") or []]
    taken = [r for r, k in owners if k in failed]
    owned = {k for _r, k in owners if k in failed}
    return taken + [k for k in failed if k not in owned]


#: Where the package's declared tolerance on an R-free movement is read
#: from, named in every record that uses it as the fallback bar.
R_FREE_FALLBACK_DECLARED_AS = (
    "depverdict.endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']")


def r_free_fallback_bar() -> float:
    """The R-free bar for a pair whose paired interval cannot be computed.

    It is the package's declared tolerance on an R-free movement,
    `endtoend.ARCHIVE_TOLERANCE["DCC_Rfree"]`, read from there rather
    than restated. It is a fixed bar and not a measurement of what the
    free set resolves, so every record that uses it says so
    (`r_free_fallback_source`).
    """
    from .. import endtoend as _e2e
    return float(_e2e.ARCHIVE_TOLERANCE["DCC_Rfree"])


def r_free_fallback_source(no_interval_because, by_definition=None) -> dict:
    """The label carried beside a fallback bar: what it is, where it is
    declared, why no interval was computed, and the definitions tried."""
    return {
        "from": "the fallback",
        "fallback": True,
        "bar": r_free_fallback_bar(),
        "declared_as": R_FREE_FALLBACK_DECLARED_AS,
        "bar_is": (
            "the FALLBACK bar: no calculated-amplitude definition "
            "reproduced the R-free the program printed for this pair, so "
            "a rise is judged against the package's declared R-free "
            "tolerance, a fixed bar and not a measurement of what this "
            "free set resolves"),
        "no_interval_because": no_interval_because,
        "by_definition": by_definition}


def fallback_applies(iv) -> bool:
    """Whether a pair with no interval is the case the fallback bar is for:
    at least one calculated-amplitude definition was compared with the
    R-free the program printed, over free reflections the two models
    share, and none reproduced it. A pair with no map coefficients, or
    whose every definition could not be read or compared, is not that
    case and gets no bar."""
    if not isinstance(iv, dict) or iv.get("interval"):
        return False
    compared = [v for v in (iv.get("by_definition") or {}).values()
                if isinstance(v, dict) and v.get("n_shared_free")]
    return bool(compared) and not any(
        v.get("reproduces_the_printed_value") for v in compared)


def interval_exception_source(exc) -> dict:
    """The source recorded for a pair whose interval computation raised.
    It carries no bar and is not the fallback; the cycle is NOT JUDGED."""
    what = f"{type(exc).__name__}: {str(exc)[:600]}"
    return {"from": "an exception inside the interval computation",
            "exception": what,
            "not_judged_because": (
                f"the paired R-free interval could not be computed: {what}. "
                f"An exception inside the interval computation leaves the "
                f"cycle NOT JUDGED; it is not given the fallback bar")}


def _interval_exception(source):
    """The exception an interval's recorded source names, or None."""
    return source.get("exception") if isinstance(source, dict) else None


def _is_fallback(source) -> bool:
    """Whether an interval's recorded source is the fallback. A source is
    a dict, or the string a caller-given interval is recorded under."""
    return isinstance(source, dict) and source.get("fallback") is True


def pair_interval(state_a: dict | None, state_b: dict | None) -> tuple:
    """`(value, source)`: the R-free bar for one pair of states.

    The two models are compared on resampled free reflections, both on the
    same indices (`refine.paired.free_set_interval`), and the bar is half
    the width of the 95 per cent interval of the difference. `source`
    carries the definitions tried under `by_definition`.

    Where both states carry a recalculated R-free and map coefficients,
    and a calculated-amplitude definition was compared with the printed
    R-free and none reproduced it (`fallback_applies`), the bar is
    `r_free_fallback_bar()` and `source` is labelled as the fallback
    (`r_free_fallback_source`). Where the computation raises, `value` is
    None and `source` names the exception (`interval_exception_source`):
    the caller leaves the cycle NOT JUDGED. Where either R-free is absent,
    the maps are absent or no definition could be compared, there is no
    bar: `value` is None and `source` says why.
    """
    _rb = (_dig(state_a or {},
                "global_fit.recalculated.r_free") or {}).get("value")
    _ra = (_dig(state_b or {},
                "global_fit.recalculated.r_free") or {}).get("value")
    if _rb is None or _ra is None:
        return None, {"none": "R-free was not recalculated for both "
                              "states, so there is nothing to compare"}
    try:
        _mb, _ = _maps_from(state_a or {})
        _ma, _ = _maps_from(state_b or {})
        if not (_mb and _ma):
            return None, {"none": (
                "both states did not carry map coefficients, so no "
                "definition was compared and no bar applies")}
        from ..refine import paired as _paired
        _iv = _paired.free_set_interval(_mb, _ma, _rb, _ra)
    except Exception as exc:                                  # noqa: BLE001
        return None, interval_exception_source(exc)
    if _iv.get("interval"):
        return round(_iv["ci95_width"] / 2.0, 5), {
            "from": "this cycle's free set",
            "ci95": _iv["ci95"],
            "n_free_reflections": _iv["n_free_reflections"],
            "definition_used": _iv["definition_used"],
            "free_flag": _iv.get("free_flag"),
            "by_definition": _iv.get("by_definition")}
    if fallback_applies(_iv):
        _src = r_free_fallback_source(_iv.get("undecided_because"),
                                      _iv.get("by_definition"))
        return _src["bar"], _src
    return None, {"none": _iv.get("undecided_because"),
                  "by_definition": _iv.get("by_definition"),
                  "free_flag": _iv.get("free_flag")}


#: What the paired twin is, printed beside its figures.
PAIRED_TWIN_MEANS = (
    "the cycle's input through the identical coordinates-only local "
    "refinement without the correction (the operation's paired baseline, "
    "run with the same hold, cycles and dictionary by the operation's "
    "construction, its keyword file compared with the correction's under "
    "`same_keywords`), its written model "
    "reduced to one block as the correction's is, and measured by this "
    "judge's own instruments: the zero-cycle R-free recalculation and "
    "MolProbity's clashscore with the judge's copy. Under criteria version "
    "10 the correction is judged against it, and it against the cycle's "
    "input")


def _contact_key(p) -> tuple:
    return tuple(sorted((str(p[0]), str(p[1]))))


def _contacts(m: dict | None):
    """MolProbity's own contact list as `cycle.molprobity_clashes`
    recorded it on a measurement, or None where it carries none."""
    d = ((m or {}).get("secondary_detail") or {}).get("molprobity_clashes")
    if not isinstance(d, dict) or not isinstance(d.get("pairs"), list):
        return None
    return d


def contact_difference(before: dict | None, twin: dict | None,
                       after: dict | None) -> dict:
    """The contacts in MolProbity's own list on the corrected model
    (`after`) and not on the paired twin, and those gone, with the same
    against the cycle's input (`before`).

    ON NOTHING: where a list was not recorded on one of the models (the
    secondary counts were not measured, or MolProbity's output carried rows
    its reader could not parse), `listed` is False with the reason, which is
    not "none added".
    """
    lists = {"input": _contacts(before), "twin": _contacts(twin),
             "corrected": _contacts(after)}
    missing = [k for k, v in lists.items() if v is None]
    unparsed = {k: v.get("rows_unparsed") for k, v in lists.items()
                if v is not None and v.get("rows_unparsed")}
    if missing or unparsed:
        return {"listed": False, "why_not": (
            ("MolProbity's contact list was not recorded on the "
             + ", ".join(missing) + " model(s)" if missing else "")
            + ("; " if missing and unparsed else "")
            + ("rows of MolProbity's output could not be parsed on "
               + ", ".join(f"{k} ({n})" for k, n in unparsed.items())
               if unparsed else "")
            + ", so the contacts added are NOT LISTED, which is not none "
              "added")}
    by = {k: {_contact_key(p): p for p in v["pairs"]}
          for k, v in lists.items()}

    def _rows(keys, side):
        return [{"atoms": list(k), "overlap_A": by[side][k][2]}
                for k in sorted(keys)]
    added_t = set(by["corrected"]) - set(by["twin"])
    gone_t = set(by["twin"]) - set(by["corrected"])
    added_i = set(by["corrected"]) - set(by["input"])
    return {
        "listed": True,
        "measured_by": "MolProbity's own contact list (molprobity."
                       "clashscore), hydrogens placed, the judge's copy",
        "n": {k: len(v) for k, v in by.items()},
        "added_against_twin": _rows(added_t, "corrected"),
        "gone_against_twin": _rows(gone_t, "twin"),
        "net_against_twin": len(by["corrected"]) - len(by["twin"]),
        "added_against_input": _rows(added_i, "corrected"),
        "net_against_input": len(by["corrected"]) - len(by["input"])}


def paired_twin(record, model_in: str, out, *, state_before: dict,
                state_after: dict, before: dict, after: dict,
                secondary: bool = True,
                r_free_interval: float | None = None,
                libin: str | None = None,
                report_bound_to: str | None = None,
                **state_kw) -> dict:
    """The paired twin of a correction toward the declared component,
    measured by the judge's own instruments (`PAIRED_TWIN_MEANS`).

    The operation's record names its paired baseline under
    `paired_baseline` (`refine.local.paired_baseline`). Its written model
    is reduced to one block as the correction's is (`one_block_model`),
    then measured by `state_of` and `measurement` exactly as the corrected
    model is, and the R-free interval is computed for the two pairs the
    rule compares (`pair_interval`): the twin with the corrected model,
    and the cycle's input with the twin; where the caller gave the run a
    fixed `r_free_interval`, that is the bar for both pairs, as it is for
    the cycle's own. `contacts` is `contact_difference`.

    ON NOTHING: a record with no paired baseline, a baseline that did not
    run or wrote no model, and a measurement that raised are returned with
    `measured: False` and the reason; `cycle.judge` then leaves the cycle
    NOT JUDGED.
    """
    out = pathlib.Path(out) / "paired_twin"
    pb = (record or {}).get("paired_baseline") \
        if isinstance(record, dict) else None
    rec = {"what_this_is": PAIRED_TWIN_MEANS, "ran": False,
           "measured": False,
           # The atoms the correction moved, as its record names them, for
           # the judge's local contact check (`cycle.local_contacts`).
           "moved_atoms": ((record or {}).get("moved_atoms")
                           if isinstance(record, dict) else None)}
    if not isinstance(pb, dict):
        rec["why_not"] = ("the operation's record carries no paired "
                          "baseline")
        return rec
    rec["ran"] = bool(pb.get("ran"))
    rec["same_keywords"] = pb.get("same_keywords")
    if not pb.get("ran"):
        rec["why_not"] = str(pb.get("why_not") or "no reason was recorded")
        return rec
    xyz = pb.get("xyzout")
    if not xyz or not pathlib.Path(str(xyz)).is_file():
        rec["why_not"] = (f"the paired baseline names {xyz!r} as its model "
                          f"and no such file exists")
        return rec
    rec["model_as_the_operation_wrote_it"] = str(xyz)
    try:
        out.mkdir(parents=True, exist_ok=True)
        one, note = one_block_model(str(xyz), model_in, out)
        rec["model"] = str(one)
        if note:
            rec["model_note"] = note
        st = state_of(one, work_dir=str(out / "state_refmac"),
                      libin=libin, report_bound_to=report_bound_to,
                      **state_kw)
        (out / "state.json").write_text(json.dumps(st, indent=2) + "\n")
        m = measurement(st, one, secondary=secondary)
    except Exception as exc:                                  # noqa: BLE001
        rec["why_not"] = (f"the paired twin could not be measured: "
                          f"{type(exc).__name__}: {str(exc)[:600]}")
        return rec
    rec["measured"] = True
    rec["state"] = {"path": str(out / "state.json"), "summary": _summary(st)}
    rec["measurement"] = m
    if r_free_interval is not None:
        for k in ("interval_against_corrected", "interval_against_input"):
            rec[k], rec[k + "_source"] = r_free_interval, "given by the caller"
    else:
        rec["interval_against_corrected"], \
            rec["interval_against_corrected_source"] = pair_interval(
                st, state_after)
        rec["interval_against_input"], \
            rec["interval_against_input_source"] = pair_interval(
                state_before, st)
    rec["contacts"] = contact_difference(before, m, after)
    return rec


def _preserved_except_positions(before: list, after: list, rebuilt: set,
                                what: str) -> dict:
    """`inventory.assert_preserved`, with the relocation of the instances
    `rebuilt` names (as `(chain, seqid)`) set aside.

    Every other category is held for those instances as for any other:
    present, the same atoms by name and element, the same code and
    occupancy. Every other instance is held in place too. With nothing
    named this is `assert_preserved` itself."""
    from ..ligand import inventory as _inv
    if not rebuilt:
        return _inv.assert_preserved(before, after, what=what)
    keys = {i.key for i in before
            if (str(i.chain), int(i.seqid)) in rebuilt}
    d = dict(_inv.diff(before, after))
    d["relocated_set_aside"] = [x for x in d.get("relocated") or []
                                if x.get("ligand") in keys]
    d["relocated"] = [x for x in d.get("relocated") or []
                      if x.get("ligand") not in keys]
    d["changed"] = [k for k in _inv.MUST_NOT_HAPPEN if d.get(k)]
    d["preserved"] = not d["changed"]
    if d["preserved"]:
        return d
    raise _inv.LigandLost(
        f"{what} did not preserve the ligands. {_inv.summarise_diff(d)}. "
        f"Categories: {', '.join(d['changed'])}.")


def _composition_why(verdict: dict, accepted: bool) -> str:
    """The reason a cycle judged as a correction toward the declared
    component was kept or rolled back, in the terms of that rule."""
    comp = verdict.get("declared_composition") or {}
    bar = comp.get("clashscore_bar")
    at_bar = list(comp.get("at_the_bar") or [])
    at_bar_text = (
        f"AT_THE_BAR: {', '.join(at_bar)} decided within "
        f"{_cycle.AT_THE_BAR_CLASHSCORE} of a clashscore bar or "
        f"{_cycle.AT_THE_BAR_R_FREE} of an R-free bar, or at exactly "
        f"{_cycle.LOCAL_CONTACT_BAR} more contacts at the moved atoms, so "
        f"the decision may not repeat on identical input. "
        if at_bar else "")
    lbar = _cycle.LOCAL_CONTACT_BAR
    # The bar on R-free against the run's input the judge applied.
    _rbar = (verdict.get("r_free_against_input_bar") or {}).get("bar")
    if _rbar is None:
        _rbar = _cycle.R_FREE_AGAINST_INPUT_MAX_RISE
    if accepted:
        worse = sorted((verdict.get("advisory") or {}))
        return (
            "the corrected model agrees with its declared component; "
            "against its paired twin R-free is not worse beyond the pair's "
            f"interval, the clashscore is not higher by more than {bar} and "
            f"the clash contacts at the atoms the correction moved number "
            f"at most {lbar} more; "
            "and the twin against the cycle's input meets the same two "
            "bars, which is the rule for a correction toward the declared "
            "component (criteria version "
            f"{verdict.get('criteria_version')}). "
            + at_bar_text
            + (f"Reported and not deciding, {len(worse)} other "
               f"criterion(s) got worse from the cycle's input to the "
               f"corrected model: {', '.join(worse)}. "
               if worse else "No other criterion got worse. ")
            + "This is not a statement that the model improved")
    named = {"declared_composition": "agreement with the declared "
                                     "component",
             "clashscore_against_twin": f"the corrected model's clashscore "
                                        f"higher than its paired twin's by "
                                        f"more than {bar}",
             "r_free_against_twin": "the corrected model's R-free worse "
                                    "than its paired twin's beyond the "
                                    "pair's interval",
             "twin_clashscore_against_input": f"the paired twin's "
                                              f"clashscore higher than the "
                                              f"cycle's input's by more "
                                              f"than {bar}",
             "twin_r_free_against_input": "the paired twin's R-free worse "
                                          "than the cycle's input's beyond "
                                          "the pair's interval",
             "local_contacts_against_twin": f"the clash contacts at the "
                                            f"atoms the correction moved, "
                                            f"in MolProbity's own list, "
                                            f"more than {lbar} more on the "
                                            f"corrected model than on its "
                                            f"paired twin",
             _cycle.R_FREE_AGAINST_INPUT_KEY: (
                 f"R-free against the run's input risen by more than "
                 f"{_rbar:.4f}, which "
                 f"decides for every operation")}
    failed = list(verdict.get("failed_criteria") or [])
    return ("the rule for a correction toward the declared component was "
            "not met: " + "; ".join(named.get(k, k) for k in failed)
            + ". " + at_bar_text
            + "; ".join(str(r) for r in verdict.get("reasons") or []))


def _finish(row: dict, started: float, outcome: str, why: str) -> dict:
    """The fields every row ends with, whichever branch produced it."""
    assert outcome in OUTCOMES, f"{outcome} is not a declared outcome"
    kept = outcome == ACCEPTED
    return {
        "outcome": outcome,
        "why": why,
        "kept": kept,
        "rolled_back": outcome in (ROLLED_BACK, NOT_JUDGED),
        "current_model_after_this_cycle": (
            row.get("model_out") if kept else row["model_in"]["path"]),
        "finished": _now(),
        "seconds": round(time.time() - started, 1),
    }


def _jsonable(v):
    """Anything that will not serialise becomes its repr, named as such."""
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, set):
        return sorted(_jsonable(x) for x in v)
    return {"not_serialisable": type(v).__name__, "repr": repr(v)[:400]}


# -------------------------------------------------------------- the loop

def ligand_route(decision: dict, model: str) -> dict:
    """Whether a decision works a ligand, and how that was decided.

    A decision is on a ligand route where its route is one of
    `phases.LIGAND_ROUTES`, or where the residue it names is a ligand in
    `model`. The second is how the ligand phase takes up the
    non-negotiable and discretionary routes it shares with the protein
    phases. The model is asked, as the phase gate asks it, so the answer
    does not depend on which branch produced the decision. A decision
    naming no residue on a route outside `LIGAND_ROUTES` is not a ligand
    route.
    """
    route = (decision or {}).get("route")
    where = (decision or {}).get("where")
    at = _phases.subject_at(model, where)
    if isinstance(route, str) and route in _phases.LIGAND_ROUTES:
        return {"ligand_route": True, "route": route, "where": where,
                "comp": at.get("comp"),
                "because": f"{route} is one of phases.LIGAND_ROUTES"}
    return {"ligand_route": at.get("subject") == "ligand",
            "route": route, "where": where, "comp": at.get("comp"),
            "because": at.get("how")}


def dictionary_chemistry(model: str, libin: str | None) -> dict:
    """`ligand.bond_order_consistency` on the run's input model, against
    the run's own restraint dictionary.

    The input model is read rather than a cycle's, because it carries the
    deposition's `_chem_comp.formula`. A model this loop writes through
    gemmi carries no `_chem_comp` category, and the comparison would then
    report that no formula is stated. The context is the one
    `run.build_context` builds for the deposition check, so the loop and
    the check read the same inputs in the same way.

    Never raises and never decides. A comparison that could not run is
    recorded with its reason. A difference is a WARNING, and nothing in
    the loop reads this record to accept, refuse or roll back a cycle.
    """
    from .. import run as _run_mod
    from ..checks import ligand as _ligand_checks
    rec = {
        "check": "ligand.bond_order_consistency",
        "what_this_is": (
            "whether the bond orders the run's restraint dictionary "
            "declares imply the hydrogen count the deposition's formula "
            "states, compared at equal formal charge. The ligand routes "
            "correct geometry toward that dictionary's targets, so a "
            "wrong bond order there is a wrong target for them"),
        "model_read": str(model),
        "restraint_dictionary": str(libin) if libin else None,
        "gates_the_cycle": False,
    }
    ctx = None
    try:
        ctx = _run_mod.build_context(
            str(model),
            restraint_dictionaries=([str(libin)] if libin else None))
        found = _ligand_checks.bond_order_consistency(ctx)
    except Exception as exc:                                  # noqa: BLE001
        rec["could_not_run"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["findings"] = []
        rec["severities"] = []
        return rec
    finally:
        if ctx is not None:
            _run_mod.release(ctx)
    rec["findings"] = [f.as_dict() for f in found]
    rec["severities"] = sorted({f.severity for f in found})
    return rec


def run(model: str, choose, out_dir: str, *,
        reflections=None, maps=None, report=None,
        max_cycles: int | None = None,
        r_free_interval: float | None = None,
        secondary: bool = True,
        molprobity_timeout: int = 1800,
        observation: str | None = None,
        phase_gate: bool = True,
        structural_ions: str | None = None,
        libin: str | None = None,
        refinement_script: str | None = None,
        compare_to: str | None = None,
        ligand_identity: dict | None = None,
        r_free_max_rise: float | None = None,
        free_set: str | None = None) -> dict:
    """Iterate until a registered stop condition fires.

    `choose(state, history) -> decision | None` is the caller's, and it
    is the only thing in this loop that decides anything. A decision is
    `{"operation_id": ..., "kwargs": {...}, "chosen_by": ...,
    "because": ...}`. Returning None stops the run, and that stop is
    recorded as the caller's statement rather than as a measurement.
    A chooser that declares `stops_with = "routes_exhausted"`, as
    `policy.chooser()` does, is the package's own policy: its None is
    the end of the pipeline and the run stops on `routes_exhausted`,
    with what the policy said and what the last route said beside it.

    What happens after an operation refuses is decided by the scope the
    refusal names (`depverdict.refusal`). A SITE refusal is a decline of
    that site (`DECLINED_AT_SITE`, listed in `sites_declined`) and the run
    continues. A ROUTE refusal closes that operation for the rest of the
    run (`ROUTE_CLOSED`, listed in `routes_closed`), and the package's own
    policy does not propose it again. A refusal of the run's evidence
    (RUN_EVIDENCE) refreshes the maps once; a second one closes every
    operation that reads the map. An ENVIRONMENT failure stops the run on
    `environment_failed`. A raise that names no scope closes that
    operation and the run continues, the cycle listed in
    `operations_failed` whatever the run then stopped on, so the run reads
    as completed with failures and never as a decline.

    The stop conditions are the keys of `cycle.CRITERIA["stop_when"]`.
    Every reason this function returns is one of them, which is
    asserted before the run record is written.

    `ligand_identity` maps `chain/seqid` to a CCD code the user states a
    component is. It is read by the run's hand question only, which
    compares such a component with the named code rather than with the
    code the model carries. Nothing in the loop recodes on it.

    `compare_to` names the model every cycle's R-free is compared with,
    the series input in a round after the first; without it the run's own
    input is that model. Where its R-free cannot be measured the run
    proceeds as a first round does on an input without one: the
    comparison is NOT COMPARED on every cycle's verdict, which is not a
    pass, and `r_free_not_measured` in the run record carries the reason,
    naming any component REFMAC stopped on for want of a restraint
    dictionary, which the questions for the depositor then put to them.

    `r_free_max_rise` is the most a kept cycle may raise the R-free of the
    run's input (or of `compare_to`), from 0 up to
    `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`; `None` applies the default,
    `cycle.R_FREE_AGAINST_INPUT_MAX_RISE`. A value outside that range
    raises `ValueError` before the run's directory is created. The bar is
    registered with the criteria, carried on every row of the decision
    log, recorded under `r_free_max_rise` in the run record, and stated in
    the readable log's summary where it differs from the default.

    `free_set` is the test set to use where `reflections` is a
    structure-factor mmCIF whose status column and free-flag column name
    different test sets: 'status' for the reflections `_refln.status`
    marks 'f', 'flag' for the test set the free-flag column names on its
    own. Such a file without a choice stops the run before its directory
    is created (`DriverError`, naming both sets and their sizes), and so
    does 'flag' where the free-flag column names no test set of its own.
    Every refinement and measurement of the run reads the file with the
    choice (`refmac.free_set_choice`); it is recorded under `free_set` in
    the run record, carried on every row of the decision log and stated
    in the readable log's summary. A file whose two columns agree, an MTZ
    and a run without reflections are read exactly as without it. A value
    other than None, 'status' or 'flag' raises `ValueError` before the
    run's directory is created.
    """
    _refmac.resolve_free_set(free_set)
    with _refmac.free_set_choice(free_set):
        return _run(model, choose, out_dir,
                    reflections=reflections, maps=maps, report=report,
                    max_cycles=max_cycles, r_free_interval=r_free_interval,
                    secondary=secondary, molprobity_timeout=molprobity_timeout,
                    observation=observation, phase_gate=phase_gate,
                    structural_ions=structural_ions, libin=libin,
                    refinement_script=refinement_script, compare_to=compare_to,
                    ligand_identity=ligand_identity,
                    r_free_max_rise=r_free_max_rise, free_set=free_set)


def _run(model: str, choose, out_dir: str, *,
        reflections=None, maps=None, report=None,
        max_cycles: int | None = None,
        r_free_interval: float | None = None,
        secondary: bool = True,
        molprobity_timeout: int = 1800,
        observation: str | None = None,
        phase_gate: bool = True,
        structural_ions: str | None = None,
        libin: str | None = None,
        refinement_script: str | None = None,
        compare_to: str | None = None,
        ligand_identity: dict | None = None,
        r_free_max_rise: float | None = None,
        free_set: str | None = None) -> dict:
    """The body of `run`, under the free-set choice it was given."""
    _bar_record = _cycle.r_free_max_rise_record(r_free_max_rise)
    _bar = _bar_record["value"]
    out = pathlib.Path(out_dir)
    _assert_new_directory(out, str(model), reflections, maps, report)
    # A PDB-format model the converter cannot read is refused here, before
    # the run's directory exists, rather than at the first edit.
    _unconvertible = pdb_input_refusal(model, compare_to)
    if _unconvertible:
        raise DriverError(_unconvertible)
    # The report is checked against the model the run starts from before
    # any of its rows can guide a decision, and before the run's directory
    # exists. A different residue name at any position refuses the run
    # (`report_identity`); a position the model does not carry does not.
    _report_identity = (report_identity(str(model), str(report))
                        if report else None)
    # A structure-factor mmCIF whose status column and free-flag column
    # name different test sets stops the run here, before its directory
    # exists, unless the caller chose one of them.
    _free_set_record = free_set_for_the_run(reflections, free_set, model)
    out.mkdir(parents=True, exist_ok=True)
    budget = _cycle.MAX_CYCLES if max_cycles is None else int(max_cycles)
    # Intensities are converted to amplitudes once, before anything reads
    # the reflections, by the French-Wilson procedure in CCP4's ctruncate
    # (`refine.french_wilson`). Every refinement and every state
    # measurement of the run then reads the converted file, and the run
    # record carries what was done, with what, and the checks the output
    # passed. A file that states amplitudes is used as given; a conversion
    # that fails leaves the file as given, and the refinement's refusal of
    # intensities stands with the reason recorded here.
    _reflections_converted = None
    if reflections:
        from ..refine import french_wilson as _fw
        _reflections_converted = _fw.for_the_run(
            str(reflections), str(out / _fw.DIRNAME),
            observation=observation)
        if _reflections_converted.get("written"):
            _reflections_converted["reflections_as_given"] = str(reflections)
            _reflections_converted["observation_as_given"] = observation
            reflections = _reflections_converted["written"]
            observation = "amplitude"
    #: Whether the chooser is the package's own policy, which declares
    #: the stop its silence means.
    _policy_end = getattr(choose, "stops_with", None) == ROUTES_EXHAUSTED
    _last_no_progress = None
    # A multi-block input is reduced once, before anything reads it, so
    # every writer edits a single-block document. Where the caller gave no
    # dictionary the input's own becomes the run's, so a link or a
    # component defined only there (a metal link, a novel ligand) stays
    # restrained. Where the caller gave one, theirs applies and the input's
    # is named as set aside.
    # A PDB-format input is converted once, before anything reads it,
    # because every writer edits `_atom_site` rows; so is a PDB-format
    # model to compare with, so both are measured as the same format.
    _input_converted = pdb_input_as_mmcif(str(model), out / "input_as_mmcif")
    if _input_converted:
        model = _input_converted["model"]
    if compare_to:
        _cmp_converted = pdb_input_as_mmcif(str(compare_to),
                                            out / "compare_to_as_mmcif")
        if _cmp_converted:
            compare_to = _cmp_converted["model"]
            if _input_converted is not None:
                _input_converted["compare_to"] = _cmp_converted
            else:
                _input_converted = {"compare_to": _cmp_converted}
    _input_reduced = single_block_input(str(model), out / "input_one_block")
    if _input_reduced:
        model = _input_reduced["model"]
        if not libin:
            libin = _input_reduced["dictionary"]
            _input_reduced["dictionary_used_as_libin"] = True
    # A restraint dictionary for every non-polymer component the
    # monomer library lacks and the run's dictionary does not define,
    # generated once from the CCD by AceDRG, cached in the run directory
    # and merged with the run's dictionary, so every refinement and every
    # state measurement below reads it through `libin`. A component AceDRG
    # cannot make one for, or whose dictionary is not usable, is recorded
    # with the reason and declines as it would have without this step. A
    # declared link to a component given a generated dictionary is
    # described by the link route from that dictionary.
    # Without reflections no route refines, and nothing is generated.
    _dictionaries_generated = None
    if reflections:
        from ..ligand import restraints as _restraints
        try:
            _dictionaries_generated = _restraints.generate_missing(
                str(model), str(out / _restraints.GENERATED_DIR),
                libin=libin)
        except Exception as exc:                              # noqa: BLE001
            # The step promises not to raise; if it does, the run goes on
            # as it would have without it, and says so.
            _dictionaries_generated = {
                "libin": libin, "generated": {},
                "could_not_run": {"*": (f"the step raised: "
                                        f"{type(exc).__name__}: {exc}"
                                        )[:600]}}
        if _dictionaries_generated.get("libin"):
            libin = _dictionaries_generated["libin"]
    else:
        _dictionaries_generated = {
            "not_attempted": ("the run has no reflection file, so no route "
                              "refines and no dictionary is needed")}
    # The depositor's refinement protocol, read once. A script that
    # states no protocol raises here, before anything runs.
    _script_proto = None
    _script_kw = None
    # Read first: every measurement below, the input's included, runs
    # under the protocol it names.
    if refinement_script:
        from ..refine import protocol as _protocol
        _script_proto = _protocol.refinement_keywords(str(refinement_script))
        _script_kw = _script_proto["keywords"]
    # B1: the report describes the model this run starts from.
    _report_bound_to = str(model) if report else None
    # DECISION 9: every cycle is also compared with the input. A run that
    # continues an earlier one names the earlier input with `compare_to`.
    _state_input = None
    if compare_to and reflections:
        _state_input = state_of(str(compare_to), reflections=reflections,
                                observation=observation, libin=libin,
                                keywords=_script_kw,
                                report_bound_to=None,
                                work_dir=str(pathlib.Path(out_dir)
                                             / "state_compare_to"),
                                molprobity_timeout=molprobity_timeout)
        # A model to compare with whose R-free was not measured is
        # handled as the run's own input is in a first round: the run
        # proceeds, every cycle's comparison with it is NOT COMPARED on
        # the cycle's verdict (`cycle.judge`), which is not a pass, and
        # the reason is recorded in `r_free_not_measured` and put to the
        # depositor. The model stays the reference, so a later round is
        # never compared with a different model than the series input.

    # Registered before the first cycle runs. `register` refuses to
    # continue a run whose criteria have changed since.
    registration = _cycle.register(
        str(out), model=str(model), mtz=str(reflections or maps or ""),
        driver="depverdict.orchestrate.driver.run",
        max_cycles_for_this_run=budget,
        r_free_interval=r_free_interval,
        required_criteria=list(REQUIRE),
        r_free_max_rise=r_free_max_rise,
        free_set=_free_set_record)

    #: This run, named, because the decision log is appended to and a
    #: directory may carry more than one. `register` permits a second
    #: run under the same criteria, so the log says which rows belong
    #: to which run.
    # The id names directories, so it carries no character a
    # filesystem refuses; the readable time is recorded separately.
    run_id = datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + hashlib.sha256(
        (str(model) + str(out) + str(time.time())).encode()
    ).hexdigest()[:8]

    log_path = out / "decision_log.jsonl"
    rows_before = 0
    if log_path.is_file():
        rows_before = sum(1 for x in log_path.read_text().splitlines()
                          if x.strip())
    rows: list = []
    current, current_maps = str(model), (str(maps) if maps else None)
    #: The bond-order comparison for this run, computed on the first
    #: ligand-route cycle and reused: it reads the run's input model
    #: and the run's dictionary, neither of which a cycle changes.
    _dictionary_chemistry = None
    state_now = None
    moved_sets: list = []

    #: The phase the run is in, and the record of how it moved.
    #:
    #: Starts at the first phase rather than at whichever phase the
    #: first decision suits, so a run that is handed a clash on cycle
    #: one still records that it passed through the earlier phases and
    #: found nothing they own.
    phase_now = _phases.PHASES[0].name
    phase_log: list = []
    phase_advances: list = []
    phase_history: list = []
    stop, stop_detail = None, None
    #: The state of the run's own input, the first state measured.
    _state_run_input = None
    #: The run input's waters against its resolution (`inputs.
    #: solvent_of_the_run_input` in every state the chooser reads).
    _solvent_of_input = None

    #: The reason the last route made no progress, as (reason, detail),
    #: kept so a run that exhausts its routes reports what the last one
    #: said rather than the caller merely stopping.
    #:
    #: It is set by a decline, a no-write, a refused write, a rollback
    #: and a refused decision. Each means "this operation produced
    #: nothing and other routes may remain", and none is a statement
    #: about the other routes, so the loop asks the caller again.
    no_progress = None
    #: Decisions refused before anything ran, in this run. They are not
    #: cycles: nothing was applied or measured, so none is a row of the
    #: decision log. They are shown to the deciding caller beside the
    #: rows, so a caller that reads its history does not propose one
    #: again.
    refused = []
    # B4: decisions for a phase already left, recorded and not run.
    left_late = []
    #: The cycles that count against the budget are the ones whose write
    #: was kept (criteria version 15). A proposal declined on evidence,
    #: one that wrote nothing, and a write rolled back (ROLLED_BACK, or
    #: NOT_JUDGED, which is rolled back too) leave the model as it was, so
    #: none of them spends it. Every cycle, kept or not, counts against
    #: the ceiling of `CYCLE_CEILING_FACTOR` times the budget, so a run
    #: that keeps proposing writes the judge rolls back still ends.
    _kept = (ACCEPTED,)
    ceiling = _cycle.CYCLE_CEILING_FACTOR * max(budget, 1)
    #: How many times the run's evidence has been refused in this run.
    #: The first refreshes the maps; the second closes every operation
    #: that reads the map.
    _evidence_refused = 0
    while stop is None:
        _n_kept = sum(1 for r in rows if r.get("outcome") in _kept)
        if _n_kept >= budget or len(rows) >= ceiling:
            # The budget is the reason. Where the last cycle made no
            # progress, what the final route said is appended, because
            # that part describes the structure rather than the run's
            # configuration.
            _extra = ""
            if no_progress:
                _extra = (" The last cycle made no progress: "
                          + str(no_progress[1] or "")[:300])
            _n_back = sum(1 for r in rows
                          if r.get("outcome") in (ROLLED_BACK, NOT_JUDGED))
            stop, stop_detail = "budget", (
                (f"{_n_kept} cycle(s) wrote a model that was kept, which "
                 f"is the budget this run was registered with "
                 f"({_n_back} write(s) rolled back are not counted)."
                 if _n_kept >= budget else
                 f"{len(rows)} cycle(s) ran, the ceiling of "
                 f"{_cycle.CYCLE_CEILING_FACTOR} times the budget of "
                 f"{budget} ({_n_kept} kept, {_n_back} rolled back).")
                + _extra)
            break

        if state_now is None:
            state_now = state_of(current, reflections=reflections,
                                 observation=observation, libin=libin,
                                 keywords=_script_kw,
                                 report_bound_to=_report_bound_to,
                                 maps=current_maps, report=report,
                                 work_dir=str(out / f"state_{run_id}_"
                                                    f"{len(rows)}"),
                                 molprobity_timeout=molprobity_timeout)
            if reflections:
                m, _ = _maps_from(state_now)
                current_maps = m or current_maps
        if _state_input is None and reflections:
            _state_input = state_now
        if _state_run_input is None:
            _state_run_input = state_now

        # The depositor's list of structural ions, written into the
        # state the chooser reads, so a policy deciding from the state
        # alone reviews the same ions the gate protects.
        state_now.setdefault("inputs", {})["structural_ions"] = (
            _phases.structural_ions_input(
                _phases.parse_structural_ions(structural_ions)))
        # The components whose identity the depositor stated, by code or
        # by a name the chain resolved, so a policy deciding from the
        # state alone can tell a stated identity from a code the file
        # merely carries.
        state_now["inputs"]["ligand_identity"] = {
            str(k).strip(): str(v).strip().upper()
            for k, v in (ligand_identity or {}).items()
            if str(k).strip() and str(v).strip()}
        # The run input's ordered solvent against its resolution, read once
        # from the state of the model the run started from, so the policy
        # deciding from the state alone can tell a model under-watered for
        # its resolution (where the loop places waters, under the strict
        # rule) from one that is not (where it places none), and does not
        # change its mind as the waters it placed accumulate.
        if _solvent_of_input is None:
            _solvent_of_input = solvent_of_the_run_input(_state_run_input)
        state_now["inputs"]["solvent_of_the_run_input"] = _solvent_of_input

        decision = choose(state_now, list(rows) + list(refused))

        # The phase gate enforces the pipeline order rather than only
        # sorting by it: standard geometry is corrected before
        # clashes, and the protein is settled before the user's
        # ligand is touched.
        #
        # The gate depends on the ranking. `policy._rank` sorts first
        # by the phase that owns the work, so a top-ranked decision
        # the current phase does not own means that phase has nothing
        # further to offer, and advancing is correct. If the ranking
        # stopped ordering by phase this gate would advance early,
        # which is why `tests/test_orchestrate_phases.py` asserts the
        # ranking and the phase table agree.
        _ions_admitted = None
        if decision is not None and phase_gate:
            while True:
                _v = _phases.gate(
                    decision, model=current, phase_name=phase_now,
                    # The depositor's list of structural ions is
                    # passed to the gate, which applies the
                    # structural-ion protection. It is parsed here
                    # rather than passed as a string because the
                    # parse distinguishes three states.
                    structural_ions=_phases.parse_structural_ions(
                        structural_ions),
                    # The difference density at each ion, from the
                    # state this decision was taken on. An undeclared
                    # ion is removable only where it refutes the ion.
                    ion_density=_phases.ion_density_from_state(state_now))
                phase_log.append(_v)
                if _v["admitted"]:
                    _ions_admitted = list(
                        _v.get("ions_admitted_for_removal") or ())
                    break
                # B4: WORK FOR A PHASE ALREADY LEFT. The sequence only
                # moves forward, so it is not run; it is recorded as left
                # behind, shown to the caller beside the other refusals
                # so it is not offered again, and the caller is asked for
                # the next decision. A late correction is not a reason to
                # stop the later phases. A caller that offers the same
                # decision again ends the run, as for any refusal.
                #
                # The owner is the gate's own reading of the model at the
                # decision's site. A decision need not carry a component,
                # and on a route two phases declare a reading from the
                # decision alone would give a ligand's or a water's work
                # to the protein and record it as late. Work is late only when
                # every phase that owns it precedes the current one;
                # otherwise the run advances to it.
                _names = [p.name for p in _phases.PHASES]
                _own = _owner_index(_v, decision, _names)
                if 0 <= _own < _names.index(phase_now):
                    _late = _refused_entry(decision, RuntimeError(
                        f"owned by the {_names[_own]} phase, which this "
                        f"run has left; recorded as left behind"),
                        rows_before + len(rows) + 1)
                    if _late["refusal_key"] in {e["refusal_key"]
                                                for e in refused}:
                        stop, stop_detail = "decision_refused", (
                            f"the decision {decision.get('operation_id')} "
                            f"on {decision.get('where')!r} belongs to the "
                            f"{_names[_own]} phase, which this run has "
                            f"left, and was offered again after being "
                            f"recorded as left behind")
                        decision = None
                        break
                    refused.append(_late)
                    left_late.append({
                        "operation_id": decision.get("operation_id"),
                        "where": decision.get("where"),
                        "route": decision.get("route"),
                        "owned_by": _names[_own],
                        "offered_in": phase_now})
                    decision = choose(state_now, list(rows) + list(refused))
                    if decision is None:
                        break
                    continue
                _sat = _phases.saturated(phase_history, phase_now)
                _nxt = _phases.next_phase(phase_now)
                if _nxt is None:
                    # Every phase has been left and the caller still
                    # offers work that none of them owns. That
                    # describes the phase table, not the structure,
                    # and the stop detail is worded accordingly.
                    stop, stop_detail = "phases_exhausted", (
                        f"the decision {decision.get('operation_id')} "
                        f"on {decision.get('where')} is owned by no "
                        f"phase after {phase_now}: "
                        + str(_v.get("because"))[:200])
                    decision = None
                    break
                phase_advances.append({
                    "left": phase_now, "entered": _nxt.name,
                    "because": _v.get("because"),
                    "saturation": _sat})
                phase_now = _nxt.name

        # A stop reason that is already set is not overwritten. The
        # phase gate sets `stop = "phases_exhausted"` and clears the
        # decision, and a reason set by whatever stopped the run
        # outranks one inferred from the decision being None.
        if decision is None:
            # The break is outside the guard: a run with no decision
            # always ends, and the guard decides only the reason.
            #
            # The package's own policy proposing nothing is the end of
            # the pipeline, whatever the last cycle's outcome was, so an
            # accepted last cycle and one that wrote nothing end on one
            # reason, with what the last route said kept beside it. A
            # refused decision as the policy's last proposal keeps its
            # own reason below: a route the policy offered did not run.
            if not stop and _policy_end and not (
                    no_progress and no_progress[0] == "decision_refused"):
                _said = (getattr(choose, "why", None) or {}).get("because")
                if no_progress:
                    _last_no_progress = {"reason": no_progress[0],
                                         "detail": no_progress[1]}
                stop, stop_detail = ROUTES_EXHAUSTED, (
                    "the package's own policy proposed no further "
                    "operation, so every route it proposes for this state "
                    "is in the log or among the refused decisions"
                    + (f". The policy said: {str(_said)[:400]}"
                       if _said else "")
                    + (f". The last route made no progress "
                       f"({no_progress[0]}): "
                       f"{str(no_progress[1] or '')[:300]}"
                       if no_progress else ""))
            if not stop:
                if no_progress:
                    # A run that made no progress and then ran out of
                    # routes reports the reason the last route gave,
                    # which is the part of the record that describes
                    # the structure.
                    _r, _d = no_progress
                    stop, stop_detail = _r, (
                        (_d or "") + " No further operation was then "
                        "offered, so every route this caller would "
                        "propose is in the log")
                else:
                    stop, stop_detail = "caller_stopped", (
                        "the deciding caller proposed no further "
                        "operation. This is the caller's statement and "
                        "not a measurement of the structure")
            break

        # Numbered from the log, not from this run. `register` permits
        # a second run into the same directory under the same
        # criteria, and numbering from this run alone would make its
        # first cycle write over the earlier run's `iteration_1`. The
        # number is therefore a position in the log, `run_id` says
        # which run it belongs to, and `cycles_run` in the run record
        # counts this run.
        n = rows_before + len(rows) + 1
        try:
            row = iterate(current, decision, str(out / f"iteration_{n}"),
                          reflections=reflections, maps=current_maps,
                          report=report, state_before=state_now,
                          r_free_interval=r_free_interval,
                          secondary=secondary,
                          observation=observation,
                          molprobity_timeout=molprobity_timeout,
                          iteration=n, run_id=run_id,
                          libin=libin, refinement_keywords=_script_kw,
                          report_bound_to=_report_bound_to,
                          state_input=_state_input,
                          refinement_script=(
                              str(refinement_script)
                              if refinement_script else None),
                          ions_admitted_for_removal=_ions_admitted,
                          output_name=(f"{pathlib.Path(str(model)).stem}"
                                       f"_iteration_{n}"),
                          r_free_max_rise=_bar)
        except DecisionRefused as exc:
            # A refused decision leaves a trace. `iterate` raises
            # before anything is applied, so no row exists for it,
            # and the refusal is appended to
            # `decision_refusals.jsonl` with the decision and the
            # reason.
            with open(out / "decision_refusals.jsonl", "a") as fh:
                fh.write(json.dumps({
                    "what_this_is": (
                        "a decision REFUSED before anything was applied. "
                        "No cycle ran, so there is no row in the decision "
                        "log and nothing was measured"),
                    "run_id": run_id, "at": _now(),
                    "would_have_been_iteration": n,
                    "model_in": str(current),
                    "decision": _jsonable(decision),
                    "refused_because": str(exc)}) + "\n")
            # The run carries on to the next route. A refused decision
            # applied nothing, so the model and its measured state
            # are exactly what they were, and one inexecutable
            # proposal does not close the other routes.
            #
            # The caller is shown what was refused, as an entry beside
            # the rows it already reads, carrying the decision's own
            # identity. The same decision refused twice ends the run,
            # and so does reaching `MAX_DECISIONS_REFUSED`, which
            # bounds a caller that proposes a different inexecutable
            # decision each time.
            _entry = _refused_entry(decision, exc, n)
            _seen = {e["refusal_key"] for e in refused}
            _detail = (
                f"the decision {decision.get('operation_id')} on "
                f"{decision.get('where')!r} was refused before anything "
                f"was applied: {str(exc)[:400]}")
            if _entry["refusal_key"] in _seen:
                refused.append(_entry)
                stop, stop_detail = "decision_refused", (
                    _detail + " The same decision had already been "
                    "refused in this run and was proposed again, so the "
                    "deciding caller is not reading what was refused")
                break
            refused.append(_entry)
            if len(refused) >= MAX_DECISIONS_REFUSED:
                stop, stop_detail = "decision_refused", (
                    _detail + f" That is {len(refused)} refused "
                    f"decision(s) in this run, which is the most a run "
                    f"allows before it stops asking")
                break
            no_progress = ("decision_refused", _detail)
            continue
        # On a ligand route, whether the run's dictionary describes the
        # molecule the deposition's formula states. Recorded on the
        # row and gating nothing: the cycle was judged above, on
        # quantities this comparison does not touch, and a difference
        # is a WARNING for a person to read.
        if row.get("run_evidence_refused"):
            _evidence_refused += 1
            if _evidence_refused == 1 and reflections:
                # Refreshed once: the next state is measured afresh, with
                # maps recomputed from the run's own reflections.
                row["maps_refreshed_after_this_cycle"] = True
                state_now = None
            else:
                row["closes_operations"] = sorted(
                    set(row.get("closes_operations") or [])
                    | set(map_reading_operations()))
                row["why"] = (row.get("why") or "") + (
                    ". The run's evidence was refused "
                    + ("a second time" if _evidence_refused > 1 else
                       "and no reflections were given to recompute it")
                    + ", so every operation that reads the map is closed "
                      "for the rest of the run")
        _lig = ligand_route(decision, row["model_in"]["path"])
        if _lig["ligand_route"]:
            if _dictionary_chemistry is None:
                _dictionary_chemistry = dictionary_chemistry(
                    str(model), libin)
            row["dictionary_chemistry"] = {**_dictionary_chemistry,
                                           "this_row": _lig}
        rows.append(row)

        # The phase history, which is what `phases.saturated` reads:
        # one entry per cycle, carrying the phase it ran under and
        # whether it was accepted. Saturation is "the last pass of
        # this phase accepted nothing", not "no issue remains": a
        # non-negotiable the density declines stays outstanding and
        # would be declined again, so an exit keyed on an empty issue
        # list would never fire.
        phase_history.append({
            "phase": phase_now,
            "accepted": row["outcome"] == ACCEPTED,
            "where": decision.get("where"),
            "route": decision.get("route"),
            "operation_id": decision.get("operation_id"),
            # The reason a cycle was not accepted, so that what a
            # phase left behind carries why.
            "why": (None if row["outcome"] == ACCEPTED
                    else (row.get("why") or row.get("outcome_detail")
                          or row["outcome"])),
        })
        with open(log_path, "a") as fh:
            fh.write(json.dumps(_jsonable(row)) + "\n")
        _render(log_path, out / "DECISION_LOG.md", registration)

        outcome = row["outcome"]
        # Any outcome other than a no-write, a failure or a decline
        # clears the remembered reason (a rollback or a refused write
        # then sets its own), so a run that declined at one cycle,
        # accepted at a later one and then ran out of routes does not
        # report the earlier decline as its stop reason.
        if outcome not in (NO_WRITE, OPERATION_FAILED,
                           DECLINED_ON_EVIDENCE, DECLINED_AT_SITE,
                           ROUTE_CLOSED):
            no_progress = None
        if outcome == DECLINED_AT_SITE:
            # A refusal at one site says nothing about any other site or
            # phase, so the caller is asked again.
            no_progress = ("declined_on_evidence", row["why"])
            continue
        if outcome == ROUTE_CLOSED:
            # The operation (or every map-reading operation) is closed for
            # the rest of the run; the other routes remain open. A closed
            # route is a refusal, not a failure, so a run that ends on one
            # reports it as declined; a refusal of the run's evidence is a
            # failure and is listed in `operations_failed`.
            no_progress = (("operation_failed"
                            if row.get("run_evidence_refused") else
                            "declined_on_evidence"), row["why"])
            continue
        if outcome in (OPERATION_FAILED, DECLINED_ON_EVIDENCE):
            # A decline on evidence is its own stop reason. `fix.apply`
            # raises `AllDeclined` when every site it was given was
            # refused by the data, which is the evidence gate working
            # as designed, so it is reported as `declined_on_evidence`
            # and not as `operation_failed`.
            _rtype = ((row.get("operation") or {}).get("raised")
                      or {}).get("type") or ""
            if _rtype in DECLINED_TYPES:
                stop = "declined_on_evidence"
                # The detail is built from the operation's own
                # message, which says what was declined and why.
                # `row["why"]` is the fallback where the operation
                # gave no message.
                _msg = ((row.get("operation") or {}).get("raised")
                        or {}).get("message") or ""
                # Which of the two states, named. `fix.py` raises
                # `AllDeclined` when every site it was given was
                # refused and `NothingProposed` when it was given
                # none, so the detail distinguishes "everything was
                # examined and refused" from "nothing was examined".
                _nothing = _rtype == "NothingProposed"
                _lead = (
                    "the operation was given NOTHING TO EXAMINE and wrote "
                    "nothing, so this says nothing about the structure: no "
                    "site was declined because no site was proposed."
                    if _nothing else
                    "the operation declined every site it was given and "
                    "wrote nothing. This is the evidence gate working, "
                    "not a fault.")
                stop_detail = (
                    _lead + " It said: " + _msg[:400]
                ) if _msg else row["why"]
                # A declined route is not an exhausted structure, so
                # the caller is asked again. A caller that reads its
                # history, as `policy.decide_next` does, excludes
                # what is already in the log, so its next answer is a
                # different operation or None. Nothing about the gate
                # is relaxed: the next operation faces the same
                # evidence requirement and the same pre-write judge,
                # and the decline stays in the log as its own cycle
                # with its own reason.
                #
                # The loop terminates because it ends when `choose`
                # returns None and on the cycle budget the run was
                # registered with.
                #
                # The reason is remembered, so a run that declines
                # and then has nothing else to try reports the
                # decline rather than `caller_stopped`. `stop` is
                # cleared because a set `stop` ends the loop.
                no_progress = (stop, stop_detail)
                stop = stop_detail = None
                continue
            elif (((row.get("operation") or {}).get("raised") or {})
                  .get("scope") == _refusal.ENVIRONMENT):
                # A tool the run needs is absent or fails on a known-good
                # input, so every later cycle would meet the same fault.
                stop, stop_detail = "environment_failed", row["why"]
            else:
                # A raise that names no scope. The operation is closed
                # (`closes_operations` on the row), the cycle is listed in
                # `operations_failed`, and the run continues with the
                # other routes, so it reads as completed with failures.
                no_progress = ("operation_failed", row["why"])
                stop = stop_detail = None
                continue
            break
        if outcome == NO_WRITE:
            # The operation ran and produced nothing, which is not
            # the same as the structure having nothing left to
            # offer, so the caller is asked again, as for a decline.
            # `converged` is kept as the reason and is reported if no
            # further operation is offered, which is when it holds.
            no_progress = ("converged", row["why"])
            continue
        if outcome == REFUSED_BY_OPERATION:
            # Registered as `rejected`: a second attempt would differ
            # only by the map, which a refused write did not change.
            # The detail names which gate refused, so the log does
            # not read as the driver's judge having decided. The run
            # goes on to the next route, for the reason given at the
            # rollback branch below: a refused write is a reason not
            # to repeat this operation and says nothing against the
            # others.
            no_progress = ("rejected", (
                row["why"] + ". A second attempt would differ only by the "
                "map, which the refused write did not change"))
            continue
        if outcome == NOT_JUDGED and row.get("not_judged_closes_route"):
            (pathlib.Path(row["state_before"]["path"]).parent
             / "NOT_JUDGED").write_text(
                f"{row['why']}\n\nThe model this cycle wrote is "
                f"{row['model_out']}. It was NOT promoted and it was NEVER "
                f"COMPARED on the criterion named above. The operation is "
                f"closed for the rest of the run and the run continued "
                f"from {row['model_in']['path']}.\n")
            no_progress = ("not_judged", row["why"])
            continue
        if outcome == NOT_JUDGED:
            # A `NOT_JUDGED` marker is written in the cycle's
            # directory, as a `ROLLED_BACK` marker is for a rollback.
            # A cycle that was not judged wrote a model, and `_finish`
            # sets `rolled_back: True` for it by the same rule, so the
            # marker states that the model was never compared.
            (pathlib.Path(row["state_before"]["path"]).parent
             / "NOT_JUDGED").write_text(
                f"{row['why']}\n\nThe model this cycle wrote is "
                f"{row['model_out']}. It was NOT promoted and it was "
                f"NEVER COMPARED: a criterion the run requires was not "
                f"measured, so nothing was established about it either "
                f"way. It is kept because it is the only copy of what "
                f"the operation produced.\n")
            stop, stop_detail = "not_judged", row["why"]
            break
        if outcome == ROLLED_BACK:
            (pathlib.Path(row["state_before"]["path"]).parent
             / "ROLLED_BACK").write_text(
                f"{row['why']}\n\nThe model this cycle wrote is "
                f"{row['model_out']}. It was NOT promoted and the run "
                f"continued from {row['model_in']['path']}. It is kept "
                f"because it is the evidence for the refusal.\n")
            # A rollback ends the cycle, not the run. A second attempt
            # would differ only by the map, which is a reason not to
            # repeat the same operation, and `decide_next` does not
            # propose anything already in the log. The other routes
            # remain open, so the run continues from the unchanged
            # model. The reason is kept: if no further operation is
            # then offered, the run reports `rejected` with this
            # detail.
            no_progress = ("rejected", (
                row["why"] + ". A second attempt would differ only by the "
                "map, which the rejected cycle did not change"))
            continue

        # Accepted. Advance, then test the two conditions that are about
        # the sequence rather than about this cycle.
        residues = tuple(sorted(row["moved"].get("residues") or []))
        # The follow-up whole-model refinement moves the set the first
        # phase's refinement moved, by construction, and is proposed once
        # (`policy.follow_up_refinement`), so it is neither tested for
        # oscillation nor added to the sets later cycles are tested on.
        _follow_up = decision.get("route") in _phases.FOLLOW_UP_ROUTES
        if residues and residues in moved_sets and not _follow_up:
            moved_sets.append(residues)
            current = row["model_out"]
            state_now = None
            stop, stop_detail = "oscillating", (
                f"this cycle moved the same {len(residues)} residue(s) as "
                f"an earlier one: {', '.join(residues[:8])}"
                + (" ..." if len(residues) > 8 else ""))
            break
        if not _follow_up:
            moved_sets.append(residues)

        current = row["model_out"]
        new_maps = (row.get("maps_out") or {}).get("path")
        if reflections and new_maps:
            current_maps = new_maps
            # The after-state of an accepted cycle is the state now,
            # and it was just written to disk by this same call, so
            # it is read back rather than measured again. That saves
            # a second REFMAC and a second MolProbity run on a file
            # nothing has touched since.
            state_now = json.loads(
                pathlib.Path(row["state_after"]["path"]).read_text())
        elif reflections:
            stop, stop_detail = "maps_stale", (
                "the map could not be recomputed from the new "
                "coordinates: "
                + str((row.get("maps_out") or {}).get(
                    "not_recomputed_because")))
            break
        else:
            # No reflections means no recomputation. The map in hand
            # was computed from the conformation this cycle has just
            # left, so a further cycle would be scored against the
            # previous model, and the run stops.
            stop, stop_detail = "maps_stale", (
                "no reflection file was given to this run, so the map "
                "cannot be recomputed from the coordinates this cycle "
                "wrote. A further cycle would be scored against the "
                "conformation it has just left")
            break

    assert stop in _cycle.CRITERIA["stop_when"], (
        f"{stop!r} is not a registered stop condition. Every reason this "
        f"loop can stop for is declared in cycle.CRITERIA['stop_when']")

    _test_set_in = input_test_set(_state_run_input, reflections)
    summary = {
        "what_this_is": (
            "an agent-driven refinement run: each cycle is one operation "
            "the caller chose, applied into its own directory, judged on "
            "quantities the operation does not optimise, and kept or "
            "rolled back"),
        "generated": _now(),
        "registration": registration,
        "refinement_protocol": _script_proto,
        "input_converted_to_mmcif": _input_converted,
        "reflections_converted": _reflections_converted,
        "report_identity": _report_identity,
        "input_reduced_to_one_block": _input_reduced,
        "restraint_dictionaries_generated": _dictionaries_generated,
        "restraint_dictionary_used": str(libin) if libin else None,
        "run_id": run_id,
        "model_in": str(model),
        "model_out": current,
        "model_changed": current != str(model),
        "cycles_run": len(rows),
        "rows_in_the_log_from_earlier_runs": rows_before,
        "rows_in_the_log": rows_before + len(rows),
        "the_log_carries_more_than_this_run": bool(rows_before),
        "cycles_accepted": sum(1 for r in rows if r["outcome"] == ACCEPTED),
        "outcomes": [r["outcome"] for r in rows],
        "stop_reason": stop,
        "stop_reason_means": _cycle.CRITERIA["stop_when"][stop],
        # The bar on R-free against the run's input every cycle of this
        # run was judged by, with the default and whether it differs.
        "r_free_max_rise": _bar_record,
        # The test set the reflection file was read with where its status
        # column and free-flag column name different test sets: the
        # choice, both sets with their sizes, and whether it applied.
        "free_set": _free_set_record,
        # Decisions refused before anything ran. Present on every run,
        # with a count of zero where there were none, so a reader can
        # tell a run with no refusals from a record that does not carry
        # them. They are not cycles and are not counted in `cycles_run`.
        "decisions_refused": {
            "n": len(refused),
            "log": (str(out / "decision_refusals.jsonl")
                    if refused else None),
            "what_these_are": (
                "decisions the driver could not execute. Nothing was "
                "applied by any of them and the run went on to the next "
                "route"),
            "entries": [{"operation_id": e["decision"].get("operation_id"),
                         "where": e["decision"].get("where"),
                         "refused_because": e["why"]}
                        for e in refused],
        },
        # Planarity on the protein is corrected with no density
        # condition, so every residue corrected that way is named, and
        # so is every one the loop tried and did not correct.
        "planarity_corrected_without_a_density_condition": [
            r["decision"].get("where") for r in rows
            if (r.get("decision") or {}).get("operation_id")
            == "geometry.plane" and r["outcome"] == ACCEPTED],
        "left_behind_after_their_phase": left_late,
        "planarity_left_for_a_person": [
            {"where": r["decision"].get("where"), "outcome": r["outcome"]}
            for r in rows
            if (r.get("decision") or {}).get("operation_id")
            == "geometry.plane" and r["outcome"] != ACCEPTED],
        "stop_detail": stop_detail,
        # Every cycle whose operation raised, whatever the run then
        # stopped on. The loop carries on past a whole-model refinement
        # that cannot run, so a later no-write or decline sets the stop
        # reason, and without this list the failure would show only in
        # `outcomes`. `endtoend` never reports a run carrying one as
        # completed.
        "operations_failed": [_failed_entry(r) for r in rows
                              if r.get("outcome") == OPERATION_FAILED
                              or r.get("run_evidence_refused")],
        # The nucleic acid of the run's input, which the standard-geometry
        # count a refinement is judged on does not gate.
        "standard_geometry_not_gated": _standard_geometry_not_gated(model),
        # Kept cycles on which the bar on R-free against the run's input
        # was not applied, because R-free was not measured on the input or
        # on the result (criteria version 14). They were judged by the
        # other criteria, so their R-free cost against the input is
        # unknown, not zero.
        "r_free_bar_not_applied_on_kept_cycles": [
            {"iteration": r.get("iteration"),
             "operation_id": (r.get("decision") or {}).get("operation_id"),
             "why": ((r.get("r_free_against_input_bar") or {})
                     .get("why_not_applied")
                     or "no bar record on the row")}
            for r in rows if r.get("outcome") == ACCEPTED
            and not (r.get("r_free_against_input_bar") or {}).get("applied")],
        # Sites the operation refused for a property of the site, which is
        # a decline and not a failure; and the operations closed for the
        # rest of the run, each with the cycle that closed it and why.
        "sites_declined": [
            {"iteration": r.get("iteration"),
             "operation_id": (r.get("decision") or {}).get("operation_id"),
             "where": (r.get("decision") or {}).get("where"),
             "why": str(r.get("why") or "")[:400]}
            for r in rows if r.get("outcome") == DECLINED_AT_SITE],
        "routes_closed": [
            {"iteration": r.get("iteration"),
             "closes": list(r.get("closes_operations") or []),
             "by": (r.get("decision") or {}).get("operation_id"),
             "scope": (((r.get("operation") or {}).get("raised") or {})
                       .get("scope")
                       or ("NOT_JUDGED" if r.get("not_judged_closes_route")
                           else None)),
             "why": str(r.get("why") or "")[:400]}
            for r in rows if r.get("closes_operations")],
        # On `routes_exhausted`, what the last route said where it made
        # no progress. None where the last cycle was accepted or the run
        # stopped for another reason.
        "last_route_made_no_progress": _last_no_progress,
        "chooser": ("the package's own policy" if _policy_end
                    else "the caller's own"),
        # Why the policy proposed nothing, in its own record, where the
        # chooser keeps one.
        "why_the_policy_proposed_nothing": (
            dict(getattr(choose, "why", None) or {}) or None),
        # The depositor's statement about the ions, as the phase gate
        # was given it. The three states are kept apart:
        # `structural_ions_declared: false` means no list was supplied
        # and every ion is protected, and a declared, empty
        # `structural_ions` means the depositor said none of them is
        # structural.
        "structural_ions_declared": (
            _phases.parse_structural_ions(structural_ions) is not None),
        "structural_ions": sorted(
            _phases.parse_structural_ions(structural_ions) or ()),
        "structural_ions_means": (
            "the modelled ions the depositor states are part of the "
            "structure. A declared ion is never removed. Every other "
            "monatomic ion, all of them where no list was supplied, is "
            "reviewed in the solvent phase against its own difference "
            "density and removed only where mFo-DFc at its position is "
            "below the gate's ION_REFUTED_SIGMA. Where the phase gate "
            "is off no ion removal is admitted, so the loss of any ion "
            "rolls its cycle back"),
        # The phase record: which phase each decision ran under, where
        # the run moved on, and what each phase left behind when it
        # was left.
        "phase_gate": bool(phase_gate),
        "phase_at_the_end": phase_now,
        "phase_advances": phase_advances,
        "phase_decisions": phase_log,
        "phase_gate_off_means": (
            None if phase_gate else
            "the phase gate was disabled for this run, so the "
            "phase ordering was expressed by the ranking alone "
            "and not enforced. A declined non-negotiable then permits "
            "a clash to run while it is still outstanding"),
        # A path is reported only if the file exists. A row is appended
        # per cycle, so a run in which no cycle ran writes no decision
        # log; the field is then None and the reason is given beside
        # it.
        "decision_log": str(log_path) if log_path.is_file() else None,
        "decision_log_absent_because": (
            None if log_path.is_file() else
            "a row is appended per cycle and this run accepted none, so "
            "no decision log was written. DECISION_LOG.md is rendered "
            "either way and states that."),
        "readable_log": str(out / "DECISION_LOG.md"),
        # The test set the run input's R-free was measured on, as the
        # refinement identified and carried it, or None with the
        # reason (`input_test_set`).
        "test_set_of_the_run_input": _test_set_in[0],
        "test_set_of_the_run_input_absent_because": _test_set_in[1],
        # The R-free owed for the model every cycle is compared with and
        # for the run's own input, where it was not measured, with the
        # reason and any component REFMAC names as having no restraint
        # dictionary. None where no reflection file was given, so none
        # was owed; an empty list where every one owed was measured. A
        # model this run never measured, because it stopped first, is
        # listed as such. `compared_with` names the reference whether or
        # not a cycle ran; `cycles_run` says how many did.
        "r_free_not_measured": (
            r_free_not_measured(
                [("compared_with",
                  str(compare_to) if compare_to else str(model),
                  _state_input),
                 ("run_input", str(model), _state_run_input)],
                stopped=stop)
            if reflections else None),
        "compared_with": (str(compare_to) if compare_to and reflections
                          else str(model) if reflections else None),
        "what_this_does_not_establish": (
            "that the model is better. Every criterion here is a LOCAL "
            "proxy for the wwPDB validation service, which is not on "
            "this machine. An accepted cycle is one worth submitting, "
            "not one proved good"),
    }
    # The questions this run leaves for the depositor, as choices. They
    # are built before the run record is written, so the record on disk
    # carries them as well as the readable log and the returned summary.
    # Where REFMAC still names a component as having no dictionary, the
    # entry says what became of generating one for it.
    restraint_dictionary_generation(
        summary.get("r_free_not_measured"),
        summary.get("restraint_dictionaries_generated"))
    from . import questions as _questions
    # The unmodelled lobes of the final map that satisfy a water picker's
    # bars, classified and not filled: the loop does not add waters
    # (`policy._s15`), so the sites are the depositor's.
    summary["water_sites_for_the_depositor"] = _questions.water_sites(
        current, current_maps)
    summary["questions_for_the_depositor"] = _questions.for_run(
        current, _phases.parse_structural_ions(structural_ions), rows,
        summary.get("planarity_left_for_a_person") or [],
        ligand_identity=ligand_identity,
        r_free_not_measured=summary.get("r_free_not_measured"),
        sites_assessment=summary["water_sites_for_the_depositor"])
    (out / "run_record.json").write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n")
    _render(log_path, out / "DECISION_LOG.md", registration, summary)
    return summary


# ------------------------------------------------------- readable log

def _render(log_path, md_path, registration: dict,
            summary: dict | None = None) -> str:
    """The readable log, generated from the rows of the structured one.

    The rows are read back off disk and rendered, so the readable form
    cannot drift from the structured one. Nothing here computes a
    number.
    """
    rows = []
    p = pathlib.Path(log_path)
    if p.is_file():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    L = ["# Decision log",
         "",
         f"Rendered {_now()} from `{log_path}`. Every number below is read "
         f"from that file and none is computed here.",
         ""]
    # More than one run can write into one log, because `register`
    # permits a second run under the same criteria. The header says
    # so, and each cycle then names its run.
    run_ids = []
    for r in rows:
        rid = r.get("run_id") or "unstated"
        if rid not in run_ids:
            run_ids.append(rid)
    if len(run_ids) > 1:
        L += [f"**This log carries {len(run_ids)} runs into one "
              f"directory, so the cycle numbers restart.** Each cycle "
              f"below names its run. The runs, oldest first: "
              + ", ".join(f"`{r}`" for r in run_ids),
              ""]
    if summary:
        L += [f"**{summary['cycles_run']} cycle(s) ran, "
              f"{summary['cycles_accepted']} accepted. "
              f"Stopped: `{summary['stop_reason']}`.**",
              "",
              f"- this run: `{summary.get('run_id')}`"
              + (f", and {summary['rows_in_the_log_from_earlier_runs']} "
                 f"row(s) below belong to earlier runs into this same "
                 f"directory"
                 if summary.get("rows_in_the_log_from_earlier_runs")
                 else ", the only run in this log"),
              f"- registered meaning: {summary['stop_reason_means']}",
              *[f"- {s}" for s in [_cycle.r_free_max_rise_statement(
                  summary.get("r_free_max_rise"))] if s],
              *[f"- {s}" for s in [free_set_statement(
                  summary.get("free_set"))] if s],
              f"- what happened: {summary['stop_detail']}"
              + "".join(
                  f"\n- an operation raised and the run carried on: "
                  f"cycle {f.get('iteration')}, `{f.get('operation_id')}`, "
                  f"{f.get('raised')}: {f.get('reason')}"
                  for f in (summary.get("operations_failed") or [])),
              *[f"- R-free NOT MEASURED for `{u['model']}` "
                f"({', '.join(u['roles'])}): "
                + str(u.get("reason") or "").split("\n")[0][:300]
                + (f". REFMAC names "
                   f"{', '.join(u['no_restraint_dictionary_for'])} as "
                   f"having no restraint dictionary; supply one with "
                   f"--libin"
                   if u.get("no_restraint_dictionary_for") else "")
                + "".join(
                    f"; generating one for {c}: {str(s).splitlines()[0][:200]}"
                    for c, s in (u.get("restraint_dictionary_generation")
                                 or {}).items())
                + (f". REFMAC names "
                   f"{', '.join(u['library_description_does_not_match'])}"
                   f" as not matching its library's description of the "
                   f"code; rename the atoms to the library's, correct the "
                   f"code, or supply a dictionary with --libin"
                   if u.get("library_description_does_not_match") else "")
                for u in (summary.get("r_free_not_measured") or [])],
              f"- model in: `{summary['model_in']}`",
              f"- model out: `{summary['model_out']}`"
              + ("" if summary["model_changed"]
                 else "  (unchanged: no cycle was kept)"),
              "",
              f"{summary['what_this_does_not_establish'][0].upper()}"
              f"{summary['what_this_does_not_establish'][1:]}",
              ""]
    elif rows:
        L += [f"**{len(rows)} cycle(s) so far. The run has not finished.**",
              ""]
    else:
        L += ["**No cycle has run yet.** This is not a statement that "
              "nothing needs doing: nothing has been attempted.",
              ""]

    L += ["## The criteria, registered before the first cycle", ""]
    for k, v in registration["criteria"]["accept_a_cycle_when"].items():
        L.append(f"- `{k}`: {v}")
    L += ["",
          "Required to have been compared before a cycle is kept: "
          + ", ".join(f"`{k}`" for k in registration.get(
              "required_criteria", [])) + ".",
          ""]

    for r in rows:
        tag = (f" of run `{r.get('run_id')}`" if len(run_ids) > 1 else "")
        L += [f"## Cycle {r['iteration']}{tag}: {r['outcome']}", ""]
        d = r["decision"]
        # The rule that fired, named. `because` is the reasoning and
        # does not say which rule produced it. Three states are
        # distinguished: a caller that named a rule, a caller that
        # named none, and a row that carries no such field.
        fired = d.get("fired_on")
        n_fired = len(fired) if isinstance(fired, list) else None
        L += [f"**Operation** `{d['operation_id']}`, chosen by "
              f"{d['chosen_by']}"
              + (f", at {d['where']}" if d.get("where") else "") + ".",
              "",
              f"- rule that fired: "
              f"{d.get('branch', 'not recorded by the version that wrote this row')}"
              + (f", on {n_fired} measurement(s)"
                 if n_fired is not None else ""),
              f"- because: {d['because']}",
              f"- it asserts: {r['operation'].get('asserts')}",
              f"- independently tested: "
              + (f"{r['operation']['independently_tested_for_this_route']} "
                 f"for the zone refinement this cycle used (the "
                 f"operation's rigid route: "
                 f"{r['operation'].get('independently_tested')})"
                 if r["operation"].get("independently_tested_for_this_route")
                 else f"{r['operation'].get('independently_tested')}"),
              f"- driver supplied: "
              f"{', '.join(r['operation'].get('arguments_supplied_by_driver') or [])}",
              f"- caller supplied: "
              f"{', '.join(r['operation'].get('arguments_supplied_by_caller') or []) or 'nothing'}",
              ""]
        # An override, where the caller recorded one. Printed before
        # the skips, because it says the ranking was departed from,
        # which changes how everything below it reads.
        ov = d.get("override")
        if isinstance(ov, dict):
            L += [f"**The caller OVERRODE the ranking.** "
                  f"departs_from_tree: {ov.get('departs_from_tree')}. "
                  f"{ov.get('comparison')}",
                  "",
                  f"- by: {ov.get('by')}",
                  f"- because: {(ov.get('override') or {}).get('because')}",
                  ""]
        # What the caller passed over to reach this one, printed here
        # as well as in the record, because without it a cycle running
        # the caller's second choice reads exactly like one running
        # its first.
        skipped = d.get("skipped_above") or []
        if skipped:
            L += [f"**Passed over above this one:** {len(skipped)}.", ""]
            for s in skipped:
                if not isinstance(s, dict):
                    L += [f"- {s}"]
                    continue
                L += [f"- `{s.get('catalogue_id') or s.get('operation')}`"
                      + (f" at {s.get('where')}" if s.get("where") else "")
                      + (f" ({s.get('branch')})" if s.get("branch") else "")
                      + f": {s.get('why')}"]
            L += [""]
        if r["operation"].get("raised"):
            L += [f"**The operation raised "
                  f"`{r['operation']['raised']['type']}`.** Nothing is "
                  f"concluded from this cycle.",
                  "",
                  "```",
                  str(r["operation"]["raised"]["message"])[:600],
                  "```",
                  ""]
        mv = r.get("moved") or {}
        # An atom that appeared or disappeared is a change. `moved()`
        # keys an atom on residue name and atom name as well as on
        # chain and sequence number, so an addition, a removal or a
        # relabel leaves `atoms_moved` at 0 and the counts land in
        # `atoms_only_in_before` and `atoms_only_in_after`. Both are
        # printed here. `ligand.edit` (set_code, rename_atoms,
        # remove_atoms, remove_instance) and `refine.place_waters` are
        # drivable and produce this shape.
        _gone = mv.get("atoms_only_in_before") or 0
        _new = mv.get("atoms_only_in_after") or 0
        L += [f"**Moved** {mv.get('atoms_moved')} atom(s) in "
              f"{len(mv.get('residues') or [])} residue(s)"
              + (f", largest shift {mv['largest_shift_A']} A"
                 if mv.get("largest_shift_A") is not None else "")
              + (f". {_new} atom(s) present only AFTER and {_gone} only "
                 f"BEFORE, which a coordinate shift does not count"
                 if (_gone or _new) else "")
              + ".",
              ""]
        if mv.get("residues"):
            L += ["  " + ", ".join(mv["residues"][:20])
                  + (" ..." if len(mv["residues"]) > 20 else ""), ""]
        if r.get("maps_out"):
            mo = r["maps_out"]
            L += [f"**Map recomputed from the new coordinates**: "
                  f"{mo['recomputed_from_the_new_coordinates']}"
                  + (f" ({mo['not_recomputed_because']})"
                     if mo.get("not_recomputed_because") else ""),
                  ""]
        if r.get("density_reported") \
                and r["density_reported"].get("definition"):
            dr = r["density_reported"]
            if dr.get("ran"):
                L += [f"**Density, reported and not deciding**: "
                      f"{dr['definition']}. Mean over "
                      f"{len(dr.get('per_atom') or {})} atom(s): original "
                      f"{dr.get('mean_original')}, corrected "
                      f"{dr.get('mean_corrected')}", "",
                      "  per atom, original -> corrected: "
                      + "; ".join(f"{n} {v['original']} -> {v['corrected']}"
                                  for n, v in (dr.get("per_atom")
                                               or {}).items()), ""]
            else:
                L += [f"**Density, reported and not deciding**: "
                      f"{dr['definition']}. NOT MEASURED: "
                      f"{dr.get('why_not')}", ""]
        if r.get("refined_parameters"):
            rp = r["refined_parameters"]
            told = rp.get("program_says") or {}
            dp = rp.get("displacement_parameters") or {}
            L += [f"**Refined**: {rp.get('refines')}"
                  + (", every atom's isotropic residual and the TLS "
                     "tensors held" if dp.get("held") is True else
                     ", the displacement parameters NOT shown held")
                  + f". The program's log: "
                  f"{'; '.join(told.get('b_mode') or ['no B mode stated'])}"
                  f", {told.get('tls_cycles_run')} TLS cycle(s), "
                  f"{told.get('harmonic_restraints_imposed')} harmonic "
                  f"restraint(s) imposed; the written model carries the "
                  f"input's displacement parameters: {dp.get('held')} "
                  f"(largest difference {dp.get('largest_difference_U_A2')} "
                  f"A^2 of U)", ""]
        if r.get("paired_baseline"):
            pb = r["paired_baseline"]
            if pb.get("ran"):
                sh = pb.get("shifts") or {}
                cs = pb.get("clashscore") or {}
                L += [f"**Paired baseline** (the same refinement on the "
                      f"input without the correction, whose written model "
                      f"the judge measures as the paired twin below; the "
                      f"figures on this line do not decide): the "
                      f"refinement program's own R-free, "
                      f"before the held atoms were restored and not the "
                      f"judge's recalculation, {pb.get('rfree_initial')} "
                      f"to {pb.get('rfree_final')} for the baseline and "
                      f"{pb.get('correction_rfree_initial')} to "
                      f"{pb.get('correction_rfree_final')} for the "
                      f"correction; "
                      + (f"clashscore by the judge's copy "
                         f"{cs.get('input')} to {cs.get('baseline')} for "
                         f"the baseline; " if cs.get("measured") else
                         f"baseline clashscore NOT MEASURED: "
                         f"{cs.get('why_not')}; ")
                      + f"keyword files identical: "
                        f"{pb.get('same_keywords')}"
                      + (f"; atoms beyond {sh.get('beyond_A')} A: "
                         f"{sh.get('n_atoms')}, p99 shift "
                         f"{(sh.get('correction') or {}).get('p99_A')} "
                         f"against {(sh.get('baseline') or {}).get('p99_A')}"
                         f", max {(sh.get('correction') or {}).get('max_A')}"
                         f" against {(sh.get('baseline') or {}).get('max_A')}"
                         f" A" if sh.get("correction") else ""), ""]
            else:
                L += [f"**Paired baseline**: NOT RUN: {pb.get('why_not')}",
                      ""]
        if r.get("paired_twin"):
            tw = r["paired_twin"]
            comp = ((r.get("verdict") or {}).get("declared_composition")
                    or {})
            cmp_ = ((comp.get("paired_twin") or {}).get("comparisons")
                    or {})
            ct = tw.get("contacts") or {}
            if tw.get("measured"):
                L += [f"**Paired twin, measured by the judge** "
                      f"({tw.get('what_this_is')}): clashscore "
                      f"{(tw.get('measurement') or {}).get('clashscore')}, "
                      f"R-free "
                      f"{(tw.get('measurement') or {}).get('r_free')}; "
                      f"R-free interval with the corrected model "
                      f"{tw.get('interval_against_corrected')}"
                      + (" (FALLBACK)" if _is_fallback(tw.get(
                          "interval_against_corrected_source")) else "")
                      + f", with the cycle's input "
                        f"{tw.get('interval_against_input')}"
                      + (" (FALLBACK)" if _is_fallback(tw.get(
                          "interval_against_input_source")) else ""),
                      ""]
                for k, e in cmp_.items():
                    L.append(f"- `{k}`: {e.get('before')} -> "
                             f"{e.get('after')} (change {e.get('change')}, "
                             f"bar {e.get('bar')}): {e.get('verdict')}"
                             + (" AT_THE_BAR" if e.get("at_the_bar")
                                else ""))
                if cmp_:
                    L.append("")
                lc = ((comp.get("paired_twin") or {}).get("local_contacts")
                      or {})
                if lc.get("counted"):
                    L += [f"**Contacts at the atoms the correction moved** "
                          f"({lc.get('what_this_is')}): "
                          f"{lc['corrected']['n']} on the corrected model, "
                          f"{lc['twin']['n']} on the twin, difference "
                          f"{lc['difference']:+d} against a bar of "
                          f"{lc['bar']}"
                          + ("; on the corrected model: " + "; ".join(
                              f"{' - '.join(p['atoms'])} {p['overlap_A']}"
                              for p in lc["corrected"]["pairs"])
                             if lc["corrected"]["pairs"] else "")
                          + ("; on the twin: " + "; ".join(
                              f"{' - '.join(p['atoms'])} {p['overlap_A']}"
                              for p in lc["twin"]["pairs"])
                             if lc["twin"]["pairs"] else ""), ""]
                elif lc:
                    L += [f"**Contacts at the atoms the correction moved**: "
                          f"NOT COUNTED, so the correction is NOT JUDGED: "
                          f"{lc.get('why_not')}", ""]
                if ct.get("listed"):
                    L += [f"**Contacts, MolProbity's own list**: "
                          f"{ct['n'].get('corrected')} on the corrected "
                          f"model, {ct['n'].get('twin')} on the twin, "
                          f"{ct['n'].get('input')} on the cycle's input; "
                          f"added against the twin "
                          f"{len(ct.get('added_against_twin') or [])}, gone "
                          f"{len(ct.get('gone_against_twin') or [])}"
                          + ("; added: " + "; ".join(
                              f"{' - '.join(c['atoms'])} {c['overlap_A']}"
                              for c in ct.get("added_against_twin") or [])
                             if ct.get("added_against_twin") else ""), ""]
                else:
                    L += [f"**Contacts**: NOT LISTED: "
                          f"{ct.get('why_not')}", ""]
            else:
                L += [f"**Paired twin**: NOT MEASURED, so the correction is "
                      f"NOT JUDGED: {tw.get('why_not')}", ""]
        if r.get("at_the_bar"):
            L += [f"**AT_THE_BAR**: {', '.join(r['at_the_bar'])}: a "
                  f"deciding difference within "
                  f"{_cycle.AT_THE_BAR_CLASHSCORE} of a clashscore bar or "
                  f"{_cycle.AT_THE_BAR_R_FREE} of an R-free bar, or of "
                  f"exactly {_cycle.LOCAL_CONTACT_BAR} contacts at the "
                  f"atoms the correction moved. The "
                  f"decision stands as the rule gives it, and may not "
                  f"repeat on identical input", ""]
        if r.get("zone_corrections"):
            L += [f"**Corrected by zone refinement** "
                  f"(independently tested: "
                  f"{r['operation'].get('independently_tested_for_this_route')}"
                  f"):", ""]
            for z in r["zone_corrections"]:
                L += [f"- {z.get('where')} {z.get('op')} "
                      f"{'-'.join(z.get('atoms') or [])}: "
                      f"{z.get('before')} -> {z.get('after')}, library Z "
                      f"{z.get('z_before')} -> {z.get('z_after')} "
                      f"(reaches TARGET_Z: {z.get('reaches_target_z')})"
                      + (f", report Z after "
                         f"{z.get('z_after_against_report')} (clears the "
                         f"report's bar: "
                         f"{z.get('clears_the_report_threshold')})"
                         if z.get("z_after_against_report") is not None
                         else "")
                      + f"; refined {', '.join(z.get('residues_refined') or [])}"
                      f"; largest shift {z.get('largest_shift_A')} A at "
                      f"{z.get('largest_shift_at')}"]
                for w in z.get("recorded_not_deciding") or []:
                    L += [f"  - recorded, not deciding: {w}"]
                for w in z.get("for_the_cycle_judge") or []:
                    L += [f"  - recorded for the judge: {w}"]
            L += [""]
        if r.get("density_reported") \
                and r["density_reported"].get("per_operation"):
            L += ["**Density, reported and not deciding** (2mFo-DFc at "
                  "every atom the zone refinement moved, before and "
                  "after):", ""]
            for d in r["density_reported"]["per_operation"]:
                L += [f"- {d.get('where')} {d.get('op')} "
                      f"{'-'.join(d.get('atoms') or [])}: "
                      f"{d.get('n_atoms_sampled')} atom(s) sampled, largest "
                      f"fall {d.get('largest_fall_sigma')} sigma at "
                      f"{d.get('largest_fall_at')}; the restraint rule "
                      f"would have refused "
                      f"{', '.join(d.get('residues_the_restraint_rule_would_have_refused') or []) or 'none'}"]
            L += [""]
        if r.get("operations_not_run"):
            L += [f"**Operations that did not run**: "
                  f"{len(r['operations_not_run'])}. Nothing was "
                  f"established about them and no other operation stood "
                  f"in for them.", ""]
            for o in r["operations_not_run"]:
                L += [f"- {o.get('where')} {o.get('op')} "
                      f"{'-'.join(o.get('atoms') or [])}: {o.get('why')}"]
            L += [""]
        if r.get("zone_contacts"):
            zc = r["zone_contacts"]
            if zc.get("counted"):
                L += [f"**Contacts at the moved atoms, symmetry mates "
                      f"included**: {len(zc.get('worsened') or [])} "
                      f"worsened, new or deeper by more than "
                      f"{zc.get('deepen_at_least_A')} A (bar: at most "
                      f"{zc.get('bar')}); {zc['before']['n']} -> "
                      f"{zc['after']['n']} pairs in all, reported"
                      + ("; worsened: " + "; ".join(
                          f"{' - '.join(p['atoms'])} "
                          + (f"{p.get('overlap_before_A')} -> "
                             if p.get("why") == "deeper" else "")
                          + f"{p['overlap_A']} A ({p.get('why')})"
                          + (" (a symmetry mate)"
                             if p.get("partner_outside_the_asymmetric_unit")
                             else "")
                          for p in zc.get("worsened") or [])
                         if zc.get("worsened") else ""), ""]
            else:
                L += [f"**Contacts at the moved atoms, symmetry mates "
                      f"included**: NOT COUNTED, so the cycle is NOT "
                      f"JUDGED: {zc.get('why_not')}", ""]
        if r.get("zone_geometry"):
            zg = r["zone_geometry"]
            far = [t for t in zg.get("targets") or []
                   if not t.get("closer_to_the_ideal")]
            L += [f"**Geometry of the zone corrections**: "
                  f"{len(zg.get('targets') or []) - len(far)} of "
                  f"{len(zg.get('targets') or [])} target(s) closer to the "
                  f"library's ideal; {len(zg.get('pushed') or [])} "
                  f"restraint(s) pushed past {zg.get('collateral_z')}"
                  + ("; pushed: " + "; ".join(zg["pushed"])
                     if zg.get("pushed") else "")
                  + ("; NOT MEASURED, so the cycle is NOT JUDGED: "
                     + str(zg.get("why_not")) if not zg.get("measured")
                     else ""), ""]
        if r.get("density_reported") \
                and not r["density_reported"].get("definition") \
                and not r["density_reported"].get("per_operation"):
            dr = r["density_reported"]
            parts = [f"{k.replace('_', ' ')} {dr[k]}" for k in (
                "as_modelled", "corrected", "rebuilt",
                "corrected_translated_control",
                "rebuilt_translated_control") if dr.get(k) is not None]
            L += [f"**Density, reported and not deciding** "
                  f"({dr.get('map')}): " + ", ".join(parts), ""]
            pa = dr.get("per_atom") or {}
            if pa:
                L += ["  per atom, as modelled -> as corrected: "
                      + "; ".join(
                          f"{n} " + " -> ".join(
                              str(v.get(k)) for k in
                              ("as_modelled", "corrected", "rebuilt")
                              if k in v)
                          for n, v in pa.items()), ""]
        if r.get("placement_map_reading"):
            pm = r["placement_map_reading"]
            parts = [f"{k.replace('_', ' ')} {pm[k]}" for k in (
                "as_modelled", "corrected", "rebuilt",
                "corrected_translated_control",
                "rebuilt_translated_control") if pm.get(k) is not None]
            L += [f"**The map the placement was chosen on**, which is not "
                  f"the reported density ({pm.get('map')}): "
                  + ", ".join(parts), ""]
        if r.get("r_free_bar_fallback"):
            fb = r["r_free_bar_fallback"]
            L += [f"**R-free bar: FALLBACK** {fb.get('bar')} "
                  f"({fb.get('declared_as')}) for "
                  f"{'; '.join(fb.get('pairs') or [])}: no "
                  f"calculated-amplitude definition reproduced the R-free "
                  f"the program printed for that pair", ""]
        if r.get("r_free_interval_exceptions"):
            L += ["**R-free interval: RAISED, so NOT JUDGED** "
                  + "; ".join(f"{x.get('pair')}: {x.get('exception')}"
                              for x in r["r_free_interval_exceptions"]),
                  ""]
        if r.get("verdict"):
            v = r["verdict"]
            L += ["**The judge, on quantities this operation does not "
                  "optimise**", ""]
            for reason in v["reasons"]:
                L.append(f"- {reason}")
            L += ["",
                  "| criterion | verdict |", "|---|---|"]
            for k, verd in v["verdicts"].items():
                L.append(f"| `{k}` | {verd} |")
            for k, why in (v.get("not_evaluated") or {}).items():
                L.append(f"| `{k}` | NOT EVALUATED: {why} |")
            # The comparison with the input shares the `r_free` verdict
            # where it was made. Where it was not, the row says so, so the
            # table does not read as having compared it.
            if v.get("against_input_not_compared"):
                L.append("| `r_free` against the input | NOT COMPARED, "
                         "which is not a pass |")
            L.append("")
        L += [f"**{r['outcome']}.** {r['why']}",
              "",
              f"- model in: `{r['model_in']['path']}` "
              f"(`{r['model_in']['sha256'][:12]}`)",
              f"- model written: `{r.get('model_out')}`",
              f"- input byte identical after the cycle: "
              f"{r['input_unchanged']['unchanged']}",
              f"- current model after this cycle: "
              f"`{r['current_model_after_this_cycle']}`",
              f"- {r['seconds']} s",
              ""]

    _qs = [q["text"] for q in ((summary or {}).get(
        "questions_for_the_depositor") or []) if q.get("text")]
    if _qs:
        L += ["", "# Questions for the depositor", ""]
        for t in _qs:
            L += [t, ""]
    text = "\n".join(L) + "\n"
    pathlib.Path(md_path).write_text(text)
    return text
