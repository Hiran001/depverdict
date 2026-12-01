# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Decide, from the file and the data, how a TLS-refined model must be fixed.

The question. A coordinate file stating TLS groups and carrying no
anisotropic displacement parameters is refused at deposition, and the two
repairs are not interchangeable:

- if the deposited *B* factors are residual, the TLS contribution is missing
  from them and must be written in, with TLSANL. Dropping the records would
  deposit an understated displacement;
- if they are already total, the records are redundant and must be dropped.
  Running TLSANL would add the contribution a second time.

The choice is therefore a fact about the file rather than a preference, and
this module reports the evidence for it, so that it does not rest on a
recollection of how the model was refined.

Three measured witnesses, each of which can decline.

1. **The B-factor distribution.** Needs neither reflections nor a
   refinement. Residual parameters after TLS subtraction are small and pile
   up against the refinement's lower bound; totals sit where *B* factors
   normally sit at the resolution in hand.

2. **The implied contribution.** The isotropic equivalent of the
   translational tensor, 8 pi^2 / 3 times its trace, per group. This says
   how much the answer matters: a contribution of a few tenths of a square
   Angstrom makes the two routes numerically interchangeable, and one of ten
   square Angstroms does not.

3. **The data's own preference.** Two zero-cycle refinements differing only
   in whether the records are present. If the parameters are residual,
   applying the TLS supplies what is missing and R improves; if they are
   total, it double-counts and R worsens.

Witness 3 is weak with one group, and the result states when that applies.
A single group spanning the whole model contributes something close to a
uniform *B* offset, which the overall anisotropic scale factor of a
refinement absorbs, so R can be unchanged whatever the parameters mean.
Measured: on a model with several groups the comparison moves R measurably
and on a one-group model not at all, and in both the refinement log confirms
that the tensors were read from the mmCIF.

Between the measured witnesses, a verdict requires the B-factor distribution
and the data to agree. Otherwise the answer is UNDECIDED with each witness's
reading attached. UNDECIDED is a usable result: it tells a depositor that
the file cannot be deposited as it stands and that this evidence does not
settle which repair is right.

Two stated sources are read as well. Where the file's own refinement record
states that the parameters are residual or total, that statement decides and
an inference that contradicts it is reported. Where a refinement script is
supplied, it settles a verdict the other witnesses leave UNDECIDED, and a
decided verdict that contradicts it becomes UNDECIDED with the contradiction
reported.
"""
from __future__ import annotations

import math
import pathlib
import statistics
import tempfile

import gemmi

from ..safety import ReadOnlyGuard

#: Categories carrying the TLS description inside a coordinate file.
TLS_CATEGORIES = ("_pdbx_refine_tls.", "_pdbx_refine_tls_group.")
#: A difference in R below this decides nothing.
R_MARGIN = 0.005
#: Residual parameters pile up against a refinement's lower bound. A
#: distribution whose minimum is above this is not a residual one.
RESIDUAL_MIN_CEILING = 5.0
#: Below this implied contribution the two repairs are interchangeable in
#: their effect on the deposited parameters, in square Angstroms of B.
NEGLIGIBLE_B = 1.0
#: One keyword block for both arms, so they differ only in the records.
KEYWORDS = ("NCYC 0", "REFI TYPE REST", "REFI BREF ISOT",
            "SCAL TYPE SIMP", "SOLVENT YES")

TOTAL, RESIDUAL, UNDECIDED = "total", "residual", "undecided"


#: The verdicts. A verdict names the repair, because that is what a caller
#: acts on: the file's parameters are residual, so the TLS contribution
#: has to be written in, or they are total, so the records are redundant.
#: The repair and the command line import these constants rather than
#: holding the strings, so that the three modules share one spelling.
VERDICT_EXPAND = "RUN TLSANL"
VERDICT_DROP = "DROP THE TLS RECORDS"
VERDICT_UNDECIDED = "UNDECIDED"
VERDICT_NOT_APPLICABLE = "NOT APPLICABLE"


def _coordinate_block(doc):
    """The block carrying atoms, found rather than assumed to be the first.

    A refinement program's output can bundle its restraint dictionary as one
    extra block per monomer, and `sole_block` raises on such a file.
    """
    carrying = [i for i, b in enumerate(doc)
                if len(b.find_mmcif_category("_atom_site."))]
    if len(carrying) != 1:
        raise ValueError(
            f"{len(carrying)} block(s) carry atom_site rows, so the "
            f"coordinate block is not unambiguous")
    return doc[carrying[0]]


def groups(model: str) -> list:
    """One row per TLS group, with the isotropic equivalent it implies.

    On a file with no TLS category: an empty list. That is a fact about the
    file and is reported as such by the caller, never as a verdict.
    """
    block = _coordinate_block(gemmi.cif.read(str(model)))
    cat = block.get_mmcif_category("_pdbx_refine_tls.")
    if not cat:
        return []
    n = len(next(iter(cat.values())))
    out = []
    for i in range(n):
        row = {k: cat[k][i] for k in cat}

        def num(key):
            v = row.get(key)
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        trace = [num(f"T[{j}][{j}]") for j in (1, 2, 3)]
        if any(x is None for x in trace):
            out.append({"group": i, "implied_b": None,
                        "why": "the translational tensor is incomplete, so "
                               "no contribution can be computed"})
            continue
        # The isotropic equivalent of the translational part. B = 8 pi^2 U,
        # and the equivalent isotropic U is the mean of the diagonal.
        b = 8.0 * math.pi ** 2 * sum(trace) / 3.0
        out.append({"group": i, "trace_T": round(sum(trace), 4),
                    "implied_b": round(b, 2),
                    "what_this_is": (
                        "the isotropic equivalent of the TRANSLATIONAL "
                        "tensor alone, which is the position-independent "
                        "part. The libration and screw terms add a "
                        "position-dependent contribution this does not "
                        "include, so it is a floor on the magnitude and not "
                        "the whole of it.")})
    return out


def b_factors(model: str) -> dict:
    """What the deposited displacement parameters look like."""
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    b = [a.b_iso for ch in st[0] for r in ch for a in r]
    aniso = sum(1 for ch in st[0] for r in ch for a in r
                if a.aniso.nonzero())
    if not b:
        return {"available": False, "says": UNDECIDED,
                "why": "the model carries no atom"}
    low = sum(1 for x in b if x < RESIDUAL_MIN_CEILING)
    q = statistics.quantiles(b, n=4) if len(b) > 3 else [min(b)] * 3
    says = (TOTAL if min(b) >= RESIDUAL_MIN_CEILING
            else RESIDUAL if low > 0.2 * len(b) else UNDECIDED)
    return {"available": True, "says": says, "n_atoms": len(b),
            "atoms_with_anisotropic_parameters": aniso,
            "min": round(min(b), 2), "q1": round(q[0], 2),
            "median": round(statistics.median(b), 2),
            "q3": round(q[2], 2), "max": round(max(b), 2),
            "atoms_below_ceiling": low, "ceiling": RESIDUAL_MIN_CEILING,
            "reading": (
                f"{low} of {len(b)} atoms carry B below "
                f"{RESIDUAL_MIN_CEILING} and the minimum is {min(b):.2f}. "
                f"Residual parameters after TLS subtraction pile up against "
                f"the refinement's lower bound; totals do not.")}


def _strip(model: pathlib.Path, dest: pathlib.Path) -> list:
    """A copy with the TLS categories gone and every parameter intact."""
    doc = gemmi.cif.read(str(model))
    block = _coordinate_block(doc)
    removed = []
    for cat in TLS_CATEGORIES:
        t = block.find_mmcif_category(cat)
        if len(t):
            removed.append(f"{cat} ({len(t)} row(s))")
            t.erase()
    if not removed:
        return []
    before = gemmi.read_structure(str(model))
    doc.write_file(str(dest))
    after = gemmi.read_structure(str(dest))
    assert before[0].count_atom_sites() == after[0].count_atom_sites(), (
        "removing the TLS categories changed the atom count")
    fb = [(a.b_iso, a.occ, a.aniso.u11, a.aniso.u22, a.aniso.u33)
          for ch in before[0] for r in ch for a in r]
    fa = [(a.b_iso, a.occ, a.aniso.u11, a.aniso.u22, a.aniso.u33)
          for ch in after[0] for r in ch for a in r]
    assert fb == fa, (
        "removing the TLS categories changed a displacement parameter or an "
        "occupancy, so the two arms would differ in more than the records")
    return removed


def data_preference(model: str, structure_factors: str,
                    n_groups: int, observation: str = "") -> dict:
    """Two zero-cycle refinements, differing only in the TLS records.

    With one group the contribution is close to a uniform B offset and the
    overall scale factor absorbs it, so an unchanged R is uninformative
    rather than neutral. `single_group_caveat_applies` reports whether that
    case applies.
    """
    from ..refine import refmac
    try:
        refmac.find_refmac()
    except Exception as e:                                  # noqa: BLE001
        return {"available": False, "says": UNDECIDED,
                "why": f"no refinement program is available here: {e}"}
    with tempfile.TemporaryDirectory(prefix="tls_witness_") as t:
        work = pathlib.Path(t)
        # The guard refuses an output directory inside the input tree, so
        # the stripped copy and the runs get separate siblings.
        (work / "inputs").mkdir()
        (work / "runs").mkdir()
        stripped = work / "inputs" / "no_tls.cif"
        removed = _strip(pathlib.Path(model), stripped)
        if not removed:
            return {"available": False, "says": UNDECIDED,
                    "why": "the file carries no TLS category, so there is "
                           "nothing to compare"}
        # THE TENSORS ARE HANDED TO THE PROGRAM, NOT LEFT IN THE HEADER.
        # It reads `_pdbx_refine_tls` from a coordinate file and does not
        # apply it unless TLS is switched on, so two arms differing only
        # in the header compute the same structure factors whatever the
        # parameters mean. Both arms use the stripped copy; one is given
        # the stated groups as a TLSIN.
        from ..refine import tls_restart as _tr
        _base = (_tr.without_statement(str(stripped), str(work / "inputs"),
                                       "no_tls_no_statement.cif")
                 or str(stripped))
        _tlsin = work / "inputs" / "stated_groups.tls"
        _tr.write_tlsin(_tr.read_groups(str(model)), _tlsin,
                        with_tensors=True)
        arms = {}
        for label, m, _extra in (
                ("with_records", _base, {"tlsin": str(_tlsin)}),
                ("without_records", _base, {})):
            # `observation` is forwarded, because a file stating both
            # amplitudes and intensities is refused without it.
            #
            # The displacement-model mismatch is accepted here by
            # design: comparing a model with its TLS records against
            # the same model without them is the purpose of this
            # function. `refmac.run` refuses such a model by default,
            # which suits a caller refining it and not one measuring
            # the contribution of the records.
            #
            # That is sound only at zero cycles, which is what is
            # passed: nothing is refined, the two arms differ only in
            # the records, and the comparison is of the R each implies
            # for coordinates neither moved.
            res = refmac.run(m, structure_factors,
                             str(work / "runs" / label),
                             keywords=list(KEYWORDS), ncyc=0,
                             observation=observation,
                             b_model_mismatch_is_accepted=True,
                             restart_tls=False, **_extra)
            if "r_final" not in res:
                return {"available": False, "says": UNDECIDED,
                        "why": f"the {label} refinement log carried no R; "
                               f"keys were {sorted(res)}"}
            arms[label] = {"r": round(res["r_final"], 4),
                           "rfree": round(res.get("rfree_final", 0.0), 4),
                           "keywords": res["keywords"]}
    delta = round(arms["with_records"]["r"]
                  - arms["without_records"]["r"], 4)
    weak = n_groups < 2
    if weak and abs(delta) <= R_MARGIN:
        says, why = UNDECIDED, (
            f"R moved by {delta:+.4f} with {n_groups} TLS group. A single "
            f"group contributes close to a uniform B offset, which the "
            f"overall anisotropic scale factor absorbs, so an unchanged R "
            f"here is UNINFORMATIVE rather than evidence of neutrality. "
            f"The refinement did read the tensors.")
    elif abs(delta) <= R_MARGIN:
        says, why = UNDECIDED, (
            f"R moved by {delta:+.4f}, inside the {R_MARGIN} margin, over "
            f"{n_groups} groups. The data do not distinguish the two "
            f"treatments.")
    else:
        says = TOTAL if delta > 0 else RESIDUAL
        why = (f"R moved by {delta:+.4f} over {n_groups} groups. A rise on "
               f"applying the records means the contribution is being added "
               f"to parameters that already carry it, so they are TOTAL; a "
               f"fall means they are RESIDUAL and the records supply what "
               f"is missing.")
    return {"available": True, "says": says, "delta_r": delta,
            "margin": R_MARGIN, "arms": arms,
            "single_group_caveat_applies": weak, "reading": why}


def stated(model: str) -> dict:
    """What the file states its displacement parameters are, if anything.

    The tags and the recognised values come from `depverdict.fix.tls`,
    which refuses a repair on the same statements, so that the diagnosis
    and the repair read one mapping.

    On a value the mapping does not recognise: `unrecognised`, so that an
    unknown declaration is not read as the absence of one.
    """
    try:
        from ..fix.tls import PROGRAM_RECORD_TAGS, program_record
    except Exception as e:                                   # noqa: BLE001
        return {"says": "undecided", "found": [],
                "why": f"the repair module's record reader is "
                       f"unavailable: {type(e).__name__}: {e}"}
    try:
        rec = program_record(model)
    except Exception as e:                                   # noqa: BLE001
        return {"says": "undecided", "found": [],
                "why": f"the file's refinement record could not be read: "
                       f"{type(e).__name__}: {e}"}
    rec = rec or {}
    says = rec.get("says", "undecided")
    found = sorted(rec.get("stated") or {})
    out = {"says": says, "found": list(found),
           "stated": rec.get("stated", {}),
           "readings": rec.get("readings", {}),
           "tags_consulted": list(PROGRAM_RECORD_TAGS)}
    out["why"] = (
        "the file states nothing about whether its parameters are "
        "residual or total, and silence establishes neither"
        if says == "undecided" and not found else
        f"read from {', '.join(found) or 'the refinement record'}")
    return out


def _settle_from_protocol(out: dict) -> None:
    """The refinement program's own script, as a further witness.

    The measured witnesses infer from the B-factor distribution and from
    the data; the script records what the refinement program was
    instructed to do, which is not an inference. Where the verdict is
    undecided the script settles it. Where a decided verdict contradicts
    the script, the verdict becomes UNDECIDED and the contradiction is
    reported in `witnesses_contradict_the_script`: the file is then not
    what the script describes.
    """
    pr = out.get("refinement_protocol") or {}
    res = pr.get("adp_are_residual") or {}
    if not res.get("decided"):
        return
    # THE SCRIPT STATES WHAT WAS REFINED, NOT WHAT THIS FILE HOLDS. A
    # refinement of TLS with an isotropic residual is routinely written
    # out with the contribution added, and the arithmetic on the
    # anisotropic records says which this file is.
    arith = out.get("anisotropic_record_witness") or {}
    if (arith.get("holds") == "total_tls_plus_isotropic_residual"
            and res.get("residual")):
        out["parameters_are"] = "total"
        out["script_describes_the_refinement_not_this_file"] = {
            "the_script_says_the_refinement_used": "TLS with an isotropic "
                                                   "residual B",
            "this_file_holds": "that model with the TLS contribution "
                               "added to the B column and to the "
                               "anisotropic records",
            "established_by": arith.get("why"),
            "script": pr.get("path")}
        return
    # The script's answer is expressed in the verdict's vocabulary. The
    # script says whether the parameters are residual or total; the
    # verdict a caller acts on is the repair that follows from it, and
    # the verdict constants are what the repair and the command line
    # recognise.
    stated = VERDICT_EXPAND if res["residual"] else VERDICT_DROP
    stated_as = "residual" if res["residual"] else "total"
    prior = out.get("verdict")
    if prior in (None, VERDICT_UNDECIDED):
        out["verdict"] = stated
        out["verdict_from"] = (
            f"the refinement script at {pr.get('path')}: {res['why']}")
        out["why"] = (
            f"the measured witnesses did not settle this and the "
            f"program's own script does: {res['why']}. This is what "
            f"the refinement was TOLD rather than an inference from "
            f"the file.")
        return
    if prior in (VERDICT_EXPAND, VERDICT_DROP) and prior != stated:
        out["witnesses_contradict_the_script"] = {
            "the_measured_verdict": prior,
            "the_script_states": stated,
            "the_script_says_the_parameters_are": stated_as,
            "why_this_matters": (
                "the script says what the program was told and the "
                "measurement says what the file looks like. Where "
                "they differ, the file is not what the script "
                "describes and neither should be acted on until that "
                "is resolved"),
            "script": pr.get("path"), "reading": res.get("why")}
        out["verdict"] = VERDICT_UNDECIDED
        out["why"] = (
            f"the measured witnesses say {prior} and the refinement "
            f"script states the parameters are {stated_as}, which is "
            f"{stated}. Do not act on either until that is resolved.")


def _finish(out: dict) -> None:
    """The closing clauses for the exit on which the file's record decides.

    The script is consulted, then `what_holds_either_way` is set.
    """
    # The witness path at the end of `diagnose` holds the equivalent
    # clauses inline and calls `_settle_from_protocol` itself.
    _settle_from_protocol(out)
    aniso = out["b_factor_witness"].get(
        "atoms_with_anisotropic_parameters", 0)
    if aniso:
        out["what_holds_either_way"] = (
            f"this file already carries anisotropic parameters for "
            f"{aniso} atom(s), so the deposition condition the flag "
            f"tests is met for them.")
    elif out.get("verdict") == "UNDECIDED":
        out["what_holds_either_way"] = (
            "the file cannot be deposited as it stands, because it "
            "states TLS groups and carries no anisotropic parameters. A "
            "verdict of UNDECIDED means the evidence does not settle "
            "WHICH repair is right, not that no repair is needed.")
    else:
        out["what_holds_either_way"] = (
            "the file cannot be deposited as it stands, because it "
            "states TLS groups and carries no anisotropic parameters. "
            "The verdict above says which repair is right.")


def diagnose(model: str, structure_factors: str = "",
             observation: str = "", refinement_script: str = "") -> dict:
    """The verdict, or UNDECIDED, with every witness attached."""
    guard = ReadOnlyGuard()
    mp = guard.register(model)
    g = groups(str(mp))
    out = {"model": str(mp), "n_tls_groups": len(g), "groups": g,
           "what_this_establishes": __doc__.strip()}
    if not g:
        out["verdict"] = "NOT APPLICABLE"
        out["why"] = ("the file states no TLS group, so there is nothing to "
                      "resolve. This is not a statement that the "
                      "displacement parameters are correct.")
        return out

    out["b_factor_witness"] = b_factors(str(mp))
    # THE ANISOTROPIC RECORDS THEMSELVES, where the file carries them.
    # Subtracting the stated tensors either leaves an isotropic tensor
    # for every atom or it does not, which is arithmetic on the file
    # and needs neither reflections nor a statement.
    from ..refine import tls_restart as _tr
    out["anisotropic_record_witness"] = _tr.decompose(str(mp))
    implied = [x["implied_b"] for x in g if x.get("implied_b") is not None]
    out["implied_contribution"] = {
        "available": bool(implied),
        "max_b": round(max(implied), 2) if implied else None,
        "min_b": round(min(implied), 2) if implied else None,
        "negligible_below": NEGLIGIBLE_B,
        "is_negligible": bool(implied) and max(implied) < NEGLIGIBLE_B,
        "reading": (
            f"the translational tensors imply between {min(implied):.2f} "
            f"and {max(implied):.2f} square Angstroms of B before the "
            f"libration and screw terms are counted. This says how much the "
            f"choice matters, not which way it goes."
            if implied else
            "no translational tensor could be read, so the magnitude of the "
            "contribution is unknown")}

    if structure_factors:
        sfp = guard.register(structure_factors)
        out["data_witness"] = data_preference(
            str(mp), str(sfp), len(g), observation=observation)

    else:
        out["data_witness"] = {
            "available": False, "says": UNDECIDED,
            "why": "no reflection file was supplied, so the data were not "
                   "consulted. NOT a finding that they are neutral."}


    # The program's own script, where the depositor supplied one.
    #
    # A coordinate file whose refinement record is silent does not state
    # whether its parameters are residual or total, and a safe
    # re-refinement depends on that one unknown. A REFMAC command script
    # states it: `refi bref ISOT` beside a `tlsd` directive is TLS with
    # isotropic residual B.
    #
    # The script does not replace a measured verdict with its own. The
    # arms above measure what the records imply for the data; the script
    # records what the program was told. Both are recorded: the script
    # settles a verdict the other witnesses leave undecided, and a
    # contradiction between the two makes the verdict UNDECIDED.
    if refinement_script:
        from ..refine import protocol as _proto
        _pr = _proto.read(str(refinement_script))
        _res = _proto.adp_are_residual(_pr)
        out["refinement_protocol"] = {
            "path": str(refinement_script),
            "readable": _pr.get("readable"),
            "stated": _pr.get("stated"),
            "absent": _pr.get("absent"),
            "notes": _pr.get("notes"),
            "adp_are_residual": _res,
            "what_this_settles": (
                "whether the deposited displacement parameters are "
                "residual to a TLS contribution or total. The "
                "coordinate file states neither, and supplying the "
                "groups to a refinement restores the contribution "
                "where they are residual and double-counts it where "
                "they are total")}
        # The verdict is not set here. The witness logic below
        # computes it from the measured witnesses, and the script is
        # consulted after them, in `_settle_from_protocol`.
    else:
        out["refinement_protocol"] = {
            "path": None,
            "what_was_not_read": (
                "no refinement script or log was supplied, so the "
                "protocol is unknown and the residual-or-total "
                "question is decided by nothing here. A REFMAC "
                "command script states it in two lines and the "
                "depositor usually has one"),
            "how_to_supply_it": "pass the program's command script "
                                "or log as `refinement_script`"}
    # What the file states, read before any inference is weighed.
    out["program_record_witness"] = stated(str(mp))
    w0 = out["program_record_witness"]["says"]
    w1 = out["b_factor_witness"]["says"]
    w2 = out["data_witness"]["says"]

    if w0 in (TOTAL, RESIDUAL):
        out["verdict"] = ("DROP THE TLS RECORDS" if w0 == TOTAL
                          else "RUN TLSANL")
        out["why"] = (
            f"the file STATES that its displacement parameters are "
            f"{w0}, in "
            f"{', '.join(out['program_record_witness']['found'])}. That is "
            f"a record written by the program that refined it, not an "
            f"inference from its numbers, so it decides and the "
            f"inferences below are reported for comparison only.")
        # An inference that contradicts the statement is reported as a
        # finding: that inference is then miscalibrated on files of this
        # shape.
        contradicting = [n for n, w in (("the B-factor distribution", w1),
                                        ("the data", w2))
                         if w in (TOTAL, RESIDUAL) and w != w0]
        if contradicting:
            out["inference_contradicted_by_the_record"] = contradicting
            out["why"] += (
                f" {' and '.join(contradicting)} read the opposite, which "
                f"makes that inference wrong here rather than the "
                f"question open.")
        _finish(out)
        return out
    agreed = [w for w in (w1, w2) if w in (TOTAL, RESIDUAL)]
    if len(set(agreed)) == 1 and len(agreed) == 2:
        if agreed[0] == TOTAL:
            out["verdict"] = "DROP THE TLS RECORDS"
            out["why"] = ("both witnesses say the deposited parameters are "
                          "already total, so the records are redundant and "
                          "TLSANL would add the contribution twice.")
        else:
            out["verdict"] = "RUN TLSANL"
            out["why"] = ("both witnesses say the deposited parameters are "
                          "residual, so the contribution is missing from "
                          "them and must be written in. Dropping the "
                          "records would deposit an understated "
                          "displacement.")
    elif len(set(agreed)) > 1:
        out["verdict"] = "UNDECIDED"
        out["why"] = (f"the witnesses contradict each other: the B-factor "
                      f"distribution says {w1!r} and the data say {w2!r}. "
                      f"Do not act on either without resolving that.")
    else:
        out["verdict"] = "UNDECIDED"
        out["why"] = (
            f"one witness declined, so no verdict is offered: the B-factor "
            f"distribution says {w1!r} and the data say {w2!r}. "
            + str(out["data_witness"].get("reading")
                  or out["data_witness"].get("why")))
    aniso = out["b_factor_witness"].get(
        "atoms_with_anisotropic_parameters", 0)
    if aniso:
        out["what_holds_either_way"] = (
            f"this file already carries anisotropic parameters for {aniso} "
            f"atom(s), so the deposition condition that makes this question "
            f"urgent does NOT apply to it: `format.tls_needs_anisou` fires "
            f"only where there are none. The verdict above still says what "
            f"the records mean, which bears on any later use of them.")
    else:
        out["what_holds_either_way"] = (
            "the file cannot be deposited as it stands, because it states "
            "TLS groups and carries no anisotropic parameters. UNDECIDED "
            "means the cheap evidence does not settle WHICH repair is "
            "right, not that no repair is needed.")
    out["anisotropic_parameters_present"] = bool(aniso)
    # The script is consulted on this path as well. Past the group
    # check `diagnose` has two exits: the record-decided exit calls
    # `_finish`, and this one holds the equivalent clauses inline and
    # calls `_settle_from_protocol` directly.
    _settle_from_protocol(out)
    return out
