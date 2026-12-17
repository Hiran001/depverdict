# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The state brief: what is true of one structure at the time of the call.

`orchestration_brief` is the static half of the orchestration surface. It
says how to drive the package and what never to do, and it says the same
thing whatever model it is asked about. This is the other half: one call,
one model, one record answering what the state of the structure is, what
has been measured, and what has not.

It is read by a language model deciding which operation to run next, so
three properties decide whether it is useful.

Complete. An operation selected on density and judged on density alone can
raise the clashscore and the rotamer outlier count while its own score
improves. So the record carries the global fit, the independent quality
measures, the validation flags, the density, what is modelled, and which
regions must not be fitted, in one object, whether or not the caller asked
for each.

Flat enough to scan. Every measurement is a node of the same shape, and
`not_measured` at the top lists by path every one that could not be made.

Unambiguous about absence. A reader cannot tell an absent field from a
zero, so there is no bare value anywhere: every measurement is either

    {"status": "MEASURED",     "value": ..., "measured_by": ...}
    {"status": "NOT MEASURED", "value": None, "reason": ...,
     "what_would_supply_it": ...}

and nothing else. A NOT MEASURED node never carries a value, and every one
of them appears in the top-level `not_measured` index with the reason, so
a reader that consults only that list still knows what the record does not
establish.

Scope. The record decides nothing and applies no operation, and it does
not say a model is good. The independent quality measures are MolProbity
run locally. On the two structures compared they agree with the wwPDB
validation service to 0.11 and 0.00 of a clashscore unit, and they are not
that service. The record is a snapshot: every number in it describes the
file at the path given, at the time in `generated`.
"""
from __future__ import annotations

import datetime
import hashlib
import math
import pathlib
import statistics
import tempfile

import gemmi

from ..diagnose import density as _density
from ..geometry import library as _library
from ..diagnose import valreport as _valreport
from ..validate import molprobity as _molprobity

# --------------------------------------------------------------- vocabulary

MEASURED = "MEASURED"
NOT_MEASURED = "NOT MEASURED"

#: The quantities an operation in this package does not optimise, which is
#: why they are the ones a decision is judged on. Declared here rather than
#: described in prose so that the record states it and a gate can read it.
#: The names are paths into this record.
JUDGING_QUANTITIES = (
    "independent_quality.clashscore",
    "independent_quality.rotamer_outlier_percent",
    "global_fit.recalculated.r_free",
)

#: What the judging quantities compare: a model before an operation against
#: the same model after it, under one protocol. They do not compare a model
#: against the archive. A recalculated R-free need not reproduce the
#: depositor's: where the file is parameterised by a TLS group the
#: recalculation does not supply, the two differ by an offset, `+0.0140` on
#: one such structure. The offset is constant across a before-and-after
#: pair and cancels. Quoted alone, the recalculated value is not the
#: depositor's number.
JUDGING_QUANTITIES_JUDGE = (
    "a before-and-after pair under one protocol, not a model against the "
    "archive")

#: The quantities this package's operations do optimise. An operation
#: scored on one of these and judged on the same one is judged by its own
#: selector, which measures technical compatibility and not benefit.
OPTIMISED_QUANTITIES = (
    "density.per_residue_fit (2mFo-DFc at the moved atoms)",
    "covalent geometry Z against the restraint library",
)

# ------------------------------------------------------------- the bars
# Every threshold this module applies is named here and printed in the
# record it produces. Each is this package's own choice, and not a
# published standard, unless its comment says otherwise.

#: An excursion in the mFo-DFc map, in sigma of that map.
UNMODELLED_SIGMA = 3.0

#: How far from a modelled atom centre a point has to be before it counts
#: as unmodelled. A lobe where an atom belongs is by construction not at a
#: modelled atom centre, so a measurement taken at atom centres cannot see
#: it. The bar sits below a covalent bond length (1.2 A against 1.33 to
#: 1.54 A for the bonds of a protein main chain) so that the position of a
#: missing bonded atom survives it, and above the radius over which a
#: modelled atom's own density dominates.
UNMODELLED_EXCLUDE_A = 1.2

#: How far from the deposited coordinates a lobe can sit and still be
#: reported. Beyond this it is bulk solvent, which is a different question.
#: The exclusion above is applied over every symmetry copy and this radius
#: is applied to the deposited copy alone, so each feature in the cell is
#: counted exactly once, beside the molecule as it was written.
UNMODELLED_NEAR_A = 5.0

#: A lobe smaller than this is a single-voxel noise spike at the grid
#: spacings in use here. Lobes below it are counted and reported as
#: discarded rather than omitted, so the denominator is visible.
UNMODELLED_MIN_VOLUME_A3 = 1.0

#: A run of this many consecutive poorly-fitting residues is a segment
#: rather than a scatter of residues. Chosen from one measured structure,
#: in which 54 of 65 residues above RSRZ 4 sat in runs of three or more.
SEGMENT_MIN_RUN = 3

#: A segment whose median B exceeds this multiple of the model median is
#: carrying disorder in its B factors.
SEGMENT_B_MULTIPLE = 2.0

#: The difference-density excursion measurement: excursions at this many
#: local standard deviations, sampled within this radius of each heavy
#: atom.
EXCURSION_SIGMA = 3.0
EXCURSION_RADIUS_A = 6.0

#: A segment carrying at least `EXCURSION_RATIO_HIGH` times its ordered
#: counterpart's excursion density has unmodelled signal. One carrying
#: `EXCURSION_RATIO_LOW` times it has less than the ordered copy, which is
#: evidence against misplacement, since a misplaced chain leaves more
#: difference density and not less. `_segment_verdict` tests the first.
EXCURSION_RATIO_HIGH = 1.5
EXCURSION_RATIO_LOW = 0.67

#: Two segments whose local map standard deviations differ by more than
#: this fraction are not comparable: a difference in excursion counts may
#: then be a difference in noise.
EXCURSION_SD_TOLERANCE = 0.2

#: The wwPDB report's own bar for a real-space outlier.
RSRZ_OUTLIER = 2.0

#: How the two segment signatures are measured, as stated in the record.
#: The B-factor signature is the segment's median B against the model
#: median. The difference-density signature is the distribution of mFo-DFc
#: excursions around the segment, not the extreme value at modelled atom
#: centres, because a lobe marking where a chain belongs cannot lie at a
#: modelled atom centre.
SEGMENT_REUSE_NOTE = (
    "the B-factor signature is the segment's median B against the model "
    "median. The difference-density signature is the distribution of "
    "mFo-DFc excursions around the segment, NOT the value at modelled "
    "atom centres, where the lobe marking where a chain belongs cannot "
    "be.")


# ------------------------------------------------------------- the shapes

def measured(value, by: str, **extra) -> dict:
    """One measurement that was made, with what made it."""
    return {"status": MEASURED, "value": value, "measured_by": by, **extra}


def not_measured(reason: str, what_would_supply_it: str | None = None,
                 **extra) -> dict:
    """One measurement that was not made, with the reason.

    `value` is present and None. A reader scanning for `value` finds a
    key in both cases, so a missing measurement cannot be mistaken for a
    zero by a reader that never looked at `status`.
    """
    assert reason, "a NOT MEASURED node without a reason is a silent gap"
    return {"status": NOT_MEASURED, "value": None, "reason": reason,
            "what_would_supply_it": what_would_supply_it, **extra}


def walk(node, path: str = "") -> list:
    """Every measurement node in a record, as (path, node) pairs."""
    out = []
    if isinstance(node, dict):
        if node.get("status") in (MEASURED, NOT_MEASURED):
            out.append((path, node))
        for k, v in node.items():
            if k in ("status", "value", "measured_by", "reason",
                     "what_would_supply_it"):
                continue
            out += walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += walk(v, f"{path}[{i}]")
    return out


def not_measured_index(record: dict) -> list:
    """Every absent measurement, by path, with its reason.

    A reader that consults only this field still knows what the record
    does not establish, so an absence is not read as a good number.
    """
    return [{"path": p, "reason": n["reason"],
             "what_would_supply_it": n.get("what_would_supply_it")}
            for p, n in walk(record) if n["status"] == NOT_MEASURED]


def headline(record: dict) -> list:
    """One line per measurement, derived from the record.

    Generated by walking the record rather than written beside it, so the
    scannable form and the structured form cannot disagree.
    """
    lines = []
    for p, n in walk(record):
        if n["status"] == MEASURED:
            v = n["value"]
            if isinstance(v, float):
                shown = f"{v:.6g}"
            elif isinstance(v, (list, dict)):
                shown = f"({len(v)} entries)"
            else:
                shown = str(v)
            lines.append(f"{p} = {shown}   [{n['measured_by']}]")
        else:
            lines.append(f"{p} = NOT MEASURED   [{n['reason']}]")
    return lines


# ------------------------------------------------------------- small parts

def _n_waters(st) -> int:
    """How many ordered waters the model carries.

    Counted by the water operation's own name set, imported rather than
    restated, so the count and the operation that acts on it agree on
    what a water is.
    """
    try:
        from ..refine.waters import WATER_NAMES
    except Exception:                                         # noqa: BLE001
        # A count that could not be taken is not a zero. Returning 0
        # would tell a branch there are no waters, so the failure is
        # raised to the caller.
        raise
    n = 0
    for ch in st[0]:
        for res in ch:
            if res.name.upper() in WATER_NAMES:
                n += 1
    return n


def _monatomic_ions(st) -> list:
    """Every one-atom residue the phase gate treats as an ion, by site.

    The definition is `orchestrate.phases._is_monatomic_ion`, so the
    ions a policy reviews and the ions the gate protects are one set: a
    residue carrying exactly one atom whose element is not C, N, O, S, H
    or D. A polyatomic ion such as sulfate is not in it.
    """
    from . import phases as _phases
    out = []
    for ch in st[0]:
        for res in ch:
            if _phases._is_monatomic_ion(res):
                out.append({"where": f"{ch.name}/{res.seqid.num}",
                            "comp": res.name,
                            "element": res[0].element.name})
    return out


def _digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while (b := fh.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:12]


def _finite(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _heavy_atoms(st) -> list:
    return [a for ch in st[0] for r in ch for a in r
            if a.element.name != "H"]


def _is_polymer_residue(res) -> bool:
    info = gemmi.find_tabulated_residue(res.name)
    return bool(info and (info.is_amino_acid() or info.is_nucleic_acid()))


def _is_water(res) -> bool:
    info = gemmi.find_tabulated_residue(res.name)
    return bool(info and info.is_water())


# ------------------------------------------------------------- global fit

def header_fit(st, model: str) -> dict:
    """R, R-free and resolution as the file states them.

    These are not measurements of the coordinates in the file. They are
    what the depositing program wrote into the header, and they do not
    move when atoms move: two models that differ only in atom positions
    carry identical header R and R-free. A header value is a statement
    about the refinement that produced the file, not evidence about the
    file's current coordinates.
    """
    refs = list(getattr(st.meta, "refinement", []) or [])
    res = _finite(getattr(st, "resolution", None)) or None
    out = {
        "what_this_is": (
            "the values the model header states. A header value is "
            "unchanged by any edit to the coordinates, so it cannot "
            "witness one."),
        "source_file": str(model),
    }
    by = "the model header, read by gemmi"
    rw = rf = None
    if refs:
        rw = _finite(getattr(refs[0], "r_work", None))
        rf = _finite(getattr(refs[0], "r_free", None))
        if res is None:
            res = _finite(getattr(refs[0], "resolution_high", None))

    # The refine category is read directly where gemmi's summary is empty.
    # gemmi fills `meta.refinement` from an mmCIF only when the refine
    # category carries `pdbx_refine_id`, so a file stating
    # `_refine.ls_R_factor_R_work` without it reports nothing through the
    # summary. Reading the tags keeps "the header states no R-work" a
    # statement about the file and not about the reader.
    tags = {"r_work": "_refine.ls_R_factor_R_work",
            "r_free": "_refine.ls_R_factor_R_free",
            "res": "_refine.ls_d_res_high"}
    from_category: dict = {}
    if rw is None or rf is None or res is None:
        try:
            from ..diagnose.tls import _coordinate_block
            block = _coordinate_block(gemmi.cif.read(str(model)))
            for key, tag in tags.items():
                v = _finite(block.find_value(tag))
                if v is not None:
                    from_category[key] = (v, tag)
        except Exception:                                     # noqa: BLE001
            # Not an mmCIF, or no such category. The absences below then
            # stand and each says what it looked for.
            from_category = {}
    source = dict.fromkeys(("r_work", "r_free", "res"), by)
    for key, (v, tag) in from_category.items():
        if key == "r_work" and rw is None:
            rw, source["r_work"] = v, f"{tag} in the model, read directly"
        elif key == "r_free" and rf is None:
            rf, source["r_free"] = v, f"{tag} in the model, read directly"
        elif key == "res" and res is None:
            res, source["res"] = v, f"{tag} in the model, read directly"

    absent = (f"neither gemmi's refinement summary nor "
              f"{tags['r_work']} / {tags['r_free']} in the file carries "
              f"it")
    supply = ("a model written by a refinement program, which records "
              "them, or the recalculated values below")
    out["r_work"] = (measured(rw, source["r_work"]) if rw is not None
                     else not_measured(f"no header R-work: {absent}", supply))
    out["r_free"] = (measured(rf, source["r_free"]) if rf is not None
                     else not_measured(f"no header R-free: {absent}", supply))
    out["r_free_minus_r_work"] = (
        measured(round(rf - rw, 4), "arithmetic on the two header values")
        if (rw is not None and rf is not None) else
        not_measured("one of the two header R values is absent, so "
                     "their difference is not defined", supply))
    out["resolution_A"] = (
        measured(res, source["res"]) if res is not None else
        not_measured(f"the model header states no resolution: neither "
                     f"gemmi's summary nor {tags['res']} carries one",
                     supply))
    return out


#: Why a recalculated R-free was not measured, as the `cause` of its NOT
#: MEASURED node, and whether the remedy is an input the depositor holds.
#: A cause not listed here, or a node without one, is not attributed to the
#: depositor.
R_FREE_CAUSES = {
    "no_restraint_dictionary": (
        True, "REFMAC stopped on a component it has no restraint "
              "dictionary for, and named it"),
    "library_description_mismatch": (
        True, "REFMAC stopped on a component whose atoms do not match its "
              "library's description of the code, and named it"),
    "no_r_free_in_the_log": (
        True, "the refinement ran and reported no R-free, which needs a "
              "free-set flag in the reflection file"),
    "covalent_link_not_described": (
        True, "the model declares a covalent link whose modifications "
              "(which atoms the bond removes) no dictionary supplied or in "
              "the library states, so it was not described and nothing ran"),
    "test_set_not_identified": (
        True, "the reflection file does not state which of its reflections "
              "are the test set"),
    "test_set_not_read": (
        False, "REFMAC's log states another test flag than the one the "
               "reflection file was written for"),
    "refinement_did_not_run": (
        False, "the zero-cycle refinement did not run, and nothing in its "
               "failure names an input the depositor holds"),
    "not_measured_by_this_run": (
        False, "the run stopped before it measured this model"),
}


def recalculated_fit(model: str, reflections: str | None,
                     work_dir: str | None = None,
                     keywords: list | None = None,
                     observation: str | None = None,
                     libin: str | None = None) -> dict:
    """R and R-free recalculated from these coordinates and this data.

    A zero-cycle REFMAC run: no coordinate moves, no B factor changes,
    and the R factors that come back describe the file as it stands
    rather than the refinement that produced it. The map coefficients it
    writes are returned too, because a map computed from an earlier
    conformation carries that conformation.
    """
    if not reflections:
        return {"what_this_is": "R and R-free computed from these "
                                "coordinates against these data",
                "r_work": not_measured(
                    "no reflection file was supplied, so nothing was "
                    "recalculated. The header values above are the "
                    "depositor's statement and are unchanged by any edit "
                    "to the coordinates",
                    "a reflection file carrying amplitudes and the free "
                    "set, passed as `reflections`"),
                "r_free": not_measured(
                    "no reflection file was supplied, so nothing was "
                    "recalculated",
                    "a reflection file carrying amplitudes and the free "
                    "set, passed as `reflections`"),
                "r_free_minus_r_work": not_measured(
                    "neither recalculated R value exists", None),
                "map_coefficients": not_measured(
                    "no reflection file was supplied, so no map "
                    "coefficients were computed", None)}

    from ..refine import refmac as _refmac

    # A plain directory rather than a TemporaryDirectory object. The map
    # coefficients this run writes are referenced by the record it goes
    # into, so the directory has to outlive this call, and a record
    # holding a live object cannot be serialised.
    made_here = False
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="depverdict_state_")
        made_here = True
    try:
        # The caller's observation choice is forwarded. A file stating
        # both amplitudes and intensities makes `refmac.run` refuse
        # rather than choose, because refining against one is a
        # different measurement from refining against the other.
        # Forwarding the caller's answer lets the decision loop measure
        # a model again after it has accepted an edit.
        #
        # The measurement runs on a model the refinement arm declines to
        # refine. `refmac.run` refuses a model carrying TLS groups or
        # anisotropic parameters, because refining it under these
        # keywords produces a different model. At zero cycles nothing is
        # refined, so the call declares itself a measurement and the
        # refusal does not apply. Such models are the ordinary output of
        # a refinement suite. Their record would otherwise carry no
        # R-free and no map coefficients, and every operation gated on
        # density would decline.
        #
        # The displacement keyword is derived from the model, so the
        # figures describe the file as it stands: see
        # `refmac.keywords_for_measurement`.
        _kw, _kw_note = _refmac.keywords_for_measurement(
            str(model), keywords)
        # A MODEL A TLS RESTART REPRODUCES IS MEASURED THROUGH IT. The
        # stated groups are then applied, so the figures include the
        # TLS contribution whether the file holds it in its atom
        # records or only in its header.
        _restart_ok = bool((_refmac.b_model_mismatch(str(model)).get(
            "restart") or {}).get("restartable"))
        if _restart_ok:
            _kw = list(keywords) if keywords else None
            _kw_note = {
                "used": "refi bref ISOT with the stated TLS groups applied",
                "derived": True,
                "why": ("the anisotropic records are the stated TLS "
                        "contribution plus an isotropic residual, so the "
                        "model is measured as TLS groups and a residual "
                        "B, which is what it was refined as")}
        # The depositor's restraint dictionary is passed to this run as
        # it is to the operations. A component the monomer library does
        # not define stops the refinement program before it computes
        # anything, so without the dictionary a model carrying a novel
        # ligand has no recalculated R, no R-free and no map
        # coefficients, and those are what every cycle is judged on.
        _read_via = None
        from ..refine import tls_restart as _tls_restart
        try:
            res = _refmac.run(str(model), str(reflections), str(work_dir),
                              keywords=_kw, ncyc=0,
                              observation=observation,
                              libin=(str(libin) if libin else None),
                              b_model_mismatch_is_accepted=not _restart_ok)
        except (_refmac.TLSRestartNotReproduced,
                _tls_restart.TLSRestartRefused) as exc:
            # THE RESTART FAILED ITS OWN CHECK, so the model is measured
            # as its atom records stand, as any model the restart is not
            # offered for is, and the record says why. A failure of that
            # run stands.
            _restart_ok = False
            _kw, _kw_note = _refmac.keywords_for_measurement(
                str(model), keywords)
            _kw_note = {**(_kw_note or {}),
                        "tls_restart_not_reproduced": str(exc)[:400]}
            res = _refmac.run(
                str(model), str(reflections),
                str(pathlib.Path(work_dir) / "as_the_records_stand"),
                keywords=_kw, ncyc=0, observation=observation,
                libin=(str(libin) if libin else None),
                b_model_mismatch_is_accepted=True)
        except Exception:                                     # noqa: BLE001
            # REFMAC'S mmCIF READER CAN REFUSE A MODEL'S ANISOTROPIC ROWS
            # ("Problem in read aniso"). The same coordinates in PDB
            # format are read in full, so the measurement is made on that
            # copy and the record names it. Any other failure stands.
            _said = _refmac.anisotropic_rows_refused(work_dir)
            if _said is None:
                raise
            res = _refmac.run(
                str(model), str(reflections),
                str(pathlib.Path(work_dir) / "pdb_format_run"),
                keywords=_kw, ncyc=0, observation=observation,
                libin=(str(libin) if libin else None),
                b_model_mismatch_is_accepted=not _restart_ok,
                pdb_format_for_refmac=True)
            _read_via = {**(res.get("read_as_pdb_format") or {}),
                         "refmac_said_on_the_mmcif": _said}
    except Exception as exc:                                  # noqa: BLE001
        why = (f"the zero-cycle refinement that recalculates them did not "
               f"run: {type(exc).__name__}: {exc}")
        supply = ("a reflection file REFMAC can read, and a working "
                  "REFMAC installation")
        # Where REFMAC stopped on a component, its own log names the
        # component, and the remedy is that component's dictionary or
        # names rather than a different reflection file. `cause` says
        # which (`R_FREE_CAUSES`), so a reader decides who can supply the
        # measurement without parsing the reason.
        _named = [dict(n) for n in
                  (getattr(exc, "no_restraint_dictionary_for", None) or ())]
        _mismatched = [dict(n) for n in
                       (getattr(exc, "library_description_mismatch_for",
                                None) or ())]
        _dictionary = {"cause": "refinement_did_not_run"}
        _remedies = []
        if _named:
            _codes = list(dict.fromkeys(n["code"] for n in _named))
            _as = list(dict.fromkeys(
                f"{n['code']} as {n['refmac_code']}" for n in _named
                if n.get("refmac_code")))
            _remedies.append(
                f"a restraint dictionary for {', '.join(_codes)}, which "
                f"REFMAC names as having none"
                + (f" (REFMAC read {', '.join(_as)}, a substitute for a "
                   f"code it cannot read)" if _as else "")
                + f": the one the model was refined with, or one generated "
                  f"from the compound's chemistry, given with --libin "
                  f"(restraint_dictionary on the server, libin from "
                  f"Python)")
            _dictionary.update(cause="no_restraint_dictionary",
                               no_restraint_dictionary_for=_codes)
        if _mismatched:
            _codes = list(dict.fromkeys(n["code"] for n in _mismatched))
            _remedies.append(
                f"atom names for {', '.join(_codes)} that match the monomer "
                f"library's description of that code (fix_ligands with "
                f"rename_atoms derives them from the CCD entry), the "
                f"correct code, or a restraint dictionary for the "
                f"component as modelled given with --libin "
                f"(restraint_dictionary on the server, libin from "
                f"Python), as REFMAC names {', '.join(_codes)} as not "
                f"matching its library")
            _dictionary["library_description_does_not_match"] = _codes
            if not _named:
                _dictionary["cause"] = "library_description_mismatch"
        # A covalent link the package could not describe: the remedy is a
        # link dictionary, named under the ligand's own code, and not a
        # different reflection file.
        if getattr(exc, "cause", None) == "covalent_link_not_described" \
                and not _named:
            _lig = list(dict.fromkeys(
                (k.get("ligand") or {}).get("code")
                for k in (getattr(exc, "links", None) or ())
                if (k.get("ligand") or {}).get("code")))
            _remedies.append(
                f"a restraint dictionary that defines the covalent link"
                + (f" to {', '.join(_lig)}" if _lig else "")
                + " with its modifications (`_chem_link` and the atoms the "
                  "bond removes), given with --libin (restraint_dictionary "
                  "on the server, libin from Python)")
            _dictionary.update(cause="covalent_link_not_described",
                               covalent_link_to=_lig)
        elif getattr(exc, "cause", None) == "refmacat_not_installed":
            supply = ("refmacat (servalcat's REFMAC wrapper, distributed "
                      "with CCP4), which the covalent-link route needs")
        if isinstance(exc, getattr(_refmac, "FreeSetsDisagree", ())):
            _remedies.append(
                "a choice between the two test sets the reflection file "
                "names, its status column's and its free-flag column's: "
                "free_set 'status' or 'flag' (--free-set with --improve "
                "or --end-to-end)")
            _dictionary["cause"] = "free_sets_differ"
        elif isinstance(exc, _refmac.TestSetNotIdentified):
            _remedies.append(
                "a reflection file that states its test set: the "
                "structure-factor file the archive returns, whose "
                "`_refln.status` marks the test set 'f', or an MTZ whose "
                "flag column the refinement reads in its own convention")
            _dictionary["cause"] = "test_set_not_identified"
        if isinstance(exc, _refmac.TestSetNotRead):
            supply = ("a REFMAC that reads the flag the reflection file was "
                      "written for; the log named in the reason states "
                      "which it read")
            _dictionary["cause"] = "test_set_not_read"
        if _remedies:
            supply = "; and ".join(_remedies)
            _dictionary["refmac_said"] = [n["refmac_said"]
                                          for n in _named + _mismatched
                                          if n.get("refmac_said")]

        # The map has a fallback. R and R-free do not.
        #
        # Where the zero-cycle refinement refuses the model, for example
        # on a component code absent from the CCD, which REFMAC stops on
        # with "New ligand has been encountered", a map is computed
        # without a refinement, from element form factors. That needs no
        # monomer library and no component definition, so the
        # density-gated protein routes still run on a model whose ligand
        # the library does not define.
        #
        # R and R-free stay NOT MEASURED. They are the judging
        # quantities: a cycle is kept or rolled back on them, and a
        # comparison with the archive rests on them. A cruder estimate
        # in their place would make every accept-or-reject decision rest
        # on a number that is not the one reported. A map is evidence
        # for choosing what to try, and R-free is the verdict; only the
        # first degrades gracefully.
        _mc = not_measured(why, supply)
        try:
            from .. import maps_from_model as _mfm
            _rep = _mfm.compute(
                str(model), str(reflections),
                str(pathlib.Path(work_dir) / "computed_maps.mtz"),
                observation_kind=(observation or "amplitude"))
            _mc = measured(
                _rep["output"],
                f"depverdict.maps_from_model, {_rep['route']}",
                note=(
                    "COMPUTED WITHOUT A REFINEMENT, because the "
                    "zero-cycle refinement refused this model: "
                    + str(exc)[:160]),
                route=_rep["route"],
                limits=_rep["limits"],
                n_reflections=_rep["n_reflections"],
                overall_scale=_rep["overall_scale"],
                what_this_does_not_say=_rep["what_this_does_not_say"])
        except Exception as exc2:                             # noqa: BLE001
            # Both routes failed, and both reasons are reported, because
            # either one alone would point a reader at the wrong remedy.
            _mc = not_measured(
                why + f". The library-free route also failed: "
                      f"{type(exc2).__name__}: {exc2}",
                supply)

        return {"what_this_is": "R and R-free computed from these "
                                "coordinates against these data",
                "r_work": not_measured(why, supply, **_dictionary),
                "r_free": not_measured(why, supply, **_dictionary),
                "r_free_minus_r_work": not_measured(why, supply,
                                                    **_dictionary),
                "map_coefficients": _mc,
                # No refinement completed, so no figure rests on a
                # test set. The reason is in `r_free`.
                "test_set": None}

    by = (f"zero-cycle REFMAC against {pathlib.Path(reflections).name}, "
          f"run by depverdict.refine.refmac")
    rw = _finite(res.get("r_final"))
    rf = _finite(res.get("rfree_final"))
    out = {"what_this_is": ("R and R-free computed from these coordinates "
                            "against these data, at zero cycles, so no "
                            "atom moved"),
           "keywords": res.get("keywords"),
           # Which displacement keyword the figures were computed under,
           # and why. `None` means the keywords were not changed, which
           # is the isotropic case. The key is present either way, so a
           # reader can tell an unchanged calculation from one that was
           # never asked.
           "displacement_keyword": _kw_note,
           # Which displacement model the figures were computed through:
           # the stated TLS groups by a restart, or the atom records as
           # they stand. Two measurements compared with each other are
           # made through the same one (`driver`, the R-free bar).
           "displacement_protocol": ("tls_restart" if _restart_ok
                                     else "as_the_atom_records_stand"),
           # The test set the figures were computed on: the deposited
           # one of a structure-factor mmCIF as
           # `refine.refmac.test_set_for_refinement` identified it,
           # whether it was rewritten into REFMAC's convention, and
           # what REFMAC's log states. None where the reflection file
           # is an MTZ, whose flag column REFMAC reads as it stands.
           # Present either way.
           "test_set": res.get("test_set"),
           # The dictionary the run was given, or None. Present either
           # way, so a figure computed with a supplied dictionary can
           # be told from one computed with the library alone.
           "restraint_dictionary": (str(libin) if libin else None),
           "run_directory": str(work_dir),
           # The file REFMAC read: the model itself, or a PDB-format copy
           # of it where its mmCIF anisotropic rows were refused
           # (`refmac.pdb_copy_for_unreadable_anisotropic_rows`). Present
           # either way.
           "read_from": (_read_via or {"path": str(model),
                                       "why": "the model as given"}),
           "run_directory_created_by_this_call": made_here,
           "run_directory_note": (
               "not removed. The map coefficients written in it are "
               "referenced by this record")}
    out["r_work"] = (measured(rw, by) if rw is not None else
                     not_measured("the refinement ran and its log carried "
                                  "no final R factor", None))
    out["r_free"] = (measured(rf, by) if rf is not None else
                     not_measured("the refinement ran and its log carried "
                                  "no final R-free. A free set column is "
                                  "needed for one",
                                  "a reflection file carrying a free-set "
                                  "flag", cause="no_r_free_in_the_log"))
    out["r_free_minus_r_work"] = (
        measured(round(rf - rw, 4), "arithmetic on the two recalculated "
                                    "values")
        if (rw is not None and rf is not None) else
        not_measured("one of the two recalculated R values is absent, so "
                     "their difference is not defined", None))
    hkl = res.get("hklout")
    out["map_coefficients"] = (
        measured(str(hkl), by) if hkl and pathlib.Path(hkl).is_file() else
        not_measured("the refinement ran and wrote no map coefficients",
                     None))
    return out


def _compare_fit(header: dict, recalc: dict) -> dict:
    """Header against recalculated, where both exist."""
    out = {"what_this_is": (
        "the header value against the recalculated one. They answer "
        "different questions: the header describes the refinement that "
        "produced the file, the recalculation describes the coordinates "
        "in it. A difference is not an error in either.")}
    for key in ("r_work", "r_free"):
        h = header.get(key, {})
        r = recalc.get(key, {})
        if h.get("status") == MEASURED and r.get("status") == MEASURED:
            out[key] = measured(round(r["value"] - h["value"], 4),
                                "recalculated minus header")
        else:
            absent = [n for n, d in (("header", h), ("recalculated", r))
                      if d.get("status") != MEASURED]
            out[key] = not_measured(
                f"the {' and '.join(absent)} value is not measured, so "
                f"there is nothing to compare", None)
    return out


# ------------------------------------------------- independent quality

def _as_count(v) -> int:
    """A count, whether the producer gave a number or the rows.

    An integer is returned as it is and a sequence by its length, so one
    call serves a producer that reports a count and one that reports the
    rows. `None`, and a value that is neither, count as 0.
    """
    if v is None:
        return 0
    if isinstance(v, int):
        return v
    try:
        return len(v)
    except TypeError:
        return 0


def standard_geometry(model: str, restraint_dictionary: str = "",
                      timeout: int = 1800,
                      rows_out: list | None = None) -> dict:
    """Bond, angle, chirality and planarity against the archive's bar.

    This is a decision input and not a judging quantity. The quantities
    in `JUDGING_QUANTITIES` judge an operation because this package's
    operations do not optimise them. Standard geometry is what the
    geometry operations do optimise, so scoring a geometry correction by
    it would make the selector and the judge one instrument, and the
    verdict would be a restatement of the intent.

    It is in the record for the other half of the decision: what needs
    doing, and what an arm gives up when it is refused. An engine that
    declines a correction because the clashscore rose can then see the
    outliers the correction would have cleared.

    NOT MEASURED, with the reason, when Phenix is unreachable or the
    model carries a component it does not know. That is not a pass: the
    geometry has been compared with nothing.

    `rows_out`, where a list is passed, receives every row at or past
    the bar, uncapped, for `local_standard_geometry` to build the
    package's own bond and angle rows from. The record itself carries
    the capped list.
    """
    from ..diagnose import archive_geometry as _ag
    try:
        r = _ag.assess(model, restraint_dictionary=restraint_dictionary,
                       timeout=timeout)
    except Exception as exc:                                  # noqa: BLE001
        return {"state": NOT_MEASURED,
                "why": f"{type(exc).__name__}: {exc}",
                "what_this_is": "standard geometry was not measured, so "
                                "nothing here is known about it"}
    # The contract is `state`. `assess()` returns one of `not_assessed`,
    # `clean` or `outliers` and writes no `usable` key: the `usable` in
    # that module describes the Phenix environment it queries. So the
    # gate here reads `state`.
    #
    # An unrecognised state is NOT MEASURED rather than a pass: a
    # verdict this consumer does not know how to read is not evidence
    # that the geometry is acceptable.
    _state = r.get("state")
    if _state in (None, "not_assessed") or _state not in ("clean",
                                                          "outliers"):
        return {"state": NOT_MEASURED,
                "why": (r.get("why")
                        or f"the assessment returned {_state!r}, which "
                           f"this consumer does not read as a "
                           f"measurement"),
                "not_assessed": r.get("not_assessed"),
                "assessment_state": _state,
                "what_this_is": "standard geometry was not measured, so "
                                "nothing here is known about it"}
    above = r.get("above_bar") or []
    near = r.get("near_bar_rows") or []
    if rows_out is not None:
        rows_out.extend(above)
    return {
        "state": MEASURED,
        "bar": r.get("bar"),
        "near_bar": r.get("near_bar"),
        "n_above_bar": len(above),
        "n_near_bar": len(near),
        # The cap of 40 rows is a display limit and decides nothing. The
        # counts below are computed over the full set, and `assess()`
        # returns the rows in molprobity's print order with no sort, so
        # which rows survive the cap depends on print order alone.
        #
        # The subset a decision needs is therefore carried uncapped. It
        # is the fixed-target rows: those are the only ones any branch
        # builds an operation from, and there is no bound on where they
        # sit in print order.
        "above_bar": above[:40],
        "above_bar_capped_at": 40,
        "above_bar_fixed_target_rows": [
            r for r in above if not r.get("conformation_dependent")],
        "above_bar_fixed_target_rows_capped_at": None,
        # `assess()` returns these two as integers rather than as lists,
        # so they are read through `_as_count`, which accepts either.
        "n_above_bar_fixed_target": _as_count(
            r.get("above_bar_fixed_target")),
        "n_above_bar_conformation_dependent": _as_count(
            r.get("above_bar_conformation_dependent")),
        "rows_unparsed": r.get("rows_unparsed"),
        "what_this_is": (
            "restraints at or above the archive's own bar for standard "
            "geometry, and the band below it the report does not show. "
            "A DECISION INPUT: it says what needs doing and what a "
            "refused arm gives up. It is NOT a judging quantity, "
            "because the geometry operations optimise it."),
    }


def independent_quality(model: str, timeout: int = 1800,
                        report: str | None = None) -> dict:
    """Clashscore and rotamer outlier per cent, run locally.

    These are the quantities no operation here optimises, which is what
    lets them judge one: a density-scored refit can raise both while
    improving every quantity it selects on. Both programs ship with
    CCP4, and `caveat` in the result states how closely they agree with
    the archive's validation report.

    The installed copy of MolProbity that runs them is chosen by
    `validate.molprobity.select`: the copy whose version agrees with the
    MolProbity version `report` states, or the fallback that module
    names. The record carries it under `molprobity_copy`, with its
    version and why it was chosen, and the contact list is run by the
    same copy.

    MolProbity being unreachable is reported as NOT MEASURED with the
    reason. It is not a pass: the model has been compared with nothing.
    """
    out = {"what_this_is": (
        "clashscore and rotamer outlier per cent from MolProbity, run on "
        "this file. These are not optimised by any operation in this "
        "package, which is what lets them judge one."),
        "is_the_judge_not_the_selector": True}
    try:
        sel = _molprobity.select(report)
    except _molprobity.MolprobityUnavailable as exc:
        avail = _molprobity.available()
        why = (f"MolProbity could not be run here, so NOTHING was "
               f"measured and this is not a pass: {avail['reason'] or exc}")
        supply = ("a CCP4 installation on PATH or discoverable by "
                  "depverdict.ccp4, which ships molprobity.clashscore and "
                  "molprobity.rotalyze")
        out["clashscore"] = not_measured(why, supply)
        out["rotamer_outlier_percent"] = not_measured(why, supply)
        out["programs"] = avail["programs"]
        return out
    try:
        m = _molprobity.measure(str(model), timeout=timeout, copy=sel)
    except Exception as exc:                                  # noqa: BLE001
        why = (f"MolProbity was found and did not produce a number: "
               f"{type(exc).__name__}: {exc}. NOTHING was measured, and "
               f"an output carrying no number is not a good number")
        out["clashscore"] = not_measured(why, None)
        out["rotamer_outlier_percent"] = not_measured(why, None)
        out["programs"] = {p: sel["programs"].get(p)
                           for p in (_molprobity.CLASHSCORE_PROG,
                                     _molprobity.ROTALYZE_PROG)}
        # The copy that was chosen and produced nothing. Not under
        # `molprobity_copy`, which names the copy behind a measurement.
        out["molprobity_copy_selected"] = _molprobity.copy_record(sel)
        return out
    out["clashscore"] = measured(m["clashscore"],
                                 m["programs"][_molprobity.CLASHSCORE_PROG],
                                 molprobity_copy=sel["label"])
    out["rotamer_outlier_percent"] = measured(
        m["rotamer_outlier_percent"], m["programs"][_molprobity.ROTALYZE_PROG],
        molprobity_copy=sel["label"])
    out["programs"] = m["programs"]
    out["molprobity_copy"] = m["molprobity_copy"]
    out["entered"] = m["entered"]
    # The contacts as well as the score: the clash route plans from
    # MolProbity's contacts on the model in hand, so the record that
    # decides whether to propose it carries them.
    out["clash_pairs"] = local_clash_pairs(str(model), timeout=timeout,
                                           copy=sel)
    out["caveat"] = (
        "these reproduce the wwPDB archive's verdict on this project's "
        "two structures to 0.11 and 0.00 of a clashscore unit. They are "
        "not that service, and the archive's `clashing pairs` is a "
        "different count from `clashscore`.")
    return out


# ------------------------------------------------ local standard geometry

#: The bar on a planar group's RMS distance from its own best-fit plane,
#: in Angstrom, past which `local_planarity` flags the group.
#:
#: The archive's rule is per atom. The wwPDB validation schema (v6.06,
#: element `plane-outlier`, type `sidechain`) flags a residue where an
#: atom lies more than six times further from the fitted plane than an
#: expected distance the wwPDB pre-calculated, and reports the group's
#: RMS deviation as `planeRMSD`. The expected distances are not published
#: there, so that rule is not reproduced here. What is reproduced is
#: where the archive's flags begin: the lowest `planeRMSD` the archive
#: printed for a flagged side-chain group over the released reports in
#: `bench/plane_outlier_floor.json`, written by
#: `bench/measure_plane_outlier_floor.py`. The report prints two
#: decimals, so the bar is that floor less half a unit of the last
#: printed digit, and a group the archive would print at the floor is
#: flagged here.
#:
#: What it cannot do: a group the archive flags below the bar is missed,
#: and a group past it that the archive's per-atom rule would not flag
#: is offered. Neither rate is measured, because a report lists only the
#: groups it flagged.
LOCAL_PLANE_RMS_BAR_A = 0.055


def _local_flag_row(r: dict, cls: str, model: str) -> dict:
    """One row of `standard_geometry`'s instrument, in a report row's shape.

    The program prints `delta` as ideal minus model, so the sign of the
    Z is the opposite of the sign of `delta`. The sigma is the printed
    one, and where it did not convert it is recovered as |delta| over
    the deviation in sigmas.
    """
    chain = str(r.get("chain") or "")
    resnum = int(r.get("resnum"))
    delta, sigmas = r.get("delta"), r.get("sigmas")
    sigma = r.get("sigma")
    if not sigma and delta and sigmas:
        sigma = round(abs(float(delta)) / float(sigmas), 4)
    sign = -1.0 if float(delta or 0.0) > 0 else 1.0
    o = {"chain": chain, "resnum": resnum, "icode": "",
         "atoms": [str(a) for a in (r.get("atoms") or [])],
         "observed": r.get("model"),
         "z": round(sign * float(sigmas), 2) if sigmas is not None else None,
         "report_mean": r.get("ideal"), "report_stdev": sigma,
         "source": "standard_geometry",
         "resname": str(r.get("resname") or "").strip().upper()}
    row = _flag_row(f"{chain}/{resnum}", o, cls, model=model)
    spans = bool(r.get("spans_residues"))
    row.update({
        "chain": chain, "seqid": resnum, "icode": "", "altloc": "",
        "conformation_dependent": bool(r.get("conformation_dependent")),
        "spans_two_residues": spans,
        "atom_residues": r.get("atom_residues"),
        "reference": (
            "the archive's target and sigma as Phenix MolProbity with the "
            "conformation-dependent library gives them on this file. They "
            "are carried as report_mean and report_stdev so that a "
            "consumer reads one row shape; they are NOT read from a "
            "validation report")})
    if spans:
        row["library_correction_applicable"] = False
        row["library_correction_not_applicable_because"] = (
            "the restraint's atoms lie in two residues, so no per-monomer "
            "restraint defines it and no single-residue correction is "
            "proposed from this row")
    return row


def local_standard_geometry(model: str, rows: list | None,
                            sg: dict) -> dict:
    """Bond and angle outlier rows on this model, in a report row's shape.

    Built from the rows `standard_geometry` measured: Phenix MolProbity
    with the conformation-dependent library, the instrument that
    reproduces the archive's targets, at the archive's bar of |Z| 5.
    Every row at or past the bar is carried, fixed-target and
    conformation-dependent alike, uncapped, because a decision is built
    from them.

    The shape is `_flag_row`'s, the one `validation_flags` writes, so a
    consumer reads one shape whichever instrument produced a row. The
    instrument's target and sigma are carried as `report_mean` and
    `report_stdev`, and `reference` on each row says where they come
    from. The program prints values to two decimals and the deviation
    to one, so `observed`, `report_mean` and `z` carry that precision.

    A restraint whose atoms lie in two residues is filed by the program
    under the last atom's residue. Such a row is carried with
    `spans_two_residues` and with `library_correction_applicable` False.

    These rows stand in for a report's only where the report did not
    supply the class, or at a residue whose report rows were set aside;
    `policy.local_geometry_stand_ins` holds that rule.

    ON NOTHING: standard geometry NOT MEASURED, or a row count that does
    not match the measurement's own, makes both classes NOT MEASURED
    with the reason, which is not a model with no outliers. Measured
    with no row past the bar is a measured zero.
    """
    by = ("depverdict.diagnose.archive_geometry.assess (Phenix MolProbity, "
          "conformation-dependent library) run on this file, at the "
          "archive's bar")
    supply = ("a reachable Phenix, and a restraint dictionary for every "
              "component the monomer library does not define")
    if not (isinstance(sg, dict) and sg.get("state") == MEASURED):
        why = ("standard geometry was not measured on this file, so no "
               "bond or angle row is listed, which is not a model with no "
               "outliers: "
               + str((sg or {}).get("why") or "the measurement gave no "
                                              "reason"))
        return {"bond": not_measured(why, supply),
                "angle": not_measured(why, supply)}
    expected = sg.get("n_above_bar")
    if rows is None or not isinstance(expected, int) \
            or len(rows) != expected:
        why = (f"standard geometry counts {expected} row(s) past the bar "
               f"and {0 if rows is None else len(rows)} were passed here, "
               f"so the rows are incomplete and none is listed. This is "
               f"not a model with no outliers")
        return {"bond": not_measured(why, supply),
                "angle": not_measured(why, supply)}
    out = {}
    for cls in ("bond", "angle"):
        items = [_local_flag_row(r, cls, model) for r in rows
                 if r.get("kind") == cls]
        out[cls] = measured(
            len(items), by,
            residues=sorted({o["where"] for o in items}),
            outliers=items, bar=sg.get("bar"),
            n_conformation_dependent=sum(
                1 for o in items if o.get("conformation_dependent")),
            n_spanning_two_residues=sum(
                1 for o in items if o.get("spans_two_residues")),
            note=("rows at or past the archive's bar on the model in "
                  "hand, measured by this package. A SELECTOR: they name "
                  "what an operation is offered and judge nothing. They "
                  "stand in for a report's rows only where no report "
                  "supplied the class or where its rows were set aside"))
    return out


def _plane_distances(points) -> list:
    """Each point's distance from the best-fit plane through all of them."""
    import numpy as _np
    m = _np.array([[p.x, p.y, p.z] for p in points])
    c = m - m.mean(axis=0)
    normal = _np.linalg.svd(c, full_matrices=False)[2][-1]
    return [float(abs(x)) for x in c @ normal]


def local_planarity(st) -> dict:
    """Side-chain and base planarity measured on this model, with no report.

    The groups are the archive's: the restraint library's planes for the
    residue with hydrogens removed, planes sharing two or more atoms
    merged into one group. They are built by
    `depverdict.geometry.fix.plane_groups`, the function the planarity
    correction measures with, so the group a row names is the group
    that correction acts on. A group is flagged where its RMS distance
    from its own best-fit plane exceeds `LOCAL_PLANE_RMS_BAR_A`, whose
    source and limits are stated there.

    Measured on standard amino acids and nucleotides, the residues the
    archive's planarity check covers. Another component is named under
    `components_not_assessed` and not measured. Each conformer is
    measured on its own.

    A row has the shape `validation_flags.plane.outliers` has, with
    `plane_type` `sidechain` and `plane_rmsd` in Angstrom, and carries
    the group's atoms, the largest single-atom distance from the plane,
    the atom at that distance and the library's esd for the group. `z`
    is None, as on a report's planarity row.

    ON NOTHING: no restraint library, or one that cannot be read, is NOT
    MEASURED with the reason, which is not a model with planar groups.
    A model with no group to measure is a measured zero whose
    `n_groups_measured` is 0.
    """
    from ..geometry import fix as _fix
    from ..geometry import measure as _measure
    supply = ("a CCP4 monomer library depverdict.geometry.library can find, "
              "for example through CLIBD_MON")
    try:
        lib_path = _library.chosen()["path"]
    except Exception as exc:                                  # noqa: BLE001
        return not_measured(
            f"no restraint library was available, so no planar group was "
            f"measured, which is not a model whose groups are planar: "
            f"{type(exc).__name__}: {str(exc)[:300]}", supply)
    assessed, not_assessed = set(), set()
    for ch in st[0]:
        for res in ch:
            name = res.name.strip().upper()
            if res.is_water():
                continue
            info = gemmi.find_tabulated_residue(name)
            if info is not None and info.is_standard() and (
                    info.is_amino_acid() or info.is_nucleic_acid()):
                assessed.add(name)
            else:
                not_assessed.add(name)
    heavy = {}
    if assessed:
        try:
            # A fresh read, so that removing the hydrogens alters no copy
            # of the library another reader holds.
            ml = gemmi.read_monomer_lib(lib_path, sorted(assessed),
                                        ignore_missing=True)
        except Exception as exc:                              # noqa: BLE001
            return not_measured(
                f"the restraint library at {lib_path} could not be read, "
                f"so no planar group was measured: {type(exc).__name__}: "
                f"{str(exc)[:300]}", supply)
        for code in sorted(assessed):
            try:
                if code not in ml.monomers:
                    continue
                comp = ml.monomers[code]
                comp.remove_hydrogens()
                heavy[code] = comp.rt
            except (KeyError, RuntimeError):
                continue
    rows, n_groups, n_conformers = [], 0, 0
    for ch in st[0]:
        for res in ch:
            code = res.name.strip().upper()
            hrt = heavy.get(code)
            if hrt is None:
                continue
            icode = (res.seqid.icode or "").strip()
            where = f"{ch.name}/{res.seqid.num}{icode}"
            for alt in _measure.conformations(res):
                at, _repeated = _measure._atoms_by_name(res, alt)
                n_conformers += 1
                for g in _fix.plane_groups(at, hrt):
                    n_groups += 1
                    rms = float(g["rms_before"])
                    if not rms > LOCAL_PLANE_RMS_BAR_A:
                        continue
                    dist = _plane_distances([at[n].pos for n in g["atoms"]])
                    worst = max(range(len(dist)), key=dist.__getitem__)
                    o = {"atoms": list(g["atoms"]), "observed": round(rms, 4),
                         "z": None, "report_mean": None,
                         "report_stdev": None, "source": "standard_geometry",
                         "resname": code, "plane_type": "sidechain",
                         "plane_rmsd": round(rms, 3), "omega": None}
                    row = _flag_row(where, o, "plane")
                    row.update({
                        "chain": ch.name, "seqid": res.seqid.num,
                        "icode": icode, "altloc": alt,
                        "max_atom_distance_A": round(dist[worst], 4),
                        "worst_atom": g["atoms"][worst],
                        "library_esd_A": g["esd"],
                        "rms_over_library_esd": (round(rms / g["esd"], 2)
                                                 if g["esd"] else None),
                        "bar_A": LOCAL_PLANE_RMS_BAR_A})
                    rows.append(row)
    return measured(
        len(rows),
        "depverdict.geometry.fix.plane_groups over the restraint library's "
        "planes, hydrogens removed and planes sharing two or more atoms "
        "merged, flagged past LOCAL_PLANE_RMS_BAR_A on the group's RMS",
        residues=sorted({r["where"] for r in rows}), outliers=rows,
        bar_A=LOCAL_PLANE_RMS_BAR_A, n_groups_measured=n_groups,
        n_conformers_measured=n_conformers,
        components_assessed=sorted(heavy),
        components_with_no_library_entry=sorted(assessed - set(heavy)),
        components_not_assessed=sorted(not_assessed),
        library_path=lib_path,
        note=("`value` counts planar groups past the bar, one per "
              "conformer, of `n_groups_measured`. A SELECTOR: it names "
              "what an operation is offered and judges nothing. The bar "
              "reproduces where the archive's flags begin and not its "
              "per-atom rule; see LOCAL_PLANE_RMS_BAR_A"))


# ------------------------------------------------- the package's own flags

def local_validation(model: str, timeout: int = 1800,
                     copy: dict | None = None) -> dict:
    """What this package's OWN evaluators flag, per residue, with no report.

    Why this is a section of its own. `validation_flags` is what a wwPDB
    report declares and is NOT MEASURED without one, so with no report
    the record named no residue at all: `independent_quality` carries
    the rotamer outlier PERCENTAGE and nothing says which side chains
    make it up. A decision needs the residues. They are measured here,
    on this file, by the same program the percentage comes from.

    It is not a report and is not written under one's name. the archive
    runs its own build of the evaluator with its own settings, so the
    two sets are compared rather than merged, and a reader of
    `validation_flags` can still tell a report's statement from a local
    measurement.

    One class is measured here: rotamer. `state_brief` adds three more
    to this section, `bond` and `angle` from `local_standard_geometry`
    and `plane` from `local_planarity`, because they are built from
    measurements the brief has already made. The local clash list and
    the local Ramachandran evaluation are not in this section, and the
    absence is stated in `not_in_this_section` rather than left as a
    missing key.

    ON NOTHING: the evaluator being unreachable, or raising, is NOT
    MEASURED with the reason. A model with no rotameric residue raises
    in the evaluator and is reported the same way: nothing was scored,
    which is not zero outliers.

    `copy` is the MolProbity copy the evaluator runs, as
    `validate.molprobity.select` returns it. `state_brief` passes the copy
    `independent_quality` measured with, so the percentage and the
    residues behind it come from one build. Without one the evaluator
    runs `molprobity.rotalyze` by name and the node names no copy.
    """
    out = {"what_this_is": (
        "per-residue flags from this package's own evaluators, run on "
        "this file with no validation report. They select what an "
        "operation is offered; they do not judge its result"),
        "is_a_selector_not_a_judge": True,
        "not_in_this_section": (
            "the local clash list (validate.molprobity.clash_pairs) and "
            "a local Ramachandran evaluation. Neither is measured here, "
            "which is not the same as either being clean")}
    try:
        from ..geometry import rotamer as _rotamer
        ev = _rotamer.evaluate(str(model),
                               **({"copy": copy} if copy else {}))
    except Exception as exc:                                  # noqa: BLE001
        out["rotamer"] = not_measured(
            f"the local rotamer evaluator did not produce a per-residue "
            f"list: {type(exc).__name__}: {str(exc)[:400]}. NOTHING was "
            f"scored, which is not zero outliers",
            "a CCP4 installation depverdict.ccp4 can enter, which ships "
            "molprobity.rotalyze, and a model carrying at least one "
            "side chain with a torsion")
        return out
    rows = ev["rows"]
    outliers = []
    for key in sorted(k for k, v in rows.items() if v["outlier"]):
        chain, seqid, icode, altloc, comp = key
        v = rows[key]
        outliers.append({
            "where": f"{chain}/{seqid}{icode}",
            "chain": chain, "seqid": seqid, "icode": icode,
            "altloc": altloc, "resname": comp,
            "score_pct": v["score_pct"],
            "chis": [c for c in v["chis"] if c is not None]})
    out["rotamer"] = measured(
        len(outliers),
        "depverdict.geometry.rotamer.evaluate (molprobity.rotalyze), "
        "entered via " + str(ev.get("ccp4_entry")),
        n_scored=len(rows),
        residues=sorted({o["where"] for o in outliers}),
        outliers=outliers,
        evaluator_version=ev.get("version"),
        molprobity_copy=(copy or {}).get("label"),
        note=("`value` counts the side chains the local evaluator calls "
              "OUTLIER, one per conformer scored, of `n_scored`. "
              "`outliers` carries one row per flagged conformer with its "
              "score and torsions. A flag here can be CORRECT: a side "
              "chain in strong density at a strained conformation is "
              "the data, and the operation offered these rows decides "
              "per residue on the density"))
    return out


# ----------------------------------------------------------- report flags

#: The flag classes a wwPDB report declares, in the order the record
#: carries them.
FLAG_CLASSES = ("ramachandran", "rotamer", "rsrz", "clash",
                "bond", "angle", "plane")


#: A residue whose atoms have moved further than this since the model the
#: report scored is no longer the residue the report describes.
REPORT_BOUND_TOLERANCE_A = 0.01


def residues_changed_since(bound_model: str, model: str,
                           tol: float = REPORT_BOUND_TOLERANCE_A) -> set:
    """`chain/num[icode]` of every residue whose atoms differ between the
    model a report scored and this one: an atom moved further than `tol`,
    or an atom or the residue is absent from one of them."""
    import gemmi as _gemmi
    a, b = (_gemmi.read_structure(str(p)) for p in (bound_model, model))

    def index(st):
        out = {}
        for ch in st[0]:
            for r in ch:
                k = f"{ch.name}/{r.seqid.num}{r.seqid.icode.strip()}"
                out[k] = {(at.name, at.altloc): at.pos for at in r}
        return out
    ia, ib = index(a), index(b)
    changed = set(ia) ^ set(ib)
    for k in set(ia) & set(ib):
        xa, xb = ia[k], ib[k]
        if set(xa) != set(xb) or any(xa[n].dist(xb[n]) > tol for n in xa):
            changed.add(k)
    return changed


def validation_flags(report_path: str | None,
                     *, model: str | None = None,
                     set_aside: set | None = None) -> dict:
    """What the validation report complains about, by class.

    With no report, every class is NOT MEASURED. An absent report is not
    a clean report, and a class a report does not assess is not a class
    it found clean.

    `model` is the coordinate file in hand, and with it every angle flag
    carries whether it is still past the report's bar. A report describes
    the model that was uploaded, and the model has usually moved by the
    time the report is read, so some of the angles it flags are already
    inside the bar and are not work to do.

    Without `model` the question is UNDECIDED and says so on the row,
    rather than defaulting to either answer. An angle that cannot be
    measured in a supplied model is also undecided, because an absent
    value is not a value inside the bar.
    """
    out = {"what_this_is": (
        "the flags a wwPDB validation report declares, by class, with "
        "the residues. A class with no entry here was not assessed, "
        "which is not the same as a class found clean."),
        "classes": list(FLAG_CLASSES)}
    if not report_path:
        why = ("no validation report was supplied. An absent report is "
               "not a clean report: nothing was assessed")
        supply = ("the val-data XML from the wwPDB validation service or "
                  "a OneDep session, passed as `report`. This package "
                  "never uploads anything and reads a file you already "
                  "have")
        for cls in FLAG_CLASSES:
            out[cls] = not_measured(why, supply)
        out["chirality"] = not_measured(why, supply)
        out["summary"] = not_measured(why, supply)
        return out

    rep = _valreport.ValidationReport(str(report_path))
    by = f"depverdict.diagnose.valreport on {pathlib.Path(report_path).name}"
    rows = rep.residues()
    geo = rep.geometry_outliers()
    pairs = rep.clash_pairs()

    def where(r):
        ic = (r.get("icode") or "").strip()
        num = r.get("resnum")
        num = int(num) if num is not None else None
        return f"{r.get('chain')}/{num}{ic}"

    # THE REPORT DESCRIBES THE MODEL IT SCORED. A row on a residue whose
    # coordinates have changed since is set aside, counted and named, so
    # the loop does not act on a description of a residue that no longer
    # exists. The classes with a local measurement take their targets from
    # it; the others wait for the next report.
    _aside = set(set_aside or ())
    if _aside:
        _n0 = (len(rows) + sum(len(v) for v in geo.values()
                               if isinstance(v, list))
               + len(pairs["pairs"]))
        rows = [r for r in rows if where(r) not in _aside]
        geo = {k: ([g for g in v if where(g) not in _aside]
                   if isinstance(v, list) else v) for k, v in geo.items()}
        for _k in ("bond", "angle", "plane", "torsion", "ring"):
            if isinstance(geo.get(_k), list):
                geo["n_" + _k] = len(geo[_k])
        pairs = {**pairs, "pairs": [
            p for p in pairs["pairs"]
            if where(p["atom_1"]) not in _aside
            and where(p["atom_2"]) not in _aside]}
        pairs["n_pairs"] = len(pairs["pairs"])
        _n1 = (len(rows) + sum(len(v) for v in geo.values()
                               if isinstance(v, list))
               + len(pairs["pairs"]))
        out["set_aside"] = {
            "n_rows": _n0 - _n1, "n_residues": len(_aside),
            "residues": sorted(_aside)[:200],
            "residues_listed": min(len(_aside), 200),
            # Uncapped, because a decision is taken from it: this
            # package's own bond, angle and plane rows stand in at exactly
            # these residues. `residues` is the display list.
            "residues_all": sorted(_aside),
            "why": ("these residues' coordinates have changed since the "
                    "model the report scored, so its rows on them describe "
                    "residues that no longer exist. Clashes and rotamers "
                    "on them are taken from this package's own "
                    "measurements, and so are bond, angle and plane rows, "
                    "from `local_validation`; the other classes wait for "
                    "the next report")}
    rama = [where(r) for r in rows if r["rama"] == "OUTLIER"]
    rota = [where(r) for r in rows if r["rota"] == "OUTLIER"]
    rsrz = [where(r) for r in rows
            if r["rsrz"] is not None and r["rsrz"] > RSRZ_OUTLIER]
    clash = [where(r) for r in rows if r["n_clashes"]]

    out["ramachandran"] = measured(
        len(rama), by, residues=sorted(rama),
        outliers=[{"where": where(r),
                   "resname": (r.get("resname") or "").strip().upper()}
                  for r in rows if r["rama"] == "OUTLIER"])
    out["rotamer"] = measured(
        len(rota), by, residues=sorted(rota),
        outliers=[{"where": where(r),
                   "resname": (r.get("resname") or "").strip().upper()}
                  for r in rows if r["rota"] == "OUTLIER"])
    rsrz_keys = [[r["chain"], int(r["resnum"])] for r in rows
                 if r["rsrz"] is not None and r["rsrz"] > RSRZ_OUTLIER
                 and r["resnum"] is not None]
    out["rsrz"] = measured(
        len(rsrz), by, residues=sorted(rsrz), residue_keys=rsrz_keys,
        bar=RSRZ_OUTLIER,
        outliers=_rsrz_outlier_rows(rows, where),
        note=("the report's own real-space outliers. A correct flag is "
              "possible: where the data is weak, the report is "
              "describing genuine disorder and driving the flag down "
              "would be cosmetic. The disordered_regions block below is "
              "what separates the two"))
    # One outlier row per residue side of each pair, carrying the atom,
    # the partner and the overlap. `clash_pairs` rebuilds every contact
    # with both atoms, the distance and the overlap magnitude. The
    # decision tree builds its rows from `outliers`, and a branch can
    # decide a clash only from a row that names its atoms, as the bond,
    # angle and plane rows below do.
    #
    # The worst overlap at a residue is the one kept, not the last one
    # seen. The row builder keys by residue, so a residue in several
    # contacts yields one row. `clashmag` is the overlap in Angstrom, so
    # the largest is the contact a depositor would address first. The
    # number of contacts at the residue travels with it, because one
    # row standing for `4` contacts is a different fact from one
    # standing for `1`.
    clash_rows: dict = {}
    for _p in pairs["pairs"]:
        # A contact within one residue is seen from one side. The two
        # sides give each partner its own row, which is right for two
        # residues and would count an intra-residue contact twice. The
        # sides are compared on the row key rather than on resnum alone,
        # so an insertion code or a second chain is not collapsed with
        # it.
        _sides = ((_p["atom_1"], _p["atom_2"]), (_p["atom_2"], _p["atom_1"]))
        if (_p["atom_1"].get("resnum") is not None
                and where(_p["atom_1"]) == where(_p["atom_2"])):
            _sides = (_sides[0],)
        for _me, _them in _sides:
            if _me.get("resnum") is None:
                continue
            _w = where(_me)
            _mag = abs(_p.get("clashmag") or 0.0)
            _prev = clash_rows.get(_w)
            if _prev is not None:
                _prev["n_contacts_at_this_residue"] += 1
                if _mag <= abs(_prev.get("clashmag") or 0.0):
                    continue
                _n_here = _prev["n_contacts_at_this_residue"]
            else:
                _n_here = 1
            clash_rows[_w] = {
                "where": _w,
                "resname": (_me.get("resname") or "").strip().upper(),
                "atoms": [_me.get("atom", "")],
                "atom": _me.get("atom", ""),
                "partner_where": where(_them) if _them.get("resnum")
                is not None else None,
                "partner_atom": _them.get("atom", ""),
                "partner_resname": (_them.get("resname") or "").strip().upper(),
                "dist": _p.get("dist"),
                "clashmag": _p.get("clashmag"),
                "cid": _p.get("cid"),
                "n_contacts_at_this_residue": _n_here}
    out["clash"] = measured(
        len(clash), by, residues=sorted(clash),
        n_pairs=pairs["n_pairs"], n_unpaired=pairs["n_unpaired"],
        outliers=[clash_rows[k] for k in sorted(clash_rows)],
        note=("`value` counts RESIDUES carrying a close contact and "
              "`n_pairs` counts the contacts themselves, rebuilt from "
              "the shared contact id. They are different numbers. "
              "`outliers` carries one row per residue side of a pair, "
              "holding the atom, the partner and the overlap; where a "
              "residue is in several contacts the row is the WORST "
              "overlap and `n_contacts_at_this_residue` says how many "
              "there were"))
    for cls, key in (("bond", "bond"), ("angle", "angle"),
                     ("plane", "plane")):
        items = geo[key]
        out[cls] = measured(
            len(items), by,
            residues=sorted({where(o) for o in items}),
            outliers=[_flag_row(where(o), o, cls, model=model)
                      for o in items])

    chir = [o for o in rep.chiral_outliers()
            if where(o) not in _aside]
    out["chirality"] = measured(
        len(chir), by, residues=sorted({where(o) for o in chir}),
        outliers=[{"where": where(o),
                   "resname": (o.get("resname") or "").strip().upper(),
                   "atom": o.get("atom"), "problem": o.get("problem")}
                  for o in chir],
        note=("the report's chirality outliers, one row per centre. "
              "Not a class the loop builds rows from: the hand at CA is "
              "measured on the file in hand under `hand.ca`, and this is "
              "the second instrument for it"))

    s = rep.summary()
    out["summary"] = measured(
        {k: s.get(k) for k in ("pdb_id", "resolution", "r_work", "r_free",
                               "clashscore", "percent_rama_outliers",
                               "percent_rota_outliers",
                               "percent_rsrz_outliers")},
        by,
        note=("the report's own entry-level figures. Its r_work and "
              "r_free are copies of the depositor's header unless the "
              "report states otherwise"))
    return out


def hand(model: str) -> dict:
    """The hand at every declared centre the package reads.

    `ligand`: every component of four or more heavy atoms that is not
    water or a standard polymer residue, against the component the model
    names there (`ligand.hand.measure`); `value` counts the components
    with an inverted centre and `sites` carries one row per component.
    `n_not_assessed` counts the components whose hand could not be read
    although their definition declares a centre, which `value` does not
    count either way.
    `ca`: the CA of every standard L residue against the sign its monomer
    library entry declares, calibrated per code (`geometry.ca_hand.
    measure`); `value` counts the residues reading the opposite sign and
    `sites` carries one row each.

    Each is NOT MEASURED with the reason where its instrument could not
    run: RDKit or the dictionary for the first, the monomer library for
    the second. That is not a pass.
    """
    out = {"what_this_is": (
        "the hand at each declared centre, against the declaration of the "
        "component the model names there. A decision input: it names the "
        "sites a hand correction is offered, and the correction is kept "
        "on the same measurement made on the model it writes")}
    try:
        from ..ligand import hand as _lh
        got = _lh.measure(model)
        out["ligand"] = measured(got["n_differ"], got["measured_by"],
                                 sites=got["rows"], n_read=got["n_read"],
                                 n_assessed=got["n_assessed"],
                                 n_not_assessed=got["n_not_assessed"])
    except Exception as exc:                                  # noqa: BLE001
        out["ligand"] = not_measured(
            f"{type(exc).__name__}: {exc}",
            "RDKit and a readable Chemical Component Dictionary")
    try:
        from ..geometry import ca_hand as _ch
        got = _ch.measure(model)
        out["ca"] = measured(got["n_inverted"], got["measured_by"],
                             sites=got["rows"],
                             n_measured=got["n_measured"],
                             calibration=got["calibration"],
                             population=got["population"],
                             n_not_measured=got["n_not_measured"])
    except Exception as exc:                                  # noqa: BLE001
        out["ca"] = not_measured(f"{type(exc).__name__}: {exc}",
                                 "a readable CCP4 monomer library")
    return out


# -------------------------------------------------------------- density

def per_residue_fit(st, maps, model_mean_b: float) -> dict:
    """How each residue sits in its own density, summarised.

    Per-residue verdicts come from `depverdict.diagnose.density.assess`,
    which is the arbiter the rest of this package already uses. Waters
    and other non-polymer residues carry no verdict, because the
    side-chain reasoning `assess` applies does not describe them. Each
    is reported by the lowest 2mFo-DFc and the lowest mFo-DFc over its
    heavy atoms, which for a monatomic ion are the values at its own
    position. `min_fofc_sigma` is None where the map file carries no
    difference coefficients.
    """
    if maps is None:
        why = ("no map coefficients were available, so no density was "
               "sampled")
        supply = ("a map-coefficient MTZ (FWT/PHWT and DELFWT/PHDELWT) "
                  "passed as `maps`, or a reflection file, from which "
                  "the zero-cycle refinement writes one")
        return {"what_this_is": "how each residue sits in its density",
                "verdicts": not_measured(why, supply),
                "worst_residues": not_measured(why, supply),
                "non_polymer": not_measured(why, supply)}

    verdicts: dict = {}
    rows = []
    others = []
    for ch in st[0]:
        for res in ch:
            if _is_polymer_residue(res):
                a = _density.assess(res, maps, model_mean_b)
                verdicts[a["verdict"]] = verdicts.get(a["verdict"], 0) + 1
                rows.append({
                    "where": f"{ch.name}/{res.seqid.num}",
                    "resname": res.name, "verdict": a["verdict"],
                    "mainchain_min_sigma": a["mainchain_min_sigma"],
                    "sidechain_min_sigma": a["sidechain_min_sigma"],
                    "worst_fofc_sigma": a["evidence"]["worst_fofc_sigma"],
                    "mean_b": a["mean_b"]})
            else:
                d = _density.residue_density(res, maps)
                mins = [x["map_2fofc_sigma"] for x in d["atoms"]]
                diffs = [x["map_fofc_sigma"] for x in d["atoms"]
                         if x["map_fofc_sigma"] is not None]
                others.append({
                    "where": f"{ch.name}/{res.seqid.num}",
                    "resname": res.name,
                    "is_water": _is_water(res),
                    "min_2fofc_sigma": min(mins) if mins else None,
                    "min_fofc_sigma": min(diffs) if diffs else None,
                    "mean_b": d["mean_b"]})

    by = f"depverdict.diagnose.density.assess against {maps.path}"
    worst = sorted(
        (r for r in rows if r["mainchain_min_sigma"] is not None),
        key=lambda r: r["mainchain_min_sigma"])[:20]
    return {
        "what_this_is": (
            "how each residue sits in its own density. These are the "
            "quantities this package's refitting operations OPTIMISE, so "
            "they select a target and cannot judge the result"),
        "verdicts": measured(verdicts, by, n_polymer_residues=len(rows),
                             bars={"ordered_at_or_above_sigma":
                                   _density.ORDERED,
                                   "weak_below_sigma": _density.WEAK,
                                   "contradicted_at_or_below_fofc_sigma":
                                   _density.NEGATIVE}),
        "worst_residues": measured(
            worst, by,
            note="the 20 weakest by main-chain minimum 2mFo-DFc"),
        "non_polymer": measured(
            others, by,
            n_waters=sum(1 for o in others if o["is_water"]),
            note=("waters and other non-polymer residues: the lowest "
                  "2mFo-DFc and the lowest mFo-DFc over each residue's "
                  "heavy atoms, in sigma")),
    }


def _mask_like(grid) -> gemmi.Int8Grid:
    m = gemmi.Int8Grid(grid.nu, grid.nv, grid.nw)
    m.set_unit_cell(grid.unit_cell)
    m.spacegroup = grid.spacegroup
    m.fill(0)
    return m


def _lobes(points: list, nu: int, nv: int, nw: int) -> list:
    """Group grid points into connected lobes, 26-connectivity, wrapped.

    Union-find over the candidate points alone. The grid is periodic, so
    neighbours are taken modulo the grid dimensions: a lobe straddling a
    cell boundary is one lobe and not two.
    """
    index = {p: i for i, p in enumerate(points)}
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    offsets = [(du, dv, dw)
               for du in (-1, 0, 1) for dv in (-1, 0, 1) for dw in (-1, 0, 1)
               if (du, dv, dw) != (0, 0, 0)]
    for p, i in index.items():
        u, v, w = p
        for du, dv, dw in offsets:
            q = ((u + du) % nu, (v + dv) % nv, (w + dw) % nw)
            j = index.get(q)
            if j is not None:
                union(i, j)
    groups: dict = {}
    for p, i in index.items():
        groups.setdefault(find(i), []).append(p)
    return list(groups.values())


def _symmetry_key(grid, point) -> tuple:
    """A grid point's identity under the crystal's own symmetry.

    One feature is one piece of evidence. A lobe in a solvent channel
    between a molecule and its own symmetry mate lies within reach of
    the deposited coordinates at more than one place in the cell, so it
    is found more than once. On one full-length structure, 12 of the 50
    strongest lobes are a second copy of another.

    The key is the smallest grid index triple over every symmetry
    operation, so two copies of one feature collapse to one entry and
    two genuinely distinct sites, including the two NCS copies of a
    site, do not: non-crystallographic symmetry is not in this group.

    Index arithmetic, because a crystallographic grid is chosen
    commensurate with its space group and the images of a grid point are
    therefore grid points.
    """
    f = grid.point_to_fractional(point)
    n = (grid.nu, grid.nv, grid.nw)
    keys = []
    for op in grid.spacegroup.operations():
        t = op.apply_to_xyz([f.x, f.y, f.z])
        keys.append(tuple(round(x * ni) % ni for x, ni in zip(t, n)))
    return min(keys)


def unmodelled_positive_density(st, maps) -> dict:
    """Positive mFo-DFc lobes that are not at a modelled atom.

    Measured away from the atoms. A lobe marking where an atom belongs
    is by construction not at a modelled atom centre, so a measurement
    that samples at atom centres cannot see one, whatever threshold it
    uses. Every point within `UNMODELLED_EXCLUDE_A` of any atom, over
    every symmetry copy, is removed before anything is counted.

    What it separates. Unmodelled positive density says an atom is
    missing. Negative density on a modelled atom, and a weak 2mFo-DFc
    value at one, say an atom is misplaced or not there at all. They call
    for different operations, and the per-residue block answers the
    second.

    Each feature is counted once. The exclusion is applied over every
    symmetry copy of the model, and the locality radius to the deposited
    copy alone, so the copies of one lobe elsewhere in the cell are not
    counted again.
    """
    # The map frame is checked here, where both the model and the map
    # are in hand. The function receives a Maps rather than building
    # one, so checking it here covers every caller.
    #
    # `maps` is None on the no-density path, which is a declared state:
    # with no map there is nothing to compare and nothing is sampled.
    if maps is not None:
        maps.assert_matches_model(st)
    import numpy as np

    if maps is None or getattr(maps, "diff", None) is None:
        why = ("no mFo-DFc difference map was available, so unmodelled "
               "density was not measured. An atom MISSING from the model "
               "is visible only there")
        if maps is not None and getattr(maps, "diff_refused", None):
            why += f". The map in this file was refused: {maps.diff_refused}"
        return {"what_this_is": "positive mFo-DFc lobes away from the model",
                "n_lobes": not_measured(
                    why, "an MTZ carrying DELFWT/PHDELWT or FOFCWT/PHFOFCWT"),
                "lobes": not_measured(why, None),
                "strongest_sigma": not_measured(why, None)}

    g = maps.diff
    if g.spacegroup is None:
        why = ("the difference map carries no space group, so the "
               "exclusion could not be applied over the symmetry copies "
               "and nothing was counted. Counting without it would call "
               "a symmetry mate's own atoms unmodelled density")
        return {"what_this_is": "positive mFo-DFc lobes away from the model",
                "n_lobes": not_measured(why, None),
                "lobes": not_measured(why, None),
                "strongest_sigma": not_measured(why, None)}
    arr = np.asarray(g.array)
    atoms = _heavy_atoms(st)

    # Exclusion, over every symmetry copy. A lobe sitting on a symmetry
    # mate's atom is modelled; it is only this asymmetric unit that does
    # not contain it.
    excl = _mask_like(g)
    for a in atoms:
        excl.set_points_around(a.pos, radius=UNMODELLED_EXCLUDE_A, value=1)
    excl.symmetrize_max()

    # Locality, to the deposited copy alone, so each feature in the cell
    # is reported once and beside the molecule as it was written.
    near = _mask_like(g)
    for a in atoms:
        near.set_points_around(a.pos, radius=UNMODELLED_NEAR_A, value=1)

    threshold = maps._dm + UNMODELLED_SIGMA * maps._ds
    mask = ((arr >= threshold) & (np.asarray(near.array) == 1)
            & (np.asarray(excl.array) == 0))
    idx = [tuple(int(x) for x in p) for p in np.argwhere(mask)]
    voxel = g.unit_cell.volume / (g.nu * g.nv * g.nw)

    groups = _lobes(idx, g.nu, g.nv, g.nw)
    ns = gemmi.NeighborSearch(st[0], st.cell, UNMODELLED_NEAR_A + 1.0)
    ns.populate()

    lobes, dropped = [], 0
    seen_keys: dict = {}
    merged = 0
    for pts in groups:
        volume = len(pts) * voxel
        if volume < UNMODELLED_MIN_VOLUME_A3:
            dropped += 1
            continue
        peak = max(pts, key=lambda p: arr[p])
        pos = g.get_position(*peak)
        sigma = (float(arr[peak]) - maps._dm) / maps._ds
        best = None
        # ns.dist applies the periodic boundary; Position.dist does not,
        # and a mark is stored wrapped into the cell.
        for m in ns.find_atoms(pos, "\0", radius=UNMODELLED_NEAR_A):
            if m.image_idx != 0:
                continue
            d = ns.dist(pos, m.pos)
            if best is None or d < best[0]:
                cra = m.to_cra(st[0])
                best = (d, f"{cra.chain.name}/{cra.residue.seqid.num}",
                        cra.residue.name, cra.atom.name, cra.atom.pos)
        # The position is reported in the model's own frame. A grid
        # position is always inside the unit cell and a deposited atom
        # need not be, so a plain distance between the two can be a
        # whole cell edge out. The peak is moved to the periodic image
        # nearest the atom it is reported beside, so that a plain
        # distance between the two is the distance in
        # `nearest_modelled`.
        shown = (st.cell.find_nearest_pbc_position(best[4], pos, 0)
                 if best else pos)
        # One feature, one entry. A lobe found again as a symmetry copy
        # of one already recorded is folded into it, and the copy's own
        # contact is kept so that a feature sitting at a crystal contact
        # still shows both partners.
        contact = ({"distance_A": round(best[0], 2), "where": best[1],
                    "resname": best[2], "atom": best[3]} if best else None)
        here = [round(shown.x, 2), round(shown.y, 2), round(shown.z, 2)]
        key = _symmetry_key(g, g.get_point(*peak))
        if key in seen_keys:
            merged += 1
            prior = lobes[seen_keys[key]]
            copies = prior.setdefault("symmetry_copies", [])
            closer = (contact is not None
                      and (prior["nearest_modelled"] is None
                           or contact["distance_A"]
                           < prior["nearest_modelled"]["distance_A"]))
            if closer:
                # The tightest contact is the one reported, and the one
                # it displaces is kept beside it.
                copies.append(prior["nearest_modelled"])
                prior["nearest_modelled"] = contact
                prior["position"] = here
            else:
                copies.append(contact)
            continue
        seen_keys[key] = len(lobes)
        lobes.append({
            "peak_sigma": round(sigma, 2),
            "volume_A3": round(volume, 1),
            "n_points": len(pts),
            "position": here,
            "position_frame": ("the periodic image nearest the atom in "
                               "`nearest_modelled`, so it is in the "
                               "model's frame and not necessarily inside "
                               "the unit cell"),
            "nearest_modelled": contact})
    lobes.sort(key=lambda r: -r["peak_sigma"])

    by = (f"mFo-DFc from {maps.path}, thresholded at {UNMODELLED_SIGMA} "
          f"sigma, excluded within {UNMODELLED_EXCLUDE_A} A of any atom "
          f"over every symmetry copy, kept within {UNMODELLED_NEAR_A} A "
          f"of the deposited copy, and de-duplicated on the crystal's "
          f"own symmetry so one feature is one entry")
    peaks = [r["peak_sigma"] for r in lobes]
    bands = {f"at_or_above_{b}_sigma": sum(1 for x in peaks if x >= b)
             for b in (3, 4, 5, 6, 8)}
    return {
        "what_this_is": (
            "positive mFo-DFc lobes that are NOT at a modelled atom. "
            "This is the measurement that says an atom is MISSING. A "
            "weak or negative value AT an atom says it is misplaced, "
            "which is a different question answered above."),
        "bars": {"sigma": UNMODELLED_SIGMA,
                 "exclude_within_A": UNMODELLED_EXCLUDE_A,
                 "keep_within_A_of_deposited_copy": UNMODELLED_NEAR_A,
                 "minimum_volume_A3": UNMODELLED_MIN_VOLUME_A3,
                 "these_bars_are": "this project's, not published"},
        "n_lobes": measured(len(lobes), by, by_strength=bands,
                            symmetry_copies_merged=merged,
                            lobes_below_minimum_volume_discarded=dropped,
                            grid_points_above_threshold_kept=len(idx),
                            voxel_volume_A3=round(voxel, 3)),
        "strongest_sigma": (
            measured(max(peaks), by) if peaks else
            measured(None, by,
                     note=("no lobe passed the bars. That is a measured "
                           "absence of unmodelled density at this "
                           "threshold, not an absence of anything else"))),
        "lobes": measured(lobes[:50], by,
                          note=("the 50 strongest by peak sigma; `n_lobes` "
                                "is the total")),
    }


# ---------------------------------------------------------- what is modelled

#: How far past the sum of two covalent radii a declared covalent or
#: disulfide link's atoms may sit and still be read as bonded, in
#: Angstrom. Generous: a strained or badly refined bond is not what this
#: is for. It separates a bond from a record that names the wrong atom,
#: which is several Angstrom out.
DECLARED_LINK_SLACK_A = 0.6
#: A metal and an atom coordinating it are declared at coordination
#: distances, which are longer than a covalent bond and depend on the
#: metal: a transition metal sits near 2 A from its ligands and an
#: alkali ion past 3. Up to the first figure a declared contact is read
#: as bonded.
DECLARED_METAL_LINK_NORMAL_A = 3.2
#: Past the second figure a declared contact is not a contact of any
#: metal, and that is the only case counted as not bonded. Between the two
#: it is reported as `long` and is not counted. This measurement finds a
#: record naming the wrong atom, which is several Angstrom out. It does
#: not judge a coordination distance, which is a different question with
#: a different answer per element.
DECLARED_METAL_LINK_MAX_A = 4.0


def _conformers_named(st, address) -> list:
    """Every modelled conformer of the atom a link address names.

    A link record often states no alternate location while the residue
    it names is modelled in two conformations. A lookup for the one atom
    with no alternate location would then find none, and the record
    would read as naming an absent atom on a correct model. So every
    conformer is returned, restricted to the stated alternate location
    only where the record states one.
    """
    want_alt = (address.altloc or "").strip("\x00 ")
    out = []
    for chain in st[0]:
        if chain.name != address.chain_name:
            continue
        for res in chain:
            if res.seqid.num != address.res_id.seqid.num:
                continue
            if (res.seqid.icode or " ").strip() != (
                    address.res_id.seqid.icode or " ").strip():
                continue
            if address.res_id.name and res.name != address.res_id.name:
                continue
            for atom in res:
                if atom.name != address.atom_name:
                    continue
                alt = (atom.altloc or "").strip("\x00 ")
                if want_alt and alt and alt != want_alt:
                    continue
                out.append(atom)
    return out


def declared_links(st, model: str,
                   covalent_ids=frozenset()) -> dict:
    """How many links the model declares between atoms that are not bonded.

    A link record is an instruction to a refinement program: it
    restrains the two atoms the record names to a bond length. Where the
    record names the wrong atom, which is what a rename that does not
    reach the record leaves behind, the program pulls that atom toward
    its partner and leaves the real bond unrestrained, and the result
    reads as a property of the refinement.

    The value is the number not bonded, which is the quantity a decision
    turns on. A link whose named atom is not in the residue at all
    counts, because it restrains nothing and declares a bond the model
    does not carry. The distance is taken to the nearest image the
    record allows, so a link to a symmetry mate is measured as one.

    Covalent, disulfide and metal-coordination links are read. A
    hydrogen bond is not a bond a refinement restrains to a length and
    is not counted either way.

    `covalent_ids` names links, by `_struct_conn.id`, to read as
    covalent where the coordinate reader returns them with no type.
    gemmi types `covale_base`, `covale_phosphate` and `covale_sugar`
    as unknown although the PDBx dictionary defines each as a
    covalent link, so a caller holding the file's own `conn_type_id`
    passes those ids. Empty by default, which reads only the kinds
    gemmi types.

    Each row carries the record's identifier as `id`, and a row read
    as `atom absent` names the partner or partners not found as
    `absent`.
    """
    import gemmi
    by = f"gemmi over {pathlib.Path(model).name}, from its declared links"
    kinds = {gemmi.ConnectionType.Covale: "covalent",
             gemmi.ConnectionType.Disulf: "disulfide",
             gemmi.ConnectionType.MetalC: "metal coordination"}
    rows, n_read, n_not = [], 0, 0
    for c in st.connections:
        kind = kinds.get(c.type)
        if (kind is None and c.type == gemmi.ConnectionType.Unknown
                and c.name in covalent_ids):
            kind = "covalent"
        if kind is None:
            continue
        n_read += 1
        ends = [f"{p.chain_name}/{p.res_id.name}{p.res_id.seqid.num}/"
                f"{p.atom_name}" for p in (c.partner1, c.partner2)]
        name = f"{ends[0]} to {ends[1]}"
        first = _conformers_named(st, c.partner1)
        second = _conformers_named(st, c.partner2)
        if not first or not second:
            n_not += 1
            rows.append({"link": name, "id": c.name, "type": kind,
                         "distance_A": None, "bonded": False,
                         "reading": "atom absent",
                         "absent": [e for e, got in
                                    zip(ends, (first, second))
                                    if not got],
                         "why": "an atom the record names is not in the "
                                "residue it names, in any conformer"})
            continue
        # The closest pair over every conformer: a link is a bond if any
        # conformer of one atom is bonded to any conformer of the other.
        d = None
        for a1 in first:
            for a2 in second:
                try:
                    here = st.cell.find_nearest_image(
                        a1.pos, a2.pos, c.asu).dist()
                except Exception:                             # noqa: BLE001
                    here = a1.pos.dist(a2.pos)
                if d is None or here < d:
                    d, pair = here, (a1, a2)
        a1, a2 = pair
        bar = (a1.element.covalent_r + a2.element.covalent_r
               + DECLARED_LINK_SLACK_A)
        reading = "bonded" if d <= bar else "not bonded"
        if c.type == gemmi.ConnectionType.MetalC:
            normal = max(bar, DECLARED_METAL_LINK_NORMAL_A)
            bar = DECLARED_METAL_LINK_MAX_A
            reading = ("bonded" if d <= normal else
                       "long" if d <= bar else "not bonded")
        bonded = reading != "not bonded"
        if not bonded:
            n_not += 1
        rows.append({"link": name, "id": c.name, "type": kind,
                     "distance_A": round(d, 3), "bonded": bonded,
                     "reading": reading, "bar_A": round(bar, 3),
                     "conformers_measured": [len(first), len(second)]})
    return measured(
        n_not, by, n_links_read=n_read, rows=rows,
        note=("links declared between two atoms that are not bonded "
              "distance apart, or naming an atom that is absent. A "
              "refinement restrains each declared pair to a bond length"))


def what_is_modelled(st, model: str) -> dict:
    """Waters, ligands, alternate conformations, and the B-factor model."""
    waters, ligands, altloc_atoms = 0, {}, 0
    altloc_residues = 0
    altloc_ids: set = set()
    polymer = 0
    aniso = 0
    atoms = 0
    for ch in st[0]:
        for res in ch:
            if _is_water(res):
                waters += 1
            elif _is_polymer_residue(res):
                polymer += 1
            else:
                ligands[res.name] = ligands.get(res.name, 0) + 1
            # A blank alternate-location indicator is '\0', not '', and
            # it is truthy. The test is therefore membership in
            # ("", "\0") rather than `if a.altloc`, which would call
            # every atom in the file an alternate conformer.
            locs = {a.altloc for a in res if a.altloc not in ("", "\0")}
            if locs:
                altloc_residues += 1
                altloc_ids.update(locs)
            for a in res:
                atoms += 1
                if a.altloc not in ("", "\0"):
                    altloc_atoms += 1
                if a.aniso.nonzero():
                    aniso += 1

    by = f"gemmi over {pathlib.Path(model).name}"
    out = {"what_this_is": "what the file contains, by class",
           "polymer_residues": measured(polymer, by),
           "waters": measured(waters, by),
           "ligands": measured(ligands, by,
                               n_instances=sum(ligands.values()),
                               note=("non-polymer, non-water residues by "
                                     "component id")),
           "alternate_conformations": measured(
               altloc_residues, by, n_atoms_with_altloc=altloc_atoms,
               indicators=sorted(altloc_ids),
               note=("residues carrying more than one conformer. An "
                     "operation that moves one conformer and not the "
                     "other changes what the pair means")),
           "heavy_atoms": measured(
               atoms, by,
               note=("hydrogens are removed before anything here is "
                     "counted or measured, so this is below the atom "
                     "count the file states")),
           "b_factor_model": measured(
               "anisotropic" if aniso == atoms and atoms else
               ("isotropic" if aniso == 0 else "mixed"),
               by, n_atoms_anisotropic=aniso, n_atoms=atoms)}

    # TLS records. An mmCIF carries them as a category; a PDB carries
    # them in REMARK 3, which is not read here. The distinction matters:
    # a file that states TLS and carries no anisotropic parameters is
    # refused by the wwPDB validation service.
    try:
        from ..diagnose import tls as _tls
        groups = _tls.groups(str(model))
        out["tls_records"] = measured(
            len(groups), f"depverdict.diagnose.tls.groups over "
                         f"{pathlib.Path(model).name}",
            groups=groups,
            note=("TLS group definitions in the file. A file stating TLS "
                  "with no anisotropic parameters is refused by the "
                  "wwPDB validation service"))
    except Exception as exc:                                  # noqa: BLE001
        out["tls_records"] = not_measured(
            f"the file's TLS records could not be read: "
            f"{type(exc).__name__}: {exc}. Absence of a reading is not "
            f"absence of TLS",
            "an mmCIF coordinate file, where TLS is a category this can "
            "parse. REMARK 3 in a PDB file is not read here")
    # WHETHER A TLS REFINEMENT CAN BE RESTARTED FROM THIS FILE, decided
    # from its anisotropic records and stated tensors. A branch reads
    # this to know that a refinement here reproduces the model's own
    # displacement treatment rather than discarding it.
    try:
        from ..refine import tls_restart as _tr
        out["b_factor_model"]["tls_restart"] = _tr.decompose(str(model))
    except Exception as exc:                                  # noqa: BLE001
        out["b_factor_model"]["tls_restart"] = {
            "decided": False, "restartable": False,
            "why": (f"the restart check could not run: "
                    f"{type(exc).__name__}: {exc}")}
    try:
        from ..diagnose import tls as _tls
        said = _tls.stated(str(model))
        out["b_factors_stated_as"] = measured(
            said.get("says"), "the file's own refinement record",
            found_in=said.get("found"), why=said.get("why"),
            note=("whether the deposited B factors are RESIDUAL or TOTAL. "
                  "Seeding a TLS refinement with totals adds the TLS "
                  "contribution twice"))
    except Exception as exc:                                  # noqa: BLE001
        out["b_factors_stated_as"] = not_measured(
            f"the file's refinement record could not be read: "
            f"{type(exc).__name__}: {exc}", None)
    try:
        out["declared_links_not_bonded"] = declared_links(st, model)
    except Exception as exc:                                  # noqa: BLE001
        out["declared_links_not_bonded"] = not_measured(
            f"the model's declared links could not be read: "
            f"{type(exc).__name__}: {exc}", None)
    return out


# ------------------------------------------------------ disordered regions

def _excursion_profile(maps, atoms) -> dict:
    """Excursion counts in the difference map around these atoms.

    The mFo-DFc map is sampled within `EXCURSION_RADIUS_A` of each heavy
    atom, the local mean and standard deviation of those values are
    taken, and points past `EXCURSION_SIGMA` of that local scale are
    counted in each direction. The local sd is reported so that a
    difference in counts cannot be mistaken for a difference in noise.

    The distribution is used rather than the maximum: a single extreme
    value can decide a segment in the opposite sense to the
    distribution around it.
    """
    import numpy as np

    g = maps.diff
    mask = _mask_like(g)
    for a in atoms:
        mask.set_points_around(a.pos, radius=EXCURSION_RADIUS_A, value=1)
    sel = np.asarray(g.array)[np.asarray(mask.array) == 1]
    if sel.size < 2:
        return {"n_points": int(sel.size), "local_sd": None,
                "pos_per_1000": None, "neg_per_1000": None}
    mu, sd = float(sel.mean()), float(sel.std())
    if not (sd > 0):
        return {"n_points": int(sel.size), "local_sd": 0.0,
                "pos_per_1000": None, "neg_per_1000": None,
                "note": "the sampled region has no variance, so there is "
                        "no local scale to count excursions against"}
    z = (sel - mu) / sd
    pos = int((z >= EXCURSION_SIGMA).sum())
    neg = int((z <= -EXCURSION_SIGMA).sum())
    return {"n_points": int(sel.size), "local_sd": round(sd, 4),
            "pos": pos, "neg": neg,
            "pos_per_1000": round(pos / sel.size * 1000, 2),
            "neg_per_1000": round(neg / sel.size * 1000, 2)}


def _segment_verdict(hot: bool, seg: dict, ref: dict | None,
                     median_b: float, model_median_b: float) -> tuple:
    """MOBILE, MISPLACED or neither, from the two signatures.

      MISPLACED  the chain is there and built wrong. Ordinary B factors,
                 more unmodelled difference density than the ordered copy.
                 Rebuild it.
      MOBILE     genuinely disordered. High B, and no more difference
                 density than the ordered copy. Not to be fitted:
                 modelling order that was not observed is the outcome a
                 deposition check exists to prevent, and the segment's
                 validation flags are correct.

    The remaining returns are UNDECIDED where a signature is absent, NOT
    COMPARABLE where the local map standard deviations differ by more
    than `EXCURSION_SD_TOLERANCE`, BOTH SIGNATURES and NEITHER SIGNATURE.
    """
    if not model_median_b:
        return ("UNDECIDED",
                "the model's median B factor is zero, so a segment's B "
                "cannot be compared against it and the first signature "
                "is absent")
    b_txt = (f"median B {median_b:.1f} against a model median of "
             f"{model_median_b:.1f}, a factor of "
             f"{median_b / model_median_b:.2f}")
    if ref is None:
        return ("UNDECIDED",
                f"{b_txt}. No segment of the same residue range exists in "
                f"another chain, so there is nothing to compare the "
                f"difference density against and the second signature is "
                f"absent")
    if seg.get("pos_per_1000") is None or ref.get("pos_per_1000") is None:
        return ("UNDECIDED",
                f"{b_txt}. The excursion measurement could not be made on "
                f"one of the two segments, so the second signature is "
                f"absent")
    tot_s = seg["pos_per_1000"] + seg["neg_per_1000"]
    tot_r = ref["pos_per_1000"] + ref["neg_per_1000"]
    ratio = tot_s / tot_r if tot_r else float("inf")
    sd_ratio = (seg["local_sd"] / ref["local_sd"]
                if ref.get("local_sd") else float("inf"))
    d_txt = (f"excursion density {ratio:.2f}x the reference copy's at "
             f"{sd_ratio:.2f}x its local sd")
    if abs(sd_ratio - 1.0) > EXCURSION_SD_TOLERANCE:
        return ("NOT COMPARABLE",
                f"{b_txt}, and {d_txt}: the local map standard deviations "
                f"differ by more than {EXCURSION_SD_TOLERANCE:.0%}, so a "
                f"difference in excursion counts may be a difference in "
                f"noise")
    strong = ratio >= EXCURSION_RATIO_HIGH
    if hot and not strong:
        return ("MOBILE",
                f"{b_txt}, and {d_txt}: high B and no unmodelled signal "
                f"beyond the ordered copy's. A misplaced chain leaves "
                f"MORE difference density, not less. Do not fit this "
                f"segment: its real-space flags are describing the data")
    if strong and not hot:
        return ("MISPLACED",
                f"{b_txt}, and {d_txt}: unmodelled signal is present and "
                f"the B factors are ordinary, so the chain is there and "
                f"is built wrong")
    if hot and strong:
        return ("BOTH SIGNATURES",
                f"{b_txt}, and {d_txt}: high B AND more difference "
                f"density, so these two tests do not separate this "
                f"segment")
    return ("NEITHER SIGNATURE",
            f"{b_txt}, and {d_txt}: the segment fits badly for a reason "
            f"neither test names")


def disordered_regions(st, maps, report_path: str | None,
                       poor_from_report: dict | None = None) -> dict:
    """Contiguous runs of poorly-fitting residues, and what to do there.

    This is part of the state brief because a mobile segment must not be
    the target of a fitting operation, and an orchestrator that cannot
    see such segments will aim at them. On one full-length structure, 54
    of the 65 residues above RSRZ 4 sat in four runs of one chain, every
    one of them at two to three times the model median B.
    """
    # The map frame is checked where the model and the map are both in
    # hand, as in `unmodelled_positive_density`: this receives a Maps
    # rather than building one, so the check here stops another
    # crystal's coefficients being sampled.
    if maps is not None:
        maps.assert_matches_model(st)
    out = {"what_this_is": (
        "runs of consecutive poorly-fitting residues, with the B factor "
        "against the model median and the difference-density excursion "
        "against the ordered copy. A MOBILE segment must not be the "
        "target of a fitting operation"),
        "bars": {"minimum_run": SEGMENT_MIN_RUN,
                 "b_multiple": SEGMENT_B_MULTIPLE,
                 "excursion_sigma": EXCURSION_SIGMA,
                 "excursion_radius_A": EXCURSION_RADIUS_A,
                 "excursion_ratio_high": EXCURSION_RATIO_HIGH,
                 "excursion_sd_tolerance": EXCURSION_SD_TOLERANCE,
                 "these_bars_are": "this project's, not published"},
        "reuses": SEGMENT_REUSE_NOTE}

    # Which residues count as poorly fitting, with the source named in
    # the record. The report's RSRZ is the archive's measurement and is
    # preferred; without one, the local 2mFo-DFc at main-chain atoms is
    # used and is a different quantity.
    polymer_keys = {(ch.name, res.seqid.num) for ch in st[0]
                    for res in ch if _is_polymer_residue(res)}
    poor: set = set()
    if poor_from_report:
        # A run is a run of polymer chain. A report flags ligands and
        # waters by the same RSRZ, and three consecutively numbered
        # waters are not a disordered segment.
        poor = {k for k in poor_from_report if k in polymer_keys}
        source = (f"the validation report's RSRZ above {RSRZ_OUTLIER}, "
                  f"from {pathlib.Path(report_path).name}, restricted to "
                  f"polymer residues "
                  f"({len(poor)} of {len(poor_from_report)} flagged)")
    elif maps is not None:
        for ch in st[0]:
            for res in ch:
                if not _is_polymer_residue(res):
                    continue
                d = _density.residue_density(res, maps)
                mc = d["mainchain_min_sigma"]
                if mc is not None and mc < _density.ORDERED:
                    poor.add((ch.name, res.seqid.num))
        source = (f"local 2mFo-DFc below {_density.ORDERED} sigma at a "
                  f"main-chain atom, computed here. This is NOT the "
                  f"report's RSRZ and the two do not have to agree")
    else:
        why = ("neither a validation report nor a map was supplied, so no "
               "residue could be called poorly fitting and no segment was "
               "looked for")
        supply = ("a validation report, whose RSRZ is the archive's "
                  "measurement, or map coefficients")
        out["segments"] = not_measured(why, supply)
        out["n_segments"] = not_measured(why, supply)
        out["do_not_fit"] = not_measured(why, supply)
        return out

    # Runs of consecutive residue numbers, within one chain.
    by_chain: dict = {}
    for ch, num in poor:
        by_chain.setdefault(ch, []).append(num)
    runs = []
    for ch, nums in by_chain.items():
        nums = sorted(nums)
        start = prev = nums[0]
        for n in nums[1:]:
            if n == prev + 1:
                prev = n
                continue
            if prev - start + 1 >= SEGMENT_MIN_RUN:
                runs.append((ch, start, prev))
            start = prev = n
        if prev - start + 1 >= SEGMENT_MIN_RUN:
            runs.append((ch, start, prev))
    runs.sort()

    heavy = _heavy_atoms(st)
    model_median_b = statistics.median([a.b_iso for a in heavy]) if heavy else 0.0
    # The index holds every residue at a number. Residues that share a
    # number through insertion codes are all part of the segment: chain
    # A of 1DI0 carries 121 PHE, 121A HIS, 121B GLU and 121C SER, 55
    # heavy atoms over A/120-122, and 6 models of a 200-model cohort
    # carry such a number among polymer residues. The key stays
    # (chain, seqid.num), which keeps the run arithmetic over residue
    # numbers, and the median B and the excursion that decide MOBILE,
    # MISPLACED or UNDECIDED are computed over every atom in the span.
    index: dict = {}
    for ch in st[0]:
        for res in ch:
            index.setdefault((ch.name, res.seqid.num), []).append(res)
    chains = [c.name for c in st[0]]

    def atoms_of(ch, lo, hi):
        got = []
        for n in range(lo, hi + 1):
            for r in index.get((ch, n)) or ():
                got += [a for a in r if a.element.name != "H"]
        return got

    segments = []
    for ch, lo, hi in runs:
        seg_atoms = atoms_of(ch, lo, hi)
        if not seg_atoms:
            continue
        median_b = statistics.median([a.b_iso for a in seg_atoms])
        hot = median_b >= SEGMENT_B_MULTIPLE * model_median_b
        row = {"segment": f"{ch}/{lo}-{hi}",
               "chain": ch, "first": lo, "last": hi,
               "n_residues": hi - lo + 1,
               "n_atoms": len(seg_atoms),
               "median_b": round(median_b, 1),
               "max_b": round(max(a.b_iso for a in seg_atoms), 1),
               "model_median_b": round(model_median_b, 1),
               "b_multiple": round(median_b / model_median_b, 2)
               if model_median_b else None,
               "b_is_high": hot}
        if maps is None or getattr(maps, "diff", None) is None:
            row["verdict"] = "UNDECIDED"
            row["why"] = ("no difference map, so only the B-factor "
                          "signature was available and it cannot "
                          "separate the cases on its own")
            row["excursion"] = None
            row["reference"] = None
        else:
            prof = _excursion_profile(maps, seg_atoms)
            ref_name = next(
                (c for c in chains
                 if c != ch and atoms_of(c, lo, hi)), None)
            ref_prof = (_excursion_profile(maps, atoms_of(ref_name, lo, hi))
                        if ref_name else None)
            v, why = _segment_verdict(hot, prof, ref_prof, median_b,
                                      model_median_b)
            row["verdict"] = v
            row["why"] = why
            row["excursion"] = prof
            row["reference"] = ({"segment": f"{ref_name}/{lo}-{hi}",
                                 "excursion": ref_prof}
                                if ref_name else None)
        row["do_not_fit"] = row["verdict"] == "MOBILE"
        segments.append(row)

    by = f"depverdict.orchestrate.state, from {source}"
    out["n_segments"] = measured(len(segments), by,
                                 n_poorly_fitting_residues=len(poor),
                                 poorly_fitting_from=source)
    out["segments"] = measured(segments, by)
    out["do_not_fit"] = measured(
        [s["segment"] for s in segments if s["do_not_fit"]], by,
        note=("segments measured MOBILE. Their real-space flags are "
              "describing genuine disorder, so an operation that drove "
              "them down would be modelling order that was not observed"))
    return out


def _recalculation_caveat(modelled: dict) -> str | None:
    """The hazard that bears on a recalculated R, or None.

    The caveat names the one hazard the figure depends on. A model whose
    displacement parameters are residual is parameterised by TLS groups,
    and a recalculation that does not supply them models less
    displacement than the depositor did. On one such structure that
    moves the recalculated R-free `+0.0140` against the header, and none
    of it is about the coordinates.

    Returns None when the model declares no TLS group, so the note does
    not appear on a figure it does not bear on.
    """
    tls = modelled.get("tls_records", {})
    says = modelled.get("b_factors_stated_as", {})
    n = tls.get("value") if tls.get("status") == MEASURED else None
    stated = says.get("value") if says.get("status") == MEASURED else None
    if not n:
        return None
    base = (f"the model declares {n} TLS group(s) and the recalculation "
            f"here did not supply them, so it models less displacement "
            f"than the refinement that produced the file")
    if stated == "residual":
        return (base + ". The file states its B factors are RESIDUAL, "
                "which is the case where this matters most: the TLS "
                "contribution is missing from them entirely. A "
                "difference from the header is therefore NOT evidence "
                "about the coordinates")
    return (base + f". The file states its B factors are {stated!r}, so "
            f"how much of the displacement is missing is not settled "
            f"here. A difference from the header is not attributable to "
            f"the coordinates")


# ------------------------------------------------------------- the brief


# Whether an angle's three atoms lie across a peptide bond is decided in
# depverdict.geometry.library: by the archive's own `link` attribute where
# the row carries one, and by a name rule where it does not. A per-monomer
# table cannot define such an angle however its atom names read, so the
# lookup is told rather than left to infer it from the names.


def _still_past_the_bar(o: dict, model: str | None) -> dict:
    """Is this flagged angle still an outlier in the model in hand?

    Three states: `True` past the bar, `False` inside it, `None`
    undecided, with the reason. An angle that nothing measured is
    undecided, not "not past the bar".
    """
    if not model:
        return {"still_past_the_report_s_bar": None,
                "observed_now": None, "z_now_against_report": None,
                "not_decided_because": (
                    "no coordinate file was given, so whether this flag "
                    "still holds in the model in hand is UNDECIDED. The "
                    "report describes the model that was uploaded")}
    try:
        from ..refine.external import measure_angle, z_against_report
        from ..geometry.fix import REPORT_OUTLIER_Z
        atoms = [str(a) for a in (o.get("atoms") or [])]
        m = measure_angle(model, o.get("chain"),
                          int(float(o.get("resnum"))), atoms,
                          str(o.get("icode") or "").strip())
        if not m.get("measured"):
            return {"still_past_the_report_s_bar": None,
                    "observed_now": None, "z_now_against_report": None,
                    "not_decided_because": m.get("why")}
        z = z_against_report(m.get("value"), o.get("report_mean"),
                             o.get("report_stdev"))
        if z is None:
            return {"still_past_the_report_s_bar": None,
                    "observed_now": round(m["value"], 4),
                    "z_now_against_report": None,
                    "not_decided_because": (
                        "the report states no mean or no standard "
                        "deviation for this angle, so it cannot be "
                        "scored on the report's own scale")}
        # The bar is the row's own instrument's. The archive validates
        # standard geometry against Engh-Huber at |Z| > 5 and the MOGUL
        # family against its own distribution at |Z| > 2, and
        # `_OUTLIER_BAR_BY_SOURCE` below states which applies to a row.
        # One bar of 5.0 for every row would place inside it rows that
        # their own bar of 2.0 calls outliers, 4029 angle rows across
        # 200 released reports, and the geometry branch would find
        # nothing to correct on each. A row whose instrument is not
        # recorded keeps the standard-geometry bar, and the bar used is
        # stated on the row.
        _bar = (_OUTLIER_BAR_BY_SOURCE.get(o.get("source"))
                or REPORT_OUTLIER_Z)
        return {"still_past_the_report_s_bar": bool(abs(z) >= _bar),
                "observed_now": round(m["value"], 4),
                "z_now_against_report": round(z, 2),
                "bar": _bar,
                "bar_from": ("the row's own instrument, "
                             f"{o.get('source') or 'not recorded'}"),
                "scored_against": ("the model in hand, not the model the "
                                   "report described")}
    except Exception as exc:                                # noqa: BLE001
        return {"still_past_the_report_s_bar": None,
                "observed_now": None, "z_now_against_report": None,
                "not_decided_because": "%s: %s" % (type(exc).__name__, exc)}


#: The bar each instrument's rows are flagged at. The archive
#: validates standard geometry against Engh-Huber at |Z| > 5 and the
#: MOGUL family against its own distribution at |Z| > 2, so one bar
#: applied to both either misses real outliers or invents them.
_OUTLIER_BAR_BY_SOURCE = {"standard_geometry": 5.0, "mogul": 2.0}

#: Structures read for `_standard_polymer_residue_at`, keyed by the
#: file's resolved path, modification time and size.
_STANDARD_RESIDUE_CACHE: dict = {}


def _standard_polymer_residue_at(model, where_s: str):
    """Whether the residue at `where_s` (`CHAIN/NUMBER[ICODE]`) is a
    standard amino acid inside a polymer, by the geometry writer's own
    classification (`geometry.fix.standard_polymer_residue`), or None
    where the model cannot be read or holds no such residue.

    The policy reads this from the row and routes on it, so the policy
    and the writer classify a residue by one function.
    """
    try:
        p = pathlib.Path(str(model))
        stat = p.stat()
        key = (str(p.resolve()), stat.st_mtime_ns, stat.st_size)
    except (OSError, TypeError, ValueError):
        return None
    st = _STANDARD_RESIDUE_CACHE.get(key)
    if st is None:
        try:
            st = gemmi.read_structure(str(p))
            st.setup_entities()
        except Exception:                                     # noqa: BLE001
            return None
        _STANDARD_RESIDUE_CACHE.clear()
        _STANDARD_RESIDUE_CACHE[key] = st
    chain, _, rest = str(where_s or "").partition("/")
    i = 1 if rest[:1] == "-" else 0
    while i < len(rest) and rest[i].isdigit():
        i += 1
    try:
        num, icode = int(rest[:i]), rest[i:].strip()
    except ValueError:
        return None
    from ..geometry import fix as _fix
    for ch in st[0]:
        if ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num == num and (r.seqid.icode or "").strip() == icode:
                return bool(_fix.standard_polymer_residue(ch, r))
    return None


def _flag_row(where_s: str, o: dict, cls: str,
              model: str | None = None) -> dict:
    """One covalent-geometry flag, with what each reference says about it.

    The report's own mean and sigma are on the row and the restraint
    library's ideal is a per-type lookup, so both references are
    carried. From them comes the quantity that predicts whether a
    correction clears the flag:

        ceiling = (library_ideal - report_mean) / report_stdev

    the report's own Z for an angle sitting exactly on the library's
    ideal. An operation moves toward that ideal, so this is the best case
    it can reach, and a correction whose ceiling is still an outlier
    cannot clear the flag however well it is applied.

    No restraint manager is built. The lookup reads the component's own
    table, which costs a dictionary read rather than a model process, so
    the cost of a state brief does not rise by an order of magnitude.

    `library` carries a reason wherever there is no value, and the
    reasons differ: a link angle is one the library defines elsewhere, a
    missing component is one it says nothing about at all.
    """
    # The instrument is carried on the row, because the two that produce
    # these rows validate against different references at different
    # bars. `bond-outlier` and `angle-outlier` are standard geometry
    # against Engh-Huber at |Z| > 5; the `mog-*` family is MOGUL against
    # its own distribution at |Z| > 2. The producer puts them in one
    # class and tags every row. The tag is kept so that a consumer
    # applies the right bar and a MOGUL row does not drive a correction
    # toward the restraint library's ideal, which is not MOGUL's
    # reference.
    #
    # On one released report: `angle` is 87 rows, 43 standard geometry
    # and 44 MOGUL; `bond` is 22 rows, all MOGUL.
    _source = o.get("source") or "unknown"
    row = {"where": where_s, "atoms": o.get("atoms"),
           "observed": o.get("observed"), "z": o.get("z"),
           "report_mean": o.get("report_mean"),
           "report_stdev": o.get("report_stdev"),
           "source": _source,
           # The bar that applies to this row, from its own instrument.
           # Stated on the row so that a consumer does not apply one
           # read from somewhere else.
           "outlier_bar_abs_z": _OUTLIER_BAR_BY_SOURCE.get(_source),
           # Whether a restraint-library correction applies. An
           # operation that moves a value toward Engh-Huber's ideal
           # asserts that Engh-Huber is the reference. For a MOGUL row
           # it is not, so the row is reported and no library
           # correction is proposed from it.
           "library_correction_applicable": _source == "standard_geometry"}
    # The component, and for a plane the report's statement of which
    # plane it measured, so a decision can tell a protein side chain
    # from a ligand and a side-chain plane from the peptide plane.
    row["resname"] = o.get("resname")
    # The geometry writer's classification of the residue, which the
    # policy routes on. Absent where no model was given for the row.
    if model is not None:
        row["standard_polymer_residue"] = _standard_polymer_residue_at(
            model, where_s)
    if cls == "plane":
        for _k in ("plane_type", "plane_rmsd", "omega"):
            row[_k] = o.get(_k)
    atoms = o.get("atoms") or []
    spans = cls == "angle" and _library.spans_a_peptide_bond(
        atoms, o.get("link"))
    row["spans_a_peptide_bond"] = bool(spans)
    if cls == "angle" and atoms:
        row.update(_still_past_the_bar(o, model))
    if cls != "angle" or not atoms:
        row["library"] = {"found": False, "why": "not_an_angle",
                          "detail": "the ceiling is computed for angles "
                                    "only; bonds and planes have their "
                                    "own references and are not read here"}
        row["ceiling_against_report"] = None
        return row
    try:
        from ..geometry.library import angle_reference, ceiling_against_report
        ref = angle_reference((o.get("resname") or "").strip().upper(),
                              atoms, spans_a_link=spans)
    except Exception as exc:                                # noqa: BLE001
        row["library"] = {"found": False, "why": "lookup_failed",
                          "detail": "%s: %s" % (type(exc).__name__, exc)}
        row["ceiling_against_report"] = None
        return row
    row["library"] = ref
    if ref.get("found"):
        row["library_ideal"] = ref["value"]
        row["library_sigma"] = ref["esd"]
        c = ceiling_against_report(ref["value"], o.get("report_mean"),
                                   o.get("report_stdev"))
        row["ceiling_against_report"] = (round(c, 3)
                                         if c is not None else None)
    else:
        row["ceiling_against_report"] = None
    return row


def local_clash_pairs(model: str, timeout: int = 1800,
                      copy: dict | None = None) -> dict:
    """The contacts MolProbity finds in this model, one row per residue side.

    The rows have the shape of `validation_flags.clash.outliers`, so a
    consumer reads one shape whichever instrument produced the row:
    `where`, `resname`, `atom`, the partner, `clashmag` in Angstrom, and
    how many contacts the residue is in. Where a residue is in several,
    the row is the worst overlap. `value` counts residues and `n_pairs`
    counts contacts.

    ON NOTHING: where the program cannot be run or its output carries no
    contact section, the node is NOT MEASURED and lists nothing, which is
    not a model with no contacts.

    This runs MolProbity's clash program once more for the contact list,
    beside the run `independent_quality` makes for the score.
    """
    try:
        got = _molprobity.clash_pairs(str(model), timeout=timeout,
                                      copy=copy)
    except Exception as exc:                                  # noqa: BLE001
        return not_measured(
            f"MolProbity's contact list could not be produced: "
            f"{type(exc).__name__}: {exc}. Nothing was listed, which is "
            f"not a model with no contacts",
            "a reachable molprobity.clashscore")
    if got.get("state") != MEASURED:
        return not_measured(
            f"MolProbity's contact list could not be read, so nothing was "
            f"listed and this is not a model with no contacts: "
            f"{got.get('why')}",
            "a reachable molprobity.clashscore whose output carries a "
            "'Bad Clashes' section")
    rows: dict = {}
    for p in got["pairs"]:
        (c1, n1, a1), (c2, n2, a2) = p["atoms_at"]
        names = list(p.get("resnames") or [
            (r.split("/", 1)[1][:3] if "/" in r else "")
            for r in p["residues"]])
        ic = list(p.get("icodes") or ["", ""])
        one, two = ((c1, f"{n1}{ic[0]}", a1, names[0]),
                    (c2, f"{n2}{ic[1]}", a2, names[1]))
        sides = ((one, two),) if p.get("intra_residue") else (
            (one, two), (two, one))
        mag = float(p["overlap"])
        for me, them in sides:
            w = f"{me[0]}/{me[1]}"
            prev = rows.get(w)
            if prev is not None:
                prev["n_contacts_at_this_residue"] += 1
                if mag <= prev["clashmag"]:
                    continue
                n_here = prev["n_contacts_at_this_residue"]
            else:
                n_here = 1
            rows[w] = {"where": w, "resname": me[3],
                       "atoms": [me[2]], "atom": me[2],
                       "partner_where": f"{them[0]}/{them[1]}",
                       "partner_atom": them[2],
                       "partner_resname": them[3],
                       "clashmag": mag,
                       "n_contacts_at_this_residue": n_here}
    return measured(
        len(rows),
        "molprobity.clashscore run on this file, read by "
        "depverdict.validate.molprobity.clash_pairs",
        residues=sorted(rows), n_pairs=got["n_pairs"],
        rows_unparsed=got.get("rows_unparsed"),
        outliers=[rows[k] for k in sorted(rows)],
        molprobity_copy=(got.get("molprobity_copy") or {}).get("label"),
        note=("the contacts in the model in hand, which a validation "
              "report describing an earlier model cannot give. `value` "
              "counts residues and `n_pairs` counts contacts. Hydrogens "
              "are MolProbity's own riding hydrogens; a residue's "
              "insertion code follows its number in `where`"))


def _rsrz_outlier_rows(rows: list, where) -> list:
    """One row per residue above the RSRZ bar, carrying the value.

    The reader returns `rsrz`, `rsr`, `rscc` and the component for every
    residue. Where a residue has more than one conformer row the highest
    RSRZ is kept, so the row a branch decides on is the worst one.
    """
    out: dict = {}
    for r in rows:
        if r["rsrz"] is None or not r["rsrz"] > RSRZ_OUTLIER \
                or r["resnum"] is None:
            continue
        w = where(r)
        prev = out.get(w)
        if prev is not None and prev["rsrz"] >= r["rsrz"]:
            continue
        out[w] = {"where": w, "chain": r["chain"],
                  "resnum": int(r["resnum"]),
                  "icode": (r.get("icode") or "").strip(),
                  "resname": (r.get("resname") or "").strip().upper(),
                  "altcode": r.get("altcode") or "",
                  "rsrz": r["rsrz"], "rsr": r.get("rsr"),
                  "rscc": r.get("rscc")}
    return [out[k] for k in sorted(out)]


#: A per-type constant is kept only where the report's own RSR is a
#: straight line in its own RSRZ: at least this many residues of the type
#: carrying both values, and at least this much of the variance explained.
#: Both are chosen in this package. Within one report RSRZ is RSR
#: normalised per type and resolution bin, so the fit is exact wherever
#: the type has enough residues.
RSR_FIT_MIN_N = 3
RSR_FIT_MIN_R2 = 0.98


def rsr_per_rsrz(report_path: str | None) -> dict:
    """RSR per unit RSRZ, by residue type, from the report's own rows.

    Within one report a type's RSR is linear in its RSRZ, and the slope
    turns a gap in RSRZ into the gap in RSR a refit is measured in. It is
    recovered by least squares and kept only where the line fits.

    `by_type` is a plain dict because a justification cites
    `rsr_per_rsrz.by_type.<TYPE>` and the path reader does not walk
    through a measurement node; whether it was measured is `assessment`.
    """
    what = ("RSR per unit RSRZ by residue type, recovered from this "
            "report's own RSR and RSRZ. It describes this report only: "
            "another resolution bin has other constants")
    supply = ("the val-data XML from the wwPDB validation service, passed "
              "as `report`")
    if not report_path:
        return {"what_this_is": what, "by_type": {},
                "assessment": not_measured(
                    "no validation report was supplied, so there is no "
                    "RSR and no RSRZ to relate", supply)}
    try:
        rows = _valreport.ValidationReport(str(report_path)).residues()
    except Exception as exc:                                  # noqa: BLE001
        return {"what_this_is": what, "by_type": {},
                "assessment": not_measured(
                    f"the report could not be read: "
                    f"{type(exc).__name__}: {exc}", supply)}
    pts: dict = {}
    for r in rows:
        if r.get("rsr") is None or r.get("rsrz") is None:
            continue
        pts.setdefault((r.get("resname") or "").strip().upper(),
                       []).append((float(r["rsrz"]), float(r["rsr"])))
    by_type, fit, not_fitted = {}, {}, {}
    for comp, pp in sorted(pts.items()):
        xs = [p[0] for p in pp]
        ys = [p[1] for p in pp]
        if len(pp) < RSR_FIT_MIN_N or len(set(xs)) < 2:
            not_fitted[comp] = (f"{len(pp)} residue(s) carry both values, "
                                f"and a line needs {RSR_FIT_MIN_N} at more "
                                f"than one RSRZ")
            continue
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        icpt = my - slope * mx
        sst = sum((y - my) ** 2 for y in ys)
        sse = sum((y - (icpt + slope * x)) ** 2 for x, y in zip(xs, ys))
        r2 = (1.0 - sse / sst) if sst else None
        fit[comp] = {"n": len(pp), "slope": round(slope, 5),
                     "r2": (round(r2, 4) if r2 is not None else None)}
        if r2 is None or r2 < RSR_FIT_MIN_R2 or slope <= 0:
            not_fitted[comp] = (f"the line explains {fit[comp]['r2']} of "
                                f"the variance at slope {fit[comp]['slope']}"
                                f", below {RSR_FIT_MIN_R2} or not rising")
            continue
        by_type[comp] = round(slope, 5)
    by = (f"least squares of the report's own RSR on its own RSRZ, per "
          f"residue type, over {pathlib.Path(report_path).name}")
    extra = {"fit": fit, "not_fitted": not_fitted,
             "bars": {"minimum_residues": RSR_FIT_MIN_N,
                      "minimum_r2": RSR_FIT_MIN_R2,
                      "these_bars_are": "chosen in this package"}}
    node = (measured(len(by_type), by, **extra) if by_type else
            not_measured("no residue type in this report carries enough "
                         "residues with both an RSR and an RSRZ for a "
                         "line to be fitted", supply, **extra))
    return {"what_this_is": what, "by_type": by_type, "assessment": node}


#: What is kept of each side-chain record: the fields a branch reads.
_SIDECHAIN_KEEP = ("comp", "altloc", "alternate_conformations_present",
                   "profile", "monotonic", "ring", "recommendation",
                   "sidechain_min_sigma", "map_read")


def sidechain_profiles(st, maps, rsrz_node) -> tuple:
    """(evidence by residue, the node that says what was measured).

    For each residue a report flags above its RSRZ bar: the per-atom
    profile in bond order, whether it decays outward, whether the side
    chain is a ring closing on the main chain, and the recommendation
    derived from those, from `depverdict.geometry.sidechain`.

    The evidence is a plain dict keyed by residue, because a
    justification cites `sidechain_evidence.<residue>...` and the path
    reader does not walk through a measurement node. The node is returned
    separately and goes under `density`.

    ON NOTHING: with no map, or no report naming a real-space outlier,
    nothing is profiled and the node is NOT MEASURED.
    """
    if maps is None:
        return {}, not_measured(
            "no map coefficients were read, so no per-atom profile was "
            "sampled",
            "map coefficients, or reflections they can be computed from")
    if not isinstance(rsrz_node, dict) \
            or rsrz_node.get("status") != MEASURED:
        return {}, not_measured(
            "no validation report named a real-space outlier, so there "
            "was no residue to profile",
            "a validation report, passed as `report`")
    from ..geometry import sidechain as _sc
    got, refused = {}, {}
    asked = rsrz_node.get("outliers") or []
    for o in asked:
        w = o.get("where")
        try:
            e = _sc.residue_evidence(
                st, maps, chain=str(o.get("chain")),
                seqid=int(o.get("resnum")),
                icode=str(o.get("icode") or ""))
        except Exception as exc:                              # noqa: BLE001
            refused[w] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        got[w] = {k: e.get(k) for k in _SIDECHAIN_KEEP}
    return got, measured(
        len(got),
        "depverdict.geometry.sidechain.residue_evidence, on the residues "
        "the report flags above its RSRZ bar",
        residues=sorted(got), refused=refused, n_asked=len(asked),
        note=("the evidence itself is at the record's top-level "
              "`sidechain_evidence`, keyed by residue, which is where the "
              "decision branches read it"))


def restraint_dictionary() -> dict:
    """Which external dictionary the library-scored quantities came from.

    A deviation scored against a restraint library is a comparison against
    one dictionary. Two CCP4 releases define different ideals and different
    sigmas, so the same model and the same validation report give different
    library Z on two machines, and a record carrying the comparison without
    the dictionary cannot be reconciled with a record from the other one.

    Read from `depverdict.geometry.library.describe`, which is the selector's
    own report of what it chose and what it passed over, rather than
    assembled here, so the record cannot disagree with the selector.

    NOT MEASURED where no library was selected, with the reason and the
    candidates that were searched. That is not a finding that the geometry
    is correct: it is the absence of the reference every library-scored
    quantity is measured against.
    """
    try:
        d = _library.describe()
    except Exception as exc:                                # noqa: BLE001
        return {"monomer_library": not_measured(
            f"the monomer library could not be described: "
            f"{type(exc).__name__}: {exc}",
            "source a CCP4 setup script, or set CLIBD_MON")}
    if not d.get("available"):
        return {"monomer_library": not_measured(
            f"no CCP4 monomer library was selected, so no library ideal "
            f"and no library sigma was read: {d.get('why')}",
            "source a CCP4 setup script, or set CLIBD_MON",
            candidates=d.get("candidates"))}
    extra = {k: v for k, v in d.items()
             if k not in ("available", "path", "why")}
    extra["selected_on"] = (d.get("rule") or "not stated by "
                            "depverdict.geometry.library.describe")
    return {"monomer_library": measured(
        d["path"], "depverdict.geometry.library.describe", **extra)}


def state_brief(model: str, *, reflections: str | None = None,
                maps: str | None = None, report: str | None = None,
                work_dir: str | None = None,
                recalculate: bool = True,
                restraints: str = "",
                molprobity_timeout: int = 1800,
                observation: str | None = None,
                keywords: list | None = None,
                report_bound_to: str | None = None) -> dict:
    """One record of what is true of this structure at the time of the call.

    `model`        the coordinate file. Everything else is optional and
                   each absence is reported rather than filled in.
    `reflections`  amplitudes and the free set. Without it R and R-free
                   are the header's statement and cannot witness an edit.
    `maps`         map coefficients (FWT/PHWT, DELFWT/PHDELWT). Without
                   it, and without `reflections`, no density is measured.
                   A zero-cycle refinement against `reflections` writes
                   its own, and those are used when `maps` is not given.
    `report`       a wwPDB validation report. Without it no flag class is
                   measured, which is not the same as none being flagged.
    `recalculate`  False skips the zero-cycle refinement, which is the
                   expensive step. R and R-free are then NOT MEASURED,
                   never the header's values under another name.
    `restraints`   a restraint dictionary for components the monomer
                   library does not define, passed to the zero-cycle
                   refinement and to the standard-geometry measurement.
    `observation`  which observation the refinement uses where the
                   reflection file states both amplitudes and
                   intensities.
    """
    model = str(model)
    assert pathlib.Path(model).is_file(), f"{model} is not a file"
    st = gemmi.read_structure(model)
    st.setup_entities()
    st.remove_hydrogens()

    record: dict = {
        "what_this_is": (
            "the state of one structure right now: the global fit, the "
            "independent quality measures, the validation flags, the "
            "density, what is modelled, and which regions must not be "
            "fitted. Every field carries its own provenance, and every "
            "field that could not be measured says so with the reason."),
        "how_to_read_this": [
            "Every measurement is {status, value, ...}. A node with "
            "status 'NOT MEASURED' has value None and a reason. It is "
            "NOT a zero and it is NOT a pass.",
            "`not_measured` lists every such node by path. Read it "
            "before deciding anything.",
            "`judging_quantities` names the quantities no operation here "
            "optimises. A decision is judged on those. An operation "
            "scored on a quantity it optimises has been judged by its "
            "own selector, which measures technical compatibility and "
            "not benefit.",
            "`disordered_regions.do_not_fit` names segments whose "
            "validation flags are CORRECT. Driving those down would "
            "model order that was not observed.",
            "Header R and recalculated R answer different questions. A "
            "header value does not move when atoms move.",
        ],
        "generated": datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        # The path is stored resolved. A record is read later, and from
        # elsewhere: by a second process, by a client holding a saved
        # state, by a resumed run. A path stored as it was typed opens
        # only from the directory it was typed in, and a reader that
        # then finds no file decides without it.
        "model": {"path": str(pathlib.Path(model).resolve()),
                  "path_as_given": str(model),
                  "sha256_12": _digest(model),
                  "n_atoms": len(_heavy_atoms(st)),
                  "spacegroup": st.spacegroup_hm,
                  # The solvent count, so a branch can tell whether
                  # there is anything for the prune route to triage.
                  # Without it a branch recommending `solvent.prune`
                  # fires on every structure, including one modelled
                  # with no waters at all.
                  #
                  # Counted by the names the operation itself uses,
                  # `refine.waters.WATER_NAMES`, rather than by a
                  # second list here, so the two cannot diverge.
                  "n_ordered_waters": _n_waters(st),
                  # The monatomic ions, so the review of an undeclared
                  # ion against its own difference density knows which
                  # residues to read, and can say so where no map was
                  # measured.
                  "monatomic_ions": _monatomic_ions(st),
                  "chains": [c.name for c in st[0]]},
        "inputs": {
            "reflections": str(reflections) if reflections else None,
            "maps": str(maps) if maps else None,
            "report": str(report) if report else None,
            "recalculate_requested": bool(recalculate)},
        # The dictionary every library-scored quantity in this record
        # was measured against. Carried here and not left to the reader:
        # a library Z, a library ideal and a library sigma are statements
        # about one dictionary, and which dictionary is a property of this
        # machine rather than of the structure.
        "reference_data": restraint_dictionary(),
        "judging_quantities": list(JUDGING_QUANTITIES),
        "judging_quantities_judge": JUDGING_QUANTITIES_JUDGE,
        "optimised_quantities": list(OPTIMISED_QUANTITIES),
    }

    # ---- global fit
    hdr = header_fit(st, model)
    if recalculate:
        rec = recalculated_fit(model, reflections, work_dir,
                               keywords=keywords,
                               observation=observation,
                               libin=(restraints or None))
    else:
        why = ("recalculation was not requested, so nothing was "
               "recalculated. The header values are the depositor's "
               "statement and are unchanged by any edit to the "
               "coordinates")
        rec = {"what_this_is": "R and R-free recalculated from these "
                               "coordinates",
               "r_work": not_measured(why, "call again with "
                                           "recalculate=True"),
               "r_free": not_measured(why, "call again with "
                                           "recalculate=True"),
               "r_free_minus_r_work": not_measured(why, None),
               "map_coefficients": not_measured(why, None),
               "test_set": None}
    record["global_fit"] = {"header": hdr, "recalculated": rec,
                            "recalculated_minus_header":
                            _compare_fit(hdr, rec)}

    # ---- maps. A caller's file first; failing that, whatever the
    # recalculation wrote, because coefficients computed from an earlier
    # conformation carry that conformation.
    maps_obj, maps_note = None, None
    map_path = maps
    if map_path is None:
        mc = rec.get("map_coefficients", {})
        if mc.get("status") == MEASURED and mc.get("value"):
            map_path = mc["value"]
            maps_note = ("no map file was supplied; the coefficients the "
                         "zero-cycle refinement in this call wrote were "
                         "used, so they are computed from these "
                         "coordinates")
    map_error = None
    if map_path:
        try:
            maps_obj = _density.Maps(str(map_path))
            maps_obj.assert_matches_model(st)
        except Exception as exc:                              # noqa: BLE001
            map_error = f"{type(exc).__name__}: {exc}"
            maps_obj = None
    record["maps_used"] = (
        measured(str(map_path),
                 f"depverdict.diagnose.density.Maps, "
                 f"{maps_obj.best_labels}/{maps_obj.diff_labels}",
                 note=maps_note, resolution_A=maps_obj.resolution,
                 ambiguity_note=maps_obj.ambiguity_note,
                 difference_map_refused=maps_obj.diff_refused)
        if maps_obj is not None else
        not_measured(
            (f"the map coefficients at {map_path} could not be used: "
             f"{map_error}") if map_error else
            "no map coefficients were supplied or computed",
            "an MTZ carrying FWT/PHWT and DELFWT/PHDELWT for this "
            "crystal, passed as `maps`, or a reflection file with "
            "recalculate=True"))

    model_mean_b = _density.model_mean_b(st)

    # ---- the rest
    # What is modelled comes first, because the recalculated R above
    # cannot be read without knowing whether the file is parameterised
    # by TLS groups the recalculation did not supply.
    record["what_is_modelled"] = what_is_modelled(st, model)
    caveat = _recalculation_caveat(record["what_is_modelled"])
    if caveat:
        record["global_fit"]["recalculated"]["caveat"] = caveat
        record["global_fit"]["recalculated_minus_header"]["caveat"] = caveat

    record["independent_quality"] = independent_quality(
        model, timeout=molprobity_timeout, report=report)
    # The package's own per-residue flags, measured whether or not a
    # report was supplied. `independent_quality` above carries the
    # rotamer outlier PERCENTAGE, which names no residue, and
    # `validation_flags` below is a report's statement and is NOT
    # MEASURED without one. A decision needs the residues.
    record["local_validation"] = local_validation(
        model, timeout=molprobity_timeout,
        copy=record["independent_quality"].get("molprobity_copy"))
    # Standard geometry against the archive's bar, as a decision input.
    # Not a judging quantity: see `standard_geometry`.
    #
    # The section is given a measurement node so that it appears in the
    # record's own index. The producer reports under `state`/`why`,
    # which `walk()` does not recognise, so without the node a NOT
    # MEASURED standard geometry would be absent from `not_measured`,
    # `n_not_measured` and `headline`.
    #
    # The node goes on a child key and not on the section. `policy._at`
    # unwraps a measurement node to its `value`, so `status` on the
    # section itself would make `_try(state, "standard_geometry")`
    # return the value instead of the section, and the branch that
    # reads `state`, `n_above_bar_fixed_target` and
    # `above_bar_fixed_target_rows` off it would not fire. The counts
    # stay where that branch reads them.
    _sg_rows: list = []
    _sg = standard_geometry(model, restraint_dictionary=restraints,
                            timeout=molprobity_timeout, rows_out=_sg_rows)
    _sg["assessment"] = (
        measured({k: _sg.get(k)
                  for k in ("n_above_bar", "n_near_bar",
                            "n_above_bar_fixed_target",
                            "n_above_bar_conformation_dependent")},
                 "depverdict.diagnose.archive_geometry.assess, against the "
                 "archive's own bar",
                 bar=_sg.get("bar"), near_bar=_sg.get("near_bar"),
                 note="the counts are also carried beside this node as "
                      "bare values, which is where the decision branch "
                      "over this section reads them")
        if _sg.get("state") == MEASURED else
        not_measured(
            _sg.get("why") or "standard geometry was not measured and the "
                              "producer gave no reason",
            "a reachable Phenix, and a restraint dictionary for every "
            "component the monomer library does not define"))
    record["standard_geometry"] = _sg
    # This package's own bond, angle and plane rows, in the shape a
    # report's rows have. A decision reads them only for a class no
    # report supplied, or at a residue whose report rows were set aside.
    record["local_validation"].update(
        local_standard_geometry(model, _sg_rows, _sg))
    record["local_validation"]["plane"] = local_planarity(st)
    _aside = None
    if report and report_bound_to and \
            pathlib.Path(str(report_bound_to)).resolve() != \
            pathlib.Path(str(model)).resolve():
        _aside = residues_changed_since(str(report_bound_to), str(model))
    flags = validation_flags(report, model=model, set_aside=_aside)
    record["validation_flags"] = flags
    record["hand"] = hand(model)

    poor_from_report = None
    if flags.get("rsrz", {}).get("status") == MEASURED:
        poor_from_report = {(ch, num) for ch, num
                            in flags["rsrz"].get("residue_keys", [])}

    record["density"] = {
        "per_residue_fit": per_residue_fit(st, maps_obj, model_mean_b),
        "unmodelled_positive_density": unmodelled_positive_density(
            st, maps_obj)}
    record["disordered_regions"] = disordered_regions(
        st, maps_obj, report, poor_from_report)
    record["rsr_per_rsrz"] = rsr_per_rsrz(report)
    _sc_ev, _sc_node = sidechain_profiles(st, maps_obj,
                                          flags.get("rsrz"))
    record["sidechain_evidence"] = _sc_ev
    record["density"]["sidechain_profiles"] = _sc_node

    # WHAT THIS MACHINE COULD AND COULD NOT MEASURE for this model, from
    # the preconditions that hold here, so that the package's own report
    # states its coverage: a class it could not measure is not a class it
    # found clean.
    try:
        from .. import ccp4 as _ccp4
        from .. import standards as _standards
        _mc = ((record.get("global_fit") or {}).get("recalculated") or {}
               ).get("map_coefficients") or {}
        _codes_ok = None
        try:
            import gemmi as _gm
            from ..ligand import ccd as _ccdmod
            _c = _ccdmod.shared()
            _codes = {r.name for ch in _gm.read_structure(str(model))[0]
                      for r in ch}
            _codes_ok = all(c in _c for c in _codes)
        except Exception:                                     # noqa: BLE001
            _codes_ok = None
        _have = {"model": True,
                 "map_coefficients": _mc.get("status") == MEASURED,
                 "ccd_codes": bool(_codes_ok),
                 "standard_labels": False,
                 "ccp4": bool(_ccp4.describe().get("can_run_ccp4_programs"))}
        record["measurable_here"] = {
            **_standards.what_can_be_measured(_have),
            "preconditions": _have,
            "note": ("`standard_labels` is held false: relabelling does not "
                     "satisfy the program that needs it (see "
                     "depverdict.standards). `ccd_codes` is false where any "
                     "component code is absent from the CCD here or the CCD "
                     "could not be read.")}
    except Exception as exc:                                  # noqa: BLE001
        record["measurable_here"] = not_measured(
            f"the statement of what could be measured could not be built: "
            f"{type(exc).__name__}: {exc}", None)

    record["not_measured"] = not_measured_index(record)
    record["n_not_measured"] = len(record["not_measured"])
    record["headline"] = headline(record)
    return record
