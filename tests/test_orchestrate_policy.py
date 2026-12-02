#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the decision tree in `depverdict.orchestrate.policy`.

What the controls establish:

  * every branch declared in the module's source is reached by some
    input. The ids are parsed with `ast` and not read from the registry,
    so a branch that is written and never registers, or registers under
    another name, fails here.
  * every justification a branch emits resolves to a path in the state
    record it was given, and holds the value the branch quoted, so each
    branch names the measurement it fired on.
  * the tree runs on two real structures and the answers differ in the
    way the measurements on each predict.
  * a state where an operation is indicated produces that operation, so
    the tree is shown to recommend as well as to decline.
  * every operation the tree can name is importable with the parameters
    claimed, or is reported as COULD NOT RUN with the module named.
  * an override is recorded against the tree's recommendation with both
    halves readable.

Not established: that any bar is the right bar, or that any
recommendation improves a structure. The second takes a validation
report on a model that was written, and nothing here writes one.
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here and the sibling module can be imported.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import json
import pathlib
import xml.etree.ElementTree as ET

import pytest

from depverdict.geometry import library
from depverdict.orchestrate import policy as P

CASES = case_fixtures.path("case_root") or pathlib.Path("/nonexistent")

FULL_REPORT = case_fixtures.path("full_round5_report")
TRUNC_REPORT = case_fixtures.path("trunc_round7_report")
#: The full-length structure's recorded measurements (paths under the
#: case root), the residue its sequence is settled to and the segment
#: verdicts the real-state controls are held to, from the local fixture
#: map. Where the map holds none, the real-state controls skip.
E = case_fixtures.expected("orchestrate_policy")
_RECORDS = E["records"] if E else {}
EXCURSION = CASES / _RECORDS.get("excursion", "absent")
SEGMENTS = CASES / _RECORDS.get("segments", "absent")
CALIBRATION = CASES / _RECORDS.get("calibration", "absent")

#: The construct sequence is settled to one residue. Two depositions of
#: the protein assign different residues to the few above it and each
#: fits its own map worst there, so no residue-level work is done above
#: it on either structure. The limit is supplied to the tree as a
#: measured field. Branch R01 keys on that field, so the policy
#: enforces the hold.
SETTLED_TO = E["settled_to"] if E else None
SETTLED_BECAUSE = (
    E["settled_because"] if E else
    "two models of the protein assign different residues above the "
    "limit, and in each the model fits its map worst there")

#: The limit the synthetic controls use. Invented.
SYNTH_SETTLED_TO = 60


def measured(value, by="a fixture", **extra):
    return {"status": P.MEASURED_STATUS, "value": value,
            "measured_by": by, **extra}


def not_measured(reason, **extra):
    return {"status": P.NOT_MEASURED_STATUS, "value": None,
            "reason": reason, **extra}


def empty_flags(**over):
    """Every class measured at zero, which a caller then overrides."""
    out = {c: measured(0, residues=[], outliers=[])
           for c in ("ramachandran", "rotamer", "rsrz", "clash",
                     "bond", "angle", "plane")}
    out.update(over)
    return out


def base_state(**over):
    # Every real state carries `maps_used`, so the base fixture carries
    # it and a branch that consults it can be exercised. The default is
    # NOT MEASURED, the base case of a state built without map
    # coefficients. A fixture that needs maps sets it.
    st = {"model": {"chains": ["A", "B"], "n_atoms": 4400},
          "validation_flags": empty_flags(),
          "maps_used": {"status": "NOT MEASURED", "value": None,
                        "reason": "no map coefficients were supplied to "
                                  "this fixture"},
          "independent_quality": {
              "clashscore": measured(4.10, "molprobity.clashscore"),
              "rotamer_outlier_percent": measured(1.85,
                                                  "molprobity.rotalyze")}}
    st.update(over)
    return st


# =====================================================================
# The real structures
# =====================================================================

def _report_rows(path):
    """The report's own rows, in the shape the state module emits.

    The parsing is the same shape `depverdict.diagnose.valreport` uses:
    geometry outliers are children of `ModelledSubgroup`, so the residue
    context comes from the parent.

    Every field a branch reads from a report-derived row is set here,
    so the real-state controls below assert the tree's behaviour on rows
    of the shape the package produces. A branch cannot distinguish an
    absent field from a measured False. The fields not supplied are the
    ones that need coordinates or a restraint lookup: `library`,
    `ceiling_against_report` and `still_past_the_report_s_bar`. Their
    absence makes this the report-only base case, in which the branches
    that read them report NO VERDICT.
    """
    root = ET.fromstring(path.read_bytes())
    residues, geo = [], {"bond": [], "angle": [], "plane": []}
    tag = {"bond-outlier": "bond", "angle-outlier": "angle",
           "plane-outlier": "plane"}
    for m in root.findall(".//ModelledSubgroup"):
        a = m.attrib
        try:
            num = int(a.get("resnum"))
        except (TypeError, ValueError):
            continue
        where = f"{a.get('chain')}/{num}{(a.get('icode') or '').strip()}"
        rsrz = a.get("rsrz")
        residues.append({"where": where, "resname": a.get("resname", ""),
                         "rsrz": float(rsrz) if rsrz not in (None, "")
                         else None,
                         "rota": a.get("rota", ""),
                         "rama": a.get("rama", ""),
                         "n_clashes": len(m.findall("clash"))})
        for el, cls in tag.items():
            for o in m.findall(el):
                oa = o.attrib
                def _f(x):
                    try:
                        return float(x)
                    except (TypeError, ValueError):
                        return None
                atoms = [oa[k] for k in ("atom0", "atom1", "atom2",
                                         "atom3") if k in oa]
                geo[cls].append({
                    "where": where, "resname": a.get("resname", ""),
                    "atoms": atoms,
                    "observed": _f(oa.get("obs")), "z": _f(oa.get("z")),
                    "report_mean": _f(oa.get("mean")),
                    "report_stdev": _f(oa.get("stdev")),
                    # Whether the angle lies in one residue.
                    # `depverdict.orchestrate.state` sets this on every
                    # row it writes and several branches turn on it. A
                    # branch cannot tell an absent key from False, so it
                    # is set here, which keeps the link angles of
                    # the full-length report away from the route whose
                    # keyword names one residue for all three atoms.
                    #
                    # Computed by the same function the state module
                    # calls, from the archive's own `link` attribute
                    # where the report carries one. On both reports here
                    # the attribute and the name-rule fallback agree on
                    # every row, so the fixture does not depend on the
                    # XML reader carrying the attribute through.
                    "link": oa.get("link"),
                    "spans_a_peptide_bond": bool(
                        cls == "angle"
                        and library.spans_a_peptide_bond(
                            atoms, oa.get("link")))})
    return residues, geo


def _segments_for_full():
    """The four segments of the full-length structure, from two recorded
    measurements: the B-factor profile and the difference-density
    excursion distribution."""
    segs = json.loads(SEGMENTS.read_text())
    exc = {s["segment"]: s for s in
           json.loads(EXCURSION.read_text())["segments"]}
    model_median = segs["model_median_b"]
    # The recorded verdict travels with the segment, so the tree's own
    # derivation can be compared against it. These are the verdicts of
    # the script that measured the difference-density signature as a
    # single maximum.
    stated = {v["segment"]: v["verdict"] for v in segs.get("verdicts", [])}
    out = []
    for p in segs["profiles"]:
        if p["chain"] != "B":
            continue
        name = f"B/{p['lo']}-{p['hi']}"
        ref_name = f"A/{p['lo']}-{p['hi']}"
        row = {"segment": name, "chain": "B", "first": p["lo"],
               "last": p["hi"], "n_residues": p["n_residues"],
               "median_b": p["median_b"], "model_median_b": model_median,
               "b_multiple": round(p["median_b"] / model_median, 3),
               "b_is_high": p["median_b"] >= 2.0 * model_median,
               "verdict": stated.get(name),
               "excursion": None, "reference": None}
        if name in exc and ref_name in exc:
            keep = ("pos_per_1000", "neg_per_1000", "local_sd", "n_points")
            row["excursion"] = {k: exc[name][k] for k in keep}
            row["reference"] = {
                "segment": ref_name,
                "excursion": {k: exc[ref_name][k] for k in keep}}
        out.append(row)
    return out


def _calibration():
    cal = json.loads(CALIBRATION.read_text())
    rep = cal["reports"][0]
    return {k: v["sd"] for k, v in rep["types"].items()}


def real_state(report, *, chains, segments=None, with_rsrz_values):
    """A state record in the contract's shape, from real measurements.

    The state is built twice, with and without `with_rsrz_values`. The
    state module emits the RSRZ class as a count and a list of residue
    labels, with no per-residue RSRZ value. False reproduces that. True
    supplies the per-residue value, which the report reader's own output
    already holds. The two runs are compared in the test below and they
    reach different branches.
    """
    residues, geo = _report_rows(report)
    rsrz = [r for r in residues if r["rsrz"] is not None and r["rsrz"] > 2.0]
    flags = {
        "ramachandran": measured(
            sum(1 for r in residues if r["rama"] == "OUTLIER"),
            residues=sorted(r["where"] for r in residues
                            if r["rama"] == "OUTLIER")),
        "rotamer": measured(
            sum(1 for r in residues if r["rota"] == "OUTLIER"),
            residues=sorted(r["where"] for r in residues
                            if r["rota"] == "OUTLIER")),
        "clash": measured(
            sum(1 for r in residues if r["n_clashes"]),
            residues=sorted(r["where"] for r in residues
                            if r["n_clashes"])),
        "rsrz": measured(
            len(rsrz), bar=2.0,
            residues=sorted(r["where"] for r in rsrz),
            outliers=([{"where": r["where"], "resname": r["resname"],
                        "rsrz": r["rsrz"]} for r in rsrz]
                      if with_rsrz_values else [])),
    }
    for cls in ("bond", "angle", "plane"):
        flags[cls] = measured(
            len(geo[cls]),
            residues=sorted({o["where"] for o in geo[cls]}),
            outliers=geo[cls])
    st = {"model": {"chains": chains, "n_atoms": len(residues)},
          "validation_flags": flags,
          # Every real state carries this. NOT MEASURED here because
          # this fixture is built from a report alone. That base case
          # exercises the branch guarding a coordinate edit.
          "maps_used": {"status": "NOT MEASURED", "value": None,
                        "reason": "this fixture is built from a "
                                  "validation report and no map "
                                  "coefficients were read"},
          "sequence": {"settled_to_seqid": SETTLED_TO,
                       "because": SETTLED_BECAUSE},
          "rsr_per_rsrz": {"by_type": _calibration()},
          "independent_quality": {
              "clashscore": not_measured(
                  "MolProbity was not run for this fixture, so NOTHING "
                  "was measured and this is not a pass"),
              "rotamer_outlier_percent": not_measured(
                  "MolProbity was not run for this fixture")}}
    if segments is not None:
        st["disordered_regions"] = {"segments": measured(segments)}
    return st


@pytest.fixture(scope="module")
def full_state_with_values():
    if not E:
        pytest.skip("the local fixture map holds no expected values "
                    "for these controls, so nothing was compared")
    if not FULL_REPORT.is_file():
        pytest.skip(f"{FULL_REPORT} is not on this machine")
    return real_state(FULL_REPORT, chains=["A", "B"],
                      segments=_segments_for_full(), with_rsrz_values=True)


@pytest.fixture(scope="module")
def full_state_as_emitted():
    if not E:
        pytest.skip("the local fixture map holds no expected values "
                    "for these controls, so nothing was compared")
    if not FULL_REPORT.is_file():
        pytest.skip(f"{FULL_REPORT} is not on this machine")
    return real_state(FULL_REPORT, chains=["A", "B"],
                      segments=_segments_for_full(), with_rsrz_values=False)


@pytest.fixture(scope="module")
def truncated_state():
    if not E:
        pytest.skip("the local fixture map holds no expected values "
                    "for these controls, so nothing was compared")
    if not TRUNC_REPORT.is_file():
        pytest.skip(f"{TRUNC_REPORT} is not on this machine")
    return real_state(TRUNC_REPORT, chains=["B"], segments=None,
                      with_rsrz_values=True)


# =====================================================================
# The synthetic inputs, one per branch that the real ones do not reach
# =====================================================================

def _sidechain(where, *, ring=False, monotonic=True, action="",
               because="", keep_through=None, remove=None):
    return {where: {
        "ring": {"ring": ring,
                 "why": "the side chain closes back on the main chain"},
        "monotonic": {"monotonic_outward": monotonic,
                      "tolerance_sigma": 0.30,
                      "rises_past_tolerance": (
                          [] if monotonic else
                          [{"from": "CD", "to": "OE1",
                            "rise_sigma": 0.78}])},
        "recommendation": {"action": action, "because": because,
                           "keep_through": keep_through,
                           "remove_would_be": remove or []}}}


def _angle_row(where, **over):
    # Every real flag row carries `ceiling_against_report` and the
    # recommendation turns on it, so the fixture row carries one. The
    # default is the ordinary case, a correction whose best case clears
    # the report's bar comfortably. A test of the other side passes its
    # own value.
    #
    # Every real flag row also carries its instrument. A validation
    # report puts two instruments in one class: `angle-outlier` is
    # standard geometry against Engh-Huber at abs Z above 5, and
    # `mog-angle-outlier` is MOGUL against its own distribution at abs Z
    # above 2. On a released report the angle class holds 87 rows, 43
    # standard geometry and 44 MOGUL. A restraint-library correction
    # asserts Engh-Huber as the reference, so it is proposed only for a
    # standard-geometry row and a row carrying no instrument is refused.
    # The default here is the standard-geometry case. An arm testing the
    # MOGUL side passes its own.
    row = {"where": where, "resname": "VAL", "atoms": ["N", "CA", "CB"],
           "observed": 100.0, "z": -6.0, "report_mean": 110.0,
           "report_stdev": 1.7, "ceiling_against_report": 0.9,
           "library_ideal": 111.53, "library_sigma": 3.0,
           "spans_a_peptide_bond": False,
           "source": "standard_geometry",
           "outlier_bar_abs_z": 5.0,
           "library_correction_applicable": True}
    row.update(over)
    return row


INPUTS = {}


def _input(name):
    def deco(fn):
        INPUTS[name] = fn
        return fn
    return deco


#: The map node, in the two states a real record carries it in. A
#: correction of standard geometry moves atoms and is scored on the
#: map when it is called, so whether one was read decides whether the
#: correction can be recommended. Every real state carries this node,
#: so every fixture does.
def _map_node(read=True):
    if read:
        return measured("/fixture/maps.mtz")
    return {"status": "NOT MEASURED", "value": None,
            "reason": "no map coefficients were supplied to this fixture"}


#: Standard geometry measured with no validation report, which is what
#: a state brief carries when a depositor has coordinates and no report
#: yet. `validation_flags` is absent entirely, the condition S00 turns
#: on, and `standard_geometry` is the shape
#: `depverdict.orchestrate.state.standard_geometry` emits.
def _sg_state(fixed, rows, *, conformation_dependent=0, with_map=True):
    return {"model": {"chains": ["A", "B"], "n_atoms": 4400},
            "maps_used": _map_node(with_map),
            "standard_geometry": {
                "state": P.MEASURED, "bar": 4.0,
                "n_above_bar_fixed_target": fixed,
                "n_above_bar_conformation_dependent":
                    conformation_dependent,
                "above_bar_fixed_target_rows": rows,
                "above_bar": rows, "above_bar_capped_at": 40},
            "independent_quality": {
                "clashscore": measured(4.10, "molprobity.clashscore"),
                "rotamer_outlier_percent": measured(
                    1.85, "molprobity.rotalyze")}}


@_input("standard geometry measured, a bond above the bar, no report")
def _i_standard_geometry_recommend():
    return _sg_state(1, [{"kind": "bond", "chain": "B", "resnum": 79,
                          "icode": "", "atoms": ["CA", "CB"],
                          "conformation_dependent": False}])


@_input("standard geometry measured, a bond above the bar, no report, "
        "and no map")
def _i_standard_geometry_no_map():
    # The same state with no map read. The correction is scored on the
    # density when it is called, so the driver refuses it here, and the
    # branch must not recommend a call that is refused.
    return _sg_state(1, [{"kind": "bond", "chain": "B", "resnum": 79,
                          "icode": "", "atoms": ["CA", "CB"],
                          "conformation_dependent": False}],
                     with_map=False)


@_input("standard geometry measured, nothing above the bar, no report")
def _i_standard_geometry_clean():
    return _sg_state(0, [])


@_input("nothing measured at all")
def _i_nothing():
    return {}


def _standard_geometry_node(n_fixed=3, n_cd=0, rows=None, capped=None,
                            uncapped=True):
    """The node `state.standard_geometry` emits when it has measured.

    Written out here rather than taken from the measuring function,
    because that one needs Phenix and a model on disk and this file is
    a policy control. The field names are the node's own: a mismatch
    between them is what `tests/test_orchestrate_contract.py` exists to
    catch, and it reads the producer.
    """
    if rows is None:
        rows = [{"kind": "bond", "conformation_dependent": False,
                 "chain": "A", "resnum": 100 + i, "icode": "",
                 "atoms": ["CA", "CB"], "sigmas": 7.5 + i,
                 "observed": 1.62, "ideal": 1.52}
                for i in range(n_fixed)]
        rows += [{"kind": "angle", "conformation_dependent": True,
                  "chain": "A", "resnum": 200 + i, "icode": "",
                  "atoms": ["N", "CA", "C"], "sigmas": 6.0}
                 for i in range(n_cd)]
    node = {
        "state": P.MEASURED,
        "bar": 5.0, "near_bar": 4.0,
        "n_above_bar": len(rows), "n_near_bar": 0,
        "above_bar": rows if capped is None else rows[:capped],
        "above_bar_capped_at": capped,
        "n_above_bar_fixed_target": n_fixed,
        "n_above_bar_conformation_dependent": n_cd,
        "rows_unparsed": 0,
    }
    if uncapped:
        # The subset a decision builds from, carried uncapped because
        # `above_bar` is bounded for the record's size while the counts
        # beside it are computed over the whole set.
        node["above_bar_fixed_target_rows"] = [
            r for r in rows if not r.get("conformation_dependent")]
    return node


@_input("standard geometry measured, no report, fixed-target bonds")
def _i_standard_geometry_no_report():
    # No `validation_flags` at all, the condition this branch turns on:
    # the package measured standard geometry itself because no
    # validation report had been read.
    return {"maps_used": _map_node(),
            "standard_geometry": _standard_geometry_node(n_fixed=3, n_cd=4)}


@_input("standard geometry measured, no report, nothing addressable")
def _i_standard_geometry_unaddressable():
    # A fixed-target count above zero whose rows name no residue. This
    # reaches the branch's NO OPERATION arm for rows that cannot be
    # addressed, which is separate from the arm for a clean model.
    rows = [{"kind": "bond", "conformation_dependent": False,
             "chain": None, "resnum": None, "icode": "",
             "atoms": ["CA"], "sigmas": 8.0}]
    return {"maps_used": _map_node(),
            "standard_geometry": _standard_geometry_node(
                n_fixed=1, rows=rows)}


@_input("standard geometry measured, rows carried only in the capped list")
def _i_standard_geometry_capped_only():
    # A record that carries the rows only in the capped list. The
    # branch still decides from it and states in its own sentence that
    # the rows it read were bounded.
    return {"maps_used": _map_node(),
            "standard_geometry": _standard_geometry_node(
                n_fixed=2, n_cd=0, capped=40, uncapped=False)}


@_input("every class measured at zero")
def _i_zero():
    return base_state()


@_input("unmodelled density sampled at the atoms")
def _i_lobes_at_atoms():
    return base_state(density={"unmodelled_positive_density": {
        "n_lobes": measured(4), "bars": {"exclude_within_A": 0.0}}})


@_input("unmodelled lobes away from the atoms")
def _i_lobes_away():
    return base_state(density={"unmodelled_positive_density": {
        "n_lobes": measured(4), "strongest_sigma": measured(5.1),
        "bars": {"exclude_within_A": 1.2}}})


@_input("no unmodelled lobe passed the bars")
def _i_no_lobes():
    return base_state(density={"unmodelled_positive_density": {
        "n_lobes": measured(0), "bars": {"exclude_within_A": 1.2}}})


@_input("a residue above the settled sequence")
def _i_unsettled():
    st = base_state()
    st["sequence"] = {"settled_to_seqid": SYNTH_SETTLED_TO,
                      "because": SETTLED_BECAUSE}
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/63"],
        outliers=[{"where": "B/63", "resname": "LEU", "rsrz": 2.9}])
    return st


@_input("a misplaced segment")
def _i_misplaced():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 4.0}])
    st["disordered_regions"] = {"segments": measured([{
        "segment": "B/28-32", "chain": "B", "first": 28, "last": 32,
        "median_b": 30.0, "model_median_b": 32.0, "b_multiple": 0.94,
        "excursion": {"pos_per_1000": 12.0, "neg_per_1000": 4.0,
                      "local_sd": 1.0},
        "reference": {"segment": "A/28-32",
                      "excursion": {"pos_per_1000": 6.0,
                                    "neg_per_1000": 2.0,
                                    "local_sd": 1.0}}}])}
    return st


@_input("a segment whose noise is not comparable")
def _i_not_comparable():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 4.0}])
    st["disordered_regions"] = {"segments": measured([{
        "segment": "B/28-32", "chain": "B", "first": 28, "last": 32,
        "median_b": 90.0, "model_median_b": 32.0, "b_multiple": 2.81,
        "excursion": {"pos_per_1000": 3.0, "neg_per_1000": 1.0,
                      "local_sd": 1.6},
        "reference": {"segment": "A/28-32",
                      "excursion": {"pos_per_1000": 6.0,
                                    "neg_per_1000": 2.0,
                                    "local_sd": 1.0}}}])}
    return st


@_input("an rsrz row with no calibration for its type")
def _i_no_calibration():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "XYZ", "rsrz": 4.0}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    return st


@_input("an rsrz row within a refit's measured reach")
def _i_within_reach():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 2.25}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    st["sidechain_evidence"] = _sidechain(
        "B/30", monotonic=True, action="no_operation_is_indicated",
        because="every side-chain atom is at or above 1.2 sigma")
    return st


@_input("a proline ring that cannot be truncated")
def _i_ring():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "PRO", "rsrz": 2.47}])
    st["rsr_per_rsrz"] = {"by_type": {"PRO": 0.0347}}
    st["sidechain_evidence"] = _sidechain(
        "B/30", ring=True, action="truncation_is_not_available_on_this_"
                                  "residue",
        because="the side chain is a ring closing on the backbone N")
    return st


@_input("a side chain whose support does not decay outward")
def _i_not_monotonic():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "GLU", "rsrz": 2.4}])
    st["rsr_per_rsrz"] = {"by_type": {"GLU": 0.0404}}
    st["sidechain_evidence"] = _sidechain(
        "B/30", monotonic=False,
        action="the_evidence_does_not_decide",
        because="support does not decay outward: it rises +0.78 sigma "
                "from CD to OE1, past the 0.30 this map can resolve.")
    return st


@_input("a side chain the profile says can be truncated")
def _i_candidate():
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LYS", "rsrz": 2.4}])
    st["rsr_per_rsrz"] = {"by_type": {"LYS": 0.0347}}
    st["sidechain_evidence"] = _sidechain(
        "B/30", monotonic=True, action="truncation_candidate",
        because="support decays outward with no rise past 0.30 sigma, "
                "and NZ at 0.21 sits below 0.6 sigma while everything "
                "inside it is supported.",
        keep_through="CE", remove=["NZ"])
    return st


@_input("an rsrz row within reach and no side-chain profile")
def _i_no_sidechain():
    """Within a refit's reach, so the gap branches do not answer it, and
    with no per-atom profile saying whether the side chain is observed.
    A refit recommended from here would move a side chain whose density
    has not been measured."""
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 2.25}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    return st


@_input("an rsrz row, no side-chain profile, and a map to measure with")
def _i_measure_the_sidechain():
    """Reaches `R11`, with a map present.

    `R11` reports that a side chain has no per-atom density profile and
    returns NO VERDICT. The input differs from `_i_no_sidechain` above
    only in carrying a map, and the two reach the same branch: the
    policy has no branch that recommends measuring the profile, so the
    map does not change the answer.
    """
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        1, residues=["B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 2.25}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    st["maps_used"] = measured(
        {"2fofc": "a fixture map", "fofc": "a fixture map"})
    return st


@_input("an anisotropic model, which a refinement cannot reproduce")
def _i_anisotropic_b():
    """Reaches `S10`, which states why a refinement route will refuse.

    The branch suppresses nothing. It puts the refusal in the record
    with its reason, ahead of the operation that would raise it. Three
    of four structures in one series carry anisotropic parameters, so
    the case is a common one.
    """
    st = base_state()
    # The displacement model and the TLS records sit under
    # `what_is_modelled`, where the state record puts them, so the
    # fixture has the shape the policy reads from a real state.
    wim = st.setdefault("what_is_modelled", {})
    wim["b_factor_model"] = measured(
        "mixed", n_atoms_anisotropic=7933, n_atoms=8155)
    wim["tls_records"] = measured(2, groups=[{"group": 0}, {"group": 1}])
    return st


@_input("a main-chain angle outlier, with a map available")
def _i_backbone_angle():
    """Reaches `S09`, which routes a main-chain outlier to a
    restrained refinement rather than to a local rotation.

    The map is present so that the input shows `S09` firing with one
    available. The branch does not consult the local density: a
    refinement moves the neighbourhood together, so the question a
    rotation has to answer does not arise. An input with no map could
    not distinguish "did not consult the density" from "had no density
    to consult".
    """
    st = base_state()
    st["validation_flags"]["angle"] = measured(
        1, residues=["B/27"],
        outliers=[_angle_row("B/27", resname="SER",
                             atoms=["N", "CA", "C"], observed=125.459,
                             z=6.88, report_mean=110.8,
                             report_stdev=2.13,
                             library_ideal=111.0, library_sigma=2.8,
                             z_library=5.2)])
    st["maps_used"] = measured(
        {"2fofc": "a fixture map", "fofc": "a fixture map"})
    return st


@_input("close contacts carrying an overlap, and a map")
def _i_clash_with_overlap():
    """Reaches `S08`, the branch for report-flagged close contacts.

    Clash is the largest class a report flags on a typical entry. The
    rows carry what a decision needs: the atom, the partner and the
    overlap in Angstrom, which the report's own paired contacts hold
    and the state node carries through. A row with no overlap is a
    different input, on which `S08` returns NO VERDICT.
    """
    st = base_state()
    st["validation_flags"]["clash"] = measured(
        2, residues=["A/41", "B/77"],
        n_pairs=1, n_unpaired=0,
        outliers=[{"where": "A/41", "resname": "ILE",
                   "atoms": ["HG13"], "atom": "HG13",
                   "partner_where": "B/77", "partner_atom": "HD12",
                   "partner_resname": "LEU",
                   "dist": 1.54, "clashmag": 0.87, "cid": "1",
                   "n_contacts_at_this_residue": 1},
                  {"where": "B/77", "resname": "LEU",
                   "atoms": ["HD12"], "atom": "HD12",
                   "partner_where": "A/41", "partner_atom": "HG13",
                   "partner_resname": "ILE",
                   "dist": 1.54, "clashmag": 0.87, "cid": "1",
                   "n_contacts_at_this_residue": 1}])
    st["maps_used"] = measured(
        {"2fofc": "a fixture map", "fofc": "a fixture map"})
    return st


@_input("an angle that spans a peptide bond")
def _i_link_angle():
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["A/120"],
        outliers=[_angle_row("A/120", resname="PRO",
                             atoms=["C", "N", "CA"], observed=114.4718,
                             z=-5.41, report_mean=122.59,
                             report_stdev=0.72,
                             spans_a_peptide_bond=True,
                             library_ideal=122.095, library_sigma=1.76,
                             z_library=-4.33)])
    return st


@_input("an angle the two references disagree about")
def _i_disagree():
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/100"],
        outliers=[_angle_row("B/100", resname="ASN",
                             atoms=["N", "CA", "CB"], observed=118.9046,
                             z=-5.12, report_mean=122.59,
                             report_stdev=0.72,
                             library_ideal=122.095, library_sigma=1.76,
                             z_library=-1.81)])
    return st


@_input("a correction the density refuses")
def _i_density_refuses():
    # A modified residue, whose correction is the rigid one and keeps its
    # density condition. At a standard amino acid the density is reported
    # and decides nothing, which the next input covers.
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/100"],
        outliers=[_angle_row("B/100", resname="MSE", z=-5.39,
                             z_library=-5.4,
                             library_ideal=110.0, library_sigma=1.7,
                             density={"verdict": "not_supported",
                                      "worst_fall_sigma": 0.53})])
    return st


@_input("a standard amino acid whose correction loses density")
def _i_standard_density_falls():
    # The state record stamps the geometry writer's classification on the
    # row, and the policy routes on it.
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/100"],
        outliers=[_angle_row("B/100", z=-5.39, z_library=-5.4,
                             library_ideal=110.0, library_sigma=1.7,
                             standard_polymer_residue=True,
                             density={"verdict": "not_supported",
                                      "worst_fall_sigma": 0.53})])
    return st


@_input("a correction the density supports")
def _i_indicated():
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/79"],
        outliers=[_angle_row("B/79", resname="ALA",
                             atoms=["N", "CA", "CB"], observed=118.0,
                             z=5.32, report_mean=110.4,
                             report_stdev=1.4, z_library=-5.47,
                             library_ideal=110.1, library_sigma=1.4,
                             density={"verdict": "supported",
                                      "worst_fall_sigma": 0.08})])
    return st


@_input("a correction with no density evidence")
def _i_no_density():
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/79"],
        outliers=[_angle_row("B/79", z=-5.6, z_library=-5.6,
                             library_ideal=110.0, library_sigma=1.4)])
    return st


@_input("a deviation below both outlier bars")
def _i_below_bars():
    st = base_state()
    st["validation_flags"]["angle"] = measured(1, residues=["B/79"],
        outliers=[_angle_row("B/79", z=3.0, z_library=2.0,
                             library_ideal=110.0, library_sigma=1.4)])
    return st


@_input("a class no operation addresses")
def _i_no_operation_class():
    st = base_state()
    st["validation_flags"]["ramachandran"] = measured(
        1, residues=["B/50"], outliers=[])
    return st


@_input("a rotamer flag on a single-chain model")
def _i_one_chain():
    st = base_state(model={"chains": ["B"], "n_atoms": 1899})
    st["validation_flags"]["rotamer"] = measured(
        1, residues=["B/50"], outliers=[])
    return st


@_input("a clash flag whose route was never measured")
def _i_unmeasured_route():
    st = base_state()
    st["validation_flags"]["clash"] = measured(
        1, residues=["B/50"], outliers=[])
    return st


@_input("a clash flag whose route HAS been measured")
def _i_row_no_branch():
    st = base_state()
    st["validation_flags"]["clash"] = measured(
        1, residues=["B/50"], outliers=[])
    table = {k: dict(v) for k, v in P.ROUTE_EVIDENCE_DEFAULT.items()}
    table["flip"] = dict(table["flip"], offered=4, applied=4, cleared=3)
    st["route_evidence"] = table
    return st


@_input("the two framings of one link angle, written twice")
def _i_duplicate_rows():
    st = base_state()
    row_a = _angle_row("A/120", resname="PRO", atoms=["CA", "C", "N"],
                       observed=114.4718, z=-5.41, report_mean=122.59,
                       report_stdev=0.72, spans_a_peptide_bond=True,
                       library_ideal=122.095, library_sigma=1.76,
                       z_library=-4.33)
    row_b = dict(row_a, atoms=["C", "N", "CA"])
    st["validation_flags"]["angle"] = measured(2, residues=["A/120"],
                                               outliers=[row_a, row_b])
    return st


#: The monatomic ions of the ion density review's inputs: a zinc and a
#: sodium, in the shape `state.state_brief` writes under `model`.
_IONS = [{"where": "Z/301", "comp": "ZN", "element": "Zn"},
         {"where": "Z/302", "comp": "NA", "element": "Na"}]


def _ion_state(*, fofc=(-6.2, 0.4), declared=None, with_map=True):
    """A state the ion density review reads: the ions, their mFo-DFc in
    `density.per_residue_fit.non_polymer`, and the depositor's list in
    `inputs.structural_ions`, the shape the driver writes."""
    rows = [{"where": "A/901", "resname": "HOH", "is_water": True,
             "min_2fofc_sigma": 1.4, "min_fofc_sigma": 0.2,
             "mean_b": 30.0}]
    for ion, v in zip(_IONS, fofc):
        rows.append({"where": ion["where"], "resname": ion["comp"],
                     "is_water": False, "min_2fofc_sigma": 2.0,
                     "min_fofc_sigma": v, "mean_b": 30.0})
    return {
        "model": {"chains": ["A", "Z"], "n_atoms": 2000,
                  "monatomic_ions": [dict(i) for i in _IONS]},
        "maps_used": _map_node(with_map),
        "inputs": {"structural_ions": {
            "declared": declared is not None,
            "ions": sorted(declared or ())}},
        "density": {"per_residue_fit": {"non_polymer": (
            measured(rows, by="depverdict.diagnose.density.assess against "
                              "/fixture/maps.mtz") if with_map else
            not_measured("no map coefficients were supplied"))}},
    }


@_input("an undeclared ion its own difference density refutes")
def _i_ion_refuted():
    return _ion_state()


@_input("undeclared ions their difference density does not refute")
def _i_ion_supported():
    return _ion_state(fofc=(-1.1, 0.4))


@_input("every modelled ion declared structural")
def _i_ion_declared():
    return _ion_state(declared=["Z/301", "Z/302"])


@_input("undeclared ions and no map")
def _i_ion_no_map():
    return _ion_state(with_map=False)


@_input("an undeclared ion with no difference coefficients sampled")
def _i_ion_unmeasured():
    return _ion_state(fofc=(None, 0.4))


# =====================================================================
# The controls
# =====================================================================

def _all_decisions(real):
    out = {}
    for name, fn in INPUTS.items():
        out[name] = P.decide(fn())
    out.update(real)
    return out


@pytest.fixture(scope="module")
def decisions(full_state_with_values, full_state_as_emitted,
              truncated_state, state_with_clashing_waters):
    return _all_decisions({
        "full length, rsrz supplied":
            P.decide(full_state_with_values),
        "full length, as the state record emits it":
            P.decide(full_state_as_emitted),
        "truncated": P.decide(truncated_state),
        # The three states above carry no water count, so `S11`
        # returns None on all of them. This state is the input that
        # reaches the delete arm for the reachability control.
        "a model with clashing waters and a map":
            P.decide(state_with_clashing_waters),
        # The refinement branch needs a state carrying a recalculated
        # R-free node, which none of the states above has. The branch
        # is silent where there are no reflections to refine against.
        "an isotropic model with a measured R-free":
            P.decide(_refinable_state()),
        # The local rotamer branch needs a state carrying the local
        # Evaluator's own outlier rows and a map, which no state above
        # has: it is silent where the record carries no such node.
        "local rotamer outliers and a map, no report":
            P.decide(_local_rotamer_state()),
        # The hand branches need the `hand` measurements and a map, which
        # no state above carries: they are silent where the record has
        # no such node.
        "a residue and a ligand at the opposite hand":
            P.decide(_hand_state())})


def _hand_state():
    """A state the two hand branches recommend on, with the measurement
    nodes under the keys the producer writes (`state.hand`)."""
    from depverdict.orchestrate import state as S
    ca = [{"where": "A/5", "chain": "A", "seqid": 5, "icode": "",
           "resname": "VAL", "volume_A3": -1.8, "declares": "positive",
           "over": ["N", "C", "CB"]}]
    lig = [{"where": "B/1", "code": "AIX", "assessed": True,
            "differ_at": ["C4"], "planar_in_model": [], "not_judged": [],
            "n_centres": 4, "modelled_stereoisomer_in_the_dictionary": [],
            "linked_atoms": ["C15"]}]
    return {
        "model": {"path": "/x.cif", "n_atoms": 3964,
                  "n_ordered_waters": 0, "chains": ["A", "B"]},
        "maps_used": S.measured("/x.mtz", "a fixture"),
        "global_fit": {"recalculated": {
            "r_free": S.measured(0.25, "zero-cycle REFMAC")}},
        "hand": {"ca": S.measured(1, "a fixture", sites=ca,
                                  n_measured=300),
                 "ligand": S.measured(1, "a fixture", sites=lig,
                                      n_read=1)},
    }



def _local_rotamer_state():
    """A state the local rotamer branch recommends on.

    Built with the state record's own `measured`, under the key the
    producer writes, `local_validation.rotamer`, with one row per
    flagged conformer in the producer's shape.
    """
    from depverdict.orchestrate import state as S
    rows = [{"where": "A/84", "chain": "A", "seqid": 84,
             "icode": "", "altloc": "", "resname": "ILE",
             "score_pct": 0.0, "chis": [301.0, 96.0]}]
    return {
        "model": {"path": "/x.cif", "n_atoms": 3964,
                  "n_ordered_waters": 0, "chains": ["A"]},
        "maps_used": S.measured("/x.mtz", "a fixture"),
        "local_validation": {"rotamer": S.measured(
            1, "a fixture", n_scored=434, residues=["A/84"],
            outliers=rows)},
    }


def _refinable_state(*, kind="isotropic", n_aniso=0, n_tls=0,
                     r_free=0.3048, r_work=0.2267):
    """A state a whole-model refinement can be proposed on, or not.

    Built with the state record's own `measured`. The displacement
    model is placed under `what_is_modelled`, where the producer puts
    it, so the guard is exercised on the path it reads in a real state.
    """
    from depverdict.orchestrate import state as S
    return {
        "model": {"path": "/x.cif", "n_atoms": 3964,
                  "n_ordered_waters": 0},
        "global_fit": {"recalculated": {
            "r_free": S.measured(r_free, "zero-cycle REFMAC"),
            "r_work": S.measured(r_work, "zero-cycle REFMAC")}},
        "what_is_modelled": {
            "b_factor_model": S.measured(
                kind, "gemmi", n_atoms_anisotropic=n_aniso,
                n_atoms=3964),
            "tls_records": S.measured(n_tls, "tls.groups", groups=[])},
    }

@pytest.fixture(scope="module")
def state_with_clashing_waters():
    """The input that reaches the delete arm and its recommendation.

    `S11` requires three conditions, and a fixture missing any one
    exercises a refusal: ordered waters are modelled, a map reached the
    decision, and a close contact is measured. Without the map the
    operation would delete nothing, because a clash alone yields
    REVIEW and REVIEW is never removed.
    """
    return {
        "model": {"path": "/x.cif", "n_atoms": 2000,
                  "n_ordered_waters": 184},
        "maps_used": {"status": P.MEASURED, "path": "/x.mtz"},
        "independent_quality": {
            "clashscore": {"status": P.MEASURED, "value": 7.29}},
    }


def test_the_source_and_the_registry_declare_the_same_branches():
    """The ids are parsed from the file, not read from the registry.

    A branch written and never registered, or registered under a
    different id from the one in its decorator, is invisible to a
    registry walk and visible here.
    """
    assert P.declared_branch_ids() == sorted(P.BRANCHES), (
        "the branch ids in this module's source and the ids it "
        "registered at import are not the same set")


def test_the_b_treatment_constraint_is_stated_and_suppresses_nothing():
    """`S10` states why a refinement will refuse.

    On a model carrying anisotropic parameters and TLS groups the
    branch fires once, does not recommend, and names the TLS groups in
    its reason. A refinement under the arm's keywords would discard the
    deposited treatment: measured on one structure, R-free rose by
    0.0277, and a control showed that neither the restraints nor a
    preceding geometry correction caused the rise. Three of four
    structures in one series carry anisotropic parameters.
    """
    st = _i_anisotropic_b()
    d = P.decide(st)
    hits = [r for r in ((d.get("recommended") or [])
                        + (d.get("not_recommended") or []))
            if r.get("branch", "").startswith("S10")]
    assert len(hits) == 1, hits
    assert hits[0].get("action") != P.RECOMMEND, hits[0]
    assert "TLS group" in hits[0]["because"]


def test_the_b_treatment_branch_is_silent_on_an_isotropic_model():
    """The negative half: `S10` does not fire on an isotropic model.

    An isotropic model with no TLS groups is what the refinement arm's
    keywords describe, so the branch has nothing to report on it.
    """
    import copy
    st = copy.deepcopy(_i_anisotropic_b())
    st["what_is_modelled"]["b_factor_model"] = measured(
        "isotropic", n_atoms_anisotropic=0, n_atoms=8155)
    st["what_is_modelled"]["tls_records"] = measured(0, groups=[])
    d = P.decide(st)
    hits = [r for r in ((d.get("recommended") or [])
                        + (d.get("not_recommended") or []))
            if r.get("branch", "").startswith("S10")]
    assert not hits, hits


def test_a_blocked_main_chain_outlier_is_reported_not_dropped():
    """A main-chain outlier the refinement cannot correct stays in the
    record.

    `refine.refmac` refuses a model whose displacement treatment its
    keywords cannot reproduce, so a refinement recommended on such a
    model could not execute. `S09` still fires on the row. It does not
    recommend, it states that the outlier is not corrected here, and it
    names the TLS groups and what would unblock the correction.
    """
    st = _i_backbone_angle()
    wim = st.setdefault("what_is_modelled", {})
    wim["b_factor_model"] = measured(
        "mixed", n_atoms_anisotropic=7933, n_atoms=8155)
    wim["tls_records"] = measured(2, groups=[{"group": 0}])
    d = P.decide(st)
    hits = [r for r in ((d.get("recommended") or [])
                        + (d.get("not_recommended") or []))
            if r.get("branch", "").startswith("S09")]
    assert hits, (
        "S09 must still fire on the row: a main-chain outlier that "
        "vanishes from the record reads as there being nothing to do")
    assert hits[0].get("action") != P.RECOMMEND, (
        "S09 must NOT recommend an operation that cannot execute on "
        "this model")
    because = hits[0]["because"]
    assert "NOT corrected here" in because, because
    assert "TLS group" in because, because
    # The reason also says what would unblock the correction.
    assert "residual or total" in because, because


def test_a_main_chain_outlier_goes_to_a_restrained_refinement():
    """Main-chain geometry is corrected, not weighed against density.

    A main-chain outlier goes to a restrained refinement,
    `refine.external.solve`, and not to a local rotation. `R15`'s
    operation rotates a bond graph onto the library ideal, which moves
    one atom, so the density can refuse it on a weakly ordered site:
    on one entry `9` of `13` report-flagged corrections were declined
    that way, with reasons of the form "CZ has fallen 1.19 sigma". A
    main-chain outlier is a statement about the model's chemistry that
    holds whatever the local density is.
    """
    st = _i_backbone_angle()
    rec = P.decide(st).get("recommended") or []
    s09 = [r for r in rec if r.get("branch", "").startswith("S09")]
    assert s09, [r.get("branch") for r in rec]
    assert s09[0]["operation"] == "refine.external.solve", s09[0]
    # `R15` does not also recommend the row. Otherwise one row would be
    # recommended twice, by two instruments that answer to different
    # evidence.
    assert not [r for r in rec if r.get("branch", "").startswith("R15")], (
        "R15 also recommended a main-chain row")


def test_a_side_chain_outlier_still_goes_to_the_local_operation():
    """The negative half: a side-chain row reaches `R15` and not `S09`.

    A side-chain rotation moves one atom, and the map is the only
    evidence of whether the new position is supported. These rows
    therefore stay with `R15`, which applies the density check.
    """
    import copy
    st = copy.deepcopy(_i_backbone_angle())
    for row in st["validation_flags"]["angle"]["outliers"]:
        row["atoms"] = ["CA", "CB", "CG"]
    rec = P.decide(st).get("recommended") or []
    assert [r for r in rec if r.get("branch", "").startswith("R15")], (
        f"a side-chain row must still reach R15: "
        f"{[r.get('branch') for r in rec]}")
    assert not [r for r in rec if r.get("branch", "").startswith("S09")], (
        "S09 took a side-chain row")


def test_the_backbone_classifier_reads_atom_names_both_ways():
    """`tau` is main chain by construction and `CA-CB-CG` is not.

    The classification is by atom name, not by residue or distance, so
    a side-chain angle at CB stays out of the main-chain route.
    """
    assert P._is_backbone_row({"kind": "tau"})
    assert P._is_backbone_row({"kind": "angle", "atoms": ["N", "CA", "C"]})
    assert P._is_backbone_row({"kind": "bond", "atoms": ["CA", "C"]})
    assert not P._is_backbone_row({"kind": "angle",
                                   "atoms": ["CA", "CB", "CG"]})
    assert not P._is_backbone_row({"kind": "angle", "atoms": ["N", "CA",
                                                              "CB"]})
    assert not P._is_backbone_row({"kind": "rsrz"})
    assert not P._is_backbone_row({"kind": "clash"})


def test_the_clash_route_is_drivable_end_to_end():
    """A clash-only entry produces an operation the driver can run.

    `S08` recommends `geometry.declash`, whose signature names
    `out_path`. `decide_next` returns it because three things hold: the
    operation is declared in `policy.OPERATIONS`, `out_path` is in
    `driver.DRIVER_SUPPLIES`, which the adapter consults, and
    `_build_kwargs` can derive one.
    """
    st = _i_clash_with_overlap()
    rec = [r for r in (P.decide(st).get("recommended") or [])]
    assert [r.get("operation") for r in rec] == ["geometry.declash"], rec
    nxt = P.decide_next(st)
    assert nxt is not None, (
        "a clash-only entry must propose an operation, not None")
    assert nxt["operation_id"] == "geometry.declash", nxt


def test_a_clash_row_with_no_overlap_proposes_nothing_and_does_not_raise():
    """The negative half: a state that recommends nothing returns None.

    `decide_next` raises only where a recommendation exists and none
    can be driven. A state on which the tree declines is not a fault,
    so `decide_next` returns None on it.
    """
    import copy
    st = copy.deepcopy(_i_clash_with_overlap())
    for o in st["validation_flags"]["clash"]["outliers"]:
        o["clashmag"] = None
    rec = P.decide(st).get("recommended") or []
    assert not rec, rec
    assert P.decide_next(st) is None


def test_every_operation_has_exactly_one_declared_route():
    """Each operation's route has one source.

    `ROUTE_OF_OPERATION` is derived from `OPERATIONS`, every row of
    which carries its own `route`. A recommendation whose route is None
    is read by `clearance_rate` as a route that applied nothing, and
    `R20` cites `<route>.applied`, so the map has to agree with the
    table. The assertion is the property, not a list of names: every
    operation's route in the map is the one its own table row declares.
    A conflict raises at import.
    """
    for op in P.OPERATIONS:
        own = getattr(op, "route", None)
        if not own:
            continue
        assert P.ROUTE_OF_OPERATION.get(op.name) == own, (
            f"{op.name}: the table declares {own!r} and the map says "
            f"{P.ROUTE_OF_OPERATION.get(op.name)!r}")


def test_every_routed_operation_has_a_route_evidence_entry():
    """`R20` cites `<route>.applied`, so the route must be in the table.

    A route named by an operation and absent from
    `ROUTE_EVIDENCE_DEFAULT` makes that citation a path the record
    does not hold, which the justification check then fails on.
    """
    missing = sorted({
        r for r in P.ROUTE_OF_OPERATION.values()
        if r and r not in P.ROUTE_EVIDENCE_DEFAULT})
    assert not missing, (
        f"these routes are named by an operation and have no entry in "
        f"ROUTE_EVIDENCE_DEFAULT, so R20 would cite a path the record "
        f"does not hold: {missing}")


def test_the_order_constants_are_not_duplicated_in_this_module():
    """`orchestrate.phases` owns the order constants and the policy
    reads them.

    `_rank` orders by `SUBJECT_ORDER` and `NON_NEGOTIABLE_ROUTES`. The
    policy holds no module-level copy of either and returns the owner's
    objects, so the ranking reads the same values as the phase table.
    """
    import depverdict.orchestrate.phases as _ph
    assert not hasattr(P, "SUBJECT_ORDER"), (
        "the policy holds a module-level copy; `_rank` would read it "
        "and could diverge from the phase table")
    assert not hasattr(P, "NON_NEGOTIABLE_ROUTES"), "likewise"
    assert P._subject_order() is _ph.SUBJECT_ORDER
    assert P._non_negotiable_routes() is _ph.NON_NEGOTIABLE_ROUTES


def test_the_protein_is_corrected_before_the_ligand():
    """The subject key ranks a protein correction before a ligand one.

    A ligand's pose is meaningful only against the pocket around it. A
    ligand corrected first is accepted against a protein not yet
    corrected, and a later protein correction moves the pocket under a
    pose that is not revisited.

    The subject key sits above the non-negotiable tier, so a covalent
    correction on a ligand still waits for the protein: the tier orders
    what kind of defect is corrected and the subject key orders whose.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    recs = [{"route": "covalent_geometry", "where": "A/702",
             "comp": "PNM"},
            {"route": "real_space_refit", "where": "A/120",
             "comp": "LEU"},
            {"route": "covalent_geometry", "where": "A/126",
             "comp": "TRP"},
            {"route": "covalent_geometry", "where": "B/1",
             "comp": "HOH"}]
    order = P._rank([dict(r) for r in recs], T)
    subjects = [P._subject_of(r) for r in order]
    assert subjects == sorted(
        subjects, key=lambda s: P._subject_order().index(s)), subjects
    # The ligand's covalent correction waits, even though covalent
    # geometry is in the non-negotiable tier and real-space fit is not.
    ligand_at = subjects.index("ligand")
    protein_rs = next(i for i, r in enumerate(order)
                      if r["route"] == "real_space_refit")
    assert protein_rs < ligand_at, (
        f"a protein real-space refit must precede a LIGAND covalent "
        f"correction: {[(P._subject_of(r), r['route']) for r in order]}")


def test_identifying_a_component_moves_no_atom():
    """Identity is settled before the protein-then-ligand order applies.

    Identification is a precondition and not a step in that order,
    which holds because it moves nothing: it changes a component code
    and its atom names. A component whose code is not in the dictionary
    cannot be refined or scored, and `density-fitness` stops on one
    with a message of the form "missing information for compound PEN".
    """
    op = next(o for o in P.OPERATIONS
              if o.name == "ligand.identify_component")
    assert op.claims == P.CLAIMS_NOTHING, op.claims


def test_the_subject_is_read_from_the_component_not_the_operation():
    """One operation corrects a protein bond and a ligand bond.

    The subject is therefore read from the component. Keyed on the
    operation, both corrections would fall in one group and the key
    would order nothing.
    """
    assert P._subject_of({"comp": "TRP"}) == "protein"
    assert P._subject_of({"comp": "PNM"}) == "ligand"
    assert P._subject_of({"comp": "HOH"}) == "solvent"
    # The same route with two subjects, so the order between them comes
    # from the subject key.
    a = {"route": "covalent_geometry", "comp": "TRP", "where": "A/1"}
    b = {"route": "covalent_geometry", "comp": "PNM", "where": "A/702"}
    assert P._subject_rank(a) < P._subject_rank(b)
    # A row with no component defaults to protein. A protein correction
    # ordered early costs nothing, and a ligand correction ordered
    # early is what the key prevents.
    assert P._subject_of({"where": "A/1"}) == "protein"


def test_standard_geometry_outranks_every_other_route():
    """The non-negotiable routes precede every other route.

    Standard geometry is corrected first, then the other routes where
    the density supports them. The tier is applied before the clearance
    rate. In the shipped table `real_space_refit` carries a measured
    rate of `0.0`, none cleared of those applied, and by the rate rule
    alone a measured route precedes an unmeasured one, which would put
    it above a part of standard geometry that holds whatever the data.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    recs = [{"route": "declash", "where": "B/273"},
            {"route": "rotamer_ncs", "where": "B/121"},
            {"route": "real_space_refit", "where": "A/120"},
            {"route": "covalent_geometry", "where": "A/126"},
            {"route": "link_angle", "where": "A/300"}]
    order = [r["route"] for r in P._rank([dict(r) for r in recs], T)]
    # The assertion is an invariant, not a count: every non-negotiable
    # route present here precedes every route that is not one, whatever
    # the tier's size. The fixture carries two of the tier's routes, so
    # a slice of the tier's length would not test it.
    tier = set(P._non_negotiable_routes())
    present = [r for r in order if r in tier]
    assert present, (
        "no non-negotiable route is in this fixture, so the control "
        "cannot exhibit the defect")
    last_nn = max(order.index(r) for r in present)
    first_other = min((i for i, r in enumerate(order)
                       if r not in tier), default=None)
    assert first_other is not None, order
    assert last_nn < first_other, (
        f"standard geometry must come first whatever any rate says. "
        f"{order[first_other]} at {first_other} precedes a "
        f"non-negotiable route at {last_nn}: {order}")
    # `real_space_refit` carries a measured rate, so the test exercises
    # the conflict between the tier and the rate.
    assert P.clearance_rate(T, "real_space_refit") is not None, (
        "this control depends on real_space_refit being measured; "
        "with no rate it cannot exhibit the defect")


def test_evidence_still_orders_everything_below_the_hierarchy():
    """The negative half: below the tier the evidence still orders.

    The tier is an exception to the rate rule and does not replace it.
    Of two routes outside the tier, `real_space_refit`, which carries a
    measured rate, precedes `rotamer_ncs`, which carries none.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    recs = [{"route": "rotamer_ncs", "where": "A/1"},
            {"route": "real_space_refit", "where": "A/2"}]
    order = [r["route"] for r in P._rank([dict(r) for r in recs], T)]
    assert order[0] == "real_space_refit", (
        f"a measured route must still come first below the hierarchy: "
        f"{order}")
    assert P.clearance_rate(T, "rotamer_ncs") is None, order


def test_the_backbone_branch_decides_before_the_local_one():
    """Backbone non-negotiables are settled first.

    `S09` routes a main-chain outlier to a restrained refinement and
    `R15` would rotate one atom and let the density refuse it. The
    branch order is what makes the first reach the row, so the order is
    asserted here.
    """
    s09 = P.BRANCHES["S09_backbone_geometry_goes_to_a_restrained_refinement"]
    r15 = P.BRANCHES["R15_geometry_correction_is_indicated"]
    assert s09.order < r15.order, (
        f"S09 at {s09.order} must decide before R15 at {r15.order}")


def test_the_declared_class_order_is_live_against_the_SHIPPED_table():
    """The declared order applies wherever a route has no measured rate.

    The declared class order is a tie-break within the unmeasured
    routes, so it orders them whether or not a measured route is in the
    same list. `clearance_rate` reads `applied` and `cleared`, not
    `tracked_artefact`, and three routes in the shipped table carry
    figures, so a list of recommendations commonly holds a measured
    route.

    The control ranks against the shipped table and not an empty one.
    In `{}` every rate is absent by construction, and the case of a
    measured route beside unmeasured ones does not arise.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    rates = {r: P.clearance_rate(T, r) for r in T}
    measured = {r: v for r, v in rates.items() if v is not None}
    assert measured, (
        "this control depends on the shipped table carrying at least "
        "one measured route; with none, it cannot exhibit the defect")

    recs = [{"route": "covalent_geometry", "where": "A/702"},
            {"route": "link_angle", "where": "A/120"},
            {"route": "declash", "where": "B/273"},
            {"route": "rotamer_ncs", "where": "B/121"}]
    order = [r["route"] for r in P._rank([dict(r) for r in recs], T)]

    # Evidence keeps precedence.
    assert rates.get(order[0]) is not None, (
        f"a measured route must rank first: {order}")

    # The declared order still orders the unmeasured routes.
    unm = [r for r in order if rates.get(r) is None]
    want = [r for r in P.CLASS_PRIORITY_WITHOUT_EVIDENCE if r in unm]
    assert unm == want, (
        f"among routes with no measured rate the declared order must "
        f"apply even when a measured row is present: got {unm}, "
        f"declared {want}")


def test_a_higher_clearance_rate_beats_a_better_declared_class():
    """`covalent_geometry` precedes `real_space_refit`.

    Both carry a measured rate in the shipped table, 1.0 and 0.0, so
    the declared class order is not consulted for either. The declared
    order stands in for evidence only where a rate is absent.
    `covalent_geometry` is also in the non-negotiable tier, which gives
    the same order here.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    recs = [{"route": "real_space_refit", "where": "A/1"},
            {"route": "covalent_geometry", "where": "A/2"}]
    order = [r["route"] for r in P._rank([dict(r) for r in recs], T)]
    assert order[0] == "covalent_geometry", order


def test_cross_route_order_does_not_depend_on_the_other_rows():
    """Two unmeasured routes order the same whatever else is ranked.

    No ranking key depends on a property of the whole list, so the
    relative order of two rows does not change with a third row in the
    same call, and one run's ranking predicts the next.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    pair = [{"route": "declash", "where": "B/273"},
            {"route": "link_angle", "where": "A/120"}]
    alone = [r["route"] for r in P._rank([dict(r) for r in pair], T)]
    plus = [r["route"] for r in P._rank(
        [dict(r) for r in pair]
        + [{"route": "covalent_geometry", "where": "A/702"}], T)
        if r["route"] != "covalent_geometry"]
    assert alone == plus, (alone, plus)


def test_every_branch_is_reached_by_some_input(decisions):
    """Every declared branch fires on some input.

    The ids are read from the source and not from the results, so a
    branch that is added and never exercised fails this control.
    """
    reached = set()
    for d in decisions.values():
        for r in d["recommended"] + d["not_recommended"]:
            reached.add(r["branch"])
    declared = set(P.declared_branch_ids())
    missing = sorted(declared - reached)
    print(f"\nbranches declared {len(declared)}, reached {len(reached)}")
    for name, d in sorted(decisions.items()):
        got = sorted({r["branch"] for r in
                      d["recommended"] + d["not_recommended"]})
        print(f"  {name}: {', '.join(got)}")
    assert not missing, (
        "these branches were declared and no input reached them: "
        + ", ".join(missing))


def test_both_arms_of_the_unmodelled_density_branch_fire():
    """One branch with two different answers, each reached by an input."""
    away = P.decide(INPUTS["unmodelled lobes away from the atoms"]())
    none = P.decide(INPUTS["no unmodelled lobe passed the bars"]())
    bid = "S05_unmodelled_density_means_a_missing_atom"
    a = [r for r in none["not_recommended"] if r["branch"] == bid]
    b = [r for r in away["not_recommended"] if r["branch"] == bid]
    assert a and a[0]["action"] == P.NO_OPERATION
    assert b and b[0]["action"] == P.NOT_APPLICABLE
    assert "MISSING" in b[0]["because"]


def test_every_justification_resolves_in_the_record_it_was_given(
        full_state_with_values, full_state_as_emitted, truncated_state):
    """Every justification holds in the record the branch was given.

    Each `fired_on` entry names a path into the state record. Every one
    is resolved again here and compared with the value the branch quoted.
    A branch keyed on anything other than a measurement in the record
    has no path to resolve and cannot fill the field.
    """
    pairs = [(name, fn()) for name, fn in INPUTS.items()]
    pairs += [("full length, rsrz supplied", full_state_with_values),
              ("full length, as emitted", full_state_as_emitted),
              ("truncated", truncated_state)]
    total_v = total_t = 0
    for name, state in pairs:
        d = P.decide(state)
        v = P.verify_justifications(d, state)
        total_v += v["verified"]
        total_t += v["templates_not_resolved"]
        assert v["failed"] == 0, (
            f"{name}: {v['failed']} justification(s) do not hold in the "
            f"record: {v['problems']}")
        assert v["derived_inputs_unresolvable"] == 0, (
            f"{name}: a derived quantity was computed from a path this "
            f"record does not hold: {v['problems']}")
    print(f"\njustifications resolved and compared: {total_v}")
    print(f"template paths not resolved (a family, not one field): "
          f"{total_t}")
    assert total_v > 0, "nothing was actually resolved, so nothing was checked"


def test_the_justification_check_can_be_made_to_fail():
    """The justification check fails on a planted fault.

    Three ways a justification can be wrong are each planted and each
    is required to be caught: a value the record does not hold, a path
    the record does not have, and a claim of absence about a field the
    record does hold.
    """
    st = INPUTS["a correction the density supports"]()
    d = P.decide(st)
    assert P.verify_justifications(d, st)["failed"] == 0

    wrong_value = json.loads(json.dumps(d))
    wrong_value["recommended"][0]["fired_on"][0]["value"] = -99.0
    v = P.verify_justifications(wrong_value, st)
    assert v["failed"] == 1 and v["problems"][0]["kind"] == "disagrees"

    wrong_path = json.loads(json.dumps(d))
    wrong_path["recommended"][0]["fired_on"][0]["quantity"] = \
        "validation_flags.angle.outliers[99].z_library"
    v = P.verify_justifications(wrong_path, st)
    assert v["failed"] == 1 and v["problems"][0]["kind"] == "unresolvable"

    wrong_absence = json.loads(json.dumps(d))
    wrong_absence["recommended"][0]["fired_on"][0]["comparison"] = \
        P.ABSENT_VERB
    v = P.verify_justifications(wrong_absence, st)
    assert v["failed"] == 1
    assert v["problems"][0]["kind"] == "claimed absent and present"
    print(f"\nthe justification check caught all three planted faults")


def test_a_row_quotes_its_own_value_and_not_its_neighbour_s():
    """Each row quotes the value of the residue it names.

    The flag classes carry two lists in different orders: `residues` is
    sorted and `outliers` is in report order. A row is matched to its
    outlier by residue and indexed into `outliers`, never by position
    in `residues`, so the RSRZ a branch quotes is the one at the path
    it names.
    """
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        3, residues=["B/10", "B/20", "B/30"],
        outliers=[{"where": "B/30", "resname": "LEU", "rsrz": 9.0},
                  {"where": "B/10", "resname": "LEU", "rsrz": 3.0},
                  {"where": "B/20", "resname": "LEU", "rsrz": 5.0}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    d = P.decide(st)
    quoted = {}
    for r in d["not_recommended"]:
        if r["branch"] != "R06_gap_is_beyond_what_a_refit_reaches":
            continue
        quoted[r["where"]] = r["fired_on"][0]["value"]
    assert quoted == {"B/10": 3.0, "B/20": 5.0, "B/30": 9.0}, quoted
    assert P.verify_justifications(d, st)["failed"] == 0
    print(f"\nvalues quoted per residue: {quoted}")


def test_a_label_with_no_outlier_row_is_carried_rather_than_indexed():
    """A residue the record flags and says nothing else about keeps its
    row and gets no index into a list it is not in."""
    st = base_state()
    st["validation_flags"]["rsrz"] = measured(
        2, residues=["B/10", "B/20"],
        outliers=[{"where": "B/20", "resname": "LEU", "rsrz": 5.0}])
    st["rsr_per_rsrz"] = {"by_type": {"LEU": 0.0347}}
    d = P.decide(st)
    assert d["coverage"]["rows_read"] == 2
    missing = [r for r in d["not_recommended"]
               if r["where"] == "B/10"]
    assert missing and missing[0]["branch"] == \
        "R05_real_space_gap_cannot_be_computed"
    assert P.verify_justifications(d, st)["failed"] == 0


def test_every_recommendation_names_a_measurement(decisions):
    """Every entry names the measurement it fired on. `_rec` raises
    rather than emit an entry without one, and this asserts the property
    on every entry produced."""
    for name, d in decisions.items():
        for r in d["recommended"] + d["not_recommended"]:
            assert r["fired_on"], f"{name}: {r['branch']} named nothing"
            for f in r["fired_on"]:
                assert f["quantity"], f"{name}: {r['branch']} empty path"


# ---------------------------------------------------- the real structures

def test_the_full_length_structure_reaches_no_operation_on_its_disorder(
        full_state_with_values):
    """The tree derives the disorder verdicts from the measurements.

    Four segments of one chain carry most of the real-space flags. Three
    of them have a counterpart in the ordered chain and all three carry
    about half its difference-density excursions at the same local noise,
    which is the signature of MOBILE and not MISPLACED. Their flags are
    correct, and an operation that lowered them would model order that
    was not observed.
    """
    d = P.decide(full_state_with_values)
    mobile = [r for r in d["not_recommended"]
              if r["branch"] == "R02_segment_is_mobile"]
    assert mobile, "no flagged residue was placed in a mobile segment"
    assert all(r["action"] == P.NO_OPERATION for r in mobile)
    segs = sorted({r["segment"] for r in mobile})
    print(f"\nfull length: {len(mobile)} flagged residue(s) in mobile "
          f"segments {segs}")
    assert set(segs) == set(E["mobile_segments"]), (
        "the three segments with an ordered counterpart are the three "
        "this project measured as mobile")
    undecided = [r for r in d["not_recommended"]
                 if r["branch"] == "R04_segment_signatures_do_not_separate"]
    assert undecided, (
        "one segment has no ordered counterpart, so its second "
        "signature is absent and it must come back undecided rather "
        "than mobile")
    assert all(E["undecided_segment"] == r["segment"]
               for r in undecided)


def test_the_tree_encodes_the_corrected_segment_finding_and_says_where(
        full_state_with_values):
    """The tree's segment verdicts are compared with the recorded ones,
    and the two differences are reported.

    Two measurements bear on the same question. One reads the
    difference-density signature as a single maximum and records one
    segment as BOTH SIGNATURES. The other reads the distribution of
    excursions: that segment carries half the ordered copy's excursions
    at the same local noise, which is MOBILE, because a misplaced chain
    leaves more difference density, not less.

    The tree derives from the distribution, so it differs from the
    recorded verdict there, and the coverage block reports both values.
    The second difference is one of coverage: the distribution
    measurement has no profile for the segment whose counterpart in the
    other chain is disordered too, so the tree returns UNDECIDED where
    the record says
    MOBILE.
    """
    d = P.decide(full_state_with_values)
    bad = {b["segment"]: (b["record_says"], b["derived_here"])
           for b in d["coverage"]["segment_verdict_disagreements"]}
    print(f"\nsegment verdicts where the tree and the record differ:")
    for seg, (rec, got) in sorted(bad.items()):
        print(f"  {seg}: the record says {rec}, this tree derives {got}")
    assert bad == {k: tuple(v) for k, v in
                   E["verdict_disagreements"].items()}, bad


def test_the_full_length_structure_recommends_only_the_refinement(
        full_state_with_values):
    """The full-length structure reaches one recommendation, the
    refinement under the report's own targets.

    Its covalent-geometry rows are refused by the density or span a
    peptide bond, its real-space flags are mostly correct descriptions of
    disorder, and no row carries the density evidence a coordinate edit
    requires. The refinement under the report's own targets needs none of
    that: it needs the report to state a target and a sigma, and the
    angle not to span a polymer link.

    The refinement branch does not apply the ceiling. The ceiling is the
    report's Z for an angle on the library's ideal, which bounds the
    route that rotates onto that ideal and says nothing about a route
    restraining the report's own mean. On these rows the ceiling is not
    computable.
    """
    d = P.decide(full_state_with_values)
    assert [r["branch"] for r in d["recommended"]] == [
        "S07_correct_the_angles_under_the_report_s_own_targets"], (
        "the tree recommended an operation on a structure whose record "
        f"supports none: {[r['branch'] for r in d['recommended']]}")
    by_branch = {}
    for r in d["not_recommended"]:
        by_branch[r["branch"]] = by_branch.get(r["branch"], 0) + 1
    print("\nfull length, rows by branch:")
    for k in sorted(by_branch):
        print(f"  {by_branch[k]:4d}  {k}")
    assert d["coverage"]["rows_reaching_no_branch"] == 0


def test_the_truncated_structure_is_nearly_empty(truncated_state):
    """The truncated structure reaches one recommendation, the
    refinement under the report's own targets.

    Its rotamer flags need a consensus across copies and it has one
    polymer chain. Its remaining geometry rows carry no density evidence,
    so every coordinate edit is refused. Its flagged angles all carry
    the report's own target and sigma and none spans a polymer link, so
    the refinement route can act on them and is recommended. As in the
    previous control, the ceiling is not applied to that route.
    """
    d = P.decide(truncated_state)
    assert [r["branch"] for r in d["recommended"]] == [
        "S07_correct_the_angles_under_the_report_s_own_targets"]
    acts = {}
    for r in d["not_recommended"]:
        acts[r["action"]] = acts.get(r["action"], 0) + 1
    print(f"\ntruncated: {d['coverage']['rows_read']} rows, "
          f"actions {acts}")
    one_chain = [r for r in d["not_recommended"]
                 if r["branch"] == "R19_the_route_needs_more_than_one_copy"]
    assert one_chain, (
        "this structure has one polymer chain and its rotamer flags must "
        "come back not applicable for that measured reason")


def test_the_two_structures_differ_as_the_record_says(
        full_state_with_values, truncated_state):
    """The same tree, two structures, two different answers."""
    a = P.decide(full_state_with_values)
    b = P.decide(truncated_state)
    rows_a, rows_b = a["coverage"]["rows_read"], b["coverage"]["rows_read"]
    print(f"\nrows read: the full-length construct {rows_a}, the truncated construct {rows_b}")
    assert rows_a > rows_b * 5, (
        "the full-length structure carries far more flags than the "
        "truncated one, which is the project's own measurement of the "
        "two structures' real-space outlier percentages")
    branches_a = {r["branch"] for r in a["not_recommended"]}
    branches_b = {r["branch"] for r in b["not_recommended"]}
    assert branches_a != branches_b


def test_the_missing_rsrz_value_changes_the_answer(
        full_state_with_values, full_state_as_emitted):
    """The per-residue RSRZ value decides which branches a row reaches.

    The state record emits the real-space class as a count and a list of
    residue labels. Without a per-residue RSRZ value the gap to the bar
    cannot be computed, so every real-space row comes back NO VERDICT
    and the tree names the absent extension. The two runs below differ
    only in that one field.
    """
    emitted = P.decide(full_state_as_emitted)
    supplied = P.decide(full_state_with_values)
    novalue = [r for r in emitted["not_recommended"]
               if r["branch"] == "R05_real_space_gap_cannot_be_computed"]
    assert novalue, (
        "with no RSRZ value the tree must say the gap cannot be computed")
    assert all(r["action"] == P.NO_VERDICT for r in novalue)
    assert "validation_flags.rsrz.outliers" in \
        emitted["coverage"]["extensions_absent"]
    reached_e = {r["branch"] for r in emitted["not_recommended"]}
    reached_s = {r["branch"] for r in supplied["not_recommended"]}
    print(f"\nbranches only reachable once the RSRZ value is supplied: "
          f"{sorted(reached_s - reached_e)}")
    assert "R06_gap_is_beyond_what_a_refit_reaches" in reached_s
    assert "R06_gap_is_beyond_what_a_refit_reaches" not in reached_e


def test_no_residue_above_the_settled_sequence_is_acted_on(
        full_state_with_values, truncated_state):
    """No row above the settled sequence is acted on.

    The limit is supplied as a measured field and enforced by branch
    `R01`. Rows above it are held by that branch, and no row above it is
    recommended or referred to the depositor.
    """
    for name, state in (("full length", full_state_with_values),
                        ("truncated", truncated_state)):
        d = P.decide(state)
        held = [r for r in d["not_recommended"]
                if r["branch"] == "R01_residue_identity_is_not_settled"]
        assert held, f"{name}: nothing was held on the sequence question"
        for r in d["recommended"] + d["not_recommended"]:
            if r["action"] in (P.RECOMMEND, P.DEPOSITOR_DECISION):
                n = P._seqid(r.get("where") or "")
                assert n is None or n <= SETTLED_TO, (
                    f"{name}: {r['branch']} acted on {r['where']}, which "
                    f"is above the settled sequence")
        print(f"\n{name}: {len(held)} row(s) held above residue "
              f"{SETTLED_TO}")


# -------------------------------------------------- the negative control

def test_an_operation_that_is_indicated_is_recommended():
    """A state where an operation is indicated produces that operation.

    The input is a per-monomer angle at Z -5.47 against the restraint
    library, inside one residue so a per-monomer restraint set defines
    it, with density evidence showing that the worst moved atom falls
    0.08 sigma against the 0.30 permitted. That is the shape of the
    rotation route, whose corrections have been judged by an instrument
    with no part in selecting them.
    """
    d = P.decide(INPUTS["a correction the density supports"]())
    assert d["recommended"], (
        f"an indicated correction was not recommended: "
        f"{d['not_recommended']}")
    # The refinement route reaches the same state. The two are different
    # operations with different costs and a depositor chooses between
    # them. This test is about the rotation route, so it selects that
    # route by name and does not assert how many routes the state
    # supports.
    rot = [r for r in d["recommended"]
           if r["branch"] == "R15_geometry_correction_is_indicated"]
    assert len(rot) == 1, [r["branch"] for r in d["recommended"]]
    r = rot[0]
    assert r["operation"] == "geometry.apply"
    assert r["rank"] == 1, (
        "the rotation route is the one whose corrections have been "
        "judged by an instrument that had no part in selecting them, so "
        "it ranks first where both apply")
    assert r["precondition"]["operation"] == P.PRE_WRITE_GATE
    assert r["precondition"]["status"] == "AVAILABLE"
    print(f"\nrecommended: {r['operation']} at {r['where']}")
    print(f"  because: {r['because'][:120]}...")
    print(f"  rank keys: {r['rank_keys']}")


def test_the_gate_is_a_precondition_and_an_absent_judge_is_not_a_pass():
    st = INPUTS["a correction the density supports"]()
    st["independent_quality"]["clashscore"] = not_measured(
        "MolProbity could not be run here, so NOTHING was measured")
    d = P.decide(st)
    # Two routes reach this state: the per-operation rotation and the
    # refinement under the report's own targets. This test is about the
    # precondition, so it asserts it on the route it names and not on a
    # count of the routes the state supports.
    assert d["recommended"], "no route reached a state that supports one"
    rot = [r for r in d["recommended"]
           if r["operation"] == "geometry.apply"]
    assert len(rot) == 1, [r["operation"] for r in d["recommended"]]
    assert rot[0]["precondition"]["status"] == "COULD NOT RUN"
    assert any(r["branch"] == "S03_the_judge_could_not_be_run"
               for r in d["not_recommended"])


def test_ranking_puts_the_measured_route_first():
    """Two recommendations from two routes, ordered by the first key."""
    st = INPUTS["a correction the density supports"]()
    reach = INPUTS["an rsrz row within a refit's measured reach"]()
    st["validation_flags"]["rsrz"] = reach["validation_flags"]["rsrz"]
    st["rsr_per_rsrz"] = reach["rsr_per_rsrz"]
    st["sidechain_evidence"] = reach["sidechain_evidence"]
    d = P.decide(st)
    ops = [r["operation"] for r in d["recommended"]]
    # The refinement route also reaches this state. It is excluded here
    # because this test is about the order of the two routes it names.
    named = [o for o in ops
             if o in ("geometry.apply", "real_space.apply_fits")]
    assert named == ["geometry.apply", "real_space.apply_fits"], ops
    rates = [r["rank_keys"]["route_clearance_rate"]
             for r in d["recommended"]
             if r["operation"] in ("geometry.apply",
                                   "real_space.apply_fits")]
    assert rates == [1.0, 0.0], rates
    print(f"\nranked: {ops} by clearance rate {rates}")
    assert "never compared across routes" in P.RANKING_BASIS


def test_an_unmeasured_route_ranks_below_a_measured_one_and_says_so():
    d = P.decide(INPUTS["a side chain the profile says can be "
                        "truncated"]())
    rows = [r for r in d["not_recommended"]
            if r["branch"] == "R10_truncation_is_a_depositor_decision"]
    assert rows and rows[0]["action"] == P.DEPOSITOR_DECISION
    assert P.clearance_rate(P.ROUTE_EVIDENCE_DEFAULT,
                            "sidechain_truncation") is None


# --------------------------------------------------------- the operations

def test_every_operation_exists_with_the_signature_claimed():
    """Every operation the tree can name exists with the signature
    claimed.

    Each operation is imported and its live signature read. A module this
    checkout does not carry has status COULD NOT IMPORT. It is printed
    with the module named and counted under COULD NOT RUN, and it is not
    counted as verified.
    """
    rows = P.check_operations()
    bad = [r for r in rows if r["status"] in ("MISSING FUNCTION",
                                              "SIGNATURE CHANGED",
                                              "COULD NOT READ SIGNATURE")]
    unrun = [r for r in rows if r["status"] == "COULD NOT IMPORT"]
    print("\noperations:")
    for r in rows:
        print(f"  {r['status']:18s} {r['name']:32s} {r['callable']}")
        if r.get("resolved_from"):
            print(f"  {'':18s} from {r['resolved_from']}")
        if r.get("why"):
            print(f"  {'':18s} {r['why']}")
    print(f"  verified {len(rows) - len(unrun) - len(bad)} of {len(rows)}; "
          f"COULD NOT RUN for {len(unrun)}: "
          f"{', '.join(r['name'] for r in unrun) or 'none'}")
    assert not bad, (
        "an operation this tree can name does not exist with the "
        f"signature claimed: {[(r['name'], r.get('why')) for r in bad]}")


def test_no_threshold_disagrees_with_the_package_constant_it_copies():
    """Each bar that copies a package constant holds the same number.

    AGREES is the only verified state. ATTRIBUTE ABSENT and COULD NOT
    IMPORT are counted and printed and are not read as agreement: in a
    checkout that does not carry the module, nothing was compared.
    """
    rows = P.resolve_thresholds()
    disagree = [r for r in rows if r["agreement"] == "DISAGREES"]
    unverified = [r for r in rows
                  if r["agreement"] in ("ATTRIBUTE ABSENT",
                                        "COULD NOT IMPORT")]
    print("\nthresholds:")
    for r in rows:
        print(f"  {r['agreement']:19s} {r['name']:22s} "
              f"policy {r['value']}  package {r['package_value']}")
        if r.get("resolved_from"):
            print(f"  {'':19s} from {r['resolved_from']}")
    print(f"  verified against the package: "
          f"{sum(1 for r in rows if r['agreement'] == 'AGREES')} of "
          f"{len(rows)}; NOT verified: "
          f"{', '.join(r['name'] for r in unverified) or 'none'}; "
          f"own bars copying nothing: "
          f"{sum(1 for r in rows if r['agreement'] == 'NO PACKAGE CONSTANT')}")
    assert not disagree, (
        "a bar in this policy and the package constant it copies hold "
        f"different numbers: "
        f"{[(r['name'], r['value'], r['package_value']) for r in disagree]}")


def test_the_record_says_which_tree_each_module_came_from():
    """The record names the tree each module was read from.

    In a worktree, an editable install maps a submodule this checkout
    does not carry onto another checkout, so one run can import modules
    from two trees. The record counts the modules resolved inside this
    package root and lists those resolved elsewhere with their files.
    """
    d = P.decide({})
    m = d["modules_read"]
    print(f"\nmodules inside this package root: {m['n_resolved_inside_it']}")
    for row in m["resolved_elsewhere"]:
        print(f"  ELSEWHERE  {row['name']}: {row['file']}")
    print(f"  not resolved at all: {', '.join(m['not_resolved']) or 'none'}")
    assert "this_package_root" in m
    assert isinstance(m["resolved_elsewhere"], list)


# ----------------------------------------------------------- the override

def test_an_override_is_recorded_against_the_recommendation():
    """The record holds both the tree's recommendation and the choice
    made. The departure is computed from the two, so a caller cannot
    record a disagreement as agreement."""
    d = P.decide(INPUTS["a correction the density supports"]())
    rec = P.record_override(
        d, chose={"operation": "sidechain.truncate", "where": "B/30",
                  "keep_through": "CE"},
        by="an agent",
        because="the angle correction is undone by the next refinement, "
                "and the depositor asked for the truncation first")
    assert rec["departs_from_tree"] is True
    assert rec["tree"]["recommended"] == d["recommended"]
    # The tree offers the refinement route beside the rotation, so the
    # comparison is that the chosen operation is not among them.
    assert "geometry.apply" in rec["tree"]["operations_in_order"]
    assert "sidechain.truncate" not in rec["tree"]["operations_in_order"]
    assert rec["override"]["chose"]["operation"] == "sidechain.truncate"
    assert "geometry.apply" in rec["comparison"]
    print(f"\noverride: {rec['comparison']}")
    print(f"  departs: {rec['departs_from_tree']}")


def test_an_override_that_agrees_is_recorded_as_agreeing():
    d = P.decide(INPUTS["a correction the density supports"]())
    top = d["recommended"][0]
    rec = P.record_override(
        d, chose={"operation": top["operation"], "where": top["where"]},
        by="an agent", because="the tree's reasoning holds here")
    assert rec["departs_from_tree"] is False


def test_doing_nothing_against_a_recommendation_is_a_departure():
    d = P.decide(INPUTS["a correction the density supports"]())
    rec = P.record_override(d, chose=None, by="an agent",
                            because="the depositor is re-refining first")
    assert rec["departs_from_tree"] is True
    assert "do nothing" in rec["comparison"]


def test_doing_nothing_against_an_empty_tree_is_not_a_departure():
    d = P.decide(base_state())
    assert d["recommended"] == []
    rec = P.record_override(d, chose=None, by="an agent",
                            because="the tree recommends nothing and "
                                    "neither do I")
    assert rec["departs_from_tree"] is False


def test_an_override_with_no_reasoning_is_refused():
    d = P.decide(INPUTS["a correction the density supports"]())
    with pytest.raises(P.PolicyError):
        P.record_override(d, chose=None, by="an agent", because="")
    with pytest.raises(P.PolicyError):
        P.record_override(d, chose=None, by="", because="a reason")


# ------------------------------------------------------- the empty input

def test_an_empty_record_is_no_verdict_and_not_a_pass():
    """An empty record returns NO VERDICT.

    Nothing measured means nothing established. The result says so in
    those terms, because an empty list alone would read like a clean
    structure.
    """
    d = P.decide({})
    assert d["recommended"] == []
    # The sentence names its own scope. It is keyed on the flag classes
    # and standard geometry, and other measurements in the same record
    # can have run.
    assert d["empty_because"].startswith(
        "NO FLAG CLASS AND NO STANDARD GEOMETRY WAS MEASURED")
    assert "says anything about the structure" in d["empty_because"]
    assert any(r["branch"] == "S01_no_class_was_measured"
               and r["action"] == P.NO_VERDICT
               for r in d["not_recommended"])


def test_a_measured_empty_set_is_distinguished_from_an_unmeasured_one():
    d = P.decide(base_state())
    # Measured-and-empty is distinguished from unmeasured, and the
    # sentence names the measurements it does not cover, so it is not
    # read as a statement about the whole record.
    assert d["empty_because"].startswith(
        "EVERY FLAG CLASS THAT WAS MEASURED CAME BACK AT ZERO")
    assert "says nothing about them" in d["empty_because"]
    # The two cases are different sentences.
    assert (d["empty_because"]
            != P.decide({})["empty_because"])
    assert any(r["branch"] == "S02_measured_and_the_set_is_empty"
               and r["action"] == P.NO_OPERATION
               for r in d["not_recommended"])


def test_a_not_measured_node_is_never_read_as_a_number():
    """`value` is present and None on a NOT MEASURED node, so a reader
    scanning for it finds a key in both cases. This asserts the resolver
    raises instead of handing that None to arithmetic."""
    st = {"a": not_measured("nobody ran it")}
    with pytest.raises(P.NotMeasured):
        P._at(st, "a")
    assert P._at(st, "a", raw=True)["reason"] == "nobody ran it"
    with pytest.raises(P.PathAbsent):
        P._at(st, "b")


# ------------------------------------------------- the structural checks

def test_the_tree_never_keys_on_the_side_chain_minimum():
    """A minimum is a summary over a set, and the truncation question is
    about order along the side chain. On one residue the minimum named
    the tip as the worst atom while the tip held the best supported one.
    The control reads the source, because a behavioural one would cover
    only the inputs it carries.
    """
    src = pathlib.Path(P.__file__).read_text()
    for form in ('["sidechain_min_sigma"]', "['sidechain_min_sigma']",
                 '.get("sidechain_min_sigma"', "sidechain_min_sigma)"):
        assert form not in src, (
            f"this module reads sidechain_min_sigma as {form}. The "
            f"profile is what a truncation decision is made from")
    assert "sidechain_min_sigma" in src, (
        "the prohibition should be stated in the module, so a reader "
        "learns why rather than finding an absence")


def test_branch_order_is_unique_and_covers_every_branch():
    orders = [b.order for b in P.BRANCHES.values()]
    assert len(set(orders)) == len(orders), (
        "two branches share an order, so which fires first depends on "
        "dictionary order rather than on a decision")
    assert len(P.ROW_ORDER) + len(P.STATE_ORDER) == len(P.BRANCHES)


def test_every_branch_declares_a_question_and_a_citation():
    for bid, b in P.BRANCHES.items():
        assert b.question and b.question.endswith("?"), bid
        assert b.cites, bid
        assert b.scope in ("row", "state"), bid


def test_a_branch_emitting_no_measurement_raises():
    """`_rec` raises on an entry whose `fired_on` is empty, which is
    what makes the field mandatory for every branch."""
    with pytest.raises(P.PolicyError):
        P._rec("S01_no_class_was_measured", P.NO_VERDICT, "because", [])


def test_the_two_framings_of_one_angle_are_collapsed_on_content():
    """The report writes a link-angle outlier twice, as CA-C-N and as
    C-N-CA at one residue with identical value, Z, mean and sigma. They
    are one angle, and C-N-CA is the framing that is kept. The rows are
    collapsed on content, so a set of 3 corrections is not counted as 6
    operations.
    """
    d = P.decide(INPUTS["the two framings of one link angle, written "
                        "twice"]())
    assert d["coverage"]["n_duplicate_rows_collapsed"] == 1
    kept = d["coverage"]["duplicate_rows_collapsed"][0]
    assert kept["kept"] == "C-N-CA" and kept["dropped"] == "CA-C-N"
    rows = [r for r in d["not_recommended"]
            if r["branch"] == "R12_angle_spans_a_peptide_bond"]
    assert len(rows) == 1, "two rows describing one angle produced two " \
                           "decisions"
    print(f"\ncollapsed: {kept}")


def test_the_contract_is_declared_and_absences_are_named(
        full_state_as_emitted):
    d = P.decide(full_state_as_emitted)
    assert set(d["contract"]["core"]) | set(d["contract"]["extensions"]) \
        == set(P.CONTRACT)
    print(f"\nextensions this record does not carry: "
          f"{d['coverage']['extensions_absent']}")
    assert d["coverage"]["extensions_absent"], (
        "this fixture deliberately omits several declared extensions and "
        "the coverage block must name them rather than stay silent")


def test_a_segment_verdict_that_disagrees_with_the_record_is_reported():
    """A segment verdict that differs from the recorded one is reported.

    The record states a verdict per segment and this tree derives one
    from the same four fields. Where they differ, one of the two bars has
    moved, and the coverage block carries both values.
    """
    st = INPUTS["a misplaced segment"]()
    segs = st["disordered_regions"]["segments"]["value"]
    segs[0]["verdict"] = "MOBILE"           # the record's, and wrong here
    d = P.decide(st)
    bad = d["coverage"]["segment_verdict_disagreements"]
    assert len(bad) == 1, bad
    assert bad[0]["record_says"] == "MOBILE"
    assert bad[0]["derived_here"] == "MISPLACED"
    print(f"\ndisagreement reported: {bad[0]['segment']} "
          f"{bad[0]['record_says']} against {bad[0]['derived_here']}")
    agree = P.decide(INPUTS["a misplaced segment"]())
    assert agree["coverage"]["segment_verdict_disagreements"] == []


def test_a_row_that_reaches_no_branch_is_reported_rather_than_dropped():
    d = P.decide(INPUTS["a clash flag whose route HAS been measured"]())
    assert d["coverage"]["rows_reaching_no_branch"] == 1
    assert any(r["branch"] == "R21_no_branch_decided_this_row"
               for r in d["not_recommended"])


def test_a_false_comparison_in_a_justification_is_a_failure():
    """A branch may not assert an inequality the record refutes.

    `verify_justifications` re-reads the value a branch quoted and also
    evaluates the comparison the branch stated about it. A row reading
    `z 2.0 abs >= 5.0` quotes the value the record holds and states an
    inequality that is false, so it is counted as a failure.

    Planted here: value `2.0`, verb `abs >=`, threshold `5.0`.
    """
    state = {"validation_flags": {"angle": {"outliers": [
        {"z": 2.0, "where": "A/1"}]}}}
    decision = {
        "recommended": [],
        "not_recommended": [{
            "branch": "PLANTED",
            "fired_on": [{
                "quantity": "validation_flags.angle.outliers[0].z",
                "value": 2.0, "comparison": "abs >=", "threshold": 5.0,
                "source": P.FROM_STATE}]}],
        "ranking": {"route_evidence": {}}, "operations_available": {}}
    rep = P.verify_justifications(decision, state)
    assert rep["failed"] == 1, rep
    assert rep["comparisons_evaluated"] == 1, rep
    kinds = [p["kind"] for p in rep["problems"]]
    assert "false comparison" in kinds, rep["problems"]

    # A true comparison passes, so the check can both fail and pass.
    decision["not_recommended"][0]["fired_on"][0]["threshold"] = 1.0
    ok = P.verify_justifications(decision, state)
    assert ok["failed"] == 0, ok
    assert ok["comparisons_evaluated"] == 1, ok

    # A non-numeric operand is not evaluated. That is a third state, and
    # it is counted and reported.
    decision["not_recommended"][0]["fired_on"][0]["threshold"] = None
    und = P.verify_justifications(decision, state)
    assert und["comparisons_not_evaluated"] == 1, und
    assert und["comparisons_evaluated"] == 0, und
    assert und["failed"] == 0, und


# =====================================================================
# The reference dictionary the library-scored bars are a Z against
# =====================================================================

def test_the_library_scored_bars_name_the_dictionary_they_score_against():
    """A bar of 5.0 is a Z against a named dictionary.

    The dictionary is read from the state record and not by asking the
    locator a second time, so the dictionary in the decision is the one
    the measurements were taken against.
    """
    from depverdict.orchestrate import state as S
    try:
        library.chosen()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"no CCP4 monomer library on this machine: {exc}")
    d = P.decide({"reference_data": S.restraint_dictionary()})
    ref = d["reference_data"]
    assert ref["monomer_library"] == library.chosen()["path"]
    assert ref["version"] == library.chosen()["version"]
    assert ref["bars_measured_against_it"] == list(P.LIBRARY_SCORED_BARS)
    rows = [r for r in d["thresholds"]
            if r["name"] in P.LIBRARY_SCORED_BARS]
    assert len(rows) == len(P.LIBRARY_SCORED_BARS)
    for row in rows:
        assert row["measured_against"]["monomer_library"] == \
            ref["monomer_library"]
        assert row["measured_against"]["version"] == ref["version"]
    print(f"\n{len(rows)} bar(s) scored against "
          f"{ref['monomer_library']} version {ref['version']}, update "
          f"{ref['update']}")


def test_a_record_that_names_no_dictionary_says_so_on_every_such_bar():
    """The negative arm. An unnamed dictionary is reported and not left
    blank, because a blank reads as a decision taken against any
    dictionary."""
    d = P.decide({})
    assert d["reference_data"]["monomer_library"] == \
        "NOT NAMED BY THIS RECORD"
    assert d["reference_data"]["what_would_supply_it"]
    for row in d["thresholds"]:
        if row["name"] in P.LIBRARY_SCORED_BARS:
            assert "NOT NAMED" in row["measured_against"]["monomer_library"]
        else:
            assert "measured_against" not in row, (
                f"{row['name']} is not a |Z| against the restraint "
                f"dictionary and must not claim to be scored against one")


def test_a_record_whose_library_was_not_measured_reports_that_instead():
    """NOT MEASURED and NOT NAMED are different states and the record
    says which. One is a fact about this machine, the other about this
    record."""
    d = P.decide({"reference_data": {"monomer_library": {
        "status": P.NOT_MEASURED_STATUS, "value": None,
        "reason": "no CCP4 monomer library was selected",
        "what_would_supply_it": "set CLIBD_MON"}}})
    ref = d["reference_data"]
    assert ref["monomer_library"] == "NOT MEASURED"
    assert "no CCP4 monomer library was selected" in ref["why"]
    assert ref["what_would_supply_it"] == "set CLIBD_MON"


def test_every_bar_is_classified_against_the_dictionary_exactly_once():
    """The division is a judgement, so the record prints both sides.

    A control that compares the stamped rows against the same literal that
    stamps them can only establish that the literal was applied. This one
    establishes that the literal names declared bars and that the two
    lists partition every declared bar, so a name added to one side
    cannot be lost from the other and a misspelt name cannot leave a bar
    unclassified.
    """
    from depverdict.orchestrate import state as S
    try:
        library.chosen()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"no CCP4 monomer library on this machine: {exc}")
    ref = P.decide({"reference_data": S.restraint_dictionary()})[
        "reference_data"]
    declared = [t.name for t in P.THRESHOLDS]
    scored = ref["bars_measured_against_it"]
    rest = ref["bars_not_measured_against_it"]
    assert set(scored) <= set(declared), (
        "a name in LIBRARY_SCORED_BARS is not a bar this policy declares: "
        + str(sorted(set(scored) - set(declared))))
    assert sorted(scored + rest) == sorted(declared), (
        "the two sides do not partition the declared bars: "
        + str({"scored": scored, "rest": rest, "declared": declared}))
    assert "CEILING_CLEARS_Z" in scored, (
        "the ceiling is (library_ideal - report_mean) / report_stdev, so "
        "the dictionary decides it")
    print(f"\n{len(scored)} of {len(declared)} bars are decided by the "
          f"dictionary: {scored}")


def test_a_recommendation_carries_its_COMPONENT_from_the_model():
    """A recommendation carries the component the model holds at its
    site.

    A report's row names a residue by chain and number and carries no
    component name, and `_rec` builds a fixed dict that does not carry
    `comp`. The component is therefore read from the model. With no
    component `_subject_rank` classes every row as protein, and the
    protein-before-ligand order has nothing to act on.

    The phase gate depends on the same key. It advances the phase when
    the top-ranked decision is not owned by the current phase, taking
    the phase to have nothing left. A ligand row ranked first while
    protein work remains would move the gate past the protein phases.
    """
    import pathlib
    import tempfile

    import gemmi

    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for seq, name in (("126", "TRP"), ("702", "PNM"), ("901", "HOH")):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(seq)
        a = gemmi.Atom()
        a.name, a.element = "CA", gemmi.Element("C")
        a.pos = gemmi.Position(1.0, 1.0, 1.0)
        res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)

    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "m.cif"
        st.make_mmcif_document().write_file(str(path))

        # The map from site to component is read from the model.
        state = {"model": {"path": str(path), "n_atoms": 3}}
        comps = P._components_from_model(state)
        assert comps == {"A/126": "TRP", "A/702": "PNM",
                         "A/901": "HOH"}, comps

        # A row with no component is given the model's, and the subject
        # follows from it.
        rows = [{"where": "A/702", "atoms": ["CA", "CB"],
                 "kind": "bond", "observed": 1.42,
                 "library_ideal": 1.53, "library_sigma": 0.02,
                 "z": 5.5}]
        state["validation_flags"] = {
            "bond": {"status": P.MEASURED, "value": 1,
                     "outliers": rows}}
        d2 = P.decide(state)
        recs = ((d2.get("recommended") or [])
                + (d2.get("not_recommended") or []))
        at_702 = [r for r in recs
                  if str(r.get("where")) == "A/702"]
        assert at_702, [r.get("where") for r in recs]
        assert all(r.get("comp") == "PNM" for r in at_702), at_702
        assert all(r.get("comp_read_from_the_model") for r in at_702)


def test_a_missing_model_does_not_stop_a_decision():
    """The negative half: an unreadable model does not stop `decide`.

    The rows keep their empty component and the subject defaults to
    protein, which orders a correction earlier and not later.
    """
    assert P._components_from_model({}) == {}
    assert P._components_from_model(
        {"model": {"path": "/nonexistent.cif"}}) == {}
    assert P._components_from_model({"model": {"path": ""}}) == {}
    # A decision still runs.
    st = {"model": {"path": "/nonexistent.cif"},
          "validation_flags": {"bond": {
              "status": P.MEASURED, "value": 1,
              "outliers": [{"where": "A/126", "atoms": ["CA", "CB"],
                            "kind": "bond", "observed": 1.42,
                            "library_ideal": 1.53,
                            "library_sigma": 0.02, "z": 5.5}]}}}
    d = P.decide(st)
    assert isinstance(d.get("recommended"), list)


def test_an_absent_map_is_NAMED_before_the_tally_of_declines():
    """An absent map is named ahead of the tally of declined rows.

    Given a model, observations and a validation report and no map
    coefficients, every density-gated route declines. A tally of the
    rows that reached a branch ruling an operation out describes the
    rows and not the cause. The cause is one absent input, which the
    state names.

    A cause the caller can correct is stated before the tally. The
    tally is still printed, because a reader needs both: which input is
    missing, and that the rows were measured and declined.
    """
    st = {
        "model": {"path": "/x.cif", "n_atoms": 2000,
                  "n_ordered_waters": 97},
        "maps_used": {"status": "NOT MEASURED", "value": None,
                      "reason": "no map coefficients were supplied"},
        "independent_quality": {
            "clashscore": {"status": P.MEASURED, "value": 6.91}},
        "validation_flags": {"clash": {
            "status": P.MEASURED, "value": 71,
            "residues": ["A/1", "A/2"]}},
    }
    d = P.decide(st)
    assert not (d.get("recommended") or []), d.get("recommended")
    why = str(d.get("empty_because") or "")
    assert "NO MAP COEFFICIENTS REACHED THIS STATE" in why, why
    assert "zero-cycle refinement" in why, why
    # The tally is kept. The rows were measured and declined, and a
    # reader needs that as well as the cause.
    assert "flagged row(s) were read" in why, why


def test_the_map_lead_does_NOT_fire_when_a_map_was_measured():
    """The negative half: the sentence is absent when a map was measured.

    A run with a map that proposes nothing has a different reason, and
    a missing-input sentence in front of it would be false.
    """
    from depverdict.orchestrate import state as S
    st = {
        "model": {"path": "/x.cif", "n_atoms": 2000,
                  "n_ordered_waters": 0},
        "maps_used": S.measured("/x.mtz", "depverdict.diagnose.density"),
        "validation_flags": {"clash": {
            "status": P.MEASURED, "value": 0, "residues": []}},
    }
    why = str(P.decide(st).get("empty_because") or "")
    assert "NO MAP COEFFICIENTS" not in why, why


def _a_small_structure(tmp_path, *, anisotropic: bool):
    """Three residues, written and re-read, with or without ANISOU."""
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for i in range(1, 4):
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId(str(i))
        for nm, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(el)
            a.pos = gemmi.Position(1.5 * i, 2.0 + len(nm), 3.0)
            a.occ, a.b_iso = 1.0, 20.0
            if anisotropic:
                a.aniso = gemmi.SMat33f(0.25, 0.25, 0.25, 0.0, 0.0, 0.0)
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / ("aniso.cif" if anisotropic else "iso.cif")
    st.make_mmcif_document().write_file(str(path))
    back = gemmi.read_structure(str(path))
    back.setup_entities()
    return back, str(path)


def test_the_displacement_guard_reads_what_the_PRODUCER_writes(tmp_path):
    """The node comes from `state.what_is_modelled`, not from a typed
    dict.

    The state record writes `b_factor_model` and `tls_records` under
    `what_is_modelled`, and `_b_treatment_blocks_a_refinement` reads
    them there. The node is built here by the producer from a structure
    on disk, so the control exercises the shape a real state has and
    fails if the reader and the producer disagree on the path.
    """
    from depverdict.orchestrate import state as S

    aniso, apath = _a_small_structure(tmp_path, anisotropic=True)
    node = S.what_is_modelled(aniso, apath)
    assert "b_factor_model" in node, sorted(node)
    st = {"what_is_modelled": node}
    blocked = P._b_treatment_blocks_a_refinement(st)
    assert blocked, (
        f"a model whose every atom is anisotropic was not blocked: "
        f"{node.get('b_factor_model')}")
    assert blocked["n_anisotropic_atoms"] == 12, blocked

    # The negative half: an isotropic model with no TLS groups is not
    # blocked.
    iso, ipath = _a_small_structure(tmp_path, anisotropic=False)
    st2 = {"what_is_modelled": S.what_is_modelled(iso, ipath)}
    assert P._b_treatment_blocks_a_refinement(st2) is None

    # A state carrying the node where no producer puts it, under
    # `model` and at the top level, reads as not measured.
    wrong = {"model": {"b_factor_model": node["b_factor_model"]},
             "tls_records": node.get("tls_records")}
    assert P._b_treatment_blocks_a_refinement(wrong) is None
    bm, tls = P._displacement_model(wrong)
    assert bm == {} and tls == {}, (bm, tls)


def test_a_refinable_model_is_refined_FIRST():
    """A refinable model is refined first.

    On an isotropic model with a recalculated R-free the first
    recommendation is the whole-model refinement, `refine.refmac`, on
    the route `baseline_refinement` and in the first phase. Measured on
    one structure, a whole-model refinement lowered R-free and narrowed
    the gap to R-work.

    Three things make the recommendation drivable. The operation is in
    this module's operation table, so it has a route. Its required
    argument `mtz` is filled by the driver from the run's reflections,
    so `decide_next` does not count it as missing. The ranking's
    outermost key is the owning phase, so the refinement precedes a
    covalent correction that carries a measured clearance rate, as the
    phase table requires.
    """
    from depverdict.orchestrate import driver, phases as PH

    st = _refinable_state()
    d = P.decide(st)
    rec = d.get("recommended") or []
    assert rec, d.get("empty_because")
    first = rec[0]
    assert first["operation"] == "refine.refmac", [
        (r.get("branch"), r.get("operation")) for r in rec]
    assert first["route"] == "baseline_refinement"
    assert PH.phase_index(first) == 0

    # `mtz` is filled by the driver, so it is not counted as missing
    # and the recommendation can be driven.
    assert "mtz" in driver.DRIVER_FILLS_FROM_THE_RUN
    nxt = P.decide_next(st)
    assert nxt and nxt["operation_id"] == "refine.refmac", nxt

    # The gate admits it in the first phase. The decision names no
    # residue, which is the form a whole-model operation takes.
    v = PH.gate(nxt, model="/nonexistent.cif", phase_name="refine")
    assert v["admitted"] is True, v
    assert v["subject"] == "protein", v

    # Every justification resolves in the state.
    checked = P.verify_justifications(d, st)
    assert checked["failed"] == 0, checked


def test_a_TLS_or_anisotropic_model_is_NOT_refined():
    """A model carrying TLS groups or anisotropic parameters is not
    refined.

    The refinement arm refines one isotropic parameter per atom, so it
    would refine such a model into a different one: on one structure
    ten cycles raised R-free by 0.0277. Three of four structures in one
    series are of this kind.

    The branch returns NOT APPLICABLE with its reason, so a depositor
    can see that a refinement was considered, why it was not run and
    what would change that.
    """
    for kw in ({"kind": "mixed", "n_aniso": 3829, "n_tls": 1},
               {"kind": "mixed", "n_aniso": 7816, "n_tls": 0},
               {"kind": "isotropic", "n_aniso": 0, "n_tls": 2}):
        st = _refinable_state(**kw)
        d = P.decide(st)
        assert not any(r.get("operation") == "refine.refmac"
                       for r in d.get("recommended") or []), kw
        row = [r for r in d.get("not_recommended") or []
               if str(r.get("branch")).startswith("S12")]
        assert row, (kw, [r.get("branch") for r in
                          d.get("not_recommended") or []])
        assert row[0]["action"] == P.NOT_APPLICABLE, (kw, row[0])
        assert "refinement script" in row[0]["because"], row[0]


def test_the_refinement_branch_on_NOTHING_and_on_an_unjudgeable_state():
    """What the refinement branch does on an empty input.

    It is silent where the state carries no recalculated R-free node:
    that is a state built without reflections, and a row would describe
    the record and not the structure. It returns NO VERDICT, with the
    reason the node carries, where the recalculation was attempted and
    failed: a refinement there could not be judged, and the record says
    so.
    """
    from depverdict.orchestrate import state as S

    d = P.decide({"model": {"path": "/x.cif"}})
    assert not any(str(r.get("branch")).startswith("S12")
                   for r in (d.get("recommended") or [])
                   + (d.get("not_recommended") or []))

    st = _refinable_state()
    st["global_fit"]["recalculated"]["r_free"] = S.not_measured(
        "the zero-cycle refinement did not run: a test reason")
    d2 = P.decide(st)
    row = [r for r in d2.get("not_recommended") or []
           if str(r.get("branch")).startswith("S12")]
    assert row and row[0]["action"] == P.NO_VERDICT, row
    assert "a test reason" in row[0]["because"], row[0]


def test_the_ranking_is_the_phase_order_by_CONSTRUCTION():
    """The ranking follows the phase order by construction.

    The gate leaves a phase when the top-ranked decision is not owned
    by it and does not return, so a ranking that differed from the
    phase table would skip work. The outermost ranking key is the index
    of the owning phase.
    """
    from depverdict.orchestrate import phases as PH
    recs = [{"route": "prune_solvent", "where": ""},
            {"route": "declash", "where": "A/126", "comp": "TRP"},
            {"route": "covalent_geometry", "where": "A/702",
             "comp": "PNM"},
            {"route": "covalent_geometry", "where": "A/344",
             "comp": "HIS"},
            {"route": "baseline_refinement", "where": ""}]
    order = P._rank([dict(r) for r in recs], P.ROUTE_EVIDENCE_DEFAULT)
    idx = [PH.phase_index(r) for r in order]
    assert idx == sorted(idx), [(r["route"], i)
                                for r, i in zip(order, idx)]
    assert [r["route"] for r in order][0] == "baseline_refinement"
    assert [r["route"] for r in order][-1] == "prune_solvent"
    # A measured rate does not cross a phase boundary. Covalent
    # geometry carries a rate of 1.0 and the refinement none, and the
    # refinement comes first.
    assert P.clearance_rate(P.ROUTE_EVIDENCE_DEFAULT,
                            "covalent_geometry") is not None
    assert P.clearance_rate(P.ROUTE_EVIDENCE_DEFAULT,
                            "baseline_refinement") is None


# ------------------------- a correction is not recommended where none can run

def _geometry_recommendations(d):
    return [r for r in d["recommended"]
            if r.get("operation") == "geometry.apply"]


def test_standard_geometry_is_not_recommended_where_no_map_was_read():
    """The correction is scored on the map, and the driver refuses it
    without one.

    A recommendation with no map read would be a decision that cannot be
    executed, so the branch returns NO VERDICT there. On the same state
    with a map the correction is recommended, which shows that the first
    result depends on the map and not on the branch.
    """
    with_map = P.decide(INPUTS[
        "standard geometry measured, a bond above the bar, no report"]())
    assert len(_geometry_recommendations(with_map)) == 1, (
        with_map["recommended"], with_map["not_recommended"])

    without = P.decide(INPUTS[
        "standard geometry measured, a bond above the bar, no report, "
        "and no map"]())
    assert not _geometry_recommendations(without), without["recommended"]
    said = [r for r in without["not_recommended"]
            if r["branch"] == "S00_standard_geometry_without_a_report"]
    assert len(said) == 1, [r["branch"] for r in without["not_recommended"]]
    assert said[0]["action"] == P.NO_VERDICT, said[0]["action"]
    assert "no map was read" in said[0]["because"], said[0]["because"]
    # The geometry measurement is still stated when the map is missing.
    assert "1 fixed-target" in said[0]["because"], said[0]["because"]


def test_a_flagged_angle_is_not_recommended_where_no_map_was_read():
    """The report-flag route asks the same question, row by row.

    A row that would otherwise qualify is left to the branch that says no
    map was read, and with a map on the same state it is recommended.
    """
    st = INPUTS["a correction with no density evidence"]()
    assert st["maps_used"]["status"] != P.MEASURED
    d = P.decide(st)
    assert not _geometry_recommendations(d), d["recommended"]
    assert any(r["branch"] == "R16_no_density_evidence_for_a_coordinate_edit"
               for r in d["not_recommended"]), [
        r["branch"] for r in d["not_recommended"]]

    st = INPUTS["a correction with no density evidence"]()
    st["maps_used"] = _map_node()
    d = P.decide(st)
    got = [r for r in _geometry_recommendations(d)
           if r["branch"] == "R15_geometry_correction_is_indicated"]
    assert len(got) == 1, ([r["branch"] for r in d["recommended"]],
                           [(r["branch"], r["because"][:80])
                            for r in d["not_recommended"]])


# ------------------- the report-angle refinement: one subject per decision

def _two_subject_model(path):
    """A protein residue at A/10 and a ligand at A/701, written to disk.

    The component at a site is read from the model, because a report's
    row names a residue by chain and number and carries no component
    name. The fixture is therefore a model on disk and rows with no
    `resname`, the shape a real state has.
    """
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for name, num, atoms in (
            ("VAL", 10, (("N", "N"), ("CA", "C"), ("CB", "C"), ("C", "C"))),
            ("PNM", 701, (("C7", "C"), ("C6", "C"), ("N14", "N")))):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(str(num))
        if name == "PNM":
            res.het_flag = "H"
        for i, (an, el) in enumerate(atoms):
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(1.0 + i * 1.4, float(num % 7), 3.0)
            a.occ, a.b_iso = 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return str(path)


def _bare_angle_row(where, atoms, *, bar, source):
    """An angle row as the state record writes one: no component name."""
    row = _angle_row(where, atoms=list(atoms), observed=100.0, z=-6.0,
                     report_mean=110.0, report_stdev=1.7)
    row.pop("resname", None)
    row.update({"bar": bar, "outlier_bar_abs_z": bar, "source": source,
                "still_past_the_report_s_bar": True})
    return row


def _two_subject_state(tmp_path, *, protein=True, ligand=True):
    st = base_state()
    st["model"]["path"] = _two_subject_model(tmp_path / "two_subjects.cif")
    rows = []
    if protein:
        rows.append(_bare_angle_row("A/10", ["N", "CA", "CB"], bar=5.0,
                                    source="standard_geometry"))
    if ligand:
        rows.append(_bare_angle_row("A/701", ["C7", "C6", "N14"], bar=2.0,
                                    source="mogul"))
    st["validation_flags"]["angle"] = measured(
        len(rows), residues=[r["where"] for r in rows], outliers=rows)
    return st


S07 = "S07_correct_the_angles_under_the_report_s_own_targets"
S13 = "S13_flagged_angles_off_the_protein_wait_for_the_protein"


def _by_branch(d, bid):
    return [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"] == bid]


@_input("report-flagged angles on the protein and on a ligand")
def _i_two_subjects():
    import tempfile
    return _two_subject_state(pathlib.Path(tempfile.mkdtemp(prefix="s13_")))


def test_the_fixture_model_is_read_as_two_subjects(tmp_path):
    """The premise of the tests below: the fixture model is read as a
    protein residue and a ligand, and its rows carry no component name."""
    st = _two_subject_state(tmp_path)
    comps = P._components_from_model(st)
    assert comps == {"A/10": "VAL", "A/701": "PNM"}, comps
    assert P._subject_of({"comp": comps["A/10"]}) == "protein"
    assert P._subject_of({"comp": comps["A/701"]}) == "ligand"
    assert all("resname" not in r and "comp" not in r for r in
               st["validation_flags"]["angle"]["outliers"])


def test_the_protein_s_angles_and_the_ligand_s_are_two_decisions(tmp_path):
    """One decision per subject, each naming a site on its own subject.

    A single decision carrying both would have no site and no component,
    and would be ranked and gated as protein work whatever its targets
    were on.
    """
    d = P.decide(_two_subject_state(tmp_path))
    s07, s13 = _by_branch(d, S07), _by_branch(d, S13)
    assert len(s07) == 1 and len(s13) == 1, (s07, s13)
    assert s07[0]["action"] == P.RECOMMEND and s13[0]["action"] == P.RECOMMEND

    t07 = s07[0]["kwargs"]["targets"]
    t13 = s13[0]["kwargs"]["targets"]
    assert [(t["chain"], t["seqid"]) for t in t07] == [("A", 10)], t07
    assert [(t["chain"], t["seqid"]) for t in t13] == [("A", 701)], t13
    assert s07[0]["where"] == "A/10" and s13[0]["where"] == "A/701"

    # The protein's decision comes first in the ranking.
    order = [r["branch"] for r in d["recommended"]
             if r["branch"] in (S07, S13)]
    assert order == [S07, S13], order


def test_each_target_carries_the_bar_its_row_was_judged_against(tmp_path):
    """The report scores a ligand's angle against 2 and a polymer's against 5.

    A row selected as past its own bar and then judged against the other
    one is reported as already cleared, and the refinement does nothing.
    """
    from depverdict.refine import external
    d = P.decide(_two_subject_state(tmp_path))
    t07 = _by_branch(d, S07)[0]["kwargs"]["targets"][0]
    t13 = _by_branch(d, S13)[0]["kwargs"]["targets"][0]
    assert t07["bar"] == 5.0 and t13["bar"] == 2.0, (t07, t13)
    assert external.bar_of(t07) == 5.0 and external.bar_of(t13) == 2.0
    # A target stating no bar takes the polymer default, and a value
    # that is not a positive number does not become a bar.
    assert external.bar_of({}) == float(external.REPORT_OUTLIER_Z)
    assert external.bar_of({"bar": "x"}) == float(external.REPORT_OUTLIER_Z)
    assert external.bar_of({"bar": 0}) == float(external.REPORT_OUTLIER_Z)


def test_ligand_only_angles_do_not_produce_a_protein_decision(tmp_path):
    """Angles on a ligand alone produce no decision for the protein, and
    angles on the protein alone produce none for the ligand."""
    d = P.decide(_two_subject_state(tmp_path, protein=False))
    assert not _by_branch(d, S07), _by_branch(d, S07)
    s13 = _by_branch(d, S13)
    assert len(s13) == 1 and s13[0]["action"] == P.RECOMMEND
    assert s13[0]["where"] == "A/701"

    d = P.decide(_two_subject_state(tmp_path, ligand=False))
    assert not _by_branch(d, S13), _by_branch(d, S13)
    assert len(_by_branch(d, S07)) == 1


def test_the_gate_holds_the_ligand_s_decision_until_the_ligand_phase(
        tmp_path):
    """The ligand's decision names a site, so the gate can hold it until
    the ligand phase."""
    from depverdict.orchestrate import phases
    st = _two_subject_state(tmp_path)
    d = P.decide(st)
    model = st["model"]["path"]
    lig = _by_branch(d, S13)[0]
    prot = _by_branch(d, S07)[0]

    def gate(rec, phase):
        return phases.gate({"operation_id": rec["catalogue_id"],
                            "where": rec["where"], "route": rec["route"],
                            "kwargs": rec["kwargs"]},
                           model=model, phase_name=phase)

    v = gate(prot, "non_negotiable")
    assert v["admitted"] is True, v
    assert v["subject"] == "protein", v
    for phase in ("refine", "non_negotiable", "protein_discretionary"):
        v = gate(lig, phase)
        assert v["admitted"] is False, (phase, v)
        assert v["subject"] == "ligand", v
    assert gate(lig, "ligand")["admitted"] is True


def test_both_branches_targets_are_all_restrainable(tmp_path):
    """Every target a branch sends is one the refinement would restrain.

    Each branch's own `targets` is handed to `external.restraint_lines`,
    the function that reads it, and every target is sent. The branches
    and the reader therefore share one vocabulary for a target.
    """
    from depverdict.refine import external
    d = P.decide(_two_subject_state(tmp_path))
    for bid in (S07, S13):
        targets = _by_branch(d, bid)[0]["kwargs"]["targets"]
        built = external.restraint_lines(targets)
        assert built["n_sent"] == len(targets) == 1, (bid, built["skipped"])

    # The main-chain branch, on its own row.
    st = base_state()
    st["what_is_modelled"] = {
        "b_factor_model": measured("isotropic", n_atoms=4400,
                                   n_anisotropic_atoms=0),
        "tls_records": measured(0)}
    st["validation_flags"]["angle"] = measured(1, residues=["B/27"],
        outliers=[_angle_row("B/27", resname="SER",
                             atoms=["N", "CA", "C"], observed=117.0,
                             z=3.0, report_mean=110.8, report_stdev=2.13,
                             bar=2.0)])
    d = P.decide(st)
    s09 = [r for r in d["recommended"] if r["branch"].startswith("S09_")]
    assert len(s09) == 1, ([r["branch"] for r in d["recommended"]],
                           [(r["branch"], r["because"][:90])
                            for r in d["not_recommended"]])
    built = external.restraint_lines(s09[0]["kwargs"]["targets"])
    assert built["n_sent"] == 1, built["skipped"]


def test_the_report_angle_route_is_not_proposed_where_no_refinement_can_run(
        tmp_path):
    """A model with TLS groups or anisotropic parameters, both subjects.

    The refinement arm refuses such a model, so a recommendation here
    would be a call that raises. Each branch returns NO VERDICT, counts
    the angles that stand and names the TLS groups. The same state with
    an isotropic model is recommended.
    """
    st = _two_subject_state(tmp_path)
    st["what_is_modelled"] = {
        "b_factor_model": measured("anisotropic", n_atoms=4400,
                                   n_atoms_anisotropic=4300),
        "tls_records": measured(2)}
    assert P._b_treatment_blocks_a_refinement(st), (
        "the fixture does not describe a model a refinement is refused "
        "on, so nothing below is about the block")
    d = P.decide(st)
    for bid in (S07, S13):
        got = _by_branch(d, bid)
        assert len(got) == 1, (bid, got)
        assert got[0]["action"] == P.NO_VERDICT, (bid, got[0]["action"])
        assert "1 report-flagged angle(s)" in got[0]["because"]
        assert "TLS" in got[0]["because"], got[0]["because"]
    assert not [r for r in d["recommended"]
                if r.get("catalogue_id") == "refine.external.solve"]
    v = P.verify_justifications(d, st)
    assert v["failed"] == 0, v["problems"]

    st["what_is_modelled"] = {
        "b_factor_model": measured("isotropic", n_atoms=4400,
                                   n_atoms_anisotropic=0),
        "tls_records": measured(0)}
    d = P.decide(st)
    assert _by_branch(d, S07)[0]["action"] == P.RECOMMEND
    assert _by_branch(d, S13)[0]["action"] == P.RECOMMEND


# -------- a planarity outlier, and a flagged bond the ceiling rule passes over

R22 = "R22_a_flagged_bond_with_no_ceiling_is_still_a_bond_to_correct"
R23 = "R23_a_planarity_outlier_is_regularised"

#: A planarity row and a bond row as a real state record writes them,
#: field for field. The plane row names a residue and states no atoms,
#: no value and no Z. The bond row carries the report's figures and no
#: ceiling, because that figure is computed for angles only.
def _real_plane_row(where):
    return {"atoms": [], "ceiling_against_report": None,
            "library_correction_applicable": True, "observed": None,
            "outlier_bar_abs_z": 5.0, "report_mean": None,
            "report_stdev": None, "source": "standard_geometry",
            "spans_a_peptide_bond": False, "where": where, "z": None}


def _real_bond_row(where, atoms=("CD2", "NE2"), z=-5.88):
    return {"atoms": list(atoms), "ceiling_against_report": None,
            "library_correction_applicable": True, "observed": 1.309,
            "outlier_bar_abs_z": 5.0, "report_mean": 1.374,
            "report_stdev": 0.011, "source": "standard_geometry",
            "spans_a_peptide_bond": False, "where": where, "z": z}


def _plane_and_bond_state(*, with_map=True, bond_z=-5.88):
    st = base_state()
    st["maps_used"] = _map_node(with_map)
    st["validation_flags"]["plane"] = measured(
        1, residues=["A/55"], outliers=[_real_plane_row("A/55")])
    st["validation_flags"]["bond"] = measured(
        1, residues=["A/344"],
        outliers=[_real_bond_row("A/344", z=bond_z)])
    return st


@_input("a planarity outlier and a flagged side-chain bond, with a map")
def _i_plane_and_bond():
    return _plane_and_bond_state()


@_input("a planarity outlier and a flagged side-chain bond, no map")
def _i_plane_and_bond_no_map():
    return _plane_and_bond_state(with_map=False)


def test_a_planarity_outlier_is_routed_to_the_operation_that_addresses_it():
    """A planarity outlier is recommended for `geometry.idealise`.

    Planarity is part of standard geometry. The row is answered by its
    own branch on the route `planarity`, and does not fall to the
    catch-all branch `R21`. The driver builds the operation's arguments
    from these rows.
    """
    d = P.decide(_plane_and_bond_state())
    got = _by_branch(d, R23)
    assert len(got) == 1 and got[0]["action"] == P.RECOMMEND, got
    r = got[0]
    assert r["where"] == "A/55"
    assert r["operation"] == "geometry.idealise"
    assert r["catalogue_id"] == "geometry.idealise"
    assert r["route"] == "planarity"
    # The route is unmeasured, so the recommendation is not ranked on
    # another operation's record.
    assert P.ROUTE_EVIDENCE_DEFAULT["planarity"]["applied"] is None
    assert not [x for x in d["not_recommended"]
                if x["branch"] == "R21_no_branch_decided_this_row"], [
        (x["where"], x["because"][:60]) for x in d["not_recommended"]
        if x["branch"] == "R21_no_branch_decided_this_row"]


def test_a_flagged_bond_with_no_ceiling_is_recommended_and_says_so():
    d = P.decide(_plane_and_bond_state())
    got = _by_branch(d, R22)
    assert len(got) == 1 and got[0]["action"] == P.RECOMMEND, got
    r = got[0]
    assert r["where"] == "A/344"
    assert r["catalogue_id"] == "geometry.bond"
    assert r["route"] == "covalent_geometry"
    assert "NOT known in advance" in r["because"], r["because"]
    assert r["best_case_known_in_advance"] is False

    # A bond inside the report's bar is not answered by this branch.
    d = P.decide(_plane_and_bond_state(bond_z=-4.2))
    assert not _by_branch(d, R22), _by_branch(d, R22)


def test_neither_is_recommended_where_no_map_was_read():
    d = P.decide(_plane_and_bond_state(with_map=False))
    assert not [r for r in d["recommended"]
                if r.get("catalogue_id") in ("geometry.idealise",
                                             "geometry.bond")], d["recommended"]
    plane = _by_branch(d, R23)
    assert len(plane) == 1 and plane[0]["action"] == P.NO_VERDICT
    assert "no map was read" in plane[0]["because"]
    assert not _by_branch(d, R22)
    assert [r for r in d["not_recommended"]
            if r["branch"] == "R16_no_density_evidence_for_a_coordinate_edit"
            and r["where"] == "A/344"]
    v = P.verify_justifications(d, _plane_and_bond_state(with_map=False))
    assert v["failed"] == 0, v["problems"]


def test_the_driver_can_build_the_call_for_each():
    """The driver can turn each recommendation into a call.

    The argument `operations` is built by the driver from the state's
    own rows, scoped to the decision's site and to the sub-operation
    the catalogue row stands for.
    """
    from depverdict.orchestrate import driver
    st = _plane_and_bond_state()
    for bid, sub in ((R23, "idealise"), (R22, "bond")):
        rec = _by_branch(P.decide(st), bid)[0]
        resolved = driver.resolve(rec["catalogue_id"])
        assert resolved["call"]["sub_operation"] == sub
        ops, why = driver._operations_from_state(
            st, resolved["call"],
            {"where": rec["where"], "operation_id": rec["catalogue_id"]})
        assert ops and not why, (bid, why)
        assert [o["op"] for o in ops] == [sub], ops
        assert (ops[0]["chain"], ops[0]["seqid"]) == tuple(
            [rec["where"].split("/")[0], int(rec["where"].split("/")[1])])


def test_decide_next_proposes_them_in_the_non_negotiable_phase():
    from depverdict.orchestrate import phases
    st = _plane_and_bond_state()
    d = P.decide_next(st, [])
    assert d is not None
    assert d["operation_id"] in ("geometry.bond", "geometry.idealise"), d
    for rec in (_by_branch(P.decide(st), R22)[0],
                _by_branch(P.decide(st), R23)[0]):
        assert phases.phase_index(rec) == [
            p.name for p in phases.PHASES].index("non_negotiable"), rec



# ------------- no refinement under a declared link that is not a bond

S12 = "S12_refine_first_when_the_displacement_model_can_be_reproduced"


def _links_node(n_not_bonded, n_read=5):
    """The node as `state.declared_links` writes it."""
    rows = [{"link": "A/PNM701/C2 to A/SER10/OG", "type": "covalent",
             "distance_A": 5.151, "bonded": False, "bar_A": 2.0}
            for _ in range(n_not_bonded)]
    rows += [{"link": "A/ZN901/ZN to A/CYS20/SG", "type":
              "metal coordination", "distance_A": 2.322, "bonded": True,
              "bar_A": 3.2} for _ in range(n_read - n_not_bonded)]
    return measured(n_not_bonded, "gemmi over a fixture",
                    n_links_read=n_read, rows=rows,
                    note="links declared between two atoms that are not "
                         "bonded distance apart")


def test_the_fixture_node_has_the_producer_s_shape(tmp_path):
    """The fixture node is compared with the producer's on a built
    model, key for key, so the arms below run on the shape the state
    record writes.
    """
    import gemmi

    from depverdict.orchestrate import state as S
    path = _two_subject_model(tmp_path / "m.cif")
    st = gemmi.read_structure(path)
    st.setup_entities()
    con = gemmi.Connection()
    con.name, con.type = "covale1", gemmi.ConnectionType.Covale
    con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("701"), "PNM", "C7")
    con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("10"), "VAL", "CB")
    st.connections.append(con)
    real = S.declared_links(st, path)
    fake = _links_node(1)
    assert set(real) == set(fake), (sorted(real), sorted(fake))
    assert real["status"] == fake["status"] == P.MEASURED
    assert real["n_links_read"] == 1
    # The built link joins two atoms that are not bonded, and it is read
    # as that: the value is the number not bonded.
    assert real["value"] == 1, real
    assert set(real["rows"][0]) >= {"link", "type", "distance_A", "bonded"}


def test_the_refinement_is_not_proposed_under_a_link_that_is_not_a_bond():
    """No refinement is proposed while the model declares a link between
    two atoms that are not bonded.

    The same state with every declared link bonded is proposed, and so
    is a state that carries no link measurement: an absent measurement
    is not a statement that the links are wrong.
    """
    st = _refinable_state()
    st["what_is_modelled"]["declared_links_not_bonded"] = _links_node(1)
    d = P.decide(st)
    got = _by_branch(d, S12)
    assert len(got) == 1 and got[0]["action"] == P.NO_VERDICT, got
    assert "NOT proposed" in got[0]["because"]
    assert "5.151 A apart" in got[0]["because"], got[0]["because"]
    assert not [r for r in d["recommended"]
                if r.get("catalogue_id") == "refine.refmac"]
    v = P.verify_justifications(d, st)
    assert v["failed"] == 0, v["problems"]

    st["what_is_modelled"]["declared_links_not_bonded"] = _links_node(0)
    got = _by_branch(P.decide(st), S12)
    assert got[0]["action"] == P.RECOMMEND
    # Ligands are refined in their own later phase, so the protein-phase
    # refinement holds them.
    assert got[0]["kwargs"] == {"hold_ligands": True}, got[0]

    del st["what_is_modelled"]["declared_links_not_bonded"]
    assert _by_branch(P.decide(st), S12)[0]["action"] == P.RECOMMEND


def test_the_report_angle_refinement_waits_for_the_link_too(tmp_path):
    st = _two_subject_state(tmp_path)
    st["what_is_modelled"] = {
        "b_factor_model": measured("isotropic", n_atoms=4400,
                                   n_atoms_anisotropic=0),
        "tls_records": measured(0),
        "declared_links_not_bonded": _links_node(1)}
    d = P.decide(st)
    for bid in (S07, S13):
        got = _by_branch(d, bid)
        assert len(got) == 1 and got[0]["action"] == P.NO_VERDICT, (bid, got)
        assert "link record is corrected" in got[0]["because"]
    assert not [r for r in d["recommended"]
                if r.get("catalogue_id") == "refine.external.solve"]
    assert P.verify_justifications(d, st)["failed"] == 0

    st["what_is_modelled"]["declared_links_not_bonded"] = _links_node(0)
    d = P.decide(st)
    assert _by_branch(d, S07)[0]["action"] == P.RECOMMEND
    assert _by_branch(d, S13)[0]["action"] == P.RECOMMEND



# ---------------- a subject that cannot be established is not the protein's

def test_a_row_of_unknown_subject_is_not_proposed_as_protein_work(tmp_path):
    """The same record gives the same decision from any working
    directory.

    The component at a site is read from the model. Where the model
    cannot be opened and the row names no component, the row's subject
    is unknown. Such a row is reported with NO VERDICT and is not
    classed as protein, which would send a ligand's refinement ahead of
    the protein's own work.
    """
    st = _two_subject_state(tmp_path)
    good = P.decide(st)
    assert _by_branch(good, S07)[0]["action"] == P.RECOMMEND
    assert _by_branch(good, S13)[0]["action"] == P.RECOMMEND

    st["model"]["path"] = str(tmp_path / "moved_away" / "model.cif")
    d = P.decide(st)
    s07 = _by_branch(d, S07)
    assert len(s07) == 1 and s07[0]["action"] == P.NO_VERDICT, s07
    assert "could not be established" in s07[0]["because"]
    assert "not assigned to the protein by default" in s07[0]["because"]
    assert not _by_branch(d, S13)
    assert not [r for r in d["recommended"]
                if r.get("catalogue_id") == "refine.external.solve"]
    assert P.verify_justifications(d, st)["failed"] == 0

    # A row that names its own component needs no model, and is decided.
    for row in st["validation_flags"]["angle"]["outliers"]:
        row["resname"] = "VAL" if row["where"] == "A/10" else "PNM"
    d = P.decide(st)
    assert _by_branch(d, S07)[0]["action"] == P.RECOMMEND
    assert _by_branch(d, S13)[0]["action"] == P.RECOMMEND


def test_the_state_record_stores_a_path_that_opens_from_anywhere():
    """Read from the source: the producer resolves the path it stores."""
    import ast
    src = (pathlib.Path(__file__).resolve().parent.parent / "depverdict"
           / "orchestrate" / "state.py").read_text()
    assert '"path": str(pathlib.Path(model).resolve())' in src
    assert '"path_as_given": str(model)' in src
    ast.parse(src)


# ------------------- a declared link, over every conformer and every metal

def _linked_model(tmp_path, kind):
    """A serine and one partner, with the link each situation declares."""
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")

    def residue(name, num, atoms, het):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(str(num))
        res.het_flag = "H" if het else "A"
        for an, el, xyz, alt in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso = (0.5 if alt else 1.0), 20.0
            if alt:
                a.altloc = alt
            res.add_atom(a)
        chain.add_residue(res)

    residue("SER", 10, [("N", "N", (0.0, 0.0, 0.0), ""),
                        ("CA", "C", (1.45, 0.0, 0.0), ""),
                        ("CB", "C", (2.0, 1.4, 0.0), ""),
                        ("OG", "O", (3.4, 1.5, 0.0), "")], False)
    con = gemmi.Connection()
    con.name = "link1"
    con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("10"), "SER", "OG")
    if kind == "two conformers":
        residue("LIG", 301, [("C2", "C", (4.3, 2.5, 0.0), "A"),
                             ("C2", "C", (4.25, 2.55, 0.3), "B"),
                             ("O4", "O", (4.0, 3.7, 0.0), "A"),
                             ("O4", "O", (4.0, 3.7, 0.3), "B")], True)
        con.type = gemmi.ConnectionType.Covale
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"), "LIG", "C2")
    elif kind == "wrong atom":
        residue("LIG", 301, [("C2", "C", (4.3, 2.5, 0.0), ""),
                             ("C7", "C", (8.4, 2.5, 0.0), "")], True)
        con.type = gemmi.ConnectionType.Covale
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"), "LIG", "C7")
    elif kind == "absent atom":
        residue("LIG", 301, [("C2", "C", (4.3, 2.5, 0.0), "")], True)
        con.type = gemmi.ConnectionType.Covale
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"), "LIG", "C9")
    else:
        z = {"potassium at 3.35": 3.35, "zinc at 2.2": 2.2,
             "a metal at 5.5": 5.5}[kind]
        el = "K" if kind.startswith("potassium") else "ZN"
        residue(el, 401, [(el, el, (3.4, 1.5, z), "")], True)
        con.type = gemmi.ConnectionType.MetalC
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("401"), el, el)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.connections.append(con)
    return st


@pytest.mark.parametrize("kind,not_bonded,reading", [
    ("two conformers", 0, "bonded"),
    ("zinc at 2.2", 0, "bonded"),
    ("potassium at 3.35", 0, "long"),
    ("a metal at 5.5", 1, "not bonded"),
    ("wrong atom", 1, "not bonded"),
    ("absent atom", 1, "atom absent"),
])
def test_a_declared_link_is_read_for_what_it_is(tmp_path, kind, not_bonded,
                                                reading):
    """A declared link is read over every conformer and against the
    distance its kind allows.

    A ligand in two conformations whose link states no alternate
    location is read as bonded, and an alkali ion at an ordinary
    coordination distance is read as long and is not counted, so
    neither removes a refinement from the plan. A link that names the
    wrong atom, a metal 5.5 A away or an atom that is not in the residue
    counts as not bonded."""
    from depverdict.orchestrate import state as S
    node = S.declared_links(_linked_model(tmp_path, kind), "built.cif")
    assert node["n_links_read"] == 1
    assert node["value"] == not_bonded, node["rows"]
    assert node["rows"][0]["reading"] == reading, node["rows"]



# ---------------- the package's own contacts, where no report measured them

S08 = "S08_relieve_the_close_contacts_the_data_licenses"


def _local_contacts():
    return measured(
        2, residues=["A/41", "B/77"], n_pairs=1,
        outliers=[{"where": "A/41", "resname": "ILE", "atoms": ["CD1"],
                   "atom": "CD1", "partner_where": "B/77",
                   "partner_atom": "CD2", "partner_resname": "LEU",
                   "clashmag": 0.71, "n_contacts_at_this_residue": 1},
                  {"where": "B/77", "resname": "LEU", "atoms": ["CD2"],
                   "atom": "CD2", "partner_where": "A/41",
                   "partner_atom": "CD1", "partner_resname": "ILE",
                   "clashmag": 0.71, "n_contacts_at_this_residue": 1}])


def test_with_no_report_the_package_s_own_contacts_reach_the_clash_route():
    """A state with no report still proposes the clash route.

    Its operation plans from MolProbity's contacts on the model in hand,
    so where the report's clash class was not measured those contacts are
    the rows, and the recommendation cites where they came from.
    """
    st = base_state()
    st["validation_flags"]["clash"] = not_measured("no report was read")
    st["independent_quality"]["clash_pairs"] = _local_contacts()
    st["maps_used"] = measured({"2fofc": "a fixture map",
                                "fofc": "a fixture map"})
    d = P.decide(st)
    got = _by_branch(d, S08)
    assert got and got[0]["action"] == P.RECOMMEND, got
    assert "locally measured" in got[0]["because"], got[0]["because"]
    assert P.verify_justifications(d, st)["failed"] == 0


def test_a_measured_report_class_is_used_and_the_local_contacts_are_not():
    """Never both: one contact is never two rows."""
    st = base_state()
    st["independent_quality"]["clash_pairs"] = _local_contacts()
    assert st["validation_flags"]["clash"]["status"] == "MEASURED"
    assert P._local_clash_rows(st) == []
    # And where the report did not measure the class, the local rows are
    # returned, one per residue side, each naming its source.
    st["validation_flags"]["clash"] = not_measured("no report was read")
    rows = P._local_clash_rows(st)
    assert [r["where"] for r in rows] == ["A/41", "B/77"], rows
    assert {r["read_from"] for r in rows} == {
        "independent_quality.clash_pairs"}
