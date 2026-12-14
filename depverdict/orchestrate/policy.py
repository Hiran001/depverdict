#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Decision tree over a measured state record.

Given a state record, `decide` returns a ranked list of recommended
operations with the evidence for each, a list of what is ruled out with
the reason, and the thresholds every branch applied with the origin of
each number. An agent or other caller may override any of it.
`record_override` keeps the override and the tree's recommendation side
by side, so the two can be compared later. The tree makes the
orchestration reproducible and makes a departure from it visible.

Every branch keys on a measured quantity, and the quantity is a path
into the state record. A branch condition is a comparison against a
number that appears in the record, never against a residue name or a
prior. Each recommendation carries `fired_on`: the path, the value read
there, the comparison and the bar. `verify_justifications` re-reads
every path from the record and counts as failed any entry whose stated
value is not what the record holds. `_rec` refuses a result whose
`fired_on` is empty, so a branch that cannot name the measurement that
fired it cannot emit one.

The record is {status, value, ...}. `depverdict.orchestrate.state` writes
every measurement as a node carrying `status` of MEASURED or
NOT MEASURED, `value`, and what measured it. A NOT MEASURED node has
value None and a reason. It is neither a zero nor a pass, and this
module does not read one as a number: `_at` raises `NotMeasured`, and
the branch reporting on that quantity returns NO VERDICT.

An empty recommendation. `recommended` may be empty, for example where
every validated route is finished or where the real-space flags
describe genuine disorder. An empty list is accompanied by
`empty_because`, which distinguishes "measured, and nothing is
indicated" from "nothing was measured". No operation is added to avoid
an empty list.

Scope. This module measures nothing, moves no atom and calls no
operation. It reads a record produced elsewhere and states what follows
from it. Every coordinate-writing recommendation carries the MolProbity
pre-write gate as a precondition, and where MolProbity could not be run
that precondition reports COULD NOT RUN, which is not a pass.
"""
from __future__ import annotations

import ast
import datetime
import importlib
import inspect
import json
import math
import pathlib
import re

# =====================================================================
# THE CONTRACT
# =====================================================================
#
# The state record is written by `depverdict.orchestrate.state`, which this
# module does not import, so the fields this tree reads are declared
# here. Each entry gives the path, what it is, and what this module does
# when it is absent.
#
# On absence there are two answers:
#
#   SILENT    there is nothing to compare, and a finding would be raised
#             against correct work. Recorded in `coverage`, never a
#             finding.
#   NO VERDICT  the absence is a property of this record rather than of
#             the structure. Nothing was compared, so nothing is
#             established, and the branch says so instead of passing.
#
# A field marked EXTENSION is one this tree reads and a state record is
# not required to carry. Those are listed in
# `coverage.extensions_absent` on every run, so a reader can see which
# branches had no input rather than reading their silence as agreement.

CONTRACT = {
    # ---- core, emitted by state.state_brief ----
    "model.chains": {
        "what": "the chain names in the model, as a plain list",
        "core": True, "on_absence": "NO VERDICT"},
    "model.n_atoms": {
        "what": "heavy atoms in the model",
        "core": True, "on_absence": "SILENT"},
    "validation_flags.<class>": {
        "what": "a measurement node per flag class whose value is the "
                "COUNT, with `residues` and, for bond/angle/plane, "
                "`outliers`. Classes: ramachandran, rotamer, rsrz, "
                "clash, bond, angle, plane",
        "core": True, "on_absence": "NO VERDICT"},
    "validation_flags.<class>.outliers[].z": {
        "what": "the report's Z for one geometry outlier",
        "core": True, "on_absence": "NO VERDICT"},
    "validation_flags.<class>.outliers[].report_mean": {
        "what": "the report's own reference value for that measurement",
        "core": True, "on_absence": "SILENT"},
    "validation_flags.<class>.outliers[].report_stdev": {
        "what": "the report's own sigma. NOT the restraint library's: "
                "one angle can be beyond 5 by the report and inside 3 "
                "by the library, and the difference is then almost "
                "entirely the two sigmas",
        "core": True, "on_absence": "SILENT"},
    "disordered_regions.segments": {
        "what": "runs of consecutive poorly-fitting residues, each with "
                "chain, first, last, median_b, model_median_b, "
                "b_multiple, b_is_high, verdict, excursion and "
                "reference.excursion",
        "core": True, "on_absence": "NO VERDICT"},
    "disordered_regions.segments[].excursion.pos_per_1000": {
        "what": "positive mFo-DFc excursions per 1000 sampled points",
        "core": True, "on_absence": "NO VERDICT"},
    "disordered_regions.segments[].excursion.neg_per_1000": {
        "what": "negative mFo-DFc excursions per 1000 sampled points",
        "core": True, "on_absence": "NO VERDICT"},
    "disordered_regions.segments[].excursion.local_sd": {
        "what": "the local standard deviation of the difference map "
                "there, so a difference in excursion counts cannot be "
                "dismissed as, or mistaken for, a difference in noise",
        "core": True, "on_absence": "NO VERDICT"},
    "density.unmodelled_positive_density.n_lobes": {
        "what": "positive mFo-DFc lobes that are NOT at a modelled atom",
        "core": True, "on_absence": "NO VERDICT"},
    "density.unmodelled_positive_density.bars.exclude_within_A": {
        "what": "how far from a modelled atom centre a point must be "
                "before it counts as unmodelled. A lobe marking where an "
                "atom BELONGS is by construction not at an atom already "
                "modelled, so a measurement taken at atom centres cannot "
                "see one whatever threshold it uses. Absent or zero, "
                "this tree gives NO VERDICT on missing atoms rather than "
                "reading the count",
        "core": True, "on_absence": "NO VERDICT"},
    "independent_quality.clashscore": {
        "what": "MolProbity clashscore, which no operation here "
                "optimises, which is why it can judge one",
        "core": True, "on_absence": "NO VERDICT"},
    "independent_quality.rotamer_outlier_percent": {
        "what": "MolProbity rotamer outlier per cent, same reason",
        "core": True, "on_absence": "NO VERDICT"},

    "local_validation.rotamer": {
        "what": "the side chains this package's own evaluator calls "
                "rotamer outliers on this file, measured with no "
                "report: `value` is the count, `outliers` one row per "
                "flagged conformer with `where`, `resname`, `score_pct` "
                "and `chis`. A SELECTOR: it names what is offered to an "
                "operation and judges nothing",
        "core": True, "on_absence": "SILENT"},
    "local_validation.bond": {
        "what": "bond rows past the archive's bar on this file, measured "
                "by this package with the archive's standard-geometry "
                "instrument, in the shape of `validation_flags.bond`. A "
                "SELECTOR, read only where no report supplied the class "
                "or where its rows on a residue were set aside",
        "core": True, "on_absence": "SILENT"},
    "local_validation.angle": {
        "what": "angle rows, as `local_validation.bond`",
        "core": True, "on_absence": "SILENT"},
    "local_validation.plane": {
        "what": "planar groups of standard residues past "
                "LOCAL_PLANE_RMS_BAR_A on this file, merged as the "
                "archive measures them, in the shape of "
                "`validation_flags.plane`. Read as `local_validation.bond`",
        "core": True, "on_absence": "SILENT"},

    # ---- extensions: read by this tree, not required of a record ----
    "validation_flags.rsrz.outliers": {
        "what": "EXTENSION. [{where, rsrz}] per residue. The record as "
                "built carries `residues` as labels alone, with no RSRZ "
                "VALUE, so the gap from a residue to the outlier bar "
                "cannot be computed from it and the refit branches have "
                "no input. The value is one field away: "
                "ValidationReport.residues() already returns `rsrz`",
        "core": False, "on_absence": "NO VERDICT"},
    "validation_flags.angle.outliers[].z_library": {
        "what": "EXTENSION. The same deviation scored against the CCP4 "
                "monomer library's own ideal and sigma. Without it the "
                "tree cannot tell an outlier both references agree on "
                "from one only the report's reference raises",
        "core": False, "on_absence": "NO VERDICT"},
    "validation_flags.angle.outliers[].spans_a_peptide_bond": {
        "what": "EXTENSION. True where the three atoms lie in two "
                "residues, from depverdict.geometry.link. No per-monomer "
                "restraint set defines such an angle and no operation in "
                "this package moves one",
        "core": False, "on_absence": "SILENT"},
    "validation_flags.<class>.outliers[].density": {
        "what": "EXTENSION. {verdict, worst_fall_sigma} for the atoms "
                "the operation would move, from "
                "depverdict.geometry.evidence. A coordinate edit with no "
                "density evidence is refused by the writer, so the tree "
                "refuses to recommend one",
        "core": False, "on_absence": "NO VERDICT"},
    "sidechain_evidence": {
        "what": "EXTENSION. {'<chain>/<seqid>': the record "
                "depverdict.geometry.sidechain.evidence returns}. Carries "
                "`monotonic.monotonic_outward`, `ring.ring` and a "
                "`recommendation`. The tree consults the recommendation "
                "and NEVER keys on `sidechain_min_sigma`",
        "core": False, "on_absence": "NO VERDICT"},
    "sequence.settled_to_seqid": {
        "what": "EXTENSION. The highest residue number whose identity is "
                "settled. Above it no residue-level recommendation is "
                "made. Two depositions of one protein can assign "
                "different residues to the same numbers, and each then "
                "fits its own map worst exactly there",
        "core": False, "on_absence": "SILENT"},
    "refit_reach.rsr_median": {
        "what": "EXTENSION. The median RSR improvement a real-space "
                "refit actually delivered, measured on this instrument. "
                "Used as the REACH a refit has: a target further from "
                "the bar than this cannot be cleared by one",
        "core": False, "on_absence": "default, with its provenance"},
    "rsr_per_rsrz.by_type": {
        "what": "EXTENSION. {residue type: RSR per unit RSRZ}, recovered "
                "by regressing the report's own RSR on its own RSRZ. "
                "Converts a gap in RSRZ into a gap in RSR, which is what "
                "a refit's reach is measured in",
        "core": False, "on_absence": "NO VERDICT"},
    "route_evidence": {
        "what": "EXTENSION. {route: {offered, applied, cleared, ...}} "
                "judged by "
                "an instrument that had no part in the selection. This "
                "is the FIRST ranking key, so where it is absent the "
                "default below is used and the decision says so",
        "core": False, "on_absence": "default, with its provenance"},
    "hand.ligand": {
        "what": "EXTENSION. The hand at every declared centre of every "
                "component of four or more heavy atoms that is not water "
                "or a standard polymer residue, against the component the "
                "model names there (`ligand.hand.measure`): `value` is "
                "the number with an inverted centre, `sites` one row per "
                "component read, each with `where`, `code`, `differ_at`, "
                "`planar_in_model` and "
                "`modelled_stereoisomer_in_the_dictionary`",
        "core": False, "on_absence": "SILENT"},
    "hand.ca": {
        "what": "EXTENSION. The signed chiral volume at CA of every "
                "standard L residue against the sign its monomer library "
                "entry declares, calibrated per code on the library's own "
                "ideal coordinates (`geometry.ca_hand.measure`): `value` "
                "is the number reading the opposite sign, `sites` one row "
                "each",
        "core": False, "on_absence": "SILENT"},
    "validation_flags.chirality": {
        "what": "EXTENSION. The report's own chirality outliers, one row "
                "per centre with `where`, `resname`, `atom` and "
                "`problem`. Corroboration for `hand.ca`, which is the "
                "measurement on the file in hand",
        "core": False, "on_absence": "SILENT"},
    "inputs.ligand_identity": {
        "what": "EXTENSION. {chain/seqid: code} for the components whose "
                "identity the depositor stated, by code or by a name the "
                "run resolved, written by the driver from the run's "
                "inputs",
        "core": False, "on_absence": "SILENT"},
    "operations_available": {
        "what": "EXTENSION. {flag class: [operation names]}, from the "
                "operation catalogue. Absent, the tree falls back to "
                "depverdict.triage.run.ADDRESSABLE, which is the same "
                "statement already in the package",
        "core": False, "on_absence": "fallback to triage.ADDRESSABLE"},

    # ---- core, emitted by state.state_brief ----
    "reference_data.monomer_library": {
        "what": "the restraint dictionary every library-scored quantity "
                "in the state record was measured against, with its "
                "path, version, update date and component count. "
                "LIBRARY_OUTLIER_Z and TARGET_Z are bars on a Z against "
                "THAT dictionary, so the bar and the dictionary are one "
                "statement: two CCP4 releases give different Z for one "
                "model and one report",
        "core": True,
        "on_absence": "the bars are reported as measured against a "
                      "dictionary this record does not name"},
}

CORE_FIELDS = tuple(k for k, v in CONTRACT.items() if v["core"])
EXTENSION_FIELDS = tuple(k for k, v in CONTRACT.items() if not v["core"])


# =====================================================================
# VOCABULARY
# =====================================================================

#: An operation the tree proposes. Ranked.
RECOMMEND = "RECOMMEND"
#: Measured, and nothing should be done. Reported as a result in its own
#: right, with the measurement behind it.
NO_OPERATION = "NO OPERATION"
#: Ruled out, with the reason, so that a caller does not propose the
#: same operation again.
NOT_APPLICABLE = "NOT APPLICABLE"
#: The evidence does not decide. Different from NO OPERATION, which is a
#: finding, and from NO VERDICT, which is about the record.
UNDECIDED = "UNDECIDED"
#: Nothing was measured. Not a pass, and not a finding about the model.
NO_VERDICT = "NO VERDICT"
#: A claim only a depositor can make. Deleting atoms states that they
#: were not observed. It is not reversed by the next refinement, and it
#: competes with zero occupancy and with full length at a high B factor.
DEPOSITOR_DECISION = "DEPOSITOR DECISION"

ACTIONS = (RECOMMEND, NO_OPERATION, NOT_APPLICABLE, UNDECIDED, NO_VERDICT,
           DEPOSITOR_DECISION)

#: Where a threshold came from. Printed beside every bar so a reader can
#: tell a measurement from a preference without reading the source.
IMPORTED = "IMPORTED"      # read from a module in this package
MEASURED = "MEASURED"      # measured, with n and on what
PUBLISHED = "PUBLISHED"    # from a cited external source
CHOSEN = "CHOSEN"          # a preference of this project

MEASURED_STATUS = "MEASURED"
NOT_MEASURED_STATUS = "NOT MEASURED"


class PolicyError(ValueError):
    """The tree refused. Nothing was decided."""


class NotMeasured(PolicyError):
    """A path resolves to a node that states it was not measured.

    Raised rather than returning None, because None entering arithmetic
    is how an absent measurement becomes a zero.
    """


class PathAbsent(PolicyError):
    """A path is not in this record at all."""


# =====================================================================
# READING THE RECORD
# =====================================================================

_INDEX = re.compile(r"^([^\[\]]+)((?:\[\d+\])*)$")


def _at(record, path: str, *, raw: bool = False):
    """The value at a dotted path, with the measurement convention applied.

    `a.b[2].c`. Where the node reached is a measurement node, its `value`
    is returned and a NOT MEASURED node raises. `raw=True` returns the
    node itself, for a caller that needs the reason.
    """
    node = record
    for part in path.split("."):
        m = _INDEX.match(part)
        if m is None:
            raise PathAbsent(f"{path!r} is not a readable path at {part!r}")
        name, idx = m.group(1), m.group(2)
        if not isinstance(node, dict) or name not in node:
            raise PathAbsent(
                f"{path!r}: this record has no {name!r}"
                + (f" under {', '.join(sorted(node))}"
                   if isinstance(node, dict) else ""))
        node = node[name]
        if idx and isinstance(node, dict) and "status" in node \
                and "value" in node:
            # A measurement node holding a list is unwrapped before it is
            # indexed, so that `a.b[2]` resolves on a record that keeps
            # the list under `value`. A NOT MEASURED node raises here.
            if node["status"] == NOT_MEASURED_STATUS:
                raise NotMeasured(
                    f"{path} was NOT MEASURED: {node.get('reason')}. That "
                    f"is not a zero and it is not a pass")
            node = node["value"]
        for n in re.findall(r"\[(\d+)\]", idx):
            if not isinstance(node, (list, tuple)):
                raise PathAbsent(f"{path!r}: {name!r} is not a list")
            i = int(n)
            if i >= len(node):
                raise PathAbsent(
                    f"{path!r}: {name!r} has {len(node)} entries, not {i + 1}")
            node = node[i]
    if raw:
        return node
    if isinstance(node, dict) and "status" in node and "value" in node:
        if node["status"] == NOT_MEASURED_STATUS:
            raise NotMeasured(
                f"{path} was NOT MEASURED: {node.get('reason')}. That is "
                f"not a zero and it is not a pass")
        return node["value"]
    return node


def _try(record, path: str, default=None):
    """`_at`, with absence and non-measurement collapsing to a default.

    Used only where the branch's own answer is "this was not measured",
    so that the reason is reported rather than an exception escaping.
    """
    try:
        return _at(record, path)
    except (PathAbsent, NotMeasured):
        return default


# =====================================================================
# THE BARS, AND WHERE EACH NUMBER CAME FROM
# =====================================================================

class Threshold:
    """One bar, its value, its provenance, and what moving it does.

    `module`/`attr` name the package constant this is a copy of. A copy
    of a number diverges from the original the first time either moves,
    so `resolve_thresholds` imports and compares every one, and the
    comparison is reported on every run rather than assumed.
    """

    __slots__ = ("name", "value", "source", "provenance", "module", "attr",
                 "sensitivity")

    def __init__(self, name, value, source, provenance, *, module="",
                 attr="", sensitivity=""):
        self.name = name
        self.value = value
        self.source = source
        self.provenance = provenance
        self.module = module
        self.attr = attr
        self.sensitivity = sensitivity

    #: What kind of number each bar is. `source` records where the copy
    #: of the number lives, which is a separate question: of the 16 bars
    #: here, the 9 that carry a package constant all read IMPORTED, so
    #: IMPORTED does not say whether the number is a measurement or a
    #: preference. Among the bars labelled IMPORTED, the table below
    #: classes MAX_FALL_SIGMA, MIN_GAIN_SIGMA, ORDERED, WEAK,
    #: LIBRARY_OUTLIER_Z, TARGET_Z and ION_REFUTED_SIGMA as judgements of
    #: this project.
    #: MAX_FALL_SIGMA is defined in its home module as half the span
    #: between WEAK and ORDERED and described there as a judgement
    #: rather than a measurement, MIN_GAIN_SIGMA is the same number for
    #: the same reason, and ORDERED and WEAK carry no external source.
    #:
    #: The division is made by hand, bar by bar, from what the quantity
    #: is. It is not derivable from the numbers, so it is declared, and
    #: `as_dict` raises `KeyError` for a bar with no entry here.
    KIND = {
        "MAX_FALL_SIGMA": "A JUDGEMENT of this project's",
        "MIN_GAIN_SIGMA": "A JUDGEMENT of this project's",
        "ORDERED": "A JUDGEMENT of this project's",
        "WEAK": "A JUDGEMENT of this project's",
        "CEILING_CLEARS_Z": "A JUDGEMENT of this project's",
        "LIBRARY_OUTLIER_Z": "A JUDGEMENT of this project's",
        "TARGET_Z": "A JUDGEMENT of this project's",
        "SEGMENT_B_MULTIPLE": "A JUDGEMENT of this project's",
        "EXCURSION_RATIO_HIGH": "A JUDGEMENT of this project's",
        "EXCURSION_SD_TOLERANCE": "A JUDGEMENT of this project's",
        "UNMODELLED_EXCLUDE_A": "A JUDGEMENT of this project's",
        "ION_REFUTED_SIGMA": "A JUDGEMENT of this project's",
        "REPORT_OUTLIER_Z": "THE ARCHIVE'S OWN BAR for standard "
                            "geometry",
        "RSRZ_OUTLIER": "THE ARCHIVE'S OWN BAR for the real-space fit",
        "MOLPROBITY_TOLERANCE": "A PROGRAM'S PRINTED PRECISION",
        "REFIT_REACH_RSR": "A MEASUREMENT, with its n in `provenance`",
    }

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value,
                "source": self.source,
                "source_says": "where this copy of the number lives. It "
                               "is NOT what kind of number it is",
                "what_kind_of_number": self.KIND[self.name],
                "provenance": self.provenance,
                "package_constant": (f"{self.module}.{self.attr}"
                                     if self.module else None),
                "if_moved_20_per_cent": self.sensitivity}


THRESHOLDS = (
    Threshold(
        "MAX_FALL_SIGMA", 0.30, IMPORTED,
        "how far the weakest moved atom may fall and still permit an "
        "automatic move. Itself derived in that module as half the span "
        "between WEAK (0.6) and ORDERED (1.2)",
        module="depverdict.geometry.evidence", attr="MAX_FALL_SIGMA",
        sensitivity="0.24 to 0.36. On one measured structure the "
                    "density-refused angle operations are refused at "
                    "falls above 0.36 sigma, so "
                    "both ends of that range still refuse them. The "
                    "refusals are not sensitive to this bar"),
    Threshold(
        "MIN_GAIN_SIGMA", 0.30, IMPORTED,
        "the improvement a new conformation must show before it is "
        "taken. Same derivation and the same number as MAX_FALL_SIGMA, "
        "for the same reason: below it two sigma values at one map and "
        "one resolution are not distinguishable",
        module="depverdict.geometry.density_fit", attr="MIN_GAIN_SIGMA",
        sensitivity="0.24 to 0.36. Not read by any branch here: it is "
                    "carried so that a recommendation naming a refit "
                    "names the bar that refit will apply"),
    Threshold(
        "ORDERED", 1.2, IMPORTED,
        "2mFo-DFc at or above which an atom is ordered",
        module="depverdict.diagnose.density", attr="ORDERED",
        sensitivity="0.96 to 1.44, and the branches here consult it only "
                    "through sidechain.recommend, which applies it "
                    "itself"),
    Threshold(
        "WEAK", 0.6, IMPORTED,
        "2mFo-DFc below which an atom is weak",
        module="depverdict.diagnose.density", attr="WEAK",
        sensitivity="0.48 to 0.72, same route"),
    Threshold(
        "REPORT_OUTLIER_Z", 5.0, IMPORTED,
        "the |Z| at or above which wwPDB reports a standard-geometry "
        "outlier. Used to read the archive's own reference, never as an "
        "acceptance bar",
        module="depverdict.geometry.fix", attr="REPORT_OUTLIER_Z",
        sensitivity="4.0 to 6.0. At 4.0 a link angle between 4 and 5 by the "
                    "library becomes a library outlier as well as a "
                    "report one, which changes nothing: no operation "
                    "moves an inter-residue angle either way"),
    Threshold(
        "CEILING_CLEARS_Z", 4.0, CHOSEN,
        "the |Z| the report's own reference would give an angle sitting "
        "exactly on the restraint library's ideal, at or below which a "
        "correction is treated as clearing the flag. The report's own "
        "outlier bar is 5.0, so a ceiling below it "
            "is the bare condition for clearing. The ceiling is the BEST "
            "case: it assumes the operation lands exactly on the ideal, "
            "and the model is re-refined afterwards, which moves the atom "
            "again. 4.0 leaves one standard deviation of margin "
        "against that movement",
        sensitivity="2.5 to 5.0, and the data in hand cannot tell them "
                    "apart: over the eleven angles one report flagged on "
                    "one model the worst ceiling is 2.20, so every bar in "
                    "that range admits all eleven. 4.0 rests on the margin "
                    "argument and not on the data. WHAT WOULD REFUTE "
                    "IT: a correction inside this bar that lands within "
                    "0.1 degrees of the library ideal and whose flag "
                    "does NOT clear in the returned report, or one "
                    "outside it that does clear when applied anyway. "
                    "The bar is not moved to fit either outcome"),
    Threshold(
        "LIBRARY_OUTLIER_Z", 5.0, IMPORTED,
        "the |Z| against the CCP4 monomer library at which this package "
        "calls a bond or an angle an outlier",
        module="depverdict.geometry.measure", attr="Z_OUTLIER",
        sensitivity="4.0 to 6.0, AND THIS ONE DECIDES A COUNT. The three "
                    "link angles of one structure sit at library |Z| "
                    "above 5, between 4 and 5, and below 4. At the "
                    "package's 5.0 exactly one is a "
                    "library outlier; at 4.0 two are. The record states "
                    "the bar as 4 and reaches two; the package defines "
                    "5.0 and reaches one. The disagreement is recorded "
                    "rather than resolved here"),
    Threshold(
        "TARGET_Z", 2.0, IMPORTED,
        "the |Z| a corrected restraint must end inside. Looser than the "
        "outlier bar on purpose: the aim is a satisfied restraint, not a "
        "zero",
        module="depverdict.geometry.fix", attr="TARGET_Z",
        sensitivity="1.6 to 2.4, applied by the operation and not by any "
                    "branch here"),
    Threshold(
        "RSRZ_OUTLIER", 2.0, PUBLISHED,
        "the wwPDB's own bar. wwPDB validation XML schema v6.06: 'A "
        "residue is considered an RSRZ outlier if its RSRZ value is "
        "greater than 2.' Quoted from the schema itself rather than "
        "from a description of it",
        sensitivity="1.6 to 2.4, and it moves the GAP every refit branch "
                    "measures. The 22 residues one refit moved started "
                    "at a median RSRZ of 4.027: at a bar of 1.6 the "
                    "median gap grows about 14 per cent and at 2.4 it "
                    "shrinks about 14 per cent, and the measured reach "
                    "of a refit is 14 per cent of the gap, so neither "
                    "end changes the verdict on that set"),
    Threshold(
        "SEGMENT_B_MULTIPLE", 2.0, CHOSEN,
        "a segment whose median B exceeds this multiple of the model "
        "median is carrying disorder in its B factors. This project's, "
        "not published, and the same value the state record applies",
        sensitivity="1.6 to 2.4. The four segments measured on one "
                    "structure sit between 2.4 and 2.9 times its model "
                    "median B. At 1.6 all four are hot and nothing "
                    "moves. At 2.4, the top of the sweep, all four are "
                    "still hot and the last clears the bar by 0.016, so "
                    "a bar 25 per cent above the current one would "
                    "withdraw that segment's mobile verdict and leave it "
                    "NEITHER SIGNATURE. The first of two fragile bars"),
    Threshold(
        "EXCURSION_RATIO_HIGH", 1.5, CHOSEN,
        "a segment carrying this multiple of its ordered counterpart's "
        "difference-density excursions has unmodelled signal. A "
        "misplaced chain leaves MORE difference density, not less",
        sensitivity="1.2 to 1.8. The three measured segments sit at "
                    "0.50, 0.49 and 0.38, which is three to four times "
                    "clear of the nearer end. The mobile verdict does "
                    "not depend on this bar"),
    Threshold(
        "EXCURSION_SD_TOLERANCE", 0.2, CHOSEN,
        "two segments whose local map standard deviations differ by more "
        "than this fraction are not comparable: a difference in "
        "excursion counts may then be a difference in noise",
        sensitivity="0.16 to 0.24. One of the three measured segments "
                    "sits at an sd ratio of 0.863, which is 0.137 from "
                    "1.0 and clears 0.16 by 0.023. At a tolerance of "
                    "0.13 it would become NOT COMPARABLE and its mobile "
                    "verdict would be withdrawn. The second fragile bar"),
    Threshold(
        "REFIT_REACH_RSR", 0.0095, MEASURED,
        "the median RSR improvement a continuous real-space torsion "
        "refit actually delivered. n = 22 residues, ONE structure, one "
        "map, measured against a median required drop of 0.0704, with "
        "0.0020 of that attributable to map re-phasing alone. A SAMPLE "
        "OF ONE STRUCTURE: it is a reach for this instrument on this "
        "kind of target and is not a property of refitting",
        sensitivity="0.0076 to 0.0114, against a median required drop of "
                    "0.0704. Both ends are an order of magnitude short, "
                    "so on that set the verdict does not move. On a "
                    "target whose gap is near 0.0095 the bar decides, "
                    "which is why a recommendation states the gap and "
                    "the reach side by side"),
    Threshold(
        "MOLPROBITY_TOLERANCE", 0.01, IMPORTED,
        "one unit in the last place both MolProbity programs print. A "
        "bar at zero would refuse a write for rounding alone",
        module="depverdict.validate.molprobity", attr="TOLERANCE",
        sensitivity="0.008 to 0.012, and a genuine rise smaller than "
                    "either is invisible because the programs do not "
                    "print it. The regression this gate targets is 184 "
                    "and 82 times the tolerance"),
    Threshold(
        "UNMODELLED_EXCLUDE_A", 1.2, CHOSEN,
        "how far from a modelled atom centre a point must be before it "
        "counts as unmodelled. Below a covalent bond length (1.33 to "
        "1.54 A on a protein main chain) so the position of a MISSING "
        "bonded atom survives it. This tree does not apply it: it "
        "requires the record to state it, and gives NO VERDICT on "
        "missing atoms where it is absent or zero",
        sensitivity="0.96 to 1.44. At 1.44 a lobe marking a missing atom "
                    "1.33 A from its neighbour would be excluded with "
                    "it, so the upper end of that range can hide the "
                    "feature the measurement exists to find"),
    Threshold(
        "ION_REFUTED_SIGMA", -3.0, IMPORTED,
        "mFo-DFc, in sigma at an ion's own position, below which the "
        "difference map refutes an ion the depositor did not declare. "
        "The phase gate applies the same constant to the same "
        "measurement before it admits the removal. The value is "
        "`diagnose.density.NEGATIVE`, the mFo-DFc at which this package "
        "calls an atom contradicted by the data, and the one "
        "`refine.waters` applies to a water's refuting density: the "
        "conventional 3 sigma difference-map contour, chosen and not "
        "measured",
        module="depverdict.orchestrate.phases", attr="ION_REFUTED_SIGMA",
        sensitivity="-3.6 to -2.4. The bar separates a map that denies "
                    "an atom from weak density. Raised toward -2.4 it "
                    "admits the removal of an ion whose site is only "
                    "weakly negative, which a correctly placed ion at "
                    "partial occupancy can show; lowered toward -3.6 it "
                    "keeps an ion the map contradicts. No cohort "
                    "measurement places it"),
)

_THRESHOLD = {t.name: t for t in THRESHOLDS}


def bar(name: str) -> float:
    """The value of one bar by name. Raises on a name that is not one."""
    if name not in _THRESHOLD:
        raise PolicyError(
            f"{name!r} is not a threshold this policy declares. It has: "
            + ", ".join(sorted(_THRESHOLD)))
    return _THRESHOLD[name].value


def resolve_thresholds() -> list:
    """Every bar, compared against the package constant it copies.

    Five answers:

      AGREES              both exist and hold the same number.
      DISAGREES           both exist and the numbers differ: two copies
                          of one bar have diverged.
      ATTRIBUTE ABSENT    the module imports and does not define the
                          constant. Not verified, and not a pass.
      COULD NOT IMPORT    the module could not be imported. Counted and
                          printed, never skipped.
      NO PACKAGE CONSTANT this bar is the policy's own and copies
                          nothing, so there is nothing to compare it to.

    `resolved_from` names the file each module came from. In a git
    worktree the editable install can resolve a submodule the worktree
    lacks to the shared checkout's copy, so each comparison states which
    file it read.
    """
    out = []
    for t in THRESHOLDS:
        row = t.as_dict()
        row["resolved_from"] = None
        if not t.module:
            row["agreement"] = "NO PACKAGE CONSTANT"
            row["package_value"] = None
            out.append(row)
            continue
        try:
            mod = importlib.import_module(t.module)
        except Exception as exc:                             # noqa: BLE001
            row["agreement"] = "COULD NOT IMPORT"
            row["package_value"] = None
            row["why"] = f"{type(exc).__name__}: {exc}"
            out.append(row)
            continue
        row["resolved_from"] = getattr(mod, "__file__", None)
        if not hasattr(mod, t.attr):
            row["agreement"] = "ATTRIBUTE ABSENT"
            row["package_value"] = None
            row["why"] = (f"{t.module} imports from "
                          f"{row['resolved_from']} and defines no "
                          f"{t.attr}, so this bar was NOT verified "
                          f"against the package. That is not a pass")
            out.append(row)
            continue
        v = getattr(mod, t.attr)
        row["package_value"] = v
        row["agreement"] = (
            "AGREES" if isinstance(v, (int, float))
            and math.isclose(float(v), float(t.value), rel_tol=1e-9)
            else "DISAGREES")
        out.append(row)
    return out


# =====================================================================
# THE OPERATIONS THIS TREE MAY RECOMMEND
# =====================================================================

#: What the `sf` parameter carries for an operation. Declared per
#: operation because the signature cannot distinguish the two.
SF_OBSERVATIONS = "observations"
SF_COEFFICIENTS = "coefficients"

class Operation:
    """One operation, by the function that implements it.

    `required_params` are parameter names that must be in the live
    signature. `check_operations` imports each function and reads its
    signature, so a renamed function or parameter is reported by that
    check instead of being recommended from this table.
    """

    __slots__ = ("name", "module", "func", "required_params",
                 "writes_coordinates", "claims", "route", "what_it_does",
                 "sf_is")

    def __init__(self, name, module, func, required_params,
                 writes_coordinates, claims, route, what_it_does,
                 sf_is=SF_OBSERVATIONS):
        self.name = name
        self.module = module
        self.func = func
        self.required_params = tuple(required_params)
        self.writes_coordinates = bool(writes_coordinates)
        self.claims = claims
        self.route = route
        self.what_it_does = what_it_does
        # What `sf` carries for this operation is declared, not
        # inferred. An operation that builds its own density from `sf`
        # needs map coefficients. One that hands `sf` to a refinement
        # program as HKLIN needs the observations. The two cannot be
        # told apart from the signature: both take `sf` and neither
        # takes `maps`.
        #
        # The default is observations. A density builder handed
        # amplitudes with no phases raises with the file named, while a
        # refinement handed coefficients runs and produces a wrong
        # model.
        if sf_is not in (SF_OBSERVATIONS, SF_COEFFICIENTS):
            raise ValueError(
                f"{name}: sf_is must be {SF_OBSERVATIONS!r} or "
                f"{SF_COEFFICIENTS!r}, got {sf_is!r}")
        self.sf_is = sf_is

    def as_dict(self) -> dict:
        return {"name": self.name,
                "callable": f"{self.module}.{self.func}",
                "required_params": list(self.required_params),
                "writes_coordinates": self.writes_coordinates,
                "what_it_claims": self.claims,
                "route": self.route,
                "what_it_does": self.what_it_does}


#: What an operation asserts, which decides what evidence bears on it.
#: The names `restraint` and `conformation` are
#: `depverdict.geometry.evidence`'s own.
CLAIMS_RESTRAINT = "restraint"
CLAIMS_CONFORMATION = "conformation"
CLAIMS_NOTHING = "measures only, moves no atom"
#: Removing an atom is not a statement about its conformation. A
#: truncation asserts that the atoms beyond the cut were not observed,
#: which is a claim about the experiment rather than about where a
#: group sits, and the next refinement does not reverse it. The
#: catalogue row for the operation uses the same word, and a control
#: compares the two tables.
CLAIMS_DELETION = "deletion"
#: A whole-model refinement asserts no target for any one atom. It
#: claims that the model as a whole fits the data better, so every atom
#: may move and the evidence is the free set together with the
#: quantities the refinement does not optimise. The catalogue row for
#: the operation uses the same word, and a control compares the two
#: tables.
CLAIMS_REFINEMENT = "refinement"
#: A correction that makes the model agree with the component it already
#: declares: a ligand's hand at the centres its definition declares, or
#: the L hand at a standard residue's CA. It asserts the declared
#: chemistry and nothing about where the density puts the group, so it is
#: kept on that agreement and on R-free and clashscore against its paired
#: twin, and the density is reported (criteria version 10,
#: `refine.cycle`). The catalogue rows
#: use the same word.
CLAIMS_DECLARED_COMPOSITION = "declared_composition"

OPERATIONS = (
    Operation(
        # The first step of the pipeline. Its row here gives it a route,
        # so that a phase can own it and a branch can recommend it: a
        # refinement by standard procedure is an operation the loop
        # proposes.
        "refine.refmac", "depverdict.refine.refmac", "run",
        ("model", "mtz", "out_dir"), True, CLAIMS_REFINEMENT,
        "baseline_refinement",
        "refines the whole model against the observations under the "
        "standard restraints. Asserts that the model as a whole fits "
        "the data better, so every atom may move; the cycle is judged "
        "on the free set together with the quantities a refinement does "
        "not optimise, and is rolled back if either gets worse"),
    Operation(
        "geometry.apply", "depverdict.geometry.fix", "apply",
        ("model", "operations", "out_dir"), True, CLAIMS_RESTRAINT,
        "covalent_geometry",
        "moves a bond, angle or plane toward the restraint library's "
        "ideal. Asserts that a measured value should sit at its ideal, "
        "and nothing about where the group belongs. At a standard amino "
        "acid inside a polymer a bond or angle is corrected by refining "
        "the zone around it against the map, applied wherever the "
        "refinement ran, with the density at the moved atoms recorded "
        "and not a condition, and the cycle's judge decides whether it "
        "is kept; elsewhere the move is rigid and the condition is that "
        "the support must not get WORSE",
        sf_is=SF_COEFFICIENTS),
    Operation(
        "geometry.plane", "depverdict.geometry.fix", "apply",
        ("model", "operations", "out_dir"), True, CLAIMS_RESTRAINT,
        "planarity",
        "projects a protein side chain's planar groups onto their "
        "best-fit planes, holding the main chain. Asserts that the group "
        "is planar and nothing about where it sits, so density is not a "
        "condition, and every residue corrected this way is named in the "
        "run record",
        sf_is=SF_COEFFICIENTS),
    Operation(
        # The same writer as `geometry.apply`, with a different claim.
        # Regularising a residue moves several atoms onto the library's
        # ideal conformation, which asserts where the group is. A bond
        # or angle correction asserts only that one measured value
        # belongs at its ideal. The two have separate rows so that each
        # carries its own claim and its own route.
        "geometry.idealise", "depverdict.geometry.fix", "apply",
        ("model", "operations", "out_dir"), True, CLAIMS_CONFORMATION,
        "planarity",
        "regularises one residue's internal geometry onto the restraint "
        "library's ideal, which is how a planarity outlier is addressed. "
        "Moves several atoms and asserts where they are, so the "
        "recipient density has to support the result",
        sf_is=SF_COEFFICIENTS),
    Operation(
        # Removes unsupported solvent. `refine.run.review_waters`
        # triages every ordered water through a symmetry-aware
        # neighbour search, samples 2mFo-DFc and mFo-DFc at each one
        # when a map is given, and writes a copy with the REMOVE
        # waters deleted. This row carries the `prune_solvent` route
        # that the phase table declares.
        #
        # It claims deletion, for the reason stated beside the
        # constant: removing an atom asserts that it was not observed,
        # which is a statement about the experiment rather than about
        # where a group sits, and the next refinement does not undo it.
        "solvent.prune", "depverdict.refine.run", "review_waters",
        ("model", "out_dir"), True, CLAIMS_DELETION,
        "prune_solvent",
        "triages every ordered water against its own neighbours and, "
        "when a map is given, against 2mFo-DFc and mFo-DFc sampled at "
        "each site, then writes a copy with the unsupported ones "
        "removed. Asserts that NOTHING should be modelled at the "
        "site, so the site's own density has to fail to support it. A "
        "monatomic ion leaves only where the caller names it in "
        "`ions_to_remove`, and whether it may go is the structural-ion "
        "protection's decision in orchestrate.phases: never for a "
        "declared ion, and for an undeclared one only where its own "
        "difference density refutes it",
        sf_is=SF_COEFFICIENTS),
    Operation(
        # Waters last: placed after the prune, in the solvent phase.
        "refine.place_waters", "depverdict.refine.place_waters", "place",
        ("model", "sf", "out_dir"), True, CLAIMS_CONFORMATION,
        "place_waters",
        "places an ordered water at each unmodelled positive mFo-DFc lobe "
        "at hydrogen-bonding distance from a donor or acceptor, with no "
        "close contact and a lobe the size of one atom. Asserts an atom "
        "is THERE, so the site's own density has to support it; a lobe "
        "beside a side chain, at bonding distance or in a metal-like "
        "shell is refused and named",
        sf_is=SF_COEFFICIENTS),
    Operation(
        "real_space.apply_fits", "depverdict.geometry.real_space",
        "apply_fits", ("model", "maps", "out_dir"), True,
        CLAIMS_CONFORMATION, "real_space_refit",
        "searches side-chain torsions continuously against 2mFo-DFc. "
        "Asserts the atoms belong somewhere else, so the RECIPIENT site "
        "has to support it in absolute terms"),
    # All-atom real-space refinement through Coot is a direct command
    # (`coot_rsr.refine_flagged`, in the catalogue) and not a loop route,
    # so it has no row here.
    Operation(
        # Declared here so that it has a route and a declared claim.
        # `S08` recommends this operation, `ROUTE_OF_OPERATION` is
        # derived from this table, and `decide_next` checks the
        # callable a recommendation names against it.
        #
        # It claims a conformation: a side-chain refit asserts that the
        # atoms belong somewhere else, so the recipient site has to
        # support it. That is the stricter of the two acceptance rules.
        "geometry.declash", "depverdict.geometry.declash",
        "resolve", ("model", "maps", "out_path"), True,
        CLAIMS_CONFORMATION, "declash",
        "refits the side chains a close contact licenses a move for, "
        "one refit per residue rather than per contact, and judges the "
        "result on the targeted contacts shrinking and on MolProbity's "
        "clashscore and rotamer per cent, none of which the refit "
        "optimises"),
    Operation(
        # The library-rotamer writer, declared or it cannot be driven.
        # The catalogue has carried `geometry.rotamer` with its claim
        # and its limits, and `decide_next` translates a recommendation
        # through THIS table, so with no row here no branch could name
        # it and its route belonged to no phase.
        #
        # The same writer as the bond and angle corrections, a
        # Different claim. turning a side chain into another rotamer
        # asserts the atoms beyond CB belong somewhere else, so the
        # RECIPIENT site has to support it in absolute terms, which is
        # the stricter of the writer's two evidence standards.
        #
        # Its own route, not `rotamer_ncs`. That name is the consensus
        # chooser's, whose classification is recorded as having no
        # discriminating power; the target here is chosen by scoring
        # the rotamer library's modes against this model's own map, and
        # the two must not share a clearance record.
        "geometry.rotamer", "depverdict.geometry.fix", "apply",
        ("model", "operations", "out_dir"), True, CLAIMS_CONFORMATION,
        "rotamer_by_density",
        "substitutes a library rotamer at a side chain this package's "
        "own evaluator calls an outlier, where a library mode puts the "
        "weakest side-chain atom in better density than the modelled "
        "conformation and the writer's own evidence test finds every "
        "moved atom in ordered density afterwards. Asserts the atoms "
        "belong somewhere else, so the recipient site has to support "
        "it in absolute terms",
        sf_is=SF_COEFFICIENTS),
    Operation(
        "sidechain.residue_evidence", "depverdict.geometry.sidechain",
        "residue_evidence", ("st", "maps", "chain", "seqid"), False,
        # Its own route, separate from the truncation route. This
        # operation measures and moves no atom, so a clearance rate
        # over applied operations does not describe it:
        # `ROUTE_EVIDENCE_DEFAULT` records that it clears no flag, so
        # such a rate would read zero for a route working correctly.
        CLAIMS_NOTHING, "sidechain_evidence",
        "the per-atom density profile in bond order, whether it decays "
        "outward, whether the side chain is a ring closing on the main "
        "chain, what else is in the pocket, and a recommendation derived "
        "from those"),
    Operation(
        "sidechain.truncate", "depverdict.geometry.sidechain", "truncate",
        ("model", "out_dir", "chain", "seqid", "keep_through"), True,
        CLAIMS_DELETION, "sidechain_truncation",
        "removes the side-chain atoms beyond a named one. A claim that "
        "those atoms were not observed. It does not choose the cut point "
        "and neither does this tree"),
    Operation(
        "refine.external.solve", "depverdict.refine.external", "solve",
        ("model", "sf", "targets", "out_dir"), True, CLAIMS_RESTRAINT,
        "covalent_geometry_by_refinement",
        "refines under the report's own target and sigma for each flagged "
        "angle, written as REFMAC external restraints, with a control arm "
        "carrying none so a correction the control also reaches is not "
        "credited to the restraint. Asserts that an angle should sit at "
        "the value the archive states for it, which is a claim about a "
        "measured value and not about where the group belongs"),
    Operation(
        "link.resolve_flagged_angle", "depverdict.geometry.link",
        "resolve_flagged_angle", ("chain", "index", "atom_names"), False,
        CLAIMS_NOTHING, "link_angle",
        "resolves an inter-residue angle to the monomer library's LINK "
        "target and reports the ideal, the sigma and the Z. It moves "
        "nothing: the rotation the angle route performs walks one "
        "component's bond graph and the fragment to move lies in the "
        "other residue"),
    Operation(
        "ligand.identify_component", "depverdict.ligand.identify",
        "identify_for_policy", ("chain", "seqid", "code"), False,
        CLAIMS_NOTHING, "component_identity",
        "identifies the component whose atom names are the ones modelled, "
        "by comparing the modelled name set against the restraint "
        "libraries. It moves nothing and changes nothing. It separates "
        "the two causes of a name mismatch, which have opposite fixes: "
        "the names are wrong for the right component, or the component is "
        "wrong for the right names. It reports an identity only on an "
        "EXACT name set with an equal count, and refuses a near match, "
        "because a near match applied as an identity relabels a molecule"),
    Operation(
        "ligand.rebuild_hand", "depverdict.ligand.hand", "rebuild_hand",
        ("model", "maps", "mtz", "out_dir", "chain", "seqid"), True,
        CLAIMS_DECLARED_COMPOSITION, "ligand_hand",
        "rebuilds a component's centres modelled at the opposite hand to "
        "its declared definition, from that definition, holding every "
        "atom the inversion does not move and any covalently linked "
        "atom, with the torsions of the moved atoms chosen on the map, "
        "and refines. Asserts the declared chemistry: kept when the "
        "refined model agrees with the component at every declared "
        "centre and, against its paired twin (the same refinement "
        "without the rebuild), R-free is not worse beyond the pair's "
        "interval, clashscore is not higher by more than 1.0 and the "
        "clash contacts at the atoms it moved number at most 2 more, the "
        "twin meeting the R-free and clashscore bars against the cycle's "
        "input; the density is reported"),
    Operation(
        "protein.fix_ca_hand", "depverdict.geometry.ca_hand", "fix_ca_hand",
        ("model", "maps", "mtz", "out_dir", "chain", "seqid"), True,
        CLAIMS_DECLARED_COMPOSITION, "ca_hand",
        "corrects a standard residue whose CA reads the D hand: HA and "
        "the side chain reflected through the plane of N, CA and C, or "
        "the side chain built from the library at a rotamer, chosen on "
        "the map, then refines. Never for a residue declared D. Kept on "
        "agreement with the L hand and, against its paired twin and for "
        "the twin against the cycle's input, R-free within the pair's "
        "interval and clashscore within 1.0, and against its twin at "
        "most 2 more clash contacts at the atoms it moved; the density "
        "is reported"),
    Operation(
        "molprobity.gate", "depverdict.validate.molprobity", "gate",
        ("before_model", "after_model"), False, CLAIMS_NOTHING,
        "pre_write_gate",
        "compares clashscore and rotamer outlier per cent either side of "
        "a coordinate write and refuses a model on which either rose. "
        "Neither is optimised by any operation here, which is what lets "
        "them judge one"),
)

_OPERATION = {o.name: o for o in OPERATIONS}

#: The gate every coordinate-writing recommendation carries. A
#: precondition, not a branch: it does not decide what to do, it decides
#: whether the result may be kept.
PRE_WRITE_GATE = "molprobity.gate"


def check_operations() -> list:
    """Import each operation and read its live signature.

    Each row's status is OK, MISSING FUNCTION, SIGNATURE CHANGED,
    COULD NOT READ SIGNATURE or COULD NOT IMPORT. A module that cannot
    be imported is counted and printed rather than skipped, because
    nothing was verified for it.

    `resolved_from` names the file each module came from, as in
    `resolve_thresholds`.
    """
    out = []
    for op in OPERATIONS:
        row = op.as_dict()
        row["resolved_from"] = None
        try:
            mod = importlib.import_module(op.module)
        except Exception as exc:                             # noqa: BLE001
            row["status"] = "COULD NOT IMPORT"
            row["why"] = f"{type(exc).__name__}: {exc}"
            out.append(row)
            continue
        row["resolved_from"] = getattr(mod, "__file__", None)
        fn = getattr(mod, op.func, None)
        if fn is None:
            row["status"] = "MISSING FUNCTION"
            row["why"] = f"{op.module} defines no {op.func}"
            out.append(row)
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError) as exc:
            row["status"] = "COULD NOT READ SIGNATURE"
            row["why"] = str(exc)
            out.append(row)
            continue
        names = set(sig.parameters)
        missing = [p for p in op.required_params if p not in names]
        row["signature"] = str(sig)
        if missing:
            row["status"] = "SIGNATURE CHANGED"
            row["why"] = (f"{op.module}.{op.func} has no parameter(s) "
                          f"{', '.join(missing)}")
        else:
            row["status"] = "OK"
        out.append(row)
    return out


# =====================================================================
# WHAT EACH ROUTE HAS BEEN MEASURED TO ACHIEVE
# =====================================================================
#
# The clearance figures the ranking reads. A rate is computed only for
# a route that applied at least one operation and whose result has been
# judged: `applied` above zero and `cleared` not None. In this table
# three routes meet both conditions, and each was judged by the wwPDB
# validation service, which had no part in selecting the operation. A
# route with no such measurement is ranked below the measured ones and
# labelled as unmeasured. It is not ranked as a zero and not as a one.
#
# These literals are a second copy of figures held in a project record.
# `state["route_evidence"]` overrides them whenever the record carries
# its own, and the decision names which was used.
#
# No tracked artefact carries these figures: no record under `bench/`
# holds `offered`, `applied` and `cleared` with these values, and the
# paired validation reports behind them are held outside this
# repository. They are development records rather than benchmark
# evidence. Each row carries `tracked_artefact` saying so, and a
# consumer that needs recomputable evidence reads
# `state["route_evidence"]` instead.

ROUTE_EVIDENCE_DEFAULT = {
    # Every route named in `ROUTE_OF_OPERATION` has an entry here, with
    # no figures where there are none. `R20` cites `<route>.applied` as
    # its justification, so a route absent from this table would make
    # that citation a path the table does not hold, and the
    # justification check would fail on it.
    "baseline_refinement": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no clearance record, and none is expected in this form: a "
            "whole-model refinement targets no flag, so `applied` and "
            "`cleared` do not describe it. Each run is judged on its "
            "own free set instead. One structure refined under these "
            "defaults lowered R-free by 0.0048 and narrowed the gap to "
            "R-work by 0.0100; that is one observation and not a rate"),
        "applied": None,
        "cleared": None,
        "what_this_does_not_say": (
            "that a refinement helps. On a model refined elsewhere "
            "under a protocol these defaults do not reproduce, a "
            "ten-cycle run raised R-free by 0.0277, which is why the "
            "branch that recommends this route consults the model's "
            "displacement treatment first"),
    },
    "planarity": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. The operation regularises a "
            "residue's internal geometry onto the library's ideal and "
            "has never been judged by an instrument that had no part in "
            "selecting its targets. An absent rate is reported as absent "
            "rather than borrowed from the bond-angle correction, which "
            "is a different operation with its own measurement"),
        "applied": None,
        "cleared": None,
        "what_this_does_not_say": (
            "that the route works. Whether a planarity outlier clears "
            "on the next validation report after this operation has not "
            "been measured"),
    },
    "prune_solvent": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. It has not run inside the "
            "loop, so there is nothing to "
            "measure. An absent rate is reported as absent rather "
            "than as a zero: a zero would say the route has been "
            "tried and never cleared anything, which is a different "
            "and stronger statement"),
        "applied": None,
        "cleared": None,
        "what_this_does_not_say": (
            "that the route works. The verdict rules are read from "
            "the module and the deletion has never been scored "
            "against a wwPDB report before and after"),
    },
    "declash": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. The operation has its own "
            "three-part acceptance condition, judged on quantities it "
            "does not optimise, and no run of it has yet been judged "
            "by an instrument with no part in the selection"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "ligand_hand": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. The rebuild has not been judged "
            "by an instrument that had no part in choosing it, so no "
            "clearance rate exists for it, and none is borrowed"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "ca_hand": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. The correction has not been "
            "judged by an instrument that had no part in choosing it, so "
            "no clearance rate exists for it, and none is borrowed"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "component_identity": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. The operation identifies which "
            "component the modelled atoms are of and moves no atom, so "
            "it clears no validation flag and a clearance rate over "
            "applied operations is not the right measure for it"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "covalent_geometry_by_refinement": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. It is the refinement arm of "
            "the covalent-geometry work and is judged by the free-set "
            "test rather than by flag clearance, so a rate over "
            "cleared flags would describe the wrong thing. It is kept "
            "separate from `covalent_geometry` precisely because the "
            "two are judged differently"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "sidechain_evidence": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route, and a clearance rate is not "
            "the right measure for it: the operation MEASURES and "
            "moves no atom, so it clears no flag and a rate over "
            "applied operations would be zero for a route that is "
            "working correctly"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "covalent_geometry": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "the paired before-and-after validation "
            "reports are held outside this repository, so "
            "these figures cannot be recomputed from a "
            "tracked file and must not be cited as "
            "benchmark evidence"),
        "offered": 21, "applied": 13, "cleared": 13, "introduced": 0,
        "structures": 2, "judged_by": "the wwPDB validation service",
        "source": MEASURED,
        "provenance": "7 of 7 on the full-length structure between two "
                      "rounds and 6 of 6 on the truncated one, counted "
                      "on DISTINCT corrections because one round was "
                      "built from an earlier model than the one before "
                      "it.",
        "what_it_does_not_establish":
            "that either model is better as a model. Neither was "
            "re-refined. And every one of five corrections measured "
            "afterwards returned toward the flagged value under the "
            "refinement that followed, by 67 to 120 per cent"},
    "real_space_refit": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "the paired before-and-after validation "
            "reports are held outside this repository, so "
            "these figures cannot be recomputed from a "
            "tracked file and must not be cited as "
            "benchmark evidence"),
        "offered": 132, "applied": 22, "cleared": 0, "improved": 14,
        "introduced": 26,
        "structures": 1, "judged_by": "the wwPDB validation service",
        "source": MEASURED,
        "provenance": "the side chains refitted on one structure "
                      "cleared none of the outliers they were aimed at "
                      "while most of them improved, and the validation "
                      "report counted new clashing pairs and new rotamer "
                      "outliers, every one of them in a residue the "
                      "refit moved.",
        "what_it_does_not_establish":
            "that refitting is the wrong approach. Some rotamer outliers "
            "and clashes WERE cleared, so a better conformation is "
            "findable. What failed was the acceptance condition"},
    "link_angle": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 3, "applied": 0, "cleared": 0, "introduced": 0,
        "structures": 1, "judged_by": "not judged: nothing was applied",
        "source": MEASURED,
        "provenance": "the route resolves all three inter-residue angle "
                      "targets and applies none, because no operation in "
                      "this package moves an inter-residue angle. "
                      "",
        "what_it_does_not_establish":
            "anything about whether such a correction would help. The "
            "route delivers the target, not a correction"},
    "sidechain_truncation": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 151, "applied": 151, "cleared": None,
        "structures": 2, "judged_by":
            "local gates only: no validation report has yet judged a "
            "truncated model",
        "source": MEASURED,
        "provenance": "151 side chains were cut on two structures, 135 "
                      "and 16, removing 379 and 44 atoms at a threshold "
                      "taken from each map's own empty space. Every "
                      "local gate improved or held: clashscore down by "
                      "1.05 and 0.79, rotamer outliers down by 2.31 "
                      "percentage points on the first, and bond, angle, "
                      "chirality and planarity outliers stayed at 0 on "
                      "both. 46 and 6 of the removed atoms were "
                      "themselves supported, which a branch cut costs "
                      "where two branches share a weak stem.",
        "what_it_does_not_establish":
            "what a validation report will say about the real-space fit "
            "of either model, which is the measurement that matters and "
            "which nothing local predicts. The decision is a "
            "depositor's in any case"},
    "coot_rsr": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 14, "applied": 0, "cleared": 0,
        "structures": 0, "judged_by": "not judged: nothing was applied",
        "source": MEASURED,
        "provenance": "0 operations accepted. The figure predates the "
                      "route's current acceptance measure.",
        "what_it_does_not_establish": "anything either way"},
    "place_waters": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 0, "applied": 0, "cleared": 0,
        "structures": 0,
        "judged_by": "not judged: the route has not run in the loop",
        "source": MEASURED,
        "provenance": "the route was added to the solvent phase on "
                      "2026-11-27 and has no loop run behind it.",
        "what_it_does_not_establish": "anything either way"},
    "rotamer_ncs": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 7, "applied": 0, "cleared": 0,
        "structures": 1, "judged_by": "not judged: nothing was applied",
        "source": MEASURED,
        "provenance": "all 7 outliers returned no_accepted_majority on "
                      "the truncated structure, which has ONE polymer "
                      "chain, and the route needs a consensus across "
                      "more than one copy.",
        "what_it_does_not_establish":
            "anything about the route on a structure with more than one "
            "copy, where it has not been run"},
    "rotamer_by_density": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under this route. It offers the local "
            "evaluator's rotamer outliers to the library-rotamer "
            "writer, with the target chosen by scoring the library's "
            "modes against the model's own map, and no result of it "
            "has been judged by an instrument with no part in the "
            "selection. An absent rate is reported as absent rather "
            "than borrowed from `rotamer_ncs`, which chooses its "
            "target differently"),
        "offered": None, "applied": 0, "cleared": None,
        "introduced": None},
    "flip": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 0, "applied": 0, "cleared": 0,
        "structures": 0, "judged_by": "not judged: never run here",
        "source": MEASURED,
        "provenance": "an operation of this kind exists in the package "
                      "and neither of this project's structures has "
                      "exercised it",
        "what_it_does_not_establish": "anything either way"},
    "pre_write_gate": {
        "tracked_artefact": None,
        "why_no_artefact": (
            "no record under bench/ carries these counts, so they "
            "cannot be recomputed from a tracked file and must "
            "not be cited as benchmark evidence"),
        "offered": 5, "applied": 5, "cleared": 5,
        "structures": 2, "judged_by": "the wwPDB validation service, on "
                                      "the two models it has judged",
        "source": MEASURED,
        "provenance": "the gate's two quantities reproduce the archive's "
                      "verdict to 0.11 and 0.00 of a clashscore unit "
                      "across 5 model pairs, refusing 2 and accepting 3. "
                      "",
        "what_it_does_not_establish":
            "that a model the gate accepts is correct, or that the "
            "service will agree. It compares two of MolProbity's "
            "quantities either side of a write"},
}


def route_evidence(state: dict) -> tuple:
    """(table, where it came from). The record's own, else the default."""
    own = _try(state, "route_evidence")
    if isinstance(own, dict) and own:
        return own, "the state record's own `route_evidence`"
    return ROUTE_EVIDENCE_DEFAULT, (
        "depverdict.orchestrate.policy.ROUTE_EVIDENCE_DEFAULT, which is a "
        "second copy of figures that live in a project record and is "
        "overridden by `state['route_evidence']` wherever one is "
        "supplied")


def clearance_rate(table: dict, route: str):
    """cleared over applied, or None where no rate exists.

    The denominator is what the route applied, not what it was offered.
    A route offered seven flags that applied none of them has not been
    measured: the rotamer route returns no_accepted_majority on a
    structure with one polymer chain, because it needs a consensus
    across copies, and that is a property of the structure rather than
    of the route. Dividing by `offered` would score it 0 of 7 and rank
    it below a route that was applied and cleared nothing.

    `cleared` may be None while `applied` is not: the route applied
    operations that no instrument has yet judged. That also returns
    None, so that a route whose result is unknown is not ranked as one
    that cleared nothing.

    None is not zero, and the ranking keeps them apart.
    """
    row = table.get(route)
    if not row:
        return None
    n = row.get("applied") or 0
    if not n:
        return None
    cleared = row.get("cleared")
    if cleared is None:
        return None
    return cleared / n


# =====================================================================
# THE BRANCHES
# =====================================================================

class Branch:
    __slots__ = ("bid", "scope", "order", "question", "cites", "fn")

    def __init__(self, bid, scope, order, question, cites, fn):
        self.bid = bid
        self.scope = scope
        self.order = order
        self.question = question
        self.cites = cites
        self.fn = fn


BRANCHES: dict = {}


def branch(bid, *, scope, order, question, cites):
    """Register one branch. `bid` is a literal so the source can be parsed.

    The control in `tests/test_orchestrate_policy.py` reads these ids out
    of this file with `ast` and requires each to be reached by some
    input, so a branch that is added and never exercised fails that
    control.
    """
    def deco(fn):
        if bid in BRANCHES:
            raise PolicyError(f"branch id {bid!r} is declared twice")
        BRANCHES[bid] = Branch(bid, scope, order, question, cites, fn)
        fn.branch_id = bid
        return fn
    return deco


#: Where a justification's path is resolved. A branch may key on the
#: state record, on the ranking table in use, or on the operation
#: catalogue in use, and the three are different documents. Naming the
#: document lets `verify_justifications` resolve all three.
FROM_STATE = "state record"
FROM_ROUTES = "ranking table"
FROM_CATALOGUE = "operation catalogue"

#: Comparison verbs the verifier understands as claims about absence, so
#: that "this record does not carry it" is itself checked. Everything
#: else is a claim about a value.
ABSENT_VERB = "is absent"
NOT_MEASURED_VERB = "status =="
#: "This list holds no row for that residue", which is a different claim
#: from "this list is absent": a class measured with an empty `outliers`
#: list is present and carries nothing. Both are checkable, so a result
#: that reports what was not measured is verified like any other.
NO_ROW_VERB = "holds no row for"
#: The positive counterpart of `NO_ROW_VERB`, for a branch that acts on
#: a row it found in a list. The generic comparison checks the stated
#: value against whatever the path resolves to, and a list is never
#: equal to a row identity, so the presence of a row has its own verb.
#: `S08` uses it for the clash class.
HAS_ROW_VERB = "holds a row for"


def ev(quantity, value, comparison, threshold, threshold_name="",
       derived_from=(), source=FROM_STATE):
    """One justification: the path, the value there, the comparison, the bar.

    `derived_from` names the paths a derived quantity was computed from,
    so `verify_justifications` can resolve each of them in the record.
    `source` names which document the path is resolved against.
    """
    return {"quantity": quantity, "value": value, "comparison": comparison,
            "threshold": threshold, "threshold_name": threshold_name,
            "derived_from": list(derived_from), "source": source}


def _rec(bid, action, because, fired_on, *, where="", operation=None,
         catalogue_id=None, rank_within_route=None, route=None,
         extra=None) -> dict:
    b = BRANCHES[bid]
    if not fired_on:
        raise PolicyError(
            f"branch {bid} emitted a recommendation naming no "
            f"measurement. A branch that cannot name the quantity that "
            f"fired it is not allowed here")
    # A recommendation that will be driven names the id the driver
    # resolves. `operation` is the function that implements the action,
    # which is what a reader of the record looks for. `catalogue_id` is
    # the row `driver.resolve` looks up, and one function may have
    # several, differing in the sub-operation and therefore in what the
    # cycle asserts. Only a RECOMMEND is driven, so only a RECOMMEND is
    # required to carry one: NO OPERATION and DEPOSITOR DECISION name a
    # function so that a reader can find the measurement, and nothing
    # runs them.
    if action == RECOMMEND and operation and not catalogue_id:
        raise PolicyError(
            f"branch {bid} recommends {operation!r} and names no "
            f"catalogue id. The driver resolves a catalogue id, so a "
            f"recommendation without one cannot be executed and would "
            f"be refused one cycle later with a message naming the "
            f"driver rather than the branch")
    # `b.cites` is not returned. It names the quantities a branch's own
    # guard conditions test, as a note for a reader of the source.
    # `question` and `because` state why the branch fired, and the
    # branch id is returned so a reader can find the rest.
    out = {"branch": bid, "question": b.question,
           "action": action, "where": where, "because": because,
           "fired_on": list(fired_on), "operation": operation,
           "catalogue_id": catalogue_id,
           "route": route, "rank_within_route": rank_within_route}
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------- state level

@branch("S12_refine_first_when_the_displacement_model_can_be_reproduced",
        scope="state", order=3,
        question="Can the whole model be refined by standard procedure "
                 "and the result judged on the free set?",
        cites="global_fit.recalculated.r_free, "
              "what_is_modelled.b_factor_model and "
              "what_is_modelled.tls_records")
def _s12(state, ctx):
    """The first step of the pipeline: refine, then look at what is left.

    The whole model is refined first, by standard procedure, and the
    run continues whether or not the refinement helps.

    The refinement is proposed once and judged. The cycle is kept only
    if R-free does not rise beyond what the free set resolves and no
    quantity a refinement does not optimise gets worse. Otherwise it is
    rolled back. Either way the run goes on to the next phase, because
    `decide_next` does not propose an operation already in the log.

    Not proposed where the refinement would produce a different model.
    This arm refines one isotropic displacement parameter per atom. A
    model carrying TLS groups or anisotropic parameters is refined into
    a different model by it, and the resulting R-free is not comparable
    with the starting value. That case is returned as NOT APPLICABLE,
    with the reason and with what would lift it. A model whose declared
    links name atoms that are not bonded is returned as NO VERDICT,
    because a refinement would restrain those atoms to a bond length.

    Silent where the record carries no recalculated R-free node at all,
    which is a state built without reflections: there is nothing to
    refine against, and a result here would describe the state record
    rather than the structure. Where the node exists and is not
    measured, the reason it carries is reported as NO VERDICT, because
    a refinement could not be judged.
    """
    bid = "S12_refine_first_when_the_displacement_model_can_be_reproduced"
    recalc = (((state or {}).get("global_fit") or {}).get("recalculated")
              or {})
    node = recalc.get("r_free") if isinstance(recalc, dict) else None
    if not isinstance(node, dict):
        return None
    if node.get("status") != MEASURED:
        return _rec(
            bid, NO_VERDICT,
            f"R-free could not be recalculated from this model and these "
            f"data, so a refinement could not be judged and is not "
            f"proposed: {str(node.get('reason') or 'no reason recorded')[:400]}",
            [ev("global_fit.recalculated.r_free", None, ABSENT_VERB, None,
                "not measured")])
    r_free = node.get("value")
    r_work_node = recalc.get("r_work") or {}
    r_work = (r_work_node.get("value")
              if r_work_node.get("status") == MEASURED else None)

    bm, tls = _displacement_model(state)
    if bm.get("status") != MEASURED:
        return _rec(
            bid, NO_VERDICT,
            "the model's displacement treatment was not measured, so "
            "whether a refinement here would reproduce it is unknown "
            "and none is proposed",
            [ev("what_is_modelled.b_factor_model", None, ABSENT_VERB,
                None, "not measured")])

    _link = _a_declared_link_is_not_a_bond(state)
    if _link:
        return _rec(
            bid, NO_VERDICT,
            f"a refinement is NOT proposed: this model carries "
            f"{_link['what']}. A refinement restrains every declared "
            f"link to a bond length, so it would drag those atoms "
            f"together and its R factors, contacts and geometry would "
            f"describe the record rather than the structure. Correct "
            f"the link record, then refine",
            [ev("what_is_modelled.declared_links_not_bonded", _link["n"],
                ">", 0, "links whose named atoms are not bonded")])
    blocked = _b_treatment_blocks_a_refinement(state)
    if blocked:
        return _rec(
            bid, NOT_APPLICABLE,
            f"this model carries {blocked['what']}, and the refinement "
            f"arm refines one isotropic parameter per atom. Running it "
            f"would refine this model into a different one, and the "
            f"R-free it reached would not be comparable with the "
            f"starting value. Supplying the refinement script that "
            f"produced the model is what would allow its own protocol "
            f"to be reproduced instead",
            [ev("what_is_modelled.b_factor_model", bm.get("value"), "!=",
                "isotropic",
                f"{blocked['n_anisotropic_atoms']} of "
                f"{blocked['n_atoms']} atom(s) anisotropic"),
             ev("what_is_modelled.tls_records",
                blocked["n_tls_groups"] or 0, ">=", 0,
                "TLS group definitions in the file")])

    _restarted = (bm.get("tls_restart") or {}).get("restartable") is True
    _treatment = ("TLS groups with one isotropic residual per atom, "
                  "restarted from the stated tensors and the recovered "
                  "residual" if _restarted else "isotropic, no TLS")
    gap = (round(r_free - r_work, 4)
           if isinstance(r_work, (int, float))
           and isinstance(r_free, (int, float)) else None)
    return _rec(
        bid, RECOMMEND,
        f"R-free is {r_free}"
        + (f" and R-work {r_work}, a gap of {gap}" if gap is not None
           else "")
        + ", and the model's displacement treatment is one this "
          "refinement reproduces (" + _treatment + "). Refine the whole "
          "model once by standard procedure. The cycle is kept only if "
          "R-free does not rise beyond what the free set resolves and "
          "no quantity a refinement does not optimise gets worse, and "
          "is rolled back otherwise; the run continues to the next "
          "phase in either case",
        [ev("global_fit.recalculated.r_free", r_free, ">", 0,
            "R-free is measured, so the result can be judged"),
         ev("what_is_modelled.b_factor_model", bm.get("value"),
            "!=" if _restarted else "==",
            "isotropic", "the refinement reproduces this treatment")],
        operation="refine.refmac", catalogue_id="refine.refmac",
        route="baseline_refinement",
        # Ligands are refined in their own later phase, so this
        # refinement holds every ligand and ion, and any residue
        # covalently linked to one, in place.
        extra={"kwargs": {"hold_ligands": True}})


@branch("S00_standard_geometry_without_a_report", scope="state", order=5,
        question="Is standard geometry measured, and does it carry a "
                 "fixed-target outlier, when no validation report has "
                 "been read?",
        cites="standard_geometry, measured by this package rather than "
              "read from a report")
def _s00(state, ctx):
    """Standard geometry as measured here, when no report has been read.

    A model arriving straight from refinement has no validation report,
    so every branch keyed on `validation_flags` reports that nothing
    was measured. Bond length, bond angle, chirality and planarity are
    measured by this package against the archive's own bar with no
    report required, and this branch reads that measurement.

    It fires only on fixed-target outliers. A conformation-dependent
    deviation is measured against a target that moves with the backbone,
    so a row above the bar there may reflect an unusual conformation
    rather than wrong geometry. A fixed-target outlier is a bond or an
    angle that no conformation excuses. On the molecular-replacement
    set, 96 rows above the bar divide into 95 conformation-dependent
    and 1 fixed, so the two are counted separately.

    It defers to a report. Where `validation_flags` carries a
    measurement the report is the better evidence, because it is what
    the archive will say, and this branch returns nothing.

    It also defers where the state carries this package's own bond rows
    (`local_validation.bond`). Those are the same bonds, one row each,
    and the row branches decide them as they decide a report's rows.
    """
    for cls in ctx["flag_classes"]:
        if _try(state, f"validation_flags.{cls}", default=None) is not None:
            return None

    # Where the state carries this package's own bond rows, each is
    # decided by the row branches. Building one operation over the same
    # bonds here as well would recommend each of them twice.
    if local_geometry_stand_ins(state, "bond")[0]:
        return None

    node = _try(state, "standard_geometry", default=None)
    if not isinstance(node, dict):
        return None
    if node.get("state") != MEASURED:
        return None

    fixed = node.get("n_above_bar_fixed_target")
    cd = node.get("n_above_bar_conformation_dependent")
    if not isinstance(fixed, int):
        return None
    if fixed <= 0:
        # Measured, and no fixed-target row is above the bar. That is a
        # measured emptiness, which is a different statement from the
        # absence S01 reports, so it is stated by this branch.
        return _rec(
            "S00_standard_geometry_without_a_report", NO_OPERATION,
            f"standard geometry was measured by this package and no "
            f"fixed-target restraint is above the archive's bar"
            + (f", though {cd} conformation-dependent row(s) are, which "
               f"a moving target does not make an error"
               if isinstance(cd, int) and cd else "")
            + ". No validation report has been read, so this says "
              "nothing about what one would report",
            [ev("standard_geometry.n_above_bar_fixed_target", fixed,
                "==", 0, "the archive's bar")])

    # The sites are built from the rows the measurement returned. A
    # recommendation that names an operation and no site is refused by
    # the adapter: the driver supplies the model and the output
    # directory and owns neither the residue nor the atoms.
    #
    # The uncapped subset is read first. `above_bar` is capped at 40
    # for the record's size, while the counts quoted in this branch's
    # sentences are computed over the full set.
    # `above_bar_fixed_target_rows` carries every fixed-target row,
    # which is the only kind this branch builds from. The capped list
    # is the last fallback, for a record that lacks the uncapped
    # fields, and `rows_were_capped` records that it was used, so the
    # sentence states the bound instead of quoting a count over rows it
    # did not examine.
    #
    # Each source is tried until one has rows in it. A key that is
    # present with an empty list does not end the search, because a
    # populated list may sit under the next key. The chain is ordered
    # by how complete each source is.
    rows, rows_were_capped = [], False
    for _key in ("above_bar_fixed_target_rows", "above_bar_rows",
                 "above_bar"):
        _got = node.get(_key)
        if _got:
            rows = _got
            rows_were_capped = (_key == "above_bar"
                                and bool(node.get("above_bar_capped_at")))
            break
    ops, unaddressable = [], 0
    for r in rows:
        if not isinstance(r, dict) or r.get("conformation_dependent"):
            continue
        if (r.get("kind") or "") != "bond":
            # One kind per recommendation. An angle is a different
            # operation with a different claim, and bundling the two
            # would log one cycle under two claims.
            continue
        chain, resnum = r.get("chain"), r.get("resnum")
        atoms = r.get("atoms") or []
        if chain is None or resnum is None or len(atoms) != 2:
            unaddressable += 1
            continue
        # `geometry.fix` reads `seqid`, and the measurement calls the
        # same number `resnum`, so the key is renamed here. The
        # insertion code is carried too, because a residue number
        # without one is a different residue from the same number with
        # one.
        ops.append({"op": "bond", "chain": str(chain),
                    "seqid": int(resnum),
                    "icode": str(r.get("icode") or "").strip(),
                    "atoms": [str(a) for a in atoms]})
    if not ops:
        # Measured, and nothing this operation can address. Reported
        # rather than passed over, because a fixed-target count above
        # zero with no addressable row is not a clean model.
        return _rec(
            "S00_standard_geometry_without_a_report", NO_OPERATION,
            f"{fixed} fixed-target restraint(s) are above the archive's "
            f"bar and none of the {len(rows)} row(s) examined is a bond "
            f"this branch can address"
            + (f", with {unaddressable} row(s) naming no residue or not "
               f"two atoms" if unaddressable else "")
            # The bound is stated where it applies, so that a verdict
            # over a capped list is not read as a verdict over the full
            # count.
            + (f". NOTE: this record carries only the first "
               f"{node.get('above_bar_capped_at')} rows, so rows beyond "
               f"that were NOT examined and this is a verdict over what "
               f"was carried, not over all {fixed}"
               if rows_were_capped else "")
            + ". The measurement stands; this branch has no operation "
              "for it",
            [ev("standard_geometry.n_above_bar_fixed_target", fixed,
                ">", 0, "the archive's bar")])

    _map_read, _map_status = _a_map_was_read(state)
    if not _map_read:
        # Measured, addressable, and not drivable on this state. The
        # correction is scored on the map and the run has none, so the
        # call would be refused. Stated here because this is a state
        # branch and no later branch answers for these rows.
        return _rec(
            "S00_standard_geometry_without_a_report", NO_VERDICT,
            f"{fixed} fixed-target restraint(s) are at or above the "
            f"archive's bar and {len(ops)} bond site(s) could be "
            f"addressed, but no map was read for this state. The "
            f"correction moves atoms against the map when it is called, "
            f"so recommending it from here would be "
            f"recommending a call that is refused. Supply map "
            f"coefficients, or reflections they can be computed from. "
            f"The measurement of the geometry stands",
            [ev("standard_geometry.n_above_bar_fixed_target", fixed,
                ">", 0, "the archive's bar"),
             ev("maps_used.status", _map_status, "is not", "MEASURED",
                "none")],
            where=f"{ops[0]['chain']}/{ops[0]['seqid']}",
            extra={"n_bond_sites_built": len(ops)})
    return _rec(
        "S00_standard_geometry_without_a_report", RECOMMEND,
        f"{fixed} fixed-target restraint(s) are at or above the "
        f"archive's bar for standard geometry, measured by this package "
        f"with no validation report read"
        + (f". A further {cd} are conformation-dependent and are NOT "
           f"counted here, because their target moves with the backbone"
           if isinstance(cd, int) and cd else "")
        + ". Bond length, bond angle, chirality and planarity are the "
          "non-negotiables: a fixed-target outlier is one no "
          "conformation excuses",
        [ev("standard_geometry.n_above_bar_fixed_target", fixed,
            ">", 0, "the archive's bar")],
        # The table key and the catalogue id are different names for
        # different things. `operation` is the policy's own key for the
        # callable, and `_OPERATION` carries `geometry.apply`.
        # `catalogue_id` is the row the cycle resolves, and several rows
        # share that one callable. Keeping the two apart lets the
        # composition control compare the two declarations.
        operation="geometry.apply", catalogue_id="geometry.bond",
        # The route is named, because the ranking block reads it and
        # prints a sentence about it. `ROUTE_OF_OPERATION` maps
        # `geometry.apply` to `covalent_geometry`, which the route table
        # records as 13 applied, 13 cleared and 0 introduced across 2
        # structures judged by the wwPDB validation service.
        route=ROUTE_OF_OPERATION["geometry.apply"],
        where=f"{ops[0]['chain']}/{ops[0]['seqid']}",
        extra={"kwargs": {"operations": ops},
               "n_bond_sites_built": len(ops),
               "rows_not_addressable": unaddressable,
               "conformation_dependent_not_counted": cd})


@branch("S01_no_class_was_measured", scope="state", order=10,
        question="Did anything measure the validation flags at all?",
        cites="the record's own NOT MEASURED convention")
def _s01(state, ctx):
    rows = []
    for cls in ctx["flag_classes"]:
        node = _try(state, f"validation_flags.{cls}", default=None)
        if node is not None:
            return None
        rows.append(cls)
    return _rec("S01_no_class_was_measured", NO_VERDICT,
                "no flag class in this record carries a measurement, so "
                "nothing was compared and nothing is established. An "
                "absent report is not a clean report",
                [ev("validation_flags.<class>", 0, "classes measured ==",
                    0, "none")])


@branch("S02_measured_and_the_set_is_empty", scope="state", order=20,
        question="Was every class measured and did every one come back "
                 "at zero?",
        cites="the per-class counts under validation_flags")
def _s02(state, ctx):
    total, seen = 0, 0
    for cls in ctx["flag_classes"]:
        v = _try(state, f"validation_flags.{cls}")
        if v is None:
            return None
        seen += 1
        total += int(v)
    if total or not seen:
        return None
    return _rec("S02_measured_and_the_set_is_empty", NO_OPERATION,
                f"all {seen} flag classes were measured and every one is "
                f"zero. That is a measured emptiness and not an absence "
                f"of measurement",
                [ev("validation_flags.<class>", total,
                    "sum over measured classes ==", 0, "none")])


@branch("S03_the_judge_could_not_be_run", scope="state", order=30,
        question="Is the instrument that judges a coordinate write "
                 "available?",
        cites="independent_quality.clashscore, absent when the instrument "
        "could not be run")
def _s03(state, ctx):
    node = _try(state, "independent_quality.clashscore", default=None)
    if node is not None:
        return None
    raw = None
    try:
        raw = _at(state, "independent_quality.clashscore", raw=True)
    except PathAbsent:
        pass
    why = (raw or {}).get("reason") if isinstance(raw, dict) else None
    return _rec("S03_the_judge_could_not_be_run", NO_VERDICT,
                "MolProbity's clashscore is not in this record, so every "
                "recommendation that writes coordinates carries a "
                "pre-write gate that COULD NOT RUN. That is not a pass: "
                "the model would be compared with nothing. "
                + (f"The record says: {why}" if why else
                   "The record does not carry the quantity at all"),
                [ev("independent_quality.clashscore", None,
                    NOT_MEASURED_VERB if raw is not None else ABSENT_VERB,
                    NOT_MEASURED_STATUS, "none")])


@branch("S04_unmodelled_density_was_sampled_at_the_atoms", scope="state",
        order=40,
        question="Was unmodelled positive difference density measured "
                 "AWAY from modelled atom centres?",
        cites="density.unmodelled_positive_density and the bars beside it")
def _s04(state, ctx):
    n = _try(state, "density.unmodelled_positive_density.n_lobes")
    if n is None:
        return None
    excl = _try(state,
                "density.unmodelled_positive_density.bars.exclude_within_A")
    if excl is not None and float(excl) > 0:
        return None
    return _rec("S04_unmodelled_density_was_sampled_at_the_atoms",
                NO_VERDICT,
                f"this record counts {n} unmodelled positive lobe(s) and "
                f"states no exclusion radius around modelled atoms "
                f"({excl!r}). A lobe marking where an atom BELONGS is by "
                f"construction not at an atom already modelled, so a "
                f"count taken at atom centres cannot see one whatever "
                f"threshold it used. No statement about missing atoms is "
                f"made from it",
                [ev("density.unmodelled_positive_density.bars."
                    "exclude_within_A", excl,
                    "<=" if excl is not None else ABSENT_VERB, 0.0,
                    "UNMODELLED_EXCLUDE_A")])


@branch("S05_unmodelled_density_means_a_missing_atom", scope="state",
        order=50,
        question="Is there positive difference density where no atom is "
                 "modelled?",
        cites="density.unmodelled_positive_density.n_lobes against "
        "bars.exclude_within_A")
def _s05(state, ctx):
    n = _try(state, "density.unmodelled_positive_density.n_lobes")
    excl = _try(state,
                "density.unmodelled_positive_density.bars.exclude_within_A")
    if n is None or excl is None or float(excl) <= 0:
        return None
    if int(n) < 1:
        return _rec("S05_unmodelled_density_means_a_missing_atom",
                    NO_OPERATION,
                    f"no positive mFo-DFc lobe passed the bars more than "
                    f"{excl} A from any modelled atom. That is a measured "
                    f"absence of unmodelled density at this threshold, "
                    f"and it is not an absence of anything else",
                    [ev("density.unmodelled_positive_density.n_lobes",
                        int(n), "<", 1, "none")])
    strongest = _try(state,
                     "density.unmodelled_positive_density.strongest_sigma")
    return _rec("S05_unmodelled_density_means_a_missing_atom",
                NOT_APPLICABLE,
                f"{int(n)} positive mFo-DFc lobe(s) sit more than {excl} "
                f"A from any modelled atom"
                + (f", the strongest at {strongest} sigma" if strongest
                   else "")
                + ". That says an atom is MISSING, which is a different "
                  "statement from a weak or negative value AT an atom, "
                  "and it is the most common real refinement action. NO "
                  "OPERATION IN THIS PACKAGE ADDS AN ATOM: the lobes are "
                  "reported with their peak sigma, volume and nearest "
                  "modelled atom so one can be built by hand, and the "
                  "capability is named here rather than left as silence",
                [ev("density.unmodelled_positive_density.n_lobes", int(n),
                    ">=", 1, "none"),
                 ev("density.unmodelled_positive_density.bars."
                    "exclude_within_A", excl, ">", 0.0,
                    "UNMODELLED_EXCLUDE_A")])


# ----------------------------------------------------------- row level

def _ion_site(where: str):
    """`CHAIN/SEQID` as a `(chain, seqid)` pair, or None where the site
    carries no integer residue number."""
    chain, _, seq = str(where or "").partition("/")
    try:
        return (chain, int(seq))
    except ValueError:
        return None


@branch("S16_an_undeclared_ion_its_own_difference_density_refutes_is_removed",
        scope="state", order=67,
        question="Is there a modelled ion the depositor did not declare "
                 "structural whose own difference density refutes it?",
        cites="model.monatomic_ions, density.per_residue_fit.non_polymer, "
              "inputs.structural_ions and the bar ION_REFUTED_SIGMA")
def _s16(state, ctx):
    """The density review of the ions the depositor did not declare.

    Each monatomic ion the model carries and the depositor's list of
    structural ions does not name is reviewed against its own difference
    density. The refuted ones are proposed for removal through the prune
    route, named in `ions_to_remove`. A declared ion is never proposed.

    THE MEASUREMENT. mFo-DFc, in sigma, at the ion's own atom: the
    `min_fofc_sigma` of the ion's row in
    `density.per_residue_fit.non_polymer`, which the state record
    samples with `diagnose.density.residue_density` on the map the state
    was measured with. For a one-atom residue the minimum over its heavy
    atoms is the value at that atom.

    THE BAR. Below `ION_REFUTED_SIGMA`, -3.0 sigma, a copy of
    `orchestrate.phases.ION_REFUTED_SIGMA`, which the phase gate applies
    to the same measurement before it admits the removal. The value is
    `diagnose.density.NEGATIVE`, the mFo-DFc at which this package calls
    an atom contradicted by the data, and the one `refine.waters`
    applies to a water's refuting density. It is the map denying that an
    atom belongs at the site, which is a different statement from weak
    density: an ion at partial occupancy reads weak and is kept.

    The ions are `model.monatomic_ions`, the state record's list of
    one-atom residues whose element is not C, N, O, S, H or D. The
    depositor's list is `inputs.structural_ions`, which the driver
    writes from the run's own input. Where the record carries no list,
    no ion is declared.

    The proposal names the refuted ions and nothing else:
    `remove_waters` is False, so the water triage is reported and no
    water is deleted in the same cycle, and the cycle's judgement
    concerns the ions alone.

    ON NOTHING: SILENT where the record lists no ion, because a model
    with no ion has nothing for this review. An ion with no measurement
    at its site is never proposed; NO VERDICT names it.
    """
    bid = "S16_an_undeclared_ion_its_own_difference_density_refutes_is_removed"
    ions = _try(state, "model.monatomic_ions", default=None)
    if not isinstance(ions, list) or not ions:
        return None
    decl = _try(state, "inputs.structural_ions", default=None)
    list_given = isinstance(decl, dict) and bool(decl.get("declared"))
    declared = ({str(x) for x in (decl.get("ions") or ())}
                if list_given else set())
    if list_given:
        declaration = ev("inputs.structural_ions.declared", True, "==",
                         True, "a structural-ion list was supplied")
    elif isinstance(decl, dict):
        declaration = ev("inputs.structural_ions.declared", False, "==",
                         False, "no structural-ion list was supplied")
    else:
        declaration = ev("inputs.structural_ions", None, ABSENT_VERB,
                         None, "no structural-ion list reached this "
                               "decision, so no ion is declared")
    sites = [str(i.get("where")) for i in ions
             if isinstance(i, dict) and i.get("where")]
    undeclared = [w for w in sites if w not in declared]
    if not undeclared:
        return _rec(bid, NO_OPERATION,
                    f"{len(sites)} monatomic ion(s) are modelled and the "
                    f"depositor declared every one structural "
                    f"({', '.join(sites[:12])}). A declared ion is never "
                    f"removed, so this review has nothing to measure",
                    [declaration])

    node_path = "density.per_residue_fit.non_polymer"
    try:
        rows = _at(state, node_path)
    except NotMeasured:
        return _rec(bid, NO_VERDICT,
                    f"{len(undeclared)} undeclared ion(s) are modelled "
                    f"({', '.join(undeclared[:12])}) and no map reached "
                    f"this decision, so none was reviewed against its "
                    f"own density. Supply map coefficients",
                    [declaration,
                     ev(node_path, None, NOT_MEASURED_VERB,
                        NOT_MEASURED_STATUS, "no map reached the decision")])
    except PathAbsent:
        return _rec(bid, NO_VERDICT,
                    f"{len(undeclared)} undeclared ion(s) are modelled "
                    f"({', '.join(undeclared[:12])}) and the record "
                    f"carries no density for non-polymer residues, so "
                    f"none was reviewed against its own density",
                    [declaration,
                     ev(node_path, None, ABSENT_VERB, None,
                        "no non-polymer density in the record")])
    index = {str(r.get("where")): k for k, r in enumerate(rows or [])
             if isinstance(r, dict) and r.get("where")}

    refuted, supported, unmeasured, reviewed = [], [], [], []
    for w in undeclared:
        k = index.get(w)
        v = (rows[k].get("min_fofc_sigma") if k is not None else None)
        site = _ion_site(w)
        if k is None or site is None or isinstance(v, bool) or \
                not isinstance(v, (int, float)):
            unmeasured.append((w, k))
            reviewed.append({"where": w, "min_fofc_sigma": None,
                             "verdict": "not measured"})
            continue
        if v < bar("ION_REFUTED_SIGMA"):
            refuted.append((w, k, float(v), site))
            reviewed.append({"where": w, "min_fofc_sigma": float(v),
                             "verdict": "refuted"})
        else:
            supported.append((w, k, float(v)))
            reviewed.append({"where": w, "min_fofc_sigma": float(v),
                             "verdict": "not refuted"})

    if refuted:
        fired = [declaration]
        for w, k, v, _site in refuted:
            fired.append(ev(f"{node_path}[{k}].where", w, "==", w,
                            "the ion's own row"))
            fired.append(ev(f"{node_path}[{k}].min_fofc_sigma", v, "<",
                            bar("ION_REFUTED_SIGMA"), "ION_REFUTED_SIGMA"))
        return _rec(bid, RECOMMEND,
                    f"{len(refuted)} ion(s) the depositor did not declare "
                    f"sit in difference density that refutes them: "
                    + ", ".join(f"{w} at {v:.2f} sigma" for w, _k, v, _s
                                in refuted)
                    + f", each below {bar('ION_REFUTED_SIGMA')} sigma "
                    f"(ION_REFUTED_SIGMA). Remove exactly these, by "
                    f"name, through the prune route, deleting no water "
                    f"in the same cycle. "
                    + (f"{len(supported)} other undeclared ion(s) are not "
                       f"refuted and are kept. " if supported else "")
                    + (f"{len(unmeasured)} undeclared ion(s) carry no "
                       f"measurement and are kept: "
                       f"{', '.join(w for w, _k in unmeasured[:8])}. "
                       if unmeasured else "")
                    + (f"{len(declared)} declared ion(s) are never "
                       f"removed." if declared else ""),
                    fired,
                    operation="solvent.prune",
                    catalogue_id="solvent.prune",
                    route="prune_solvent",
                    extra={"kwargs": {
                        "ions_to_remove": [list(s) for _w, _k, _v, s
                                           in refuted],
                        "remove_waters": False},
                        "ions_reviewed": reviewed})

    if unmeasured:
        fired = [declaration]
        for w, k in unmeasured:
            if k is None:
                fired.append(ev(node_path, None, NO_ROW_VERB, w,
                                "no density was sampled at this ion"))
            else:
                fired.append(ev(f"{node_path}[{k}].min_fofc_sigma", None,
                                "==", None,
                                "no mFo-DFc was sampled at this ion"))
        return _rec(bid, NO_VERDICT,
                    f"{len(unmeasured)} undeclared ion(s) carry no "
                    f"difference density at their own position "
                    f"({', '.join(w for w, _k in unmeasured[:12])}), so "
                    f"nothing refutes them and nothing is proposed. A "
                    f"map file with no mFo-DFc coefficients gives this",
                    fired, extra={"ions_reviewed": reviewed})

    lowest = min(supported, key=lambda t: t[2])
    return _rec(bid, NO_OPERATION,
                f"{len(supported)} undeclared ion(s) were reviewed "
                f"against their own difference density and none is "
                f"refuted: the lowest mFo-DFc is {lowest[2]:.2f} sigma "
                f"at {lowest[0]}, not below {bar('ION_REFUTED_SIGMA')} "
                f"sigma (ION_REFUTED_SIGMA), so every one is kept",
                [declaration,
                 ev(f"{node_path}[{lowest[1]}].min_fofc_sigma", lowest[2],
                    ">=", bar("ION_REFUTED_SIGMA"), "ION_REFUTED_SIGMA")],
                extra={"ions_reviewed": reviewed})


@branch("S11_a_clashing_water_the_density_does_not_support_is_removed",
        scope="state", order=68,
        question="Are there report-flagged ordered waters or "
                 "crystallization additives whose site is empty once "
                 "they are removed?",
        cites="depverdict.refine.waters.REMOVAL_GROUNDS, "
              "depverdict.refine.additives.CANDIDATE_RULE and "
              "depverdict.orchestrate.driver.vacated_water_sites")
def _s11(state, ctx):
    """Removal of report-flagged ordered waters whose site is empty.

    A water is a candidate on any of the report-flagged grounds of
    `refine.waters.REMOVAL_GROUNDS`: a serious clash, any clash with a
    report RSCC below `refine.waters.RSCC_FLAGGED`, or mFo-DFc below
    -3.0 sigma at the water. Weak density alone is never a ground. The
    candidates are a selection and not a verdict: the operation is asked
    for `removal_rule="report_flagged"`, and the driver keeps the
    deletion only where every vacated site is empty in the map the cycle
    recomputes without the waters (`driver.vacated_water_sites`), and only
    where nothing the cycle judge guards gets worse. A water whose site
    is occupied is kept by every later proposal
    (`residues_held_at_their_site`) and reported to the depositor.

    The same call deletes the crystallization additives the report flags
    (`refine.additives.candidates`: a clash with a polymer residue and RSCC
    below 0.80, or RSCC below 0.60), under the same vacated-site judgement.
    A component the file declares the subject of investigation is never
    one, and a file that declares no subject removes no additive. A
    biological ligand is never deleted here.

    The clash reasons come from the validation report's residue rows
    where a report is supplied, and from a symmetry-aware neighbour
    search over the model otherwise. The weak-density reasons come from
    the report's real-space metrics alone. `driver._build_kwargs`
    supplies the report to any operation that declares it, and with
    maps and no report a water reaches REMOVE through negative
    difference density only.

    The branch is state-scope and ordered before `S08`, for two reasons.
    The operation triages every water itself and takes no targets, so a
    row-scope branch would emit one identical recommendation per water.
    And a clash relieved by deleting an unsupported water is addressed
    before a protein side chain is moved into it: removing an atom the
    map refutes is the smaller claim.

    Applies to waters, and, under the report-flagged rule, to the
    crystallization additives the validation report flags
    (`refine.additives`, never a declared subject of investigation). The
    water triage is gated on `WATER_NAMES`. `review_waters` deletes an
    ion only where the caller names it in
    `ions_to_remove`, and this branch names none. The ions the
    depositor did not declare are reviewed by `S16`, against their own
    difference density.
    """
    waters = _try(state, "model.n_ordered_waters", default=None)
    # `_try` resolves a measured node to its value, not to the node, so
    # the clashscore arrives here as a number. The dict case below
    # covers a node that `_at` does not unwrap.
    clash_v = _try(state, "independent_quality.clashscore", default=None)
    if isinstance(clash_v, dict):
        clash_v = (clash_v.get("value")
                   if clash_v.get("status") == MEASURED else None)
    if clash_v is None:
        # The report's own count, where the local measurement is absent.
        # Either establishes that close contacts exist, which is all
        # this branch needs: the operation measures each contact itself.
        clash_v = _try(state, "validation_flags.clash.value",
                       default=None)

    if waters is None:
        # Silent, not a pass. Nothing was counted, so nothing is known,
        # and a result here would describe the state record rather than
        # the structure.
        return None
    if not isinstance(waters, int) or waters <= 0:
        return _rec("S11_a_clashing_water_the_density_does_not_support_"
                    "is_removed", NO_OPERATION,
                    f"the model carries {waters} ordered water(s), so "
                    f"there is nothing for this route to triage. That "
                    f"is a measured emptiness and not a clean "
                    f"structure: it says the class is absent here",
                    [ev("model.n_ordered_waters", waters, "==", 0,
                        "no ordered waters are modelled")])

    # `_try` unwraps a measured node to its value, and the value of
    # `maps_used` is the map path, a string. Both shapes are read: the
    # string that a node built by `state.measured()` resolves to, and a
    # dict for a node that `_at` does not unwrap.
    maps_used = _try(state, "maps_used", default=None)
    if isinstance(maps_used, str):
        have_map = bool(maps_used.strip())
        maps_detail = maps_used
    elif isinstance(maps_used, dict):
        have_map = (maps_used.get("status") == MEASURED
                    or bool(maps_used.get("path"))
                    or bool(maps_used.get("value")))
        maps_detail = (maps_used.get("status")
                       or maps_used.get("path") or "absent")
    else:
        have_map, maps_detail = False, "absent"
    if not have_map:
        # No map reached the decision, so the branch gives NO VERDICT.
        # From the model alone a clash yields REVIEW, and REVIEW is not
        # removed, so the operation would delete nothing and the empty
        # result would read as a structure with no unsupported waters.
        return _rec("S11_a_clashing_water_the_density_does_not_support_"
                    "is_removed", NO_VERDICT,
                    f"{waters} ordered water(s) are modelled and no map "
                    f"reached this decision. A clash alone yields "
                    f"REVIEW and REVIEW is never removed, so this route "
                    f"would delete nothing and the empty result would "
                    f"read as a structure with no unsupported waters. "
                    f"Supply map coefficients",
                    [ev("maps_used", maps_detail, "!=",
                        MEASURED, "no map reached the decision")])

    if not isinstance(clash_v, (int, float)) or clash_v <= 0:
        return _rec("S11_a_clashing_water_the_density_does_not_support_"
                    "is_removed", NO_OPERATION,
                    f"{waters} ordered water(s) are modelled and no "
                    f"close contact is measured, so this branch proposes "
                    f"no deletion: two of the three report-flagged "
                    f"grounds are clashes, and the third, mFo-DFc below "
                    f"-3.0 sigma at the water, is not proposed on its "
                    f"own by this branch",
                    [ev("independent_quality.clashscore", clash_v,
                        "<=", 0, "no close contact is measured")])

    return _rec("S11_a_clashing_water_the_density_does_not_support_"
                "is_removed", RECOMMEND,
                f"{waters} ordered water(s) are modelled and close "
                f"contacts are measured at {clash_v}. Delete the waters "
                f"carrying a report-flagged ground (a serious clash, a "
                f"clash with a report RSCC below 0.80, or mFo-DFc below "
                f"-3.0 sigma at the water), and keep the deletion only "
                f"where the map recomputed without them shows every "
                f"vacated site empty and nothing guarded gets worse. "
                f"WEAK density alone is not a ground. The clash evidence "
                f"is read from the validation report's residue rows, so "
                f"a run with no report decides on the map arm only. The "
                f"crystallization additives the report flags are deleted "
                f"under the same judgement in a cycle of their own, after "
                f"the waters. A badly placed ion is invisible to this "
                f"branch",
                [ev("model.n_ordered_waters", waters, ">", 0,
                    "ordered waters are modelled"),
                 ev("independent_quality.clashscore", clash_v, ">", 0,
                    "close contacts are measured")],
                operation="solvent.prune",
                # The catalogue id is a separate field from the
                # operation name, and `_rec` refuses a recommendation
                # without one because the driver resolves the catalogue
                # id. Here the two strings coincide. In general they do
                # not: `geometry.apply` is recommended under the
                # catalogue id `geometry.bond`.
                catalogue_id="solvent.prune",
                route="prune_solvent",
                extra={"kwargs": {"removal_rule": WATER_REMOVAL_RULE,
                                  "remove_additives": True}})


@branch("S15_ordered_waters_at_unmodelled_difference_density",
        scope="state", order=69,
        question="Is there unmodelled positive difference density where "
                 "an ordered water would sit?",
        cites="the published bars of depverdict.refine.place_waters")
def _s15(state, ctx):
    """Unmodelled positive difference density where a water could sit.

    THE DECISION LOOP WRITES WATERS ONLY INTO A MODEL THAT IS UNDER-WATERED
    FOR ITS RESOLUTION. A water the loop adds is an addition to the model,
    and an addition needs strong evidence at the site. Into a model whose
    ordered solvent is at the level its resolution supports, every branch
    ends in NO_OPERATION, and where lobes exist the run's questions for the
    depositor name the sites that satisfy a water picker's bars
    (`questions.water_sites_question`), to be added in the depositor's own
    refinement.

    A model clearly under-watered for its resolution, read once from the
    run's input (`inputs.solvent_of_the_run_input`, the verdict of
    `refine.place_waters.under_watered`), is the early model a user brings
    before solvent has been built. There the branch recommends
    `refine.place_waters` under `UNDER_WATERED_RULE`: interpolated peak
    positions, a hydrogen-bond partner at 2.5 to 3.3 A, no new clash, no
    refill of a site this run emptied, and every placed water keeping its
    density in the map recomputed from the model carrying it. R-free
    against the run's input then decides the cycle (criteria version 14),
    so where the input's R-free was not measured nothing is placed and the
    reason is recorded. `policy.decide_next` repeats the placement in
    rounds while each round is kept, up to `WATER_PLACEMENT_ROUNDS_MAX`.

    The measurement is the state's count of positive mFo-DFc lobes away
    from every modelled atom; the resolution limit and the map's source
    say whether those sites can be classified at all.
    """
    node = _try(state, "density.unmodelled_positive_density.n_lobes",
                default=None)
    n = (node.get("value") if isinstance(node, dict)
         and node.get("status") == MEASURED else
         node if isinstance(node, int) else None)
    if n is None:
        return None
    if n <= 0:
        return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                    NO_OPERATION,
                    "no unmodelled positive difference lobe was found, so "
                    "there is no site for an ordered water",
                    [ev("density.unmodelled_positive_density.n_lobes", n,
                        "==", 0, "no unmodelled positive density")])
    # THE DATA MUST RESOLVE ORDERED WATER. The limit is the placement
    # module's own, so the branch and the operation cannot disagree.
    from ..refine import place_waters as _pw
    _res = _try(state, "global_fit.header.resolution_A", default=None)
    if isinstance(_res, dict):
        _res = _res.get("value") if _res.get("status") == MEASURED else None
    if isinstance(_res, (int, float)) and \
            _pw.beyond_the_resolution_limit(_res):
        return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                    NO_OPERATION,
                    f"the data reach {_res} A, short of the "
                    f"{_pw.LOW_RESOLUTION_LIMIT_A} A limit below which a "
                    f"water picker places ordered water, so no water is "
                    f"placed from the {n} lobe(s)",
                    [ev("global_fit.header.resolution_A", _res, ">",
                        _pw.LOW_RESOLUTION_LIMIT_A,
                        "the water picker's resolution limit")])
    # THE MAP MUST COME FROM A REFINEMENT. Where the zero-cycle
    # refinement refused the model, the state brief computes a map
    # without one: no sigma-A weighting and no bulk solvent. The
    # placement bars were not set on such a map, and the operation
    # refuses a map whose source model it cannot establish.
    try:
        _mc = _at(state, "global_fit.recalculated.map_coefficients",
                  raw=True)
    except (PathAbsent, NotMeasured):
        _mc = None
    if isinstance(_mc, dict) and \
            _mc.get("route") == "computed_without_refinement":
        return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                    NO_OPERATION,
                    f"the map was computed without a refinement, because "
                    f"the zero-cycle refinement refused this model, so no "
                    f"water is placed from the {n} lobe(s): "
                    + str(_mc.get("note") or "")[:200],
                    [ev("global_fit.recalculated.map_coefficients.route",
                        _mc.get("route"), "==",
                        "computed_without_refinement",
                        "a map computed without a refinement")])
    # THE RUN INPUT DECIDES WHETHER THE LOOP PLACES AT ALL. It is read
    # once from the model the run started from, so the waters a placement
    # adds do not switch placement off part way through.
    _sol = _try(state, "inputs.solvent_of_the_run_input", default=None)
    _uw = _sol.get("under_watered") if isinstance(_sol, dict) else None
    if _uw is not True:
        _reading = (str(_sol.get("why")) if isinstance(_sol, dict)
                    else "the run input's solvent was not read")
        return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                    NO_OPERATION,
                    f"{n} positive difference lobe(s) lie away from every "
                    f"modelled atom. The run's input is not under-watered "
                    f"for its resolution ({_reading}), so the decision loop "
                    f"writes no water. The sites that satisfy a water "
                    f"picker's bars are named in the run's questions for "
                    f"the depositor, to be added in a refinement that "
                    f"refines them",
                    [ev("density.unmodelled_positive_density.n_lobes", n,
                        ">", 0, "unmodelled positive density"),
                     ev("inputs.solvent_of_the_run_input.under_watered",
                        _uw, "!=", True,
                        "the run input is not under-watered")])
    if not _sol.get("r_free_measured"):
        return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                    NO_OPERATION,
                    f"the run's input is under-watered for its resolution "
                    f"({_sol.get('why')}), and its R-free was not measured, "
                    f"so the bar on R-free against the run's input could "
                    f"not decide a placement. Nothing is placed from the "
                    f"{n} lobe(s); the sites go to the depositor",
                    [ev("inputs.solvent_of_the_run_input.r_free_measured",
                        False, "==", False,
                        "the run input's R-free was not measured")])
    return _rec("S15_ordered_waters_at_unmodelled_difference_density",
                RECOMMEND,
                f"the run's input is under-watered for its resolution "
                f"({_sol.get('why')}) and {n} positive difference lobe(s) "
                f"lie away from every modelled atom. Place waters under "
                f"the strict rule: interpolated peak positions, a "
                f"hydrogen-bond partner at 2.5 to 3.3 A, no new clash, and "
                f"every water keeping its density in the map recomputed "
                f"from the model carrying it; R-free against the run's "
                f"input decides the cycle",
                [ev("density.unmodelled_positive_density.n_lobes", n,
                    ">", 0, "unmodelled positive density"),
                 ev("inputs.solvent_of_the_run_input.under_watered",
                    True, "==", True,
                    "the run input is under-watered for its resolution")],
                operation="refine.place_waters",
                catalogue_id="refine.place_waters",
                route="place_waters",
                extra={"kwargs": {"rule": _pw.UNDER_WATERED_RULE}})


@branch("S08_relieve_the_close_contacts_the_data_licenses",
        scope="state", order=70,
        question="Are there report-flagged close contacts a licensed "
                 "side-chain refit would relieve?",
        cites="the registered conditions of depverdict.geometry.declash")
def _s08(state, ctx):
    """The route for report-flagged close contacts.

    Clashes are the largest flag class in a typical entry: on one
    package, `134` of `256` rows. `geometry.declash` carries a planner
    and a three-part acceptance condition, and this branch recommends
    it for rows of kind `clash`.

    It is state-scope and fires once, because the operation plans over
    the whole model. `plan` reads the model and the maps and decides
    per contact whether the evidence licenses a move, so a row-scope
    branch would emit one identical recommendation per flagged residue.

    It asserts nothing about whether a refit will help. The operation's
    own conditions decide that, and they are judged on quantities the
    refit does not optimise: the targeted contacts must shrink by at
    least `MIN_RELIEF`, the clashscore must not rise and the rotamer
    per cent must not rise. A contact whose evidence licenses nothing
    is reported with its reason.

    The recommendation quotes what the rows carry. The overlap, the
    partner and the atom reach the row from the report's own paired
    contacts, so the worst contact is named as well as the count.
    """
    rows = [r for r in (ctx.get("rows") or ()) if r.get("kind") == "clash"]
    if not rows:
        return None
    # Where the rows came from, so every path cited below is the path
    # that holds them. A state whose report rows were set aside at some
    # residues carries rows of both kinds, one instrument per residue,
    # so each citation names the list its own row is in.
    _REP = "validation_flags.clash"
    _by_base: dict = {}
    for _r in rows:
        _by_base.setdefault(_r.get("read_from") or _REP, []).append(_r)
    _n_rep = len(_by_base.get(_REP, []))
    _n_aside = sum(1 for _r in rows
                   if _r.get("stands_in_at_set_aside_residue"))
    if _n_rep == len(rows):
        _src = "report-flagged"
    elif _n_aside == 0:
        _src = ("locally measured (MolProbity on the model in "
                "hand, no report read)")
    elif _n_rep == 0:
        _src = ("locally measured (MolProbity on the model in hand, "
                "where the report's rows were set aside)")
    else:
        _src = (f"report-flagged ({_n_rep}) or locally measured where "
                f"the report's rows were set aside ({_n_aside})")

    def _counted(note):
        # One justification per list. A list read in full is cited by
        # its count; the subset standing in at set-aside residues has no
        # count of its own in the record, so it is a derived quantity
        # whose inputs are named.
        out = []
        for base, rs in sorted(_by_base.items()):
            if any(x.get("stands_in_at_set_aside_residue") for x in rs):
                out.append(ev(
                    f"(derived) {base}.outliers at the residues "
                    f"validation_flags.set_aside names", len(rs), ">", 0,
                    note, derived_from=(f"{base}.outliers",
                                        "validation_flags.set_aside")))
            else:
                out.append(ev(f"{base}.value", len(rs), ">", 0, note))
        return out

    maps_used = (state or {}).get("maps_used") or {}
    if not (maps_used.get("status") == "MEASURED" and maps_used.get("value")):
        # Three states. "No map was supplied" is false where a map was
        # supplied and refused, which is the usual reason this node
        # reads MEASURED with no value: a frame that does not match the
        # model, or coefficients the file does not carry. Each state
        # has its own sentence, so the reader is not sent to fetch a
        # file that was already given.
        _why = (maps_used.get("reason")
                or maps_used.get("why") or "").strip()
        if maps_used.get("status") == "MEASURED":
            _lead = (f"a map was supplied and is not usable here"
                     + (f": {_why}" if _why else
                        ", and this record does not say why"))
        elif maps_used.get("status"):
            _lead = (f"the map was not measured"
                     + (f": {_why}" if _why else ""))
        else:
            _lead = "no map was supplied"
        return _rec("S08_relieve_the_close_contacts_the_data_licenses",
                    NO_VERDICT,
                    f"{len(rows)} residue(s) carry a {_src} close "
                    f"contact and {_lead}, so whether a refit is licensed "
                    f"at any of them was not measured. The operation "
                    f"decides per contact on the density and cannot be "
                    f"asked without one",
                    [ev("maps_used", maps_used.get("value"),
                        ABSENT_VERB, None,
                        maps_used.get("status") or "absent")])

    mags = sorted(((abs(r.get("clashmag") or 0.0), r) for r in rows),
                  key=lambda t: -t[0])
    worst_mag, worst = mags[0]
    measured = [m for m, _ in mags if m > 0]
    if not measured:
        return _rec("S08_relieve_the_close_contacts_the_data_licenses",
                    NO_VERDICT,
                    f"{len(rows)} residue(s) are flagged for a close "
                    f"contact and not one row carries an overlap "
                    f"magnitude, so there is nothing to rank or quote. "
                    f"The report's paired contacts did not reach the row",
                    _counted("rows exist and none carries an overlap"))

    n_multi = sum(1 for r in rows
                  if (r.get("n_contacts_at_this_residue") or 1) > 1)
    return _rec("S08_relieve_the_close_contacts_the_data_licenses",
                RECOMMEND,
                f"{len(rows)} residue(s) carry a {_src} close "
                f"contact, worst {worst_mag:.2f} A overlap at "
                f"{worst.get('where')} {worst.get('atom')} against "
                f"{worst.get('partner_where')} "
                f"{worst.get('partner_atom')}, and {n_multi} residue(s) "
                f"are in more than one contact. A side-chain refit is "
                f"licensed only where this model's own density supports "
                f"the move, which the operation decides per contact; it "
                f"is then kept only if the targeted contacts shrink and "
                f"neither clashscore nor rotamer per cent rises, none of "
                f"which the refit optimises",
                # Paths into the state record, with the row identity as
                # the stated value. `validation_flags.clash.outliers` is
                # a list, so a magnitude cited against it would not
                # resolve. A row-level branch names the row and lets the
                # record carry the number. The overlap travels in
                # `extra`, where it is a payload and not a locator.
                [ev(f"{worst.get('read_from') or _REP}.outliers",
                    worst.get("where"), HAS_ROW_VERB,
                    worst.get("where"),
                    f"{worst_mag:.2f} A, {worst.get('atom')} against "
                    f"{worst.get('partner_where')} "
                    f"{worst.get('partner_atom')}"),
                 *_counted("residues carrying a contact")],
                operation="geometry.declash",
                catalogue_id="geometry.declash",
                route=ROUTE_OF_OPERATION.get("geometry.declash"),
                where=str(worst.get("where") or ""),
                extra={"kwargs": {},
                       "n_residues_flagged": len(rows),
                       "n_in_more_than_one_contact": n_multi,
                       "worst_overlap_angstrom": worst_mag,
                       "operation_plans_its_own_targets": True})


@branch("S14_rotamer_outliers_measured_here_go_to_the_density",
        scope="state", order=72,
        question="Did this package's own evaluator find rotamer outliers "
                 "that a library rotamer could replace where the density "
                 "supports it?",
        cites="local_validation.rotamer, measured on this file with no "
              "report")
def _s14(state, ctx):
    """The route for rotamer outliers, which had none on a single copy.

    Why this exists. with no report the state named no rotamer outlier
    at all, and with one every rotamer row ended at a branch that
    declines: the only rotamer route proposes a conformation where a
    majority of copies agree, so one protein chain has nothing to
    propose. The library-rotamer writer sat in the catalogue with no
    branch recommending it.

    It reads the local measurement, whether or not a report was given.
    A report describes the model that was uploaded. The local evaluator
    describes the file in hand, on every cycle.

    It is state-scope and fires once per outlier set, for the reason
    the clash route does: the driver examines every outlier against
    the map in one pass and a row-scope branch would spend one cycle of
    the budget on each. `proposal_over` names the set the proposal was
    made over, so a pass that changed the set is followed by another
    and a pass that changed nothing is not repeated.

    It asserts nothing about whether a substitution will help. a flag
    can be correct: a side chain in strong density at a strained
    conformation is the data. Each outlier is declined unless a library
    mode beats the modelled conformation on the weakest side-chain
    atom, and the writer then requires every moved atom to sit in
    ordered density, and the cycle is judged on clashscore and the
    rotamer percentage, none of which chose the target.

    ON NOTHING. A record with no `local_validation` node says nothing
    here: SILENT, because a record built before this measurement
    existed has no outlier list to act on and firing would accuse it.
    A node that is NOT MEASURED is NO VERDICT with the reason. A node
    measured empty is NO OPERATION and says the set is empty.
    """
    bid = "S14_rotamer_outliers_measured_here_go_to_the_density"
    try:
        node = _at(state, "local_validation.rotamer", raw=True)
    except PathAbsent:
        return None
    if not isinstance(node, dict) or "status" not in node:
        return None
    if node.get("status") == NOT_MEASURED_STATUS:
        return _rec(bid, NO_VERDICT,
                    f"this package's own rotamer evaluator did not "
                    f"produce a per-residue list, so no rotamer outlier "
                    f"is named and none is offered to an operation: "
                    f"{node.get('reason')}",
                    [ev("local_validation.rotamer", None,
                        NOT_MEASURED_VERB, NOT_MEASURED_STATUS, "none")])
    rows = [r for r in (node.get("outliers") or ())
            if isinstance(r, dict) and r.get("where")]
    n = node.get("value")
    if not n or not rows:
        return _rec(bid, NO_OPERATION,
                    f"this package's own rotamer evaluator scored "
                    f"{node.get('n_scored')} side chain(s) and calls "
                    f"none an outlier. Measured, and the set is empty, "
                    f"so there is nothing to offer an operation",
                    [ev("local_validation.rotamer.value", 0, "==", 0,
                        "the local evaluator's own outlier count")])

    maps_used = (state or {}).get("maps_used") or {}
    if not (maps_used.get("status") == "MEASURED" and maps_used.get("value")):
        _why = (maps_used.get("reason") or maps_used.get("why") or "").strip()
        if maps_used.get("status") == "MEASURED":
            _lead = ("a map was supplied and is not usable here"
                     + (f": {_why}" if _why else
                        ", and this record does not say why"))
        elif maps_used.get("status"):
            _lead = "the map was not measured" + (f": {_why}" if _why else "")
        else:
            _lead = "no map was supplied"
        return _rec(bid, NO_VERDICT,
                    f"{len(rows)} side chain(s) are rotamer outliers by "
                    f"this package's own evaluator and {_lead}, so "
                    f"whether the density supports another rotamer at "
                    f"any of them was not measured. The target is chosen "
                    f"on the density and cannot be chosen without one",
                    [ev("maps_used", maps_used.get("value"),
                        ABSENT_VERB, None,
                        maps_used.get("status") or "absent")])

    worst = min(rows, key=lambda r: (
        r.get("score_pct") if isinstance(r.get("score_pct"), (int, float))
        else 0.0, str(r.get("where"))))
    over = sorted({str(r.get("where")) + (f":{r.get('altloc')}"
                                           if r.get("altloc") else "")
                   for r in rows})
    return _rec(bid, RECOMMEND,
                f"{len(rows)} side chain(s) of {node.get('n_scored')} "
                f"scored are rotamer outliers by this package's own "
                f"evaluator, measured on this file with no report; the "
                f"lowest score is {worst.get('score_pct')} per cent at "
                f"{worst.get('where')} {worst.get('resname')}. Each is "
                f"offered a library rotamer only where a library mode "
                f"puts its weakest side-chain atom in better density "
                f"than the modelled conformation does, which is decided "
                f"per residue on this model's own map; the writer then "
                f"keeps a substitution only where every moved atom sits "
                f"in ordered density, and the cycle is kept only if "
                f"neither clashscore nor rotamer per cent rises. A flag "
                f"the density supports as modelled is left alone",
                [ev("local_validation.rotamer.outliers",
                    worst.get("where"), HAS_ROW_VERB, worst.get("where"),
                    f"{worst.get('score_pct')} per cent, "
                    f"{worst.get('resname')}"),
                 ev("local_validation.rotamer.value", len(rows), ">", 0,
                    "the local evaluator's own outlier count")],
                operation="geometry.rotamer",
                catalogue_id="geometry.rotamer",
                route=ROUTE_OF_OPERATION.get("geometry.rotamer"),
                where="",
                extra={"kwargs": {},
                       "n_outliers": len(rows),
                       "proposal_over": over,
                       "lowest_score_at": worst.get("where"),
                       "operation_plans_its_own_targets": True})


def _hand_guards(bid, state, what: str):
    """The conditions a hand correction needs before it can be proposed,
    as a result for the branch to return, or None where all hold.

    A hand correction refines, so it needs the reflections (read as a
    recalculated R-free in the state) and a map for the placement, and
    it is not proposed where a refinement would discard the model's
    displacement treatment or restrain a declared link that is not a
    bond."""
    maps_used = (state or {}).get("maps_used") or {}
    if not (maps_used.get("status") == MEASURED and maps_used.get("value")):
        return _rec(bid, NO_VERDICT,
                    f"{what}, and no map was usable here, so the placement "
                    f"the correction chooses on the map cannot be made",
                    [ev("maps_used", maps_used.get("value"), ABSENT_VERB,
                        None, maps_used.get("status") or "absent")])
    try:
        _rf = _at(state, "global_fit.recalculated.r_free")
    except (PathAbsent, NotMeasured):
        _rf = None
    if not isinstance(_rf, (int, float)):
        return _rec(bid, NO_VERDICT,
                    f"{what}, and no R-free was recalculated for this "
                    f"model, so the reflections the correction is refined "
                    f"against and judged on are not in hand",
                    [ev("global_fit.recalculated.r_free", None,
                        ABSENT_VERB, None, "not measured")])
    _link = _a_declared_link_is_not_a_bond(state)
    if _link:
        return _rec(bid, NO_OPERATION,
                    f"{what}, and the correction is refined, while this "
                    f"model carries {_link['what']}. The link record is "
                    f"corrected first",
                    [ev("what_is_modelled.declared_links_not_bonded",
                        _link["n"], ">", 0,
                        "links whose named atoms are not bonded")])
    blocked = _b_treatment_blocks_a_refinement(state)
    if blocked:
        bm, _tls = _displacement_model(state)
        return _rec(bid, NOT_APPLICABLE,
                    f"{what}, and the correction is refined, while this "
                    f"model carries {blocked['what']}, which the "
                    f"refinement cannot reproduce. The correction is left "
                    f"to the depositor's own protocol",
                    [ev("what_is_modelled.b_factor_model", bm.get("value"),
                        "!=", "isotropic",
                        f"{blocked['n_anisotropic_atoms']} of "
                        f"{blocked['n_atoms']} atom(s) anisotropic")])
    return None


@branch("S18_a_c_alpha_read_at_the_d_hand_is_corrected_to_its_declared_hand",
        scope="state", order=58,
        question="Does a standard residue's C-alpha read the hand opposite "
                 "to the one its monomer library entry declares?",
        cites="hand.ca, validation_flags.chirality, maps_used, "
              "global_fit.recalculated.r_free and the displacement and "
              "link guards a refinement consults")
def _s18(state, ctx):
    """A standard residue whose CA reads the D hand, corrected toward L.

    The measurement is `hand.ca`: the signed chiral volume at CA over the
    atoms the library's chiral row names, against the sign it declares,
    calibrated per code on the library's own ideal coordinates. It
    describes the file in hand on every cycle.

    The report's chirality outlier is the second instrument. Where the
    report describes this model and does not flag a residue the local
    measurement reads as D, the two disagree and the site is UNDECIDED
    rather than corrected: the local measurement decides only where the
    report agrees with it, or where there is no report, or where the
    report's rows on that residue were set aside because it has moved.

    Only standard L codes are read (`geometry.ca_hand.STANDARD_L`), so a
    residue declared D (DSN, DAL ...) is never proposed for correction.
    One result per site.

    A site the correction refuses is not proposed: a residue carrying an
    insertion code, alternate conformations, or a side-chain atom a
    declared bond joins to another residue (`linked_atoms`) is UNDECIDED
    with the reason, because correcting it would act on one conformer or
    move the bonded atom off its partner.

    ON NOTHING. No `hand.ca` node: SILENT. NOT MEASURED: NO VERDICT with
    the reason. Measured with no D site: NO OPERATION, the set is empty,
    with the count of residues that could not be measured at CA.
    """
    bid = "S18_a_c_alpha_read_at_the_d_hand_is_corrected_to_its_declared_hand"
    try:
        node = _at(state, "hand.ca", raw=True)
    except PathAbsent:
        return None
    if not isinstance(node, dict) or "status" not in node:
        return None
    if node.get("status") == NOT_MEASURED_STATUS:
        return _rec(bid, NO_VERDICT,
                    f"the hand at CA was not measured, so no residue is "
                    f"named and none is corrected: {node.get('reason')}",
                    [ev("hand.ca", None, NOT_MEASURED_VERB,
                        NOT_MEASURED_STATUS, "none")])
    rows = [r for r in (node.get("sites") or ())
            if isinstance(r, dict) and r.get("where")]
    if not node.get("value") or not rows:
        _n_not = node.get("n_not_measured") or 0
        return _rec(bid, NO_OPERATION,
                    f"{node.get('n_measured')} standard residue(s) were "
                    f"measured at CA and every one reads the hand its "
                    f"library entry declares"
                    + (f"; {_n_not} could not be measured at CA (an atom "
                       f"the volume needs absent or modelled more than "
                       f"once, or a code the instrument could not "
                       f"calibrate), and nothing is established for those"
                       if _n_not else "")
                    + ". Measured, and the set is empty",
                    [ev("hand.ca.value", 0, "==", 0,
                        "residues reading the opposite hand at CA")])
    what = (f"{len(rows)} standard residue(s) read the hand opposite to the "
            f"declared one at CA")
    guarded = _hand_guards(bid, state, what)
    if guarded is not None:
        return guarded
    chir = None
    try:
        chir = _at(state, "validation_flags.chirality", raw=True)
    except PathAbsent:
        chir = None
    report_ca = None
    if isinstance(chir, dict) and chir.get("status") == MEASURED:
        report_ca = {str(r.get("where")) for r in (chir.get("outliers") or ())
                     if isinstance(r, dict)
                     and str(r.get("atom", "")).strip() == "CA"}
    aside = set((_try(state, "validation_flags.set_aside") or {})
                .get("residues_all") or ())
    out = []
    for r in sorted(rows, key=lambda x: (str(x.get("chain")),
                                         x.get("seqid") or 0)):
        w = str(r["where"])
        fired = [ev("hand.ca.sites", w, HAS_ROW_VERB, w,
                    f"volume {r.get('volume_A3')} A^3 against a declared "
                    f"{r.get('declares')} sign"),
                 ev("hand.ca.value", len(rows), ">", 0,
                    "residues reading the opposite hand at CA")]
        if r.get("icode"):
            out.append(_rec(bid, UNDECIDED,
                            f"{w} {r.get('resname')} reads the opposite "
                            f"hand at CA and carries an insertion code, "
                            f"which the correction does not address by "
                            f"number alone",
                            fired, where=w,
                            extra={"resname": r.get("resname")}))
            continue
        if r.get("altlocs"):
            out.append(_rec(bid, UNDECIDED,
                            f"{w} {r.get('resname')} reads the opposite "
                            f"hand at CA and carries alternate "
                            f"conformations. The correction is made on a "
                            f"residue modelled once, so it is not proposed "
                            f"here",
                            fired, where=w,
                            extra={"resname": r.get("resname")}))
            continue
        if r.get("linked_atoms"):
            out.append(_rec(bid, UNDECIDED,
                            f"{w} {r.get('resname')} reads the opposite "
                            f"hand at CA, and a declared bond joins its "
                            f"side chain ({', '.join(r['linked_atoms'])}) "
                            f"to another residue. The correction moves every "
                            f"side-chain atom and would move the bonded atom "
                            f"off its partner, so it is not proposed: the "
                            f"residue and what it is bonded to are rebuilt "
                            f"together by the depositor",
                            fired, where=w,
                            extra={"resname": r.get("resname"),
                                   "linked_atoms": list(r["linked_atoms"])}))
            continue
        if report_ca is not None and w not in report_ca and w not in aside:
            out.append(_rec(
                bid, UNDECIDED,
                f"{w} {r.get('resname')} reads the opposite hand at CA "
                f"here, and the validation report, which describes this "
                f"model, does not flag its CA. The two instruments "
                f"disagree, so it is not corrected",
                fired + [ev("validation_flags.chirality.outliers", None,
                            NO_ROW_VERB, w, "no chirality outlier there")],
                where=w, extra={"resname": r.get("resname")}))
            continue
        if report_ca is not None and w in report_ca:
            fired.append(ev("validation_flags.chirality.outliers", w,
                            HAS_ROW_VERB, w, "the report's chirality "
                                             "outlier at CA"))
        out.append(_rec(
            bid, RECOMMEND,
            f"{w} {r.get('resname')} reads the D hand at CA (volume "
            f"{r.get('volume_A3')} A^3 where its library entry declares a "
            f"{r.get('declares')} sign)"
            + (", and the report flags the same CA"
               if report_ca is not None and w in report_ca else "")
            + ". HA and the side chain are moved to the L side and the "
              "residue refined; the cycle is kept when the refined model "
              "reads L there and, against its paired twin (the same "
              "refinement without the correction), R-free is not worse "
              "beyond the pair's interval, clashscore is not higher by "
              "more than 1.0 and the clash contacts at the moved atoms "
              "number at most 2 more, the twin meeting the R-free and "
              "clashscore bars against the cycle's input. The density is "
              "reported and does not decide",
            fired, where=w,
            operation="protein.fix_ca_hand",
            catalogue_id="protein.fix_ca_hand",
            route=ROUTE_OF_OPERATION.get("protein.fix_ca_hand"),
            extra={"kwargs": {"chain": str(r.get("chain")),
                              "seqid": int(r.get("seqid"))},
                   "resname": r.get("resname")}))
    return out


@branch("S17_a_ligand_centre_at_the_opposite_hand_is_rebuilt",
        scope="state", order=64,
        question="Is a component modelled at the opposite hand to its "
                 "declared definition at a declared centre?",
        cites="hand.ligand, inputs.ligand_identity, maps_used, "
              "global_fit.recalculated.r_free and the displacement and "
              "link guards a refinement consults")
def _s17(state, ctx):
    """A component whose modelled hand differs from its declared
    definition, rebuilt toward that definition.

    The measurement is `hand.ligand`: `ligand.stereo.assess` at every
    component, against the code the model names there. The declared
    component is that code. Where the depositor stated the identity
    (`inputs.ligand_identity`, by code or by a name the run resolved)
    and it is a different code, the rebuild is not proposed: the code is
    settled first. Where the depositor stated nothing and the modelled
    stereoisomer is itself a component of the dictionary, the model may
    be right and the code wrong, which is the depositor's to say. A
    centre that is planar in the model carries no hand and is a question
    for refinement. A component the rebuild refuses is not proposed: one
    carrying alternate conformations, or one whose inverted centre is
    itself the covalently linked atom, is UNDECIDED with the reason.

    One result per component.

    ON A COMPONENT WHOSE HAND COULD NOT BE READ (`assessed` false, an
    atom absent or the code not in the dictionary here) and whose
    definition declares a centre or is not available: NO VERDICT at that
    site, with the reason. Not read is not a negative. A component whose
    definition declares no centre has no hand to read and is not listed.

    ON NOTHING. No `hand.ligand` node: SILENT. NOT MEASURED: NO VERDICT
    with the reason. Measured with no inverted centre: NO OPERATION,
    saying how many of the components read were assessed.
    """
    bid = "S17_a_ligand_centre_at_the_opposite_hand_is_rebuilt"
    try:
        node = _at(state, "hand.ligand", raw=True)
    except PathAbsent:
        return None
    if not isinstance(node, dict) or "status" not in node:
        return None
    if node.get("status") == NOT_MEASURED_STATUS:
        return _rec(bid, NO_VERDICT,
                    f"the hand of the components was not measured, so none "
                    f"is rebuilt: {node.get('reason')}",
                    [ev("hand.ligand", None, NOT_MEASURED_VERB,
                        NOT_MEASURED_STATUS, "none")])
    sites = [r for r in (node.get("sites") or ())
             if isinstance(r, dict) and r.get("where")]
    rows = [r for r in sites if r.get("differ_at")]
    # A component whose hand could not be read is NO VERDICT at its own
    # site, so a could-not-read never reads as a measured negative.
    gaps = [r for r in sites if r.get("assessed") is False
            and r.get("declares_centres") != 0]
    gap_recs = [_rec(bid, NO_VERDICT,
                     f"{r['where']} {r.get('code')}: the hand at its "
                     f"declared centres could not be read, so whether any "
                     f"is inverted is not known: {r.get('why')}",
                     [ev("hand.ligand.sites", str(r["where"]), HAS_ROW_VERB,
                         str(r["where"]),
                         f"{r.get('code')} not assessed")],
                     where=str(r["where"]), extra={"comp": r.get("code")})
                for r in sorted(gaps, key=lambda x: str(x.get("where")))]
    n_assessed = sum(1 for r in sites if r.get("assessed") is not False)
    n_no_centre = sum(1 for r in sites if r.get("assessed") is False
                      and r.get("declares_centres") == 0)
    if not node.get("value") or not rows:
        none = _rec(bid, NO_OPERATION,
                    f"{n_assessed} of {node.get('n_read')} component(s) "
                    f"read were assessed and none is modelled at the "
                    f"opposite hand to its declared definition at a "
                    f"declared centre"
                    + (f"; {len(gaps)} could not be assessed and each is "
                       f"NO VERDICT at its site" if gaps else "")
                    + (f"; {n_no_centre} not assessed declare no centre, so "
                       f"carry no hand to read" if n_no_centre else "")
                    + ". Measured, and the set is empty",
                    [ev("hand.ligand.value", 0, "==", 0,
                        "components with an inverted centre")])
        return [none] + gap_recs if gap_recs else none
    what = (f"{len(rows)} component(s) are modelled at the opposite hand to "
            f"their declared definition")
    guarded = _hand_guards(bid, state, what)
    if guarded is not None:
        return [guarded] + gap_recs if gap_recs else guarded
    named = (((state or {}).get("inputs") or {}).get("ligand_identity")
             or {})
    out = []
    for r in sorted(rows, key=lambda x: str(x.get("where"))):
        w, code = str(r["where"]), str(r.get("code") or "")
        centres = ", ".join(r.get("differ_at") or [])
        fired = [ev("hand.ligand.sites", w, HAS_ROW_VERB, w,
                    f"{code} inverted at {centres}"),
                 ev("hand.ligand.value", len(rows), ">", 0,
                    "components with an inverted centre")]
        extra = {"comp": code}
        stated = named.get(w)
        if r.get("planar_in_model"):
            out.append(_rec(bid, NO_OPERATION,
                            f"{w} {code} is inverted at {centres} and "
                            f"planar at "
                            f"{', '.join(r['planar_in_model'])}, which "
                            f"carries no hand and is a question for "
                            f"refinement and its restraints",
                            fired, where=w, extra=extra))
            continue
        if stated and str(stated).strip().upper() != code.upper():
            out.append(_rec(bid, DEPOSITOR_DECISION,
                            f"{w} carries {code}, inverted at {centres}, "
                            f"and the depositor stated it is {stated}. The "
                            f"code is settled before any centre is rebuilt",
                            fired + [ev(f"inputs.ligand_identity.{w}",
                                        stated, "==", stated,
                                        "the identity the depositor "
                                        "stated")],
                            where=w, extra=extra))
            continue
        exact = list(r.get("modelled_stereoisomer_in_the_dictionary") or [])
        if exact and not stated:
            out.append(_rec(bid, DEPOSITOR_DECISION,
                            f"{w} {code} is inverted at {centres}, and the "
                            f"modelled stereoisomer is "
                            f"{', '.join(exact)} in the dictionary. Either "
                            f"the code or the model is wrong, and nothing "
                            f"here says which: the depositor states the "
                            f"compound, by code or by name",
                            fired, where=w, extra=extra))
            continue
        if r.get("altlocs"):
            out.append(_rec(bid, UNDECIDED,
                            f"{w} {code} is inverted at {centres} and "
                            f"carries alternate conformations. The rebuild "
                            f"is made on a component modelled once, so it "
                            f"is not proposed here",
                            fired, where=w, extra=extra))
            continue
        _linked_centre = sorted(set(r.get("differ_at") or ())
                                & set(r.get("linked_atoms") or ()))
        if _linked_centre:
            out.append(_rec(bid, UNDECIDED,
                            f"{w} {code} is inverted at {centres}, and "
                            f"{', '.join(_linked_centre)} is itself the "
                            f"covalently linked atom. Inverting it would "
                            f"move the link, so the rebuild is not proposed: "
                            f"the link and the centre are rebuilt together "
                            f"by the depositor",
                            fired, where=w, extra=extra))
            continue
        if stated:
            fired.append(ev(f"inputs.ligand_identity.{w}", stated, "==",
                            stated, "the identity the depositor stated"))
        out.append(_rec(
            bid, RECOMMEND,
            f"{w} {code} is modelled at the opposite hand to its "
            f"definition at {centres}"
            + (", and the depositor stated the compound is "
               f"{stated}" if stated else
               ", and no other component of the dictionary is the "
               "modelled stereoisomer")
            + ". It is rebuilt from the definition, holding every atom the "
              "inversion does not move, and refined; the cycle is kept "
              "when the refined model agrees with the definition at every "
              "declared centre and, against its paired twin (the same "
              "refinement without the rebuild), R-free is not worse "
              "beyond the pair's interval, clashscore is not higher by "
              "more than 1.0 and the clash contacts at the moved atoms "
              "number at most 2 more, the twin meeting the R-free and "
              "clashscore bars against the cycle's input. The density is "
              "reported and does not decide",
            fired, where=w,
            operation="ligand.rebuild_hand",
            catalogue_id="ligand.rebuild_hand",
            route=ROUTE_OF_OPERATION.get("ligand.rebuild_hand"),
            extra={"kwargs": {"chain": w.split("/")[0],
                              "seqid": int(w.split("/")[1])},
                   **extra}))
    return out + gap_recs


@branch("S10_the_refinement_cannot_reproduce_this_b_treatment",
        scope="state", order=75,
        question="Can a refinement here reproduce the model's own "
                 "displacement treatment?",
        cites="what_is_modelled.b_factor_model and "
              "what_is_modelled.tls_records, both already in the state "
              "record")
def _s10(state, ctx):
    """Reports a B treatment the refinement arm cannot reproduce.

    The branch suppresses nothing: it adds a statement to the record.
    The branches that would recommend a refinement (`S12`, `S07`, `S13`
    and `S09`) each consult `_b_treatment_blocks_a_refinement` and
    decline on such a model, and this statement gives the reason once,
    at state level.

    `refine.refmac`'s keywords refine one isotropic B per atom. On a
    model carrying anisotropic parameters or TLS groups that discards
    the deposited treatment: on one package, R-work rose `0.0203` and
    R-free `0.0277`, and a control with the report's restraints added
    rose by `0.0191` and `0.0269`, so neither the restraints nor a
    preceding geometry correction caused the rise.

    Supplying the TLS groups is not offered as a remedy. `diagnose.tls`
    returns UNDECIDED on whether such a file's parameters are residual
    or total, so supplying the groups could double-count.

    Silent on an isotropic model with no TLS groups.
    """
    bm, tls = _displacement_model(state)
    if bm.get("status") != "MEASURED":
        return None
    kind = bm.get("value")
    n_aniso = bm.get("n_atoms_anisotropic") or 0
    n_atoms = bm.get("n_atoms") or 0
    n_tls = tls.get("value") if tls.get("status") == "MEASURED" else None

    if kind == "isotropic" and not n_tls:
        return None            # the keywords describe this model
    if (bm.get("tls_restart") or {}).get("restartable") is True:
        return None            # the restart reproduces this treatment

    bits = []
    if n_tls:
        bits.append(f"{n_tls} TLS group(s)")
    if n_aniso:
        bits.append(f"anisotropic parameters for {n_aniso} of "
                    f"{n_atoms} atom(s)")
    if not bits:
        return None

    return _rec("S10_the_refinement_cannot_reproduce_this_b_treatment",
                NO_VERDICT,
                f"this model carries {' and '.join(bits)}, and the "
                f"refinement arm's keywords refine one isotropic B per "
                f"atom, so a refinement here would DISCARD the "
                f"deposited displacement treatment: it raised R-free by "
                f"0.0277 on a measured package while reporting nothing "
                f"wrong. Supplying the TLS groups is not a safe "
                f"substitute, because whether such a file's parameters "
                f"are residual or total is undecided from the file and "
                f"adding them could double-count. Any refinement route "
                f"recommended here will refuse for this reason, and "
                f"that refusal is correct",
                [ev("what_is_modelled.b_factor_model", kind, "!=",
                    "isotropic",
                    f"{n_aniso} of {n_atoms} atom(s) anisotropic"),
                 ev("what_is_modelled.tls_records",
                    n_tls if n_tls is not None else 0,
                    ">=", 0, "TLS group definitions in the file")])


@branch("R01_residue_identity_is_not_settled", scope="row", order=100,
        question="Is this residue's identity settled?",
        cites="sequence.settled_to_seqid against the row's own seqid")
def _r01(row, state, ctx):
    settled = _try(state, "sequence.settled_to_seqid")
    if settled is None or row.get("seqid") is None:
        return None
    if int(row["seqid"]) <= int(settled):
        return None
    because = _try(state, "sequence.because") or (
        "the record states the sequence is settled only to this residue "
        "number")
    return _rec("R01_residue_identity_is_not_settled", NOT_APPLICABLE,
                f"residue {row['where']} is numbered above "
                f"{int(settled)}, the highest number whose identity this "
                f"record calls settled. {because}. A side chain modelled "
                f"as the wrong residue type produces exactly the "
                f"real-space signature a refit would be aimed at, so no "
                f"residue-level recommendation is made here until the "
                f"identity is settled",
                [ev("sequence.settled_to_seqid", int(settled), "seqid >",
                    int(settled), "none")],
                where=row["where"])


@branch("R02_segment_is_mobile", scope="row", order=110,
        question="Does this flag sit in a segment that is mobile rather "
                 "than misplaced?",
        cites="the segment signature: median B against the model median, "
        "and difference-density excursion against an ordered copy")
def _r02(row, state, ctx):
    seg = ctx["segment_of"].get(row["where"])
    if seg is None or seg["verdict"] != "MOBILE":
        return None
    return _rec("R02_segment_is_mobile", NO_OPERATION,
                f"{row['where']} lies in {seg['segment']}, whose median B "
                f"is {seg['b_multiple']:.2f} times the model median and "
                f"whose difference-density excursions are "
                f"{seg['excursion_ratio']:.2f} times the ordered copy's "
                f"at {seg['sd_ratio']:.2f} times its local noise. HIGH B "
                f"AND NO UNMODELLED SIGNAL BEYOND THE ORDERED COPY'S is "
                f"mobile, not misplaced: a misplaced chain leaves MORE "
                f"difference density, not less. This flag is a correct "
                f"description of genuine disorder, and an operation that "
                f"drove it down would model order that was not observed, "
                f"which is the one outcome a deposition check exists to "
                f"prevent",
                seg["fired_on"], where=row["where"],
                extra={"segment": seg["segment"]})


@branch("R03_segment_is_misplaced", scope="row", order=120,
        question="Does this flag sit in a segment that is misplaced "
                 "rather than mobile?",
        cites="the same segment signature, and this package carrying no "
        "controlled rebuild route")
def _r03(row, state, ctx):
    seg = ctx["segment_of"].get(row["where"])
    if seg is None or seg["verdict"] != "MISPLACED":
        return None
    return _rec("R03_segment_is_misplaced", NOT_APPLICABLE,
                f"{row['where']} lies in {seg['segment']}, whose median B "
                f"is {seg['b_multiple']:.2f} times the model median and "
                f"whose difference-density excursions are "
                f"{seg['excursion_ratio']:.2f} times the ordered copy's. "
                f"Ordinary B factors with unmodelled signal present is a "
                f"chain that is there and is built wrong, and the "
                f"operation that answers it is a REBUILD. This package "
                f"has none: its all-atom real-space route has accepted "
                f"zero operations on any structure and has no control, "
                f"so recommending it here would be recommending an "
                f"untested route at the one place the evidence is "
                f"clearest",
                seg["fired_on"], where=row["where"],
                extra={"segment": seg["segment"]})


@branch("R04_segment_signatures_do_not_separate", scope="row", order=130,
        question="Do the two segment signatures disagree, or is the "
                 "comparison invalid?",
        cites="the segment signature where its two tests do not separate")
def _r04(row, state, ctx):
    seg = ctx["segment_of"].get(row["where"])
    if seg is None or seg["verdict"] in ("MOBILE", "MISPLACED"):
        return None
    return _rec("R04_segment_signatures_do_not_separate", UNDECIDED,
                f"{row['where']} lies in {seg['segment']}, which these "
                f"two tests return {seg['verdict']} on: {seg['why']}. "
                f"Until it is separated, a fitting operation here cannot "
                f"be told from a cosmetic one",
                seg["fired_on"], where=row["where"],
                extra={"segment": seg["segment"]})


@branch("R05_real_space_gap_cannot_be_computed", scope="row", order=155,
        question="Can the gap from this residue to the outlier bar be "
                 "computed at all?",
        cites="rsr_per_rsrz.by_type, without which the gap to the bar is "
        "not computable")
def _r05(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    if row.get("rsrz") is None:
        return _rec("R05_real_space_gap_cannot_be_computed", NO_VERDICT,
                    f"this record names {row['where']} as a real-space "
                    f"outlier and carries no RSRZ VALUE for it, so the "
                    f"gap to the bar cannot be computed and no statement "
                    f"about whether a refit could reach it is made. The "
                    f"value is one field away: the report reader already "
                    f"returns it",
                    [ev("validation_flags.rsrz.outliers", row["where"],
                        NO_ROW_VERB, row["where"], "none")],
                    where=row["where"])
    if ctx["rsr_per_rsrz"].get(row.get("comp")) is None:
        return _rec("R05_real_space_gap_cannot_be_computed", NO_VERDICT,
                    f"{row['where']} is at RSRZ {row['rsrz']} and this "
                    f"record carries no RSR-per-RSRZ calibration for "
                    f"{row.get('comp')!r}. RSRZ is normalised per residue "
                    f"type and per resolution bin, so without that "
                    f"constant a gap in RSRZ cannot be turned into the "
                    f"gap in RSR a refit is measured in",
                    [ev(f"rsr_per_rsrz.by_type."
                        f"{row.get('comp') or '<unnamed>'}", None,
                        ABSENT_VERB, None, "none")],
                    where=row["where"])
    return None


@branch("R06_gap_is_beyond_what_a_refit_reaches", scope="row", order=160,
        question="Is this residue further from the bar than a refit has "
                 "been measured to reach?",
        cites="the row's gap_rsr against the measured reach of a real-space "
        "refit on this instrument")
def _r06(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    g = ctx["gap_of"].get(row["where"])
    if g is None or g["gap_rsr"] <= ctx["refit_reach"]:
        return None
    return _rec("R06_gap_is_beyond_what_a_refit_reaches", NO_OPERATION,
                f"{row['where']} is at RSRZ {row['rsrz']}, which is "
                f"{g['gap_rsrz']:.3f} above the bar of "
                f"{bar('RSRZ_OUTLIER')} and so needs an RSR drop of "
                f"{g['gap_rsr']:.4f}. The measured reach of a real-space "
                f"refit on this instrument is {ctx['refit_reach']:.4f}, "
                f"which is {100 * ctx['refit_reach'] / g['gap_rsr']:.0f} "
                f"per cent of what is required. A refit here would "
                f"improve the fit and clear nothing, which is what the "
                f"refits the route table records did: most improved, none "
                f"cleared, and the report counted new clashing pairs and "
                f"new rotamer outliers in the residues they moved",
                g["fired_on"], where=row["where"])


@branch("R07_gap_is_within_what_a_refit_reaches", scope="row", order=170,
        question="Is this residue close enough to the bar that a refit "
                 "could clear it?",
        cites="the same gap_rsr against the same measured reach, and "
              "the branch recorded in sidechain_evidence for the row "
              "where it names a side chain with no torsion")
def _r07(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    g = ctx["gap_of"].get(row["where"])
    if g is None or g["gap_rsr"] > ctx["refit_reach"]:
        return None
    # A torsion refit has nothing to turn on a side chain with no
    # torsion, so such a residue is ruled out here with the reason.
    _s = ctx["sidechain_of"].get(row["where"]) or {}
    if _s.get("branch") in NO_TORSION_BRANCHES:
        return _rec(
            "R07_gap_is_within_what_a_refit_reaches", NOT_APPLICABLE,
            f"{row['where']} is at RSRZ {row['rsrz']}, within a "
            f"refit's measured reach of the bar, and its side chain "
            f"has no torsion to search: the per-atom evidence reads "
            f"{_s.get('branch')!r}. No torsion refit is recommended. "
            f"The flag stands and is a statement about the main chain "
            f"or the map",
            [ev(f"sidechain_evidence.{row['where']}."
                f"recommendation.branch", _s.get("branch"), "==",
                _s.get("branch"), "none")],
            where=row["where"])
    # The target set is named by this branch, because `apply_fits` reads
    # `targets=None` as every residue carrying a torsion, and a
    # recommendation justified by one residue has to act on that residue
    # alone. Where the identity cannot be established, or the residue
    # carries an insertion code, which `apply_fits` cannot address, the
    # arguments are not built, and the reason travels in
    # `arguments_not_built_because`.
    ident = _where_parts(row["where"])
    if not ident["ok"]:
        args, not_built = {}, ident["why"]
    elif ident["icode"]:
        args, not_built = {}, (
            f"the residue carries insertion code {ident['icode']!r} and "
            f"this operation addresses a residue as (chain, number), so "
            f"a target naming it would name its neighbour as well")
    else:
        args, not_built = {
            "targets": [[ident["chain"], ident["seqid"]]]}, None
    return _rec("R07_gap_is_within_what_a_refit_reaches", RECOMMEND,
                f"{row['where']} is at RSRZ {row['rsrz']}, "
                f"{g['gap_rsrz']:.3f} above the bar of "
                f"{bar('RSRZ_OUTLIER')}, needing an RSR drop of "
                f"{g['gap_rsr']:.4f} against a measured refit reach of "
                f"{ctx['refit_reach']:.4f}. The gap is within reach, so a "
                f"refit here is the one real-space case where clearing "
                f"the flag is arithmetically possible. The reach is a "
                f"median over the refitted residues of ONE structure and "
                f"is not a property of refitting",
                g["fired_on"], where=row["where"],
                operation="real_space.apply_fits",
                catalogue_id="real_space.torsion_refit",
                route="real_space_refit",
                rank_within_route=(ctx["refit_reach"] - g["gap_rsr"])
                / ctx["refit_reach"],
                extra={"kwargs": args,
                       "arguments_not_built_because": not_built})


@branch("R08_truncation_is_not_available_on_this_residue", scope="row",
        order=140,
        question="Can this side chain be truncated at all?",
        cites="the restraint library's own bond list for the component, not "
        "its name")
def _r08(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    s = ctx["sidechain_of"].get(row["where"])
    if s is None or not s["ring"]:
        return None
    return _rec("R08_truncation_is_not_available_on_this_residue",
                NOT_APPLICABLE,
                f"the side chain at {row['where']} is a ring closing back "
                f"on the main-chain nitrogen, derived from the restraint "
                f"library's own bond list for this component and not from "
                f"its name. There is no last ordered atom in a ring: "
                f"removing any of its atoms leaves the rest bonded to the "
                f"backbone at one end and to nothing at the other. The "
                f"refusal is a property of the bond graph and NO DENSITY "
                f"CHECK WOULD CATCH IT. What remains is zero occupancy or "
                f"full length at a high B factor, both the depositor's",
                [ev(f"sidechain_evidence.{row['where']}.ring.ring", True,
                    "==", True, "none")],
                where=row["where"])


@branch("R09_profile_does_not_decay_outward", scope="row", order=145,
        question="Does support decay along this side chain, so that a "
                 "truncation point exists?",
        cites="the monotonic flag in sidechain_evidence for the row")
def _r09(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    s = ctx["sidechain_of"].get(row["where"])
    if s is None or s["monotonic"] is not False:
        return None
    return _rec("R09_profile_does_not_decay_outward", UNDECIDED,
                f"support along the side chain at {row['where']} does not "
                f"decay outward. {s['recommendation_because']} 'Truncate "
                f"to the last ordered atom' has no answer on a profile "
                f"that rises, whatever the weakest atom reads: a minimum "
                f"is a summary over a set and the question is about "
                f"ORDER. This tree reads the profile and never "
                f"`sidechain_min_sigma`",
                [ev(f"sidechain_evidence.{row['where']}."
                    f"monotonic.monotonic_outward", False, "==", False,
                    "none")],
                where=row["where"])


@branch("R10_truncation_is_a_depositor_decision", scope="row", order=150,
        question="Does the evidence support a truncation, and whose call "
                 "is it?",
        cites="the action recorded in sidechain_evidence for the row")
def _r10(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    s = ctx["sidechain_of"].get(row["where"])
    if s is None or s["action"] != "truncation_candidate":
        return None
    return _rec("R10_truncation_is_a_depositor_decision",
                DEPOSITOR_DECISION,
                f"the per-atom profile at {row['where']} decays outward "
                f"and the outer atom(s) sit below the weak bar. "
                f"{s['recommendation_because']} DELETING ATOMS IS A "
                f"SCIENTIFIC CLAIM THAT THEY WERE NOT OBSERVED. It is not "
                f"reversed by the next refinement and it competes with "
                f"zero occupancy and with full length at a high B factor, "
                f"which different depositors choose differently. The "
                f"evidence is presented and the tree does not act",
                [ev(f"sidechain_evidence.{row['where']}."
                    f"recommendation.action", s["action"], "==",
                    "truncation_candidate", "none"),
                 ev(f"sidechain_evidence.{row['where']}."
                    f"monotonic.monotonic_outward", s["monotonic"], "==",
                    True, "none")],
                where=row["where"],
                operation="sidechain.truncate",
                route="sidechain_truncation",
                extra={"keep_through": s["keep_through"],
                       "remove_would_be": s["remove_would_be"]})


@branch("R11_side_chain_evidence_was_not_supplied", scope="row", order=165,
        question="Is there a per-atom profile for this side chain?",
        cites="sidechain_evidence for the row, absent")
def _r11(row, state, ctx):
    if row["kind"] != "rsrz":
        return None
    if row["where"] in ctx["sidechain_of"]:
        return None
    return _rec("R11_side_chain_evidence_was_not_supplied", NO_VERDICT,
                f"no per-atom density profile was supplied for "
                f"{row['where']}, so nothing about where support stops "
                f"along its side chain was measured. The question is not "
                f"answered either way, and a minimum over the side chain "
                f"would not answer it",
                [ev(f"sidechain_evidence.{row['where']}", None,
                    ABSENT_VERB, None, "none")],
                where=row["where"])


# No branch recommends `sidechain.residue_evidence` for a row that `R11`
# reports as lacking a per-atom profile. The operation takes `st`, a
# parsed structure, and the loop drives a file into a directory, so the
# driver cannot supply it. It also measures and writes no model, so the
# next cycle, which rebuilds its state from the coordinates, would not
# hold the measurement. The branches read the profile from
# `sidechain_evidence` in the state record, an EXTENSION field that
# fills `ctx["sidechain_of"]`. `depverdict.orchestrate.state` does not
# write that field, so on a record it builds no row carries a profile
# unless the caller supplies one.


#: The main-chain atom names. A covalent outlier whose atoms are all in
#: this set is a backbone outlier, and `tau` (N-CA-C) is one by
#: definition.
#:
#: Backbone geometry is corrected by a refinement under the report's
#: own targets, not by a local rotation. `R15`'s operation rotates one
#: component's bond graph onto the library ideal, which moves a single
#: atom, and on a weakly ordered site the density refuses the move: on
#: one entry, `9` of `13` report-flagged corrections were declined with
#: reasons of the form "CZ has fallen 1.19 sigma". That refusal is
#: correct for a side chain. A main-chain outlier is a statement about
#: the model's chemistry that holds whatever the local density is, and
#: a refinement moves many atoms cooperatively toward the same
#: geometry, so no single atom is dragged.
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})


def _displacement_model(state) -> tuple:
    """`(b_factor_model, tls_records)` as the state record writes them.

    Both live under `what_is_modelled`, which is where
    `orchestrate.state.what_is_modelled` puts them and where
    `state_brief` attaches that node. This is the one reader of that
    path in this module, so a control can compare it against the
    producer.
    """
    wim = (state or {}).get("what_is_modelled") or {}
    bm = wim.get("b_factor_model") if isinstance(wim, dict) else None
    tls = wim.get("tls_records") if isinstance(wim, dict) else None
    return (bm if isinstance(bm, dict) else {},
            tls if isinstance(tls, dict) else {})


def _b_treatment_blocks_a_refinement(state) -> dict | None:
    """Whether a refinement here would discard the model's own
    displacement treatment.

    Returns the reason, or None, so that a caller can both decide and
    explain. `None` means nothing measured stands in the way: the
    refinement arm's keywords describe this model, or its displacement
    treatment was not measured.

    A branch consults this before recommending a refinement. The
    refusal itself is made inside `refine.refmac.run`, so a
    recommendation made regardless produces a cycle whose arms both
    report `ran: False` with the same `RefmacFailed`, once for every
    such row.
    """
    bm, tls = _displacement_model(state)
    if bm.get("status") != "MEASURED":
        return None
    kind = bm.get("value")
    n_aniso = bm.get("n_atoms_anisotropic") or 0
    n_atoms = bm.get("n_atoms") or 0
    n_tls = tls.get("value") if tls.get("status") == "MEASURED" else 0
    if kind == "isotropic" and not n_tls:
        return None
    # A MODEL THE REFINEMENT ARM RESTARTS AS WHAT IT IS blocks nothing.
    # `refine.refmac.run` recovers the residual B and supplies the stated
    # groups where the anisotropic records are TLS plus an isotropic
    # residual, and the state record carries that check's verdict.
    if (bm.get("tls_restart") or {}).get("restartable") is True:
        return None
    bits = []
    if n_tls:
        bits.append(f"{n_tls} TLS group(s)")
    if n_aniso:
        bits.append(f"anisotropic parameters for {n_aniso} of "
                    f"{n_atoms} atom(s)")
    if not bits:
        return None
    return {"n_tls_groups": n_tls, "n_anisotropic_atoms": n_aniso,
            "n_atoms": n_atoms, "what": " and ".join(bits)}


def _a_declared_link_is_not_a_bond(state) -> dict | None:
    """Whether a refinement here would restrain two atoms that are not bonded.

    Returns the reason, or None. A refinement program restrains every
    link the model declares to a bond length. Where a declared link's
    atoms are several Angstrom apart the record names the wrong atom,
    and refining under it drags that atom toward its partner while the
    real bond goes unrestrained. The results of such a refinement
    describe the record and not the structure, so no refinement is
    proposed until the record is corrected.

    `None` where the state carries no measurement of this. That is not
    a statement that the links are sound, and it rules nothing out.
    """
    node = (((state or {}).get("what_is_modelled") or {})
            .get("declared_links_not_bonded"))
    if not isinstance(node, dict) or node.get("status") != MEASURED:
        return None
    n = node.get("value") or 0
    if not n:
        return None
    bad = [r for r in (node.get("rows") or []) if r.get("bonded") is False]
    worst = bad[0] if bad else {}
    far = (f"{worst.get('distance_A')} A apart" if worst.get("distance_A")
           is not None else "one of which is not in the model")
    return {"n": n, "n_links_read": node.get("n_links_read"),
            "what": (f"{n} declared link(s) between atoms that are not "
                     f"bonded, the first being {worst.get('link')}, "
                     f"{far}")}


def _standard_residue_row(row) -> bool:
    """Whether a covalent-geometry row lies at a standard amino acid
    inside a polymer, as the geometry writer classifies it.

    Read from `standard_polymer_residue` on the row, which the state
    record stamps from `depverdict.geometry.fix.standard_polymer_residue`,
    the classification the writer routes on, so the two cannot disagree
    about a residue. At such a residue a bond or angle is corrected by a
    zone refinement whose density is recorded and decides nothing, so no
    branch refuses the correction on a fall in density. A row that does
    not carry the classification is not treated as one: the density
    keeps its say here and the rigid route's wording applies.
    """
    return row.get("standard_polymer_residue") is True


def _is_backbone_row(row) -> bool:
    """Whether a covalent outlier lies in the main chain.

    Decided by atom name, not by residue or by distance. `tau` is the
    N-CA-C angle and is main-chain by construction. Otherwise every atom
    the outlier names must be a main-chain atom, so `CA-CB-CG` is not
    backbone and is left to the local operation, which measures the
    move against the density.
    """
    if row.get("kind") == "tau":
        return True
    if row.get("kind") not in ("angle", "bond"):
        return False
    atoms = row.get("atoms")
    if isinstance(atoms, str):
        atoms = [a for a in atoms.split("-") if a]
    if not atoms:
        return False
    return all(str(a).strip().upper() in BACKBONE_ATOMS for a in atoms)


def _row_list(row) -> str:
    """The list a covalent-geometry row was read from, as a branch cites it.

    A report's row is cited under `validation_flags.<class>`. A row this
    package measured itself carries the path it was read from as
    `read_from` and is cited there, so a justification names the list
    that holds the row.
    """
    return row.get("read_from") or f"validation_flags.{row['kind']}"


def _measured_here(row) -> bool:
    """True for a row this package measured on the model in hand."""
    return bool(row.get("read_from"))


def _words(row) -> dict:
    """What a sentence about a geometry row calls its source and target."""
    if _measured_here(row):
        return {
            "flagger": ("this package's run of the archive's "
                        "standard-geometry instrument on the model in hand"),
            "target": "the archive's target as that run reproduces it",
            "own_target": "the archive's target as that run reproduces it",
            "mean_and_sigma": ("the archive's mean and sigma as that run "
                               "reproduces them"),
            "possessive": "that run's",
            "own_bar": "the archive's bar as that run applies it"}
    return {"flagger": "the report", "target": "the report's target",
            "own_target": "the report's own target",
            "mean_and_sigma": "the report's own mean and sigma",
            "possessive": "the report's", "own_bar": "the report's own bar"}


def _external_target(row) -> tuple:
    """`(target, why_not)` for one flagged row, in the consumer's keys.

    The one builder for every branch that sends a row to the restrained
    refinement. `depverdict.refine.external.restraint_lines` reads
    `chain`, `seqid`, `icode`, `atoms`, `report_mean`, `report_stdev`
    and `spans_a_peptide_bond`, and skips a target missing the two
    report figures, so every branch builds the argument in those keys
    through this function.

    A row the consumer would skip is not built, and the reason is
    returned instead: an angle needs three atoms, the report's own mean
    and sigma, and a residue identity that parses.

    The row's own bar travels with the target, because the report
    scores some rows against a different bar from the one the
    refinement assumes by default.
    """
    if row.get("kind") not in (None, "angle"):
        return None, (
            f"the restrained refinement writes ANGLE restraints, three "
            f"atoms each, and this is a {row.get('kind')} row")
    atoms = [str(a) for a in (row.get("atoms") or [])]
    if len(atoms) != 3:
        return None, (f"an angle restraint needs three atom names and "
                      f"this row carries {len(atoms)}")
    mean, sd = row.get("report_mean"), row.get("report_stdev")
    if mean is None or not sd:
        return None, ("this record holds no report mean and sigma for "
                      "the row, and the route restrains the report's own "
                      "figures and no others")
    ident = _where_parts(row.get("where"))
    if not ident["ok"]:
        return None, ident["why"]
    target = {"chain": ident["chain"], "seqid": ident["seqid"],
              "icode": ident["icode"], "atoms": atoms,
              "report_mean": mean, "report_stdev": sd,
              "spans_a_peptide_bond": bool(row.get("spans_a_peptide_bond"))}
    if row.get("bar") is not None:
        target["bar"] = row.get("bar")
    return target, None


@branch("S09_backbone_geometry_goes_to_a_restrained_refinement",
        scope="row", order=205,
        question="Is this covalent outlier in the main chain?",
        cites="the rule that main-chain geometry is corrected under the "
              "report's target, and the registered rules of "
              "depverdict.refine.external")
def _s09(row, state, ctx):
    """A main-chain covalent outlier goes to a restrained refinement.

    The local density is not consulted. `R15`'s rigid route consults it
    away from a standard amino acid, because a rotation moves one
    fragment and the map is what can say whether the new position is
    supported. A refinement under the report's target moves
    the neighbourhood together, so the question of one atom falling in
    sigma does not arise.

    Nothing is asserted about the outcome. The refinement's own arms
    and the pre-write gate decide whether the result is kept, and they
    judge on quantities the restraint does not optimise.

    `R15` returns nothing for these rows, so the two branches do not
    recommend one row by different instruments.
    """
    if not _is_backbone_row(row):
        return None
    if row.get("spans_a_peptide_bond"):
        return None            # R12 and S07 own that case
    # The route has to be able to run. A refinement is the instrument
    # for this row, and `refine.refmac` refuses a model whose
    # displacement treatment its keywords cannot reproduce, so a
    # recommendation here would produce a cycle that cannot execute.
    # The outlier is reported as blocked, with what would unblock it,
    # because main-chain geometry is in the non-negotiable tier and an
    # omitted row would read as nothing to do.
    _blocked = _b_treatment_blocks_a_refinement(state)
    if _blocked:
        return _rec(
            "S09_backbone_geometry_goes_to_a_restrained_refinement",
            NO_VERDICT,
            f"{row['where']} carries a MAIN-CHAIN {row['kind']} outlier "
            f"and it is NOT corrected here. A main-chain outlier is "
            f"corrected under {_words(row)['own_target']} by a "
            f"refinement, "
            f"and this model carries {_blocked['what']}, which the "
            f"refinement arm's keywords would discard: that raised "
            f"R-free by 0.0277 on a measured package. The outlier "
            f"stands and needs a refinement that reproduces this "
            f"model's displacement treatment, which means the TLS "
            f"groups in REFMAC's own format and a record saying "
            f"whether the deposited parameters are residual or total",
            [ev("what_is_modelled.b_factor_model",
                _displacement_model(state)[0].get("value"),
                "!=", "isotropic",
                f"{_blocked['n_anisotropic_atoms']} of "
                f"{_blocked['n_atoms']} atom(s) anisotropic"),
             ev(f"{_row_list(row)}.outliers", row["where"],
                HAS_ROW_VERB, row["where"], "the flagged row stands")],
            where=row["where"])
    ideal = row.get("report_mean")
    sigma = row.get("report_stdev")
    obs = row.get("observed")
    z = row.get("z")
    # The target is built by `_external_target`, in the keys the
    # refinement reads, and a row it cannot build is reported with the
    # reason. A main-chain bond is such a row: the route writes angle
    # restraints only. It is reported here as a row with no operation,
    # because `R15` and `R22` return nothing for main-chain rows.
    _target, _why_not = _external_target(row)
    if _target is None or obs is None:
        return _rec("S09_backbone_geometry_goes_to_a_restrained_refinement",
                    NO_VERDICT,
                    f"{row['where']} carries a main-chain {row['kind']} "
                    f"outlier and no restraint can be written for it: "
                    + (_why_not or "this record holds no observed value "
                                   "for the row")
                    + ". The outlier stands. A whole-model refinement "
                      "applies the library's own restraints to it, which "
                      "is a different target from the report's",
                    [ev(f"{_row_list(row)}.outliers",
                        row["where"], HAS_ROW_VERB, row["where"],
                        "the flagged row stands")],
                    where=row["where"])
    label = "-".join(str(a) for a in (row.get("atoms") or [])) or row["kind"]
    return _rec("S09_backbone_geometry_goes_to_a_restrained_refinement",
                RECOMMEND,
                f"{row['where']} {label} is a MAIN-CHAIN {row['kind']} "
                f"outlier at {obs} against {_words(row)['target']} {ideal}"
                + (f" sigma {sigma}" if sigma is not None else "")
                + (f", Z {z}" if z is not None else "")
                + f". A main-chain outlier is corrected under "
                  f"{_words(row)['own_target']} by a refinement that moves "
                  f"the "
                  f"neighbourhood together, NOT by a rotation that drags "
                  f"one atom and that the local density would refuse. "
                  f"Whether the result is kept is decided by the "
                  f"refinement's own arms and the pre-write gate",
                [ev(f"{_row_list(row)}.outliers",
                    row["where"], HAS_ROW_VERB, row["where"],
                    f"{label}, observed {obs} against {ideal}")],
                operation="refine.external.solve",
                catalogue_id="refine.external.solve",
                route=ROUTE_OF_OPERATION.get("refine.external.solve"),
                where=row["where"],
                extra={"kwargs": {"targets": [_target]},
                       "main_chain": True,
                       "not_weighed_against_local_density": (
                           "a refinement moves the neighbourhood "
                           "together, so no single atom is dragged")})


@branch("R12_angle_spans_a_peptide_bond", scope="row", order=210,
        question="Does this angle lie in two residues?",
        cites="the row's kind and its spans_a_peptide_bond flag")
def _r12(row, state, ctx):
    if row["kind"] != "angle" or not row.get("spans_a_peptide_bond"):
        return None
    ideal = row.get("library_ideal")
    sigma = row.get("library_sigma")
    zl = row.get("z_library")
    target = (f"The monomer library's LINK defines it: ideal {ideal} "
              f"degrees, sigma {sigma}, this model {row.get('observed')}, "
              f"Z {zl}. " if ideal is not None else
              "This record carries no library target for it. ")
    return _rec("R12_angle_spans_a_peptide_bond", NO_OPERATION,
                f"the angle at {row['where']} spans a peptide bond, so no "
                f"per-monomer restraint set defines it. {target}NO "
                f"OPERATION IN THIS PACKAGE MOVES AN INTER-RESIDUE ANGLE: "
                f"the rotation the angle route performs walks one "
                f"component's bond graph and the fragment to move lies in "
                f"the other residue. The target is reported so that such "
                f"an operation can be designed against a real number, and "
                f"one would have to be built",
                # The second justification row is emitted only where it
                # holds. This branch does not test that bar, so a row
                # flagged below it would otherwise carry a justification
                # reading "2.0 abs >= 5.0", which the verifier evaluates
                # as a false comparison.
                [ev(f"{_row_list(row)}.outliers[{row['index']}]."
                    f"spans_a_peptide_bond", True, "==", True, "none")]
                + ([ev(f"{_row_list(row)}.outliers"
                       f"[{row['index']}].z", row.get("z"), "abs >=",
                       bar("REPORT_OUTLIER_Z"), "REPORT_OUTLIER_Z")]
                   if isinstance(row.get("z"), (int, float))
                   and abs(float(row["z"])) >= bar("REPORT_OUTLIER_Z")
                   else []),
                where=row["where"], operation="link.resolve_flagged_angle",
                route="link_angle")




@branch("R14_the_density_refuses_this_correction", scope="row", order=230,
        question="Does the density support moving these atoms?",
        cites="MAX_FALL_SIGMA, measured at the atoms the correction moves")
def _r14(row, state, ctx):
    d = row.get("density")
    if not isinstance(d, dict):
        return None
    # Standard geometry at a standard amino acid is corrected, not
    # weighed: the density there is reported and is not a condition.
    if _standard_residue_row(row):
        return None
    fall = d.get("worst_fall_sigma")
    if fall is None or float(fall) <= bar("MAX_FALL_SIGMA"):
        return None
    return _rec("R14_the_density_refuses_this_correction", NO_OPERATION,
                f"the correction at {row['where']} would take its worst "
                f"moved atom down by {float(fall):.2f} sigma, past the "
                f"{bar('MAX_FALL_SIGMA')} this package permits "
                f"automatically. The library wants a value the map does "
                f"not support, and the refusal is the route working: a "
                f"correction the density refuses is correctly refused, "
                f"and the refinement that follows a deposition would undo "
                f"it anyway. Five corrections measured through a "
                f"refinement all returned toward the flagged value, by 67 "
                f"to 120 per cent",
                [ev(f"validation_flags.{row['kind']}.outliers"
                    f"[{row['index']}].density.worst_fall_sigma",
                    float(fall), ">", bar("MAX_FALL_SIGMA"),
                    "MAX_FALL_SIGMA")],
                where=row["where"])


@branch("R15_geometry_correction_is_indicated", scope="row", order=240,
        question="Is this a per-monomer restraint outlier this package "
                 "corrects?",
        cites="still_past_the_report_s_bar, ceiling_against_report against "
        "CEILING_CLEARS_Z, and worst_fall_sigma against MAX_FALL_SIGMA "
        "away from a standard amino acid")
def _r15(row, state, ctx):
    if row["kind"] not in ("angle", "bond"):
        return None
    if row.get("spans_a_peptide_bond"):
        return None
    # A main-chain row belongs to `S09`, which routes it to a refinement
    # under the report's own target, and this branch does not also
    # recommend it by a different instrument.
    if _is_backbone_row(row):
        return None
    # A flag the model in hand has already cleared is not work to do.
    # The report describes the model that was uploaded, and a later
    # round may have corrected what it flagged: on one round the report
    # flagged 8 angles and 6 of them were inside its own bar in the
    # model that round started from.
    #
    # `None` is not `False`. An angle nothing could measure in this model
    # is still a candidate, and the row says which state it is in.
    if row.get("still_past_the_report_s_bar") is False:
        return _rec("R15_geometry_correction_is_indicated", NO_OPERATION,
                    f"{_words(row)['flagger']} flags this {row['kind']} "
                    f"and the model in hand is already inside "
                    f"{_words(row)['own_bar']} for "
                    f"it, at Z "
                    f"{row.get('z_now_against_report')} against a bar of "
                    f"{row.get('bar')}, so there is nothing to correct",
                    # The comparison is the one that fired the branch.
                    # This arm fires on `still_past_the_report_s_bar`
                    # being False, which is |Z| below the bar, so the
                    # justification states "abs <=" and the verifier
                    # evaluates it.
                    #
                    # Not strict, because the record carries the rounded
                    # value. The verdict is computed on the raw |Z| and
                    # `z_now_against_report` is stored to two decimals,
                    # so a raw 4.9996 below a bar of 5.0 is recorded as
                    # 5.0 and a strict comparison would be false on it.
                    # Any raw value below the bar rounds to at most the
                    # bar, so this holds for every row reaching this arm
                    # while a row whose |Z| exceeds the bar still fails
                    # it.
                    [ev(f"{_row_list(row)}.outliers"
                        f"[{row['index']}].z_now_against_report",
                        row.get("z_now_against_report"), "abs <=",
                        row.get("bar"), None)],
                    where=row.get("where", ""))
    # The question is whether the correction would clear the flag, not
    # whether the restraint library also calls the angle an outlier. The
    # two references differ mostly in their sigma: over the eleven
    # angles one report flagged on one model, the library's own Z passes
    # 5.0 on one of them, while all eleven were corrected and the
    # archive confirmed they cleared. What predicts the outcome is the
    # report's own Z for an angle sitting exactly on the library's
    # ideal, which is the best case an operation can reach.
    #
    # The bar, its sensitivity and what would refute it are stated on
    # the threshold `CEILING_CLEARS_Z`.
    #
    # The instrument decides whether this operation applies at all. A
    # library correction moves a value toward Engh-Huber's ideal, so it
    # asserts that Engh-Huber is the reference for the row. For a MOGUL
    # row it is not: MOGUL flags against its own distribution of
    # observed small-molecule geometry, at |Z| > 2 rather than > 5, and
    # the two disagree about the same bond. On one released report,
    # `angle` carries 87 rows, 43 standard geometry and 44 MOGUL, and
    # `bond` carries 22, all MOGUL.
    #
    # A row with no instrument recorded is not assumed to be standard
    # geometry: the branch returns nothing unless the row states that a
    # library correction applies.
    _applicable = row.get("library_correction_applicable")
    if _applicable is not True:
        return None
    ceiling = row.get("ceiling_against_report")
    if ceiling is None:
        return None
    if abs(float(ceiling)) > bar("CEILING_CLEARS_Z"):
        return None
    zl = row.get("z_library")
    # Away from a standard amino acid the density is enforced by the
    # writer at call time. Where the state carries a measured fall it is
    # honoured here too; where it does not, this does not stand in for
    # it. At a standard amino acid the writer refines the zone and the
    # density is reported, so a fall decides nothing here either.
    standard = _standard_residue_row(row)
    d = row.get("density")
    fall = None
    if not standard and isinstance(d, dict) \
            and d.get("worst_fall_sigma") is not None:
        fall = float(d["worst_fall_sigma"])
        if fall > bar("MAX_FALL_SIGMA"):
            return None
    why = [ev(f"{_row_list(row)}.outliers"
              f"[{row['index']}].ceiling_against_report", ceiling,
              "abs <=", bar("CEILING_CLEARS_Z"), "CEILING_CLEARS_Z")]
    if fall is not None:
        why.append(ev(f"validation_flags.{row['kind']}.outliers"
                      f"[{row['index']}].density.worst_fall_sigma", fall,
                      "<=", bar("MAX_FALL_SIGMA"), "MAX_FALL_SIGMA"))
    # No map, no recommendation from this branch. The correction is
    # scored on the map when it is called, and the driver refuses it
    # where the run has none, so a recommendation here would put a
    # decision that cannot be executed at the head of the ranking.
    # `R16` reports the missing map and what to supply, so the row is
    # left to it.
    #
    # These are the same two conditions `R16` reads, so the pair cannot
    # disagree about a row: a move already scored on this row is
    # evidence, and so is a map read for the state.
    _row_scored = (isinstance(row.get("density"), dict)
                   and row["density"].get("worst_fall_sigma") is not None)
    if not _row_scored and not _a_map_was_read(state)[0]:
        return None
    return _rec("R15_geometry_correction_is_indicated", RECOMMEND,
                f"{row['where']} {row.get('label') or ''} lies within one "
                f"residue, so a per-monomer restraint set defines it, and "
                f"an angle on the library's ideal would carry Z {ceiling} "
                f"against {_words(row)['mean_and_sigma']}, inside the "
                f"{bar('CEILING_CLEARS_Z')} this package treats as "
                f"clearing the flag"
                + (". The residue is a standard amino acid inside the "
                   "polymer, so the writer refines the residues within "
                   "`fix.ZONE_HALF_WIDTH` of it, stopping short of any "
                   "residue that is not a standard amino acid, against "
                   "the map with the library's geometry weighted over the "
                   "map. The density at every moved atom is recorded and "
                   "is not a condition. On a driver cycle the result is "
                   "applied wherever the refinement ran and the cycle's "
                   "judge keeps it only where the targeted restraint's "
                   "|Z| against the library is lower, no restraint of the "
                   "zone or peptide-link restraint is pushed past "
                   "COLLATERAL_Z, at most 2 contacts at the moved atoms, "
                   "symmetry mates included, are new or deeper by more "
                   "than 0.1 A, and the clashscore and the rotamer "
                   "outliers are no worse. A declared covalent, "
                   "disulfide, metal or unknown-type link at any residue "
                   "of the zone refuses it, whatever the partner, as does "
                   "an engine that cannot run"
                   if standard else
                   f". The density permits the move: the worst moved atom "
                   f"falls {fall:.2f} sigma against the "
                   f"{bar('MAX_FALL_SIGMA')} allowed"
                   if fall is not None else
                   ". The density is not scored on this record and the "
                   "writer enforces it at call time")
                + (f". Against the restraint library this angle is Z {zl}, "
                   f"which is reported and is not what the recommendation "
                   f"turns on" if zl is not None else "")
                + (". The cycle's judge decides whether it is kept: "
                   "MolProbity's clashscore and rotamer outliers, the "
                   "targeted restraint's |Z| and the restraints pushed "
                   "past COLLATERAL_Z, and at most "
                   "`cycle.ZONE_CONTACT_BAR` contacts at the atoms it "
                   "moved, symmetry mates included, new or deeper by more "
                   "than `cycle.ZONE_CONTACT_DEEPEN_A`. The zone "
                   "refinement has not been judged by an "
                   "instrument that had no part in selecting it"
                   if standard else
                   ". This is the only route here whose corrections have "
                   "been judged by an instrument that had no part in "
                   "selecting them, and it cleared 13 of 13 across two "
                   "structures with 0 introduced. It does not survive the "
                   "refinement that follows it, which is a separate "
                   "question a depositor has to answer"),
                why,
                where=row["where"], operation="geometry.apply",
                # One function, several catalogue rows, differing in the
                # sub-operation and therefore in what the cycle asserts.
                # The row's class selects between them here.
                catalogue_id=("geometry.angle" if row["kind"] == "angle"
                              else "geometry.bond"),
                route="covalent_geometry",
                rank_within_route=(bar("CEILING_CLEARS_Z")
                                   - abs(float(ceiling)))
                / bar("LIBRARY_OUTLIER_Z"),
                # The arguments are not built here. `operations` is a
                # list of row edits naming the residue, the atoms and
                # the sub-operation, and `depverdict.geometry.fix.propose`
                # builds it from a report's own rows: it groups by
                # residue, collapses a residue whose internal geometry
                # has gone, and selects `geometry.tau` for an angle on
                # N-CA-C because that row asserts something different.
                # Those rules stay in that one function. The driver
                # builds the argument through it (`DRIVER_CAN_BUILD`),
                # so `decide_next` does not count `operations` as
                # missing.
                extra={"kwargs": {},
                       "arguments_not_built_because": (
                           "`operations` is built by "
                           "depverdict.geometry.fix.propose from the "
                           "report's own outlier rows, which carry the "
                           "residue identity and the altloc this state "
                           "record does not. The sub-operation for a "
                           "given row is that function's selection, so "
                           "the catalogue id named here is the class of "
                           "row and not the final choice: an angle on "
                           "N-CA-C is geometry.tau")})


def _a_map_was_read(state) -> tuple:
    """`(read, status)`: whether this state carries map coefficients.

    The reader used by the geometry branches. A geometry correction
    moves atoms and is scored on the map at call time, so the driver
    refuses one where the run has no map, and a branch asks here before
    it recommends one.

    The node is read in the shape the state record writes it, a
    measured node carrying a path. `status` is returned for the
    justification, so a branch quotes what the record said.
    """
    node = (state or {}).get("maps_used")
    if not isinstance(node, dict):
        return False, None
    return (node.get("status") == MEASURED and bool(node.get("value")),
            node.get("status"))


@branch("R22_a_flagged_bond_with_no_ceiling_is_still_a_bond_to_correct",
        scope="row", order=242,
        question="Is this a report-flagged bond inside one residue for "
                 "which no best-case figure was computed?",
        cites="the row's own Z against outlier_bar_abs_z, and "
              "library_correction_applicable")
def _r22(row, state, ctx):
    """A flagged side-chain bond for which no ceiling was computed.

    `R15` turns on a ceiling: the report's Z for a value on the
    library's ideal, which is the best case a library correction can
    reach. The state record computes that figure for angles and not for
    bonds, so a bond row arrives with none and `R15` returns nothing
    for it. This branch answers for such a row.

    The best case is therefore not known in advance, and the
    recommendation says so. What is known is that the report lists the
    bond past its own bar and that the library defines it. At a standard
    amino acid inside a polymer the writer refines the zone around the
    bond against the map and records the density, and on a driver cycle
    the cycle's judge decides whether it is kept on the targeted bond's
    |Z|, the restraints and peptide links pushed past `COLLATERAL_Z`, the
    contacts at the moved atoms that worsened, the clashscore and the
    rotamer outliers; elsewhere it measures the move against the density
    and against the ring the bond may sit in, and declines with its
    reason where either refuses.
    """
    if row["kind"] != "bond":
        return None
    if row.get("spans_a_peptide_bond") or _is_backbone_row(row):
        return None
    if row.get("library_correction_applicable") is not True:
        return None
    if row.get("ceiling_against_report") is not None:
        return None            # the ceiling rule above has answered
    if row.get("still_past_the_report_s_bar") is False:
        return None
    z = row.get("z")
    limit = row.get("outlier_bar_abs_z") or row.get("bar")
    if z is None or limit is None:
        return None
    if abs(float(z)) < float(limit):
        return None
    _row_scored = (isinstance(row.get("density"), dict)
                   and row["density"].get("worst_fall_sigma") is not None)
    if not _row_scored and not _a_map_was_read(state)[0]:
        return None            # the no-map verdict below answers
    label = "-".join(str(a) for a in (row.get("atoms") or [])) or "bond"
    _w = _words(row)
    return _rec(
        "R22_a_flagged_bond_with_no_ceiling_is_still_a_bond_to_correct",
        RECOMMEND,
        f"{row['where']} {label} is a bond inside one residue that "
        f"{_w['flagger']} lists at Z {z}, past its own bar of {limit}, "
        f"observed {row.get('observed')} against {_w['possessive']} "
        f"{row.get('report_mean')}"
        f". The library defines this bond, so the correction applies. No "
        f"best-case figure was computed for it on this record, so whether "
        f"the library's ideal clears the report's bar is NOT known in "
        f"advance. "
        + ("The residue is a standard amino acid inside the polymer, so "
           "the writer refines the residues within `fix.ZONE_HALF_WIDTH` "
           "of the bond, stopping short of any residue that is not a "
           "standard amino acid, against the map; the density at every "
           "moved atom is recorded and is not a condition, and on a "
           "driver cycle the result is applied wherever the refinement "
           "ran and the cycle's judge keeps it only where the bond's |Z| "
           "against the library is lower, no restraint of the zone or "
           "peptide-link restraint is pushed past COLLATERAL_Z, at most 2 "
           "contacts at the moved atoms, symmetry mates included, are new "
           "or deeper by more than 0.1 A, and the clashscore and the "
           "rotamer outliers are no worse"
           if _standard_residue_row(row) else
           "The writer measures the move against the density and declines "
           "a bond it cannot correct without distorting a ring"),
        [ev(f"{_row_list(row)}.outliers[{row['index']}].z", z,
            "abs >=", limit, f"{_w['own_bar']} for this row")],
        where=row["where"], operation="geometry.apply",
        catalogue_id="geometry.bond", route="covalent_geometry",
        extra={"ceiling_against_report": None,
               "best_case_known_in_advance": False})


@branch("R23_a_planarity_outlier_is_regularised", scope="row", order=243,
        question="Is this a planarity outlier the library defines?",
        cites="the row's kind, component and plane type, its "
              "library_correction_applicable, and the catalogue's records "
              "for geometry.plane and geometry.idealise")
def _r23(row, state, ctx):
    """A planar group out of plane, which is part of standard geometry.

    The branch recommends `geometry.idealise` for a report's planarity
    row, and the driver builds the operation's arguments from the row.

    The operation makes a conformation claim. Regularising a residue
    moves several atoms onto the library's ideal, which asserts where
    they are and is scored on the density by the writer. It has its own
    route, because the operation has not been judged independently and
    is not ranked on another operation's record.

    A report's planarity row names the residue and carries no atoms and
    no value, so the recommendation states that in place of a figure
    for how far out of plane the group is. A row this package measured
    itself (`local_validation.plane`) names the group's atoms and
    carries its RMS deviation, and the recommendation quotes it.
    """
    if row["kind"] != "plane":
        return None
    if row.get("library_correction_applicable") is not True:
        return None
    if row.get("still_past_the_report_s_bar") is False:
        return None
    has_row = [ev(f"{_row_list(row)}.outliers", row["where"],
                  HAS_ROW_VERB, row["where"], "the flagged row")]
    import gemmi as _gemmi
    _name = str(row.get("resname") or "").strip().upper()
    _info = _gemmi.find_tabulated_residue(_name) if _name else None
    if _info is not None and _info.is_amino_acid():
        if str(row.get("plane_type") or "").strip().lower() == "peptide":
            return _rec(
                "R23_a_planarity_outlier_is_regularised", DEPOSITOR_DECISION,
                f"{row['where']} carries a peptide-plane outlier"
                + (f", omega {row.get('omega')}" if row.get("omega")
                   is not None else "")
                + ". The peptide plane spans two residues, so making it "
                  "planar moves the main chain on both sides, which is a "
                  "change of conformation and not a correction of standard "
                  "geometry. It is left for a person to inspect against "
                  "the map",
                has_row, where=row["where"])
        return _rec(
            "R23_a_planarity_outlier_is_regularised", RECOMMEND,
            f"{row['where']} carries a planarity outlier on a protein side "
            f"chain"
            + ((f", RMS {row.get('plane_rmsd')} A measured here against "
                f"a bar of {row.get('bar_A')} A" if _measured_here(row)
                else f", RMS {row.get('plane_rmsd')} A in the report")
               if row.get("plane_rmsd") is not None else "")
            + ". Planarity on the protein is standard geometry and is "
              "corrected: the group's atoms are projected onto their "
              "best-fit plane with the main chain held, and the density "
              "at the site is not a condition. The run record names every "
              "residue corrected this way. This operation has not been "
              "judged independently",
            has_row, where=row["where"], operation="geometry.plane",
            catalogue_id="geometry.plane", route="planarity",
            extra={"kwargs": {"geometry_only": True}})
    _read, _status = _a_map_was_read(state)
    if not _read:
        return _rec(
            "R23_a_planarity_outlier_is_regularised", NO_VERDICT,
            f"{row['where']} carries a planarity outlier and no map was "
            f"read for this state. Regularising the residue moves "
            f"several atoms and is scored on the density when it is "
            f"called, so recommending it from here would be recommending "
            f"a call that is refused. Supply map coefficients, or "
            f"reflections they can be computed from. The outlier stands",
            has_row + [ev("maps_used.status", _status, "is not",
                          "MEASURED", "none")],
            where=row["where"])
    return _rec(
        "R23_a_planarity_outlier_is_regularised", RECOMMEND,
        f"{row['where']} carries a planarity outlier, which is part of "
        f"standard geometry beside bond length, bond angle and "
        f"chirality. The residue's internal geometry is regularised onto "
        f"the library's ideal, which moves several atoms and is a claim "
        f"about where they are: the writer scores it against the density "
        f"and declines where the map does not support the move. "
        + (f"The group's RMS distance from its plane is "
           f"{row.get('plane_rmsd')} A, measured here against a bar of "
           f"{row.get('bar_A')} A. " if _measured_here(row) else
           "The report's row names the residue and states no value, so "
           "how far out of plane the group is was not read here. ")
        + "This operation has not been judged independently",
        has_row,
        where=row["where"], operation="geometry.idealise",
        catalogue_id="geometry.idealise", route="planarity")


@branch("R16_no_density_evidence_for_a_coordinate_edit", scope="row",
        order=250,
        question="Is there density evidence for an edit that would move "
                 "atoms here?",
        cites="depverdict.geometry.evidence's own precondition")
def _r16(row, state, ctx):
    if row["kind"] not in ("angle", "bond"):
        return None
    if row.get("spans_a_peptide_bond"):
        return None
    # This branch can know whether a map was read, not whether a move
    # has been scored. `worst_fall_sigma` is the fall a proposed move
    # costs, so it exists only after an operation has been proposed,
    # and the state brief proposes nothing. The branch therefore
    # returns nothing where a row carries that figure, and otherwise
    # decides on `maps_used`.
    #
    # The density precondition itself is enforced where it can be:
    # `geometry.evidence` refuses, at call time, a coordinate edit that
    # supplies neither evidence nor an explicit opt-out. This branch
    # answers the question a state can answer, which is whether the
    # inputs allow that call to succeed.
    if isinstance(row.get("density"), dict) \
            and row["density"].get("worst_fall_sigma") is not None:
        return None
    maps_used = (state or {}).get("maps_used") or {}
    if _a_map_was_read(state)[0]:
        return None
    return _rec("R16_no_density_evidence_for_a_coordinate_edit", NO_VERDICT,
                f"an operation at {row['where']} would move atoms, and no "
                f"map was read for this state. The writer refuses a "
                f"coordinate edit that supplies neither evidence nor an "
                f"explicit opt-out, so recommending one from here would "
                f"be recommending a call that raises. Supply map "
                f"coefficients, or reflections to compute them from. "
                f"Nothing is established about whether the correction is "
                f"right",
                [ev("maps_used.status", maps_used.get("status"),
                    "is not", "MEASURED", "none")],
                where=row["where"])




@branch("R18_this_class_has_no_operation", scope="row", order=270,
        question="Does any operation in the catalogue address this flag "
                 "class?",
        cites="depverdict.triage.run.ADDRESSABLE")
def _r18(row, state, ctx):
    ops = ctx["operations_for"].get(row["kind"], ())
    if len(ops) != 0:
        return None
    return _rec("R18_this_class_has_no_operation", NOT_APPLICABLE,
                f"{len(ops)} operations in the catalogue address a "
                f"{row['kind']!r} flag, so there is nothing to "
                f"recommend. A class absent from the catalogue is "
                f"reported with its count rather than omitted: a "
                f"denominator that hides what was out of scope overstates "
                f"coverage",
                [ev(row["kind"], list(ops), "n operations ==", 0,
                    "none", source=FROM_CATALOGUE)],
                where=row["where"])


@branch("R19_the_route_needs_more_than_one_copy", scope="row", order=280,
        question="Does the route for this class need a consensus across "
                 "copies, and are there any?",
        cites="model.chains, a consensus needing more than one copy")
def _r19(row, state, ctx):
    if row["kind"] != "rotamer":
        return None
    n = ctx["n_chains"]
    if n is None or n > 1:
        return None
    return _rec("R19_the_route_needs_more_than_one_copy", NOT_APPLICABLE,
                f"the rotamer route proposes a conformation only where a "
                f"strict majority of the copies in the asymmetric unit "
                f"agree on one the evaluator accepts. This model has {n} "
                f"chain, so no majority can exist and every flag returns "
                f"no_accepted_majority. On this project's truncated "
                f"structure that is 7 of 7",
                # The quantity is every chain in the model, not the
                # polymer chains. `ctx['n_chains']` is
                # `len(model.chains)`, and the state record writes that
                # from every chain of the first model, solvent and
                # ligand chains included. Over 200 released entries, 76
                # have exactly one polymer chain and 1 of those carries
                # three chains, where this branch reads 3 and returns
                # nothing. What decides the route is the size of the
                # residue's correspondence group from
                # `rotamer.chain_correspondence`, which this module does
                # not read: 159 of the 200 have no group larger than 2
                # and so cannot reach a strict majority, and this branch
                # answers for 75 of them.
                [ev("n_chains_in_model, every chain including solvent "
                    "and ligand chains (derived)", n, "==", 1, "none",
                    derived_from=["model.chains"])],
                where=row["where"])


@branch("R20_the_route_has_no_independent_measurement", scope="row",
        order=290,
        question="Has the route for this class ever been judged by "
                 "something that did not select it?",
        cites="the route table's applied and cleared counts")
def _r20(row, state, ctx):
    ops = ctx["operations_for"].get(row["kind"], ())
    if not ops:
        return None
    routes = sorted({ctx["route_of_op"].get(o) for o in ops} - {None})
    rates = {r: clearance_rate(ctx["route_table"], r) for r in routes}
    if any(v is not None for v in rates.values()):
        return None
    applied = sum((ctx["route_table"].get(r) or {}).get("applied") or 0
                  for r in routes)
    named = ", ".join(routes) or "none named"
    return _rec("R20_the_route_has_no_independent_measurement", UNDECIDED,
                f"the catalogue offers {len(ops)} operation(s) for a "
                f"{row['kind']!r} flag ({', '.join(sorted(ops))}), and "
                f"the route(s) behind them ({named}) have APPLIED "
                f"{applied} operation(s) in this project's record, so "
                f"nothing about their effect has been judged by an "
                f"instrument with no part in the selection. An unmeasured "
                f"route is not a failed one and it is not a working one: "
                f"it is ranked nowhere, because ranking it against a "
                f"measured route would be inventing the comparison",
                [ev("applied, summed over this class's routes (derived)",
                    applied, "==", 0, "none", source=FROM_ROUTES,
                    derived_from=[f"{r}.applied" for r in routes])],
                where=row["where"])


# `R20` has no override. A route earns its first measurement by being
# run on a case where a branch recommends it and the pre-write gate
# judges the result, as `S08` does for close contacts. A row whose class
# no branch decides is reported by `R21`.


@branch("R21_no_branch_decided_this_row", scope="row", order=1000,
        question="Did anything here decide this row?",
        cites="the catch-all, so a row is never omitted")
def _r21(row, state, ctx):
    return _rec("R21_no_branch_decided_this_row", NO_VERDICT,
                f"no branch in this tree decided {row['where']} "
                f"({row['kind']}). It is reported rather than dropped: a "
                f"row that reaches no branch is a gap in the tree, and a "
                f"count of decided rows that quietly excluded it would "
                f"overstate coverage",
                [ev("validation_flags.<class>", row["kind"],
                    "reached no branch; rows read ==", 1, "none")],
                where=row["where"])


def _plan(action, because, why, *, where=None, extra=None) -> dict:
    """What a shared branch body decided, before a branch id is put on it."""
    return {"action": action, "because": because, "why": why,
            "where": where, "extra": extra}


def _report_angle_plan(state, ctx, *, protein: bool):
    """The report-angle refinement for one subject: a plan, or None.

    Shared by the branch for the protein's angles and the branch for
    everything else, so the two cannot drift apart in what they accept.
    `protein` selects which rows this call answers for.
    """
    rows = _try(state, "validation_flags.angle.outliers", default=None)
    if not rows:
        return None
    usable = [r for r in rows
              if r.get("report_mean") is not None and r.get("report_stdev")]
    if not usable:
        return None
    # Not tied to the ceiling, which bounds a different operation. The
    # ceiling is the report's Z for an angle sitting on the library's
    # ideal, so it is the best case for the route that rotates onto that
    # ideal. This route restrains the report's own mean, whose Z against
    # the report is zero by construction, so the ceiling says nothing
    # about what it can reach. Requiring a small one would admit the
    # rows where the two references already agree, which a refinement
    # clears with no restraint at all, and refuse the rows where they
    # disagree, which is the case this route exists for.
    #
    # What it turns on instead is whether the route can act on the row:
    # the report states a target and a sigma, checked above, and the
    # angle does not span a polymer link.
    #
    # An absent flag is not a false one, and this filter decides whether
    # the route may act on a row at all. `depverdict.orchestrate.state`
    # sets `spans_a_peptide_bond` on every row it writes, so on a record
    # this package produced the reading is complete. A row that does not
    # carry the key was written by something else, and its absence is
    # not read as "lies within one residue": the keyword this route
    # writes names one residue for all three atoms, so a link angle
    # restrained through it would be restrained at the wrong pair, and
    # REFMAC accepts that without a message.
    unstated = [r for r in usable if "spans_a_peptide_bond" not in r]
    link = [r for r in usable if r.get("spans_a_peptide_bond")]
    within = [r for r in usable
              if "spans_a_peptide_bond" in r
              and not r["spans_a_peptide_bond"]]
    # One subject per decision. The report flags angles on the protein
    # and on the ligand alike, and a decision carrying both would have
    # no single site and no component, so it would be ranked and gated
    # as protein work. The rows are split by the component the model
    # holds at each site. The protein's rows go first, and the others
    # are left to `S13`, which waits for the protein.
    _comps = _components_from_model(state)

    def _is_protein(r):
        comp = (r.get("comp") or r.get("resname")
                or _comps.get(str(r.get("where"))) or "")
        return _subject_of({"comp": str(comp)}) == "protein"

    # A row whose subject cannot be established is not the protein's by
    # default. The component at a site comes from the row or from the
    # model. Where the row names none and the model could not be opened,
    # defaulting would class a ligand's angles as protein work and send
    # a refinement of the ligand ahead of the protein. Such rows are
    # reported once and not proposed.
    _unknown = [r for r in within
                if isinstance(_comps, _Unread)
                and not (r.get("comp") or r.get("resname"))]
    if _unknown:
        if not protein:
            return None
        return _plan(
            NO_VERDICT,
            f"{len(_unknown)} report-flagged angle(s) are not proposed: "
            f"whether each sits on the protein or on a ligand could not "
            f"be established, because {_comps.why} and the rows carry no "
            f"component name. They are not assigned to the protein by "
            f"default. Decide from the directory the model is in, or "
            f"from a state record whose model path resolves",
            [ev("angles whose subject could not be established "
                "(derived)", len(_unknown), ">=", 1, None)],
            where=str(_unknown[0].get("where")),
            extra={"n_angles_of_unknown_subject": len(_unknown)})

    _within_every_subject = within
    within = [r for r in within if _is_protein(r) == protein]
    n_other_subject = len(_within_every_subject) - len(within)
    if not within:
        # Nothing here for this subject. Either every row this route
        # could restrain belongs to the other subject, whose own branch
        # answers for it, or no usable row lies within one residue: each
        # spans a polymer link or does not say. The route writes a
        # keyword naming one residue for all three atoms, so it can
        # restrain neither kind. Answered before the count below, which
        # would otherwise report that every one of 0 angles is already
        # inside the bar.
        return None
    # What is still past the bar in the model in hand, which is not what
    # the report flagged. A report describes the model that was
    # uploaded, and a later round may already have corrected some of it.
    #
    # Undecided counts as still to do, because a flag nothing could
    # measure is not a flag that has been cleared, and the row says
    # which it is.
    cleared = [r for r in within
               if r.get("still_past_the_report_s_bar") is False]
    todo = [r for r in within
            if r.get("still_past_the_report_s_bar") is not False]
    undecided = [r for r in todo
                 if r.get("still_past_the_report_s_bar") is None]
    if not todo:
        return _plan(
            NO_OPERATION,
            f"every one of the {len(within)} flagged angle(s) this route "
            f"could restrain is already inside the report's own bar in "
            f"the model in hand, so there is nothing for it to correct. "
            f"The report describes the model that was uploaded and this "
            f"one has moved since",
            [ev("angles still past the report's bar in this model "
                "(derived)", 0, ">=", 1, None)])
    if not within:
        # No usable row is known to lie within one residue: each either
        # spans a polymer link or says nothing about whether it does.
        # The route's keyword names one residue for all three atoms, so
        # it can restrain neither kind.
        return None
    # The targets are built below, in the shape
    # `depverdict.refine.external.restraint_lines` documents: chain,
    # seqid, atoms, report_mean, report_stdev, with the insertion code
    # carried so that function's own skip for one applies. A target
    # built from `where` alone would carry no insertion code, the skip
    # would not fire, and the keyword would restrain whichever residue
    # REFMAC matched by number.
    #
    # A row whose identity does not parse is excluded and counted, never
    # given a guessed one, and the count is stated in the
    # recommendation. An empty target set builds no arguments: `solve`
    # would accept one and refine two arms that differ in nothing, which
    # would void the comparison the route rests on.
    #
    # The route has to be able to run, as for a main-chain row. The
    # refinement arm refuses a model whose displacement treatment its
    # keywords cannot reproduce, so a recommendation on such a model
    # would propose a call that raises. The flagged angles are reported
    # as standing, with the count and what is in the way.
    _link = _a_declared_link_is_not_a_bond(state)
    if _link:
        return _plan(
            NO_VERDICT,
            f"{len(todo)} report-flagged angle(s) on "
            f"{'the protein' if protein else 'a ligand or other non-polymer residue'} "
            f"are still to do and are NOT corrected here. This route is "
            f"a refinement, and this model carries {_link['what']}, "
            f"which a refinement would restrain to a bond length. The "
            f"angles stand until the link record is corrected",
            [ev("what_is_modelled.declared_links_not_bonded", _link["n"],
                ">", 0, "links whose named atoms are not bonded")],
            where=str(todo[0].get("where")),
            extra={"n_angles_standing": len(todo),
                   "subject": "protein" if protein else "not protein"})
    _blocked = _b_treatment_blocks_a_refinement(state)
    if _blocked:
        return _plan(
            NO_VERDICT,
            f"{len(todo)} report-flagged angle(s) on "
            f"{'the protein' if protein else 'a ligand or other non-polymer residue'} "
            f"are still to do and are NOT corrected here. This route is "
            f"a refinement under the report's own targets, and this "
            f"model carries {_blocked['what']}, which the refinement "
            f"arm's keywords would discard. The angles stand and need a "
            f"refinement that reproduces this model's displacement "
            f"treatment",
            [ev("what_is_modelled.b_factor_model",
                _displacement_model(state)[0].get("value"),
                "!=", "isotropic",
                f"{_blocked['n_anisotropic_atoms']} of "
                f"{_blocked['n_atoms']} atom(s) anisotropic"),
             ev("angles carrying the report's own mean and sigma, not "
                "spanning a polymer link, and still past the report's "
                "bar in this model (derived)", len(todo), ">=", 1, None)],
            where=str(todo[0].get("where")),
            extra={"n_angles_standing": len(todo),
                   "subject": "protein" if protein else "not protein"})
    targets, unaddressable, first_where = [], [], None
    for r in todo:
        t, why_not = _external_target(dict(r, kind="angle"))
        if t is None:
            unaddressable.append({"where": str(r.get("where")),
                                  "why": why_not})
            continue
        if first_where is None:
            first_where = str(r.get("where"))
        targets.append(t)
    if targets:
        args, not_built = {"targets": targets}, None
    else:
        args, not_built = {}, (
            f"none of the {len(todo)} row(s) this route would restrain "
            f"carries a residue identity that parses, so no target "
            f"could be built. An empty target set would refine a "
            f"restrained arm carrying no restraint")
    return _plan(
                RECOMMEND,
                # The measured count leads. `todo` is
                # `still_past_the_report_s_bar is not False`, which keeps
                # the undecided rows in on purpose, so the rows nothing
                # could measure are counted separately below and are not
                # stated as past the bar. Over 200 released entries this
                # route builds 4218 targets, of which 8, in 1 entry, were
                # not measurable. From a report with no coordinate file
                # every row is in that state.
                f"{len(todo) - len(undecided)} angle(s) measured in the "
                f"model in hand are still past the report's own bar and "
                f"carry its own target and sigma, so "
                f"a refinement can be restrained to the archive's own "
                f"figures rather than to the library's. "
                f"This moves many atoms cooperatively toward the target "
                f"instead of dragging one, which is the operation that "
                f"applies where the per-operation route is refused by "
                f"the density. It runs a control arm with no external "
                f"restraint and ships the simpler arm if that one also "
                f"works, so the correction is not credited to a "
                f"mechanism it did not need"
                + (f". {len(cleared)} further flagged angle(s) are "
                   f"already inside that bar in this model and are not "
                   f"proposed" if cleared else "")
                + (f". {len(undecided)} could not be measured in this "
                   f"model and are proposed anyway, because a flag "
                   f"nothing measured is not a flag that cleared"
                   if undecided else "")
                + (f". {len(link)} further flagged angle(s) span a "
                   f"polymer link and this route cannot restrain one "
                   f"either: its keyword names one residue for all three "
                   f"atoms" if link else "")
                + (f". {len(unstated)} further flagged angle(s) carry no "
                   f"statement of whether they span a polymer link, so "
                   f"whether this route may act on them was never "
                   f"established and they are NOT proposed"
                   if unstated else ""),
                # A derived count, named as one. The path
                # `validation_flags.angle.outliers` holds the rows
                # themselves, so citing it for a count would compare a
                # number against a list and the justification would not
                # resolve.
                [ev("angles carrying the report's own mean and sigma, "
                    "not spanning a polymer link, and still past the "
                    "report's bar in this model (derived)",
                    len(todo), ">=", 1, None)],
                where=first_where,
                extra={"kwargs": args,
                       "arguments_not_built_because": not_built,
                       "n_targets_built": len(targets),
                       "subject": "protein" if protein else "not protein",
                       "flagged_angles_left_to_the_other_subject":
                           n_other_subject,
                       "link_status_not_stated": len(unstated),
                       "rows_with_no_parsable_residue": unaddressable,
                       "already_inside_the_bar": len(cleared),
                       "not_measurable_in_this_model": len(undecided)})


@branch("S07_correct_the_angles_under_the_report_s_own_targets",
        scope="state", order=60,
        question="Are there report-flagged angles a refinement under the "
                 "report's own targets would address?",
        cites="the registered rules of depverdict.refine.external")
def _s07(state, ctx):
    """The route for angles a per-operation rotation cannot move.

    `R15` recommends rotating one component's bond graph onto the
    library's ideal, which moves a single atom and is refused by the
    density on a model whose atoms cannot move individually. It applies
    where the density permits and declines where it does not.

    This branch recommends the other operation. A refinement under the
    report's own target and sigma moves many atoms cooperatively toward
    the same angle, so no single atom is dragged.

    It is recommended alongside `R15` and not instead of it, because
    which to run is a depositor's choice between a local edit whose
    every move is measured against the density and a refinement that
    moves the whole neighbourhood. Both are listed with what each
    costs.

    It needs the report's own figures. An angle whose row states no
    mean and sigma cannot be restrained by this route, because the
    number it restrains is the archive's. Such rows are excluded and
    are not given a library value, which would be a different claim.
    An angle that spans a polymer link is excluded and counted, because
    the route's keyword names one residue for all three atoms.
    """
    plan = _report_angle_plan(state, ctx, protein=True)
    if plan is None:
        return None
    if plan["action"] != RECOMMEND:
        return _rec("S07_correct_the_angles_under_the_report_s_own_targets",
                    plan["action"], plan["because"], plan["why"],
                    where=plan["where"] or "", extra=plan["extra"])
    return _rec("S07_correct_the_angles_under_the_report_s_own_targets",
                RECOMMEND, plan["because"], plan["why"],
                operation="refine.external.solve",
                catalogue_id="refine.external.solve",
                route="covalent_geometry_by_refinement",
                where=plan["where"] or "", extra=plan["extra"])


@branch("S13_flagged_angles_off_the_protein_wait_for_the_protein",
        scope="state", order=61,
        question="Are there report-flagged angles on a ligand or other "
                 "non-polymer residue that a refinement under the "
                 "report's own targets would address?",
        cites="the registered rules of depverdict.refine.external and the "
              "phase order of depverdict.orchestrate.phases")
def _s13(state, ctx):
    """The same route for the rows that are not the protein's.

    A separate decision, so that it can wait. It names a site on the
    ligand, so the ranking places it in the ligand's tier and the phase
    gate holds it until the protein's phases are finished. A single
    decision carrying both subjects' rows could not be held back.

    The rows, the filters and the target builder are the protein
    branch's own, through one shared body.
    """
    plan = _report_angle_plan(state, ctx, protein=False)
    if plan is None:
        return None
    if plan["action"] != RECOMMEND:
        return _rec("S13_flagged_angles_off_the_protein_wait_for_the_protein",
                    plan["action"], plan["because"], plan["why"],
                    where=plan["where"] or "", extra=plan["extra"])
    return _rec("S13_flagged_angles_off_the_protein_wait_for_the_protein",
                RECOMMEND, plan["because"], plan["why"],
                operation="refine.external.solve",
                catalogue_id="refine.external.solve",
                route="covalent_geometry_by_refinement",
                where=plan["where"] or "", extra=plan["extra"])


ROW_ORDER = tuple(sorted((b for b in BRANCHES.values() if b.scope == "row"),
                         key=lambda b: b.order))
STATE_ORDER = tuple(sorted(
    (b for b in BRANCHES.values() if b.scope == "state"),
    key=lambda b: b.order))


# =====================================================================
# BUILDING THE CONTEXT THE BRANCHES READ
# =====================================================================

#: An EXTENSION path that lives on a per-row dict rather than on the
#: state record, as (the contract key, the flag classes it applies to,
#: the leaf key a row would carry). Derived from `CONTRACT`, so a new
#: row-level extension is covered by declaring it and nothing else.
_ROW_EXTENSION = re.compile(
    r"^validation_flags\.(<class>|[a-z_]+)\.outliers\[\]\.(\w+)$")


def _row_extension_targets() -> list:
    out = []
    for path in EXTENSION_FIELDS:
        m = _ROW_EXTENSION.match(path)
        if m is None:
            continue
        cls, leaf = m.group(1), m.group(2)
        classes = (("bond", "angle", "plane") if cls == "<class>"
                   else (cls,))
        out.append((path, classes, leaf))
    return out


def _extension_coverage(state: dict, rows: list, coverage: dict) -> None:
    """Every EXTENSION in `CONTRACT`, tested against this record.

    The comment above `CONTRACT` states that a field marked EXTENSION is
    "listed in `coverage.extensions_absent` on every run, so a reader
    can see which branches had no input rather than reading their
    silence as agreement". Enumerating `CONTRACT` here keeps that true
    for every declared extension, including the row-level ones, and a
    declaration is the only thing a new extension needs.

    A row-level field is tested against the rows that exist. Where its
    classes carry no rows nothing is concluded: the field is recorded
    in `extensions_not_testable` with the reason and is not counted as
    absent. The class-level keys already say which classes carried no
    rows.
    """
    row_paths = set()
    for path, classes, leaf in _row_extension_targets():
        row_paths.add(path)
        here = [r for r in rows if r.get("kind") in classes]
        if not here:
            coverage["extensions_not_testable"].append(
                {"path": path,
                 "because": "this record carries no %s outlier row, so "
                            "there is nothing for the field to be absent "
                            "from" % "/".join(classes)})
            continue
        if not any(leaf in r for r in here):
            coverage["extensions_absent_in_use"].append(path)
    for path in EXTENSION_FIELDS:
        if path in row_paths:
            continue
        if _try(state, path) is None:
            coverage["extensions_absent_in_use"].append(path)


class _Unread(dict):
    """An empty component map that says the model was not read.

    It is still a mapping, so a caller that only looks names up finds
    no name, and the subject then defaults to the protein, which is the
    conservative order. A caller that must not default reads `.why`: an
    empty map from a model that was read and an empty map because
    nothing could be opened are different facts, and only the second
    means a row's subject is unknown.
    """

    def __init__(self, why: str):
        super().__init__()
        self.why = why


def _components_from_model(state: dict) -> dict:
    """`CHAIN/SEQID -> component name`, read from the model.

    A report's outlier row names a residue as `where: "A/126"` and
    carries no component name: on one state, `253` of `253`
    recommendations had an empty `comp`. The ranking's subject key
    reads `comp`, so the name is taken from the model, and the
    protein-before-ligand ordering then applies to real input.

    The phase gate depends on that ordering. It advances the phase when
    the top-ranked decision is not owned by the current phase, on the
    inference that the phase has nothing left, so a ligand row ranked
    above remaining protein work would advance it past the protein
    phases.

    The model is read once per call, and a decision makes a fixed
    number of calls, not one per row, so the file is not opened
    hundreds of times.

    Returns an `_Unread` map on a missing path or an unreadable model,
    and does not raise, because a missing model must not stop a
    decision: the rows then keep their empty `comp` and the subject
    defaults to protein, which is the conservative direction.
    """
    path = _try(state, "model.path", default=None)
    if not isinstance(path, str) or not path.strip():
        return _Unread("the state names no model path")
    try:
        import gemmi
        st = gemmi.read_structure(path)
    except Exception as exc:                                  # noqa: BLE001
        return _Unread(f"the model at {path} could not be read from "
                       f"here: {type(exc).__name__}")
    out = {}
    try:
        for ch in st[0]:
            for res in ch:
                out[f"{ch.name}/{res.seqid.num}"] = res.name
            # Every chain of the first model only. A second model is a
            # separate copy of the same molecule and would overwrite
            # these keys with identical values at best.
    except Exception:                                         # noqa: BLE001
        return out
    return out


def _rows(state: dict, coverage: dict) -> tuple:
    """Every flagged row and the collapses, de-duplicated on content.

    The report writes a link-angle outlier twice, once as CA-C-N and
    once as C-N-CA at the same residue, with identical observed value,
    Z, mean and sigma. They are one angle, and C-N-CA is its framing.
    Counted as rows, a package of 3 corrections would read as 6. Rows
    carrying the same content at the same residue are therefore
    collapsed, the collapse is recorded, and the surviving row is the
    one whose atom names are C-N-CA where that framing is among them.
    """
    _comps = _components_from_model(state)
    out, collapsed = [], []
    for cls in ("bond", "angle", "plane"):
        try:
            node = _at(state, f"validation_flags.{cls}", raw=True)
        except PathAbsent:
            coverage["classes_absent"].append(cls)
            continue
        if node.get("status") == NOT_MEASURED_STATUS:
            coverage["classes_not_measured"].append(cls)
            continue
        items = node.get("outliers")
        if items is None:
            coverage["classes_without_outlier_rows"].append(cls)
            continue
        seen: dict = {}
        for i, o in enumerate(items):
            atoms = o.get("atoms")
            if isinstance(atoms, str):
                atoms = [a for a in atoms.split("-") if a]
            key = (cls, o.get("where"), o.get("observed"), o.get("z"),
                   o.get("report_mean"), o.get("report_stdev"))
            row = dict(o)
            row.update({"kind": cls, "index": i,
                        "atoms": atoms,
                        "label": "-".join(atoms or []),
                        "where": o.get("where") or "",
                        "comp": (o.get("resname") or o.get("comp") or
                                 "").strip().upper()})
            row["seqid"] = _seqid(row["where"])
            if not row["comp"]:
                # From the model, because the report's row does not
                # carry it and the subject key reads it.
                row["comp"] = (_comps.get(row["where"]) or "").upper()
                if row["comp"]:
                    row["comp_read_from_the_model"] = True
            if key in seen:
                kept_row, pos = seen[key]
                keep, drop = kept_row, row
                if (drop["label"] == "C-N-CA"
                        and keep["label"] != "C-N-CA"):
                    keep, drop = drop, keep
                    # By position, not by `list.index`: two rows that
                    # compare equal as dicts would send `index` to the
                    # first of them.
                    out[pos] = keep
                seen[key] = (keep, pos)
                collapsed.append({"kept": keep["label"],
                                  "dropped": drop["label"],
                                  "where": drop["where"], "class": cls,
                                  "because": "identical observed value, Z, "
                                             "mean and sigma at one "
                                             "residue"})
                continue
            seen[key] = (row, len(out))
            out.append(row)
    for cls in ("rsrz", "rotamer", "clash", "ramachandran"):
        try:
            node = _at(state, f"validation_flags.{cls}", raw=True)
        except PathAbsent:
            coverage["classes_absent"].append(cls)
            continue
        if node.get("status") == NOT_MEASURED_STATUS:
            coverage["classes_not_measured"].append(cls)
            continue
        # The index is the index into `outliers`, never a position in a
        # second list. `residues` is sorted and `outliers` is in report
        # order, so pairing them by position would attach one residue's
        # value to another's row.
        rows_by_where, seen = {}, set()
        for i, o in enumerate(node.get("outliers") or []):
            where = o.get("where")
            if where is None:
                continue
            # The source row's other fields are carried through, so that
            # what a class supplies beyond the fixed keys reaches the
            # branches: for the clash class, the atom, the partner, the
            # distance and the overlap. The geometry classes above do
            # `dict(o)` first for the same reason.
            #
            # The computed keys come last, so a source field cannot
            # overwrite `kind`, `index`, `where` or `seqid`.
            rows_by_where[where] = {
                **o,
                "kind": cls, "index": i, "where": where,
                "seqid": _seqid(where),
                "comp": (o.get("resname") or o.get("comp")
                         or "").strip().upper(),
                "rsrz": o.get("rsrz"), "atoms": o.get("atoms"),
                "label": o.get("label") or ""}
        if cls == "rsrz" and not rows_by_where:
            coverage["extensions_absent_in_use"].append(
                "validation_flags.rsrz.outliers")
        for where in (node.get("residues") or []):
            seen.add(where)
            r = rows_by_where.get(where)
            if r is None:
                # Named and carried, with no index into a list it is not
                # in. A label with no row is a residue the record flags
                # and says nothing else about.
                r = {"kind": cls, "index": None, "where": where,
                     "seqid": _seqid(where), "comp": "", "rsrz": None,
                     "atoms": None, "label": ""}
            out.append(r)
        for where, r in rows_by_where.items():
            if where not in seen:
                out.append(r)
    # The package's own bond, angle and plane rows, where no report
    # supplied the class or where its rows on a residue were set aside.
    out += _local_geometry_rows(state, coverage)
    # The package's own contacts, where no report measured the class or
    # where its rows on a residue were set aside. The clash route's
    # operation plans from those contacts and needs no report, so a state
    # with no report, or one whose report rows no longer describe the
    # model, still has rows for the branch that proposes it.
    out += _local_clash_rows(state, coverage)
    return out, collapsed


#: The covalent-geometry classes this package also measures itself, under
#: `local_validation.<class>`.
LOCAL_GEOMETRY_CLASSES = ("bond", "angle", "plane")


def local_geometry_stand_ins(state, cls: str) -> tuple:
    """`(pairs, note)`: the local rows of one class that stand in for a report's.

    A report row wins where one is present. This package's own rows of
    the class are used where the report did not supply the class at all
    (the class is absent or NOT MEASURED), and, where it did, only at the
    residues whose report rows were set aside because their coordinates
    changed after the model the report scored
    (`validation_flags.set_aside`). A residue's rows of one class
    therefore come from one instrument.

    `pairs` is `[(index, row), ...]`, the index being the row's position
    in `local_validation.<cls>.outliers`, which a branch cites. `note`
    names anything that bounded the selection, and is empty otherwise.

    The driver builds an operation's arguments through this function, so
    the rows it builds from are the rows a branch decided on.

    ON NOTHING: a local class that is absent or NOT MEASURED stands in
    for nothing, and the report's class is read as it is.
    """
    if not isinstance(state, dict):
        return [], ""
    node = (state.get("local_validation") or {}).get(cls)
    if not isinstance(node, dict) or node.get("status") != MEASURED_STATUS:
        return [], ""
    rows = [(i, o) for i, o in enumerate(node.get("outliers") or [])
            if isinstance(o, dict) and o.get("where")]
    flags = state.get("validation_flags") or {}
    rep = flags.get(cls)
    if not isinstance(rep, dict) or rep.get("status") != MEASURED_STATUS:
        return rows, ""
    aside, note = _set_aside_residues(state, cls)
    return [(i, o) for i, o in rows if str(o["where"]) in aside], note


def _set_aside_residues(state, cls: str) -> tuple:
    """`(residues, note)`: where the report's rows were set aside.

    Read from `validation_flags.set_aside`, the uncapped `residues_all`
    first and the display list `residues` where that is absent. `note`
    names a list shorter than the count the record states, so a stand-in
    bounded by it says so, and is empty otherwise.

    ON NOTHING: a state with no set-aside block sets nothing aside, and
    the set is empty.
    """
    sa = ((state or {}).get("validation_flags") or {}).get("set_aside") \
        or {}
    listed = sa.get("residues_all")
    if listed is None:
        listed = sa.get("residues") or []
    aside = {str(w) for w in listed}
    note = ""
    n = sa.get("n_residues")
    if isinstance(n, int) and n > len(aside):
        note = (f"validation_flags.set_aside names {len(aside)} of {n} "
                f"residue(s) whose report rows were set aside, so local "
                f"{cls} rows stand in at the named ones only")
    return aside, note


def _local_geometry_rows(state: dict, coverage: dict) -> list:
    """Bond, angle and plane rows from this package's own measurement.

    Read through `local_geometry_stand_ins`, so a report row wins where
    one is present. Each row carries `read_from`, the path a branch
    cites, and `index`, its position in that list. The number taken per
    class is recorded in the coverage block, so a decision built on
    local rows says so.
    """
    out, taken = [], {}
    for cls in LOCAL_GEOMETRY_CLASSES:
        pairs, note = local_geometry_stand_ins(state, cls)
        if note:
            coverage["could_not_run"].append(note)
        taken[cls] = len(pairs)
        for i, o in pairs:
            atoms = o.get("atoms")
            if isinstance(atoms, str):
                atoms = [a for a in atoms.split("-") if a]
            row = dict(o)
            row.update({"kind": cls, "index": i, "atoms": atoms,
                        "label": "-".join(str(a) for a in (atoms or [])),
                        "where": o.get("where") or "",
                        "comp": (o.get("resname") or o.get("comp")
                                 or "").strip().upper(),
                        "read_from": f"local_validation.{cls}"})
            row["seqid"] = _seqid(row["where"])
            out.append(row)
    coverage["local_geometry_rows"] = taken
    return out


def _local_clash_rows(state: dict, coverage: dict | None = None) -> list:
    """Clash rows from the package's own measurement, where no report row stands.

    One instrument per residue, so one contact is never two rows. Where
    the report's clash class is not measured, every contact MolProbity
    found in the model in hand is a row. Where it is measured, its rows
    are the ones used, except at the residues whose report rows were set
    aside because their coordinates changed after the model the report
    scored (`validation_flags.set_aside`): there the package's own rows
    stand in, as `local_geometry_stand_ins` does for bond, angle and
    plane. A residue not set aside keeps its report row and gets no local
    row.

    The local rows are read from `independent_quality.clash_pairs`, in
    the report's row shape, each carrying `read_from` so a branch cites
    the path the row came from. A row standing in at a set-aside residue
    also carries `stands_in_at_set_aside_residue`, because it is one of
    a subset of that list and the list's own count does not describe it.

    The local reader carries no insertion code, so a set-aside residue
    named with one matches no local row and has no clash row from either
    instrument.

    ON NOTHING: an absent or NOT MEASURED contact list stands in for
    nothing. A set-aside list shorter than its stated count bounds the
    stand-ins to the named residues, and `coverage` records the bound.
    """
    if coverage is not None:
        coverage["local_clash_rows"] = 0
    try:
        rep = _at(state, "validation_flags.clash", raw=True)
    except PathAbsent:
        rep = None
    aside = None
    if isinstance(rep, dict) and rep.get("status") == MEASURED_STATUS:
        aside, note = _set_aside_residues(state, "clash")
        if note and coverage is not None:
            coverage["could_not_run"].append(note)
        if not aside:
            return []
    try:
        node = _at(state, "independent_quality.clash_pairs", raw=True)
    except PathAbsent:
        return []
    if not isinstance(node, dict) or node.get("status") != MEASURED_STATUS:
        return []
    rows = []
    for i, o in enumerate(node.get("outliers") or []):
        where = o.get("where")
        if where is None:
            continue
        if aside is not None and str(where) not in aside:
            continue
        row = {**o, "kind": "clash", "index": i, "where": where,
               "seqid": _seqid(where),
               "comp": (o.get("resname") or "").strip().upper(),
               "rsrz": None, "atoms": o.get("atoms"), "label": "",
               "read_from": "independent_quality.clash_pairs"}
        if aside is not None:
            row["stands_in_at_set_aside_residue"] = True
        rows.append(row)
    if coverage is not None:
        coverage["local_clash_rows"] = len(rows)
    return rows


#: The side-chain evidence's own names for a residue with no torsion to
#: search: no side-chain atoms, no CB, or a single atom beyond the main
#: chain.
NO_TORSION_BRANCHES = ("no_side_chain_atoms", "no_cb_not_a_side_chain",
                       "single_atom_side_chain")


def _seqid(where: str):
    m = re.search(r"/(-?\d+)", str(where or ""))
    return int(m.group(1)) if m else None


def _where_parts(where: str) -> dict:
    """`where` read as a residue identity, or a refusal with the reason.

    A row's `where` is a display string. `depverdict.orchestrate.state`
    writes it as chain, an oblique, the residue number and the insertion
    code with no separator between the last two, and the altloc does not
    appear in it. `_seqid` above drops the insertion code, which is
    harmless for the magnitude comparison it serves and not for naming
    the residue an operation will edit: B/79 and B/79A are different
    residues, and an edit addressed to the first moves the second
    wherever the first is absent.

    So this refuses where it cannot parse, and the refusal names what
    could not be established. An operation argument is not built from a
    `where` this cannot parse. The insertion code is returned, because
    what it costs differs per operation:
    `refine.external.restraint_lines` has its own documented skip for
    one and needs to be given it, while `real_space.apply_fits`
    addresses a residue as (chain, number) and cannot tell 79 from 79A.
    """
    s = str(where or "").strip()
    if "/" not in s:
        return {"ok": False, "where": s,
                "why": "names no chain: a residue identity is written "
                       "chain/number and this carries no separator"}
    chain, _, rest = s.rpartition("/")
    m = re.fullmatch(r"(-?\d+)([A-Za-z]?)", rest.strip())
    if not chain.strip() or m is None:
        return {"ok": False, "where": s,
                "why": "does not parse as chain/number with an optional "
                       "insertion code, so the residue an operation "
                       "would act on is not established"}
    return {"ok": True, "where": s, "chain": chain.strip(),
            "seqid": int(m.group(1)), "icode": m.group(2)}


def _segments(state: dict, coverage: dict) -> dict:
    """Each poorly-fitting residue to its segment's two measured signatures.

    The ratios are re-derived here from `pos_per_1000`, `neg_per_1000`
    and `local_sd`, because the record carries them only inside the
    sentence its own verdict is written in, and a number held in prose
    cannot be compared against a bar.
    """
    out: dict = {}
    try:
        segs = _at(state, "disordered_regions.segments")
    except (PathAbsent, NotMeasured):
        coverage["extensions_absent_in_use"].append(
            "disordered_regions.segments")
        return out
    for i, s in enumerate(segs or []):
        exc = (s.get("excursion") or {})
        ref = ((s.get("reference") or {}).get("excursion") or {})
        base = f"disordered_regions.segments[{i}]"
        bm = s.get("b_multiple")
        if bm is None:
            continue
        hot = float(bm) >= bar("SEGMENT_B_MULTIPLE")
        fired = [ev(f"{base}.b_multiple", float(bm),
                    ">=" if hot else "<", bar("SEGMENT_B_MULTIPLE"),
                    "SEGMENT_B_MULTIPLE")]
        ratio = sd_ratio = None
        if all(exc.get(k) is not None for k in
               ("pos_per_1000", "neg_per_1000", "local_sd")) and \
           all(ref.get(k) is not None for k in
               ("pos_per_1000", "neg_per_1000", "local_sd")):
            tot_s = exc["pos_per_1000"] + exc["neg_per_1000"]
            tot_r = ref["pos_per_1000"] + ref["neg_per_1000"]
            ratio = (tot_s / tot_r) if tot_r else float("inf")
            sd_ratio = (exc["local_sd"] / ref["local_sd"]
                        if ref["local_sd"] else float("inf"))
            fired.append(ev(
                f"{base}.excursion_ratio (derived)", ratio,
                ">=" if ratio >= bar("EXCURSION_RATIO_HIGH") else "<",
                bar("EXCURSION_RATIO_HIGH"), "EXCURSION_RATIO_HIGH",
                derived_from=[f"{base}.excursion.pos_per_1000",
                              f"{base}.excursion.neg_per_1000",
                              f"{base}.reference.excursion.pos_per_1000",
                              f"{base}.reference.excursion.neg_per_1000"]))
            fired.append(ev(
                f"{base}.local_sd_ratio (derived)", sd_ratio,
                "|x - 1| <=" if abs(sd_ratio - 1.0)
                <= bar("EXCURSION_SD_TOLERANCE") else "|x - 1| >",
                bar("EXCURSION_SD_TOLERANCE"), "EXCURSION_SD_TOLERANCE",
                derived_from=[f"{base}.excursion.local_sd",
                              f"{base}.reference.excursion.local_sd"]))
        if ratio is None:
            verdict, why = "UNDECIDED", (
                "the difference-density excursion could not be compared: "
                "one of the two segments carries no profile, or there is "
                "no copy of this residue range in another chain")
        elif not math.isfinite(ratio):
            # A ratio with no denominator is not a measurement. A
            # reference copy recording no excursion in either direction
            # leaves the denominator at zero, and the ratio is then inf,
            # which would pass EXCURSION_RATIO_HIGH by construction and
            # read MISPLACED on ordinary B factors. The two local
            # standard deviations can match exactly, so the
            # comparability guard does not catch the case either. It is
            # reported as NOT COMPARABLE.
            verdict, why = "NOT COMPARABLE", (
                "the reference copy records no difference-density "
                "excursion in either direction, so the ratio against it "
                "has no denominator and the second signature was not "
                "measured. This is not an excursion ratio of infinity")
        elif abs(sd_ratio - 1.0) > bar("EXCURSION_SD_TOLERANCE"):
            verdict, why = "NOT COMPARABLE", (
                f"the local map standard deviations differ by "
                f"{abs(sd_ratio - 1.0):.3f}, more than the "
                f"{bar('EXCURSION_SD_TOLERANCE')} allowed, so a "
                f"difference in excursion counts may be a difference in "
                f"noise")
        else:
            strong = ratio >= bar("EXCURSION_RATIO_HIGH")
            if hot and not strong:
                verdict, why = "MOBILE", "high B and no unmodelled signal"
            elif strong and not hot:
                verdict, why = "MISPLACED", (
                    "ordinary B factors and unmodelled signal present")
            elif hot and strong:
                verdict, why = "BOTH SIGNATURES", (
                    "high B AND more difference density, so these two "
                    "tests do not separate it")
            else:
                verdict, why = "NEITHER SIGNATURE", (
                    "the segment fits badly for a reason neither test "
                    "names")
        # The record states its own verdict for this segment, and this
        # function derives one from the same four fields. If the two
        # differ, one of the two bars has moved, and the disagreement is
        # recorded in `coverage` so that a reader sees the two were
        # compared.
        stated = s.get("verdict")
        if stated is not None and stated != verdict:
            coverage.setdefault("segment_verdict_disagreements", []).append(
                {"segment": s.get("segment"), "record_says": stated,
                 "derived_here": verdict,
                 "from": {"b_multiple": float(bm),
                          "excursion_ratio": ratio,
                          "local_sd_ratio": sd_ratio},
                 "why_this_matters": (
                     "the two were computed from the same fields under "
                     "bars that are supposed to be the same. One of them "
                     "has moved")})
        row = {"segment": s.get("segment"), "verdict": verdict, "why": why,
               "b_multiple": float(bm),
               "excursion_ratio": ratio if ratio is not None else float("nan"),
               "sd_ratio": sd_ratio if sd_ratio is not None else float("nan"),
               "fired_on": fired,
               "record_verdict": stated}
        ch, lo, hi = s.get("chain"), s.get("first"), s.get("last")
        if ch is not None and lo is not None and hi is not None:
            for n in range(int(lo), int(hi) + 1):
                out[f"{ch}/{n}"] = row
    return out


def _sidechains(state: dict, coverage: dict) -> dict:
    out: dict = {}
    try:
        ev_map = _at(state, "sidechain_evidence")
    except (PathAbsent, NotMeasured):
        coverage["extensions_absent_in_use"].append("sidechain_evidence")
        return out
    for where, e in (ev_map or {}).items():
        rec = (e.get("recommendation") or {})
        out[where] = {
            "ring": bool((e.get("ring") or {}).get("ring")),
            "monotonic": (e.get("monotonic") or {}).get("monotonic_outward"),
            "action": rec.get("action"),
            "branch": rec.get("branch"),
            "recommendation_because": rec.get("because") or "",
            "keep_through": rec.get("keep_through"),
            "remove_would_be": rec.get("remove_would_be")}
    return out


def _gaps(state, rows, ctx, coverage) -> dict:
    """RSRZ to the bar, converted into the RSR a refit is measured in."""
    out = {}
    for r in rows:
        if r["kind"] != "rsrz" or r.get("rsrz") is None:
            continue
        per = ctx["rsr_per_rsrz"].get(r.get("comp"))
        if per is None:
            continue
        gap_z = float(r["rsrz"]) - bar("RSRZ_OUTLIER")
        if gap_z <= 0:
            continue
        gap_rsr = gap_z * float(per)
        out[r["where"]] = {
            "gap_rsrz": gap_z, "gap_rsr": gap_rsr,
            "fired_on": [
                ev(f"validation_flags.rsrz.outliers[{r['index']}].rsrz",
                   float(r["rsrz"]), ">", bar("RSRZ_OUTLIER"),
                   "RSRZ_OUTLIER"),
                ev("gap_rsr (derived)", gap_rsr,
                   ">" if gap_rsr > ctx["refit_reach"] else "<=",
                   ctx["refit_reach"], "REFIT_REACH_RSR",
                   derived_from=[
                       f"validation_flags.rsrz.outliers[{r['index']}].rsrz",
                       f"rsr_per_rsrz.by_type.{r.get('comp')}"])]}
    return out


#: One flag class goes by more than one name in this package. The
#: validation record and `fix.targets_from_report` call a planarity row
#: `plane`. `triage.ADDRESSABLE` and `triage.OPERATION_FOR_FLAG` call it
#: `planarity`. A lookup that does not reconcile them finds nothing and
#: reports that no operation addresses planarity, although `idealise`
#: does. The alias reconciles the names here and leaves the triage
#: module's constant as it is.
CLASS_ALIAS = {"plane": "planarity"}


def _operations_for(state, coverage) -> dict:
    own = _try(state, "operations_available")
    if isinstance(own, dict) and own:
        table = {k: tuple(v) for k, v in own.items()}
    else:
        coverage["extensions_absent_in_use"].append("operations_available")
        try:
            from ..triage.run import ADDRESSABLE
            table = {k: tuple(v) for k, v in ADDRESSABLE.items()}
        except Exception as exc:                             # noqa: BLE001
            coverage["could_not_run"].append(
                f"depverdict.triage.run.ADDRESSABLE: "
                f"{type(exc).__name__}: {exc}")
            return {}
    for name, alias in CLASS_ALIAS.items():
        if name not in table and alias in table:
            table[name] = table[alias]
    return table


#: Which route each operation kind belongs to, for the ranking. The
#: kinds are the triage module's vocabulary and have no row in
#: `OPERATIONS`, so there is nothing to derive them from and they are
#: written by hand.
ROUTE_OF_KIND = {
    "bond": "covalent_geometry", "angle": "covalent_geometry",
    "tau": "covalent_geometry", "idealise": "covalent_geometry",
    "flip": "flip", "rotamer": "rotamer_ncs",
}


def _route_of_operation() -> dict:
    """Each operation's route, derived from the operation table.

    Every row of `OPERATIONS` carries its own `route`, so this map is
    built from the table and has one source. A recommendation whose
    operation had no entry would carry `route=None`, which
    `clearance_rate` reads as a route with no rate.

    The kinds of `ROUTE_OF_KIND` are merged in. Where a kind and an
    operation share a name the two routes have to agree, and a
    disagreement raises, so a route added in one place and not the
    other cannot pass unnoticed.
    """
    out = dict(ROUTE_OF_KIND)
    for op in OPERATIONS:
        route = getattr(op, "route", None)
        if not route:
            continue
        prior = out.get(op.name)
        if prior is not None and prior != route:
            raise AssertionError(
                f"{op.name} is routed to {route!r} by the operation "
                f"table and to {prior!r} by ROUTE_OF_KIND. One "
                f"quantity, two sources. Remove the kind entry or "
                f"correct the table.")
        out[op.name] = route
    return out


ROUTE_OF_OPERATION = _route_of_operation()


# =====================================================================
# THE DECISION
# =====================================================================

RANKING_BASIS = (
    "Three keys. The first decides every cross-route ordering where a "
    "measurement exists; the second stands in for it where none does; "
    "the third orders within one route.\n"
    "  1. THE MEASURED CLEARANCE RATE OF THE ROUTE, cleared over "
    "APPLIED, judged by an instrument that had no part in selecting the "
    "operation. The denominator is what the route DID and not what it "
    "was shown: a route offered seven flags that applied none has a rate "
    "of None, is ranked BELOW every measured route, and is labelled "
    "unmeasured rather than sorted as a zero.\n"
    "  2. WITHIN ONE ROUTE, the margin by which this row passed that "
    "branch's own bar, as a dimensionless multiple of the bar. This key "
    "is never compared across routes: two margins measured against "
    "different bars are quantities on different scales, and adding or "
    "ordering across them would be arithmetic on units that do not "
    "match.\n"
    "  3. WHERE NO RATE IS MEASURED FOR A ROUTE, its position in "
    "`CLASS_PRIORITY_WITHOUT_EVIDENCE`, which is a preference "
    "registered before any run and not derived from one. It applies "
    "ONLY to a row whose own rate is absent, so a measured route "
    "still outranks it and the relative order of two unmeasured "
    "routes does not change with the company they are ranked in.\n"
    "A route absent from that tuple sorts after every route in it, "
    "so adding a route does not silently promote it.\n"
    "Ties are broken by chain and residue number so the order is "
    "reproducible.")


def decide(state: dict) -> dict:
    """What the measured state implies, ranked, with the evidence.

    Returns `recommended` (ranked), `not_recommended` (everything ruled
    out, with the reason), the bars applied and where each came from, the
    operations checked against the functions that implement them, and a
    coverage block naming every field that was absent.

    Takes one argument by design. Everything the tree may vary by lives
    in the state record: the bars it may override, the route table it
    ranks by, the catalogue it reads. An options argument would let a
    caller change a decision without the change appearing in the record
    the decision is justified against.
    """
    coverage = {"classes_absent": [], "classes_not_measured": [],
                "classes_without_outlier_rows": [],
                "extensions_absent_in_use": [],
                "extensions_not_testable": [], "could_not_run": []}

    table, table_from = route_evidence(state)
    reach = _try(state, "refit_reach.rsr_median")
    reach_from = "the state record's own `refit_reach.rsr_median`"
    if reach is None:
        reach = bar("REFIT_REACH_RSR")
        reach_from = _THRESHOLD["REFIT_REACH_RSR"].provenance
        coverage["extensions_absent_in_use"].append("refit_reach.rsr_median")
    per_type = _try(state, "rsr_per_rsrz.by_type") or {}
    if not per_type:
        coverage["extensions_absent_in_use"].append("rsr_per_rsrz.by_type")

    chains = _try(state, "model.chains")
    ctx = {
        "flag_classes": ("ramachandran", "rotamer", "rsrz", "clash",
                         "bond", "angle", "plane"),
        "route_table": table, "refit_reach": float(reach),
        "rsr_per_rsrz": per_type,
        "n_chains": len(chains) if isinstance(chains, (list, tuple))
        else None,
        "operations_for": _operations_for(state, coverage),
        "route_of_op": ROUTE_OF_OPERATION,
    }
    ctx["segment_of"] = _segments(state, coverage)
    ctx["sidechain_of"] = _sidechains(state, coverage)

    rows, collapsed = _rows(state, coverage)
    # The rows are visible to a state-scope branch. A branch whose
    # operation plans over the whole model needs to know whether any row
    # of its class exists and what the rows carry, and building them a
    # second time inside the branch would be a second source for one
    # quantity. `S08` reads this.
    ctx["rows"] = rows
    # A segment map keyed chain/number cannot be asked about an
    # insertion code. `_segments` fills one key per residue number in a
    # segment's range, and a row's `where` carries the code with no
    # separator, so a row at B/112A does not match a segment covering
    # B/112 and no segment branch answers for it. The lookup that could
    # not be made is recorded in `coverage`, so that it is not read as
    # a segment that does not cover the row: a row that misses its
    # segment does not receive `R02`'s protection of a mobile segment.
    # Whether the segment contains the insertion-coded residue is not
    # decided here, because the record states a segment as chain, first
    # and last with no codes.
    for _row in rows:
        _w = str(_row.get("where") or "")
        if _w in ctx["segment_of"]:
            continue
        _p = _where_parts(_w)
        if _p["ok"] and _p["icode"] \
                and f"{_p['chain']}/{_p['seqid']}" in ctx["segment_of"]:
            coverage["could_not_run"].append(
                f"the segment lookup for {_w}: the segment map is keyed "
                f"by chain and residue number with no insertion code, "
                f"so this row could not be matched against the segment "
                f"covering {_p['chain']}/{_p['seqid']}, and the three "
                f"segment branches said nothing about it")
    _extension_coverage(state, rows, coverage)
    ctx["gap_of"] = _gaps(state, rows, ctx, coverage)

    results = []
    for b in STATE_ORDER:
        r = b.fn(state, ctx)
        # A branch that answers per site returns a list, one result per
        # site, so that a site already run does not hide the next one
        # from `decide_next`.
        if isinstance(r, list):
            results.extend(x for x in r if x is not None)
        elif r is not None:
            results.append(r)
    for row in rows:
        for b in ROW_ORDER:
            r = b.fn(row, state, ctx)
            if r is not None:
                results.append(r)
                break

    gate_available = _try(state, "independent_quality.clashscore") is not None
    recommended, other = [], []
    for r in results:
        if r["action"] == RECOMMEND:
            r["precondition"] = {
                "operation": PRE_WRITE_GATE,
                "callable": f"{_OPERATION[PRE_WRITE_GATE].module}."
                            f"{_OPERATION[PRE_WRITE_GATE].func}",
                "status": "AVAILABLE" if gate_available else "COULD NOT RUN",
                "what_it_is": (
                    "clashscore and rotamer outlier per cent either side "
                    "of the write. Neither is optimised by this "
                    "operation, which is what lets them judge it. COULD "
                    "NOT RUN is not a pass: the model would be compared "
                    "with nothing")}
            recommended.append(r)
        else:
            other.append(r)

    # The component is attached before the ranking, in one place. `_rec`
    # builds a fixed dict and does not carry `comp`, so a branch cannot
    # pass one. `_subject_rank` reads it, and the protein-before-ligand
    # ordering and the phase gate both depend on it: see
    # `_components_from_model`.
    #
    # Attached here for every result, so a branch added later cannot
    # omit it, and from one read of the model, not one per row.
    _comp_map = _components_from_model(state)
    if _comp_map:
        for _r in list(recommended) + list(other):
            if not _r.get("comp"):
                _c = _comp_map.get(str(_r.get("where") or "").strip())
                if _c:
                    _r["comp"] = _c.upper()
                    _r["comp_read_from_the_model"] = True

    ranked = _rank(recommended, table)
    thresholds = resolve_thresholds()
    reference = reference_dictionary(state)
    _name_the_dictionary(thresholds, reference)
    operations = check_operations()
    empty_because = None
    if not ranked:
        measured_any = any(
            _try(state, f"validation_flags.{c}") is not None
            for c in ctx["flag_classes"])
        # Standard geometry is a measurement too, and this package makes
        # it itself, so the sentence is not keyed on `validation_flags`
        # alone: a model whose bond, angle, chirality and planarity were
        # compared against the archive's bar is not described as
        # unmeasured. This is the sentence a user reads when the loop
        # proposes nothing.
        _sg = _try(state, "standard_geometry", default=None)
        _sg_measured = (isinstance(_sg, dict)
                        and _sg.get("state") == MEASURED)
        _sg_fixed = _sg.get("n_above_bar_fixed_target") if _sg_measured \
            else None
        _sg_cd = _sg.get("n_above_bar_conformation_dependent") \
            if _sg_measured else None
        # The other core measurements are named too.
        # `density.unmodelled_positive_density.n_lobes` and both
        # `independent_quality` quantities are declared core in
        # CONTRACT, and S05 emits a finding from the first of them. The
        # sentences below are keyed on the flag classes and standard
        # geometry, so where any of these three was measured the
        # sentence names it and states that it says nothing about it.
        _others = [p for p in
                   ("density.unmodelled_positive_density.n_lobes",
                    "independent_quality.clashscore",
                    "independent_quality.rotamer_outlier_percent")
                   if _try(state, p) is not None]
        _also = ((". MEASUREMENTS OUTSIDE THOSE TWO DID RUN in this "
                  "record and this sentence says nothing about them: "
                  + ", ".join(_others)) if _others else "")
        if not measured_any and _sg_measured:
            empty_because = (
                f"NO VALIDATION REPORT WAS READ, so no flag class "
                f"carries a measurement. Standard geometry WAS measured "
                f"by this package: {_sg_fixed} fixed-target restraint(s) "
                f"at or above the archive's bar"
                + (f" and {_sg_cd} conformation-dependent, whose target "
                   f"moves with the backbone" if _sg_cd else "")
                + ". No operation is indicated from it. This says "
                  "nothing about what a validation report would say"
                + _also)
        elif not measured_any:
            empty_because = (
                "NO FLAG CLASS AND NO STANDARD GEOMETRY WAS MEASURED, "
                "so neither of those says anything about the structure"
                + _also)
        elif not rows:
            empty_because = (
                "EVERY FLAG CLASS THAT WAS MEASURED CAME BACK AT ZERO"
                + _also)
        else:
            # The missing input is named first, if one explains the
            # emptiness. Where no map coefficients reached the state,
            # every density-gated route declines, and a tally of rows
            # that reached a ruling-out branch describes the rows and
            # not the cause. A cause the caller can fix is stated ahead
            # of the tally. The tally is still printed, because a reader
            # needs both: which input is missing, and that the rows were
            # measured and declined.
            _no_map = _try(state, "maps_used.status") not in (MEASURED,)
            _density_declines = sum(
                1 for r in (other or [])
                if "no map" in str(r.get("because") or "").lower()
                or "map was not measured" in
                str(r.get("because") or "").lower())
            _lead = ""
            if _no_map and _density_declines:
                _lead = (
                    f"NO MAP COEFFICIENTS REACHED THIS STATE, and "
                    f"{_density_declines} branch(es) declined for that "
                    f"reason alone. Every operation that moves an atom "
                    f"is gated on this model's own density, so a run "
                    f"with no map can only propose what needs none. "
                    f"Supply `maps`, or compute them: a zero-cycle "
                    f"refinement against the observations writes "
                    f"FWT/PHWT and DELFWT/PHDELWT. THEN the rest of "
                    f"this sentence becomes the answer rather than a "
                    f"consequence of the missing input. ")
            empty_because = (
                _lead
                + f"MEASURED, AND NO OPERATION IS INDICATED. "
                f"{len(rows)} flagged row(s) were read and every one "
                f"reached a branch that rules an operation out, leaves "
                f"it undecided, or reports that nothing was measured. "
                f"The reasons are in `not_recommended`, one per row")

    return {
        "what_this_is": (
            "what the measured state implies, ranked, with the "
            "measurement that fired each branch. The tree proposes and "
            "an agent may dispose: `record_override` keeps both"),
        "how_to_read_this": [
            "`recommended` is ranked. Read `ranking.basis` before "
            "reading the order: the first key is the measured clearance "
            "rate of the route and the second is never compared across "
            "routes.",
            "`not_recommended` is the half an agent needs most. NO "
            "OPERATION is a finding, NOT APPLICABLE is a ruling-out, "
            "UNDECIDED is about the evidence and NO VERDICT is about "
            "this record.",
            "`fired_on` names the path into the state record that fired "
            "each branch, the value read there and the bar. "
            "`verify_justifications` re-reads every one of them.",
            "`thresholds` says where each bar came from: IMPORTED from "
            "a package constant, MEASURED with its n, PUBLISHED with its "
            "source, or CHOSEN, which means it is a preference.",
            "`coverage.extensions_absent` names the fields this tree "
            "wanted and this record does not carry. A branch with no "
            "input said nothing, which is not agreement.",
        ],
        "generated": datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "recommended": ranked,
        "not_recommended": other,
        "empty_because": empty_because,
        "ranking": {"basis": RANKING_BASIS,
                    "route_evidence_from": table_from,
                    "route_evidence": table},
        "thresholds": thresholds,
        "operations": operations,
        "modules_read": _modules_read(thresholds, operations),
        # The reference data, beside the modules. A bar's provenance and
        # a dictionary's provenance are the same kind of claim, and a
        # decision taken against an unnamed dictionary says so here.
        "reference_data": reference,
        # The catalogue as used, so a justification keyed on it resolves
        # against the same object the branch read and not against a
        # second lookup that may answer differently.
        "operations_available": {k: list(v)
                                 for k, v in ctx["operations_for"].items()},
        "refit_reach": {"value": float(reach), "from": reach_from},
        "contract": {"core": list(CORE_FIELDS),
                     "extensions": list(EXTENSION_FIELDS),
                     "note": "the state record is written by another "
                             "module and is not imported here. Every "
                             "field this tree reads is declared above, "
                             "and an absent one is reported rather than "
                             "defaulted"},
        "coverage": {
            "rows_read": len(rows),
            "rows_decided": sum(1 for r in results if r.get("where")),
            "rows_reaching_no_branch": sum(
                1 for r in results
                if r["branch"] == "R21_no_branch_decided_this_row"),
            "duplicate_rows_collapsed": collapsed,
            "n_duplicate_rows_collapsed": len(collapsed),
            "classes_absent": sorted(set(coverage["classes_absent"])),
            "classes_not_measured": sorted(
                set(coverage["classes_not_measured"])),
            "classes_without_outlier_rows": sorted(
                set(coverage["classes_without_outlier_rows"])),
            "extensions_absent": sorted(
                set(coverage["extensions_absent_in_use"])),
            # Not a pass and not a gap. A row-level extension whose
            # classes carried no rows was not compared against anything,
            # which is a different state from "measured, and the field
            # is there".
            "extensions_not_testable": coverage["extensions_not_testable"],
            "extensions_declared": list(EXTENSION_FIELDS),
            "could_not_run": coverage["could_not_run"],
            # How many rows of each covalent-geometry class came from this
            # package's own measurement rather than from a report.
            "local_geometry_rows": coverage.get("local_geometry_rows", {}),
            # And how many clash rows, where no report row stands.
            "local_clash_rows": coverage.get("local_clash_rows", 0),
            "segment_verdict_disagreements": coverage.get(
                "segment_verdict_disagreements", []),
            "branches_reached": sorted({r["branch"] for r in results}),
            "branches_declared": sorted(BRANCHES),
            "what_this_does_not_cover": (
                "a branch that was never reached said nothing, and "
                "nothing it would have said is implied by its silence"),
        },
    }


#: Bars whose number is decided by the restraint dictionary. The bar alone
#: does not say what it was measured against, so each row carries the
#: dictionary the state record names.
#:
#: The third is not a |Z| against the dictionary. `CEILING_CLEARS_Z` is a
#: bar on `(library_ideal - report_mean) / report_stdev`
#: (`depverdict.geometry.library.ceiling_against_report`), so the Z is against
#: the report's reference and the position it scores is the dictionary's
#: ideal. Another release moves that ideal, which moves every ceiling and
#: with it the branch that recommends a correction, so the dictionary
#: decides this bar's verdicts as it decides a library Z.
LIBRARY_SCORED_BARS = ("LIBRARY_OUTLIER_Z", "TARGET_Z", "CEILING_CLEARS_Z")


def reference_dictionary(state: dict) -> dict:
    """The dictionary the library-scored bars were measured against.

    Reads the `reference_data` node of the state record, which
    `depverdict.orchestrate.state.restraint_dictionary` writes.

    The dictionary is read from the state record, never by asking the
    locator again. A second lookup can answer differently from the one
    that produced the measurements, and this module takes one argument
    so that everything a decision varies by is in the record the
    decision is justified against.

    A record that does not carry it is reported as NOT NAMED, with what
    would supply it. A Z with no dictionary cannot be reconciled against
    one computed on another machine.
    """
    try:
        node = _at(state, "reference_data.monomer_library", raw=True)
    except (PathAbsent, NotMeasured):
        node = None
    if not isinstance(node, dict) or "status" not in node:
        return {"monomer_library": "NOT NAMED BY THIS RECORD",
                "why": "the state record carries no "
                       "`reference_data.monomer_library`",
                "what_would_supply_it":
                    "depverdict.orchestrate.state.state_brief, which reads "
                    "depverdict.geometry.library.chosen",
                "what_this_costs": "a library Z and the bars over it are "
                                   "comparisons against one dictionary, "
                                   "and this record does not say which"}
    if node.get("status") != MEASURED_STATUS:
        return {"monomer_library": "NOT MEASURED",
                "why": node.get("reason"),
                "what_would_supply_it": node.get("what_would_supply_it"),
                "what_this_costs": "no library ideal and no library sigma "
                                   "was read, so no library-scored bar "
                                   "was applied to anything"}
    return {"monomer_library": node.get("value"),
            "version": node.get("version"),
            "update": node.get("update"),
            "components": node.get("components"),
            "selected_by": node.get("selected_by"),
            "version_absent_because": node.get("version_absent_because"),
            "bars_measured_against_it": list(LIBRARY_SCORED_BARS),
            # The coverage as well as the positive list. Which bars the
            # dictionary decides is a judgement that no control can test
            # from the numbers, so every bar is classified here and an
            # omission is visible in the record.
            "bars_not_measured_against_it":
                [t.name for t in THRESHOLDS
                 if t.name not in LIBRARY_SCORED_BARS],
            "how_this_division_was_made":
                "by hand, bar by bar, from what each bar's quantity is "
                "computed from. It is not derivable from the numbers, so "
                "both sides are printed"}


def _name_the_dictionary(thresholds: list, reference: dict) -> None:
    """Put the dictionary on every bar that is a Z against it.

    A bar of 5.0 is a statement only once the dictionary is named: the
    library Z of a link angle is a property of one release of one
    monomer library, so one angle can sit on either side of the bar
    under two releases.
    """
    named = reference.get("monomer_library")
    for row in thresholds:
        if row.get("name") not in LIBRARY_SCORED_BARS:
            continue
        row["measured_against"] = {
            "monomer_library": named,
            "version": reference.get("version"),
            "update": reference.get("update"),
            "from": "the state record's own "
                    "`reference_data.monomer_library`",
            "why_this_is_here": "the bar is a |Z| against this "
                                "dictionary. Another release gives "
                                "another Z for one model and one report"}


def _modules_read(thresholds: list, operations: list) -> dict:
    """Which tree each module this tree consulted came from.

    A git worktree of this repository does not import one tree. The
    editable install maps a submodule the worktree does not carry onto
    the shared checkout, so `depverdict.validate.molprobity` can resolve
    to the shared checkout's file while `depverdict.geometry.fix`
    resolves to the worktree's own copy. This block records, for each
    module, whether it resolved inside this package root or elsewhere.
    """
    here = str(pathlib.Path(__file__).resolve().parent.parent)
    inside, outside, absent = [], [], []
    for row in thresholds + operations:
        src = row.get("resolved_from")
        name = row.get("name")
        if src is None:
            absent.append(name)
        elif str(pathlib.Path(src).resolve()).startswith(here):
            inside.append(name)
        else:
            outside.append({"name": name, "file": src})
    return {
        "this_package_root": here,
        "n_resolved_inside_it": len(inside),
        "resolved_elsewhere": outside,
        "not_resolved": sorted(set(n for n in absent if n)),
        "why_this_matters": (
            "a check that read a module from another checkout verified "
            "that checkout and not this one. In a worktree the two "
            "differ, and the one outside may be under edit")}


#: The order in which flag classes are worked on, used only where a
#: route has no measured clearance rate. Declared here, before any run,
#: so it is a registered preference and not one tuned afterwards.
#:
#: The ranking prefers a measured clearance rate, and a route with none
#: ranks below every measured route. In the shipped
#: `ROUTE_EVIDENCE_DEFAULT` three routes carry a rate and the others
#: none, so without this order recommendations on those routes would
#: tie and fall back to the chain-and-residue string.
#:
#: Covalent geometry comes first: bond, angle, chirality, planarity and
#: Mogul outliers take priority over clashes and Ramachandran outliers.
#: A covalent outlier is a statement about the model's chemistry that
#: holds whatever the data is, while a clash or a Ramachandran outlier
#: at a disordered site can be an accurate description of weak density.
#: On one entry, every one of 32 conformations at its licensed contacts
#: sat below 1.0 sigma, so refitting them would have modelled nothing,
#: while its 15 report-flagged covalent rows include two on the ligand.
#: The classes after covalent geometry follow what a validation report
#: weighs: real-space fit and side-chain conformation before the
#: narrower classes.
#:
#: The entries are route names, which is what a recommendation carries,
#: and they are matched exactly. The names are keys of
#: `ROUTE_EVIDENCE_DEFAULT`.
CLASS_PRIORITY_WITHOUT_EVIDENCE = (
    "covalent_geometry",       # bond, angle, tau, idealise
    "link_angle",              # an inter-residue angle, same class
    "planarity",               # a planar group out of plane, same class
    "ca_hand",                 # the hand at CA, the fourth standard
    "ligand_hand",             # a ligand centre at the declared hand
    "real_space_refit",        # the largest class a report flags
    "coot_rsr",                # the same question, interactively refit
    "rotamer_ncs",             # side-chain conformation
    "rotamer_by_density",      # the same class, target chosen on
                               # this model's own map
    "declash",                 # the gated clash route
    "flip",                    # amide and histidine orientation
    "sidechain_truncation",    # removes rather than rebuilds
)


#: The subject of a recommendation: the protein, a ligand, or solvent.
#: The protein is corrected before a ligand, and the subject key sits
#: inside the phase key and outside every other key of the ranking.
#:
#: A ligand's pose is only meaningful against the pocket around it. If
#: the ligand is corrected first it is fitted against a protein that has
#: not been corrected yet, and correcting the protein afterwards moves
#: the pocket under a pose that was already accepted and is not
#: revisited. Settling the protein first settles the pocket before
#: anything is fitted into it.
#:
#: The key sits above the non-negotiable tier, because a non-negotiable
#: covalent correction on a ligand still waits for the protein: the
#: tier orders what kind of defect is corrected, and this key orders
#: whose.
#:
#: Ligand identity is not part of this ordering. A component whose code
#: is not in the dictionary cannot be refined or scored: it stops
#: `density-fitness` with `missing information for compound` naming
#: it, so the operation that identifies a component,
#: `ligand.identify_component`, is a precondition inside the loop:
#: `phases.phase_index` sorts its route ahead of every phase, and the
#: gate admits it in any phase because it moves no atom. Inside the loop
#: it reports an identity and recodes nothing (`CLAIMS_NOTHING`). The
#: end-to-end chain identifies every component before its baseline
#: report (`ligand.identify.identify_and_recode`) and recodes one only
#: where its coordinates are one current dictionary stereoisomer
#: exactly, so on that route the loop starts from the recoded copy.
#: `--improve` starts from the model as given, and the standalone
#: identification (`--identify`, with `--out-dir`) writes a recoded copy
#: as a separate step. This key governs only operations that move an
#: atom.
#:
#: The order is read from `orchestrate.phases`, which owns
#: `SUBJECT_ORDER`, so the ranking and the phase table use one
#: definition.
def _subject_order():
    from . import phases as _ph
    return _ph.SUBJECT_ORDER

#: Components that are neither protein nor a ligand of interest. A
#: water or an ion moves last, after the thing it coordinates.
_SOLVENT = frozenset({"HOH", "DOD", "WAT", "SOL"})


def _subject_of(row_or_rec, state=None) -> str:
    """Delegates to `orchestrate.phases`, the single definition."""
    from . import phases as _ph
    return _ph._subject_of(row_or_rec, state)


def _subject_rank(r: dict) -> int:
    """Delegates to `orchestrate.phases.subject_rank`."""
    from . import phases as _ph
    return _ph.subject_rank(r)


#: The declared hierarchy, which precedes the clearance rate: standard
#: geometry is corrected first, and the other classes follow where the
#: density supports a correction.
#:
#: The tier sits above the rate. The rate rule is that a measured route
#: outranks an unmeasured one. Against the shipped table that rule alone
#: would place `real_space_refit` second on a measured rate of `0.0`,
#: none cleared of those applied, above a part of standard geometry.
#:
#: These routes therefore come first whatever any rate says, and
#: evidence governs everything below them. A rate of `0.0` is still a
#: fact about a route and still orders it among its peers. It does not
#: displace a correction that holds regardless of the data.
#:
#: The tier is read from `orchestrate.phases`, which owns
#: `NON_NEGOTIABLE_ROUTES`, for the same reason as `SUBJECT_ORDER`.
def _non_negotiable_routes():
    from . import phases as _ph
    return _ph.NON_NEGOTIABLE_ROUTES


def _non_negotiable(r: dict) -> int:
    """`0` for a route in the non-negotiable tier.

    By route name, matched exactly, as in `_class_rank`: a substring
    test would match a route against names it is not among.
    """
    v = r.get("route")
    if isinstance(v, str) and v in _non_negotiable_routes():
        return 0
    return 1


def _phase_rank(r: dict) -> int:
    """Delegates to `orchestrate.phases.phase_index`, the one definition."""
    from . import phases as _ph
    return _ph.phase_index(r)


def _class_rank(r: dict) -> int:
    """Where this recommendation's route sits in the declared order.

    Exact match only, so that a route is ranked by its own entry in
    `CLASS_PRIORITY_WITHOUT_EVIDENCE` and a route absent from the tuple
    sorts after every route in it.
    """
    v = r.get("route")
    if isinstance(v, str) and v in CLASS_PRIORITY_WITHOUT_EVIDENCE:
        return CLASS_PRIORITY_WITHOUT_EVIDENCE.index(v)
    return len(CLASS_PRIORITY_WITHOUT_EVIDENCE)


def _rank(recommended: list, table: dict) -> list:
    """Sort the recommendations and attach `rank` and `rank_keys`.

    The keys, outermost first: the phase that owns the work, the
    subject, the non-negotiable tier, measured before unmeasured, the
    route's clearance rate, the declared class order for a row whose
    route has no rate, the within-route margin, and the site.

    Where a route has no measured rate the evidence keys tie, and the
    order would fall to the chain and residue string, which is
    arbitrary. The declared class priority breaks that tie, so the
    choice is a registered preference. It applies only to a row whose
    own rate is None, so a measured route still outranks it.
    """
    # The declared order is a tie-break within the unmeasured group and
    # is not switched on by a property of the whole list, so cross-route
    # order does not depend on which other rows are in the same call.
    # Three routes in the shipped `ROUTE_EVIDENCE_DEFAULT` carry a rate,
    # because `clearance_rate` reads `applied` and `cleared` and not
    # `tracked_artefact`: `covalent_geometry` 1.0, `real_space_refit`
    # 0.0, `pre_write_gate` 1.0.
    #
    # Within a tier the order is: measured before unmeasured, higher
    # rate first, and among rows whose rate is absent the declared
    # class order. A measured route therefore still outranks the
    # declared order, and the declared order decides where no rate
    # exists.
    def key(r):
        rate = clearance_rate(table, r.get("route"))
        margin = r.get("rank_within_route")
        return (
            # The phase that owns the work, outermost, so this order
            # and the order the gate admits work in are the same. The
            # gate leaves a phase when the top-ranked decision is not
            # owned by it and does not go back, so a disagreement
            # between this sort and the phase table would skip work.
            _phase_rank(r),
            # Whose defect. The protein is corrected before a ligand,
            # because a pose fitted into an uncorrected pocket is
            # accepted against a pocket that then moves, and nothing
            # revisits it.
            _subject_rank(r),
            # The declared hierarchy next. Standard geometry is
            # corrected before anything else, whatever a clearance
            # rate says, because a covalent outlier holds regardless
            # of the data while a clash or a poor fit at a disordered
            # site can be an accurate description of weak density.
            _non_negotiable(r),
            # Then evidence, within each tier.
            0 if rate is not None else 1,
            -(rate or 0.0),
            # Then the declared class order, where no rate exists.
            _class_rank(r) if rate is None else 0,
            -(margin if isinstance(margin, (int, float)) else 0.0),
            str(r.get("where")))
    out = sorted(recommended, key=key)
    for i, r in enumerate(out, 1):
        rate = clearance_rate(table, r.get("route"))
        row = table.get(r.get("route")) or {}
        r["rank"] = i
        r["rank_keys"] = {
            "route": r.get("route"),
            "route_clearance_rate": rate,
            # Four states. `clearance_rate` returns None when no route
            # is named, when the route is absent from the table, when
            # it applied nothing, and when it applied operations that
            # no instrument has judged. Each has its own sentence here:
            # in the table this module ships, `sidechain_truncation`
            # applied 151 with `cleared` None, which is awaiting
            # judgement and not a route that applied nothing.
            "route_clearance_rate_is": (
                f"{row.get('cleared')} of {row.get('applied')} APPLIED "
                f"operations, judged by {row.get('judged_by')}"
                + (f"; it was offered {row.get('offered')}"
                   if row.get("offered") is not None else "")
                if rate is not None else
                "NO ROUTE IS NAMED ON THIS RECOMMENDATION, so no "
                "clearance rate was looked up and nothing about any "
                "route's effect is stated here. Ranked below every "
                "measured route"
                if r.get("route") is None else
                f"NOT IN THE ROUTE TABLE: {r.get('route')!r} is absent "
                f"from the table this decision ranked by, so nothing "
                f"about it was looked up and nothing is established "
                f"either way. Ranked below every measured route, and "
                f"not as a zero"
                if not row else
                f"AWAITING JUDGEMENT: this route APPLIED "
                f"{row.get('applied')} operation(s) and no instrument "
                f"has judged them, so its effect is not established. An "
                f"absent judgement is not a failed one. Ranked below "
                f"every measured route, and not as a zero"
                if row.get("applied") else
                "UNMEASURED: this route applied nothing, so its effect "
                "has not been judged at all. Ranked below every measured "
                "route, and not as a zero"),
            "within_route_margin": r.get("rank_within_route"),
            "within_route_margin_is": (
                "the margin past this branch's own bar, as a multiple of "
                "that bar. Not comparable across routes")}
    return out


# =====================================================================
# THE JUSTIFICATIONS, RE-READ FROM THE RECORD
# =====================================================================

#: Comparisons this verifier can evaluate. A branch states a value, a
#: verb and a threshold. The value is re-read from the record and the
#: inequality itself is computed, so a row reading "2.0 abs >= 5.0" is
#: counted as failed. A verb that is not in this table is counted as
#: stated but not evaluated, and that count is printed beside the
#: verified one.
_COMPARISONS = {
    "==": lambda a, b: a == b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "abs >": lambda a, b: abs(a) > b,
    "abs >=": lambda a, b: abs(a) >= b,
    "abs <": lambda a, b: abs(a) < b,
    "abs <=": lambda a, b: abs(a) <= b,
}


def _evaluate(verb: str, value, threshold):
    """(holds, evaluated). Non-numeric operands are not evaluated, which
    is a different answer from a comparison that is false."""
    fn = _COMPARISONS.get(str(verb).strip())
    if fn is None:
        return None, False
    if isinstance(value, bool) or isinstance(threshold, bool):
        return (fn(value, threshold), True) if verb == "==" else (None, False)
    if not isinstance(value, (int, float)):
        return (fn(value, threshold), True) if verb == "==" else (None, False)
    if not isinstance(threshold, (int, float)):
        return None, False
    try:
        return bool(fn(value, threshold)), True
    except TypeError:
        return None, False


def verify_justifications(decision: dict, state: dict) -> dict:
    """Re-read every path a branch named and compare it with what it said.

    A justification is a path into the state record, so it can be
    resolved again. One that names a quantity this record does not
    hold, or that states a value the record does not hold, is counted
    as failed.

    Derived quantities carry `derived_from`, and each of those paths is
    resolved, so a derivation over a field the record does not have is
    reported even though the derived value itself has no path.

    A path containing `<` is a template naming a family of fields, and
    a quantity marked `(derived)` has no path of its own. Both are
    counted separately and not resolved, and the count is printed
    beside the verified one.
    """
    docs = {FROM_STATE: state,
            FROM_ROUTES: decision.get("ranking", {}).get(
                "route_evidence", {}),
            FROM_CATALOGUE: decision.get("operations_available", {})}
    checked = failed = templates = unresolved_derived = 0
    comparisons_evaluated = comparisons_not_evaluated = 0
    by_source: dict = {}
    problems = []
    for r in decision["recommended"] + decision["not_recommended"]:
        for f in r["fired_on"]:
            q = f["quantity"]
            src = f.get("source", FROM_STATE)
            doc = docs.get(src, state)
            for d in f.get("derived_from") or []:
                try:
                    _at(doc, d)
                except (PathAbsent, NotMeasured) as exc:
                    unresolved_derived += 1
                    problems.append({"branch": r["branch"], "path": d,
                                     "why": str(exc),
                                     "kind": "derived_from"})
            if "<" in q or "(derived)" in q:
                templates += 1
                continue
            verb = str(f.get("comparison") or "")
            by_source[src] = by_source.get(src, 0) + 1
            # A claim about an absence is checked too, so that a result
            # reporting what was not measured is verified like any
            # other.
            if verb.startswith(ABSENT_VERB):
                try:
                    _at(doc, q)
                except (PathAbsent, NotMeasured):
                    checked += 1
                    continue
                failed += 1
                problems.append({
                    "branch": r["branch"], "path": q,
                    "why": f"the branch says this is absent and the "
                           f"{src} holds it",
                    "kind": "claimed absent and present"})
                continue
            if verb.startswith(NO_ROW_VERB):
                try:
                    rows = _at(doc, q)
                except (PathAbsent, NotMeasured):
                    checked += 1
                    continue
                hit = [x for x in (rows or [])
                       if isinstance(x, dict) and x.get("where")
                       == f["threshold"]]
                if hit:
                    failed += 1
                    problems.append({
                        "branch": r["branch"], "path": q,
                        "why": f"the branch says this list holds no row "
                               f"for {f['threshold']!r} and it holds "
                               f"{len(hit)}",
                        "kind": "claimed absent and present"})
                else:
                    checked += 1
                continue
            if verb.startswith(HAS_ROW_VERB):
                try:
                    rows = _at(doc, q)
                except (PathAbsent, NotMeasured) as exc:
                    failed += 1
                    problems.append({
                        "branch": r["branch"], "path": q,
                        "why": f"the branch acts on a row in this list "
                               f"and the {src} has no such path: {exc}",
                        "kind": "unresolvable"})
                    continue
                hit = [x for x in (rows or [])
                       if isinstance(x, dict) and x.get("where")
                       == f["threshold"]]
                if hit:
                    checked += 1
                else:
                    failed += 1
                    problems.append({
                        "branch": r["branch"], "path": q,
                        "why": f"the branch acts on a row for "
                               f"{f['threshold']!r} and this list holds "
                               f"no such row, so the row it decided on "
                               f"is not in the record it cited",
                        "kind": "claimed present and absent"})
                continue
            if verb.startswith(NOT_MEASURED_VERB):
                try:
                    node = _at(doc, q, raw=True)
                except PathAbsent as exc:
                    failed += 1
                    problems.append({
                        "branch": r["branch"], "path": q,
                        "why": f"the branch says this is NOT MEASURED "
                               f"and the {src} has no such path: {exc}",
                        "kind": "unresolvable"})
                    continue
                if (isinstance(node, dict)
                        and node.get("status") == NOT_MEASURED_STATUS):
                    checked += 1
                    continue
                failed += 1
                problems.append({
                    "branch": r["branch"], "path": q,
                    "why": "the branch says this is NOT MEASURED and the "
                           "node does not say so",
                    "kind": "disagrees"})
                continue
            try:
                got = _at(doc, q)
            except (PathAbsent, NotMeasured) as exc:
                failed += 1
                problems.append({"branch": r["branch"], "path": q,
                                 "why": f"({src}) {exc}",
                                 "kind": "unresolvable"})
                continue
            checked += 1
            if not _same(got, f["value"]):
                failed += 1
                problems.append({
                    "branch": r["branch"], "path": q,
                    "why": f"the branch states {f['value']!r} and the "
                           f"{src} holds {got!r}",
                    "kind": "disagrees"})
                continue
            # And the comparison itself. Re-reading the value establishes
            # that the branch quoted the record correctly. It does not
            # establish that the inequality the branch asserted is true,
            # so the inequality is evaluated as well.
            holds, evaluated = _evaluate(verb, got, f.get("threshold"))
            if not evaluated:
                comparisons_not_evaluated += 1
                continue
            comparisons_evaluated += 1
            if not holds:
                failed += 1
                problems.append({
                    "branch": r["branch"], "path": q,
                    "why": f"the branch asserts {got!r} {verb} "
                           f"{f.get('threshold')!r} and that is false",
                    "kind": "false comparison"})
    return {"verified": checked, "failed": failed,
            "comparisons_evaluated": comparisons_evaluated,
            "comparisons_not_evaluated": comparisons_not_evaluated,
            "templates_not_resolved": templates,
            "derived_inputs_unresolvable": unresolved_derived,
            "by_source": by_source,
            "problems": problems,
            "what_this_does_not_check": (
                "whether the bar is the right bar, and whether the "
                "measurement in the record is correct. A comparison whose "
                "operands are not both numeric is counted under "
                "comparisons_not_evaluated rather than passed. It checks "
                "that "
                "every branch named a quantity one of these three "
                "documents holds, and quoted it as that document holds "
                "it. A path containing '<' names a family of fields "
                "rather than one and is counted separately, not "
                "verified")}


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            if a is None or b is None:
                return a is b
            if math.isnan(float(a)) and math.isnan(float(b)):
                return True
            return math.isclose(float(a), float(b), rel_tol=1e-9,
                                abs_tol=1e-12)
        except (TypeError, ValueError):
            return a == b
    return a == b


# =====================================================================
# RECORDING AN OVERRIDE
# =====================================================================

def record_override(decision: dict, *, chose, by: str, because: str,
                    at: str = "") -> dict:
    """An agent's choice, recorded against the tree's recommendation.

    Both are visible in the result and neither is edited. `chose` is the
    operation the agent will run, or None where the agent chose to do
    nothing. `departs_from_tree` is computed, not asserted, so an
    override cannot be recorded as agreement.

    The purpose is the later comparison. An override is a disagreement
    between a rule and a reader, and both halves are kept so that they
    can be measured against what the next validation report says.
    """
    if not because or not str(because).strip():
        raise PolicyError(
            "an override with no reasoning is not a record of anything. "
            "Say what the tree missed, or what it weighed wrongly")
    if not by or not str(by).strip():
        raise PolicyError("an override must name who made it")
    top = decision["recommended"][0] if decision["recommended"] else None
    tree_ops = [r.get("operation") for r in decision["recommended"]]
    # Both shapes are read, and the comparison is made in one
    # vocabulary. A recommendation names the operation by the function
    # that implements it, under `operation`. A decision in the shape
    # `driver.run` consumes names the catalogue id, under
    # `operation_id`, and `decide_next` carries both. The chosen name is
    # therefore compared against both names of the tree's first
    # recommendation, so that agreement is not recorded as a departure.
    if chose is not None and not isinstance(chose, dict):
        raise PolicyError(
            f"an override's `chose` is a decision or None, and this is "
            f"{type(chose).__name__}. Pass the decision, so the "
            f"operation and the site it names can be compared with the "
            f"tree's")
    chosen_op = None
    if isinstance(chose, dict):
        chosen_op = chose.get("operation") or chose.get("operation_id")
        if not chosen_op:
            raise PolicyError(
                f"an override names no operation: `chose` carries "
                f"{sorted(chose)!r} and neither `operation` nor "
                f"`operation_id` is among them. Without it, whether the "
                f"agent departed from the tree is not computable, and "
                f"recording a departure that was not measured is worse "
                f"than refusing")
    if chose is None:
        departs = bool(decision["recommended"])
        shape = ("the agent chose to do nothing. The tree recommended "
                 f"{len(decision['recommended'])} operation(s)")
    else:
        top_names = {top.get("operation"),
                     top.get("catalogue_id")} - {None} if top else set()
        departs = (top is None) or (chosen_op not in top_names) or (
            chose.get("where") != top.get("where"))
        shape = (f"the agent chose {chosen_op!r} at "
                 f"{chose.get('where')!r}; the tree's first "
                 f"recommendation was "
                 + (f"{top.get('operation')!r} ({top.get('catalogue_id')}) "
                    f"at {top.get('where')!r}" if top else "none"))
    return {
        "what_this_is": (
            "an agent's decision recorded beside the tree's "
            "recommendation, so the two can be compared against what "
            "happened"),
        "at": at or datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "by": by,
        "tree": {"recommended": decision["recommended"],
                 "not_recommended": decision["not_recommended"],
                 "empty_because": decision.get("empty_because"),
                 "ranking": decision["ranking"]["basis"],
                 "n_recommended": len(decision["recommended"]),
                 "operations_in_order": tree_ops},
        "override": {"chose": chose, "because": because},
        "departs_from_tree": departs,
        "comparison": shape,
        "what_would_settle_it": (
            "the next validation report, read by the quantities neither "
            "the tree nor the agent optimised: clashscore, rotamer "
            "outlier per cent and R-free"),
    }


# =====================================================================
# THE BRANCH IDS, READ OUT OF THIS FILE'S SOURCE
# =====================================================================

def declared_branch_ids(path: str = "") -> list:
    """Every branch id, parsed from the source rather than the registry.

    A registry walked at import time lists what registered. Parsing the
    source lists what was written, so a branch that exists and never
    registers, or registers under another name, is visible. The control
    requires the two lists to be equal and every member to be reached.
    """
    src = pathlib.Path(path or __file__).read_text()
    tree = ast.parse(src)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id == "branch" and node.args:
            a = node.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                out.append(a.value)
    return sorted(out)


def proposal_key(operation_id, where, kwargs, over=None) -> str:
    """The identity of a proposal: what it does, where, with what.

    Canonical and order independent, so two spellings of one proposal
    cannot produce two keys. Computed where the proposal is made and
    carried in the decision, so the reader of a history tests set
    membership on a string the writer wrote and does not reconstruct an
    identity from field names.

    All three parts are in it. The operation alone would mean that after
    one angle correction at B/79 no angle correction anywhere else in
    the structure could be proposed, because every row-scope branch
    carries the site it fired on. The operation and the site alone would
    collapse two edits to one residue that differ in their arguments:
    an operation list naming other atoms is a different move.

    The branch is not in it. Two branches can recommend the same
    operation at the same site with the same arguments, and running it
    twice because a different rule justified it would not advance the
    loop. The branch is provenance and is carried in the row beside
    this key.
    """
    parts = [str(operation_id), str(where or ""),
             sorted((str(k), json.dumps(v, sort_keys=True, default=repr))
                    for k, v in (kwargs or {}).items())]
    # The set a whole-set proposal was made over, where the branch
    # names one. A state-scope proposal carries no site and no
    # arguments, so without this its identity is the operation alone
    # and it could run once per log whatever the model became. With
    # it, a pass that changed the set is a different proposal and a
    # pass that changed nothing is the same one, which is what
    # saturation means. Absent, the key is byte for byte what it
    # WAS, so every key already written to a log still matches.
    if over is not None:
        parts.append(["over", json.dumps(over, sort_keys=True,
                                         default=repr)])
    return json.dumps(parts, sort_keys=True)


def _key_of_history_row(r) -> str:
    """One history row's proposal key, or a refusal.

    `driver.iterate` writes the operation under `row["decision"]`, and
    writes `row["operation"]` as a block of metadata about the callable,
    so the identity is taken from the decision block.

    A row with no recoverable identity raises. It is not skipped: the
    proposal a skipped row records would be made again every cycle and
    the loop would not advance.

    `proposal_key` as persisted by the writer is preferred over
    recomputing one. A row written by some other deciding caller carries
    no such field, and the key is then rebuilt from the row's own
    `operation_id`, `where` and `kwargs_given`. That rebuild is
    approximate for an argument the driver had to make serialisable on
    the way in, so it can propose again something already run. The
    persisted key is exact and is what `decide_next`'s own decisions
    carry.
    """
    d = (r or {}).get("decision")
    if not isinstance(d, dict):
        raise PolicyError(
            "a history row carrying no decision block names no "
            "operation, so it cannot be compared with a proposal. The "
            "row is not skipped, because a proposal compared with "
            "nothing is proposed again every cycle and the loop does "
            "not advance")
    persisted = d.get("proposal_key")
    if isinstance(persisted, str) and persisted:
        return persisted
    oid = d.get("operation_id")
    if not isinstance(oid, str) or not oid:
        raise PolicyError(
            f"a history row's decision block names no operation_id "
            f"(it carries {sorted(d)!r}), so what it records cannot be "
            f"identified and a proposal cannot be compared with it")
    return proposal_key(oid, d.get("where"), d.get("kwargs_given"))


#: The removal rule `S11` asks the water deletion for
#: (`refine.run.WATER_REMOVAL_RULES`).
WATER_REMOVAL_RULE = "report_flagged"


#: Why the report-flagged deletion of `S11` is proposed as two cycles,
#: waters first and crystallization additives after (`decide_next`).
SOLVENT_KINDS_JUDGED_APART = (
    "a water and an additive are separate claims about the model, and each "
    "is kept only where nothing guarded gets worse; judged in one cycle, a "
    "change in a guarded metric caused by one would roll back the other")


#: The most rounds of water placement one run makes under the strict
#: rule. Each round places into the map the last kept round left, as a
#: water picker's macro-cycles do; each is a cycle that writes.
WATER_PLACEMENT_ROUNDS_MAX = 5


def water_placement_rounds(rows: list | None) -> dict:
    """The next round of strict-rule water placement, or why there is none.

    Counts this run's rows of `refine.place_waters` made under a rule. A
    round that was not kept ends the placement, because the next round
    would place from the same map into the same model.
    """
    done = []
    for r in rows or []:
        d = (r or {}).get("decision") or {}
        if d.get("operation_id") == "refine.place_waters" and \
                (d.get("kwargs_given") or {}).get("rule"):
            done.append(r.get("outcome"))
    if done and done[-1] != "ACCEPTED":
        return {"next": None, "done": len(done),
                "stop": f"round {len(done)} was {done[-1]}, not kept"}
    if len(done) >= WATER_PLACEMENT_ROUNDS_MAX:
        return {"next": None, "done": len(done),
                "stop": f"{len(done)} rounds, the most one run makes"}
    return {"next": len(done) + 1, "done": len(done), "stop": None}


def emptied_water_sites(rows: list | None) -> list:
    """Positions of the waters this run removed in a kept cycle from a site
    the map recomputed without them showed empty (`vacated_sites`), so a
    placement does not refill them."""
    out = []
    for r in rows or []:
        if (r or {}).get("outcome") != "ACCEPTED":
            continue
        vs = r.get("vacated_sites")
        if not isinstance(vs, dict):
            continue
        for a in vs.get("assessed") or []:
            if a.get("state") == "unoccupied":
                out.extend([list(p) for p in (a.get("positions") or [])])
    return out


def residues_held_at_their_site(rows: list | None) -> list:
    """The waters and additives, as `chain/resnum`, that an earlier cycle
    of this run removed and found occupied, or could not assess, at their
    vacated site (`driver.vacated_water_sites`, the row's
    `vacated_sites.kept`), sorted. Every later deletion keeps them."""
    out = set()
    for r in rows or []:
        vs = (r or {}).get("vacated_sites")
        if isinstance(vs, dict):
            out.update(str(w) for w in (vs.get("kept") or []))
    return sorted(out)


def closed_operations(rows: list | None) -> dict:
    """The operations this run's history has closed, each with the cycle
    that closed it and why.

    `driver.iterate` names, on a row, every operation that cycle closes for
    the rest of the run (`closes_operations`): the operation itself where
    it refused for a reason that holds anywhere in the model (scope ROUTE)
    or raised naming no scope, every operation that reads the map where
    the run's evidence was refused twice, and a refinement whose
    standard-geometry count could not be made. A closed operation is not
    proposed again, so a refusal that would recur at every site costs one
    cycle and not one per site, and does not run the driver's refused-
    decision count up to its limit.
    """
    out: dict = {}
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        for oid in r.get("closes_operations") or []:
            out.setdefault(str(oid), {
                "closed_by_iteration": r.get("iteration"),
                "why": str(r.get("why") or "")[:300]})
    return out


#: The operations that correct a hand toward the declared component. A
#: kept cycle of one of them is what a follow-up refinement follows.
HAND_CORRECTION_OPERATIONS = ("protein.fix_ca_hand", "ligand.rebuild_hand")

#: The branch whose recommendation the follow-up refinement repeats, so the
#: follow-up is proposed only where the whole-model refinement's own
#: conditions hold on the model as it now stands.
FOLLOW_UP_OF_BRANCH = (
    "S12_refine_first_when_the_displacement_model_can_be_reproduced")


def follow_up_refinement(d: dict, rows: list | None, done: set) -> dict | None:
    """The one whole-model refinement proposed once a run has kept a hand
    correction and none is left to propose, or None.

    A hand correction refines coordinates only, so the atoms it moved carry
    the displacement parameters the model gave them at the wrong hand. Once
    a run has KEPT a hand correction (`HAND_CORRECTION_OPERATIONS`, outcome
    `driver.ACCEPTED`) and no hand correction is left to propose (none in
    `d["recommended"]` whose proposal is not in `done`), the whole-model
    refinement is proposed once more: `refine.refmac`, B factors and TLS as
    that operation refines them, every ligand and ion held in place as in
    the first phase, judged by the ordinary rule for a refinement. Its
    route is `phases.FOLLOW_UP_ROUTES[0]`, which the phases that run hand
    corrections admit on the whole model, and its identity carries the
    kept corrections it follows, so it is not the first phase's
    proposal.

    Proposed at most once per run. Proposed only where `d` itself
    recommends the whole-model refinement (`FOLLOW_UP_OF_BRANCH`) on the
    current state: where that branch rules a refinement out, its reason
    stands and no follow-up is proposed.

    ON NOTHING: no kept hand correction, a follow-up already in `rows`, a
    hand correction still to propose, or no recommendation of the
    whole-model refinement: None.
    """
    from . import phases as _ph
    from .driver import ACCEPTED as _kept
    route = _ph.FOLLOW_UP_ROUTES[0]
    hist = [r for r in rows or [] if isinstance(r, dict)
            and isinstance(r.get("decision"), dict)]
    if any(r["decision"].get("route") == route for r in hist):
        return None
    if "refine.refmac" in closed_operations(rows):
        return None
    kept = [r for r in hist
            if r["decision"].get("operation_id") in HAND_CORRECTION_OPERATIONS
            and r.get("outcome") == _kept]
    if not kept:
        return None
    recs = d.get("recommended") or []
    for rec in recs:
        if rec.get("catalogue_id") not in HAND_CORRECTION_OPERATIONS:
            continue
        key = proposal_key(rec.get("catalogue_id"), rec.get("where"),
                           dict(rec.get("kwargs") or {}),
                           over=rec.get("proposal_over"))
        if key not in done:
            return None
    base = next((rec for rec in recs
                 if rec.get("branch") == FOLLOW_UP_OF_BRANCH
                 and rec.get("catalogue_id") == "refine.refmac"), None)
    if base is None:
        return None
    follows = sorted(
        f"{r['decision'].get('operation_id')} at "
        f"{r['decision'].get('where')}, cycle {r.get('iteration')}"
        for r in kept)
    args = dict(base.get("kwargs") or {})
    key = proposal_key("refine.refmac", None, args,
                       over={"follows_kept_hand_corrections": follows})
    if key in done:
        return None
    return {"operation_id": "refine.refmac",
            "kwargs": args,
            "where": None,
            "proposal_key": key,
            "chosen_by": "depverdict.orchestrate.policy.follow_up_refinement",
            "operation": base.get("operation"),
            "branch": base.get("branch"),
            "because": (
                "the follow-up whole-model refinement, proposed once, "
                "after a hand correction was kept and with none left to "
                "propose (" + "; ".join(follows)
                + "). A hand correction refines coordinates only, so the "
                "atoms it moved carry the displacement parameters the "
                "model gave them at the wrong hand; this refines B factors "
                "and TLS as the whole-model refinement does, and is kept "
                "only under the rule for a refinement. "
                + str(base.get("because") or "")),
            "fired_on": base.get("fired_on"),
            "route": route,
            "rank_within_route": None,
            "follows_kept_hand_corrections": follows,
            "skipped_above": []}


def decide_next(state: dict, rows: list | None = None) -> dict | None:
    """The one operation to run next, in the shape `driver.run` expects.

    `decide` answers "what does this state imply", ranked and with
    everything it ruled out. `driver.run` asks a different question once
    per cycle, "which operation runs now", and calls its `choose` with
    `(state, rows_so_far)` expecting back an `operation_id` and its
    `kwargs`. This is the adapter, and it is the only place that
    converts a ranking into a choice.

    It translates the name. A recommendation names the operation by the
    function that implements it, which is what a reader of the record
    looks for. The driver resolves a catalogue id, and one function may
    have several, differing in the sub-operation and therefore in what
    the cycle asserts. The branch names the id it means and this checks
    it against the catalogue, including that the catalogue's row calls
    the same module and function the policy's own operation table
    names. A mismatch raises here, naming the branch.

    Returns None where nothing is left to propose: the tree recommends
    nothing, or everything it recommends has already been run in this
    log. Called through `chooser()`, `driver.run` reads that as the end
    of this policy, `routes_exhausted`; called directly, as the caller
    stopping.

    Raises where a recommendation cannot be driven and nothing else can
    be. Returning None there would be recorded as the caller proposing
    no further operation, which is a statement about the structure,
    whereas the tree proposed work and this adapter could not execute
    it. The message names every recommendation and why each was
    refused.

    A recommendation that names no operation is skipped, since it
    describes an action for a person to take.

    A recommendation that lacks a required argument is skipped and
    recorded. An argument is missing when the catalogue requires it and
    neither the recommendation nor the driver supplies it. The next
    recommendation down is proposed, and `skipped_above` in the returned
    decision carries each skipped one with the reason, so a log row
    does not imply the tree's first choice was run.

    An operation already run in this log is not proposed again, keyed
    on `proposal_key`: the operation, the site and the arguments.

    The history is this run's. `driver.run` passes the rows of the run
    in hand, so a second run into the same directory proposes again
    what the first did. `cycle.register` permits a second run under the
    same criteria.
    """
    d = decide(state)
    done = {_key_of_history_row(r) for r in (rows or [])}
    closed = closed_operations(rows)
    try:
        _cat = importlib.import_module("depverdict.orchestrate.catalogue")
        _drv = importlib.import_module("depverdict.orchestrate.driver")
    except Exception as exc:                                # noqa: BLE001
        raise PolicyError(
            f"the catalogue and the driver are what a recommendation is "
            f"translated into and neither could be imported "
            f"({type(exc).__name__}: {exc}), so no decision was made. "
            f"This module itself imports nothing from the package; the "
            f"adapter to the driver necessarily does") from exc
    driver_supplies = set(getattr(_drv, "DRIVER_SUPPLIES", ()))

    # The follow-up whole-model refinement, once, when a hand correction
    # has been kept and none is left to propose. It is ahead of the ranking
    # because it is due at that point in the run whatever else is ranked.
    _follow = follow_up_refinement(d, rows, done)
    if _follow is not None:
        return _follow

    skipped, refused, already_run = [], [], []
    for rec in d.get("recommended") or []:
        op = rec.get("operation")
        if not op:
            continue
        oid = rec.get("catalogue_id")
        if not oid:
            raise PolicyError(
                f"branch {rec.get('branch')!r} recommends {op!r} and "
                f"names no catalogue id, so the driver has nothing to "
                f"resolve")
        if oid in closed:
            # Closed for the rest of the run by an earlier cycle. Counted
            # with the routes already run: the tree finishing its work
            # and the tree being blocked are told apart below, and a
            # closed route is the first.
            already_run.append(f"{rec.get('branch')} ({oid}, closed at "
                               f"cycle {closed[oid]['closed_by_iteration']})")
            continue
        try:
            record = _cat.operation(oid)
        except KeyError as exc:
            raise PolicyError(
                f"branch {rec.get('branch')!r} recommends {op!r} as "
                f"catalogue id {oid!r}, which the catalogue does not "
                f"carry. `catalogue.index()` lists what can be chosen") \
                from exc
        call = record.get("call") or {}
        # A definitional check. The policy's own table names the
        # function that implements the operation, and the catalogue
        # names the callable behind the id. These are two independent
        # declarations of one fact, so they are compared: a renamed
        # function or a re-pointed catalogue row is a refusal here and
        # not a cycle logged under the wrong claim.
        declared = _OPERATION.get(op)
        if declared is not None and (
                call.get("module") != declared.module
                or call.get("function") != declared.func):
            raise PolicyError(
                f"branch {rec.get('branch')!r} recommends {op!r}, which "
                f"this module's table implements as "
                f"{declared.module}.{declared.func}, as catalogue id "
                f"{oid!r}, whose record calls "
                f"{call.get('module')}.{call.get('function')}. The two "
                f"name different callables and the cycle would be logged "
                f"under a claim it does not make")
        args = dict(rec.get("kwargs") or {})
        # WATER PLACEMENT IN ROUNDS, under the strict rule only. Each round
        # is its own proposal, numbered, so a kept round can be followed by
        # another on the map that round left; a round that was not kept
        # (rolled back, declined, refused) ends the placement, and so does
        # `WATER_PLACEMENT_ROUNDS_MAX`. Every round avoids the sites of
        # waters this run removed from a site found empty.
        if oid == "refine.place_waters" and args.get("rule"):
            _rounds = water_placement_rounds(rows)
            if _rounds["stop"]:
                already_run.append(f"{rec.get('branch')} ({oid}: "
                                   f"{_rounds['stop']})")
                continue
            args["placement_round"] = _rounds["next"]
            _avoid = emptied_water_sites(rows)
            if _avoid:
                args["avoid_sites"] = _avoid
        # A water whose vacated site an earlier cycle found occupied is
        # kept by every later deletion, so the proposal carries them and
        # a deletion without them is a different proposal.
        variants = [args]
        if oid == "solvent.prune" and \
                args.get("removal_rule") == WATER_REMOVAL_RULE:
            _held = residues_held_at_their_site(rows)
            if _held:
                args["keep_residues"] = _held
            # WATERS AND ADDITIVES ARE JUDGED IN SEPARATE CYCLES. A
            # deletion is kept only where nothing guarded gets worse, and
            # one cycle removing both would roll back a water whose site is
            # empty because an additive's removal moved a guarded metric,
            # or the reverse. The waters are proposed first and the
            # additives after, each a proposal of its own
            # (`SOLVENT_KINDS_JUDGED_APART`).
            if args.get("remove_additives"):
                variants = [{**args, "remove_additives": False},
                            {**args, "remove_waters": False}]
        # Arguments the driver owns and arguments it can build are both
        # accounted for. `DRIVER_SUPPLIES` is the first. `operations` is
        # the second, built from the state's own outlier rows by the
        # function that owns those rules.
        _buildable = set(getattr(_drv, "DRIVER_CAN_BUILD", ()))
        # And arguments the driver fills from the run's own inputs.
        # `mtz` is required by the whole-model refinement and filled by
        # the driver with the run's reflections.
        _filled = set(getattr(_drv, "DRIVER_FILLS_FROM_THE_RUN", ()))
        missing = [k for k in (call.get("required") or [])
                   if k not in args and k not in driver_supplies
                   and k not in _buildable and k not in _filled]
        # A recommendation is skipped only for a missing required
        # argument. `arguments_not_built_because` alone is not a skip:
        # `missing` already accounts for what the driver supplies, and
        # `operations` is among those, built by `geometry.fix.propose`
        # from the state's own outlier rows. Where the driver cannot
        # build an argument, the driver refuses with its own reason.
        if missing:
            skipped.append({
                "branch": rec.get("branch"), "operation": op,
                "catalogue_id": oid, "where": rec.get("where"),
                "missing_arguments": missing,
                "why": rec.get("arguments_not_built_because")
                or (f"the recommendation supplies none of "
                    f"{', '.join(missing)}, which {oid} requires and the "
                    f"driver does not own")})
            refused.append(f"{rec.get('branch')} ({oid}): "
                           + str(skipped[-1]["why"]))
            continue
        key = None
        for _v in variants:
            _k = proposal_key(oid, rec.get("where"), _v,
                              over=rec.get("proposal_over"))
            if _k not in done:
                args, key = _v, _k
                break
        if key is None:
            # Counted, not discarded. This separates the tree having
            # finished from the tree being blocked, and the refusal
            # message below depends on which it is: one recommendation
            # that can never be driven is enough to make `refused`
            # non-empty.
            already_run.append(f"{rec.get('branch')} ({oid})")
            continue
        return {"operation_id": oid,
                "kwargs": args,
                "where": rec.get("where"),
                "proposal_key": key,
                # Named here, because `iterate` defaults this field to a
                # string saying the caller stated nothing, and the
                # readable log prints it.
                "chosen_by": "depverdict.orchestrate.policy.decide_next",
                # Carried so the driver's own log says why this ran, in
                # the policy's words.
                "operation": op,
                "branch": rec.get("branch"),
                "because": rec.get("because"),
                "fired_on": rec.get("fired_on"),
                "route": rec.get("route"),
                "rank_within_route": rec.get("rank_within_route"),
                "skipped_above": skipped}
    # Two reasons for proposing nothing, with different answers. If
    # anything was passed over because it has already run, the tree has
    # finished what it can run and None is returned, which `driver.run`
    # records as the end of this policy where it is called through
    # `chooser()`, with its run record, stop reason and summary. Only a cycle in which nothing was drivable is
    # blocked, and that raises.
    if refused and not already_run:
        raise PolicyError(
            "every operation this tree recommends was refused by the "
            "adapter, so nothing was proposed and nothing was run. This "
            "is not the tree finishing: it recommended work that could "
            "not be executed from this state record. "
            + " | ".join(refused))
    return None


#: The stop a `chooser()` declares for its own silence. It is a key of
#: `refine.cycle.CRITERIA["stop_when"]`, and `driver.ROUTES_EXHAUSTED`
#: carries the same string.
STOPS_WITH = "routes_exhausted"


def chooser():
    """`decide_next` as the deciding caller of `driver.run`, with its end
    declared.

    Returns a callable taking `(state, rows)` that carries two attributes
    the driver reads. `stops_with` names the stop its None means,
    `routes_exhausted`: the end of this policy, which is a completed run,
    rather than `caller_stopped`, which is kept for a caller that decides
    for itself. `why` records, the first time `decide_next` returns None,
    why nothing was proposed, from `decide`'s own record: its
    `empty_because` where the tree recommended nothing, otherwise a
    sentence saying that each recommendation was already run in this log
    or supplies no arguments the driver could resolve.

    The command line, the server and the end-to-end chain take their
    chooser from here, so the three report one stop reason and one
    explanation for the same run.
    """
    why: dict = {}

    def choose(state, rows):
        d = decide_next(state, rows)
        if d is None and not why:
            try:
                full = decide(state)
                recs = full.get("recommended") or []
                # `empty_because` is set only when nothing was
                # recommended. Where the tree did recommend and every
                # recommendation was already run or cannot be driven,
                # the reason is composed here.
                why["because"] = full.get("empty_because") or (
                    f"{len(recs)} operation(s) are recommended and none "
                    f"was proposed for this cycle: each was either "
                    f"already run in this log or supplies no arguments "
                    f"the driver could resolve. `recommended` and each "
                    f"row's `arguments_not_built_because` say which, and "
                    f"this is not a statement that nothing needs doing")
                why["coverage"] = full.get("coverage")
            except Exception:                            # noqa: BLE001
                why["because"] = (
                    "the policy could not say why, so this run "
                    "establishes nothing about whether an operation was "
                    "available")
        return d

    choose.why = why
    choose.stops_with = STOPS_WITH
    return choose
