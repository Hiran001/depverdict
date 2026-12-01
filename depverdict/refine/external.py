#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Correct a flagged angle against the standard that flagged it.

The problem. A validation report scores bond angles against its own
conformation-dependent reference. REFMAC refines against the CCP4
monomer library, whose standard deviations are wider and whose targets
differ by up to several degrees. So an angle can be an outlier to the
report and unremarkable to the refinement, and then no amount of X-ray
weight corrects it: the geometry term is already satisfied.

A per-operation rotation does not solve it. The rotation route in
`geometry.fix` moves one component's bond graph rigidly onto the
library's ideal, so a single atom is moved to a new position and the
density is asked whether that atom belongs there. On a model whose
atoms cannot move individually it declines nearly everything, which is
correct and leaves the flags in place.

What this route does. It supplies the report's own target and standard
deviation for the flagged angle as an external restraint, and refines.
The refinement then moves many atoms cooperatively toward that target,
so no single atom is dragged. The number restrained is the archive's own
figure, so the result cannot be read as refining toward a standard of
this package's choosing.

The registered criteria, fixed before a run:

  P1  The result. Every restrained angle lands below the report's own
      outlier bar, measured against the report's own mean and sigma.
      That is arithmetic on the archive's two published figures and the
      angle this run produced, not a reimplementation of the archive's
      scoring.
  P2  The mechanism. The external restraint is what corrects the angle,
      and not the extra freedom the residues were given. A control arm
      refines the same residues with the same weights and no external
      restraint. If the control also corrects them, the restraint is
      not what worked, whatever P1 says. The mechanism test is a
      separate arm so that it can contradict the result.
  P3  The gate. Bond and planarity outlier counts must not rise, R-free
      must not rise, and the total of validation outliers must not
      rise. Any of these that could not be measured fails the gate.
      Chirality is not evaluated by the measure the gate reads. An arm
      failing the gate does not ship whatever it did for the angles,
      and the gate is applied identically to both arms.
  P4  The collateral. The total angle-outlier count over every angle
      restraint in the model, not only the flagged ones, must not rise.
      A correction that clears two flagged angles and creates two
      others has achieved nothing.
  C1  The control on the keyword. REFMAC's own External column must
      equal the number of restraints sent. Several restraint syntaxes
      are accepted by that program without a message, so its count is
      the only evidence that anything was imposed. A missing table is
      UNDECIDED and not zero.

Which arm ships. The simplest arm that meets the gate and clears every
restrained angle. The control imposes no external restraint, so if it
does both the restrained arm's extra machinery buys nothing and shipping
it would attribute the correction to a mechanism that was not required.

Scales. P1 is on the report's scale, exactly, for the angles the report
named. P4 and the geometry half of P3 are on the restraint library's
scale, which is a proxy for the archive's: the library's standard
deviations are wider, so its counts are lower and a rise in the
archive's count could hide inside a flat one here. The record states
this on every run.

Scope. A result here does not establish that the next validation report
will agree. P1 is the best available local prediction of it and a
re-refinement by the depositor moves the atoms again. Only a returned
report settles it, and the record says so.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil

import gemmi

from ..geometry import library as _library
from ..safety import ReadOnlyGuard
from . import refmac

#: The |Z|, on the report's own mean and sigma, at or above which a wwPDB
#: report lists a standard-geometry outlier. Imported rather than copied
#: where the package already states it.
try:                                                        # pragma: no cover
    from ..geometry.fix import REPORT_OUTLIER_Z
except Exception:                                           # pragma: no cover
    REPORT_OUTLIER_Z = 5.0

def _the_one_bar(rows: list):
    """The bar every row was judged against, or None where they differ."""
    bars = {r.get("bar") for r in (rows or [])}
    if not bars:
        return float(REPORT_OUTLIER_Z)
    return bars.pop() if len(bars) == 1 else None


def bar_of(target: dict) -> float:
    """The |Z| at or above which this target is an outlier.

    The target's own bar where it states one. A report does not score
    every angle against one bar: a polymer residue's angle is listed at
    |Z| 5 and a ligand's, scored against small-molecule geometry, at
    |Z| 2. A caller that selects a row as "still past the report's bar"
    uses that row's bar, and the same bar is applied here, so that a
    ligand angle at |Z| 2.14 is not judged already cleared against 5.

    The default is the polymer bar, for a target that states none.
    """
    b = (target or {}).get("bar")
    try:
        b = float(b)
    except (TypeError, ValueError):
        return float(REPORT_OUTLIER_Z)
    return b if b > 0 else float(REPORT_OUTLIER_Z)


#: REFMAC's own table of restraint counts. The second column is the
#: external count, which is the only evidence that a keyword was taken.
_EXTERNAL_ANGLES = re.compile(r"^\s*Angles:\s+(\d+)\s+(\d+)\s+(\d+)\s*$")


class ExternalRestraintError(RuntimeError):
    """The route cannot proceed, with the reason."""


def restraint_lines(targets: list, *, sigma: float | None = None) -> dict:
    """REFMAC `exte angl` keywords for each target, and what was skipped.

    A target is a dict carrying `chain`, `seqid`, `atoms` (three names),
    `report_mean` and `report_stdev`, which is the shape
    `geometry.fix.targets_from_report` produces from a validation
    report's own rows.

    The value and sigma restrained are the report's, not the library's.
    Passing `sigma` overrides the report's for every target and is
    recorded as an override, because a restraint tighter than the
    archive's own spread asserts more than the archive does.

    A target with no report figures is skipped and counted, and is
    never given a library value instead: the number restrained by this
    route is the archive's own, and a library value would be a
    different claim.

    All three atoms are taken as being in one residue. An angle spanning
    a peptide bond is skipped with that reason, because the keyword
    written here names one residue for all three atoms and REFMAC would
    accept a wrong restraint without a message. A target carrying an
    insertion code is skipped as well, because the keyword names a
    residue by number alone.
    """
    lines, skipped, sent = [], [], []
    for t in targets or []:
        atoms = [str(a).strip() for a in (t.get("atoms") or [])]
        where = "%s/%s" % (t.get("chain"), t.get("seqid"))
        if len(atoms) != 3:
            skipped.append({"where": where, "why": "not_three_atoms",
                            "detail": "an angle restraint needs three "
                                      "atom names, got %r" % (atoms,)})
            continue
        if t.get("spans_a_peptide_bond") or _library.spans_a_peptide_bond(
                atoms, t.get("link")):
            skipped.append({"where": where, "why": "spans_a_peptide_bond",
                            "detail": "the keyword written here names one "
                                      "residue for all three atoms, so a "
                                      "link angle would be restrained at "
                                      "the wrong pair and REFMAC would "
                                      "accept it in silence"})
            continue
        mean, sd = t.get("report_mean"), t.get("report_stdev")
        if mean is None or not sd:
            skipped.append({"where": where, "why": "no_report_figures",
                            "detail": "this route restrains the report's "
                                      "own target and sigma and this row "
                                      "states none; a library value would "
                                      "be a different claim"})
            continue
        if str(t.get("icode") or "").strip():
            skipped.append({"where": where, "why": "has_an_insertion_code",
                            "detail": "the keyword written here names a "
                                      "residue by number alone, so a "
                                      "residue carrying an insertion code "
                                      "cannot be told from its neighbour "
                                      "and REFMAC would restrain whichever "
                                      "it resolved first"})
            continue
        use_sd = float(sigma) if sigma else float(sd)
        a, b, c = atoms
        ch, num = t.get("chain"), t.get("seqid")
        sent.append(t)
        lines.append(
            "exte angl firs chai %s resi %s atom %s "
            "next chai %s resi %s atom %s "
            "next chai %s resi %s atom %s "
            "valu %s sigm %s" % (ch, num, a, ch, num, b, ch, num, c,
                                 mean, use_sd))
    return {
        "lines": lines,
        "n_sent": len(lines),
        # The targets sent, so that what the route is scored on is what
        # the route acted on. A target this function skipped cannot
        # clear, so scoring the whole input list would stop either arm
        # from shipping on one skipped row.
        "sent": sent,
        "skipped": skipped,
        "sigma_override": float(sigma) if sigma else None,
        "what_is_restrained": (
            "the report's own target and standard deviation for each "
            "angle it flagged. The number is the archive's, so the "
            "result cannot be read as refining toward a standard this "
            "package chose"),
    }


def imposed_count(log_path) -> dict:
    """REFMAC's own count of external angle restraints, or UNDECIDED.

    C1. Several restraint syntaxes are accepted by REFMAC without a
    message, so its own table is the only evidence that a keyword was
    taken. A log with no such table is UNDECIDED, never zero: a build
    that does not print it would otherwise read as having imposed
    nothing, which is a different claim.
    """
    p = pathlib.Path(log_path)
    if not p.exists():
        return {"status": "UNDECIDED", "value": None,
                "why": "no log at %s, so nothing says what was imposed" % p}
    for line in p.read_text(errors="replace").splitlines():
        m = _EXTERNAL_ANGLES.match(line)
        if m:
            return {"status": "MEASURED", "value": int(m.group(2)),
                    "read_from": "REFMAC's restraint table, Angles row, "
                                 "external column"}
    return {"status": "UNDECIDED", "value": None,
            "why": "this log prints no restraint table, so whether the "
                   "keywords were taken is not established. It is NOT "
                   "zero: zero would be a measurement"}


def measure_angle(model: str, chain: str, seqid, atoms, icode="") -> dict:
    """One angle's value in a model, in degrees, or why it was not read.

    An atom is matched by name, never by position or by type, and a
    missing one makes the angle not measured, with the reason: a lookup
    that falls through to a default would measure a different angle and
    report it as this one.
    """
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    want = [str(a).strip() for a in atoms]
    ic = str(icode or "").strip()
    for ch in st[0]:
        if ch.name != str(chain):
            continue
        # A residue number is not an identity where insertion codes are
        # used: 52 and 52A are different residues and taking the first
        # match measures whichever the file happens to list first. With
        # no code given the number must be unambiguous, and an ambiguous
        # one is reported rather than resolved.
        same = [r for r in ch if r.seqid.num == int(seqid)]
        if not ic and len(same) > 1:
            return {"measured": False,
                    "why": "chain %s has %d residues numbered %s, with "
                           "insertion codes %s, and no code was given, so "
                           "which one this angle belongs to is not decided"
                           % (chain, len(same), seqid,
                              ", ".join(repr((r.seqid.icode or "").strip())
                                        for r in same))}
        for res in same:
            if ic and (res.seqid.icode or "").strip() != ic:
                continue
            pos = []
            for n in want:
                at = next((a for a in res if a.name.strip() == n), None)
                if at is None:
                    return {"measured": False,
                            "why": "no atom %s in %s/%s %s"
                                   % (n, chain, seqid, res.name)}
                pos.append(at.pos)
            return {"measured": True,
                    "value": gemmi.calculate_angle(*pos) * 180.0 / 3.14159265358979,
                    "resname": res.name}
    return {"measured": False,
            "why": "no residue %s/%s%s in %s"
                   % (chain, seqid, ic, model)}


def z_against_report(observed, mean, sd):
    """The report's own Z for a value it would score. None where it cannot."""
    if observed is None or mean is None or not sd:
        return None
    return (float(observed) - float(mean)) / float(sd)


def _restraint_identity(row: dict) -> str:
    """One name for one restraint, so before and after can be matched.

    The outer atoms are a set and not an order. A bond's two atoms, an
    angle's two outer atoms and a plane's atom list may each be written
    either way round, so each is canonicalised here. An angle's vertex
    stays where it is, because permuting it names a different angle.

    The conformation is part of the identity: two alternatives of one
    atom are different atoms and their restraints are different
    restraints.
    """
    kind = row.get("kind")
    atoms = [str(a) for a in (row.get("atoms") or [])]
    if kind == "angle" and len(atoms) == 3:
        a, v, b = atoms
        names = ",".join([min(a, b), v, max(a, b)])
    else:
        names = ",".join(sorted(atoms))
    return "%s|%s/%s%s|%s|%s|%s" % (
        kind, row.get("chain"), row.get("seqid"),
        (row.get("icode") or ""), (row.get("altloc") or ""),
        row.get("comp"), names)


def _library_counts(model: str) -> dict:
    """Outlier counts on the restraint library's scale, which is a proxy.

    The library's standard deviations are wider than the archive's, so
    these counts are lower than a report's and a rise in the archive's
    could hide inside a flat one here. Stated on every record that
    carries them.

    Every evaluable restraint's z is returned beside the counts, keyed
    by identity, so a rise in a count can be told from the size of the
    move that caused it. A count is the number of restraints past a
    fixed bar, and five bonds each half a sigma worse report identically
    to one bond breaking by five sigma.
    """
    from ..geometry import measure as _measure
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    m = _measure.measure(st)
    counts = m.get("counts") or {}
    out = {}
    for kind in ("bond", "angle", "plane"):
        v = counts.get("%s_outliers" % kind)
        if v is not None:
            out[kind] = v
    # Chirality is not in this measure. It is named here as unmeasured,
    # and the gate reports it as not evaluated, so that its absence is
    # not read as "did not rise".
    out["chirality"] = None
    out["chirality_not_measured_because"] = (
        "depverdict.geometry.measure reports bond, angle and plane "
        "outliers and does not evaluate chiral volumes, so nothing here "
        "establishes that chirality did not worsen")
    out["scale"] = ("the CCP4 monomer library, which is a PROXY for the "
                    "archive's reference and reads lower than it")
    per = {}
    for r in (m.get("all_restraints") or []):
        if r.get("z") is None:
            continue
        per[_restraint_identity(r)] = {
            "z": r["z"], "kind": r.get("kind"),
            "where": "%s/%s" % (r.get("chain"), r.get("seqid")),
            "comp": r.get("comp"), "atoms": r.get("atoms")}
    out["per_restraint"] = per
    out["restraints_evaluated"] = m.get("restraints_evaluated")
    return out


def _without_members(counts: dict) -> dict:
    """The counts without the per-restraint map, for the record.

    The map carries one entry per evaluable restraint, which is tens of
    thousands on a protein, and the record is read by people. The count
    of them stays, so a reader can see the comparison had members.
    """
    out = {k: v for k, v in (counts or {}).items() if k != "per_restraint"}
    out["per_restraint_members"] = len((counts or {}).get(
        "per_restraint") or {})
    out["per_restraint_note"] = (
        "the per-restraint z values were measured and are summarised in "
        "the gate's magnitude block rather than listed here")
    return out


def _per_member_change(before: dict, after: dict, kind: str) -> dict:
    """The worst single restraint's change of that kind, beside the count.

    A gate's verdict here is the number of restraints past the library's
    fixed bar. A count alone ("bond outliers rose, 1 to 6") cannot tell
    five bonds that were already at the line each drifting half a sigma
    from one bond breaking outright, and those two call for opposite
    decisions.

    Matched members only, and the unmatched are counted rather than
    assumed harmless. A restraint evaluable in one model and not the
    other has no pair, so no change exists for it.

    Two quantities are returned, because they answer different questions
    and can be different restraints. A count can rise because several
    bonds cross the bar, each landing just past it, while the largest
    single change belongs to another bond that crosses nothing: in one
    measured refinement, a bond that went from `0.28` to `1.42`. A
    refusal is about the crossers, so `crossed` carries them and the one
    furthest past the bar, while `worst` carries the largest change of
    any matched member, which shows a large move that a flat count
    hides.

    The bar is read from the measurement, not restated here, so a
    restraint counts as having crossed exactly when the measurement
    would count it as an outlier.

    With no per-member data the result is UNDECIDED, never a change of
    zero. Zero reads as "nothing moved", which an absent measurement
    does not establish.

    Positive is worse: abs(z_after) - abs(z_before), because a
    deviation is worse the further it sits from the ideal in either
    direction, so a sign flip through zero is not an improvement.

    The precision is the measurement's. `geometry.measure` rounds every
    z to `0.01` where it builds the row, and nothing downstream can
    recover the unrounded value, so a change of `0.01` here cannot be
    told from that rounding. The counts of worsened and improved members
    are taken past that precision and the members inside it are counted
    as unchanged, rather than being split by a difference the
    instrument cannot resolve.
    """
    precision = 0.01
    pb = (before or {}).get("per_restraint")
    pa = (after or {}).get("per_restraint")
    if not pb or not pa:
        return {"status": "UNDECIDED", "worst": None,
                "why": ("no per-restraint z was supplied for %s, so the "
                        "size of any change is NOT MEASURED. This is not "
                        "a change of zero" % kind)}
    kb = {k: v for k, v in pb.items() if v.get("kind") == kind}
    ka = {k: v for k, v in pa.items() if v.get("kind") == kind}
    shared = set(kb) & set(ka)
    if not shared:
        return {"status": "UNDECIDED", "worst": None,
                "n_only_before": len(set(kb) - set(ka)),
                "n_only_after": len(set(ka) - set(kb)),
                "why": ("no %s restraint is evaluable in both models, so "
                        "no change could be computed. This is not a "
                        "change of zero" % kind)}
    rows = []
    for k in shared:
        zb, za = kb[k]["z"], ka[k]["z"]
        rows.append((abs(za) - abs(zb), k, zb, za))
    rows.sort(key=lambda r: -r[0])
    change, key, zb, za = rows[0]
    m = ka[key]

    def _row(k, zb, za):
        mm = ka[k]
        return {"where": mm.get("where"), "comp": mm.get("comp"),
                "atoms": mm.get("atoms"), "z_before": round(zb, 3),
                "z_after": round(za, 3),
                "change": round(abs(za) - abs(zb), 3)}

    crossed = [_row(k, b, a) for _c, k, b, a in rows
               if _is_outlier(a, kind) and not _is_outlier(b, kind)]
    crossed.sort(key=lambda r: -abs(r["z_after"]))
    left = [_row(k, b, a) for _c, k, b, a in rows
            if _is_outlier(b, kind) and not _is_outlier(a, kind)]
    return {
        "status": "MEASURED",
        "n_matched": len(shared),
        "crossed": crossed,
        "n_crossed": len(crossed),
        "n_came_back": len(left),
        "bar": _bar(kind),
        "crossed_note": (
            "the restraints that were within the bar before and past it "
            "after, which are the ones a risen count is about. The "
            "largest single change below may be a different restraint "
            "that crossed nothing"),
        "n_only_before": len(set(kb) - set(ka)),
        "n_only_after": len(set(ka) - set(kb)),
        # In units of the precision, because a float comparison against
        # 0.01 puts 1.01 - 1.00 on the wrong side of it. Two values each
        # rounded to 0.01 that are truly equal differ by at most one
        # unit, so one unit is indistinguishable from no change and two
        # is the smallest difference the instrument can resolve.
        "n_worsened": sum(1 for r in rows
                          if round(r[0] / precision) > 1),
        "n_improved": sum(1 for r in rows
                          if round(r[0] / precision) < -1),
        "n_unchanged_within_precision":
            sum(1 for r in rows if abs(round(r[0] / precision)) <= 1),
        "precision": precision,
        "precision_note": (
            "geometry.measure rounds every z to 0.01 where it builds the "
            "row, so a change of 0.01 cannot be told from that rounding "
            "and the three counts above are split at it"),
        "worst": {"where": m.get("where"), "comp": m.get("comp"),
                  "atoms": m.get("atoms"),
                  "z_before": round(zb, 3), "z_after": round(za, 3),
                  "change": round(change, 3)},
        "median_change": round(_median([r[0] for r in rows]), 3),
    }


def _median(xs: list) -> float:
    """The median, which on an even count is the mean of the middle two.

    The upper middle element is a different statistic and is larger than
    the median on every even-sized set whose middle two differ.
    """
    ys = sorted(xs)
    n = len(ys)
    if not n:
        raise ValueError("no values")
    return ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0


def _bar(kind: str) -> float:
    """The measurement's own outlier bar for that kind, read not restated."""
    from ..geometry.measure import PLANE_OUTLIER, Z_OUTLIER
    return PLANE_OUTLIER if kind == "plane" else Z_OUTLIER


def _is_outlier(z, kind: str) -> bool:
    """Exactly the measurement's own rule, so crossing means what it counts.

    A plane's deviation is a root-mean-square over its atoms and cannot
    be negative, so it is compared signed where a bond or an angle is
    compared on its absolute value.
    """
    if z is None:
        return False
    return (z > _bar(kind)) if kind == "plane" else (abs(z) > _bar(kind))


def _said(r: dict) -> str:
    return ("%s %s |z| %s to %s"
            % (r.get("where"), "-".join(r.get("atoms") or []),
               abs(r["z_before"]), abs(r["z_after"])))


def _rise_phrase(mag: dict, kind: str) -> str:
    """What a risen count cost, which is about the restraints that crossed.

    Reports the crossers and the one furthest past the bar, then the
    largest single change of any matched restraint of that kind, because
    the two are often different members and the second is what shows a
    large move the count cannot see.
    """
    if not mag or mag.get("status") != "MEASURED":
        return ""
    crossed, w = mag.get("crossed") or [], mag.get("worst")
    bits = []
    if crossed:
        bits.append("%d crossed the bar, furthest past it %s"
                    % (len(crossed), _said(crossed[0])))
    else:
        bits.append("NO restraint evaluable in both models crossed the "
                    "bar, so the rise is in restraints evaluable only "
                    "after this run")
    if w and w["change"] > 0 and (not crossed or
                                  w["where"] != crossed[0]["where"] or
                                  w["atoms"] != crossed[0]["atoms"]):
        bits.append("largest single change of any %s is %s, %s worse"
                    % (kind, _said(w), w["change"]))
    return " (" + "; ".join(bits) + ")"


def _flat_phrase(mag: dict, kind: str) -> str:
    """What a flat count hides, reported on every arm rather than on refusal."""
    if not mag or mag.get("status") != "MEASURED" or not mag.get("worst"):
        return ""
    w = mag["worst"]
    if w["change"] <= 0:
        return ("no %s restraint evaluable in both models is worse; the "
                "largest change is %s" % (kind, w["change"]))
    return ("the count did not rise and the largest single %s change is "
            "%s, %s worse" % (kind, _said(w), w["change"]))


def _standard_geometry(model, restraints: str = "", timeout: int = 1800):
    """Restraints at or above the archive's bar, for one model.

    Returned so a refusal can state what it gives up. Not a judging
    quantity: this is what a geometry correction optimises, so scoring
    the correction by it would make the selector and the judge one
    instrument. It prices a refusal and does not overturn it.

    NOT MEASURED, with the reason, where the assessment raises or its
    record carries no true `usable` field.
    """
    from ..diagnose import archive_geometry as _ag
    try:
        r = _ag.assess(str(model), restraint_dictionary=restraints,
                       timeout=timeout)
    except Exception as exc:                                  # noqa: BLE001
        return {"state": "NOT MEASURED",
                "why": "%s: %s" % (type(exc).__name__, exc)}
    if not r.get("usable"):
        return {"state": "NOT MEASURED",
                "why": r.get("why") or "the assessment was not usable"}
    rows = r.get("above_bar") or []
    return {"state": "MEASURED", "bar": r.get("bar"),
            "n_above_bar": len(rows),
            "keys": sorted({_row_key(x) for x in rows})}


def _row_key(row) -> str:
    """A restraint row's identity, for comparing two models."""
    if isinstance(row, dict):
        for k in ("key", "id", "label", "atoms", "residue"):
            if row.get(k):
                return str(row[k])
        return repr(sorted(row.items()))[:120]
    return str(row)[:120]


def outlier_counts(model: str, copy: dict | None = None) -> dict:
    """The three counts a refinement's total is made of, on one model.

    Each is measured separately and a count that could not be measured
    is carried as None with its reason, so the rule that reads them
    reports the total as not compared rather than as a smaller sum.
    `copy` is the MolProbity copy all three run; without one each
    selects as `validate.molprobity.select()` does. The copy behind each
    count is named under `molprobity_copy_by_count`.
    """
    from . import cycle as _cycle
    out, why, by = {}, {}, {}
    for key, fn in (("molprobity_clashes", _cycle.molprobity_clashes),
                    ("rotamer_outliers", _cycle.rotamer_outliers),
                    ("ramachandran_outliers", _cycle.ramachandran_outliers)):
        try:
            got = fn(str(model), copy=copy)
            out[key] = int(got["n"])
            by[key] = got.get("molprobity_copy")
        except Exception as exc:                            # noqa: BLE001
            out[key] = None
            why[key] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
    out["not_measured"] = why
    out["molprobity_copy_by_count"] = by
    return out


def _gate(before: dict, after: dict, mp_before: dict, mp_after: dict,
          sg_before: dict | None = None,
          sg_after: dict | None = None, *,
          outliers_before: dict | None = None,
          outliers_after: dict | None = None) -> dict:
    """P3 and P4, applied identically to every arm.

    Returns the verdict and every reason it failed, not only the first,
    so that a caller sees all of them at once.

    A deciding quantity that could not be measured fails the gate rather
    than passing it. An arm whose count or score did not run has not
    shown it did no harm: an absent number is not read as "did not rise".

    Where the outlier counts are supplied, the arm is judged by the rule
    for a refinement, `cycle.refinement_rule`, and the two MolProbity
    scores are reported without deciding. Where they are not supplied,
    the two scores decide, each at `molprobity.TOLERANCE`.

    The verdict is the count. The per-member magnitudes are reported
    beside it, under `magnitude`, and are not part of it, so an arm that
    leaves every count flat while making one restraint much worse passes
    here and the magnitude block is where that shows. A bar on the
    magnitude would need a value chosen before a result, and none is
    registered, so none is applied.
    """
    reasons, unmeasured = [], []
    magnitude = {}
    for kind in ("bond", "plane", "angle"):
        magnitude[kind] = _per_member_change(before, after, kind)
        b, a = before.get(kind), after.get(kind)
        if b is None or a is None:
            unmeasured.append(kind)
            continue
        if a > b:
            reasons.append("%s outliers rose, %s to %s%s"
                           % (kind, b, a, _rise_phrase(magnitude[kind],
                                                       kind)))
        else:
            flat = _flat_phrase(magnitude[kind], kind)
            if flat:
                magnitude[kind]["reading"] = flat
    from ..validate.molprobity import TOLERANCE as _MP_TOLERANCE
    # An arm is a refinement and is judged as one, by the rule the loop
    # applies to any refinement: R-free does not rise and the total of
    # validation outliers does not rise. The two MolProbity scores are
    # still measured and reported; with the counts supplied they do not
    # decide. A tolerance set for a correction that moves three atoms
    # would refuse an arm that raises the clashscore by 0.13 while it
    # lowers R-free and clears the angle it was run for.
    rule = None
    scores = {}
    if outliers_before is not None and outliers_after is not None:
        from . import cycle as _cycle
        rule = _cycle.refinement_rule(outliers_before, outliers_after)
        if not rule["compared"]:
            unmeasured.append("the total of validation outliers, or R-free")
        else:
            if "total_validation_outliers" in rule["failed"]:
                t = rule["total"]
                reasons.append(
                    "total validation outliers rose, %d to %d (%s)"
                    % (t["before"], t["after"], ", ".join(
                        "%s %d to %d" % (k.replace("_", " "), v[0], v[1])
                        for k, v in t["parts"].items())))
            if "r_free" in rule["failed"]:
                reasons.append("R-free rose, %s to %s"
                               % (rule["r_free"]["before"],
                                  rule["r_free"]["after"]))
    for key, label in (("clashscore", "clashscore"),
                       ("rotamer_outlier_percent", "rotamer outliers")):
        b = (mp_before or {}).get(key)
        a = (mp_after or {}).get(key)
        scores[key] = {"before": b, "after": a,
                       "decides": rule is None}
        if rule is not None:
            continue
        if b is None or a is None:
            unmeasured.append(label)
            continue
        # At the instrument's own declared precision.
        # molprobity.TOLERANCE is 0.01, because the tool prints to 0.01
        # and two equal underlying values can differ by that much, so a
        # bar at zero would refuse a write for rounding alone. A rise
        # of 0.11 is far past it.
        if a - b > _MP_TOLERANCE:
            reasons.append("%s rose, %s to %s, past the %s this tool's "
                           "own printing can explain"
                           % (label, b, a, _MP_TOLERANCE))
    # What a refusal costs, measured against the archive's own bar for
    # standard geometry.
    #
    # The quantities above judge the operation because this package
    # does not optimise them. Standard geometry is what a geometry
    # correction optimises, so it cannot judge one. It is compared here
    # for the other half of the decision: which outliers the arm
    # cleared and which it introduced.
    #
    # It does not overturn the refusal. No ratio is set between a
    # clashscore rise and an angle outlier: trading one for the other
    # is a judgement about the structure and is left to the depositor.
    # Where both models were measured, a refusal states what it gives
    # up.
    _b = (sg_before or {}).get("keys")
    _a = (sg_after or {}).get("keys")
    if _b is not None and _a is not None:
        cleared = sorted(set(_b) - set(_a))
        introduced = sorted(set(_a) - set(_b))
        out_sg = {
            "state": "MEASURED",
            "bar": (sg_before or {}).get("bar"),
            "n_above_bar_before": len(_b),
            "n_above_bar_after": len(_a),
            "n_cleared": len(cleared),
            "n_introduced": len(introduced),
            "cleared": cleared[:20],
            "introduced": introduced[:20],
        }
        if reasons and cleared:
            reasons.append(
                "AND WHAT THIS REFUSAL GIVES UP: the arm cleared "
                "%d restraint(s) at or above the archive's bar of %s "
                "(%s) and introduced %d. Those outliers remain in the "
                "model that ships instead. Whether that trade is worth "
                "making is not decided here."
                % (len(cleared), (sg_before or {}).get("bar"),
                   ", ".join(cleared[:6]), len(introduced)))
    else:
        out_sg = {"state": "NOT MEASURED",
                  "why": ((sg_before or {}).get("why")
                          or (sg_after or {}).get("why")
                          or "standard geometry was not measured on one "
                             "or both models, so the price of a refusal "
                             "is unknown. NOT a pass.")}

    if unmeasured:
        reasons.append("NOT MEASURED, so not shown to be unharmed: "
                       + ", ".join(sorted(set(unmeasured))))
    return {"passes": not reasons, "reasons": reasons,
            "unmeasured": sorted(set(unmeasured)),
            # Which rule decided, and the scores beside it either way.
            "judged_as": ("a refinement: R-free does not rise and the "
                          "total of validation outliers does not rise"
                          if rule is not None else
                          "by the two MolProbity scores, each within its "
                          "printed precision"),
            "refinement_rule": rule,
            "scores": scores,
            "magnitude": magnitude,
            # The price of a refusal, against the archive's own bar.
            # Reported whether the gate passes or not, so a reader can
            # see what an accepted arm fixed as well as what a refused
            # one gives up.
            "standard_geometry": out_sg,
            "magnitude_is_not_the_verdict": (
                "the verdict above is the COUNT of restraints past the "
                "library's fixed bar, and the figures under `magnitude` "
                "are reported beside it rather than being part of it. An "
                "arm leaving every count flat while making one restraint "
                "far worse passes this gate, and the worst member is "
                "named there so the pass can be read. Where a count did "
                "rise, the reason carries the worst member's own change, "
                "because five restraints half a sigma worse and one "
                "breaking outright are the same rise in a count"),
            "chirality": ("NOT EVALUATED by this gate: the geometry "
                          "measure it reads reports bond, angle and "
                          "plane outliers and no chiral volume. An arm "
                          "passing here has not been shown to leave "
                          "chirality unharmed"),
            "scale_note": ("the geometry half is on the restraint "
                           "library's scale, which reads lower than the "
                           "archive's")}


def _per_target(model: str, targets: list) -> dict:
    """P1, for each restrained angle, on the report's own scale.

    Exact, not approximated: the angle is measured from the coordinates
    this run produced and scored against the two figures the report
    itself published for it.
    """
    rows, cleared, not_cleared, unmeasured = [], 0, 0, 0
    for t in targets or []:
        m = measure_angle(model, t.get("chain"), t.get("seqid"),
                          t.get("atoms") or [], t.get("icode") or "")
        z = (z_against_report(m.get("value"), t.get("report_mean"),
                              t.get("report_stdev"))
             if m.get("measured") else None)
        row = {"where": "%s/%s" % (t.get("chain"), t.get("seqid")),
               "atoms": t.get("atoms"),
               "report_mean": t.get("report_mean"),
               "report_stdev": t.get("report_stdev"),
               "observed_after": (round(m["value"], 4)
                                  if m.get("measured") else None),
               "z_after_against_report": (round(z, 2) if z is not None
                                          else None),
               # Against this target's own bar, which is stated beside
               # the verdict so a reader can see which one applied.
               "bar": bar_of(t),
               "cleared": (abs(z) < bar_of(t)
                           if z is not None else None)}
        if not m.get("measured"):
            row["not_measured_because"] = m.get("why")
            unmeasured += 1
        elif row["cleared"]:
            cleared += 1
        else:
            not_cleared += 1
        rows.append(row)
    return {"rows": rows, "n": len(rows), "cleared": cleared,
            "not_cleared": not_cleared, "not_measured": unmeasured,
            # The bars applied, not one constant: a set of targets may
            # be judged against more than one. `bar` is the one bar
            # where one applied to every target, and None where they
            # differed, so that field never states a single figure that
            # did not hold throughout. `bars_applied` is always the
            # full set.
            "bar": _the_one_bar(rows),
            "bars_applied": (sorted({r["bar"] for r in rows}) if rows
                             else [float(REPORT_OUTLIER_Z)]),
            "bar_default": float(REPORT_OUTLIER_Z),
            "scale": "the report's own mean and sigma for each angle, "
                     "which is the archive's published figure and not a "
                     "reimplementation of its scoring",
            "all_cleared": bool(rows) and cleared == len(rows)}


def solve(model: str, sf: str, targets: list, out_dir: str, *,
          ncyc: int = 10, sigma: float | None = None, libin: str = "",
          hold_sigma: float = 0.005, neighbours: int = 1,
          molprobity_timeout: int = 1800, keywords=(),
          observation: str = "",
          guard: ReadOnlyGuard | None = None,
          molprobity_copy: dict | None = None) -> dict:
    """Refine under the report's own angle targets, with its control arm.

    `molprobity_copy` is the MolProbity copy every arm's gate measures
    with, scores and counts alike. Inside the loop it is the copy the
    cycle's judge selected, so the gate that decides which arm ships and
    the judge that decides whether the cycle is kept measure with one
    copy. Without one, each measurement selects as
    `validate.molprobity.select()` does. The record names it under
    `molprobity_copy`.

    Two arms, identical but for the external restraints: `restrained`
    carries them and `control` does not. Both are judged by the same
    gate, and the simplest arm that passes is the one named to ship.

    `keywords` are REFMAC keywords applied to both arms, so a caller can
    reach a setting this signature does not name. The X-ray weight is
    the one that matters in practice: a round refined at
    `weight matrix 0.001` cannot be reproduced through a route that only
    offers REFMAC's automatic weight, and a run under a different weight
    is a different experiment rather than the same one repeated.

    They may not carry an external restraint. The control arm is
    defined as identical but for the restraints, so an `exte` line
    passed through this argument would remove the comparison the route
    rests on. Such a keyword is refused rather than filtered.

    Nothing is copied over the input and nothing outside `out_dir` is
    written. The arm named to ship is reported; applying it is the
    caller's, because which model a depositor submits is their decision.
    """
    extra = [str(k).strip() for k in (keywords or []) if str(k).strip()]
    bad = [k for k in extra if k.split()[0].lower() in ("exte", "external")]
    if bad:
        raise ValueError(
            "a keyword carrying an external restraint cannot be passed "
            "to both arms: the control arm is defined by having none, "
            "and %r would make the two arms differ in something other "
            "than the restraints under test. Pass angle targets as "
            "`targets` instead." % (bad,))
    guard = guard or ReadOnlyGuard()
    out = pathlib.Path(guard.assert_outside_inputs(out_dir))
    out.mkdir(parents=True, exist_ok=True)

    built = restraint_lines(targets, sigma=sigma)
    built["keywords_both_arms"] = extra

    # An angle already within the report's bar is not restrained, and the
    # measurement that says so is on this model rather than on the one
    # the report described.
    #
    # A report describes the model that was uploaded. By the time a
    # depositor acts on it the model has usually moved, and a later round
    # may already have corrected some of what it flagged.
    #
    # Restraining an angle that already sits at its target asserts
    # nothing, and it weakens the comparison the route rests on: every
    # such target clears in both arms, so over a list made mostly of
    # them the restrained arm and the control report nearly the same
    # count and the restraint reads as having done nothing.
    kept, already = [], []
    for t in built["sent"]:
        m = measure_angle(model, t.get("chain"), t.get("seqid"),
                          t.get("atoms") or [], t.get("icode") or "")
        z = (z_against_report(m.get("value"), t.get("report_mean"),
                              t.get("report_stdev"))
             if m.get("measured") else None)
        if z is not None and abs(z) < bar_of(t):
            already.append({
                "where": "%s/%s" % (t.get("chain"), t.get("seqid")),
                "atoms": t.get("atoms"), "report_z": t.get("z"),
                "observed_now": round(m["value"], 4),
                "z_now": round(z, 2),
                "bar": bar_of(t),
                "why": "already within the report's own bar of |Z| %s in "
                       "this model, so there is nothing to correct"
                       % bar_of(t)})
            continue
        if z is None:
            # Not measured is not already clear. An angle whose value
            # could not be read in this model is still restrained, and
            # the reason it could not be read is recorded beside it.
            t = dict(t, not_measured_before=m.get("why"))
        kept.append(t)

    rebuilt = restraint_lines(kept, sigma=sigma)
    built["lines"] = rebuilt["lines"]
    built["n_sent"] = rebuilt["n_sent"]
    built["sent"] = rebuilt["sent"]
    built["already_within_the_bar"] = already
    built["n_already_within_the_bar"] = len(already)
    built["scored_against"] = (
        "the model this route was given, not the model the report "
        "described. A report's targets are its own; whether an angle is "
        "still past the bar is a property of the coordinates in hand")
    if not built["lines"]:
        # Three ways to have no line, and they are different findings.
        # "Every target was skipped" is false when none was offered,
        # and misleading when every one was already inside the report's
        # bar, which is the route reporting that there is nothing left
        # to correct.
        if not (targets or []):
            why = "no target was offered"
            means = ("nothing was asked of this route, so nothing was "
                     "measured about the model. It is not a finding "
                     "about the model and it is not a pass")
        elif built["n_already_within_the_bar"] == len(targets or []):
            why = ("every target offered is already within the report's "
                   "own bar in this model")
            means = ("measured, and there is nothing to correct: each "
                     "target was scored against the coordinates in hand "
                     "and none is still past the bar. The report "
                     "describes the model that was uploaded")
        else:
            why = "no target yielded a restraint line"
            means = ("measured, and the set is empty. Every target was "
                     "skipped or already inside the bar, each with its "
                     "reason above. It is NOT the same as the route "
                     "having failed to run")
        return {"ran": False, "why": why, "restraints": built,
                "what_this_means": means}

    before = _library_counts(model)
    from ..validate import molprobity as _mp
    try:
        mp_before = _mp.measure(str(model), timeout=molprobity_timeout,
                                copy=molprobity_copy)
    except Exception as exc:                                # noqa: BLE001
        mp_before = {"error": "%s: %s" % (type(exc).__name__, exc)}
    # The counts the rule for a refinement reads, on the starting
    # model, measured once for both arms.
    counts_before = outlier_counts(str(model), copy=molprobity_copy)
    # The archive's own bar, on the model this started from. Measured
    # once and reused for both arms, because neither arm changes it.
    sg_before = _standard_geometry(model, restraints=libin,
                                   timeout=molprobity_timeout)

    # Everything except the flagged residues and their neighbours is
    # held. A global refinement moves the whole model: measured on one
    # structure it raised the clashscore by 1.03, which the
    # gate refuses. Holding the rest makes the two arms differ only in
    # the external restraint, which is what the mechanism test needs: a
    # control that also moved everything would not isolate the
    # restraint either.
    from .local import refine_locally
    held_targets = [(t.get("chain"), int(t.get("seqid")))
                    for t in (targets or [])
                    if t.get("chain") is not None
                    and t.get("seqid") is not None]
    arms = {}
    for name, kw in (("restrained", built["lines"]), ("control", [])):
        d = out / name
        try:
            rec = refine_locally(
                str(model), str(sf), str(d), targets=held_targets,
                neighbours=neighbours, ncyc=ncyc, sigma=hold_sigma,
                libin=libin, baseline=False,
                extra_keywords=extra + list(kw),
                observation=observation,
                guard=ReadOnlyGuard())
            r = rec.get("restrained") or {}
        except Exception as exc:                            # noqa: BLE001
            arms[name] = {"ran": False,
                          "why": "%s: %s" % (type(exc).__name__, exc)}
            continue
        xyz = r.get("xyzout")
        try:
            mp_after = _mp.measure(str(xyz), timeout=molprobity_timeout,
                                   copy=molprobity_copy)
        except Exception as exc:                            # noqa: BLE001
            mp_after = {"error": "%s: %s" % (type(exc).__name__, exc)}
        after = _library_counts(xyz)
        arms[name] = {
            "ran": True,
            "model": str(xyz),
            "log": r.get("log"),
            "r_work": r.get("r_final"), "r_free": r.get("rfree_final"),
            "r_work_before": r.get("r_initial"),
            "r_free_before": r.get("rfree_initial"),
            "external_restraints_imposed": (imposed_count(r.get("log"))
                                            if kw else
                                            {"status": "NOT APPLICABLE",
                                             "value": 0,
                                             "why": "this is the control "
                                                    "arm and sends none"}),
            # Scored over the targets this run restrained, not over the
            # input list. A target skipped as a link angle or for
            # stating no figures is not acted on and cannot clear, so
            # scoring it would stop either arm from being named to
            # ship.
            "per_target": _per_target(xyz, built["sent"]),
            "targets_not_restrained": built["skipped"],
            "library_counts_before": _without_members(before),
            "library_counts_after": _without_members(after),
            "molprobity_before": mp_before,
            "molprobity_after": mp_after,
            "gate": _gate(before, after, mp_before, mp_after,
                          sg_before=sg_before,
                          sg_after=_standard_geometry(
                              xyz, restraints=libin,
                              timeout=molprobity_timeout),
                          outliers_before=dict(
                              counts_before,
                              r_free=r.get("rfree_initial")),
                          outliers_after=dict(
                              outlier_counts(str(xyz),
                                             copy=molprobity_copy),
                              r_free=r.get("rfree_final"))),
        }

    # C1, on the restrained arm only: the control sends none.
    r_arm = arms.get("restrained") or {}
    imposed = (r_arm.get("external_restraints_imposed") or {})
    c1 = {"sent": built["n_sent"], "imposed": imposed.get("value"),
          "status": imposed.get("status")}
    if not r_arm.get("ran"):
        # An arm that did not run is NOT RUN rather than UNDECIDED. It
        # imposed nothing, and the reason carried is the one that
        # stopped it, which is what a caller has to act on.
        c1["verdict"] = "NOT RUN"
        c1["status"] = "NOT RUN"
        c1["why"] = ("the restrained arm did not run, so no keyword was "
                     "offered to REFMAC: " + str(r_arm.get("why")))
    elif imposed.get("status") != "MEASURED":
        c1["verdict"] = "UNDECIDED"
        c1["why"] = imposed.get("why")
    elif imposed.get("value") == built["n_sent"]:
        c1["verdict"] = "PASS"
    else:
        c1["verdict"] = "FAIL"
        c1["why"] = ("REFMAC counted %s external angle restraints and %d "
                     "were sent, so some keyword was not taken. Several "
                     "syntaxes are accepted in silence by that program, "
                     "which is why this count is checked"
                     % (imposed.get("value"), built["n_sent"]))

    ship, why = _select(arms, c1)
    return {
        "ran": True,
        # The model this run hands on, under the key a caller reads for
        # one. The arms' models sit one level down, under `arms`, so
        # this top-level key is what lets a caller that looks for the
        # written file find it. `None` where no arm ships, so an arm
        # that did not pass is never taken up by position.
        "output": shipped_model(arms, ship),
        "model_in": str(model), "reflections": str(sf),
        "restraints": built,
        "refinement": {
            "scope": "local: the flagged residues and %d neighbour(s) "
                     "either side are free and everything else is held"
                     % neighbours,
            "hold_sigma": hold_sigma, "ncyc": ncyc,
            "why_local": ("a global refinement moves the whole model, "
                          "and the two arms would then differ in more "
                          "than the restraint. Measured on one structure "
                          "a global run raised the clashscore by 1.03 "
                          "and the gate refused it"),
        },
        "registered": {
            "P1": "every restrained angle lands below the report's own "
                  "bar, on the report's own mean and sigma",
            "P2": "a control arm refines the same residues with no "
                  "external restraint, so the mechanism test can "
                  "contradict the result",
            "P3": "no geometry class rises, R-free does not rise and the "
                  "total of validation outliers does not rise, applied "
                  "identically to both arms",
            "P4": "the total angle-outlier count does not rise",
            "C1": "REFMAC's own external count equals the number sent",
        },
        "C1": c1,
        "arms": arms,
        "molprobity_copy": (
            _mp.copy_record(molprobity_copy) if molprobity_copy else
            "none was passed, so each measurement selected its own as "
            "depverdict.validate.molprobity.select() does; each measurement "
            "in the arms names the copy that made it"),
        "ships": ship,
        "why": why,
        "what_this_does_not_establish": (
            "that the next validation report will agree. P1 is the best "
            "local prediction of it, computed from the archive's own two "
            "figures and the angle this run produced, and a depositor's "
            "own re-refinement moves the atoms again. Only a returned "
            "report settles it."),
    }


def shipped_model(arms: dict, ship) -> str | None:
    """The path of the model the named arm wrote, or None.

    Only the arm named to ship. An arm that ran and was not selected
    wrote a model too, and handing that one on would take up a
    refinement its own gate did not pass. So no arm named means no
    model, and an arm named that carries no model is None as well
    rather than a guess at the other arm.
    """
    if not ship:
        return None
    arm = (arms or {}).get(ship) or {}
    path = arm.get("model")
    return str(path) if path else None


def _select(arms: dict, c1: dict) -> tuple:
    """Which arm ships, and why. (name or None, explanation).

    The simplest arm that meets the gate and clears the angles. The
    control imposes no external restraint, so if it does the job the
    restrained arm's extra machinery buys nothing and shipping it would
    attribute the correction to a mechanism that was not required.

    The restrained arm ships only where C1 passes. If REFMAC's own
    count does not confirm the keywords were taken, an arm that worked
    cannot be said to have worked because of them, and this route's
    claim is about them.
    """
    def ok(a):
        return (a and a.get("ran")
                and (a.get("gate") or {}).get("passes")
                and (a.get("per_target") or {}).get("all_cleared"))

    ctrl, rest = arms.get("control"), arms.get("restrained")
    if ok(ctrl):
        return "control", (
            "the control arm meets the gate and clears every restrained "
            "angle without any external restraint, so the restraint was "
            "not required here and shipping the restrained arm would "
            "credit a mechanism that did no work. P2 is REFUTED on this "
            "structure: the extra freedom, not the restraint, is what "
            "corrected the angles")
    if ok(rest):
        if c1.get("verdict") != "PASS":
            return None, (
                "the restrained arm meets the gate and clears every "
                "angle, and C1 is %s: %s. The result cannot be "
                "attributed to the restraints without that count, so "
                "nothing is named to ship"
                % (c1.get("verdict"), c1.get("why")))
        return "restrained", (
            "the restrained arm meets the gate and clears every "
            "restrained angle, the control does not, and REFMAC's own "
            "count confirms every keyword was taken. P2 holds: the "
            "restraint is what corrected the angles")
    return None, (
        "neither arm both meets the gate and clears every restrained "
        "angle. restrained: %s. control: %s"
        % (_why_not(rest), _why_not(ctrl)))


def _why_not(arm: dict) -> str:
    """Why one arm was not named, in the arm's own terms.

    Each state is named by what produced it. An arm that ran, met the
    gate and did not clear every angle has an empty reason list, because
    the gate passed, so it is reported by its angle counts.
    """
    if not arm:
        return "was not built"
    if not arm.get("ran"):
        return "did not run: %s" % str(arm.get("why"))[:160]
    reasons = (arm.get("gate") or {}).get("reasons") or []
    if reasons:
        return "failed the gate: %s" % "; ".join(reasons)
    pt = arm.get("per_target") or {}
    if not pt.get("n"):
        return ("ran and met the gate, and no target was restrained, so "
                "there was nothing for it to clear")
    return ("ran and met the gate, and cleared %s of %s restrained "
            "angle(s)%s" % (pt.get("cleared"), pt.get("n"),
                            (", %s not measured" % pt["not_measured"])
                            if pt.get("not_measured") else ""))
