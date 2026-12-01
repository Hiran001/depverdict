# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which issues a validation report flags, and how they move between reports.

A wwPDB validation report flags issues of several classes: Ramachandran
and rotamer outliers, residues whose real-space fit is an outlier (RSRZ
above 2), close contacts, contacts with a symmetry mate, chirality
errors, and bond, angle, plane, torsion and ring outliers from standard
geometry and from Mogul. `issues` lists every one under a key naming what
it is about, so that the same issue can be found in a report on a later
model. `compare` sets two reports side by side and says, per class, which
issues the later report no longer flags, which it still flags, and which
it flags for the first time. `series` applies that to a sequence of
reports, the latest against the previous one and against the first, and
says whether the latest round still improved.

No structure is expected to reach zero flags. A flag can be an accurate
description of the data, a disordered segment for example, and then it
remains however many rounds are run. The question a series answers is
whether another round still clears more issues than it introduces, which
is saturation, and not whether the flags are gone.

THE SAME DATA. Two reports are compared only where `same_data` finds
them computed against one set of reflections. The end-to-end archive
comparison reads the same function, so the two comparisons give one
answer to that question.

WHAT PRODUCED EACH CLASS. A class is compared only where the program
that produces it ran for both reports. The program is read from the
report's own `<programs>` block where a report names one for the class,
and from `STEP` otherwise.

ON NOTHING: a report flagging nothing in a class gives an empty set for
that class, which compares normally. A class whose producing program
either report did not attempt is NOT COMPARED and never counted as
cleared, because a class a report did not assess is not a class it found
clean. A report naming no attempted step attempted nothing, so every
class is then NOT COMPARED, and a series whose latest round leaves a
class carrying issues uncompared is not called saturated. An earlier
issue on a residue the later report does not contain is counted apart,
as `residue_absent`, and never as cleared: removing a residue removes
its flag without resolving it. A later issue on a residue the earlier
report does not contain is the round's doing. One between such a residue
and a residue both reports contain is NEW. One wholly on such residues
is counted as `on_added_residue` and set against the round together with
the new ones.
"""
from __future__ import annotations

import math

from .valreport import ValidationReport, _f

#: A residue is an RSRZ outlier above this value, as the report defines it.
RSRZ_OUTLIER = 2.0

#: Two reports describe the same structure when at least this fraction of
#: the earlier report's non-water residues appear in the later one under
#: the same identity and residue name.
SAME_STRUCTURE_FRACTION = 0.98

WATERS = {"HOH", "DOD", "WAT"}

#: Values the report computes from the reflection data and not from the
#: model. Successive models refined against one data set share every one
#: of them, and two crystals of one protein do not, which residue names
#: alone cannot tell apart. A difference in any one of them means another
#: data set.
#:
#: Values the report prints over the model's declared resolution range
#: are not among them. `DataCompleteness` is computed over that range, so
#: one reflection file sent with a model declaring two limits that differ
#: by 0.001 A gives two figures that differ by 0.04. `EDS_resolution` and
#: `EDS_resolution_low` reproduce `PDB-resolution` and
#: `PDB-resolution-low`, the limits the model declares, rather than the
#: range of the reflections read, so a refinement that rewrites the
#: declared limits moves them on one data set. `numMillerIndices` is
#: counted over the reflections read, whatever range the model declares.
DATA_ATTRS = ("WilsonBestimate", "DataAnisotropy", "TwinL", "TwinL2",
              "numMillerIndices", "num-free-reflections")

#: The members of `DATA_ATTRS` that the data-analysis step (xtriage)
#: computes from the reflections themselves. Two reports are established
#: to share their data only where at least one of these is read from both
#: and no shared member differs. `num-free-reflections` comes from the
#: density step, which works over the declared range, and whether that
#: count is cut to the range is not established. A difference in it
#: therefore refuses a pair, and an agreement in it alone establishes
#: nothing.
FROM_REFLECTIONS = ("WilsonBestimate", "DataAnisotropy", "TwinL", "TwinL2",
                    "numMillerIndices")

#: The three answers of `same_data`.
SAME_DATA = "same"
DIFFERENT_DATA = "different"
DATA_UNESTABLISHED = "unestablished"

#: The element or attribute each class is read from, under the name the
#: report's `<programs>` block uses for it. The block attributes each such
#: name to the program that produced it, and lists only the names the
#: report carries: a report with no outlier of a class names no producer
#: for that class.
PROPERTY = {"ramachandran": "rama", "rotamer": "rota", "clash": "clash",
            "symmetry_clash": "symm-clash", "rsrz": "rsrz",
            "bond": "bond-outlier", "angle": "angle-outlier",
            "plane": "plane-outlier", "chirality": "chiral-outlier",
            "mogul_bond": "mogul-bond-outlier",
            "mogul_angle": "mogul-angle-outlier",
            "mogul_torsion": "mogul-torsion-outlier",
            "mogul_ring": "mogul-ring-outlier"}

#: The program that produces each class, as the service attributes it in
#: the `<programs>` block of its reports: standard bond and angle outliers
#: from molprobity, plane and chirality outliers from validation-pack. A
#: class is compared only where both reports attempted its program, as
#: `attemptedValidationSteps` names it. Where either report's block names
#: the producer of the class, that name is used instead, and two reports
#: naming different producers are not compared on the class. This table
#: applies where neither report names one.
STEP = {"ramachandran": "molprobity", "rotamer": "molprobity",
        "clash": "molprobity", "symmetry_clash": "molprobity",
        "rsrz": "eds",
        "bond": "molprobity", "angle": "molprobity",
        "plane": "validation-pack", "chirality": "validation-pack",
        "mogul_bond": "mogul", "mogul_angle": "mogul",
        "mogul_torsion": "mogul", "mogul_ring": "mogul"}
CLASSES = tuple(STEP)

_GEOMETRY = {("bond", "standard_geometry"): "bond",
             ("angle", "standard_geometry"): "angle",
             ("plane", "standard_geometry"): "plane",
             ("bond", "mogul"): "mogul_bond",
             ("angle", "mogul"): "mogul_angle",
             ("torsion", "mogul"): "mogul_torsion",
             ("ring", "mogul"): "mogul_ring"}

WHAT_THIS_DOES_NOT_ESTABLISH = (
    "that the model is better. A cleared issue is one the later report no "
    "longer flags. Where the operations were chosen from the earlier "
    "report's own flags, clearing them shows that the intended change "
    "reached the intended classification; the measure held out from that "
    "choice is the recalculated R-free. A remaining issue can be an "
    "accurate description of weak data rather than a defect. The net "
    "count weighs every issue equally, whatever its class or size.")


def _value(entry: dict, key: str):
    """`entry[key]` as a finite float, or None."""
    v = _f(entry.get(key))
    return v if v is not None and math.isfinite(v) else None


def same_data(before: dict, after: dict) -> dict:
    """Whether two reports were computed against one set of reflections.

    `before` and `after` are the Entry attributes of the earlier and the
    later report. Every member of `DATA_ATTRS` read as a finite number
    from both is compared. Three states:

      `different`      a compared member differs, so the reports describe
                       two data sets
      `same`           no compared member differs and at least one member
                       of `FROM_REFLECTIONS` was compared
      `unestablished`  no compared member differs and no member of
                       `FROM_REFLECTIONS` was read from both, so nothing
                       computed from the reflections was compared

    Equal values are consistent with one data set and do not prove it:
    neither the reflections nor the free-set membership is compared.

    ON NOTHING: two empty dicts are `unestablished`, with every member
    listed as absent from both reports, which is not a pass.
    """
    compared, differ, not_compared = [], {}, {}
    for k in DATA_ATTRS:
        vb, va = _value(before, k), _value(after, k)
        missing = [w for w, v in (("earlier", vb), ("later", va))
                   if v is None]
        if missing:
            not_compared[k] = (
                f"not read as a number from the "
                f"{' or the '.join(missing)} report")
            continue
        compared.append(k)
        if vb != va:
            differ[k] = [before.get(k), after.get(k)]
    decisive = [k for k in compared if k in FROM_REFLECTIONS]
    if differ:
        state = DIFFERENT_DATA
        why = ("the two reports were computed against different "
               "reflection data ("
               + ", ".join(f"{k} {v[0]} against {v[1]}"
                           for k, v in differ.items()) + ")")
    elif decisive:
        state = SAME_DATA
        why = (f"{', '.join(compared)} agree, and "
               f"{', '.join(decisive)} "
               f"{'is' if len(decisive) == 1 else 'are'} computed from the "
               f"reflections")
    else:
        state = DATA_UNESTABLISHED
        why = ("no value computed from the reflections was read from both "
               "reports ("
               + "; ".join(f"{k} {not_compared[k]}"
                           for k in FROM_REFLECTIONS if k in not_compared)
               + "), so whether the two describe one data set could not "
                 "be tested")
    return {"state": state, "established": state == SAME_DATA,
            "compared": compared, "differ": differ,
            "not_compared": not_compared,
            "established_by": list(FROM_REFLECTIONS), "why": why}


def _res(chain, resnum, icode="") -> tuple:
    return ValidationReport.key_of(
        {"chain": chain, "resnum": int(float(resnum)), "icode": icode or ""})


def _label(k: tuple, name: str = "") -> str:
    chain, num, ic = k
    return f"{chain}/{num}{ic}" + (f" {name}" if name else "")


def _read(path: str) -> dict:
    v = ValidationReport(path)
    steps = {s.strip() for s in (v.entry.get(
        "attemptedValidationSteps") or "").split(",") if s.strip()}
    names: dict = {}
    rows: list = []
    seen: set = set()

    def add(cls, key, residues, where, detail):
        k = (cls,) + tuple(key)
        if k in seen:
            return
        seen.add(k)
        rows.append({"class": cls, "key": k, "residues": list(residues),
                     "where": where, "detail": detail})

    for r in v.residues():
        if r.get("resnum") is None:
            continue
        rk = _res(r["chain"], r["resnum"], r.get("icode", ""))
        names.setdefault(rk, r["resname"])
        # The issue identity keeps the model number and the conformer, so
        # an outlier that moves from conformer A to B is one cleared and
        # one new; `residues` stays the site view.
        alt, mdl = r.get("altcode", ""), str(r.get("model") or "")
        ik = tuple(rk) + (alt, mdl)
        lab = _label(rk, r["resname"]) + (f" alt {alt}" if alt else "")
        if r["rama"] == "OUTLIER":
            add("ramachandran", ik, [rk], lab, "Ramachandran outlier")
        if r["rota"] == "OUTLIER":
            add("rotamer", ik, [rk], lab, "rotamer outlier")
        if r["rsrz"] is not None and r["rsrz"] > RSRZ_OUTLIER:
            add("rsrz", ik, [rk], lab, f"RSRZ {r['rsrz']:.2f}")

    cp = v.clash_pairs()
    for p in cp["pairs"]:
        ends = []
        for m in (p["atom_1"], p["atom_2"]):
            ends.append((_res(m["chain"], m["resnum"], m["icode"]),
                         m["atom"], m["resname"],
                         (m.get("altcode") or "").strip()))
        ends.sort()
        add("clash", tuple((e[0], e[1], e[3]) for e in ends),
            [e[0] for e in ends],
            " - ".join(f"{_label(e[0], e[2])} {e[1]}" for e in ends),
            f"overlap {p['clashmag']} A")
    for u in cp["unpaired"]:
        for m in u["members"]:
            rk = _res(m["chain"], m["resnum"], m["icode"])
            add("clash", ("one_partner_read", rk, m["atom"]), [rk],
                f"{_label(rk, m['resname'])} {m['atom']}",
                "contact whose partner is not a modelled residue of the "
                "report")

    for m in v.root.iter("ModelledSubgroup"):
        a = m.attrib
        if _f(a.get("resnum")) is None:
            continue
        rk = _res(a.get("chain", ""), a["resnum"], (a.get("icode") or ""))
        lab = _label(rk, a.get("resname", ""))
        for o in m.findall("symm-clash"):
            add("symmetry_clash", (rk, o.get("atom", ""), o.get("symop", "")),
                [rk], f"{lab} {o.get('atom', '')}",
                f"contact with a symmetry mate ({o.get('symop', '')}), "
                f"overlap {o.get('clashmag')} A")
        for o in m.findall("chiral-outlier"):
            add("chirality", (rk, o.get("atom", "")), [rk],
                f"{lab} {o.get('atom', '')}",
                o.get("problem") or "chirality outlier")

    geo = v.geometry_outliers()
    for kind in ("bond", "angle", "plane", "torsion", "ring"):
        for g in geo[kind]:
            cls = _GEOMETRY.get((kind, g["source"]))
            if cls is None:
                continue
            rk = _res(g["chain"], g["resnum"], g["icode"])
            lab = _label(rk, g["resname"])
            if kind == "plane":
                key = (rk, g.get("plane_type") or "")
                detail = (f"{g.get('plane_type') or 'plane'} plane, RMSD "
                          f"{g.get('plane_rmsd')}")
            else:
                key = (rk, tuple(g["atoms"]))
                z = g.get("z")
                detail = ("-".join(g["atoms"])
                          + (f", Z {z:.1f}" if z is not None else ""))
            add(cls, key, [rk], lab, detail)

    from .valreport_rows import _attribute_provenance
    producers = {k: x["program"] for k, x in
                 _attribute_provenance(v.programs()).items()}
    return {"path": str(path), "steps": steps, "names": names,
            "entry": dict(v.entry), "producers": producers,
            "rows": rows, "summary": v.summary()}


def _producer(cls: str, reports) -> tuple:
    """The program that produced `cls` in `reports`, and where it was read.

    Returns `(program, source)`. The program is the one a report's
    `<programs>` block names for the class, or `STEP` where no report
    names one. Where two reports name different programs, `program` is
    None and `source` says so, because a class two programs produced is
    not one class across the pair.
    """
    prop = PROPERTY[cls]
    named = sorted({r["producers"][prop] for r in reports
                    if prop in r["producers"]})
    if len(named) > 1:
        return None, (f"the reports name different programs for {prop}: "
                      f"{' and '.join(named)}")
    if named:
        return named[0], "named by the report's programs block"
    return STEP[cls], ("declared in STEP, because no report names a "
                       f"producer for {prop}")


def _public(row: dict) -> dict:
    return {"class": row["class"], "where": row["where"],
            "detail": row["detail"]}


def issues(report: str) -> dict:
    """Every issue `report` flags, one row each, with the count per class.

    A class whose step the report did not attempt is listed in
    `not_assessed`; its count of zero is not a finding."""
    r = _read(report)
    by = {c: 0 for c in CLASSES}
    for row in r["rows"]:
        by[row["class"]] += 1
    return {"report": r["path"],
            "steps_attempted": sorted(r["steps"]),
            "not_assessed": [c for c in CLASSES
                             if _producer(c, (r,))[0] not in r["steps"]],
            "n_issues": len(r["rows"]), "by_class": by,
            "issues": [_public(x) for x in r["rows"]]}


def _round(totals: dict, n_compared: int) -> tuple:
    """The round's verdict over the classes compared.

    The issues a round introduced are its new ones together with those
    wholly on residues it added, because an issue on something the round
    placed is the round's."""
    if n_compared == 0:
        return "NOT COMPARED", "no class of issue was assessed by both reports"
    c = totals["cleared"]
    added = totals["on_added_residue"]
    n = totals["new"] + added
    on_added = (f", {added} of them wholly on residues the earlier report "
                f"does not contain" if added else "")
    if c == 0 and n == 0:
        return "UNCHANGED", ("the later report flags exactly the issues the "
                             "earlier one did, in every class compared")
    if c > n:
        return "IMPROVED", (f"the later report no longer flags {c} issue(s) "
                            f"and flags {n} new one(s){on_added}")
    return "NOT IMPROVED", (f"the later report flags {n} new issue(s)"
                            f"{on_added}, against {c} no longer flagged")


def compare(before: str, after: str) -> dict:
    """Set two reports side by side, issue by issue.

    `before` is the earlier report, `after` the later one, each a wwPDB
    validation report XML on a model of the same structure."""
    b, a = _read(before), _read(after)
    out: dict = {"before": b["path"], "after": a["path"],
                 "summary_before": b["summary"],
                 "summary_after": a["summary"],
                 "what_this_does_not_establish":
                     WHAT_THIS_DOES_NOT_ESTABLISH}
    # THE SAME DATA, from the one definition the archive comparison also
    # reads. A pair on different data is not two rounds on one
    # structure, and a pair whose data identity could not be tested has
    # not been shown to be.
    sd = same_data(b["entry"], a["entry"])
    out["same_data"] = sd
    if sd["state"] != SAME_DATA:
        out["round"] = "NOT COMPARABLE"
        out["why"] = (
            sd["why"] + (", so they are not two rounds on one structure"
                         if sd["state"] == DIFFERENT_DATA
                         else ", so they are not established to be two "
                              "rounds on one structure")
            + " and no issue is matched across them")
        return out
    poly = {k: n for k, n in b["names"].items() if n not in WATERS}
    same = sum(1 for k, n in poly.items() if a["names"].get(k) == n)
    frac = (same / len(poly)) if poly else None
    out["same_structure"] = {
        "residues_in_earlier": len(poly), "found_in_later": same,
        "fraction": frac, "bar": SAME_STRUCTURE_FRACTION}
    if frac is None or frac < SAME_STRUCTURE_FRACTION:
        out["round"] = "NOT COMPARABLE"
        out["why"] = (
            f"{same} of {len(poly)} non-water residues of the earlier "
            f"report appear in the later one with the same name, under the "
            f"bar of {SAME_STRUCTURE_FRACTION}, so the two reports do not "
            f"describe one structure and no issue is matched across them")
        return out
    per: dict = {}
    totals = {"cleared": 0, "remaining": 0, "new": 0,
              "residue_absent": 0, "on_added_residue": 0}
    lists = {k: [] for k in totals}
    n_compared = 0
    for cls in CLASSES:
        step, source = _producer(cls, (b, a))
        held = {"before": sum(1 for r in b["rows"] if r["class"] == cls),
                "after": sum(1 for r in a["rows"] if r["class"] == cls)}
        if step is None:
            per[cls] = {"compared": False, "producer": None,
                        "why": source, **held}
            continue
        missing = [w for w, r in (("earlier", b), ("later", a))
                   if step not in r["steps"]]
        if missing:
            per[cls] = {"compared": False, "producer": step,
                        "producer_from": source,
                        "why": (f"the {step} step was not attempted by the "
                                f"{' and '.join(missing)} report"),
                        **held}
            continue
        n_compared += 1
        B = {r["key"]: r for r in b["rows"] if r["class"] == cls}
        A = {r["key"]: r for r in a["rows"] if r["class"] == cls}
        got = {k: [] for k in totals}
        for k, r in B.items():
            if k in A:
                got["remaining"].append(r)
            elif any(x not in a["names"] for x in r["residues"]):
                got["residue_absent"].append(r)
            else:
                got["cleared"].append(r)
        for k, r in A.items():
            if k in B:
                continue
            # Wholly on residues the earlier report lacks is counted
            # apart. An issue between such a residue and one both reports
            # contain, a placed water against a side chain for example,
            # is a contact the round made with the existing model.
            if all(x not in b["names"] for x in r["residues"]):
                got["on_added_residue"].append(r)
            else:
                got["new"].append(r)
        per[cls] = {"compared": True, "producer": step,
                    "producer_from": source,
                    "before": len(B), "after": len(A),
                    **{k: len(v) for k, v in got.items()}}
        for k, v in got.items():
            totals[k] += len(v)
            lists[k] += [_public(x) for x in v]
    out["by_class"] = per
    out["classes_compared"] = [c for c in CLASSES if per[c]["compared"]]
    out["classes_not_compared"] = [c for c in CLASSES
                                   if not per[c]["compared"]]
    # A class neither compared nor empty in both reports: issues of that
    # class exist and were not followed across the pair.
    out["flagged_not_compared"] = [
        c for c in out["classes_not_compared"]
        if per[c]["before"] or per[c]["after"]]
    out["totals"] = totals
    out["net_cleared"] = (totals["cleared"] - totals["new"]
                          - totals["on_added_residue"])
    out.update({k: v for k, v in lists.items()})
    out["round"], out["why"] = _round(totals, n_compared)
    return out


def series(reports: list) -> dict:
    """The latest report against the previous one and against the first.

    `reports` are in order, the input's report first and the latest
    last. `saturated` is True when the latest round did not clear more
    issues than it introduced, None when it could not be compared or when
    a class carrying issues in either of its two reports was not compared,
    and False otherwise. With two reports the previous one is the first."""
    reports = [str(x) for x in reports]
    if len(reports) < 2:
        raise ValueError(f"a comparison needs two reports, given "
                         f"{len(reports)}")
    last = compare(reports[-2], reports[-1])
    first = (last if len(reports) == 2
             else compare(reports[0], reports[-1]))
    r = last["round"]
    unfollowed = last.get("flagged_not_compared") or []
    if r in ("NOT COMPARABLE", "NOT COMPARED"):
        sat, why = None, last["why"]
    elif unfollowed:
        sat, why = None, (
            f"{', '.join(unfollowed)} carried issues in the latest round's "
            f"reports and was not compared, so whether the round cleared "
            f"more than it introduced is not established: "
            + "; ".join(f"{c}: {last['by_class'][c]['why']}"
                        for c in unfollowed))
    elif r == "IMPROVED":
        sat, why = False, ("the latest round still cleared more issues than "
                           "it introduced: " + last["why"])
    else:
        sat, why = True, ("the latest round did not clear more issues than "
                          "it introduced: " + last["why"])
    return {"reports": reports, "latest_against_previous": last,
            "latest_against_input": first, "saturated": sat,
            "saturation_why": why,
            "what_this_does_not_establish": WHAT_THIS_DOES_NOT_ESTABLISH}
