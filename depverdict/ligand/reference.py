#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the model disagree with its restraints, or do its restraints
disagree with the archive's reference?

A validation report that lists bond length or angle outliers on a ligand
does not say which of two situations produced them, and the two have
opposite remedies:

  the model does not satisfy its own restraints
      an atom is in the wrong place. Rebuild or re-refine. A different
      dictionary changes nothing.

  the model satisfies its own restraints and the dictionary disagrees with
  the archive's reference
      the geometry is as the depositor restrained it and the reference the
      archive judges against expects something else. The remedy is a
      dictionary whose targets come from the same kind of source as the
      archive's reference, not a rebuild.

`classify` separates the two by measuring each flagged item against the
model's own dictionary target.

Comparing a candidate dictionary needs an atom mapping. Two dictionaries
for one molecule name its atoms differently, so a candidate's targets
cannot be read off by name. The mapping is a graph isomorphism on element
and degree over heavy atoms, and where none exists the comparison is
refused rather than made over the bonds that happen to share a name.

Scope. Nothing is refined, so the result is a direction and a magnitude
(targets and the report's own sigmas) and not where a refined model would
land. Classification covers bonds and angles. The archive's per-ligand
geometry column also reads torsions, chiral centres and rings, and a copy
can exceed its bar on torsions alone with clean bonds and angles.
`decompose_torsions` addresses that case.
"""
from __future__ import annotations

#: |Z| against the model's own dictionary at or below which the model is
#: taken to satisfy its restraints. The archive uses the same bar against
#: its own reference, and using a different one here would make the two
#: halves of the comparison incommensurable.
OWN_BAR = 2.0

#: A bond esd at or above this is a placeholder rather than a measurement.
#: AceDRG writes 0.2 on the partial dictionary it emits when its torsion
#: lookup fails, and such a dictionary restrains almost nothing while
#: looking complete. COD-derived esds measured on one ligand dictionary run
#: 0.010 to 0.020 Angstrom.
PLACEHOLDER_BOND_ESD = 0.1

#: The same for an angle, in degrees. Real ones run 1.5 to 3.0.
PLACEHOLDER_ANGLE_ESD = 10.0

REFERENCE_DISAGREEMENT = "REFERENCE DISAGREEMENT"
MODEL_PROBLEM = "MODEL PROBLEM"
#: A third class. An item can sit outside its own target and between that
#: target and the archive's expected value, which is a model that partly
#: resisted a wrong restraint rather than an atom in the wrong place. For
#: example, a sulfonamide O=S=O angle restrained to 101.14 degrees where
#: the archive expects 119.52, refined to 108.01, is 2.29 sigma outside its
#: own target and on the archive's side of it. The class is kept apart from
#: MODEL PROBLEM because that verdict recommends a rebuild, which would pull
#: such an item back toward the wrong restraint.
MODEL_BETWEEN_REFERENCES = "MODEL BETWEEN REFERENCES"
NOT_IN_DICTIONARY = "NOT IN THE DICTIONARY SUPPLIED"


class CannotCompare(ValueError):
    """Raised when the comparison cannot be made at all.

    Separate from an empty result, because "no isomorphism exists" and
    "no outlier was flagged" are different states and only the second is
    a clean answer.
    """


# ---------------------------------------------------------------- reading

def _blocks(path):
    import gemmi
    return gemmi.cif.read(str(path))


def _as(row, i):
    import gemmi
    return gemmi.cif.as_string(row[i]).strip()


def bonds(path) -> dict:
    """(frozenset of the two atom names) -> (target, esd)."""
    out = {}
    for block in _blocks(path):
        for r in block.find("_chem_comp_bond.",
                            ["atom_id_1", "atom_id_2", "value_dist",
                             "value_dist_esd"]):
            try:
                out[frozenset((_as(r, 0), _as(r, 1)))] = (float(_as(r, 2)),
                                                          float(_as(r, 3)))
            except (ValueError, IndexError):
                continue
    return out


def angles(path) -> dict:
    """(central atom, frozenset of the outer two) -> (target, esd)."""
    out = {}
    for block in _blocks(path):
        for r in block.find("_chem_comp_angle.",
                            ["atom_id_1", "atom_id_2", "atom_id_3",
                             "value_angle", "value_angle_esd"]):
            try:
                out[(_as(r, 1), frozenset((_as(r, 0), _as(r, 2))))] = (
                    float(_as(r, 3)), float(_as(r, 4)))
            except (ValueError, IndexError):
                continue
    return out


def graph(path) -> tuple[dict, dict]:
    """({atom: element}, {atom: neighbours}) over heavy atoms only.

    Hydrogens carry no information for a bond or angle comparison and
    multiply the isomorphism search, so they are dropped.
    """
    el, adj = {}, {}
    for block in _blocks(path):
        for r in block.find("_chem_comp_atom.", ["atom_id", "type_symbol"]):
            a = _as(r, 0)
            el[a] = _as(r, 1).upper()
            adj.setdefault(a, set())
        for r in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"]):
            a, b = _as(r, 0), _as(r, 1)
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    heavy = {a for a, e in el.items() if e != "H"}
    return ({a: el[a] for a in heavy},
            {a: {b for b in adj.get(a, ()) if b in heavy} for a in heavy})


# ---------------------------------------------------------------- mapping

def map_atoms(src, dst) -> dict:
    """An isomorphism from `src`'s atom names to `dst`'s.

    Raises `CannotCompare` rather than returning a partial map, because a
    partial map compares the bonds whose names happen to agree and reports
    the rest as absent, which reads as a dictionary missing bonds it has.
    """
    sel, sadj = src
    del_, dadj = dst
    if not sel or not del_:
        raise CannotCompare("a dictionary declares no heavy atoms")
    if sorted(sel.values()) != sorted(del_.values()):
        raise CannotCompare(
            f"different heavy-atom composition, so these are not the same "
            f"molecule: {len(sel)} atoms against {len(del_)}")
    order = sorted(sel, key=lambda a: (-len(sadj[a]), sel[a], a))
    cand = {a: [b for b in sorted(del_)
                if del_[b] == sel[a] and len(dadj[b]) == len(sadj[a])]
            for a in order}
    mapping, used = {}, set()

    def place(i):
        if i == len(order):
            return True
        a = order[i]
        for b in cand[a]:
            if b in used:
                continue
            if any(mapping[nb] not in dadj[b]
                   for nb in sadj[a] if nb in mapping):
                continue
            mapping[a] = b
            used.add(b)
            if place(i + 1):
                return True
            used.discard(b)
            del mapping[a]
        return False

    if not place(0):
        raise CannotCompare(
            "no isomorphism maps one dictionary's atoms onto the other's, so "
            "no bond or angle can be compared between them")
    return mapping


# ------------------------------------------------------------ classifying

def _z(observed, target, esd):
    if esd in (None, 0):
        return None
    return (observed - target) / esd


def classify(outliers: list, own_dictionary, *, kind: str,
             bar: float = OWN_BAR) -> dict:
    """Split flagged items into reference disagreements and model problems.

    `outliers` are the report's own rows: each needs `atoms`, `observed`
    and the report's expected value and sigma. `report_mean` and
    `report_stdev` are what `ValidationReport.geometry_outliers` supplies,
    read from the report rather than back-calculated from its Z; when only
    a PDF exists and the sigma has to be recovered as
    `(observed - mean) / z`, pass it as `report_stdev` and say so in the
    caller.

    On an empty `outliers`: an empty result with `examined: 0` and
    `verdict: NO VERDICT`. This is not a statement that the model is
    clean. A report that flagged nothing of this class and a report that
    does not assess this class are indistinguishable from the rows alone,
    and the caller knows which it has.
    """
    if kind not in ("bond", "angle"):
        raise ValueError(f"kind must be bond or angle, not {kind!r}")
    own = bonds(own_dictionary) if kind == "bond" else angles(own_dictionary)
    if not own:
        raise CannotCompare(
            f"the dictionary supplied declares no {kind}s, so the model's "
            f"own targets are unavailable and nothing can be classified")
    rows, counts = [], {REFERENCE_DISAGREEMENT: 0, MODEL_PROBLEM: 0,
                        MODEL_BETWEEN_REFERENCES: 0, NOT_IN_DICTIONARY: 0}
    for o in outliers:
        atoms = list(o.get("atoms") or ())
        key = _key(atoms, kind)
        tgt = own.get(key) if key else None
        obs = o.get("observed")
        z_own = _z(obs, tgt[0], tgt[1]) if (tgt and obs is not None) else None
        exp = o.get("report_mean")
        if z_own is None:
            verdict = NOT_IN_DICTIONARY
        elif abs(z_own) <= bar:
            verdict = REFERENCE_DISAGREEMENT
        elif _between(obs, tgt[0], exp):
            # outside its own target, and on the archive's side of it
            verdict = MODEL_BETWEEN_REFERENCES
        else:
            verdict = MODEL_PROBLEM
        counts[verdict] += 1
        rows.append({
            "atoms": atoms,
            "label": _label(atoms, kind),
            "chain": o.get("chain", ""), "resnum": o.get("resnum"),
            "observed": obs,
            "report_expects": exp,
            "report_stdev": o.get("report_stdev"),
            "z_vs_report": o.get("z"),
            "own_target": tgt[0] if tgt else None,
            "own_esd": tgt[1] if tgt else None,
            "z_vs_own_dictionary": round(z_own, 2) if z_own is not None else None,
            "verdict": verdict,
        })
    examined = len(rows)
    # The overall verdict is computed over the rows that were classified,
    # those with a Z against the model's own dictionary. With nothing
    # classified the verdict is NO VERDICT rather than REFERENCE
    # DISAGREEMENT, which would advise against a rebuild from a comparison
    # that was not made, and the reading names the likeliest cause, a
    # dictionary for a different component.
    classified = [r for r in rows if r["z_vs_own_dictionary"] is not None]
    unclassified = examined - len(classified)
    if not examined:
        overall = "NO VERDICT"
        reading = ("no outlier of this class was passed in. That is not a "
                   "statement that the model is clean: a report that "
                   "flagged none and a report that does not assess this "
                   "class look the same from the rows alone")
    elif not classified:
        overall = "NO VERDICT"
        reading = (f"none of the {examined} flagged {kind}s is defined in "
                   f"the dictionary supplied, so not one could be compared "
                   f"against the model's own target. This is NOT a "
                   f"reference disagreement and it is not a clean bill: it "
                   f"says the dictionary passed in does not describe what "
                   f"the report flagged, and the likeliest cause is that it "
                   f"is the wrong dictionary for this component")
    elif counts[MODEL_PROBLEM]:
        overall = MODEL_PROBLEM
        reading = (f"{counts[MODEL_PROBLEM]} of {examined} flagged {kind}s "
                   f"are more than {bar} sigma from the model's OWN target "
                   f"and NOT between that target and the archive's expected "
                   f"value, so the geometry does not satisfy the restraints "
                   f"it was refined against and no change of dictionary "
                   f"repairs those")
    elif counts[MODEL_BETWEEN_REFERENCES]:
        # A corrected dictionary resolves these items as well, so the
        # overall verdict is the reference disagreement and the reading
        # states their count.
        overall = REFERENCE_DISAGREEMENT
        reading = (f"{counts[REFERENCE_DISAGREEMENT]} of {examined} flagged "
                   f"{kind}s satisfy the model's own target, and the other "
                   f"{counts[MODEL_BETWEEN_REFERENCES]} sit OUTSIDE it and "
                   f"BETWEEN it and the archive's expected value, which is "
                   f"a model that partly resisted a wrong restraint rather "
                   f"than an atom in the wrong place. A rebuild would pull "
                   f"those back toward the target they are already closer "
                   f"to the archive than; a correct dictionary brings all "
                   f"of them into line")
    else:
        overall = REFERENCE_DISAGREEMENT
        worst = max(abs(r["z_vs_own_dictionary"]) for r in classified)
        reading = (f"all {len(classified)} flagged {kind}s that the "
                   f"dictionary defines satisfy the model's own target, "
                   f"worst {worst:.2f} sigma, so the model is where it was "
                   f"restrained to be and the disagreement is between that "
                   f"dictionary and the archive's reference"
                   + (f". {unclassified} further flagged {kind}(s) are not "
                      f"in the dictionary and were not compared"
                      if unclassified else ""))
    return {"kind": kind, "examined": examined,
            "classified": len(classified), "not_classified": unclassified,
            "counts": counts,
            "verdict": overall, "reading": reading, "bar": bar, "rows": rows,
            "what_this_does_not_establish": (
                "where a refined model would land. This compares targets "
                "and the report's own sigmas, which gives a direction and "
                "a magnitude and not an outcome.")}


def _between(value, a, b) -> bool:
    """Does `value` lie between `a` and `b`, in either order?

    Used to tell a model that resisted a wrong restraint from one with an
    atom in the wrong place. Inclusive, and false when either bound is
    absent, because an unknown bound cannot place anything between two
    things.
    """
    if value is None or a is None or b is None:
        return False
    lo, hi = (a, b) if a <= b else (b, a)
    return lo <= value <= hi


def _key(atoms, kind):
    if kind == "bond":
        return frozenset(atoms) if len(atoms) == 2 else None
    if len(atoms) != 3:
        return None
    return (atoms[1], frozenset((atoms[0], atoms[2])))


def _label(atoms, kind):
    return "-".join(atoms) if atoms else "?"


# -------------------------------------------------------- a candidate

def compare_candidate(outliers: list, own_dictionary, candidate, *,
                      kind: str) -> dict:
    """How close a candidate dictionary's targets are to the report's.

    The candidate is mapped onto the depositor's naming first, so a
    dictionary from a different generator can be compared.

    The figure returned is a deviation from the archive's expected value,
    per flagged item and in aggregate. It is the quantity that decides
    whether a candidate is worth refining against, and it is not a
    prediction of the next report.
    """
    own = bonds(own_dictionary) if kind == "bond" else angles(own_dictionary)
    cand_raw = bonds(candidate) if kind == "bond" else angles(candidate)
    if not cand_raw:
        raise CannotCompare(
            f"the candidate dictionary declares no {kind}s")
    mapping = map_atoms(graph(candidate), graph(own_dictionary))
    cand = {}
    for key, v in cand_raw.items():
        try:
            if kind == "bond":
                a, b = tuple(key)
                cand[frozenset((mapping[a], mapping[b]))] = v
            else:
                c, pair = key
                x, y = tuple(pair)
                cand[(mapping[c], frozenset((mapping[x], mapping[y])))] = v
        except KeyError:
            continue
    rows, own_dev, cand_dev, closer = [], [], [], {"candidate": 0,
                                                   "supplied": 0, "tie": 0}
    for o in outliers:
        atoms = list(o.get("atoms") or ())
        key = _key(atoms, kind)
        exp = o.get("report_mean")
        t_own = own.get(key)
        t_can = cand.get(key)
        d_own = abs(t_own[0] - exp) if (t_own and exp is not None) else None
        d_can = abs(t_can[0] - exp) if (t_can and exp is not None) else None
        if d_own is not None and d_can is not None:
            own_dev.append(d_own)
            cand_dev.append(d_can)
            if d_can < d_own - 1e-9:
                closer["candidate"] += 1
            elif d_own < d_can - 1e-9:
                closer["supplied"] += 1
            else:
                closer["tie"] += 1
        rows.append({"label": _label(atoms, kind),
                     "report_expects": exp,
                     "supplied_target": t_own[0] if t_own else None,
                     "candidate_target": t_can[0] if t_can else None,
                     "supplied_deviation": round(d_own, 4) if d_own is not None else None,
                     "candidate_deviation": round(d_can, 4) if d_can is not None else None})
    n = len(cand_dev)
    return {"kind": kind, "comparable": n, "atoms_mapped": len(mapping),
            "closer_to_the_report": closer,
            "mean_deviation_supplied": round(sum(own_dev) / n, 4) if n else None,
            "mean_deviation_candidate": round(sum(cand_dev) / n, 4) if n else None,
            "rows": rows,
            "what_this_does_not_establish": (
                "the next report's verdict. A target closer to the "
                "archive's expected value moves a refined model toward it; "
                "how far it moves depends on the density, the contacts and "
                "the occupancies, none of which is read here.")}


# ------------------------------------------------------------- torsions

def decompose_torsions(outliers: list) -> dict:
    """Group torsion outliers by the bond they rotate about.

    More than one atom quartet can describe one rotation, so a count of
    torsion outliers overstates the number of distinct conformational
    differences. Grouping by the central bond gives the number of
    rotations and how many outliers each accounts for: seven outliers can
    be three rotations, one of them counted four times.

    On an empty list: zero rotations and `verdict: NO VERDICT`. This is
    not a statement that the model has no torsion outlier.
    """
    by_bond: dict = {}
    for o in outliers:
        atoms = list(o.get("atoms") or ())
        if len(atoms) != 4:
            continue
        central = tuple(sorted((atoms[1], atoms[2])))
        key = (o.get("chain", ""), o.get("resnum"), central)
        by_bond.setdefault(key, []).append("-".join(atoms))
    rotations = [{"chain": k[0], "resnum": k[1],
                  "central_bond": "-".join(k[2]),
                  "torsions": sorted(v), "counted": len(v)}
                 for k, v in sorted(by_bond.items(), key=lambda kv: -len(kv[1]))]
    total = sum(r["counted"] for r in rotations)
    return {"outliers": total, "rotations": len(rotations),
            "by_rotation": rotations,
            "verdict": "NO VERDICT" if not total else "MEASURED",
            "reading": (
                "no torsion outlier was passed in, which is not a statement "
                "that the model has none" if not total else
                f"{total} torsion outlier(s) describe {len(rotations)} "
                f"rotation(s); the largest is counted "
                f"{max(r['counted'] for r in rotations)} time(s)"),
            "what_this_does_not_establish": (
                "whether a rotation should be changed. A torsion outlier is "
                "a statement about conformation, which the density and the "
                "binding site decide, and no restraint dictionary repairs "
                "it.")}


# ------------------------------------------- a report that is only a PDF

#: The archive's own bar for calling a geometry item an outlier.
OUTLIER_BAR = 2.0


def rows_from_report_text(text: str, component: str) -> dict:
    """Outlier rows for one component, out of a validation report's text.

    The XML reader is the preferred route and is what the rest of the
    package uses. This one serves a depositor who holds only the PDF:
    OneDep returns it by default and it is what a collaborator usually
    forwards.

    Two properties of the text route are flagged in the result.

    `stdev_recovered` is true because the PDF table prints the observed
    value, the expected value and the Z but not the sigma, so sigma is
    recovered as `(observed - expected) / z`. That is exact arithmetic on
    three printed numbers and it inherits their rounding. At Z near zero
    it is unusable, so a row with `|z| < 0.5` is returned with a null
    sigma.

    `from_text` is true because the rows come from a layout-extracted
    table rather than from a parser of a declared schema. A report whose
    table wraps differently yields fewer rows, so the count returned is
    the number of rows read, which can be fewer than the report contains.

    Torsion rows are returned as well. The PDF lists torsion outliers by
    atom quartet, the form `decompose_torsions` needs.
    `advise.reference.advise_from_report` takes torsions from this route
    only, so there the text route covers three of the archive's five
    categories where the XML route covers two.
    """
    import re
    comp = re.escape(component.strip().upper())
    out = {"bond": [], "angle": [], "torsion": []}
    # Mol Chain Res Type Atoms Z Observed Ideal
    pair = re.compile(
        r"^\s*\d+\s+(\S+)\s+(\S+)\s+" + comp
        + r"\s+([A-Za-z0-9']+)-([A-Za-z0-9']+)\s+(-?[\d.]+)\s+"
        r"([\d.]+)\s+([\d.]+)\s*$")
    trip = re.compile(
        r"^\s*\d+\s+(\S+)\s+(\S+)\s+" + comp
        + r"\s+([A-Za-z0-9']+)-([A-Za-z0-9']+)-([A-Za-z0-9']+)\s+"
        r"(-?[\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
    quad = re.compile(
        r"^\s*\d+\s+(\S+)\s+(\S+)\s+" + comp
        + r"\s+([A-Za-z0-9']+)-([A-Za-z0-9']+)-([A-Za-z0-9']+)"
        r"-([A-Za-z0-9']+)\s*$")

    def _sigma(obs, exp, z):
        if abs(z) < 0.5:
            return None
        return abs((obs - exp) / z)

    for line in text.splitlines():
        m = quad.match(line)
        if m:
            ch, res, *atoms = m.groups()
            out["torsion"].append({"chain": ch, "resnum": res,
                                   "resname": component, "atoms": atoms})
            continue
        m = trip.match(line)
        if m:
            ch, res, a, b, c, z, obs, exp = m.groups()
            z, obs, exp = float(z), float(obs), float(exp)
            out["angle"].append({"chain": ch, "resnum": res,
                                 "resname": component, "atoms": [a, b, c],
                                 "observed": obs, "z": z,
                                 "report_mean": exp,
                                 "report_stdev": _sigma(obs, exp, z)})
            continue
        m = pair.match(line)
        if m:
            ch, res, a, b, z, obs, exp = m.groups()
            z, obs, exp = float(z), float(obs), float(exp)
            out["bond"].append({"chain": ch, "resnum": res,
                                "resname": component, "atoms": [a, b],
                                "observed": obs, "z": z,
                                "report_mean": exp,
                                "report_stdev": _sigma(obs, exp, z)})
    dropped = {k: sum(1 for r in v if r.get("report_stdev") is None
                      and "observed" in r)
               for k, v in out.items()}
    return {**out,
            "from_text": True,
            "stdev_recovered": True,
            "counts": {k: len(v) for k, v in out.items()},
            "rows_without_a_sigma": dropped,
            "what_this_is": (
                f"the bond, angle and torsion outlier rows this report's "
                f"TEXT lists for {component}. The sigma is recovered as "
                f"(observed - expected) / z because the table does not "
                f"print it, and a row with |z| below 0.5 carries a null "
                f"sigma rather than a large wrong one."),
            "what_this_does_not_establish": (
                "that every row the report contains was read. These come "
                "from a layout-extracted table, so a report that wraps "
                "differently yields fewer rows, and the counts are what "
                "was READ. Prefer the XML through ValidationReport "
                "wherever it exists.")}


# ----------------------------------------------------------- the esds

def esd_profile(path) -> dict:
    """Are this dictionary's uncertainties measurements or placeholders?

    A generator that fails part way can write a dictionary whose targets
    are usable and whose esds are a single fallback value. Such a file
    looks complete and restrains almost nothing: at an esd of 0.2
    Angstrom a bond is free to move 0.2 Angstrom for one sigma of
    penalty. AceDRG writes exactly that on the partial dictionary it
    emits when its COD torsion lookup fails.
    """
    b, a = bonds(path), angles(path)
    bn = sorted({round(v[1], 4) for v in b.values()})
    an = sorted({round(v[1], 3) for v in a.values()})
    # Two findings, reported separately. A large esd restrains almost
    # nothing: at 0.2 Angstrom a bond moves 0.2 for one sigma of penalty. A
    # uniform esd is a different statement: the generator assigned one value
    # per category rather than one per bond type, which is conventional for
    # eLBOW at 0.02 Angstrom and 3 degrees and restrains normally. Keeping
    # the two apart means a dictionary of uniform 0.02 is not described as
    # restraining almost nothing.
    bad_b = [v for v in bn if v >= PLACEHOLDER_BOND_ESD]
    bad_a = [v for v in an if v >= PLACEHOLDER_ANGLE_ESD]
    uniform_b = len(bn) == 1 and len(b) > 3
    uniform_a = len(an) == 1 and len(a) > 3
    too_loose, uniform = [], []
    if bad_b:
        too_loose.append(
            f"bond esd(s) at or above {PLACEHOLDER_BOND_ESD} Angstrom: "
            f"{bad_b}")
    if bad_a:
        too_loose.append(
            f"angle esd(s) at or above {PLACEHOLDER_ANGLE_ESD} degrees: "
            f"{bad_a}")
    if uniform_b:
        uniform.append(f"every one of {len(b)} bonds carries the same esd, "
                       f"{bn[0]} Angstrom")
    if uniform_a:
        uniform.append(f"every one of {len(a)} angles carries the same esd, "
                       f"{an[0]} degrees")
    return {"bonds": len(b), "angles": len(a),
            "distinct_bond_esds": len(bn), "distinct_angle_esds": len(an),
            "bond_esd_range": (bn[0], bn[-1]) if bn else None,
            "angle_esd_range": (an[0], an[-1]) if an else None,
            # a value so large the restraint barely acts
            "esds_too_loose_to_restrain": bool(too_loose),
            "too_loose_why": "; ".join(too_loose),
            "too_loose_reading": (
                "a restraint at this uncertainty barely acts, so refining "
                "against this dictionary will not move the model to its "
                "targets. A generator that failed part way writes exactly "
                "this: targets that look usable beside a single fallback "
                "uncertainty" if too_loose else ""),
            # one value per category, which is weaker information and is
            # not a failure
            "esds_are_uniform": bool(uniform),
            "uniform_why": "; ".join(uniform),
            # When both findings apply, the loose one governs. A dictionary
            # of uniform 0.2 is both uniform and too loose, so the uniform
            # reading states normal restraint only when the value is not
            # itself too loose, and the two readings cannot contradict each
            # other about one file. Otherwise it says only what uniformity
            # adds.
            "uniform_reading": (
                "" if not uniform else
                ("one uncertainty per category rather than one per bond or "
                 "angle type. This is conventional for some generators and "
                 "it restrains normally; what it cannot do is say which "
                 "targets are well determined and which are not, so a "
                 "comparison of Z against this dictionary weights every "
                 "item alike" if not too_loose else
                 "one uncertainty per category rather than one per bond or "
                 "angle type, and it is the loose value reported above, so "
                 "this is one fallback number standing in for every "
                 "uncertainty in the file rather than a generator's "
                 "convention")),
            "what_this_does_not_establish": (
                "that a varying esd is correct, or that a uniform one is "
                "wrong. This reads the spread of the uncertainties and "
                "nothing about the targets beside them.")}
