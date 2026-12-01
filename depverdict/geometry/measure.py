# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Measure a model's covalent geometry against the restraint library.

Reports deviations in units of the library's own standard deviation, which is
what makes a number comparable across bond types and what a refinement
program restrains against. Nothing here changes a model.

The accounting is part of the result. A restraint whose atoms are not all
present in the model cannot be evaluated, and a component the library does not
define has no restraints at all. Both are counted and named rather than
dropped, because an outlier count over an unknown denominator is not a
measurement. A model with no hydrogens modelled, which is most of them at
moderate resolution, legitimately skips every restraint involving one.
"""
from __future__ import annotations

import math

import gemmi

from . import library

# The wwPDB validation report calls a bond or angle an outlier at |Z| > 5,
# and that convention is adopted here so the two are comparable in form. The
# reference values are not the same ones (see library.py), so agreement
# between this Z and a report's Z is an empirical question.
Z_OUTLIER = 5.0
# A plane's deviation is reported as the RMS distance of its atoms from their
# own best-fit plane, over the library's esd for that plane.
PLANE_OUTLIER = 5.0


def _angle_deg(a, b, c) -> float:
    """The angle a-b-c in degrees, b at the apex."""
    u = gemmi.Vec3(a.x - b.x, a.y - b.y, a.z - b.z)
    v = gemmi.Vec3(c.x - b.x, c.y - b.y, c.z - b.z)
    nu = math.sqrt(u.dot(u))
    nv = math.sqrt(v.dot(v))
    if nu == 0.0 or nv == 0.0:
        raise ValueError("an angle has a zero-length arm, so it is undefined")
    cos = max(-1.0, min(1.0, u.dot(v) / (nu * nv)))
    return math.degrees(math.acos(cos))


def plane_rms(points) -> float:
    """RMS distance of points from their own best-fit plane.

    Three points are always coplanar, so a group of three has an RMS of zero
    by construction and carries no information. `_measure_one` counts such a
    group under `uninformative_plane` in the skipped restraints rather than
    as a passing measurement.
    """
    n = len(points)
    cx = sum(p.x for p in points) / n
    cy = sum(p.y for p in points) / n
    cz = sum(p.z for p in points) / n
    # The plane normal is the eigenvector of the scatter matrix with the
    # smallest eigenvalue, taken from numpy's decomposition, since a
    # hand-written one is prone to a sign error.
    import numpy as _np
    m = _np.array([[p.x - cx, p.y - cy, p.z - cz] for p in points])
    _, _, vt = _np.linalg.svd(m, full_matrices=False)
    normal = vt[-1]
    d = m @ normal
    return float(_np.sqrt((d * d).mean()))


#: Every spelling of "this atom has no alternative conformation". NUL is
#: what gemmi returns, and `str.strip()` does not remove it, so a stored
#: copy made with `(a.altloc or "").strip()` keeps it.
EMPTY_ALTLOC = ("", "\x00", "\0", " ")


def normalise_altloc(raw: str) -> str:
    """A stored altloc string, with gemmi's empty markers normalised.

    The string entry point, for a record that kept the label rather than
    the atom. One definition serves both so the two cannot disagree about
    what "no altloc" is.
    """
    return "" if raw in EMPTY_ALTLOC else raw


def altloc_of(atom) -> str:
    """The alternative conformation, with gemmi's empty marker normalised.

    gemmi returns the NUL character for an atom with no alternative
    conformation, and that character is truthy in Python, so `a.altloc or ""`
    keeps it and a test for "has no altloc" fails. Normalised in one place,
    because an unnormalised marker mixes conformers into one restraint.
    """
    return normalise_altloc(atom.altloc)


def _atoms_by_name(res, altloc: str = "") -> tuple:
    """({name: Atom} for one conformation, repeated identities).

    An atom name identifies an atom within a residue, so a restraint is
    evaluated within a single conformation. Atoms with no altloc belong to
    every conformation; atoms carrying one belong to theirs alone. Measuring
    across conformations would compute a distance between two alternatives of
    the same atom, which is not a bond.
    """
    out, repeated = {}, set()
    for a in res:
        al = altloc_of(a)
        if al and al != altloc:
            continue
        if a.name in out:
            repeated.add((a.name, al))
        out[a.name] = a
    return out, sorted(repeated)


def conformations(res) -> list:
    """Every alternative conformation present, or [""] when there are none."""
    alt = sorted({altloc_of(a) for a in res} - {""})
    return alt or [""]


def _measure_one(rt, at: dict, base: dict, rows: list, skipped: dict) -> None:
    """Every evaluable restraint for one residue in one conformation."""
    for b in rt.bonds:
        n1, n2 = b.id1.atom, b.id2.atom
        if n1 not in at or n2 not in at:
            skipped["missing_atom"] += 1
            continue
        if not b.esd:
            skipped["zero_esd"] += 1
            continue
        obs = at[n1].pos.dist(at[n2].pos)
        rows.append({**base, "kind": "bond", "atoms": [n1, n2],
                     "observed": round(obs, 4),
                     "ideal": round(b.value, 4),
                     "esd": round(b.esd, 4),
                     "z": round((obs - b.value) / b.esd, 2)})

    for a in rt.angles:
        n1, n2, n3 = a.id1.atom, a.id2.atom, a.id3.atom
        if n1 not in at or n2 not in at or n3 not in at:
            skipped["missing_atom"] += 1
            continue
        if not a.esd:
            skipped["zero_esd"] += 1
            continue
        try:
            obs = _angle_deg(at[n1].pos, at[n2].pos, at[n3].pos)
        except ValueError:
            skipped["missing_atom"] += 1
            continue
        rows.append({**base, "kind": "angle", "atoms": [n1, n2, n3],
                     "observed": round(obs, 3),
                     "ideal": round(a.value, 3),
                     "esd": round(a.esd, 3),
                     "z": round((obs - a.value) / a.esd, 2)})

    for p in rt.planes:
        names = [i.atom for i in p.ids]
        if any(n not in at for n in names):
            skipped["missing_atom"] += 1
            continue
        if not p.esd:
            skipped["zero_esd"] += 1
            continue
        if len(names) <= 3:
            # Three points define a plane, so their RMS deviation
            # from it is zero whatever the coordinates. Counted as
            # uninformative rather than reported as a pass.
            skipped["uninformative_plane"] += 1
            continue
        rms = plane_rms([at[n].pos for n in names])
        rows.append({**base, "kind": "plane", "atoms": names,
                     "label": p.label,
                     "observed": round(rms, 4), "ideal": 0.0,
                     "esd": round(p.esd, 4),
                     "z": round(rms / p.esd, 2)})

def measure(st: gemmi.Structure, model_index: int = 0) -> dict:
    """Every evaluable bond, angle and plane restraint, with its deviation."""
    codes = {r.name.strip().upper() for ch in st[model_index] for r in ch}
    lib = library.restraints(codes)
    undefined = sorted(codes - set(lib))

    rows, skipped = [], {"missing_atom": 0, "undefined_component": 0,
                         "zero_esd": 0, "uninformative_plane": 0}
    repeated_identities = []
    n_res = 0

    for ch in st[model_index]:
        for res in ch:
            code = res.name.strip().upper()
            if code == "HOH":
                continue
            n_res += 1
            comp = lib.get(code)
            if comp is None:
                skipped["undefined_component"] += 1
                continue
            for _alt in conformations(res):
                at, repeated = _atoms_by_name(res, _alt)
                if repeated:
                    repeated_identities.append(
                        {"chain": ch.name, "seqid": res.seqid.num,
                         "icode": (res.seqid.icode or "").strip(),
                         "comp": code, "altloc": _alt,
                         "repeated": repeated})
                base = {"chain": ch.name, "seqid": res.seqid.num,
                        "icode": (res.seqid.icode or "").strip(),
                        "comp": code, "altloc": _alt}
                _measure_one(comp.rt, at, base, rows, skipped)

    out_b = [r for r in rows if r["kind"] == "bond"
             and abs(r["z"]) > Z_OUTLIER]
    out_a = [r for r in rows if r["kind"] == "angle"
             and abs(r["z"]) > Z_OUTLIER]
    out_p = [r for r in rows if r["kind"] == "plane"
             and r["z"] > PLANE_OUTLIER]

    # The bond deviations in Angstroms are summarised alongside the Z,
    # because the two reference libraries disagree on the standard deviation
    # far more than they disagree on the ideal value. On one structure, at
    # |Z| > 5 against this library, an order of magnitude more bond lengths
    # are outliers than the wwPDB report for the same model lists. The
    # library's median bond esd is 0.01 A and Engh-Huber's
    # are two to four times that, so the same bond is an outlier here and not
    # there. A reader comparing the two counts needs the magnitudes.
    devs = sorted(abs(r["observed"] - r["ideal"])
                  for r in rows if r["kind"] == "bond")
    def _q(xs, f):
        return round(xs[min(len(xs) - 1, int(f * len(xs)))], 4) if xs else None
    bond_dev = {"p50": _q(devs, 0.5), "p90": _q(devs, 0.9),
                "p99": _q(devs, 0.99),
                "max": round(devs[-1], 4) if devs else None,
                "over_0.05A": sum(1 for x in devs if x > 0.05),
                "over_0.10A": sum(1 for x in devs if x > 0.10),
                "over_0.20A": sum(1 for x in devs if x > 0.20)}

    return {
        "library": library.chosen(),
        "residues_examined": n_res,
        "restraints_evaluated": len(rows),
        "restraints_skipped": skipped,
        "components_with_no_library_entry": undefined,
        "repeated_atom_identities": repeated_identities,
        "thresholds": {"bond_z": Z_OUTLIER, "angle_z": Z_OUTLIER,
                       "plane_rms_over_esd": PLANE_OUTLIER},
        "counts": {"bond_outliers": len(out_b), "angle_outliers": len(out_a),
                   "plane_outliers": len(out_p)},
        "bond_deviation_angstroms": bond_dev,
        "outliers": sorted(out_b + out_a + out_p,
                           key=lambda r: -abs(r["z"])),
        "all_restraints": rows,
        "scope": (
            "Deviations from the CCP4 monomer library in units of its own "
            "standard deviations. NOT the Z values a wwPDB validation report "
            "prints, which come from Engh and Huber for protein and from the "
            "Chemical Component Dictionary for ligands. A restraint whose "
            "atoms are not all modelled is counted as skipped and not as "
            "passing. Restraints are evaluated within one alternative "
            "conformation at a time, so a distance is never measured between "
            "two alternatives of the same atom."),
        "counts_are_not_a_report": (
            "These counts are NOT comparable to a validation report's. The "
            "library and the archive are different references and THE "
            "DISAGREEMENT HAS NO CONSISTENT SIGN, so neither count bounds "
            "the other. Measured both ways on real models: an order of "
            "magnitude more bond lengths exceed |Z| 5 against this library "
            "than the report lists, the library being tighter; and an ASN "
            "CA-CB-CG angle is inside |Z| 5 here and beyond it by the report, the "
            "library's esd being 1.5 against the report's implied 1.0, so "
            "the library is looser and misses what the report flags. Use a "
            "report's own outlier list as the thing to fix; this measurement "
            "says where the ideal value is, not which deviations the archive "
            "considers too large."),
    }
