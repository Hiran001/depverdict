# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whether a model agrees with the component it declares, at named sites.

This is the measurement a correction toward the declared component is
kept on (criteria version 10, `refine.cycle`). The component is the one
the model already names at each site: the chemical component code of a
ligand, whose dictionary declares the stereochemistry of the compound,
or the code of a polymer residue, whose dictionary declares the hand at
its C-alpha (L for a standard residue, D for a D code such as DSN or DAL).

A site is a dict with `chain`, `seqid` and `kind`, which is `ligand` or
`residue`, and optionally `icode` and `code`. Where `code` is given it
must be the code the model carries at the site.

  ligand   `depverdict.ligand.stereo.assess` at the site: every centre the
           dictionary declares R or S is read from the model by signed
           chiral volume. The site agrees when every declared centre was
           judged and none is inverted or planar.
  residue  the signed chiral volume at CA over N, C and CB, against the
           sign the monomer library declares for that code's CA. A
           residue whose library entry declares no centre at CA (glycine)
           has nothing to agree with and is not measured.

`agrees` is True only when every site was measured and agrees, False when
any measured site disagrees, and None when a site could not be measured
and none disagrees. None is not a pass: the judge reports the cycle as
not judged.

ON NOTHING: an empty site list returns `agrees` None with the reason, so
an operation that names no site cannot be kept on this rule.
"""
from __future__ import annotations

import pathlib

LIGAND = "ligand"
RESIDUE = "residue"


def _residue(st, chain: str, seqid: int, icode: str = ""):
    for ch in st[0]:
        if ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num == int(seqid) and (r.seqid.icode or " ").strip() \
                    == (icode or "").strip():
                return r
    return None


def _declared_ca_sign(code: str):
    """(+1 or -1, the library file read) for the CA centre of `code`, or
    (None, reason)."""
    import gemmi
    from ..geometry import library as _lib
    try:
        ml = _lib.monomer_lib([code])
    except Exception as exc:                                  # noqa: BLE001
        return None, f"no monomer library could be read: {exc}"
    if code not in _lib.loaded_components(ml):
        return None, (f"the monomer library here defines no {code}, so the "
                      f"hand it declares at CA cannot be read")
    for ch in ml.monomers[code].rt.chirs:
        if ch.id_ctr.atom == "CA":
            over = (ch.id1.atom, ch.id2.atom, ch.id3.atom)
            if ch.sign == gemmi.ChiralityType.Positive:
                return +1, over
            if ch.sign == gemmi.ChiralityType.Negative:
                return -1, over
            return None, (f"the library declares no single hand at the CA "
                          f"of {code}")
    return None, f"the library declares no centre at the CA of {code}"


def _residue_site(st, site: dict) -> dict:
    r = _residue(st, site["chain"], site["seqid"], site.get("icode", ""))
    row = {"site": dict(site), "kind": RESIDUE}
    if r is None:
        return {**row, "agrees": None,
                "why": f"the model has no residue {site['chain']}/"
                       f"{site['seqid']}"}
    code = r.name.strip().upper()
    if site.get("code") and site["code"].strip().upper() != code:
        return {**row, "agrees": None, "code": code,
                "why": (f"the site names {site['code']} and the model "
                        f"carries {code} there")}
    sign, atoms = _declared_ca_sign(code)
    if sign is None:
        return {**row, "agrees": None, "code": code, "why": atoms}
    pos = {}
    for name in ("CA",) + tuple(atoms):
        a = r.find_atom(name, "*")
        if a is None:
            return {**row, "agrees": None, "code": code,
                    "why": f"the model has no {name} at {code} "
                           f"{site['chain']}/{site['seqid']}"}
        pos[name] = a.pos
    c, p1, p2, p3 = (pos["CA"], pos[atoms[0]], pos[atoms[1]],
                     pos[atoms[2]])
    vol = (p1 - c).dot((p2 - c).cross(p3 - c))
    model_sign = 1 if vol > 0 else -1 if vol < 0 else 0
    return {**row, "code": code, "centre": "CA",
            "over": list(atoms), "chiral_volume_model_A3": round(vol, 3),
            "library_declares": "positive" if sign > 0 else "negative",
            "agrees": model_sign == sign,
            "why": ("the signed chiral volume at CA over "
                    f"{', '.join(atoms)} is {vol:+.3f} A^3 and the "
                    f"library declares it "
                    + ("positive" if sign > 0 else "negative"))}


def _ligand_site(model: str, st, site: dict) -> dict:
    row = {"site": dict(site), "kind": LIGAND}
    r = _residue(st, site["chain"], site["seqid"], site.get("icode", ""))
    if r is None:
        return {**row, "agrees": None,
                "why": f"the model has no residue {site['chain']}/"
                       f"{site['seqid']}"}
    code = r.name.strip().upper()
    if site.get("code") and site["code"].strip().upper() != code:
        return {**row, "agrees": None, "code": code,
                "why": (f"the site names {site['code']} and the model "
                        f"carries {code} there")}
    try:
        from ..ligand import stereo as _stereo
        got = _stereo.assess(model, site["chain"], int(site["seqid"]), code)
    except ImportError as exc:
        return {**row, "agrees": None, "code": code,
                "why": f"the stereo assessment could not run: {exc}"}
    if not got.get("assessed"):
        return {**row, "agrees": None, "code": code,
                "why": got.get("why") or "not assessed"}
    unjudged = got.get("not_judged") or {}
    if unjudged:
        return {**row, "agrees": None, "code": code,
                "differ_at": got.get("differ_at"),
                "why": (f"{len(unjudged)} declared centre(s) could not be "
                        f"judged: {', '.join(sorted(unjudged))}")}
    return {**row, "code": code, "agrees": bool(got.get("agrees")),
            "n_centres": got.get("n_centres"),
            "differ_at": got.get("differ_at"),
            "planar_in_model": got.get("planar_in_model"),
            "why": ("every centre the dictionary declares agrees"
                    if got.get("agrees") else
                    "inverted at " + ", ".join(got.get("differ_at") or [])
                    + ((" and planar at "
                        + ", ".join(got.get("planar_in_model")))
                       if got.get("planar_in_model") else ""))}


def agreement(model: str, sites) -> dict:
    """The model's agreement with its declared component at each site."""
    import gemmi
    sites = list(sites or [])
    out = {"model": str(model), "sites": [], "measured_by": (
        "depverdict.refine.composition.agreement: ligand.stereo.assess at a "
        "ligand, the signed chiral volume at CA against the monomer "
        "library at a residue")}
    if not sites:
        out.update({"agrees": None, "why": (
            "the operation named no site it corrected, so agreement with "
            "the declared component was not measured")})
        return out
    if not pathlib.Path(str(model)).is_file():
        out.update({"agrees": None, "why": f"no model at {model}"})
        return out
    st = gemmi.read_structure(str(model))
    for s in sites:
        kind = str(s.get("kind", "")).lower()
        if kind == RESIDUE:
            out["sites"].append(_residue_site(st, s))
        elif kind == LIGAND:
            out["sites"].append(_ligand_site(model, st, s))
        else:
            out["sites"].append({"site": dict(s), "agrees": None,
                                 "why": f"unknown site kind {kind!r}"})
    verdicts = [x["agrees"] for x in out["sites"]]
    if any(v is False for v in verdicts):
        out["agrees"] = False
    elif all(v is True for v in verdicts):
        out["agrees"] = True
    else:
        out["agrees"] = None
    out["summary"] = "; ".join(
        f"{x['site'].get('chain')}/{x['site'].get('seqid')} "
        f"{x.get('code', '?')}: "
        + ("agrees" if x["agrees"] is True else "differs"
           if x["agrees"] is False else "not measured")
        for x in out["sites"])
    if out["agrees"] is None:
        out["why"] = "; ".join(x["why"] for x in out["sites"]
                               if x["agrees"] is None)
    return out
