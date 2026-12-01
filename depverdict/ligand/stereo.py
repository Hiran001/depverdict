# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The hand at each stereocentre of a modelled component, and which
stereoisomer in the dictionary it is.

A validation report can flag a centre as WRONG HAND. That says the model's
coordinates and the component's dictionary disagree there; it does not say
which is wrong, and the two readings have opposite remedies. Either the
model was built with the wrong hand for the compound named, and the
coordinates need rebuilding, or the compound is a different stereoisomer
and the code needs changing. This module measures what the coordinates
say, centre by centre, and finds which stereoisomers with the same
connectivity the dictionary holds and how far each is from the model.

The graph is the dictionary's own: atoms and bond orders from the CCD
entry of the code the model uses, hydrogens left out, positions from the
model by atom name.

The verdict at each centre is `ligand.graph.chirality_rows`, the
instrument `ligand.chirality` reports from, so the two never disagree
about one centre. It compares only the centres the dictionary declares R
or S; a centre two of whose substituents are interchangeable in the
dictionary's own connectivity (the non-bridging oxygens of a phosphate)
is not a stereocentre, because the sign there reports which of two
names was written first; and a centre inside the archive's 0.7 A^3
planarity bar, in the model or in the reference conformer, carries no
configuration and is reported as planar or unjudged rather than as a
hand. `differ_at` lists the declared centres whose hand is inverted, and
nothing else.

Where a centre differs, every other stereoisomer in the CCD with the same
connectivity (the first block of its InChIKey) is mapped onto the same
atoms by graph and compared at each centre by CIP label (RDKit), which is
the search for which component the model is.

A stereoisomer the user names is used as given: `assess` then compares the
model with it and searches nothing.

Not established here: which hand is right. The coordinates say what was
modelled. Whether the model or the code is wrong is the depositor's to
say from what was in the crystal, and at the resolution of most
structures the density does not decide a single centre.

ON NOTHING: a component with no stereocentre is reported as having none;
a component whose code the CCD does not hold, or whose dictionary atoms
the model does not carry, is NOT ASSESSED with the reason, never agreed.
"""
from __future__ import annotations

import json
import pathlib
import re

_ORDER = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 12}
_KEY = re.compile(r"^(\S+)\s+InChIKey\s+InChI\s+\S+\s+\"?([A-Z]{14}-[A-Z]{10}-[A-Z])")


def _ccd():
    from . import ccd as _ccdmod
    return _ccdmod.shared()


def _graph(code: str):
    """(mol with the dictionary's ideal coordinates and stereo, atom
    names in mol order). None where the CCD lacks the code."""
    import gemmi
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    txt = _ccd().block_text(code)
    if not txt:
        return None
    b = gemmi.cif.read_string(txt).sole_block()
    at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                     "pdbx_model_Cartn_x_ideal",
                                     "pdbx_model_Cartn_y_ideal",
                                     "pdbx_model_Cartn_z_ideal", "charge"])
    bo = b.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"])
    heavy = [(gemmi.cif.as_string(r[0]), r) for r in at
             if r[1].upper() != "H"]
    ix = {n: i for i, (n, _) in enumerate(heavy)}
    w = Chem.RWMol()
    for n, r in heavy:
        a = Chem.Atom(r[1].capitalize())
        a.SetFormalCharge(int(r[5]) if r[5] not in ("?", ".") else 0)
        w.AddAtom(a)
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
          3: Chem.BondType.TRIPLE, 12: Chem.BondType.AROMATIC}
    for r in bo:
        a1, a2 = gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1])
        if a1 in ix and a2 in ix:
            w.AddBond(ix[a1], ix[a2], bt[_ORDER[r[2].upper()]])
    m = w.GetMol()
    Chem.SanitizeMol(m)
    ideal = []
    for _, r in heavy:
        try:
            ideal.append(tuple(float(r[k]) for k in (2, 3, 4)))
        except ValueError:
            ideal.append(None)
    return m, [n for n, _ in heavy], ideal


def _labels(mol, names, xyz):
    """{atom name: CIP label} and the InChIKey, from 3D positions."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*p))
    m.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(m)
    lab = {names[a.GetIdx()]: a.GetProp("_CIPCode")
           for a in m.GetAtoms() if a.HasProp("_CIPCode")}
    return lab, Chem.MolToInchiKey(m), m


def _neighbours(mol, names, name):
    a = mol.GetAtomWithIdx(names.index(name))
    return sorted(names[n.GetIdx()] for n in a.GetNeighbors())


def _declared_centres(compared: str, ref_names: list, model_names: list,
                      xyz: list):
    """(rows, coverage) from `graph.chirality_rows` for the component
    `compared`, with the model's coordinates on its atoms.

    `ref_names` are the compared component's own heavy-atom names and
    `model_names` the model atoms standing for them, in the same order.
    Each row's `atom` is returned as the model's name. None where the CCD
    holds no such component.
    """
    from . import graph as gr
    comp = _ccd().get(compared)
    if comp is None:
        return None
    els = {a.name: a.element for a in comp.atoms}
    g = gr.graph_from_positions(ref_names,
                                [els.get(n, "") for n in ref_names],
                                xyz, source="model")
    rows, coverage = gr.chirality_rows(g, comp, comp.ideal_coords())
    to_model = dict(zip(ref_names, model_names))
    for r in rows:
        r["atom"] = to_model.get(r["atom"], r["atom"])
    return rows, coverage


def _stated_inchikey(block_text: str) -> str | None:
    """The InChIKey a CCD block states, or None where it states none."""
    for line in (block_text or "").splitlines():
        m = _KEY.match(line)
        if m:
            return m.group(2)
    return None


def ccd_inchikey(code: str) -> str | None:
    """The InChIKey the CCD states for `code`.

    None where the CCD here does not hold the code or states no key for
    it. The same descriptor `inchikey_index` is built from, so a model
    compared with one named code and a model compared with every code
    are held to one standard.
    """
    c = _ccd()
    code = (code or "").strip().upper()
    if not code or code not in c:
        return None
    return _stated_inchikey(c.block_text(code) or "")


def inchikey_from_positions(code: str, positions: dict) -> str | None:
    """The InChIKey of `positions` on `code`'s own dictionary graph.

    `positions` maps the component's heavy-atom names to coordinates. The
    graph, bond orders and charges are the dictionary's, so the key states
    which stereoisomer the coordinates are of that component, and it is
    comparable with `ccd_inchikey(code)`. None where the CCD here does not
    hold the code or where a heavy atom of it has no position: a key over
    part of a molecule is not the molecule's key. Needs RDKit.
    """
    g = _graph((code or "").strip().upper())
    if g is None:
        return None
    mol, names, _ideal = g
    if any(n not in positions for n in names):
        return None
    _lab, key, _m = _labels(mol, names, [tuple(positions[n]) for n in names])
    return key


def inchikey_index(refresh: bool = False) -> dict:
    """{first block of the InChIKey: [(code, full key), ...]} over the CCD,
    cached beside the package's other caches and rebuilt when the CCD
    file changes."""
    c = _ccd()
    src = pathlib.Path(str(getattr(c, "path", "") or ""))
    stamp = (f"{src}:{src.stat().st_size}:{int(src.stat().st_mtime)}"
             if src.is_file() else "unknown")
    from . import ccd as _ccd_mod
    cache = _ccd_mod._cache_dir() / "ccd_inchikeys.json"
    if not refresh and cache.is_file():
        try:
            got = json.loads(cache.read_text())
            if got.get("stamp") == stamp:
                return got["index"]
        except Exception:                                     # noqa: BLE001
            pass
    idx: dict = {}
    for code in c.codes():
        txt = c.block_text(code) or ""
        for line in txt.splitlines():
            m = _KEY.match(line)
            if m:
                idx.setdefault(m.group(2)[:14], []).append([m.group(1),
                                                            m.group(2)])
                break
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"stamp": stamp, "index": idx}))
    except OSError:
        pass
    return idx


def assess(model: str, chain: str, seqid: int, code: str, *,
           supplied: str | None = None) -> dict:
    """The model's hand at every centre of `code` at chain/seqid.

    `supplied` is a CCD code the user states the compound is: the model is
    then compared with that stereoisomer and nothing is searched.
    """
    import gemmi
    from rdkit import Chem
    code = (code or "").strip().upper()
    out: dict = {"where": f"{chain}/{seqid}", "code": code,
                 "what_this_does_not_establish": (
                     "which hand is right. The coordinates say what was "
                     "modelled; whether the model or the code is wrong is "
                     "the depositor's to say from what was in the crystal")}
    g = _graph(supplied.strip().upper() if supplied else code)
    if g is None:
        out.update({"assessed": False, "why": (
            f"the CCD here holds no {supplied or code}, so its "
            f"stereocentres cannot be read")})
        return out
    mol, names, ideal = g
    ref_names = list(names)
    st = gemmi.read_structure(str(model))
    res = next((r for ch in st[0] if ch.name == chain for r in ch
                if r.seqid.num == int(seqid)), None)
    if res is None:
        out.update({"assessed": False,
                    "why": f"the model has no residue {chain}/{seqid}"})
        return out
    pos = {a.name: a.pos for a in res}
    if supplied:
        # The supplied component's atom names need not be the model's, so
        # its graph is mapped onto the model's own component by graph.
        own = _graph(code)
        if own is None:
            out.update({"assessed": False, "why": (
                f"the CCD here holds no {code}, the code the model uses, so "
                f"its atoms cannot be mapped onto {supplied}")})
            return out
        omol, onames, _ = own
        match = omol.GetSubstructMatch(mol)
        if not match:
            out.update({"assessed": False, "why": (
                f"{supplied} does not have the connectivity of {code}, so "
                f"the model's atoms cannot be read as {supplied}")})
            return out
        names = [onames[j] for j in match]
    missing = [n for n in names if n not in pos]
    if missing:
        out.update({"assessed": False, "why": (
            f"the model does not carry {len(missing)} of the dictionary's "
            f"heavy atoms ({', '.join(missing[:6])}), so the centres they "
            f"define cannot be read"), "missing_atoms": missing})
        return out
    xyz = [(pos[n].x, pos[n].y, pos[n].z) for n in names]
    lm, km, mm = _labels(mol, names, xyz)
    if any(p is None for p in ideal):
        ld, kd = {}, None
    else:
        ld, kd, _ = _labels(mol, names, ideal)
    compared = supplied.strip().upper() if supplied else code
    got = _declared_centres(compared, ref_names, names, xyz)
    if got is None:
        out.update({"assessed": False, "why": (
            f"the CCD here gives no parsed definition of {compared}, so "
            f"no centre can be judged")})
        return out
    rows, coverage = got
    from . import graph as gr
    differ = sorted(r["atom"] for r in rows if r["verdict"] == gr.INVERTED)
    planar = sorted(r["atom"] for r in rows
                    if r["verdict"] == gr.PLANAR_IN_MODEL)
    judged = [r for r in rows if r["verdict"] in (gr.AGREES, gr.INVERTED)]
    declared = {r["atom"] for r in rows}
    out.update({
        "assessed": True,
        "compared_with": compared,
        "identity_supplied_by_the_user": bool(supplied),
        "centres": {r["atom"]: {
            "verdict": r["verdict"], "why": r["why"],
            "dictionary_declares": r["ccd_stereo"],
            "chiral_volume_model_A3": r["chiral_volume_model_A3"],
            "chiral_volume_dictionary_A3": r["chiral_volume_ccd_A3"],
            "model": lm.get(r["atom"]), "dictionary": ld.get(r["atom"]),
            "bonded_to": _neighbours(mol, names, r["atom"])}
            for r in rows},
        "n_centres": len(judged),
        "differ_at": differ,
        "planar_in_model": planar,
        "not_judged": {r["atom"]: r["verdict"] for r in rows
                       if r["verdict"] not in (gr.AGREES, gr.INVERTED,
                                               gr.PLANAR_IN_MODEL)},
        "coverage": coverage,
        "labelled_but_not_declared": sorted(
            n for n in set(lm) | set(ld) if n not in declared),
        "basis": ("signed chiral volume over three named neighbours at "
                  "each centre the dictionary declares R or S, model "
                  "against the dictionary's own conformer "
                  "(ligand.graph.chirality_rows)"),
        "model_inchikey": km, "dictionary_inchikey": kd,
        "inchikeys_agree": km == kd,
        "inchikeys_note": (
            "the InChIKeys are computed from the 3D positions and cover "
            "every centre RDKit perceives, including centres the "
            "dictionary declares no configuration for, and double-bond "
            "geometry. A difference there is not a hand verdict"),
        "agrees": not differ and not planar})
    if planar:
        out["planar_reading"] = (
            f"the model's centre(s) {', '.join(planar)} sit inside the "
            f"archive's {gr.PLANAR_BAR_A3} A^3 planarity bar, so no hand "
            f"is modelled there. That is a question for refinement and its "
            f"restraints, not a choice between stereoisomers")
    if supplied or not differ:
        return out
    # The CCD's stereoisomers with this connectivity, each mapped onto the
    # model's atoms by graph and compared at every centre.
    same = inchikey_index().get(km[:14], [])
    isomers = []
    for other, key in same:
        g2 = _graph(other)
        if g2 is None or any(p is None for p in g2[2]):
            continue
        m2, n2, i2 = g2
        lab2, _, mol2 = _labels(m2, n2, i2)
        match = mol2.GetSubstructMatch(mol)
        if not match:
            continue
        cip = {names[i]: lab2[n2[j]] for i, j in enumerate(match)
               if n2[j] in lab2}
        isomers.append({"code": other, "inchikey": key,
                        "differs_from_the_model_at": sorted(
                            n for n in cip if lm.get(n) != cip[n]),
                        "is_the_modelled_stereoisomer": key == km})
    isomers.sort(key=lambda x: (len(x["differs_from_the_model_at"]),
                                x["code"]))
    exact = [x["code"] for x in isomers if x["is_the_modelled_stereoisomer"]]
    out["stereoisomers_in_the_dictionary"] = isomers
    out["modelled_stereoisomer_in_the_dictionary"] = exact or None
    out["reading"] = (
        f"the model's hand differs from {code} at {', '.join(differ)}. "
        + (f"The modelled stereoisomer is {', '.join(exact)} in the "
           f"dictionary, so either the code should be that, or the model "
           f"was built with the wrong hand for {code}."
           if exact else
           f"No component in the dictionary is the modelled stereoisomer; "
           f"the nearest is {isomers[0]['code']}, differing at "
           f"{', '.join(isomers[0]['differs_from_the_model_at']) or 'none'}. "
           f"Either the model was built with the wrong hand for the compound "
           f"named, or the compound is a stereoisomer the dictionary does "
           f"not hold."
           if isomers else
           "The dictionary holds no other stereoisomer with this "
           "connectivity."))
    return out
