# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ligand stereocentres modelled at the opposite hand to the declared
component: measured on every component, and rebuilt where they are.

The declared component is the one the model names at the site: its
Chemical Component Dictionary code, which a depositor may have set by
naming the compound (`ligand.by_name`). Its definition declares the hand
at each stereocentre. `ligand.stereo.assess` reads the hand the
coordinates carry at each of those centres, by signed chiral volume, and
`measure` reports that for every component of four or more heavy atoms
that is not water or a standard polymer residue.

`rebuild_hand` corrects the centres `assess` finds inverted. It rebuilds
the component with the stereochemistry of its own definition and refines
the result:

  1. The molecule is built with RDKit from the dictionary entry: every
     atom, its element, charge and bonds, and the hand at each centre read
     from the entry's ideal coordinates. The CIP label at each declared
     centre is compared with the label the entry states and a difference
     raises, so a molecule that is not the component is never placed.
  2. The atoms an inversion moves are named per inverted centre. Removing
     the centre splits the heavy-atom graph into branches; the centre and
     one branch move, which is the exchange of that substituent with the
     centre's hydrogen. The branch moved is the one carrying the fewest
     declared centres the model already has right, then the fewest
     atoms, and never one carrying a covalently linked atom; a centre
     with four heavy branches moves two.
  3. The search also places the pendant groups beside the inversion
     (`freed_by_rotation`): a group on the far side of one rotatable bond
     with no rotatable bond inside it (a carboxylate, an acyl carbonyl,
     a ring on a single bond), attached to a moved atom or to a rigid
     group that carries an anchor. Its orientation is one torsion the
     model fixes and the definition does not, and an inversion beside it
     changes what that torsion should be. In these two searches a
     covalently linked atom stays where it is modelled: a group carrying
     one is freed only where the linked atom is the group's own
     attachment atom, which a turn about that bond does not move.
  4. Each rigid ring system of the component (the ring atoms and every
     atom joined to them by a bond that is not rotatable) that carries no
     inverted centre, no atom the inversion moves and no linked atom
     anchors a search of its own, in which every other heavy atom the
     model carries is placed, the linked atom included. A placement that
     moves the linked atom keeps its bond to the partner atom within
     `LINK_IDEAL_TOLERANCE_A` of the link's ideal length, read from the
     description the refinement restrains the bond to
     (`refine.covalent.link_ideals`); where that cannot be read, these
     searches do not run and the record says why. The atoms any search
     places are the PLACED atoms, reported as `moved`; every other heavy
     atom the model carries is held at its modelled position.
  5. Conformers are embedded from the definition (`N_CONFORMERS`, seeded,
     so a run is reproducible) and each is superposed on its search's
     anchors: the held atoms within `ANCHOR_SHELL` bonds of a placed one,
     or the ring system. A freed atom is never an anchor, so a conformer
     is not required to repeat the model's orientation of a group the
     search places. A conformer that does not superpose on the anchors
     within `ANCHOR_RMSD_BAR_A` is not placed, and every conformer that
     does is scored.
  6. On each placed conformer every rotatable torsion whose moving atoms
     (the far side of the bond, the axis atom excluded) are all placed is
     turned, one at a time from the anchors outward, to the value the map
     scores highest at the placed atoms (mean sigma). The map is an omit
     difference map computed from the model with the placed atoms taken
     out (`maps_from_model`), so a placement is not scored on density
     those atoms put into the phases; where that cannot be computed, the
     current 2mFo-DFc, and the record says which. A placement whose
     placed atoms come within the contact bars of the surrounding model
     or of the component's own atoms more than three bonds away, or whose
     bonds to the held atoms stray from the definition's lengths, is
     ranked after every placement that does not. Every placement is
     checked at every declared centre, and where the component is
     covalently linked, at the link (`link_geometry`): each placed atom
     bonded to the linked atom keeps its distance to the partner atom
     within `BOUNDARY_BOND_TOLERANCE_A` of the one the definition gives,
     the partner taking the place of the definition's hydrogen on the
     linked atom, the linked atom itself, where a placement moves it,
     keeps its bond to the partner within `LINK_IDEAL_TOLERANCE_A` of the
     link's ideal, and no placed atom comes within the contact bars of the
     partner residue more than three bonds away through the link. A
     placement that fails either check is not offered. Each placement
     carries the same density reading with its placed atoms translated
     `CONTROL_SHIFT_A` away, so whether the map informs the choice is
     visible.
  7. The held atoms keep their coordinates and the placed atoms take the
     chosen placement's, written as row edits of `_atom_site` through the
     shared coordinate writer, with the component's own atom names. The
     model is then refined LOCALLY (`refine.local.neighbourhood`): the
     component, every residue in contact with it and every residue
     linked to it are refined, the rest held, through `refine.refmac.run`,
     which refines a covalently linked component through the link route, the
link's bond restrained to its ideal. Coordinates only: every atom's isotropic
residual B and occupancy and the TLS tensors are held
(`refmac.run(positions_only=True)`); in a TLS model a moved atom's written B
follows the group to its new position.

The search runs in several spaces, pooled under one ranking. In the `held`
space every atom outside the inversion stays where the model has it and
the anchors are the held atoms beside the inverted ones, which is the
search a correctly modelled remainder needs: it places only the inverted
atoms. In the `freed` space the pendant groups are placed too. In each
`ring_N` space the component is placed on one ring system, with the
linked atom free under the link's ideal. Every space is scored over the
same placed atoms on the same omit map, so the ranking (contacts, then
density, then superposition) is one ordering over all of them; each
placement names its space.

The map chooses among placements that all carry the component's hand.
It does not decide the hand: the definition does. The reading the
placement was chosen on, at the placed atoms as modelled and as rebuilt
and with the rebuilt atoms translated `CONTROL_SHIFT_A` away, is in the
record under `density`. The density REPORTED for the rebuild is the
refined omit reading (`refine.local.refined_omit_reading`) at each placed
atom's original and rebuilt position, under `density_refined_omit`, with
the same refinement on the input without the rebuild beside it under
`paired_baseline`. Neither reading decides anything. The placement is a starting
model for the refinement, not a fit: the search samples the embedded
conformers and the torsions above, and the refinement moves the atoms
from there. At the resolution of most
structures the map does not separate the two hands at one centre.

What is kept is decided by the cycle's judge (criteria version 10): the
refined model must agree with the declared component at every declared
centre, and against the paired baseline, measured by the judge as the
paired twin, R-free must not be worse beyond the pair's interval,
clashscore not higher by more than 1.0 and the clash contacts at the atoms
the rebuild moved (`moved_atoms` in the record) at most 2 more, with the
twin against the cycle's input meeting the same two bars on R-free and
clashscore.

ON NOTHING: a component whose centres all agree raises
`geometry.fix.NothingProposed`, which a cycle records as declined on the
evidence. Without RDKit or REFMAC, `HandCorrectionCouldNotRun` is raised
before anything is written, which is a could-not-run and not a result.
Where the component is covalently linked and refmacat or AceDRG is
absent, that is found when the refinement starts: the rebuilt model is
then already in the operation's own directory, nothing is offered as a
result (`output` is None), and the same exception is raised.

Not established here: that the declared component is the compound in the
crystal. That is the depositor's statement, through the code or the name.
"""
from __future__ import annotations

import json
import math
import pathlib

#: Conformers embedded per rebuild, and the seed that makes the set
#: reproducible.
N_CONFORMERS = 120
SEED = 20261128

#: A conformer is placed only where its held atoms superpose on the
#: model's within this RMSD.
ANCHOR_RMSD_BAR_A = 0.5

#: The superposition uses the held atoms within this many bonds of a
#: moved atom.
ANCHOR_SHELL = 2

#: A placement that moves a covalently linked atom keeps that atom's bond
#: to its partner within this of the link's ideal length, the length the
#: refinement restrains the bond to.
LINK_IDEAL_TOLERANCE_A = 0.25

#: The torsion steps on the moved atoms: two passes of a full turn at the
#: first, so each torsion is chosen again once the others have moved, then
#: half that step either side at the second.
TORSION_STEP_DEG = 30
TORSION_FINE_DEG = 5

#: Heavy-atom contacts that rank a placement after every placement with
#: none: a pair involving carbon or sulfur closer than the first, a pair
#: of nitrogen and oxygen atoms closer than the second.
CONTACT_BAR_A = 2.6
POLAR_CONTACT_BAR_A = 2.4

#: A bond from a moved atom to a held one further than this from the
#: definition's length counts against a placement as a contact does.
BOUNDARY_BOND_TOLERANCE_A = 0.35

#: How far the rebuilt atoms are translated for the density control.
CONTROL_SHIFT_A = 3.0

#: Components this module reads: four or more heavy atoms, not water,
#: not a standard polymer residue.
MIN_HEAVY_ATOMS = 4


class HandCorrectionCouldNotRun(RuntimeError):
    """A tool the rebuild needs is absent. Nothing is offered as a result,
    and the record's `output` is None."""
    #: A tool or input this correction needs is absent here, which holds
    #: at every site of the model, so the correction is closed for the
    #: rest of the run and the run continues (`depverdict.refusal`).
    scope = "ROUTE"

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


class HandNotCorrectable(ValueError):
    """The rebuild cannot be carried out as asked. Nothing is offered as a
    result."""
    #: A property of this site stops the correction, and it says nothing
    #: about any other site (`depverdict.refusal`).
    scope = "SITE"

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------

def _is_read(res) -> bool:
    import gemmi
    if res.is_water():
        return False
    if len([a for a in res if not a.element.is_hydrogen]) < MIN_HEAVY_ATOMS:
        return False
    info = gemmi.find_tabulated_residue(res.name)
    return not (info and (info.is_amino_acid() or info.is_nucleic_acid()))


def _linked_atoms(st, chain: str, seqid: int) -> list:
    """The atom names of this residue that a covalent `_struct_conn`
    record joins to another residue."""
    import gemmi
    out = []
    for con in st.connections:
        if con.type != gemmi.ConnectionType.Covale:
            continue
        for here, there in ((con.partner1, con.partner2),
                            (con.partner2, con.partner1)):
            if here.chain_name == chain and here.res_id.seqid.num == seqid \
                    and not (there.chain_name == chain
                             and there.res_id.seqid.num == seqid):
                out.append({"atom": here.atom_name,
                            "partner_chain": there.chain_name,
                            "partner_seqid": there.res_id.seqid.num,
                            "partner_comp": there.res_id.name,
                            "partner_atom": there.atom_name})
    return out


def _declared_centre_count(code: str):
    """How many atoms the dictionary's definition of `code` declares R or
    S. None where the dictionary here does not define `code`."""
    from . import stereo as _stereo
    try:
        comp = _stereo._ccd().get(code)
    except Exception:                                         # noqa: BLE001
        return None
    if comp is None:
        return None
    return sum(1 for a in comp.atoms
               if (getattr(a, "stereo", "") or "") in ("R", "S"))


def measure(model: str) -> dict:
    """The hand at every declared centre of every component read.

    Returns `rows`, one per component, each with `where`, `code`,
    `assessed`, `differ_at`, `planar_in_model`, `not_judged`,
    `n_centres`, `modelled_stereoisomer_in_the_dictionary`,
    `linked_atoms`, `altlocs`, and for a component not assessed `why`
    and `declares_centres` (how many centres its definition declares,
    None where the dictionary here does not define it); `n_read`;
    `n_differ`, the components with at least one inverted centre;
    `n_assessed`; and `n_not_assessed`, the components whose hand could
    not be read although their definition declares a centre or is not
    available here. A component not assessed whose definition declares
    no centre has no hand to read and is counted in neither.

    ON A COMPONENT NOT ASSESSED: not a negative. It counts in
    `n_not_assessed`, not in `n_differ`, and a caller reporting the set
    as measured and empty must say how many were not read.

    Raises ImportError where RDKit is absent: nothing was compared.
    """
    import gemmi
    from . import stereo as _stereo
    import rdkit  # noqa: F401  the measurement needs it; absent is NOT MEASURED
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    rows = []
    for ch in st[0]:
        for r in ch:
            if not _is_read(r):
                continue
            where = f"{ch.name}/{r.seqid.num}"
            h = _stereo.assess(str(model), ch.name, r.seqid.num, r.name)
            row = {"where": where, "code": r.name.strip().upper(),
                   "assessed": bool(h.get("assessed")),
                   "differ_at": list(h.get("differ_at") or []),
                   "planar_in_model": list(h.get("planar_in_model") or []),
                   "not_judged": sorted(h.get("not_judged") or {}),
                   "n_centres": h.get("n_centres"),
                   "modelled_stereoisomer_in_the_dictionary": list(
                       h.get("modelled_stereoisomer_in_the_dictionary")
                       or []),
                   "linked_atoms": sorted({x["atom"] for x in
                                           _linked_atoms(st, ch.name,
                                                         r.seqid.num)}),
                   "altlocs": any(a.altloc not in ("\x00", " ", "")
                                  for a in r)}
            if not h.get("assessed"):
                row["why"] = h.get("why")
                row["declares_centres"] = _declared_centre_count(row["code"])
            rows.append(row)
    return {"rows": rows, "n_read": len(rows),
            "n_differ": sum(1 for x in rows if x["differ_at"]),
            "n_assessed": sum(1 for x in rows if x["assessed"]),
            "n_not_assessed": sum(1 for x in rows if not x["assessed"]
                                  and x.get("declares_centres") != 0),
            "measured_by": (
                "depverdict.ligand.hand.measure: ligand.stereo.assess at "
                "every component of four or more heavy atoms that is not "
                "water or a standard polymer residue, against the "
                "component the model names there")}


# --------------------------------------------------------------------------
# the molecule from the dictionary
# --------------------------------------------------------------------------

_ORDER = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 12}


def _component_molecule(code: str):
    """(mol with every atom and the definition's hand, names in mol order,
    {declared centre: stated CIP label}, ideal coordinates by name)."""
    import gemmi
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    from . import ccd as _ccd
    txt = _ccd.shared().block_text(code)
    if not txt:
        raise HandNotCorrectable(
            f"the dictionary here holds no {code}, so its stereochemistry "
            f"cannot be read. Nothing was written.")
    b = gemmi.cif.read_string(txt).sole_block()
    at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge",
                                     "pdbx_model_Cartn_x_ideal",
                                     "pdbx_model_Cartn_y_ideal",
                                     "pdbx_model_Cartn_z_ideal",
                                     "?pdbx_stereo_config"])
    bo = b.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2",
                                     "value_order"])
    w = Chem.RWMol()
    names, ideal, stated = [], {}, {}
    for r in at:
        name = gemmi.cif.as_string(r[0])
        el = gemmi.cif.as_string(r[1]).strip().capitalize()
        a = Chem.Atom(el if el != "D" else "H")
        ch = gemmi.cif.as_string(r[2])
        a.SetFormalCharge(int(float(ch)) if ch not in ("?", ".", "") else 0)
        a.SetNoImplicit(True)
        w.AddAtom(a)
        names.append(name)
        try:
            ideal[name] = tuple(float(r[k]) for k in (3, 4, 5))
        except ValueError:
            ideal[name] = None
        if r.has(6):
            cfg = gemmi.cif.as_string(r[6]).strip().upper()
            if cfg in ("R", "S"):
                stated[name] = cfg
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
          3: Chem.BondType.TRIPLE, 12: Chem.BondType.AROMATIC}
    ix = {n: i for i, n in enumerate(names)}
    for r in bo:
        a1, a2 = gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1])
        if a1 in ix and a2 in ix:
            w.AddBond(ix[a1], ix[a2], bt[_ORDER[r[2].upper()]])
    m = w.GetMol()
    Chem.SanitizeMol(m)
    missing = [n for n in names if ideal[n] is None]
    if missing:
        raise HandNotCorrectable(
            f"the dictionary's {code} carries no ideal coordinates for "
            f"{', '.join(missing[:6])}, so the hand of its definition "
            f"cannot be read from them. Nothing was written.")
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, n in enumerate(names):
        conf.SetAtomPosition(i, Point3D(*ideal[n]))
    m.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(m)
    return m, names, stated, ideal


def _cip(mol, names) -> dict:
    from rdkit.Chem import rdCIPLabeler
    from rdkit import Chem
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    return {names[a.GetIdx()]: a.GetProp("_CIPCode") for a in m.GetAtoms()
            if a.HasProp("_CIPCode")}


def _volume(p, c, a1, a2, a3) -> float:
    import numpy as np
    return float(np.dot(p[a1] - p[c], np.cross(p[a2] - p[c], p[a3] - p[c])))


# --------------------------------------------------------------------------
# what an inversion moves
# --------------------------------------------------------------------------

def _heavy_graph(mol, names, carried: set) -> dict:
    g = {n: set() for n in names
         if mol.GetAtomWithIdx(names.index(n)).GetAtomicNum() > 1
         and n in carried}
    for b in mol.GetBonds():
        a, c = names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()]
        if a in g and c in g:
            g[a].add(c)
            g[c].add(a)
    return g


def _branches(g: dict, centre: str) -> list:
    """Components of the graph with `centre` removed, each with the
    neighbours of `centre` it contains."""
    seen, out = set(), []
    for start in sorted(g[centre]):
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            x = stack.pop()
            if x in comp or x == centre:
                continue
            comp.add(x)
            stack.extend(y for y in g[x] if y not in comp and y != centre)
        seen |= comp
        out.append({"atoms": comp,
                    "neighbours": sorted(n for n in g[centre] if n in comp)})
    return out


def moved_by_inversion(g: dict, inverted: list, linked: set,
                       agreeing: set = frozenset()) -> tuple:
    """(moved atom names, per-centre plan). Raises HandNotCorrectable
    where an inversion would move a linked atom or cannot be named.

    At each inverted centre the branch moved is the one carrying the
    fewest declared centres the model already has right (`agreeing`),
    then the fewest atoms, and never a branch carrying a linked atom; two
    branches move where the centre has four heavy branches. At least one
    branch is held."""
    moved, plan = set(), {}
    for c in inverted:
        if c in linked:
            raise HandNotCorrectable(
                f"{c} is itself the covalently linked atom, and inverting it "
                f"would move the link. Nothing was written.")
        br = _branches(g, c)
        free = sorted((b for b in br if not (b["atoms"] & linked)),
                      key=lambda b: (len(b["atoms"] & set(agreeing)),
                                     len(b["atoms"]), sorted(b["atoms"])))
        k = 2 if len(br) >= 4 else 1
        if len(br) < 2 or len(free) < k or len(br) - k < 1:
            raise HandNotCorrectable(
                f"{c} cannot be inverted without moving a covalently "
                f"linked atom or the ring it sits in: its heavy "
                f"neighbours fall into {len(br)} branch(es), "
                f"{len(free)} carrying no linked atom. Nothing was "
                f"written.")
        choose = free[:k]
        mv = set().union(*(b["atoms"] for b in choose)) | {c}
        plan[c] = {"moves": sorted(mv),
                   "holds_branches_at": sorted(
                       n for b in br if b not in choose
                       for n in b["neighbours"])}
        moved |= mv
    return moved, plan


def _far_side(g: dict, p: str, q: str) -> set:
    """Heavy atoms reached from q without passing through p, q included."""
    seen, stack = set(), [q]
    while stack:
        x = stack.pop()
        if x in seen or x == p:
            continue
        seen.add(x)
        stack.extend(y for y in g.get(x, ()) if y not in seen and y != p)
    return seen


def rigid_groups(g: dict, rotatable: set) -> dict:
    """{atom: frozenset of its rigid group}: the components of the heavy
    graph once every rotatable bond is cut."""
    cut = {frozenset(b) for b in rotatable}
    out = {}
    for start in sorted(g):
        if start in out:
            continue
        comp, stack = set(), [start]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(y for y in g[x] if y not in comp
                         and frozenset((x, y)) not in cut)
        fz = frozenset(comp)
        for x in comp:
            out[x] = fz
    return out


def freed_by_rotation(g: dict, rotatable: set, moved: set, linked: set,
                      anchors: set) -> tuple:
    """(freed atom names, the groups freed). Raises nothing.

    A pendant group is the far side of a rotatable bond (p, q) that holds
    no rotatable bond of its own and fewer heavy atoms than the near
    side, so it hangs from the bulk of the component rather than being
    it. It is freed where its attachment atom p is moved or lies in a
    rigid group that carries an anchor, and where none of its atoms is
    moved. A group carrying a linked atom is
    freed only where that atom is q, which a turn about p-q does not
    move, and the linked atom itself is not freed."""
    groups = rigid_groups(g, rotatable)
    near = set(moved)
    for a in anchors:
        near |= groups.get(a, frozenset())
    freed, plan = set(), []
    for b in sorted(tuple(sorted(x)) for x in rotatable):
        for p, q in (b, b[::-1]):
            side = _far_side(g, p, q)
            if any(frozenset((x, y)) in {frozenset(r) for r in rotatable}
                   for x in side for y in g[x] if y in side):
                continue
            if p not in near or side & moved:
                continue
            if 2 * len(side) >= len(g):
                continue
            if (side & linked) - {q}:
                continue
            got = side - linked
            if not got:
                continue
            freed |= got
            plan.append({"bond": [p, q], "frees": sorted(got),
                         "linked_atom_held": sorted(side & linked)})
    return freed, plan


def _rotatable_names(mol, names, g) -> set:
    """Rotatable heavy-atom bonds, as name pairs: single, outside a ring,
    not an amide or thioamide C-N, and each end carrying another heavy
    neighbour."""
    from rdkit import Chem
    out = set()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing() \
                or _is_amide(b):
            continue
        x, y = names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()]
        if x not in g or y not in g:
            continue
        if len(g[x] - {y}) and len(g[y] - {x}):
            out.add((x, y))
    return out


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------

def _kabsch(P, Q):
    import numpy as np
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def _environment(st, chain, seqid, centre, linked_partners: set,
                 radius: float = 14.0):
    import numpy as np
    xyz, polar = [], []
    for ch in st[0]:
        for r in ch:
            if ch.name == chain and r.seqid.num == seqid:
                continue
            if (ch.name, r.seqid.num) in linked_partners:
                continue
            for a in r:
                if a.element.is_hydrogen:
                    continue
                p = np.array(a.pos.tolist())
                if np.linalg.norm(p - centre) < radius:
                    xyz.append(p)
                    polar.append(a.element.name in ("N", "O"))
    return (np.array(xyz).reshape(-1, 3), np.array(polar, dtype=bool))


def link_geometry(st, mol, names, ideal, pos_model, links, placed,
                  g, ideal_lp: dict | None = None) -> tuple:
    """(rows, partner atoms): what a placement must keep at each declared
    covalent link of the component.

    A row per placed atom X bonded to a linked atom L: the distance from
    X to the partner atom P that the definition gives, from the ideal
    X-L length, the modelled L-P length and the ideal angle between X and
    the atom P takes the place of on L (a hydrogen, or an atom the model
    does not carry); one reference per such atom, any of which may be
    met. Where L has none, the modelled X-P distance is the reference.
    Where `ideal_lp` gives L's ideal bond length to P, each row also
    carries the references with that length in place of the modelled one
    (`reference_if_the_linked_atom_moves_A`), and L itself, where it is
    placed, gets a row of its own holding its bond to P to that ideal.

    The partner atoms: every heavy atom of each partner residue, with the
    number of bonds from each placed atom to it through the link, so a
    contact more than three bonds away can be told from the link's own
    geometry."""
    import numpy as np
    rows, partner = [], []
    for ln in links:
        L = ln["atom"]
        pres = next((r for ch in st[0] if ch.name == ln["partner_chain"]
                     for r in ch if r.seqid.num == ln["partner_seqid"]),
                    None)
        if pres is None or L not in pos_model:
            continue
        pat = pres.find_atom(ln["partner_atom"], "*")
        if pat is None:
            continue
        P = np.array(pat.pos.tolist())
        d_lp = float(np.linalg.norm(pos_model[L] - P))
        iL = names.index(L)
        stand_in = [names[y.GetIdx()] for y in
                    mol.GetAtomWithIdx(iL).GetNeighbors()
                    if y.GetAtomicNum() == 1 or names[y.GetIdx()]
                    not in pos_model]
        lp = (ideal_lp or {}).get(L)
        for X in sorted(g.get(L, ())):
            if X not in placed:
                continue
            refs, refs_lp = [], []
            vx = np.array(ideal[X]) - np.array(ideal[L])
            d_xl = float(np.linalg.norm(vx))
            for Y in stand_in:
                vy = np.array(ideal[Y]) - np.array(ideal[L])
                c = float(np.dot(vx, vy) / (np.linalg.norm(vx)
                                            * np.linalg.norm(vy)))
                refs.append(math.sqrt(max(0.0, d_xl ** 2 + d_lp ** 2
                                          - 2 * d_xl * d_lp * c)))
                if lp is not None:
                    refs_lp.append(math.sqrt(max(
                        0.0, d_xl ** 2 + lp ** 2 - 2 * d_xl * lp * c)))
            modelled = float(np.linalg.norm(pos_model[X] - P))
            rows.append({"atom": X, "linked_atom": L,
                         "partner": (f"{ln['partner_chain']}/"
                                     f"{ln['partner_seqid']} "
                                     f"{ln['partner_comp']} "
                                     f"{ln['partner_atom']}"),
                         "reference_A": [round(r, 3) for r in refs]
                         or [round(modelled, 3)],
                         "reference_from": ("the definition's angle at the "
                                            f"linked atom to {stand_in}"
                                            if refs else
                                            "the modelled distance"),
                         "as_modelled_A": round(modelled, 3),
                         "_partner_xyz": P})
            if refs_lp:
                rows[-1]["reference_if_the_linked_atom_moves_A"] = [
                    round(r, 3) for r in refs_lp]
        if lp is not None and L in placed:
            rows.append({"atom": L, "linked_atom": L,
                         "partner": (f"{ln['partner_chain']}/"
                                     f"{ln['partner_seqid']} "
                                     f"{ln['partner_comp']} "
                                     f"{ln['partner_atom']}"),
                         "ideal_A": round(float(lp), 3),
                         "tolerance_A": LINK_IDEAL_TOLERANCE_A,
                         "as_modelled_A": round(d_lp, 3),
                         "_partner_xyz": P})
        heavy = [a for a in pres if not a.element.is_hydrogen]
        xyz = {a.name: np.array(a.pos.tolist()) for a in heavy}
        bonded = {a.name: set() for a in heavy}
        for a in heavy:
            for b in heavy:
                if a.name < b.name:
                    lim = 2.1 if "S" in (a.element.name, b.element.name) \
                        else 1.95
                    if float(np.linalg.norm(xyz[a.name] - xyz[b.name])) < lim:
                        bonded[a.name].add(b.name)
                        bonded[b.name].add(a.name)
        res_hops = _hops(bonded, ln["partner_atom"])
        lig_hops = _hops(g, L)
        for a in heavy:
            through = {m: lig_hops.get(m, 99) + 1
                       + res_hops.get(a.name, 99) for m in placed}
            partner.append((a.name, xyz[a.name],
                            a.element.name in ("N", "O"), through))
    return rows, partner


def link_holds(P: dict, rows: list, partner_atoms: list, placed,
               polar: dict, pos_model: dict) -> bool:
    """Whether placement `P` keeps every declared link (`link_geometry`'s
    `rows` and `partner_atoms`).

    Only what the placement moves from the model is held to the link: an
    atom where the model has it is the model's geometry, which this
    operation does not judge. A linked atom a placement moves keeps its
    bond to the partner within `LINK_IDEAL_TOLERANCE_A` of the link's
    ideal, and its placed neighbours are then held to the references
    built on that ideal; otherwise each placed neighbour of a linked atom
    keeps its distance to the partner within `BOUNDARY_BOND_TOLERANCE_A`
    of one of its references. No moved atom among `placed` comes within
    the contact bars of the partner residue more than three bonds away
    through the link.
    """
    import numpy as np

    def _shifted(n):
        return float(np.linalg.norm(P[n] - pos_model[n])) > 1e-4

    for r in rows:
        if not _shifted(r["atom"]):
            continue
        d = float(np.linalg.norm(P[r["atom"]] - r["_partner_xyz"]))
        if r["atom"] == r["linked_atom"]:
            if abs(d - r["ideal_A"]) > LINK_IDEAL_TOLERANCE_A:
                return False
            continue
        refs = (r.get("reference_if_the_linked_atom_moves_A")
                if _shifted(r["linked_atom"]) else None) or r["reference_A"]
        if not any(abs(d - ref) <= BOUNDARY_BOND_TOLERANCE_A
                   for ref in refs):
            return False
    for _n, xyz, is_polar, bonds_through in partner_atoms:
        for m in placed:
            if bonds_through.get(m, 99) <= 3 or not _shifted(m):
                continue
            bar = (POLAR_CONTACT_BAR_A if is_polar and polar[m]
                   else CONTACT_BAR_A)
            if float(np.linalg.norm(P[m] - xyz)) < bar:
                return False
    return True


def rebuild_hand(model: str, maps: str, mtz: str, out_dir: str,
                 chain: str, seqid: int, *, libin: str = "",
                 keywords: list | None = None, observation: str = "",
                 ncyc: int | None = None,
                 n_conformers: int = N_CONFORMERS, seed: int = SEED,
                 refine: bool = True, local: bool = True,
                 molprobity_copy: dict | None = None) -> dict:
    """Rebuild the centres of chain/seqid modelled at the opposite hand to
    its declared component, and refine.

    `maps` carries the current map coefficients (2mFo-DFc chooses among
    placements), `mtz` the observations the refinement uses. The record
    names the refined model as `output`, the rebuilt model before
    refinement as `rebuilt_before_refinement`, the site under
    `corrects_toward`, and the density reading under `density`.
    `refine=False` writes the rebuilt model as `output` with no
    refinement, for a caller that refines separately.

    The refinement is LOCAL (`refine.local.neighbourhood`): the component,
    every residue in contact with it and every residue linked to it are
    refined, the covalent route applying where a link is declared, and
    every other residue is held and returned to its input coordinates.
    It refines coordinates only (`refmac.run(positions_only=True)`):
    every atom's isotropic residual B and occupancy and the TLS tensors
    are held, as the program's log and the written model are checked to
    show; in a TLS model a moved atom's written B follows the group to its
    new position, and the overall scale and bulk solvent refine. B factors and TLS
    are refined by the whole-model refinement (`refine.refmac`), which the
    loop proposes once more when a hand correction has been kept and none
    is left to propose.
    `local=False` refines the whole model's coordinates. The same
    refinement on the input without the rebuild is the paired baseline,
    reported under `paired_baseline`, whose written model the decision
    loop measures as the paired twin the judge compares the rebuild with
    (criteria version 10); the density reported for the rebuild is the
    refined omit reading at each placed atom's original and rebuilt
    position, under `density_refined_omit`, and decides nothing.
    """
    import gemmi
    import numpy as np
    from ..diagnose import density as _D
    from ..geometry import fix as _fix
    from ..safety import ReadOnlyGuard, safe_destination
    from . import stereo as _stereo
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem import rdMolTransforms as _T
    except ImportError as exc:
        raise HandCorrectionCouldNotRun(
            f"COULD NOT RUN: the rebuild builds the component with RDKit, "
            f"which is not installed here ({exc}). Nothing was written, "
            f"and this is not a result.") from exc
    seqid = int(seqid)
    if refine:
        from ..refine import refmac as _refmac_probe
        try:
            _refmac_probe.find_refmac()
        except _refmac_probe.RefmacNotFound as exc:
            raise HandCorrectionCouldNotRun(
                f"COULD NOT RUN: the refinement program is absent here, so "
                f"no rebuilt model could be refined: {exc}. Nothing was "
                f"written, and this is not a result.") from exc
    guard = ReadOnlyGuard()
    m_in = guard.register(model)
    guard.register(maps)
    guard.register(mtz)
    if libin:
        guard.register(libin)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"model": str(model), "chain": chain, "seqid": seqid,
                 "maps": str(maps), "output": None,
                 "what_this_is": (
                     "the centres a component was modelled with at the "
                     "opposite hand to its declared definition, rebuilt "
                     "from that definition and refined. The definition "
                     "decides the hand; the map chooses among placements "
                     "that all carry it")}

    st = gemmi.read_structure(str(m_in))
    st.setup_entities()
    res = next((r for ch in st[0] if ch.name == chain for r in ch
                if r.seqid.num == seqid), None)
    if res is None:
        raise HandNotCorrectable(f"the model has no residue {chain}/{seqid}. "
                                 f"Nothing was written.", rec)
    code = res.name.strip().upper()
    rec["code"] = code
    rec["corrects_toward"] = [{"chain": chain, "seqid": seqid,
                               "kind": "ligand", "code": code}]
    if any(a.altloc not in ("\x00", " ", "") for a in res):
        raise HandNotCorrectable(
            f"{chain}/{seqid} {code} carries alternate conformations, and a "
            f"rebuild of one conformer is not asked for here. Nothing was "
            f"written.", rec)
    h = _stereo.assess(str(m_in), chain, seqid, code)
    rec["hand_before"] = {k: h.get(k) for k in (
        "assessed", "differ_at", "planar_in_model", "n_centres", "why")}
    if not h.get("assessed"):
        raise HandNotCorrectable(
            f"the hand of {chain}/{seqid} {code} could not be read, so "
            f"nothing can be corrected toward it: {h.get('why')}", rec)
    inverted = list(h.get("differ_at") or [])
    if not inverted:
        raise _fix.NothingProposed(
            f"{chain}/{seqid} {code} agrees with its definition at every "
            f"declared centre ({h.get('n_centres')} judged), so there is "
            f"nothing to rebuild.", {**rec, "state": "nothing_proposed"})
    if h.get("planar_in_model"):
        raise HandNotCorrectable(
            f"{chain}/{seqid} {code} is planar at "
            f"{', '.join(h['planar_in_model'])}, which carries no hand and "
            f"is a question for refinement and its restraints. Nothing was "
            f"written.", rec)

    mol, names, stated, ideal = _component_molecule(code)
    cip_def = _cip(mol, names)
    wrong = {n: (cip_def.get(n), v) for n, v in stated.items()
             if cip_def.get(n) != v}
    if wrong:
        raise HandNotCorrectable(
            f"the molecule built from {code}'s ideal coordinates does not "
            f"carry the labels its definition states at {sorted(wrong)}, so "
            f"it is not placed. Nothing was written.", rec)
    pos_model = {a.name: np.array(a.pos.tolist()) for a in res}
    heavy_model = {a.name for a in res if not a.element.is_hydrogen}
    unknown = sorted(n for n in pos_model if n not in names)
    if unknown:
        raise HandNotCorrectable(
            f"{chain}/{seqid} carries atom(s) {', '.join(unknown[:6])} that "
            f"{code} does not define, so its atoms are not the component's "
            f"and cannot be rebuilt by name. Nothing was written.", rec)
    links = _linked_atoms(st, chain, seqid)
    linked = {x["atom"] for x in links}
    g = _heavy_graph(mol, names, heavy_model)
    from . import graph as _gr
    agreeing = {c for c, v in (h.get("centres") or {}).items()
                if v.get("verdict") == _gr.AGREES}
    inverted_moves, plan = moved_by_inversion(g, inverted, linked, agreeing)
    if len(heavy_model - inverted_moves) < 3:
        raise HandNotCorrectable(
            f"only {len(heavy_model - inverted_moves)} atom(s) of "
            f"{chain}/{seqid} are held by the inversion, and a placement "
            f"needs three to superpose on. Nothing was written.",
            {**rec, "moved": sorted(inverted_moves)})

    # The placement is superposed on the held atoms nearest the placed
    # ones, within `ANCHOR_SHELL` bonds, widened until there are three.
    # The rest of the held atoms keep their positions whatever a
    # conformer says about them, so a conformer is judged only on the
    # neighbourhood it is attached to.
    def _anchors_for(placed_set, exclude=frozenset()):
        held_set = heavy_model - placed_set - set(exclude)
        got, shell = [], ANCHOR_SHELL
        while shell <= max(ANCHOR_SHELL, len(g)):
            got = sorted(n for n in held_set
                         if _bonds_to(g, n, placed_set) <= shell)
            if len(got) >= 3:
                break
            shell += 1
        return got

    rotatable = _rotatable_names(mol, names, g)
    first = _anchors_for(inverted_moves)
    freed, freed_plan = freed_by_rotation(g, rotatable, inverted_moves,
                                          linked, set(first))
    moved = inverted_moves | freed

    # A freed group is placed on the atom it hangs from: the conformer's
    # attachment atom, its partner across the bond where that is held,
    # and the attachment atom's other neighbours are superposed on where
    # those atoms are, and the group follows. Placed with the whole
    # conformer instead, a group hanging from a held atom would carry the
    # conformer's disagreement with the model at every anchor into its
    # bond to that atom. Fewer than three such atoms, or collinear ones,
    # and the group goes with the whole conformer. The anchors are then
    # the held atoms beside what the whole conformer places, so a group
    # placed on its own attachment does not pull the superposition.
    on_attachment = []
    for grp in freed_plan:
        p, q = grp["bond"]
        frame = [p] + ([q] if q not in freed else []) + sorted(
            n for n in g[p] if n != q and n not in freed)
        F = np.array([pos_model[n] for n in frame if n in pos_model])
        if len(frame) < 3 or np.linalg.matrix_rank(
                F - F.mean(0), tol=0.2) < 2:
            continue
        on_attachment.append((frame, set(grp["frees"])))
        grp["placed_on"] = frame
    by_frame = (set().union(*(f for _fr, f in on_attachment))
                if on_attachment else set())
    anchors = _anchors_for(moved - by_frame, exclude=freed)
    freed_why = None
    if freed and (len(anchors) < 3 or len(heavy_model - moved) < 3):
        # Freeing would leave nothing to superpose on: the search places
        # the inverted atoms alone, as it would with no pendant group.
        freed_why = (f"freeing {sorted(freed)} would leave "
                     f"{len(anchors)} anchor(s), and a placement needs "
                     f"three, so only the inverted atoms are placed")
        freed, freed_plan = set(), []
        moved = set(inverted_moves)
        anchors = first
        on_attachment, by_frame = [], set()
    # THE RING SPACES. A rigid ring system carrying no inverted centre,
    # no atom the inversion moves and no linked atom anchors a search in
    # which every other heavy atom is placed, the linked atom included,
    # held to the link's ideal length to its partner.
    in_ring = {names[a.GetIdx()] for a in mol.GetAtoms() if a.IsInRing()}
    groups = rigid_groups(g, rotatable)
    ring_systems = sorted({grp for n, grp in groups.items() if n in in_ring},
                          key=sorted)
    blocked = set(inverted) | set(inverted_moves) | linked
    rings = [grp for grp in ring_systems
             if not grp & blocked and len(grp) >= 3]
    link_ideal, ring_why, ideal_from = {}, None, {}
    if not rings:
        ring_why = ("no ring system carries no inverted centre, no atom "
                    "the inversion moves and no linked atom")
    elif links:
        try:
            from ..refine import covalent as _cov
            got = _cov.link_ideals(str(m_in), str(out / "link_ideal"),
                                   libin=libin or "")
        except Exception as exc:                              # noqa: BLE001
            got, ring_why = {}, (
                f"the link's ideal length could not be read, so no "
                f"placement may move the linked atom: "
                f"{type(exc).__name__}: {exc}")
        for x in links:
            v = got.get((chain, seqid, x["atom"]))
            if v is not None:
                link_ideal[x["atom"]] = float(v["ideal_A"])
                ideal_from[x["atom"]] = v["from"]
        if ring_why is None and set(link_ideal) != linked:
            ring_why = ("no ideal length was found for the link at "
                        + ", ".join(sorted(linked - set(link_ideal))))
    if ring_why is not None:
        rings = []
    ring_placed = set().union(*(heavy_model - grp for grp in rings)) \
        if rings else set()
    placed_all = set(moved) | ring_placed
    held = sorted(heavy_model - placed_all)
    rec.update({"inverted": inverted, "moved": sorted(placed_all),
                "moved_by_inversion": sorted(inverted_moves),
                "freed": {"atoms": sorted(freed), "groups": freed_plan,
                          "not_freed_because": freed_why,
                          "rule": (
                              "a pendant group, the far side of one "
                              "rotatable bond with no rotatable bond "
                              "inside it, attached to a moved atom or to a "
                              "rigid group carrying an anchor; in this "
                              "search a linked atom stays where it is "
                              "modelled")},
                "held": held, "per_centre": plan,
                "linked_atoms": sorted(linked),
                "ring_systems": {
                    "anchored_on": [sorted(grp) for grp in rings],
                    "not_searched_because": ring_why,
                    "link_ideal_A": link_ideal,
                    "link_ideal_from": ideal_from,
                    "link_ideal_tolerance_A": LINK_IDEAL_TOLERANCE_A,
                    "rule": (
                        "each rigid ring system carrying no inverted "
                        "centre, no atom the inversion moves and no "
                        "linked atom anchors a search placing every other "
                        "heavy atom, the linked atom included, its bond "
                        "to the partner kept within the tolerance of the "
                        "link's ideal")}})
    rec["anchors"] = anchors
    freed = set(freed)
    H = np.array([pos_model[n] for n in first])
    if len(first) < 3 or \
            np.linalg.matrix_rank(H - H.mean(0), tol=0.2) < 2:
        raise HandNotCorrectable(
            f"the held atoms {', '.join(first)} nearest the moved ones are "
            f"fewer than three or collinear, so a placement on them is not "
            f"determined. Nothing was written.", rec)

    # The declared centres and the volume sign the definition gives each,
    # over three heavy neighbours, from the ideal coordinates.
    centres = {}
    for c, info in (h.get("centres") or {}).items():
        nb = [n for n in (info.get("bonded_to") or []) if n in g]
        if len(nb) < 3:
            continue
        ip = {n: np.array(ideal[n]) for n in [c] + nb[:3]}
        centres[c] = (nb[:3], np.sign(_volume(ip, c, *nb[:3])))

    maps_obj = _D.Maps(str(maps))
    maps_obj.assert_matches_model(st, model_path=str(m_in))
    order = list(sorted(placed_all))
    from ..geometry.ca_hand import omit_difference_map
    removed = {(chain, seqid, n) for n in pos_model
               if n in placed_all
               or _attached_to(mol, names, n) in placed_all}
    omit, map_used, map_why = omit_difference_map(
        st, removed, mtz, out, observation=observation,
        fallback=str(maps), model_path=str(m_in))
    rec["scored_on"] = {"map": map_used, "what": map_why}

    def density(P):
        vals = []
        for n in order:
            b, dd = omit.at(gemmi.Position(*[float(v) for v in P[n]]))
            vals.append(dd if map_used == "omit" else b)
        return float(np.mean(vals))

    linked_partners = {(x["partner_chain"], x["partner_seqid"])
                       for x in links}
    centre_xyz = np.mean([pos_model[n] for n in heavy_model], axis=0)
    env, env_polar = _environment(st, chain, seqid, centre_xyz,
                                  linked_partners)
    lig_polar = {n: mol.GetAtomWithIdx(names.index(n)).GetSymbol()
                 in ("N", "O") for n in names}

    # Within the component: a moved atom against every heavy atom more
    # than three bonds away in the definition, and every bond from a
    # moved atom to a held one against the definition's own length. The
    # held atoms keep their modelled positions and the moved ones come
    # from a conformer, so the two halves can meet badly where the
    # modelled remainder is not the conformer's.
    hops = {n: _hops(g, n) for n in order}

    def boundary(placed_set):
        out_ = {}
        for b in mol.GetBonds():
            x, y = names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()]
            if x in g and y in g and ((x in placed_set) != (y in placed_set)):
                out_[(x, y)] = float(np.linalg.norm(
                    np.array(ideal[x]) - np.array(ideal[y])))
        return out_
    ideal_len = boundary(moved)
    heavy_names = sorted(g)

    def contacts(P, bonds=None):
        n_bad = 0
        for n in order:
            if len(env):
                d = np.linalg.norm(env - P[n], axis=1)
                bar = np.where(env_polar & lig_polar[n],
                               POLAR_CONTACT_BAR_A, CONTACT_BAR_A)
                n_bad += int((d < bar).sum())
            for m in heavy_names:
                if m == n or hops[n].get(m, 99) <= 3 or \
                        (m in placed_all and m < n):
                    continue
                bar = (POLAR_CONTACT_BAR_A if lig_polar[n] and lig_polar[m]
                       else CONTACT_BAR_A)
                if float(np.linalg.norm(P[n] - P[m])) < bar:
                    n_bad += 1
        for (x, y), length in (ideal_len if bonds is None
                               else bonds).items():
            if abs(float(np.linalg.norm(P[x] - P[y])) - length) \
                    > BOUNDARY_BOND_TOLERANCE_A:
                n_bad += 1
        return n_bad

    def hand_ok(P):
        for c, (nb, sign) in centres.items():
            if np.sign(_volume(P, c, *nb)) != sign:
                return False
        return True

    link_rows, partner_atoms = link_geometry(st, mol, names, ideal,
                                             pos_model, links, placed_all,
                                             g, ideal_lp=link_ideal)
    rec["link_geometry"] = [
        {k: v for k, v in r.items() if k != "_partner_xyz"}
        for r in link_rows]

    def link_ok(P):
        return link_holds(P, link_rows, partner_atoms, order, lig_polar,
                          pos_model)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = 0.1
    work = Chem.Mol(mol)
    cids = list(AllChem.EmbedMultipleConfs(work, int(n_conformers), params))
    if not cids:
        raise HandNotCorrectable(
            f"no conformer of {code} could be embedded from its definition. "
            f"Nothing was written.", rec)
    # Torsions whose moving atoms (the far side of the bond, the axis atom
    # excluded) all lie in `among`, over rotatable bonds: single, outside
    # a ring, between two atoms that each carry another heavy neighbour,
    # and not an amide or thioamide C-N, whose planarity the definition
    # fixes. The amide is tested on the graph itself: with the hydrogens
    # explicit atoms, a SMARTS counting hydrogens on N does not see them.
    def torsions_over(among):
        rot = []
        for b in work.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if _is_amide(b):
                continue
            for p, q in ((i, j), (j, i)):
                side = _side(work, p, q)
                turning = side - {q}
                heavy_side = {names[x] for x in turning
                              if work.GetAtomWithIdx(x).GetAtomicNum() > 1}
                if not heavy_side or not heavy_side <= among:
                    continue
                if any(names[x] in heavy_model and names[x] not in among
                       for x in turning):
                    continue
                a0 = next((x.GetIdx() for x in
                           work.GetAtomWithIdx(p).GetNeighbors()
                           if x.GetIdx() != q and x.GetAtomicNum() > 1),
                          None)
                d0 = next((x.GetIdx() for x in
                           work.GetAtomWithIdx(q).GetNeighbors()
                           if x.GetIdx() != p and x.GetAtomicNum() > 1),
                          None)
                if a0 is None or d0 is None:
                    continue
                rot.append((len(side), (a0, p, q, d0)))
                break
        rot.sort(key=lambda x: -x[0])      # nearest the anchors first
        return rot

    def _carries(n, among):
        return n in among or (n not in heavy_model and n in pos_model
                              and _attached_to(work, names, n) in among)

    def positions_in(space):
        whole, frames = space["whole"], space["frames"]

        def positions(conf, R, t):
            X = conf.GetPositions()
            P = dict(pos_model)
            for k, n in enumerate(names):
                if _carries(n, whole):
                    P[n] = R @ X[k] + t
            for frame, frees in frames:
                ix = [names.index(n) for n in frame]
                R2, t2 = _kabsch(X[ix], np.array([P[n] for n in frame]))
                for k, n in enumerate(names):
                    if _carries(n, frees):
                        P[n] = R2 @ X[k] + t2
            return P
        return positions

    # THE SPACES. `held`: the inverted atoms placed with the whole
    # conformer on the held atoms beside them, and every other atom where
    # the model has it, held to the link's geometry. `freed`: the pendant
    # groups placed too, each on its own attachment. `ring_N`: the whole
    # component placed on one ring system, the linked atom free under the
    # link's ideal. All are scored over the same placed atoms on the same
    # omit map, so one ranking orders them; an atom a space does not
    # place sits where the model has it in that space's placements.
    spaces = [{"name": "held", "anchors": first,
               "whole": set(inverted_moves), "frames": [],
               "rot": torsions_over(set(inverted_moves)),
               "bonds": ideal_len}]
    if freed:
        spaces.append({"name": "freed", "anchors": anchors,
                       "whole": moved - by_frame, "frames": on_attachment,
                       "rot": torsions_over(moved), "bonds": ideal_len})
    for i, grp in enumerate(rings, 1):
        pl = heavy_model - grp
        spaces.append({"name": f"ring_{i}", "anchors": sorted(grp),
                       "whole": set(pl), "frames": [],
                       "rot": torsions_over(pl), "bonds": boundary(pl)})
    rec["torsions_chosen_on_the_map"] = list(dict.fromkeys(
        "-".join(names[i] for i in quad)
        for sp in spaces for _n, quad in sp["rot"]))
    rec["search_spaces"] = []
    cands, n_link_refused = [], 0
    shift = np.array([CONTROL_SHIFT_A, 0.0, 0.0])
    best_rmsd = None
    for space in spaces:
        anc = space["anchors"]
        Hs = np.array([pos_model[n] for n in anc])
        info = {"name": space["name"], "anchors": anc,
                "placed_with_the_whole_conformer": sorted(space["whole"]),
                "placed_on_their_own_attachment": [
                    {"on": fr, "atoms": sorted(f)}
                    for fr, f in space["frames"]],
                "torsions": ["-".join(names[i] for i in quad)
                             for _n, quad in space["rot"]]}
        rec["search_spaces"].append(info)
        if len(anc) < 3 or np.linalg.matrix_rank(
                Hs - Hs.mean(0), tol=0.2) < 2:
            info["not_searched_because"] = (
                "fewer than three anchors, or collinear ones")
            continue
        hi = [names.index(n) for n in anc]
        placed = []
        for cid in cids:
            X = work.GetConformer(cid).GetPositions()
            R, t = _kabsch(X[hi], Hs)
            Y = (R @ X[hi].T).T + t
            rmsd = float(np.sqrt(((Y - Hs) ** 2).sum(1).mean()))
            placed.append((rmsd, cid, R, t))
        placed.sort(key=lambda x: x[0])
        keep = [p for p in placed if p[0] <= ANCHOR_RMSD_BAR_A]
        info.update({"best_held_rmsd_A": round(placed[0][0], 3),
                     "within_held_rmsd_bar": len(keep),
                     "scored": len(keep)})
        best_rmsd = placed[0][0] if best_rmsd is None \
            else min(best_rmsd, placed[0][0])
        positions = positions_in(space)
        bnd = space["bonds"]
        for rmsd, cid, R, t in keep:
            conf = Chem.Conformer(work.GetConformer(cid))
            for steps in (range(0, 360, TORSION_STEP_DEG),
                          range(0, 360, TORSION_STEP_DEG),
                          range(-TORSION_STEP_DEG // 2,
                                TORSION_STEP_DEG // 2 + 1,
                                TORSION_FINE_DEG)):
                for _n, quad in space["rot"]:
                    best = None
                    start = _T.GetDihedralDeg(conf, *quad)
                    for k in steps:
                        _T.SetDihedralDeg(conf, *quad, start + k)
                        Pk = positions(conf, R, t)
                        if not hand_ok(Pk) or not link_ok(Pk):
                            continue
                        sc = (contacts(Pk, bnd), -density(Pk))
                        if best is None or sc < best[0]:
                            best = (sc, start + k)
                    _T.SetDihedralDeg(conf, *quad,
                                      best[1] if best is not None
                                      else start)
            P = positions(conf, R, t)
            if not hand_ok(P):
                continue
            if not link_ok(P):
                n_link_refused += 1
                continue
            cands.append({"conformer": cid, "space": space["name"],
                          "held_rmsd_A": round(rmsd, 3),
                          "contacts": contacts(P, bnd),
                          "density_mean_sigma": round(density(P), 3),
                          "translated_control_sigma": round(density(
                              {n: (P[n] + shift if n in placed_all
                                   else P[n]) for n in P}), 3),
                          "_P": P})
    rec["conformers"] = {"embedded": len(cids), "seed": int(seed),
                         "best_held_rmsd_A": (None if best_rmsd is None
                                              else round(best_rmsd, 3)),
                         "held_rmsd_bar_A": ANCHOR_RMSD_BAR_A}
    rec["placements_refused_at_the_link"] = n_link_refused
    if not any(sp.get("within_held_rmsd_bar") for sp in
               rec["search_spaces"]):
        raise HandNotCorrectable(
            f"no embedded conformer of {code} superposes on the held atoms "
            f"within {ANCHOR_RMSD_BAR_A} A (best "
            f"{rec['conformers']['best_held_rmsd_A']} A), so the inverted "
            f"centres cannot be rebuilt onto the modelled remainder. "
            f"Nothing was written.", rec)
    if not cands:
        raise HandNotCorrectable(
            f"no placement of {code} carried the definition's hand at every "
            f"declared centre with the held atoms in place"
            + (f", and {n_link_refused} that did were refused at the "
               f"covalent link" if n_link_refused else "")
            + ". Nothing was written.", rec)
    cands.sort(key=lambda c: (c["contacts"], -c["density_mean_sigma"],
                              c["held_rmsd_A"]))
    chosen = cands[0]
    P = chosen["_P"]
    rec["placements"] = [{k: v for k, v in c.items() if k != "_P"}
                         for c in cands]
    rec["chosen"] = {k: v for k, v in chosen.items() if k != "_P"}
    def _one(p):
        b, dd = omit.at(gemmi.Position(*[float(v) for v in p]))
        v = dd if map_used == "omit" else b
        return None if v is None else round(float(v), 3)
    rec["density"] = {
        "map": f"{map_used}: {map_why}; sigma, mean over the placed atoms",
        "over": "the placed atoms: every atom a search places, those the "
                "inversion moves, the pendant groups the search frees and "
                "what a ring-anchored search places (`moved`)",
        "as_modelled": round(density(pos_model), 3),
        "rebuilt": chosen["density_mean_sigma"],
        "per_atom": {n: {"as_modelled": _one(pos_model[n]),
                         "rebuilt": _one(P[n])} for n in order},
        "rebuilt_translated_control": round(density(
            {n: (P[n] + shift if n in placed_all else P[n])
             for n in P}), 3),
        "control_shift_A": CONTROL_SHIFT_A,
        "decides": False,
        "why": ("the definition decides the hand. The map chose among "
                "placements that all carry it, and this reading is "
                "reported and never a reason to keep or roll back")}

    # Write the moved atoms, by name, into the document as read.
    doc = gemmi.cif.read(str(m_in))
    block = next((bk for bk in doc if bk.find_values("_atom_site.id")), None)
    if block is None:
        raise HandNotCorrectable(
            f"{model} carries no _atom_site loop; the rebuild edits mmCIF "
            f"rows. Nothing was written.", rec)
    cats_before = set(block.get_mmcif_category_names())
    moved_keys = set()
    num = str(getattr(st[0], "num", 1) or 1)
    for a in res:
        if a.name in P and float(np.linalg.norm(P[a.name] - pos_model[a.name])) > 1e-4:
            a.pos = gemmi.Position(*[float(v) for v in P[a.name]])
            moved_keys.add(((num, chain, seqid,
                             (res.seqid.icode or "").strip(), code, a.name,
                             ""), a))
    _fix._write_positions_into_document(block, st, moved_keys)
    lost = sorted(cats_before - set(block.get_mmcif_category_names()))
    if lost:
        raise RuntimeError(f"the edit would have dropped {', '.join(lost)}. "
                           f"Nothing was written.")
    (out / "rebuilt").mkdir(exist_ok=True)
    rebuilt = safe_destination(out / "rebuilt", pathlib.Path(str(m_in)).stem
                               + "_hand_rebuilt.cif", guard)
    doc.write_file(str(rebuilt))
    rec["rebuilt_before_refinement"] = str(rebuilt)
    rec["atoms_moved"] = len(moved_keys)
    # The atoms the rebuild moved, by name, for the judge's count of the
    # contacts at them (`refine.cycle.local_contacts`): the atoms written
    # at a new position, and the hydrogens the component's definition
    # bonds to them, which MolProbity places at the moved positions.
    _moved_heavy = {k[0][5] for k in moved_keys}
    rec["moved_atoms"] = {
        "chain": chain, "seqid": seqid,
        "icode": (res.seqid.icode or "").strip(), "code": code,
        "atoms": sorted(_moved_heavy | {
            n for n in names
            if mol.GetAtomWithIdx(names.index(n)).GetAtomicNum() == 1
            and _attached_to(mol, names, n) in _moved_heavy}),
        "what_this_is": (
            "the atoms the rebuild wrote at a new position, with the "
            "hydrogens the component's definition bonds to them")}
    after = _stereo.assess(str(rebuilt), chain, seqid, code)
    rec["hand_rebuilt"] = {k: after.get(k) for k in (
        "assessed", "differ_at", "planar_in_model", "n_centres")}
    if not after.get("assessed") or after.get("differ_at") \
            or after.get("planar_in_model"):
        raise HandNotCorrectable(
            f"the rebuilt model read back does not agree with {code} at "
            f"every declared centre: {rec['hand_rebuilt']}. It is not "
            f"refined or offered.", rec)
    if not refine:
        rec["output"] = str(rebuilt)
        rec["refinement"] = None
        _write_record(out, rec)
        return rec

    from ..refine import local as _local
    from ..refine import refmac as _refmac
    sites = [(chain, seqid)]
    nb = _local.neighbourhood([str(m_in), str(rebuilt)], sites) \
        if local else None
    hold = nb["hold"] if nb else None
    try:
        ran = _refmac.run(str(rebuilt), str(mtz), str(out / "refine"),
                          keywords=keywords, ncyc=ncyc, libin=libin or "",
                          observation=observation or "", hold=hold,
                          positions_only=True)
    except _refmac.RefmacNotFound as exc:
        raise HandCorrectionCouldNotRun(
            f"COULD NOT RUN: the rebuilt model was written but the "
            f"refinement program is absent, so nothing is offered: {exc}",
            rec) from exc
    except _refmac.CovalentLinkNotApplied as exc:
        if getattr(exc, "result", None) is None:
            raise HandCorrectionCouldNotRun(
                f"COULD NOT RUN: the component is covalently linked and the "
                f"link could not be refined here, so nothing is offered: "
                f"{exc}", rec) from exc
        raise
    rec["refinement"] = {k: ran.get(k) for k in (
        "xyzout", "log", "ran_as", "covalent_links", "keywords_are",
        "b_model", "held", "positions_only")
        if k in ran}
    rec["refinement"]["local"] = None if nb is None else {
        k: nb[k] for k in ("rule", "radius_A", "n_free", "n_hold", "free")}
    rec["output"] = ran["xyzout"]
    common = dict(hold=hold, keywords=keywords, ncyc=ncyc,
                  libin=libin or "", observation=observation or "",
                  positions_only=True)
    rec["paired_baseline"] = _local.paired_baseline(
        str(m_in), str(mtz), str(out / "paired_baseline"), correction=ran,
        sites=sites, site_models=[str(m_in), str(rebuilt)],
        molprobity_copy=molprobity_copy, **common)
    rec["density_refined_omit"] = _local.refined_omit_reading(
        str(ran["xyzout"]), str(m_in), str(mtz), str(out / "refined_omit"),
        chain=chain, seqid=seqid, atoms=sorted(placed_all), **common)
    _write_record(out, rec)
    return rec


def _write_record(out, rec) -> None:
    p = pathlib.Path(out) / "hand_rebuild.json"
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    rec["record"] = str(p)


def _is_amide(bond) -> bool:
    """A single C-N bond whose carbon carries a double bond to O or S."""
    from rdkit import Chem
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if {a.GetSymbol(), b.GetSymbol()} != {"C", "N"}:
        return False
    c = a if a.GetSymbol() == "C" else b
    return any(x.GetBondType() == Chem.BondType.DOUBLE
               and x.GetOtherAtom(c).GetSymbol() in ("O", "S")
               for x in c.GetBonds())


def _hops(g: dict, start: str) -> dict:
    """Bonds from `start` to every atom of `g`."""
    out, frontier = {start: 0}, [start]
    while frontier:
        nxt = []
        for x in frontier:
            for y in g.get(x, ()):
                if y not in out:
                    out[y] = out[x] + 1
                    nxt.append(y)
        frontier = nxt
    return out


def _bonds_to(g: dict, start: str, targets: set) -> int:
    """Bonds from `start` to the nearest atom of `targets` over `g`."""
    seen, frontier, d = {start}, [start], 0
    while frontier:
        if any(x in targets for x in frontier):
            return d
        nxt = []
        for x in frontier:
            for y in g.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    nxt.append(y)
        frontier, d = nxt, d + 1
    return 10 ** 6


def _side(mol, p: int, q: int) -> set:
    """Atom indices reached from q without passing through p, q included."""
    seen, stack = set(), [q]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        for y in mol.GetAtomWithIdx(x).GetNeighbors():
            j = y.GetIdx()
            if j != p and j not in seen:
                stack.append(j)
    return seen


def _attached_to(mol, names, hname: str) -> str | None:
    a = mol.GetAtomWithIdx(names.index(hname))
    for y in a.GetNeighbors():
        return names[y.GetIdx()]
    return None
