# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Correct covalent geometry by rigid operations or a zone refinement,
with the result checked.

Six operations, each a deterministic transform of coordinates that a
refinement program would otherwise have to find by minimisation:

  angle     a bond angle is brought to its ideal value by rotating the
            fragment beyond the apex atom about an axis through that atom,
            normal to the plane of the angle. Every bond length inside the
            moved fragment is unchanged by construction, whereas moving the
            one offending atom would trade an angle outlier for a bond
            outlier.
  bond      a bond is brought to its ideal length by translating the
            fragment beyond it along the bond direction, which leaves the
            angle at the near atom and every distance inside the fragment
            unchanged.
  tau       the backbone N-CA-C angle, by rotating the carbonyl about CA.
            The peptide bond to the next residue is in the moved fragment, so
            its length is checked explicitly and the operation is declined
            when it would leave tolerance.
  idealise  a group whose internal geometry has collapsed is replaced by the
            dictionary's own conformer, superposed onto the atoms present.
            This is the only operation that does not preserve the group's
            current internal geometry, because that geometry is what is
            being corrected.
  flip      the 180 degree rotation of an Asn, Gln or His terminal group that
            MolProbity recommends. Geometry-preserving and density-neutral.
  rotamer   side-chain torsions are rotated onto a target set supplied by
            the caller. A rotation about a torsion's own bond changes no
            bond length and no bond angle.

At a standard amino acid inside a polymer (`standard_polymer_residue`),
a bond or angle run against a map is not corrected by a rigid move. The
residues within `ZONE_HALF_WIDTH` of it, stopping short of any residue
that is not a standard amino acid, are refined together against the map
by coot-mini-rsr, with the library's geometry weighted over the map
(`ZONE_WEIGHT`), so the neighbourhood moves rather than one fragment.
That is standard geometry and is corrected. The target, the collateral
restraints, the peptide links, the declared links, the contacts, the
shifts and the density at every moved atom are recorded, and the density
is never a condition. On a driver cycle (`apply(judged=True)`) the
result is applied wherever the engine ran and the cycle's judge decides
(`ZONE_RECORDED_NOT_DECIDING`): every targeted restraint's |Z| against
the library lower on the result, no restraint of the zone and no
peptide-link restraint pushed from inside `COLLATERAL_Z` to past it, at
most two contacts at the moved atoms, symmetry mates included, new or
deeper by more than 0.1 A, and the clashscore and the rotamer outliers.
On a call no judge follows (the default, and both transports), the
operation refuses a zone whose target does not reach `TARGET_Z`, which
pushes a restraint or a peptide-link restraint past `COLLATERAL_Z`, or
which worsens a contact past the clash bar, symmetry mates included, and
restores it (`ZONE_DECIDES_WITHOUT_A_JUDGE`). Where the refinement cannot
run, or an atom of a zone residue takes part in a declared covalent,
disulfide, metal or unknown-type link whatever the partner
(`ZONE_LINK_TYPES_THAT_REFUSE`), the operation is listed as not run,
`ZoneRefinementFailed` is raised where nothing else was applied, and no
rigid operation stands in for it. A ligand, a modified residue and a run
declared `geometry_only` keep the rigid operations.

Each operation is checked after it runs. A rebuild that resolves the
restraint it was aimed at can break others on the same residue, and only
the targeted restraint is ordinarily inspected afterwards. So an operation
is accepted only if the restraint it targeted is resolved, no other
restraint on the residue moved from inside tolerance to outside, no peptide
plane it touches is tilted further, and no atom it moved gained a clash.
Unless the run is declared geometry-only, the density must also support the
moved atoms at their new coordinates. An operation that fails any of those
is declined, with the measurement that declined it, and the model is
written without it.

The ligand edit layer applies a list all-or-nothing, and this module
deliberately does not. There the list is the caller's, so a half-applied
list leaves a file matching neither the input nor the request. Here the
list is proposed by a measurement, so a member that cannot be made safe is
declined on its own, and every decline is named in the record.

Two libraries serve two purposes. Ideal values and standard deviations
come from the CCP4 monomer library, which is what a refinement restrains
against. Ideal coordinates come from the Chemical Component Dictionary,
because the monomer library carries none. Each is recorded in the result.
"""
from __future__ import annotations

import json
import math
import pathlib

import gemmi
import numpy as np

from . import coot_rsr, library, link, measure, rotamer_lib
from .. import refusal
from .. import symmetry
from ..ligand import ccd as ccdmod
from ..safety import ReadOnlyGuard, UnsafeDestination, safe_destination
from . import evidence
from ..diagnose import density as D

OPERATIONS = ("angle", "tau", "idealise", "flip", "rotamer")

#: The |Z| at or above which wwPDB reports a standard-geometry outlier. Used
#: only to read the archive's own reference, never as an acceptance bar: this
#: package accepts on the restraint library, which is tighter.
REPORT_OUTLIER_Z = 5.0

# An operation is accepted only if the restraint it targeted ends inside this
# many standard deviations. The bar is inside the outlier threshold and above
# zero: the aim is to leave the restraint satisfied, not to drive it to zero,
# and a rotation that overshoots is a worse model than one that stops.
TARGET_Z = 2.0
# A restraint that was satisfied before and exceeds this after is collateral
# damage and declines the operation.
COLLATERAL_Z = measure.Z_OUTLIER
# The overlap at which a contact is called a clash is MolProbity's 0.4 A. It
# is defined once in this package, for the water triage, and imported here so
# that the threshold has a single definition.
from ..refine.contacts import CLASH_FLOOR as CLASH       # noqa: E402
CLASH_TOLERANCE = 0.05
# A rotation preserves distances exactly, so a change beyond this is an
# implementation error rather than a tolerance question.
RIGID_EPS = 1e-6
# The rmsd, in Angstroms, at which a dictionary conformer superposed onto a
# modelled group stops resembling it. Past this the group is not a distorted
# instance of that component, it is arranged like something else, and the
# question is its identity rather than its geometry.
IDENTITY_RMSD = 0.5

# The terminal pairs a MolProbity flip exchanges.
FLIP_PAIRS = {
    "ASN": [("OD1", "ND2")],
    "GLN": [("OE1", "NE2")],
    "HIS": [("ND1", "CD2"), ("CE1", "NE2")],
}


class GeometryError(RuntimeError):
    """The run was refused. No model was written."""


class NothingProposed(GeometryError):
    """The operation list was empty, so nothing was attempted.

    A separate type from `AllDeclined`, which means every proposal was
    refused by an acceptance condition, so that a caller can tell "nothing
    was examined" from "everything was examined and refused". The record
    travels on the exception either way and its `state` distinguishes
    them: `nothing_proposed` against `all_proposals_declined`.
    """

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


class AllDeclined(GeometryError):
    """Every operation was declined by an acceptance condition.

    A subclass of its own because it is a result and not a fault. Every
    proposal being refused is the acceptance conditions applied, and a
    record has to be able to tell that from an error raised in the apply
    layer. The reasons travel on the exception, so a caller that treats it
    as a terminal state keeps them.
    """

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        #: The same shape `apply` returns, with no output file: the
        #: declines, their reasons, and the counts.
        self.record = record


# --------------------------------------------------------------- primitives

def bond_graph(rt) -> dict:
    """{atom name: set of bonded atom names} from the library's bond list."""
    g: dict = {}
    for b in rt.bonds:
        g.setdefault(b.id1.atom, set()).add(b.id2.atom)
        g.setdefault(b.id2.atom, set()).add(b.id1.atom)
    return g


#: The bond separation from which an intra-residue contact is counted. The
#: value is measured rather than chosen.
#:
#: A torsion rotation cannot change the distance between two atoms one or
#: two bonds apart: those distances are what the bond and angle restraints
#: hold. It can change a 1-4 distance, so on the arithmetic alone a 1-4
#: pair belongs in a clash measure. The counts place the floor one bond
#: further out. Over the 538 library components of one two-chain model,
#: the pairs whose van der Waals overlap passes the clash floor number:
#:
#:   separation 1 (1-2)   3968     every bond in the model
#:   separation 2 (1-3)   4348     every angle in the model
#:   separation 3 (1-4)    448     TYR CG-CZ, TRP CE2-CZ3, ILE C-CG2 ...
#:   separation 4           7
#:   separation 5           2
#:
#: The 448 are dominated by aromatic rings, where no torsion can change the
#: distance at all, and by the C(i)-CG2 contact every ILE, VAL and THR
#: carries. Reporting them would refuse a chi1 rotation on every branched
#: residue in the model. The five intra-residue contacts the wwPDB
#: validation service flagged as new on that model all sit at separation 4
#: or 5, which is also where MolProbity's own exclusion ends.
WITHIN_RESIDUE_MIN_BONDS = 4

#: A hydrogen bond between two atoms four bonds apart inside one residue
#: would close a five-membered ring, which leaves no position for the
#: hydrogen. The polar-pair exclusion that `_overlaps` applies to every
#: other pair is therefore not applied to an intra-residue pair below this
#: separation, which in practice is a pair at exactly four bonds. On the
#: model above the difference is three pairs, one of which is a threonine
#: O to OG1, which the validation service reports as a clash and which
#: lies 0.013 A inside the polar window.
WITHIN_RESIDUE_NO_HBOND_BELOW = 5


def bond_separations(rt, cap: int = 8) -> dict:
    """{(atom name, atom name): bonds between them} from the library.

    Both orders of every pair are present, and every atom is at zero from
    itself. A pair further apart than `cap` is absent rather than recorded
    as a large number, and so is a pair naming an atom the component does
    not define, which is not a statement about the geometry. The zero
    entry of each named atom tells the two cases apart.
    """
    graph = bond_graph(rt)
    out: dict = {}
    for a in graph:
        out[(a, a)] = 0
        seen, front, d = {a}, [a], 0
        while front and d < cap:
            d += 1
            nxt = []
            for x in front:
                for y in graph.get(x, ()):
                    if y in seen:
                        continue
                    seen.add(y)
                    nxt.append(y)
                    out[(a, y)] = d
            front = nxt
    return out


def fragment_beyond(graph: dict, hinge: str, toward: str,
                    present: set):
    """Names reachable from `toward` without using the bond to `hinge`.

    Returns None when `toward` and `hinge` lie in a ring, and a set of names
    otherwise. The two answers are different types because the caller must
    act differently on them: a ring admits no rigid rotation about that bond
    at all, while an empty set means the atoms beyond it are simply not
    modelled, which is a property of this structure and not of the chemistry.
    Collapsing both into an empty result makes a missing side chain
    indistinguishable from a ring.
    """
    if toward not in graph:
        return set()           # not a ring; the library has no such atom
    # The walk is allowed to reach the hinge, because reaching it is the
    # ring test. Only the single edge between `toward` and `hinge` is
    # excluded, so arriving at the hinge by any other path proves a cycle
    # through that bond. Skipping the hinge on every edge instead would make
    # the test unsatisfiable and admit a rotation that breaks a ring.
    seen, stack = {toward}, [toward]
    while stack:
        cur = stack.pop()
        for nb in graph.get(cur, ()):
            if {cur, nb} == {toward, hinge}:
                continue
            if nb in seen:
                continue
            if nb == hinge:
                # Reached by another path, so `toward` and `hinge` lie in a
                # ring and no rigid rotation about that bond exists.
                return None
            seen.add(nb)
            stack.append(nb)
    return seen & present


def _rodrigues(points: np.ndarray, origin: np.ndarray, axis: np.ndarray,
               radians: float) -> np.ndarray:
    """Rotate `points` about the line (origin, axis) by `radians`."""
    n = axis / np.linalg.norm(axis)
    p = points - origin
    c, s = math.cos(radians), math.sin(radians)
    return (p * c
            + np.cross(n, p) * s
            + np.outer(p @ n, n) * (1.0 - c)) + origin


def rotate_atoms(atoms: list, origin, axis, degrees: float) -> None:
    """Rotate these gemmi Atoms in place. Distances among them are exact."""
    if not atoms:
        return
    pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms])
    o = np.array([origin.x, origin.y, origin.z])
    ax = np.array([axis.x, axis.y, axis.z])
    new = _rodrigues(pts, o, ax, math.radians(degrees))
    for a, row in zip(atoms, new):
        a.pos = gemmi.Position(*(float(x) for x in row))


def angle_normal(a, b, c):
    """A vector normal to the plane of the angle a-b-c, or None if colinear.

    Rotating about this axis changes the angle and leaves both arm lengths
    untouched. A colinear angle has no such plane, so there is no axis and
    the caller must decline rather than pick one.
    """
    u = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    v = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    n = np.cross(u, v)
    if np.linalg.norm(n) < 1e-8:
        return None
    return gemmi.Position(*(float(x) for x in n))


# ------------------------------------------------------------- the checkers

def restraint_key(kind: str, atoms) -> tuple:
    """A restraint's identity, independent of the order its atoms are named.

    A restraint library stores a backbone angle as C-CA-CB. A wwPDB
    validation report prints the same angle as CB-CA-C. Both name one
    restraint, so the key folds the two orders together and a lookup made
    in the report's order finds the restraint measured in the library's.

    Only the symmetries a restraint has are folded, so two distinct
    restraints cannot collapse onto one key:

      bond    A-B is B-A             both atoms sorted
      angle   A-B-C is C-B-A         the apex held in place, the outer two
                                     sorted. A-B-C and B-A-C remain
                                     different keys.
      plane   any permutation        every atom sorted

    A kind with no known symmetry is keyed exactly as given.
    """
    names = tuple(str(a) for a in atoms)
    if kind == "bond" and len(names) == 2:
        return (kind, tuple(sorted(names)))
    if kind == "angle" and len(names) == 3:
        a, b, c = names
        lo, hi = sorted((a, c))
        return (kind, (lo, b, hi))
    if kind == "plane":
        return (kind, tuple(sorted(names)))
    return (kind, names)


def _residue_restraints(rt, res, altloc: str) -> dict:
    """{key: z} for every evaluable restraint of one residue conformation.

    Keyed by `restraint_key`, so a lookup finds the restraint whichever
    order the caller names its atoms in. A collision would mean two
    distinct restraints reduced to one key and the later silently replacing
    the earlier, so the row count is asserted rather than assumed.
    """
    at, _ = measure._atoms_by_name(res, altloc)
    rows: list = []
    measure._measure_one(rt, at, {}, rows, {"missing_atom": 0, "zero_esd": 0,
                                            "uninformative_plane": 0})
    out = {restraint_key(r["kind"], r["atoms"]): r["z"] for r in rows}
    if len(out) != len(rows):
        seen: dict = {}
        clash = []
        for r in rows:
            k = restraint_key(r["kind"], r["atoms"])
            if k in seen:
                clash.append((k, seen[k], tuple(r["atoms"])))
            seen[k] = tuple(r["atoms"])
        raise RuntimeError(
            f"canonicalising restraint keys for {res.name} collapsed "
            f"{len(rows)} restraint(s) onto {len(out)} key(s), so two "
            f"distinct restraints share one key and one would be read as "
            f"the other: {clash}")
    return out


#: The atoms the peptide link and the angles it closes are made of. The
#: adjacent-residue exclusion is for that bond, so it reaches these and no
#: further: a side-chain atom of the next residue is a contact like any
#: other and is counted.
BACKBONE = {"N", "CA", "C", "O", "OXT"}

#: The longest a peptide C-N can be and still be one. Two residues whose
#: numbers differ by one and which are not linked, across a chain break or
#: a numbering gap, are not excluded from a clash measure.
PEPTIDE_MAX = 1.5


#: Bonds from each atom to its own end of the peptide bond. The bond
#: joins the first residue's C to the second's N, so an atom's distance
#: in bonds from that C, or from that N, plus the one bond between them,
#: is how far apart a pair across the link sits in the bond graph.
_BONDS_FROM_C = {"C": 0, "CA": 1, "O": 1, "OXT": 1, "N": 2, "CB": 2}
_BONDS_FROM_N = {"N": 0, "CA": 1, "C": 2, "CB": 2}


def _fewer_than_four_bonds_across_the_peptide(first, name_first: str,
                                              second,
                                              name_second: str) -> bool:
    """Whether two atoms either side of one peptide bond are bonded close.

    `first` is the residue whose C carries the bond and `second` the one
    whose N does. The rule is the one this module applies inside a
    residue: a pair fewer than `WITHIN_RESIDUE_MIN_BONDS` bonds apart
    has its distance fixed by geometry and is not a contact. Across the
    link that reaches the side chain as well as the main chain: the
    first residue's CB is three bonds from the second's N, the first's
    C is three from the second's CB, and proline's ring carbon CD is
    bonded to its own N, so it is two bonds from the preceding C and
    three from that residue's O and CA.

    Chain geometry puts these pairs inside the contact threshold, a
    carbonyl O against the next proline's CD nearly always. On one
    structure, excluding them takes the count over the model from 57 to
    11.
    """
    da = _BONDS_FROM_C.get(name_first.strip().upper())
    nm = name_second.strip().upper()
    db = _BONDS_FROM_N.get(nm)
    if nm == "CD" and second.name.strip().upper() == "PRO":
        db = 1
    if da is None or db is None:
        return False
    return da + 1 + db < WITHIN_RESIDUE_MIN_BONDS


def _peptide_order(a_res, b_res) -> int:
    """+1 where `a_res` carries the C of a peptide bond to `b_res`, -1
    where it carries the N, and 0 where the two are not bonded."""
    def atom(res, name):
        for at in res:
            if at.name.strip().upper() == name:
                return at
        return None

    c, n = atom(a_res, "C"), atom(b_res, "N")
    if c is not None and n is not None and c.pos.dist(n.pos) <= PEPTIDE_MAX:
        return 1
    c, n = atom(b_res, "C"), atom(a_res, "N")
    if c is not None and n is not None and c.pos.dist(n.pos) <= PEPTIDE_MAX:
        return -1
    return 0


def _peptide_linked(a_res, b_res) -> bool:
    """Is there a peptide bond between these two residues?

    Tested from the coordinates rather than from the numbering, because
    numbering is an annotation and the bond is the reason for the
    exclusion. Either direction counts: the caller does not know which of
    the two comes first in the chain.
    """
    def atom(res, name):
        for at in res:
            if at.name.strip().upper() == name:
                return at
        return None

    for first, second in ((a_res, b_res), (b_res, a_res)):
        c, n = atom(first, "C"), atom(second, "N")
        if c is not None and n is not None \
                and c.pos.dist(n.pos) <= PEPTIDE_MAX:
            return True
    return False


def _atom_id(chain_name: str, residue, atom) -> tuple:
    """One atom's identity, for telling a pair from another pair."""
    return (chain_name, residue.seqid.num,
            (residue.seqid.icode or "").strip(),
            atom.name.strip().upper(), measure.altloc_of(atom))


#: How far past the sum of two covalent radii two heavy atoms can sit
#: and still be bonded, in Angstrom, for inferring a residue's own
#: bonds from its coordinates where no dictionary is consulted.
LINK_NEIGHBOUR_BOND_SLACK = 0.45


def linked_pairs(st) -> set:
    """Atom pairs that are bonded, or nearly so, through a declared link.

    A link is a bond that the model declares, in the record that holds a
    depositor's covalent chemistry: a ligand bonded to a side chain, a
    disulfide, a metal and the atoms coordinating it. A contact measure
    that excluded the peptide bond and not these would read each as a
    severe clash. In an acyl-enzyme, the bond from the catalytic serine
    to the ligand, at 1.33 A, is an overlap of 1.89 A, and the atoms
    either side of it are inside the threshold as well.

    Excluded, by the rule the rest of this module applies inside a
    residue, is a pair separated by fewer than `WITHIN_RESIDUE_MIN_BONDS`
    bonds. Across a link that is the two linked atoms, and every pair
    of an atom on one side with an atom on the other whose bonds to
    their own ends of the link, plus the link, come to fewer than that.
    Each side is walked outward from its linked atom through the
    residue's own bonds, which are read from the coordinates as heavy
    atoms within a covalent distance, so no dictionary is needed and a
    component without a dictionary is treated the same way.

    Only a link whose two atoms are both present and a bonded distance
    apart is used: within the sum of the two covalent radii plus
    `LINK_NEIGHBOUR_BOND_SLACK`, or within 3.0 A for a metal coordination
    record. A record naming an atom several Angstrom from its partner is
    not a bond, whatever it declares, and excluding that pair would hide
    the contact a wrong record produces.

    Pairs are returned unordered, as frozensets of two atom identities.
    """
    out: set = set()
    try:
        model = st[0]
    except Exception:                                         # noqa: BLE001
        return out

    def side(cra):
        """`[(atom, bonds from the linked atom)]`, out to the last depth
        at which a pair across the link can still be inside the rule."""
        heavy = [x for x in cra.residue
                 if x.element != gemmi.Element("H")]
        depth = {id(cra.atom): 0}
        order = [cra.atom]
        frontier = [cra.atom]
        reach = WITHIN_RESIDUE_MIN_BONDS - 2
        for step in range(1, reach + 1):
            nxt = []
            for a in frontier:
                for b in heavy:
                    if id(b) in depth:
                        continue
                    limit = (a.element.covalent_r + b.element.covalent_r
                             + LINK_NEIGHBOUR_BOND_SLACK)
                    if a.pos.dist(b.pos) <= limit:
                        depth[id(b)] = step
                        order.append(b)
                        nxt.append(b)
            frontier = nxt
        return [(x, depth[id(x)]) for x in order]

    for con in st.connections:
        try:
            c1 = model.find_cra(con.partner1)
            c2 = model.find_cra(con.partner2)
        except Exception:                                     # noqa: BLE001
            continue
        if not (c1.atom and c2.atom and c1.residue and c2.residue):
            continue
        d = c1.atom.pos.dist(c2.atom.pos)
        bonded = (c1.atom.element.covalent_r + c2.atom.element.covalent_r
                  + LINK_NEIGHBOUR_BOND_SLACK)
        # A coordination bond is longer than a covalent one, and a
        # record of that type is taken at the distances a metal site
        # is declared at.
        if con.type == gemmi.ConnectionType.MetalC:
            bonded = max(bonded, 3.0)
        if d > bonded:
            continue
        for a, da in side(c1):
            for b, db in side(c2):
                # bonds along the path: da, the link, db
                if da + 1 + db < WITHIN_RESIDUE_MIN_BONDS:
                    out.add(frozenset((
                        _atom_id(c1.chain.name, c1.residue, a),
                        _atom_id(c2.chain.name, c2.residue, b))))
    return out


def _candidate_partners(st, ns, atoms: list, res, radius: float,
                        chain_name: str, *,
                        within_residue: bool = False,
                        bond_separation: dict | None = None,
                        linked: set | None = None):
    """Atoms near these, excluding the ones a clash measure must exclude.

    The exclusions are: the same residue, whose internal distances are the
    restraints' business; pairs across a peptide bond whose distance the
    chain geometry fixes, because a peptide C-N at 1.33 A sits 1.9 A inside
    the van der Waals sum and would make every residue read as a severe
    clash; pairs bonded through a declared link; hydrogens; and a partner
    carrying a different alternative-conformation label, which is not
    simultaneously occupied. The peptide exclusion requires a C-N bond in
    the coordinates and covers the backbone atoms of the two residues and
    any pair fewer than `WITHIN_RESIDUE_MIN_BONDS` bonds apart across the
    bond. A side-chain contact with a neighbouring residue is reported.

    `within_residue` turns the same-residue exclusion off, and the default
    keeps it. The exclusion suits a bond or angle correction, which moves
    an atom a fraction of an Angstrom against the restraints that hold the
    residue's internal distances. A free torsion search needs it off,
    because turning chi2 can swing a side-chain atom onto the residue's own
    backbone and the whole-residue exclusion would hide that contact.

    With `within_residue`, a pair separated by fewer than
    `WITHIN_RESIDUE_MIN_BONDS` bonds in the component's own bond graph is
    still excluded and every other internal pair is reported. The exact
    rule would be "every pair whose distance this rotation cannot change",
    which adds the pairs lying wholly on one side of every rotatable bond.
    Those pairs have the same overlap before and after, so `clash_verdict`
    neither creates nor deepens them and they do not affect the comparison
    this feeds. A caller that reads the map as an absolute count includes
    them.

    A pair whose separation the library cannot give, because the component
    does not name one of the two atoms, is reported rather than dropped:
    an unknown separation does not establish that the distance is fixed,
    and the before-and-after comparison makes a genuinely fixed pair inert.

    `bond_separation` is `bond_separations(rt)` for this residue's
    component and is required when `within_residue` is true. Without it the
    1-2 and 1-3 pairs could not be told from the rest and every bond in the
    residue would read as a severe clash, so its absence raises.

    `ns` is a neighbour search built by the caller, and a partner is found
    from the position it had when that search was built. Distances are
    then computed from the atoms' current positions. `_check` bounds how
    far an operation may move an atom, and the search radius carries a
    margin of about 1 A over a contact distance for a partner that an
    earlier operation of the same run has moved.
    """
    if within_residue and bond_separation is None:
        raise ValueError(
            "within_residue=True needs bond_separation, the bond-graph "
            "separations of this residue's component, or the 1-2 and 1-3 "
            "pairs cannot be told from the rest and every bond in the "
            "residue reads as a severe clash. Nothing was measured.")
    # Pairs bonded through a declared link are excluded as well. The set is
    # built here where the caller did not supply it.
    if linked is None:
        linked = linked_pairs(st)
    out = []
    for a in atoms:
        # Hydrogen is excluded on both sides, so the measure is over heavy
        # atoms and the two sides of every comparison are the same kind of
        # thing. A riding hydrogen would otherwise be scored against atoms
        # whose distance from it the geometry fixes: the amide H of residue
        # i sits 1.94 A from the carbonyl C of residue i-1, a 1-3 pair
        # across the peptide bond that the adjacent-residue exclusion,
        # keyed on BACKBONE, does not list, and it would read as an overlap
        # of 1.459 A. A genuine hydrogen contact is the validation report's
        # to find, which places hydrogens for that purpose.
        if a.element == gemmi.Element("H"):
            continue
        al = measure.altloc_of(a)
        for mark in ns.find_atoms(a.pos, "\0", radius=radius):
            cra = mark.to_cra(st[0])
            if cra.atom.element == gemmi.Element("H"):
                continue

            # A pair bonded through a declared link is not a contact. The
            # set holds pairs within one asymmetric unit, so a symmetry
            # image of the partner is still measured.
            if (linked and mark.image_idx == 0 and frozenset((
                    _atom_id(chain_name, res, a),
                    _atom_id(cra.chain.name, cra.residue, cra.atom)))
                    in linked):
                continue

            # The chain is compared by name against the chain passed in, so
            # the adjacent-residue exclusions below apply within one chain
            # and an inter-chain contact is counted whatever the two
            # residue numbers are.
            same_chain = (cra.chain.name == chain_name)

            same_residue = (
                same_chain
                and cra.residue.seqid.num == res.seqid.num
                and (cra.residue.seqid.icode or "").strip()
                == (res.seqid.icode or "").strip()
                and mark.image_idx == 0)
            sep = None
            if same_residue:
                nm_a = a.name.strip().upper()
                nm_b = cra.atom.name.strip().upper()
                # An atom is not a contact with itself. The neighbour
                # search returns the query atom, and with the
                # whole-residue exclusion off nothing else removes it: it
                # would be scored at zero distance, which this measure
                # reads as the deepest collision possible.
                if nm_a == nm_b and al == measure.altloc_of(cra.atom):
                    continue
                if not within_residue:
                    continue
                # An unknown separation is not a small one. The component
                # does not name one of these atoms, so nothing establishes
                # that their distance is fixed, and the pair is reported.
                # It is carried as an infinite separation rather than as a
                # missing one so that the two rules keyed on it read the
                # right way: the pair is intra-residue, and it is not
                # close enough for the ring argument below to apply.
                sep = bond_separation.get((nm_a, nm_b), float("inf"))
                if sep < WITHIN_RESIDUE_MIN_BONDS:
                    continue
            # The exclusion is for the peptide bond, so it requires one and
            # reaches the backbone atoms only. A contact with the next
            # residue's side chain is counted, and so is every contact with
            # a residue that merely carries the next number across a chain
            # break or a numbering gap.
            if (same_chain and mark.image_idx == 0
                    and abs(cra.residue.seqid.num - res.seqid.num) <= 1
                    and a.name.strip().upper() in BACKBONE
                    and cra.atom.name.strip().upper() in BACKBONE
                    and _peptide_linked(res, cra.residue)):
                continue
            # The pairs the main-chain rule does not name are excluded as
            # well: fewer than four bonds apart across the same bond,
            # through a CB or a proline's ring carbon.
            if (same_chain and mark.image_idx == 0
                    and abs(cra.residue.seqid.num - res.seqid.num) <= 1):
                _order = _peptide_order(res, cra.residue)
                if _order > 0 and _fewer_than_four_bonds_across_the_peptide(
                        res, a.name, cra.residue, cra.atom.name):
                    continue
                if _order < 0 and _fewer_than_four_bonds_across_the_peptide(
                        cra.residue, cra.atom.name, res, a.name):
                    continue
            al2 = measure.altloc_of(cra.atom)
            if al and al2 and al != al2:
                continue
            # The fourth element is the bond separation inside the
            # residue, None for every pair that is not an intra-residue
            # one, and infinite for one the component cannot place. It
            # travels with the pair because two rules downstream need it:
            # the key is canonicalised for an intra pair, which is found
            # twice because both its atoms are in the query list, and the
            # hydrogen-bond exclusion does not apply at four bonds, where
            # the bond would have to close a five-membered ring.
            out.append((a, cra.atom, mark.image_idx, sep,
                        (cra.chain.name, cra.residue.seqid.num,
                         (cra.residue.seqid.icode or "").strip())))
    return out


def _worst_overlap(st, atoms: list, res, *, ns=None,
                   radius: float = 5.0,
                   chain_name: str,
                   within_residue: bool = False,
                   bond_separation: dict | None = None) -> float:
    """The deepest van der Waals overlap on these atoms, in Angstroms.

    The maximum over `_overlaps`, kept because every record field that
    reports one number reports this one. Acceptance does not use it: a
    maximum cannot see a new contact appearing while it falls.
    """
    return max(_overlaps(st, atoms, res, ns=ns, radius=radius,
                         chain_name=chain_name,
                         within_residue=within_residue,
                         bond_separation=bond_separation).values(),
               default=0.0)


def _overlaps(st, atoms: list, res, *, ns=None,
              radius: float = 5.0,
              chain_name: str,
              within_residue: bool = False,
              bond_separation: dict | None = None,
              linked: set | None = None,
              partners: dict | None = None,
              pairs: dict | None = None) -> dict:
    """Every van der Waals overlap on these atoms, keyed by the pair.

    `pairs`, where a caller passes a dict, is filled with every contact
    the result counts, by its full identity: `(atom name, altloc, partner
    residue, partner atom name, partner altloc, partner outside the
    asymmetric unit)`, the last True for a symmetry image or a lattice
    translation, which the image index alone does not tell apart from the
    unit itself. The returned key names the partner by atom name, so two
    partners of one name collapse onto one key there and stay distinct
    here. A caller counting contacts reads this.

    `partners`, where a caller passes a dict, is filled with the residue
    each key's partner atom belongs to, as `(chain, number, insertion
    code)`. The key names the partner by atom name alone, which is
    enough to compare one residue's contacts either side of a move and
    is not enough to tell whether two keys found from two residues are
    one contact. A caller counting contacts over a whole model needs
    the second, and reads it here.

    `linked` is `linked_pairs(st)`, passed by a caller that measures
    many residues of one structure so that it is built once.

    The result is a mapping rather than a maximum because the key
    identifies the pair, so a comparison is between the same two atoms
    either side of a move. A maximum falls when an operation removes one
    deep contact and creates a different shallower one, and so cannot
    report the new contact.

    Symmetry-aware through the one guarded entry point, because a side chain
    rotated into a neighbouring molecule across a crystallographic contact
    looks like empty space to a search that cannot see symmetry.

    The result is a lower bound on the contacts present. Hydrogen bonds are
    excluded by element and distance because no hydrogens are placed, so a
    genuine polar clash at 2.5 A is indistinguishable here from a hydrogen
    bond at 2.5 A and is not counted. The wwPDB report, which places
    hydrogens, is the authority; this is the quantity available before one
    exists.

    `within_residue` and `bond_separation` are passed through to
    `_candidate_partners`, where they are documented. The default is the
    whole-residue exclusion, which suits a caller that corrects a bond or an
    angle; a free torsion search uses the other.
    """
    from ..refine.contacts import (CLASH_FLOOR, HBOND_MAX, POLAR,
                                   _radius as vdw)
    # No donor-acceptor pair is shorter than this. Below it the
    # contact is impossible and is a clash whatever the elements.
    HBOND_MIN = 2.2
    if ns is None:
        ns = symmetry.neighbor_search(st, radius)
    out: dict = {}
    for a, other, image, sep, partner_residue in _candidate_partners(
            st, ns, atoms, res, radius, chain_name,
            within_residue=within_residue,
            bond_separation=bond_separation, linked=linked):
        key = (a.name, measure.altloc_of(a), other.name,
               measure.altloc_of(other), int(image))
        if sep is not None and key[2:4] < key[0:2]:
            # One physical pair, one key. Inside a residue both atoms are
            # in the query list, so the pair is found twice, once from each
            # end, and would land under two keys. The comparison would still
            # be right, since both keys appear on both sides of it, but the
            # pair would be named twice in every decline and counted twice
            # in every tally. Only the intra-residue path can produce the
            # reversed pair, so only it is canonicalised.
            key = (key[2], key[3], key[0], key[1], key[4])
        _ni = st.cell.find_nearest_pbc_image(a.pos, other.pos, image)
        d = _ni.dist()
        _full = (a.name, measure.altloc_of(a), partner_residue, other.name,
                 measure.altloc_of(other), not _ni.same_asu())
        if d <= 0.0:
            # Two distinct atoms at one position is the deepest collision
            # possible, so it is recorded at the full van der Waals sum
            # rather than skipped as a zero distance.
            _val = round(vdw(a) + vdw(other), 3)
            if pairs is not None and _val > pairs.get(_full, 0.0):
                pairs[_full] = _val
            if _val > out.get(key, 0.0):
                out[key] = _val
                if partners is not None:
                    partners[key] = partner_residue
            continue
        # A hydrogen bond is not a clash, and without hydrogens placed the
        # two are told apart by element and distance. The polar elements,
        # the upper bound and the clash floor come from this package's
        # water triage rather than from a second copy here. A backbone
        # carbonyl O accepting from an amide N sits 2.55 A away, which is
        # 0.52 A inside the van der Waals sum, so counting it would decline
        # every operation on a carbonyl.
        #
        # The window has a lower bound as well, `HBOND_MIN`, defined above.
        # Two polar atoms closer than that, such as a nitrogen and an
        # oxygen 0.5 A apart, cannot be hydrogen-bonded and are scored as a
        # clash.
        if (a.element.name.upper() in POLAR
                and other.element.name.upper() in POLAR
                and HBOND_MIN <= d <= HBOND_MAX
                and not (sep is not None
                         and sep < WITHIN_RESIDUE_NO_HBOND_BELOW)):
            continue
        over = (vdw(a) + vdw(other)) - d
        # The same floor the water triage uses. Below it a contact is close
        # and chemically ordinary: a water hydrogen-bonded to a carbonyl O
        # necessarily sits about 2.9 A from that same carbonyl carbon, which
        # is 0.35 A inside the sum and is not a defect.
        if over < CLASH_FLOOR:
            continue
        _val = round(over, 3)
        if pairs is not None and _val > pairs.get(_full, 0.0):
            pairs[_full] = _val
        if _val > out.get(key, 0.0):
            out[key] = _val
            if partners is not None:
                partners[key] = partner_residue
    return out


#: The peptide plane spans two residues, and the restraint library works
#: per monomer.
#:
#: The CCP4 monomer library restrains planes within a monomer. The peptide
#: plane runs CA(i) C(i) O(i) N(i+1) CA(i+1), across the link, so no
#: per-monomer restraint covers it and the collateral test in `_check` does
#: not see it. The archive's report does: on one model a backbone edit left
#: the library's planarity count at 0 either side while the report went
#: from 10 to 12 flags, each new one at a residue where a backbone atom
#: had moved.
#:
#: Measured in Angstrom as the RMS deviation of those five atoms from
#: their best-fit plane. The test is degradation and not a threshold: a
#: plane already outside tolerance can be made worse, which a rule phrased
#: as "was satisfied, must not become unsatisfied" would not report.
#:
#: The tolerance is half the conventional plane restraint sigma of 0.02 A
#: that refinement uses. Half a sigma is the bar for a change being
#: material. The workflow is iterative: a declined operation returns on
#: the next round at the cost of a round, while an introduced outlier
#: costs a validation cycle, so the bar is set strict.
#:
#: Over the 36 operations one report proposed on one model, counted
#: against a second validation report:
#:
#:   eps off    19 applied, 3 outliers introduced
#:   eps 0.02   17 applied, the whole-component idealise declined
#:   eps 0.01   16 applied, the idealise and both tau declined, 0 introduced
#:
#: At 0.01 the three operations declined had each cleared a flag, so the
#: flag total is unchanged and the model gains no new outliers. All four
#: bond operations are kept: the condition targets backbone moves.
PLANE_EPS = 0.01
PLANE_ATOMS = (("CA", "C", "O"), ("N", "CA"))


def _plane_rms(points) -> float:
    """RMS deviation of points from their best-fit plane, in Angstrom."""
    import numpy as _np
    a = _np.array([[p.x, p.y, p.z] for p in points], dtype=float)
    a -= a.mean(axis=0)
    return float(_np.linalg.svd(a, compute_uv=False)[-1] / _np.sqrt(len(a)))


#: The longest C(i)-N(i+1) distance, in Angstrom, read as a peptide bond
#: by `_peptide_planes`; past it the two residues are not bonded and no
#: plane joins them.
PEPTIDE_BOND_MAX_A = 2.0


def _peptide_planes(st, chain_name: str, seqid: int,
                    icode: str = "") -> dict:
    """{(chain, first, second): rms} for the peptide planes that touch the
    residue `seqid` with insertion code `icode`, each residue named by its
    number and insertion code.

    Both the plane into the residue and the plane out of it, because an
    operation on residue i moves atoms that sit in each. The neighbours are
    the residues before and after it in the chain's order, which is the
    order of the peptide bonds whatever the numbering, so a residue that
    shares its number with an insertion residue is paired with its true
    neighbour. A pair whose C-N distance exceeds `PEPTIDE_BOND_MAX_A` is
    not bonded and carries no plane.
    """
    chain = None
    for ch in st[0]:
        if ch.name == chain_name:
            chain = ch
            break
    if chain is None:
        return {}
    want = (int(seqid), (icode or "").strip())
    residues = list(chain)
    idx = next((k for k, r in enumerate(residues)
                if (r.seqid.num, (r.seqid.icode or "").strip()) == want),
               None)
    if idx is None:
        return {}

    def label(r):
        return f"{r.seqid.num}{(r.seqid.icode or '').strip()}"

    out = {}
    for k in (idx - 1, idx):
        if k < 0 or k + 1 >= len(residues):
            continue
        a, b = residues[k], residues[k + 1]
        pts = []
        try:
            for nm in PLANE_ATOMS[0]:
                pts.append(a[nm][0].pos)
            for nm in PLANE_ATOMS[1]:
                pts.append(b[nm][0].pos)
            if a["C"][0].pos.dist(b["N"][0].pos) > PEPTIDE_BOND_MAX_A:
                continue
        except (RuntimeError, IndexError, KeyError):
            # A missing backbone atom is not a plane. Absent, not zero.
            continue
        out[(chain_name, label(a), label(b))] = _plane_rms(pts)
    return out


def clash_verdict(before: dict, after: dict) -> dict:
    """The clash decision as a function of the two contact maps.

    `before` and `after` map a contact pair key to the van der Waals
    overlap at that pair, in Angstroms, as `_overlaps` returns. A pair
    absent from `before` had no measured overlap, which is 0.0 and not a
    missing value: two atoms that were not in contact and now are is the
    case this comparison exists for.

    Returns the fields a decline record carries, plus `worsened`, the
    human-readable list of pairs that refuse the operation.

    The comparison is per pair rather than of maxima, because the deepest
    overlap on the moved atoms can fall while the operation creates a
    contact that did not exist. A comparison of maxima accepts that
    operation. A comparison per pair refuses it and names the two atoms.

    The converse does not happen: `worst_overlap_before` is the maximum
    over `before`, so any pair whose after value exceeds it by more than
    the tolerance also exceeds its own before value by more than the
    tolerance. So an empty `worsened` implies
    `would_decline_on_the_worst_overlap_alone` is false, which
    `_check` asserts.
    """
    worsened, pairs = [], []
    for key, now in sorted(after.items()):
        was = before.get(key, 0.0)
        if now > CLASH and now > was + CLASH_TOLERANCE:
            worsened.append(
                f"{key[0]}{('/' + key[1]) if key[1] else ''} to "
                f"{key[2]}{('/' + key[3]) if key[3] else ''}"
                f"{' across a symmetry image' if key[4] else ''} "
                f"{was:.2f} to {now:.2f} A")
            pairs.append({"atoms": [key[0], key[2]],
                          "altlocs": [key[1], key[3]],
                          "symmetry_image": int(key[4]),
                          "overlap_before": round(was, 3),
                          "overlap_after": round(now, 3)})
    before_worst = max(before.values(), default=0.0)
    after_worst = max(after.values(), default=0.0)
    return {
        "worsened": worsened,
        "clash_pairs": pairs,
        "worst_overlap_before": round(before_worst, 3),
        "worst_overlap_after": round(after_worst, 3),
        "pairs_with_no_overlap_before": sum(
            1 for p in pairs if p["overlap_before"] == 0.0),
        "would_decline_on_the_worst_overlap_alone": bool(
            after_worst > CLASH
            and after_worst > before_worst + CLASH_TOLERANCE),
    }


def _check(st, rt, res, altloc, target, before_z, before_overlap,
           moved: list, rigid_pairs, ns=None, before_positions=None,
           max_shift: float = 1.0, *, chain_name: str,
           detail: dict | None = None, density=None) -> str:
    """Why this operation is not acceptable, or "" if it is.

    The return value is the sentence a decline record carries, so an empty
    string means accept and anything else is both the verdict and its
    reason. `detail`, when given, is filled with the clash figures as
    fields so a consumer need not parse that sentence.

    `before_overlap` is a mapping from `_overlaps` keyed by contact pair,
    not a maximum, and every caller in this module passes the mapping. A
    float is also accepted and is treated as a mapping with one unnamed
    contact. No pair measured afterwards shares that key, so each is then
    compared against zero, and the float supplies only the worst-overlap
    figure quoted in a decline.
    """
    after_z = _residue_restraints(rt, res, altloc)

    # The density condition, measured where the atoms now are. This runs
    # first because it is a precondition on moving coordinates at all,
    # not one more geometric comparison: a move that lands atoms outside
    # the density is wrong whatever it does to a restraint. A good value
    # at the starting position is not evidence about the new one, so the
    # sample is taken after the operation has been applied in memory and
    # before it is accepted.
    if density is not None and moved:
        # What the operation claims decides how the density is read. An
        # operation with a `target` is correcting a measured restraint to
        # its ideal; one without is changing a conformation. See
        # `depverdict.geometry.evidence` for why the two are not the same
        # question.
        claim = (evidence.RESTRAINT if target is not None
                 else evidence.CONFORMATION)
        verdict = density.support(moved, before_positions, claim=claim)
        if detail is not None:
            # The sampled values and the decision are recorded as fields
            # as well as in the sentence, so a reader can compare the
            # support for a declined move with the support for what it
            # would have replaced, which matters most at a weakly ordered
            # site.
            detail["density"] = verdict
            detail["density_outcome"] = verdict["outcome"]
            detail["density_weakest_after"] = \
                verdict["after"]["weakest_sigma"]
            detail["density_weakest_before"] = (
                (verdict["before"] or {}).get("weakest_sigma"))
            detail["density_fell_sigma"] = verdict["fell_sigma"]
            detail["density_fell_at_atom"] = verdict["fell_at_atom"]
        if not verdict["permits_automatic_move"]:
            return (f"the experimental density does not support moving "
                    f"these atoms: {verdict['why']} "
                    f"({verdict['outcome']})")

    if target is not None:
        # Canonicalised on both sides. The caller names the atoms in the
        # order its outlier row did, which for a report-sourced target is
        # the report's order and not the library's.
        target = restraint_key(target[0], target[1])
        z = after_z.get(target)
        if z is None:
            return (f"the targeted restraint {target} could not be measured "
                    f"after the operation, so nothing was established")
        if abs(z) > TARGET_Z:
            return (f"the targeted restraint is still at Z {z:+.2f} after the "
                    f"operation, outside the {TARGET_Z} it must reach")

    worsened = []
    for key, z0 in before_z.items():
        z1 = after_z.get(key)
        if z1 is None:
            continue
        if abs(z0) <= COLLATERAL_Z and abs(z1) > COLLATERAL_Z:
            worsened.append(f"{key[0]} {'-'.join(key[1])} Z {z0:+.2f} to "
                            f"{z1:+.2f}")
    if worsened:
        return ("the operation would push restraints that were satisfied "
                "outside tolerance: " + "; ".join(worsened[:4])
                + (f" (and {len(worsened) - 4} more)"
                   if len(worsened) > 4 else ""))

    # The peptide plane, which the per-monomer library does not restrain.
    # The before state is reconstructed by putting the moved atoms back, so
    # this needs nothing from the call site and cannot fall out of step
    # with it.
    if moved and before_positions:
        after_planes = _peptide_planes(st, chain_name, res.seqid.num,
                                       res.seqid.icode)
        # The positions are copied by value. `atom.pos` is a reference into
        # the structure, so a list of them is a list of live aliases:
        # overwriting `a.pos` changes what the captured entry reads, and
        # restoring from it would leave the atom where it already is.
        now = [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in moved]
        try:
            for a, p0 in zip(moved, before_positions):
                a.pos = gemmi.Position(p0.x, p0.y, p0.z)
            before_planes = _peptide_planes(st, chain_name, res.seqid.num,
                                            res.seqid.icode)
        finally:
            for a, p1 in zip(moved, now):
                a.pos = p1
        tilted = []
        for key, r0 in before_planes.items():
            r1 = after_planes.get(key)
            if r1 is not None and r1 > r0 + PLANE_EPS:
                tilted.append(f"{key[0]}/{key[1]}-{key[2]} RMS "
                              f"{r0:.4f} to {r1:.4f} A")
        if tilted:
            return ("the operation would tilt the peptide plane, which the "
                    "restraint library does not restrain because it spans "
                    "two residues: " + "; ".join(tilted))

    for (p, q), d0 in (rigid_pairs or {}).items():
        d1 = p.pos.dist(q.pos)
        if abs(d1 - d0) > RIGID_EPS:
            return (f"a distance inside the rigidly moved fragment changed by "
                    f"{d1 - d0:+.2e} A, which a rotation cannot do. This is a "
                    f"bug in depverdict, not in your model")

    # The neighbour search was built over the structure as read, so a
    # partner is found at its original position. An atom that moved further
    # than the search's margin would be measured against a stale
    # neighbourhood, so the shift is bounded rather than assumed small.
    for a, p0 in zip(moved, before_positions or []):
        if a.pos.dist(p0) > max_shift:
            return (f"atom {a.name} moved {a.pos.dist(p0):.2f} A, past the "
                    f"{max_shift} A this operation permits. A geometry "
                    f"correction is a small rigid change; a larger one is a "
                    f"rebuild and needs the map")
    after_map = _overlaps(st, moved, res, ns=ns, chain_name=chain_name)
    after_overlap = max(after_map.values(), default=0.0)
    before_map = (before_overlap if isinstance(before_overlap, dict)
                  else {("", "", "", "", 0): float(before_overlap or 0.0)})
    before_worst = max(before_map.values(), default=0.0)
    # Every contact is compared, not only the deepest. A pair that crosses
    # the clash threshold and is deeper than it was by more than the
    # tolerance declines the operation, whatever the maximum did. The pair
    # is named, because "the worst overlap rose" does not tell a reader
    # which two atoms to look at.
    v = clash_verdict(before_map, after_map)
    worsened = v["worsened"]
    if worsened:
        # The figures are recorded as fields as well as inside the message,
        # which some consumers truncate.
        # `would_decline_on_the_worst_overlap_alone` is what a comparison
        # of the deepest overlaps alone would decide, recorded so that the
        # difference between the two comparisons can be read from the
        # record.
        if detail is not None:
            detail.update({k: val for k, val in v.items()
                           if k != "worsened"})
        return (f"the operation would create a clash: "
                + "; ".join(worsened[:3])
                + (f" (and {len(worsened) - 3} more)"
                   if len(worsened) > 3 else "")
                + f", past the {CLASH} A at which a contact is a clash. The "
                  f"worst overlap on the moved atoms goes from "
                  f"{before_worst:.2f} to {after_overlap:.2f} A.")
    # No pair crossed the bar, so the maximum cannot have. `before_worst` is
    # the maximum over the before map, so any pair whose after value exceeds
    # `before_worst + CLASH_TOLERANCE` exceeds its own before value by more
    # than the tolerance and is in `worsened` above. The converse condition
    # is therefore unsatisfiable here, and reaching it raises an error
    # rather than being handled as a branch, so that a failure of the
    # implication is reported.
    if v["would_decline_on_the_worst_overlap_alone"]:
        raise GeometryError(
            f"the deepest overlap on the moved atoms rose from "
            f"{before_worst:.2f} to {after_overlap:.2f} A, past the "
            f"{CLASH} A clash threshold, while no individual contact pair "
            f"met the same condition. The per-pair comparison and the "
            f"maximum disagree, which the pair accounting does not permit, "
            f"so the overlap measurement is wrong rather than the "
            f"operation being acceptable.")
    return ""


def _snapshot(atoms: list) -> list:
    return [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in atoms]


def _restore(atoms: list, saved: list) -> None:
    for a, p in zip(atoms, saved):
        a.pos = gemmi.Position(p.x, p.y, p.z)


# ------------------------------------------------------------- the operations

def op_angle(st, res, rt, op: dict, chain=None, index=None) -> dict:
    """Bring a bond angle to its ideal value by rotating the distal fragment.

    `chain` and `index` locate this residue among its neighbours. They are
    read only where the per-monomer restraint set defines no such angle, to
    establish whether the angle spans the peptide bond and what the
    library's LINK table says about it. Nothing is moved on that path.
    """
    names = [str(x) for x in op["atoms"]]
    if len(names) != 3:
        return {"declined": "an angle operation needs three atom names"}
    a_n, b_n, c_n = names
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    for n in names:
        if n not in at:
            return {"declined": f"atom {n} is not modelled in this residue "
                                f"conformation, so the angle does not exist "
                                f"here"}
    ref = next((x for x in rt.angles
                if {x.id1.atom, x.id3.atom} == {a_n, c_n}
                and x.id2.atom == b_n), None)
    if ref is None:
        # A per-monomer table does not define an angle that spans two
        # residues. `CA-C-N` and `C-N-CA` are defined in the library's LINK
        # records, and the link route says which link governs this pair and
        # what it gives, so the decline names the table that was consulted.
        # It proposes no move: the rotation below walks one component's bond
        # graph and the fragment to turn lies in the other residue.
        spanning, spans = "", False
        if chain is not None and index is not None:
            try:
                spanning, spans = link.explain_for_the_angle_route(
                    st, chain, index, names, observed=op.get("observed"))
            except Exception as exc:                         # noqa: BLE001
                spanning, spans = (f"the link route could not be consulted: "
                                   f"{type(exc).__name__}: {exc}"), False
        if spanning:
            return {"declined": spanning, "spans_a_peptide_bond": spans}
        return {"declined": f"the per-monomer restraint set defines no angle "
                            f"{a_n}-{b_n}-{c_n} for {res.name}, so there is "
                            f"no ideal value to move toward"
                            + ("" if chain is not None else
                               ". The link table was NOT consulted, because "
                               "this call was made without the neighbouring "
                               "residues, so an angle spanning the peptide "
                               "bond would be indistinguishable from one the "
                               "library genuinely does not define")}
    if not ref.esd:
        return {"declined": "the library gives this angle no standard "
                            "deviation, so no Z can be computed"}

    graph = bond_graph(rt)
    present = set(at)
    frag = fragment_beyond(graph, b_n, c_n, present)
    if frag is None:
        return {"declined": f"{b_n} and {c_n} lie in a ring, so no rotation "
                            f"about that bond exists that keeps the ring "
                            f"closed. A ring's internal geometry is corrected "
                            f"by idealising the group, not by rotating it"}
    if not frag:
        return {"declined": f"no atom beyond {c_n} is modelled in this "
                            f"residue conformation, so there is no fragment "
                            f"to rotate"}
    # The apex and the far arm must not be inside the fragment that moves.
    if a_n in frag or b_n in frag:
        return {"declined": f"the fragment beyond {b_n} contains {a_n} or "
                            f"{b_n} itself, so rotating it would not change "
                            f"the angle"}

    axis = angle_normal(at[a_n].pos, at[b_n].pos, at[c_n].pos)
    if axis is None:
        return {"declined": "the three atoms are colinear, so the angle has "
                            "no plane and there is no axis to rotate about"}

    moved = [at[n] for n in sorted(frag)]
    before = _snapshot(moved)
    obs = measure._angle_deg(at[a_n].pos, at[b_n].pos, at[c_n].pos)
    delta = ref.value - obs
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))
    rigid = {}
    for i, p in enumerate(moved):
        for q in moved[i + 1:]:
            rigid[(p, q)] = p.pos.dist(q.pos)
        rigid[(at[b_n], p)] = at[b_n].pos.dist(p.pos)

    # Both signs are tried and the result is measured. The sign that brings
    # the angle to its ideal value depends on the orientation of the normal,
    # so it is established by measurement rather than derived from a sign
    # convention.
    for sign in (+1.0, -1.0):
        _restore(moved, before)
        rotate_atoms(moved, at[b_n].pos, axis, sign * delta)
        got = measure._angle_deg(at[a_n].pos, at[b_n].pos, at[c_n].pos)
        if abs(got - ref.value) <= 0.05:
            clash: dict = {}
            why = _check(st, rt, res, altloc, ("angle", (a_n, b_n, c_n)),
                         before_z, before_overlap, moved, rigid,
                         ns=op.get("_ns"), before_positions=before,
                chain_name=str(op.get("chain", "")), detail=clash, density=op.get("_density"))
            if why:
                _restore(moved, before)
                return {"declined": why, "attempted_rotation_deg":
                        round(sign * delta, 3), **clash}
            return {"applied": True, "rotation_deg": round(sign * delta, 3),
                    "atoms_moved": sorted(frag),
                    "angle_before": round(obs, 3),
                    "angle_after": round(got, 3),
                    "ideal": round(ref.value, 3),
                    **_against_report(op, got),
                    "z_before": round((obs - ref.value) / ref.esd, 2),
                    "z_after": round((got - ref.value) / ref.esd, 2),
                    "worst_overlap_before": max(before_overlap.values(), default=0.0),
                    "worst_overlap_after": _worst_overlap(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))}
    _restore(moved, before)
    return {"declined": f"neither rotation direction reached the ideal angle "
                        f"{ref.value:.2f}, which it should by construction. "
                        f"This is a bug in depverdict, not in your model"}


def op_tau(st, res, rt, op: dict, next_res=None) -> dict:
    """Fix N-CA-C by rotating the carbonyl, tuned to hold the peptide bond.

    The fragment beyond CA through C leaves the residue: C is bonded to the
    next residue's N, which a per-residue restraint set does not know about.
    So the rotation is not taken straight to the ideal angle. The largest
    fraction of it that leaves the peptide bond inside tolerance is found by
    search, and the operation is accepted only if the angle also reaches
    tolerance at that fraction. On one structure, a rotation taken to the
    ideal value regardless leaves the peptide bond of five residues
    between 1.08 and 1.45 A, against an ideal 1.329.
    """
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    for n in ("N", "CA", "C"):
        if n not in at:
            return {"declined": f"backbone atom {n} is not modelled here"}
    ref = next((x for x in rt.angles
                if {x.id1.atom, x.id3.atom} == {"N", "C"}
                and x.id2.atom == "CA"), None)
    if ref is None or not ref.esd:
        return {"declined": "the library defines no N-CA-C angle with a "
                            "standard deviation for this residue"}
    graph = bond_graph(rt)
    frag = fragment_beyond(graph, "CA", "C", set(at))
    if frag is None:
        return {"declined": "CA and C lie in a ring in this component's "
                            "restraints, which no standard amino acid does. "
                            "Nothing was changed"}
    if not frag:
        return {"declined": "no carbonyl atom is modelled here, so there is "
                            "no fragment to rotate"}
    axis = angle_normal(at["N"].pos, at["CA"].pos, at["C"].pos)
    if axis is None:
        return {"declined": "N, CA and C are colinear, so the angle has no "
                            "plane and there is no axis to rotate about"}

    nat = (measure._atoms_by_name(next_res, altloc)[0]
           if next_res is not None else {})
    link_n = nat.get("N")
    IDEAL_PEPTIDE, PEPTIDE_ESD = 1.329, 0.014

    moved = [at[n] for n in sorted(frag)]
    before = _snapshot(moved)
    obs = measure._angle_deg(at["N"].pos, at["CA"].pos, at["C"].pos)
    full = ref.value - obs
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))
    link_before = (at["C"].pos.dist(link_n.pos) if link_n is not None
                   else None)
    rigid = {}
    for i, p in enumerate(moved):
        for q in moved[i + 1:]:
            rigid[(p, q)] = p.pos.dist(q.pos)
        rigid[(at["CA"], p)] = at["CA"].pos.dist(p.pos)

    # The sign is measured rather than derived, as in op_angle, and the
    # fraction is searched from the full rotation down. The first fraction
    # that satisfies both the angle and the link is taken, so a larger
    # correction that works is preferred over a smaller one: a partial
    # rotation leaving the angle outside tolerance is not a correction.
    best = None
    for sign in (+1.0, -1.0):
        for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            _restore(moved, before)
            rotate_atoms(moved, at["CA"].pos, axis, sign * full * frac)
            got = measure._angle_deg(at["N"].pos, at["CA"].pos, at["C"].pos)
            z_angle = (got - ref.value) / ref.esd
            if abs(z_angle) > TARGET_Z:
                continue
            if link_n is None:
                best = (sign, frac, got, z_angle, None, None)
                break
            d = at["C"].pos.dist(link_n.pos)
            z_link = (d - IDEAL_PEPTIDE) / PEPTIDE_ESD
            if abs(z_link) <= COLLATERAL_Z:
                best = (sign, frac, got, z_angle, d, z_link)
                break
        if best:
            break

    if best is None:
        _restore(moved, before)
        if link_n is None:
            return {"declined":
                    "no rotation brought N-CA-C inside tolerance, and the "
                    "next residue has no modelled N so the peptide bond "
                    "could not be checked either. Nothing was kept"}
        return {"declined":
                f"no rotation of the carbonyl both brings N-CA-C to "
                f"{ref.value:.2f} and leaves the peptide bond to the next "
                f"residue inside tolerance of {IDEAL_PEPTIDE} +/- "
                f"{PEPTIDE_ESD}. The angle is {obs:.2f} and the link is "
                f"{link_before:.3f} A, so this residue cannot be corrected "
                f"rigidly: it needs a restrained refinement against the map. "
                f"Nothing was kept"}

    sign, frac, got, z_angle, d, z_link = best
    _restore(moved, before)
    rotate_atoms(moved, at["CA"].pos, axis, sign * full * frac)
    clash: dict = {}
    why = _check(st, rt, res, altloc, None, before_z, before_overlap,
                 moved, rigid, ns=op.get("_ns"), before_positions=before,
        chain_name=str(op.get("chain", "")), detail=clash, density=op.get("_density"))
    if why:
        _restore(moved, before)
        return {"declined": why,
                "attempted_rotation_deg": round(sign * full * frac, 3),
                **clash}
    return {"applied": True, "rotation_deg": round(sign * full * frac, 3),
            "fraction_of_full_correction": frac,
            "atoms_moved": sorted(frag),
            "angle_before": round(obs, 3), "angle_after": round(got, 3),
            "ideal": round(ref.value, 3),
            **_against_report(op, got),
            "z_before": round((obs - ref.value) / ref.esd, 2),
            "z_after": round(z_angle, 2),
            "peptide_bond_before": (round(link_before, 4)
                                    if link_before is not None else None),
            "peptide_bond_after": round(d, 4) if d is not None else None,
            "peptide_bond_z_after": (round(z_link, 2)
                                     if z_link is not None else None),
            "peptide_bond_note": (
                None if link_n is not None else
                "the next residue has no modelled N in this conformation, so "
                "the link could not be checked and this operation is "
                "unverified on it"),
            "worst_overlap_before": max(before_overlap.values(), default=0.0),
            "worst_overlap_after": _worst_overlap(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))}


def op_idealise(st, res, rt, op: dict) -> dict:
    """Replace a group's coordinates with the dictionary conformer, superposed.

    The only operation that does not preserve the group's internal geometry,
    because that geometry is what is being corrected: a phosphate whose
    O-P-O angles have collapsed to 78 degrees has no good rotation. The
    conformer comes from the Chemical Component Dictionary, since the
    restraint library carries no coordinates, and the superposition is onto
    whichever of the group's atoms are modelled.
    """
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    comp = ccdmod.shared().get(res.name.strip().upper())
    if comp is None:
        return {"declined": f"{res.name} is not in the Chemical Component "
                            f"Dictionary, so there is no conformer to "
                            f"superpose"}
    ideal = comp.ideal_coords()
    if not ideal:
        return {"declined": f"the dictionary entry for {res.name} carries no "
                            f"conformer"}
    names = [str(x) for x in (op.get("atoms") or sorted(at))]
    usable = [n for n in names if n in at and n in ideal]
    if len(usable) < 4:
        return {"declined": f"only {len(usable)} of the named atoms are both "
                            f"modelled and present in the conformer. A "
                            f"superposition onto fewer than four atoms is "
                            f"not determined in three dimensions"}
    moved = [at[n] for n in usable]
    before = _snapshot(moved)
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))

    # `gemmi.superpose_positions(a, b).transform` maps b onto a. The
    # conformer is the set being moved, onto the atoms as modelled; the
    # inverse transform would be refused by the shift bound in `_check`.
    onto = [gemmi.Position(p.x, p.y, p.z) for p in before]
    conformer = [gemmi.Position(*ideal[n]) for n in usable]
    sup = gemmi.superpose_positions(onto, conformer)
    placed = [gemmi.Position(*sup.transform.apply(gemmi.Vec3(p.x, p.y, p.z)))
              for p in conformer]
    rmsd_to_ideal = round(float(sup.rmsd), 4)
    for a, p in zip(moved, placed):
        a.pos = gemmi.Position(p.x, p.y, p.z)
    clash: dict = {}
    why = _check(st, rt, res, altloc, None, before_z, before_overlap,
                 moved, None, ns=op.get("_ns"), before_positions=before,
                 max_shift=1.5,
        chain_name=str(op.get("chain", "")), detail=clash, density=op.get("_density"))
    if why:
        _restore(moved, before)
        out = {"declined": why,
               "rmsd_conformer_to_modelled": rmsd_to_ideal,
               "atoms_superposed": len(usable), **clash}
        if rmsd_to_ideal > IDENTITY_RMSD:
            # The decline names the question to ask. A dictionary conformer
            # that fits this group only at this rmsd means the atoms are not
            # arranged like the component they are labelled as, so the open
            # question is the identity rather than the geometry. For scale,
            # a PO4 whose O-P-O angles run 78 to 133 degrees takes the
            # conformer at 0.874 A rmsd over 5 atoms.
            out["identity_in_question"] = (
                f"the dictionary conformer for {res.name} superposes onto "
                f"these atoms at {rmsd_to_ideal:.3f} A rmsd over "
                f"{len(usable)} atoms, past the {IDENTITY_RMSD} A at which "
                f"the arrangement stops resembling the component it is "
                f"labelled as. Check the identity with ligand_identity and "
                f"the density with ligand_density before correcting any "
                f"geometry: a group modelled as the wrong compound has no "
                f"correct geometry to move toward.")
        return out
    after_z = _residue_restraints(rt, res, altloc)
    return {"applied": True, "atoms_moved": usable,
            "rmsd_moved_atoms": round(
                math.sqrt(sum(b.dist(a.pos) ** 2
                              for b, a in zip(before, moved)) / len(moved)),
                3),
            "rmsd_conformer_to_modelled": rmsd_to_ideal,
            "worst_z_before": round(max((abs(v) for v in before_z.values()),
                                        default=0.0), 2),
            "worst_z_after": round(max((abs(v) for v in after_z.values()),
                                       default=0.0), 2),
            "conformer_source": comp.coord_source() or "reference",
            "worst_overlap_before": max(before_overlap.values(), default=0.0),
            "worst_overlap_after": _worst_overlap(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))}


def op_flip(st, res, rt, op: dict) -> dict:
    """The 180 degree flip of an Asn, Gln or His terminal group."""
    code = res.name.strip().upper()
    pairs = FLIP_PAIRS.get(code)
    if not pairs:
        return {"declined": f"a flip is defined for ASN, GLN and HIS. "
                            f"{code} is not one of them"}
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    for p, q in pairs:
        if p not in at or q not in at:
            return {"declined": f"{p} or {q} is not modelled in this "
                                f"residue conformation"}
    moved = [at[n] for pr in pairs for n in pr]
    before = _snapshot(moved)
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))
    # The flip is implemented as an exchange of positions, which is what the
    # 180 degree rotation does for these groups to within their own planarity
    # restraint. Where the group is not planar enough for that to hold, the
    # restraint check below declines it rather than leaving a distorted group.
    for p, q in pairs:
        pp, qq = at[p].pos, at[q].pos
        at[p].pos, at[q].pos = gemmi.Position(qq.x, qq.y, qq.z), \
            gemmi.Position(pp.x, pp.y, pp.z)
    clash: dict = {}
    why = _check(st, rt, res, altloc, None, before_z, before_overlap,
                 moved, None, ns=op.get("_ns"), before_positions=before,
                 max_shift=3.0,
        chain_name=str(op.get("chain", "")), detail=clash, density=op.get("_density"))
    if why:
        _restore(moved, before)
        return {"declined": why, **clash}
    after_z = _residue_restraints(rt, res, altloc)
    return {"applied": True, "pairs_exchanged": [list(p) for p in pairs],
            "worst_z_before": round(max((abs(v) for v in before_z.values()),
                                        default=0.0), 2),
            "worst_z_after": round(max((abs(v) for v in after_z.values()),
                                       default=0.0), 2),
            "worst_overlap_before": max(before_overlap.values(), default=0.0),
            "worst_overlap_after": _worst_overlap(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", ""))),
            "note": "a flip is geometry-preserving and density-neutral, so "
                    "nothing here is evidence that the new orientation is "
                    "the right one. The evidence for that is the hydrogen "
                    "bonding, which this operation does not assess."}


#: A torsion is considered to have reached its target when it is within this
#: of it, in degrees. The rotation is computed from the measured difference
#: and the result is then measured, so this is a tolerance on floating-point
#: arithmetic and on the sign convention of the axis, not a search window.
CHI_REACHED_DEG = 0.05


def op_rotamer(st, res, rt, op: dict) -> dict:
    """Rotate side-chain torsions onto a target set.

    A rotation about a torsion's own bond axis is rigid: it changes no bond
    length and no bond angle anywhere, only the torsion. So the acceptance
    conditions here are the clash and restraint conditions every operation
    passes, and the restraint half of them should be satisfied exactly rather
    than approximately. The worst change in any restraint Z is reported so a
    reader can see that it was.

    The target is an input. Nothing in this function chooses a
    conformation: `op["chis"]` is supplied by the caller, so the choice can
    be made from the density and the rotamer evaluator, and examined
    separately from the mechanics of moving atoms.

    The rotamer evaluator is not consulted here. A torsion set that passes
    these conditions can still be an outlier to MolProbity, which is
    established by running the evaluator on the written model.
    """
    comp = res.name.strip().upper()
    defs = rotamer_lib.CHI_ATOMS.get(comp)
    if not defs:
        return {"declined": f"{comp} carries no side-chain torsion in this "
                            f"package's definition table, so there is "
                            f"nothing to rotate"}
    target = op.get("chis")
    if not target or all(t is None for t in target):
        return {"declined": "a rotamer operation needs a target torsion "
                            "set, and none was supplied. Nothing decided a "
                            "conformation here"}
    if len(target) > len(defs):
        return {"declined": f"{len(target)} target torsion(s) were supplied "
                            f"for {comp}, which has {len(defs)}"}

    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    graph = bond_graph(rt)
    present = set(at)

    plan = []
    for i, names in enumerate(defs):
        if i >= len(target) or target[i] is None:
            continue
        absent = [n for n in names if n not in at]
        if absent:
            return {"declined": f"chi{i + 1} of {comp} is defined by "
                                f"{'-'.join(names)} and "
                                f"{', '.join(absent)} is not modelled in "
                                f"this residue conformation, so that "
                                f"torsion does not exist here"}
        frag = fragment_beyond(graph, names[1], names[2], present)
        if frag is None:
            return {"declined": f"{names[1]} and {names[2]} lie in a ring, "
                                f"so no rotation about that bond keeps the "
                                f"ring closed. {comp} chi{i + 1} is not a "
                                f"rotatable torsion"}
        if not frag:
            return {"declined": f"no atom beyond {names[2]} is modelled in "
                                f"this residue conformation, so there is "
                                f"nothing for chi{i + 1} to move"}
        if names[0] in frag or names[1] in frag:
            return {"declined": f"the fragment beyond {names[1]} contains "
                                f"{names[0]} or {names[1]} itself, so "
                                f"rotating it would not change chi{i + 1}"}
        plan.append((i, names, frag))

    if not plan:
        return {"declined": "every supplied target torsion was None, so "
                            "nothing was asked for"}

    all_names = sorted(set().union(*(set(f) for _i, _n, f in plan)))
    moved = [at[n] for n in all_names]
    before = _snapshot(moved)
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=None,
                                    chain_name=str(op.get("chain", "")))
    before_chis = rotamer_lib.chis(res, altloc)

    # Each torsion in order, outward. Rotating chi1 carries the atoms that
    # define chi2, so a later axis is read after the earlier rotation rather
    # than from the original coordinates.
    steps = []
    for i, names, frag in plan:
        now = rotamer_lib.chis(res, altloc)
        if now is None or now[i] is None:
            _restore(moved, before)
            return {"declined": f"chi{i + 1} could not be measured after "
                                f"the preceding rotation, which should not "
                                f"happen once its atoms are present. This "
                                f"is a bug in depverdict, not in your model"}
        want = float(target[i]) % 360.0
        delta = (want - now[i] + 180.0) % 360.0 - 180.0
        sub = [at[n] for n in sorted(frag)]
        axis = gemmi.Position(at[names[2]].pos.x - at[names[1]].pos.x,
                              at[names[2]].pos.y - at[names[1]].pos.y,
                              at[names[2]].pos.z - at[names[1]].pos.z)
        # Both signs are tried and the result is measured, as in op_angle:
        # which way the rotation runs depends on the orientation of the
        # axis.
        saved = _snapshot(sub)
        for sign in (+1.0, -1.0):
            _restore(sub, saved)
            rotate_atoms(sub, at[names[1]].pos, axis, sign * delta)
            got = rotamer_lib.chis(res, altloc)[i]
            if got is not None and abs(
                    (got - want + 180.0) % 360.0 - 180.0) <= CHI_REACHED_DEG:
                steps.append({"chi": i + 1, "about": f"{names[1]}-{names[2]}",
                              "from": round(now[i], 2),
                              "to": round(got, 2),
                              "target": round(want, 2),
                              "rotation_deg": round(sign * delta, 3),
                              "atoms_moved": sorted(frag)})
                break
        else:
            _restore(moved, before)
            return {"declined": f"neither rotation direction brought "
                                f"chi{i + 1} to {want:.1f} degrees, which "
                                f"it should by construction. This is a bug "
                                f"in depverdict, not in your model"}

    # The clash check uses a fresh neighbour search rather than the shared
    # one. A torsion change moves an atom much further than a bond or angle
    # correction does: rotating a long side chain carries its far atoms
    # several Angstroms. The shared search holds every atom at the position
    # it was read at, with a margin on its radius sized for the small
    # shifts of a bond or angle correction. Passing `ns=None` makes both
    # the before and after measurements build their own, each over the
    # structure as it stands at that moment. That costs two searches per
    # rotamer operation, and these operations are few.
    #
    # The shift bound is geometric rather than a fixed limit, which would
    # refuse a correct rotamer change for being large. An atom turning
    # about an axis moves no further than twice its distance from that
    # axis, so the bound is twice the largest distance, before the move,
    # from the hinge atom of a torsion to an atom that torsion carries.
    reach = 0.0
    for _i, names, frag in plan:
        hinge = before[all_names.index(names[1])] \
            if names[1] in all_names else at[names[1]].pos
        for nm in frag:
            reach = max(reach, hinge.dist(before[all_names.index(nm)]))
    max_shift = 2.0 * reach + 1e-6

    clash: dict = {}
    why = _check(st, rt, res, altloc, None, before_z, before_overlap,
                 moved, None, ns=None, before_positions=before,
                 max_shift=max_shift, chain_name=str(op.get("chain", "")),
                 detail=clash, density=op.get("_density"))
    if why:
        _restore(moved, before)
        return {"declined": why,
                "attempted": [{k: v for k, v in x.items()
                               if k != "atoms_moved"} for x in steps],
                **clash}

    after_z = _residue_restraints(rt, res, altloc)
    # A torsion rotation is rigid, so every restraint Z should be unchanged.
    # The largest change is reported rather than asserted, because the
    # restraint condition inside `_check` is the one that refuses an
    # operation.
    worst_dz = max((abs(after_z[k] - before_z[k]) for k in before_z
                    if k in after_z), default=0.0)
    return {
        "applied": True,
        "steps": steps,
        "chis_before": [None if c is None else round(c, 2)
                        for c in (before_chis or [])],
        "chis_after": [None if c is None else round(c, 2)
                       for c in (rotamer_lib.chis(res, altloc) or [])],
        "atoms_moved": all_names,
        "worst_restraint_z_change": round(worst_dz, 4),
        "worst_overlap_before": max(before_overlap.values(), default=0.0),
        "worst_overlap_after": _worst_overlap(
            st, moved, res, ns=None,
            chain_name=str(op.get("chain", ""))),
        "max_shift_a_rotation_permits": round(max_shift, 3),
        "note": "a torsion rotation changes no bond length and no bond "
                "angle, so nothing here is evidence that the new "
                "conformation is the right one. The evidence for that is "
                "the density the target was chosen from and the rotamer "
                "evaluator's verdict on the written model, neither of "
                "which this operation consults.",
    }


def op_bond(st, res, rt, op: dict) -> dict:
    """Bring a bond to its ideal length by translating the distal fragment.

    A bond length cannot be fixed by rotation. Moving the far atom alone would
    change every angle at that atom, so the whole fragment beyond the bond is
    translated along the bond direction: the bond reaches its ideal length,
    the angle at the near atom is untouched because the direction does not
    change, and every distance inside the fragment is preserved.
    """
    names = [str(x) for x in op["atoms"]]
    if len(names) != 2:
        return {"declined": "a bond operation needs two atom names"}
    p_n, q_n = names
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    for n in names:
        if n not in at:
            return {"declined": f"atom {n} is not modelled in this residue "
                                f"conformation"}
    ref = next((b for b in rt.bonds
                if {b.id1.atom, b.id2.atom} == {p_n, q_n}), None)
    if ref is None:
        return {"declined": f"the library defines no bond {p_n}-{q_n} for "
                            f"{res.name}"}
    if not ref.esd:
        return {"declined": "the library gives this bond no standard "
                            "deviation"}
    graph = bond_graph(rt)
    frag = fragment_beyond(graph, p_n, q_n, set(at))
    if frag is None:
        return {"declined": f"{p_n} and {q_n} lie in a ring, so the bond "
                            f"cannot be lengthened by translating a fragment "
                            f"without distorting the ring. Idealise the group "
                            f"instead"}
    if not frag:
        return {"declined": f"no atom beyond {q_n} is modelled in this "
                            f"residue conformation, so there is no fragment "
                            f"to translate"}
    if p_n in frag:
        return {"declined": f"{p_n} is inside the fragment that would move, "
                            f"so the bond length would not change"}
    moved = [at[n] for n in sorted(frag)]
    before = _snapshot(moved)
    obs = at[p_n].pos.dist(at[q_n].pos)
    if obs <= 0.0:
        return {"declined": "the two atoms are at the same position, so the "
                            "bond has no direction to move along"}
    shift = ref.value - obs
    u = np.array([at[q_n].pos.x - at[p_n].pos.x,
                  at[q_n].pos.y - at[p_n].pos.y,
                  at[q_n].pos.z - at[p_n].pos.z])
    u = u / np.linalg.norm(u)
    before_z = _residue_restraints(rt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))
    rigid = {}
    for i, a in enumerate(moved):
        for b in moved[i + 1:]:
            rigid[(a, b)] = a.pos.dist(b.pos)
    for a in moved:
        a.pos = gemmi.Position(a.pos.x + float(u[0]) * shift,
                               a.pos.y + float(u[1]) * shift,
                               a.pos.z + float(u[2]) * shift)
    got = at[p_n].pos.dist(at[q_n].pos)
    if abs(got - ref.value) > 0.002:
        _restore(moved, before)
        return {"declined": f"the translation left the bond at {got:.4f} A "
                            f"rather than {ref.value:.4f}, which it should "
                            f"reach by construction. This is a bug in "
                            f"depverdict, not in your model"}
    clash: dict = {}
    why = _check(st, rt, res, altloc, ("bond", (p_n, q_n)), before_z,
                 before_overlap, moved, rigid, ns=op.get("_ns"),
                 before_positions=before,
        chain_name=str(op.get("chain", "")), detail=clash, density=op.get("_density"))
    if why:
        _restore(moved, before)
        return {"declined": why, "attempted_shift_A": round(shift, 4),
                **clash}
    return {"applied": True, "shift_A": round(shift, 4),
            "atoms_moved": sorted(frag),
            "length_before": round(obs, 4), "length_after": round(got, 4),
            "ideal": round(ref.value, 4),
            **_against_report(op, got),
            "z_before": round((obs - ref.value) / ref.esd, 2),
            "z_after": round((got - ref.value) / ref.esd, 2),
            "worst_overlap_before": max(before_overlap.values(), default=0.0),
            "worst_overlap_after": _worst_overlap(st, moved, res, ns=op.get("_ns"),
                                   chain_name=str(op.get("chain", "")))}


#: Atoms a plane correction never moves, so a side-chain plane is
#: corrected without moving the main chain.
PLANE_HELD_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

#: A plane is corrected when the RMS distance of its modelled atoms from
#: their best-fit plane exceeds this many restraint sigmas.
PLANE_Z_TO_CORRECT = 1.0

#: The projection is repeated, because planes of one residue share atoms,
#: until every corrected plane is within this many sigmas, or for at most
#: `PLANE_ROUNDS` rounds.
PLANE_Z_AFTER = 0.5
PLANE_ROUNDS = 10

#: The largest distance any atom may move in a plane correction.
PLANE_MAX_SHIFT_A = 0.5

#: A bond or angle whose |Z| after projection exceeds both its |Z| before
#: and this bar starts the restrained polish. Below it the projection is
#: kept as it is.
PLANE_POLISH_Z = 2.0
#: Levenberg-Marquardt iterations of the polish.
PLANE_POLISH_ITERATIONS = 60


def _plane_polish(at, targets, hrt, moving):
    """Least squares over the plane, bond and angle restraints that touch
    `moving`, from the current positions. Returns the restraint terms
    before and after, as sums of squared Z. Moves only `moving`."""
    import numpy as np
    names = sorted(moving)
    fixed = {n: np.array([a.pos.x, a.pos.y, a.pos.z]) for n, a in at.items()}
    mv = set(names)
    bonds = [(b.id1.atom, b.id2.atom, float(b.value), float(b.esd))
             for b in hrt.bonds
             if b.esd and b.id1.atom in at and b.id2.atom in at
             and (b.id1.atom in mv or b.id2.atom in mv)]
    angles = [(g.id1.atom, g.id2.atom, g.id3.atom, float(g.value),
               float(g.esd)) for g in hrt.angles
              if g.esd and all(x.atom in at for x in (g.id1, g.id2, g.id3))
              and any(x.atom in mv for x in (g.id1, g.id2, g.id3))]

    def positions(x):
        P = dict(fixed)
        for i, n in enumerate(names):
            P[n] = x[3 * i:3 * i + 3]
        return P

    def residuals(x):
        P = positions(x)
        r = []
        for g in targets:
            pts = np.array([P[n] for n in g["atoms"]])
            c = pts.mean(axis=0)
            nrm = np.linalg.svd(pts - c)[2][-1]
            r.extend(((pts - c) @ nrm) / g["esd"])
        for a, b, v, e in bonds:
            r.append((np.linalg.norm(P[a] - P[b]) - v) / e)
        for a, b, c, v, e in angles:
            u, w = P[a] - P[b], P[c] - P[b]
            cs = float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)))
            r.append((np.degrees(np.arccos(max(-1.0, min(1.0, cs)))) - v) / e)
        return np.array(r)

    x = np.concatenate([fixed[n] for n in names])
    r = residuals(x)
    start = float(r @ r)
    lam = 1e-3
    for _ in range(PLANE_POLISH_ITERATIONS):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            d = np.zeros(len(x))
            d[j] = 1e-5
            J[:, j] = (residuals(x + d) - r) / 1e-5
        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(10):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            r_new = residuals(x + step)
            if float(r_new @ r_new) < float(r @ r):
                x, r, lam, improved = x + step, r_new, lam / 3, True
                break
            lam *= 10
        if not improved or float(np.abs(step).max()) < 1e-6:
            break
    for i, n in enumerate(names):
        at[n].pos = gemmi.Position(*(float(v) for v in x[3 * i:3 * i + 3]))
    return {"sum_z2_before": round(start, 3),
            "sum_z2_after": round(float(r @ r), 3),
            "atoms_moved": names, "bonds": len(bonds),
            "angles": len(angles)}

DENSITY_NOT_A_CONDITION = (
    "planarity on the protein is standard geometry and is corrected, so "
    "the density at the site is not a condition of this operation. The "
    "correction asserts that the group is planar and nothing about where "
    "it sits. Inspect the result against the map")


def merged_planes(hrt) -> list:
    """The library's planes as planar groups, `[[names, esd], ...]`.

    Planes that share two or more atoms are one planar group once the
    hydrogens are gone. The library restrains the arginine guanidinium
    as two planes joined at NE and CZ, one of them holding CD, and the
    archive measures it as one plane of CD, NE, CZ, NH1 and NH2. Merged
    that way, the group is the one the archive's figure describes.

    `hrt` is a restraint set with its hydrogens removed. A group's esd
    is that of the first plane it was built from, and a plane stating
    no esd is not a group.
    """
    merged = [[set(i.atom for i in p.ids), float(p.esd)]
              for p in hrt.planes if p.esd]
    joined = True
    while joined:
        joined = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if len(merged[i][0] & merged[j][0]) >= 2:
                    merged[i][0] |= merged.pop(j)[0]
                    joined = True
                    break
            if joined:
                break
    return merged


def plane_groups(at: dict, hrt) -> list:
    """The planar groups `op_plane` measures in one conformer of a residue.

    `at` maps atom name to atom for one conformation, as
    `measure._atoms_by_name` returns it, and `hrt` is the residue's
    restraint set with hydrogens removed. A merged group is kept where
    it has four or more atoms, at least one outside `PLANE_HELD_ATOMS`,
    and every atom modelled. Each carries its sorted atom names, the
    atoms a correction may move, its esd, the largest library plane
    inside it whose atoms are all modelled, and its RMS distance from
    its own best-fit plane in Angstrom.
    """
    measurable = [tuple(i.atom for i in p.ids) for p in hrt.planes
                  if p.esd and len(p.ids) >= 4
                  and all(i.atom in at for i in p.ids)]
    groups = []
    for names, esd in merged_planes(hrt):
        names = sorted(names)
        movable = [n for n in names if n not in PLANE_HELD_ATOMS]
        if (len(names) < 4 or not movable
                or any(n not in at for n in names)):
            continue
        # The library plane inside the group that the acceptance check can
        # measure, the largest one.
        inside = [t for t in measurable if set(t) <= set(names)]
        groups.append({
            "atoms": names, "movable": movable, "esd": esd,
            "library_plane": max(inside, key=len) if inside else None,
            "rms_before": measure.plane_rms([at[n].pos for n in names])})
    return groups


def _carry_riding_hydrogens(at: dict, rt, before: dict) -> list:
    """Move every hydrogen whose parent atom moved with its parent's local
    frame, so that a riding hydrogen keeps its bond length and its angles to
    the heavy atoms around its parent.

    `at` is the residue's atoms by name for one conformation, `rt` the
    residue's restraints with their hydrogens, and `before` the position of
    every moved heavy atom before the move, by name. The frame is the
    parent and its bonded heavy atoms, extended to their bonded heavy atoms
    where fewer than two are bonded to the parent; the rotation is the
    least-squares one taking the frame's bond vectors from their old to
    their new directions about the parent, and the hydrogen is placed at
    the parent's new position plus that rotation of its old bond vector. A
    hydrogen at occupancy zero, or one whose parent the restraints do not
    name, is left where it is. Returns one row per hydrogen moved.
    """
    import numpy as np

    def _h(name):
        a = at.get(name)
        return a is not None and a.element.is_hydrogen

    nbr: dict = {}
    for b in rt.bonds:
        n1, n2 = b.id1.atom, b.id2.atom
        nbr.setdefault(n1, set()).add(n2)
        nbr.setdefault(n2, set()).add(n1)

    def _v(p):
        return np.array([p.x, p.y, p.z])

    def _was(name):
        return _v(before[name]) if name in before else _v(at[name].pos)

    carried = []
    for name, atom in sorted(at.items()):
        if not atom.element.is_hydrogen or atom.occ <= 0:
            continue
        parents = [n for n in nbr.get(name, ()) if n in at and not _h(n)]
        if len(parents) != 1 or parents[0] not in before:
            continue
        p = parents[0]
        frame = [n for n in sorted(nbr.get(p, ())) if n in at and not _h(n)]
        if len(frame) < 2:
            frame += [m for n in list(frame) for m in sorted(nbr.get(n, ()))
                      if m in at and not _h(m) and m != p
                      and m not in frame]
        if not frame:
            continue
        p0, p1 = _was(p), _v(at[p].pos)
        u0 = np.array([_was(n) - p0 for n in frame])
        u1 = np.array([_v(at[n].pos) - p1 for n in frame])
        if len(frame) == 1:
            a, b = u0[0] / np.linalg.norm(u0[0]), u1[0] / np.linalg.norm(u1[0])
            c, ax = float(np.dot(a, b)), np.cross(a, b)
            sn = float(np.linalg.norm(ax))
            if sn < 1e-12:
                rot = np.eye(3)
            else:
                k = ax / sn
                kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]],
                               [-k[1], k[0], 0]])
                rot = np.eye(3) + sn * kx + (1 - c) * (kx @ kx)
        else:
            u_, _s, vt = np.linalg.svd(u0.T @ u1)
            dd = np.sign(np.linalg.det(vt.T @ u_.T)) or 1.0
            rot = vt.T @ np.diag([1.0, 1.0, dd]) @ u_.T
        h0 = _v(atom.pos)
        h1 = p1 + rot @ (h0 - p0)
        atom.pos = gemmi.Position(float(h1[0]), float(h1[1]), float(h1[2]))
        carried.append({"atom": name, "parent": p,
                        "shift_A": round(float(np.linalg.norm(h1 - h0)), 3)})
    return carried


def op_plane(st, res, rt, op: dict) -> dict:
    """Project a side chain's planar groups onto their best-fit planes.

    The restraint library's planes for the residue are taken with their
    hydrogens removed, planes sharing two or more atoms are merged into
    one group, and each group is fitted through its atoms. Every atom of
    a group except the main chain is moved along the plane normal onto
    the plane. A group with fewer than four atoms, or with an atom the
    model does not carry, is skipped.

    Only the out-of-plane component of each position changes, so bond
    lengths and angles inside the group change to second order in that
    displacement. The acceptance conditions are those of every operation
    here: no restraint that was satisfied is pushed outside tolerance, no
    atom moves further than `PLANE_MAX_SHIFT_A` and no moved atom gains a
    clash. Density is not one of them; see `DENSITY_NOT_A_CONDITION`.

    Once the correction is accepted, every hydrogen bonded to a moved atom
    is carried with its parent's local frame (`_carry_riding_hydrogens`), so
    a model that carries riding hydrogens keeps them on their parents.
    """
    import numpy as np
    altloc = op.get("altloc", "") or ""
    at, _ = measure._atoms_by_name(res, altloc)
    # The library's planes name hydrogens, which a model does not carry,
    # and a plane is measured only where every atom it names is present.
    # A hydrogen-free copy of this residue's restraints makes each plane
    # measurable over its heavy atoms. It is a copy: the restraints the
    # rest of this module reads are shared and are not altered.
    from . import library as _library
    _code = res.name.strip().upper()
    try:
        # A component of its own, read from the monomer file: the cached
        # library entry is shared with every other caller in the process,
        # and stripping its hydrogens in place would change what they read.
        _path = _library.monomer_lib({_code}).path(_code)
        _heavy = gemmi.make_chemcomp_from_block(
            gemmi.cif.read(str(_path)).find_block(f"comp_{_code}"))
        _heavy.remove_hydrogens()
        hrt = _heavy.rt
    except Exception as exc:                                  # noqa: BLE001
        return {"declined": (f"a hydrogen-free copy of the restraints for "
                             f"{res.name} could not be made "
                             f"({type(exc).__name__}: {exc}), so its planes "
                             f"cannot be measured over the modelled atoms")}
    # The planar groups, merged the way the archive measures them. One
    # definition serves this correction and the state's planarity
    # measurement, so the group a flag names is the group corrected.
    groups = plane_groups(at, hrt)
    targets = sorted((g for g in groups
                      if g["rms_before"] > PLANE_Z_TO_CORRECT * g["esd"]),
                     key=lambda g: -g["rms_before"] / g["esd"])
    if not targets:
        return {"declined": (
                    f"no plane of {res.name} with four or more modelled "
                    f"atoms is more than {PLANE_Z_TO_CORRECT} restraint "
                    f"sigma out of plane, so there is nothing to correct"),
                "planes_examined": len(groups)}
    moved_names = sorted({n for g in targets for n in g["movable"]})
    # The side-chain atoms bonded to a group atom, outside the held main
    # chain, may move in the polish, so that a bond from the group to the
    # rest of the side chain is kept rather than stretched. They are in
    # the snapshot, the shift limit and the clash check like the rest.
    _grp = {n for g in targets for n in g["movable"]}
    _nbr = {b.id2.atom if b.id1.atom in _grp else b.id1.atom
            for b in hrt.bonds
            if (b.id1.atom in _grp) != (b.id2.atom in _grp)}
    polish_names = sorted(_grp | {n for n in _nbr if n in at
                                  and n not in PLANE_HELD_ATOMS})
    moved_names = polish_names
    moved = [at[n] for n in moved_names]
    before = _snapshot(moved)
    before_z = _residue_restraints(hrt, res, altloc)
    before_overlap = _overlaps(st, moved, res, ns=op.get("_ns"),
                               chain_name=str(op.get("chain", "")))

    def _rms(g):
        return measure.plane_rms([at[n].pos for n in g["atoms"]])

    rounds = 0
    for rounds in range(1, PLANE_ROUNDS + 1):
        for g in targets:
            pts = np.array([[at[n].pos.x, at[n].pos.y, at[n].pos.z]
                            for n in g["atoms"]])
            centre = pts.mean(axis=0)
            normal = np.linalg.svd(pts - centre)[2][-1]
            for n in g["movable"]:
                v = np.array([at[n].pos.x, at[n].pos.y, at[n].pos.z])
                v = v - float(np.dot(v - centre, normal)) * normal
                at[n].pos = gemmi.Position(float(v[0]), float(v[1]),
                                           float(v[2]))
        if all(_rms(g) <= PLANE_Z_AFTER * g["esd"] for g in targets):
            break
    # THE POLISH. Projection moves each group atom along the normal, which
    # changes a bond from the group to an atom outside it to first order.
    # Where that pushes a bond or angle past PLANE_POLISH_Z and past where
    # it started, plane, bond and angle restraints are minimised together.
    _after = _residue_restraints(hrt, res, altloc)
    _pushed = [k for k, z in _after.items()
               if z is not None and abs(z) > PLANE_POLISH_Z
               and abs(z) > abs(before_z.get(k) or 0.0) + 1e-9]
    polish = None
    if _pushed:
        polish = _plane_polish(at, targets, hrt, polish_names)
        polish["started_because"] = [str(k) for k in _pushed]
    planes = [{"atoms": g["atoms"],
               "rms_before_A": round(g["rms_before"], 3),
               "rms_after_A": round(_rms(g), 3)} for g in targets]
    clash: dict = {}
    # The worst plane is the target the acceptance check measures; every
    # other corrected plane is held to the same bar above.
    still_out = [g["atoms"] for g in targets
                 if _rms(g) > PLANE_Z_AFTER * g["esd"]]
    if still_out:
        _restore(moved, before)
        return {"declined": (f"{len(still_out)} plane(s) could not be made "
                             f"planar within {PLANE_Z_AFTER} sigma in "
                             f"{PLANE_ROUNDS} rounds: {still_out}"),
                "planes": planes}
    if targets[0]["library_plane"] is None:
        _restore(moved, before)
        return {"declined": ("no library plane inside the corrected group "
                             "can be measured by the acceptance check, so "
                             "the correction could not be judged"),
                "planes": planes}
    why = _check(st, hrt, res, altloc,
                 ("plane", tuple(targets[0]["library_plane"])),
                 before_z, before_overlap, moved, None, ns=op.get("_ns"),
                 before_positions=before, max_shift=PLANE_MAX_SHIFT_A,
                 chain_name=str(op.get("chain", "")), detail=clash,
                 density=None)
    if why:
        _restore(moved, before)
        return {"declined": why, "planes": planes, "polish": polish, **clash}
    # THE RIDING HYDROGENS. The acceptance above is over heavy atoms; the
    # hydrogens on the atoms it moved follow their parents.
    hydrogens = _carry_riding_hydrogens(
        at, rt, {n: p for n, p in zip(moved_names, before)})
    return {"applied": True, "atoms_moved": moved_names, "planes": planes,
            "hydrogens_carried": hydrogens,
            "rounds": rounds, "polish": polish,
            "max_shift_A": round(max(b.dist(a.pos)
                                     for b, a in zip(before, moved)), 3),
            "density_condition": DENSITY_NOT_A_CONDITION}


# ------------------------------------------------------ the zone refinement

#: The residues refined on either side of a standard bond or angle
#: outlier, counted along the polymer and clamped to its ends. A rigid
#: rotation corrects the value by moving one fragment, so the density at
#: that fragment can refuse it; a zone refined against the map under the
#: library's restraints moves the neighbourhood together, which is how
#: the same outlier is corrected by hand. The zone stops short of a
#: polymer residue that is not a standard amino acid (`zone_of`).
ZONE_HALF_WIDTH = 2

#: The map weight of the zone refinement as a fraction of
#: `coot_rsr.WEIGHT`, the engine's default. A lower weight gives the
#: library's geometry more influence against the map gradient, because
#: the operation corrects standard geometry and is not a refit.
ZONE_WEIGHT_FACTOR = 0.3
ZONE_WEIGHT = ZONE_WEIGHT_FACTOR * coot_rsr.WEIGHT

#: The sub-operations a zone refinement performs at a standard residue.
#: `tau`, `idealise`, `flip` and `rotamer` keep their own operations, and
#: a ligand or a modified residue keeps the rigid ones.
ZONE_KINDS = ("angle", "bond")

#: The directory under `out_dir` holding each refinement's input and
#: output coordinates.
ZONE_WORK_DIR = "zone_refinement"

#: How far an atom outside the zone may sit from where it was and still
#: count as unmoved, in Angstrom. The engine reads and writes PDB, whose
#: coordinates carry three decimals.
ZONE_OUTSIDE_EPS = 2.0e-3

#: The smallest displacement written back from the refinement, in
#: Angstrom. Below it the difference is the PDB round trip.
ZONE_MOVE_EPS = 5.0e-4

#: The `struct_conn` types that bond a zone atom to its partner. A link of
#: one of these types in which any atom of a zone residue takes part
#: refuses the refinement, whatever the partner and whether or not the
#: partner is in the engine's input, because the engine is given no
#: restraint for a declared link and would move the zone atom with
#: nothing holding it. A hydrogen-bond record is not a bond. An unknown
#: type, which includes `covale_sugar` and `covale_base`, is not evidence
#: that the link is not covalent, so it refuses as well. A peptide bond
#: between two polymer residues is not a `struct_conn` and is unaffected;
#: a peptide bond the file declares as `covale`, as it does to some
#: modified residues, refuses like any other covalent link.
ZONE_LINK_TYPES_THAT_REFUSE = ("Covale", "Disulf", "MetalC", "Unknown")

ZONE_DENSITY_NOT_A_CONDITION = (
    "a bond or angle at a standard amino acid is standard geometry and is "
    "corrected, so the density is not a condition of this operation. The "
    "2mFo-DFc and the mFo-DFc at every moved atom are sampled before and "
    "after the refinement and reported here, together with the outcome "
    "the restraint rule of depverdict.geometry.evidence would give, which "
    "decides nothing. Inspect the result against the map")

#: What the zone refinement records and what decides, stated on every
#: zone row of a call made by the driver (`apply(judged=True)`).
ZONE_RECORDED_NOT_DECIDING = (
    "the refinement is applied whenever the engine ran and returned the "
    "zone atom for atom, and the cycle's judge decides whether the result "
    "is kept. The judge reads from this record that every targeted "
    "restraint's |Z| against the library is lower on the result than on "
    "the input, and that no restraint of the zone and no peptide-link "
    "restraint of the zone and its two junctions goes from inside "
    "COLLATERAL_Z to past it (a restraint that could not be compared "
    "leaves the cycle not judged; omega carries no Z and is not "
    "compared). It measures MolProbity's clashscore and rotamer outliers "
    "and the contacts at the atoms the refinement moved, symmetry mates "
    "included (depverdict.refine.cycle.zone_contacts). Recorded and not "
    "deciding: the target against TARGET_Z and against the report's "
    "REPORT_OUTLIER_Z, the declared links of the zone, every per-pair "
    "contact of the zone that crosses or deepens past the clash bar, the "
    "largest shift, the peptide planes and the density")

#: What decides a zone refinement on a call no judge follows
#: (`apply(judged=False)`, the default, which both transports use).
ZONE_DECIDES_WITHOUT_A_JUDGE = (
    "no judge follows this call, so the operation decides: the result is "
    "applied only where the engine ran and returned the zone atom for "
    "atom, every target reaches TARGET_Z against the library and, where "
    "the row carries the report's figures, clears REPORT_OUTLIER_Z "
    "against them, no restraint of the zone and no peptide-link "
    "restraint of the zone and its two junctions is pushed from inside "
    "COLLATERAL_Z to past it, and no per-pair contact of the zone, "
    "symmetry mates included, crosses or deepens past the clash bar. "
    "Otherwise the zone is restored and the operation is declined with "
    "the reason. The clashscore and the rotamer outliers are not "
    "measured. Recorded and not deciding: the declared links of the "
    "zone, the largest shift, the peptide planes and the density")


class ZoneRefinementFailed(GeometryError):
    """The zone refinement a standard-geometry correction needs did not run.

    Raised where no operation was applied and at least one could not be
    attempted: coot-mini-rsr could not be located or started, it crashed
    or wrote nothing, its output could not be read back atom for atom, it
    moved atoms outside the zone it was given, or an atom of a zone
    residue takes part in a declared link of a type in
    `ZONE_LINK_TYPES_THAT_REFUSE`, whatever the partner. Nothing is
    concluded about the
    geometry or the density, so this is not `AllDeclined`. No rigid
    operation stands in for the refinement. The record travels on the
    exception and is written to `geometry_edits.json`. Where another
    operation of the same call was applied, the model is written and the
    operations that did not run are listed in `operations_not_run`.
    """

    def __init__(self, message: str, record: dict | None = None,
                 scope: str = refusal.UNDECLARED):
        super().__init__(message)
        self.record = record or {}
        self.scope = scope


def _engine_failure_scope(run: dict, exe: str) -> tuple:
    """The scope of an engine run that did not produce a result, decided
    by running the engine on a known-good input (`coot_rsr.engine_probe`):
    ENVIRONMENT where the engine fails there too, SITE where it runs."""
    pr = coot_rsr.engine_probe(exe)
    if pr.get("engine_runs"):
        return refusal.SITE, (
            "the engine refined a known-good input in this process, so "
            "this failure is specific to this zone's input")
    return refusal.ENVIRONMENT, ("the engine also failed on a known-good "
                                 "input: " + str(pr.get("why")))


def standard_amino_acid(name: str) -> bool:
    """Whether a component code is a standard amino acid in gemmi's
    residue table. The name half of `standard_polymer_residue`."""
    info = gemmi.find_tabulated_residue(str(name or "").strip().upper())
    return bool(info is not None and info.is_amino_acid()
                and info.is_standard())


def standard_polymer_residue(chain, res) -> bool:
    """Whether `res` is a standard amino acid inside `chain`'s polymer.

    The one classification of a standard residue: the writer routes on
    it, `propose` keeps such a residue's rows apart on it, and the state
    record stamps it on every covalent-geometry row as
    `standard_polymer_residue`, which the policy reads. The name test is
    gemmi's residue table, the test `propose` applies to a planarity row.
    A modified residue, a ligand, a water, a nucleotide and a standard
    amino acid outside a polymer are not, and keep the rigid operations.
    The structure's entities must be set up.
    """
    if not standard_amino_acid(res.name):
        return False
    key = (res.seqid.num, (res.seqid.icode or " ").strip())
    return any((r.seqid.num, (r.seqid.icode or " ").strip()) == key
               for r in chain.get_polymer())


def _window_of(chain, res, half: int) -> list:
    lo, hi = res.seqid.num - half, res.seqid.num + half
    return [r for r in chain.get_polymer() if lo <= r.seqid.num <= hi]


def zone_of(chain, res, half: int = ZONE_HALF_WIDTH) -> list:
    """The polymer residues within `half` of `res` by sequence number, in
    chain order, clamped to the polymer's ends.

    The zone stops short of a residue that is not a standard amino acid:
    that residue and everything beyond it on that side stay outside the
    zone, where the engine holds them, because the engine refines one
    contiguous range and a modified residue keeps the rigid operations.
    """
    window = _window_of(chain, res, half)
    key = (res.seqid.num, (res.seqid.icode or " ").strip())
    keys = [(r.seqid.num, (r.seqid.icode or " ").strip()) for r in window]
    if key not in keys:
        return window
    i = keys.index(key)
    a = b = i
    while a - 1 >= 0 and standard_amino_acid(window[a - 1].name):
        a -= 1
    while b + 1 < len(window) and standard_amino_acid(window[b + 1].name):
        b += 1
    return window[a:b + 1]


def _atom_key(chain_name: str, res, atom) -> tuple:
    return (chain_name, res.seqid.num, (res.seqid.icode or " ").strip(),
            atom.name, measure.altloc_of(atom))


def _label(chain_name: str, res) -> str:
    return (f"{chain_name}/{res.seqid.num}"
            f"{(res.seqid.icode or ' ').strip()} {res.name}")


def _target_value(at: dict, names: list) -> float:
    if len(names) == 2:
        return at[names[0]].pos.dist(at[names[1]].pos)
    return measure._angle_deg(at[names[0]].pos, at[names[1]].pos,
                              at[names[2]].pos)


def _target_reference(rt, kind: str, names: list):
    """The library's restraint for this bond or angle, or None."""
    if kind == "bond":
        return next((b for b in rt.bonds
                     if {b.id1.atom, b.id2.atom} == set(names)), None)
    a_n, b_n, c_n = names
    return next((x for x in rt.angles
                 if {x.id1.atom, x.id3.atom} == {a_n, c_n}
                 and x.id2.atom == b_n), None)


def _connection_type(con) -> str:
    return str(con.type).rsplit(".", 1)[-1]


def _address(con_partner) -> tuple:
    rid = con_partner.res_id
    return (con_partner.chain_name, rid.seqid.num,
            (rid.seqid.icode or " ").strip(), con_partner.atom_name,
            rid.name)


def _links_of_the_zone(st, chain, zone: list) -> list:
    """Every declared link (`struct_conn`) with one partner in the zone,
    as `(con, zone partner, other partner)` addresses."""
    in_zone = {(chain.name, r.seqid.num, (r.seqid.icode or " ").strip())
               for r in zone}
    out = []
    for con in st.connections:
        p1, p2 = _address(con.partner1), _address(con.partner2)
        if p1[:3] in in_zone:
            out.append((con, p1, p2))
        elif p2[:3] in in_zone:
            out.append((con, p2, p1))
    return out


def _is_a_peptide_bond_the_engine_restrains(con, mine: tuple,
                                            other: tuple) -> bool:
    """Whether a declared `covale` link is the peptide bond C(i)-N(i+1)
    between two residues of one chain whose types the zone engine handles
    (`coot_rsr.LINK_RESIDUES_THE_ENGINE_TYPES`), as a selenomethionine
    peptide bond recorded in `struct_conn` is. The engine restrains such a
    bond as a peptide link, so it is not a link the engine is given nothing
    for."""
    if _connection_type(con) != "Covale" or mine[0] != other[0]:
        return False
    types = coot_rsr.LINK_RESIDUES_THE_ENGINE_TYPES
    if mine[4].strip().upper() not in types \
            or other[4].strip().upper() not in types:
        return False
    a, b = sorted([mine, other], key=lambda t: t[1])
    return (b[1] - a[1] == 1 and not a[2] and not b[2]
            and a[3] == "C" and b[3] == "N")


def _link_text(con, mine: tuple, other: tuple) -> str:
    return (f"{_connection_type(con).lower()} link {mine[0]}/{mine[1]}"
            f"{mine[2]} {mine[4]} {mine[3]} - {other[0]}/{other[1]}"
            f"{other[2]} {other[4]} {other[3]} (struct_conn "
            f"{con.name or '?'})")


def _link_distances(st, links: list) -> dict:
    """{link text: distance in Angstrom, or None} for declared links."""
    out = {}
    for con, mine, other in links:
        try:
            c1 = st[0].find_cra(con.partner1)
            c2 = st[0].find_cra(con.partner2)
        except Exception:                                     # noqa: BLE001
            c1 = c2 = None
        txt = _link_text(con, mine, other)
        if not (c1 and c2 and c1.atom and c2.atom):
            out[txt] = None
            continue
        out[txt] = round(st.cell.find_nearest_image(
            c1.atom.pos, c2.atom.pos, gemmi.Asu.Any).dist(), 3)
    return out


def _peptide_link_restraints(st, chain, zone: list) -> dict:
    """The restraints across every peptide bond in the zone and at its two
    junctions, as `{(pair, quantity): (value, z)}`, with the reason where
    they cannot be measured.

    The quantities are the governing link's angles
    (`link.link_angles`), its C-N bond and omega. The per-monomer
    restraints do not reach across a peptide bond, and the zone moves the
    backbone on both sides of each of these.
    """
    out, why_not = {}, []
    residues = list(chain)
    index = {(r.seqid.num, (r.seqid.icode or " ").strip()): i
             for i, r in enumerate(residues)}
    in_zone = [index[(r.seqid.num, (r.seqid.icode or " ").strip())]
               for r in zone
               if (r.seqid.num, (r.seqid.icode or " ").strip()) in index]
    pairs = sorted({(i - 1, i) for i in in_zone if i - 1 >= 0}
                   | {(i, i + 1) for i in in_zone
                      if i + 1 < len(residues)})
    for i1, i2 in pairs:
        r1, r2 = residues[i1], residues[i2]
        tag = (f"{chain.name}/{r1.seqid.num}"
               f"{(r1.seqid.icode or ' ').strip()}-{r2.seqid.num}"
               f"{(r2.seqid.icode or ' ').strip()}")
        try:
            la = link.link_angles(chain, i1, i2)
        except Exception as exc:                              # noqa: BLE001
            why_not.append(f"{tag}: {type(exc).__name__}: {exc}")
            continue
        if la.get("declined"):
            continue
        for a in la["angles"]:
            if a.get("measured_deg") is None:
                continue
            out[(tag, "angle " + "-".join(a["atom_names"]))] = (
                a["measured_deg"], a["z_against_the_library"])
        lk = la.get("link") or {}
        lid = lk.get("link_id")
        c, n = r1.find_atom("C", "*"), r2.find_atom("N", "*")
        if lid and c is not None and n is not None:
            try:
                rt = link.peptide_links()[lid]["_link"].rt
                b = next((x for x in rt.bonds
                          if {x.id1.atom, x.id2.atom} == {"C", "N"}), None)
            except Exception:                                 # noqa: BLE001
                b = None
            d = c.pos.dist(n.pos)
            out[(tag, "bond C-N")] = (
                round(d, 4),
                round((d - b.value) / b.esd, 2) if b is not None and b.esd
                else None)
        if lk.get("omega_deg") is not None:
            out[(tag, "omega CA-C-N-CA")] = (lk["omega_deg"], None)
    return {"values": out, "not_measured": why_not}


def _refine_zone(st, chain, zone: list, *, maps_path: str, labels,
                 exe: str, work: pathlib.Path, tag: str) -> dict:
    """Run the zone refinement on the model as it now stands in memory.

    Returns `{"ran": True, "positions": {atom key: Position}, ...}`, or
    `{"ran": False, "why": ...}` where an atom of a zone residue takes
    part in a declared link of a type in `ZONE_LINK_TYPES_THAT_REFUSE`,
    whatever its partner, the engine did not run,
    wrote nothing, returned the zone with atoms missing or added, or moved
    an atom outside the zone. Nothing in `st` is changed here.
    """
    work.mkdir(parents=True, exist_ok=True)
    pin, pout = work / f"{tag}_in.pdb", work / f"{tag}_out.pdb"
    if pout.exists():
        pout.unlink()
    first, last = zone[0].seqid.num, zone[-1].seqid.num
    try:
        prep = coot_rsr.polymer_pdb(st, pin,
                                    zone=(chain.name, first, last))
    except Exception as exc:                                  # noqa: BLE001
        return {"ran": False, "scope": refusal.UNDECLARED,
                "zone": f"{chain.name}/{first}-{last}",
                "why": (f"the engine's input could not be written "
                        f"({type(exc).__name__}: {exc}), so nothing was "
                        f"refined")}
    # The engine reads one-character chain names; a longer name is written
    # under a short one and every position read back is attributed to the
    # model's own chain through this map.
    back = dict(prep.get("chain_names") or {})
    short = {v: k for k, v in back.items()}.get(chain.name, chain.name)
    info = {"engine": exe, "zone": f"{chain.name}/{first}-{last}",
            "weight": ZONE_WEIGHT, "weight_factor_of_default":
            ZONE_WEIGHT_FACTOR, "map_columns": list(labels),
            "input": str(pin), "output": str(pout),
            "chains_dropped_from_the_engine_input":
            prep.get("chains_dropped"),
            "residues_dropped_from_the_engine_input":
            len(prep.get("residues_dropped") or []),
            "links_left_out_of_the_engine_input":
            prep.get("links_left_out") or [],
            "chain_names_in_the_engine_input": back or None}
    try:
        s_in = gemmi.read_structure(str(pin))
    except (RuntimeError, ValueError, OSError) as exc:
        return {**info, "ran": False, "scope": refusal.UNDECLARED,
                "why": (f"the engine's input could not be read back "
                        f"({type(exc).__name__}: {exc}), so nothing was "
                        f"refined")}

    # A declared link in which an atom of a zone residue takes part is
    # given to the engine with no restraint holding it, whatever the
    # partner and whether or not the partner is in the engine's input,
    # so the refinement is not run.
    blocked = [_link_text(con, mine, other)
               for con, mine, other in _links_of_the_zone(st, chain, zone)
               if _connection_type(con) in ZONE_LINK_TYPES_THAT_REFUSE
               and not _is_a_peptide_bond_the_engine_restrains(
                   con, mine, other)]
    if blocked:
        return {**info, "ran": False, "scope": refusal.SITE,
                "links_that_refuse_the_refinement": blocked,
                "why": (f"a declared {blocked[0]} has an atom of the zone "
                        f"{info['zone']} as a partner, and the engine is "
                        f"given no restraint for a declared link, so the "
                        f"refinement would move that atom with nothing "
                        f"holding the link. Not run"
                        + (f"; {len(blocked) - 1} further link(s) of a "
                           f"refusing type" if len(blocked) > 1 else "")
                        + ". A zone with a covalent, disulfide, metal or "
                          "unknown-type link is not refined by this "
                          "operation")}

    run = coot_rsr.refine_one(pin, pout, maps_path, short, first,
                              resno_end=last, weight=ZONE_WEIGHT,
                              f_col=labels[0], phi_col=labels[1], exe=exe)
    if not run.get("ran"):
        _sc, _why = _engine_failure_scope(run, exe)
        return {**info, **run, "ran": False, "scope": _sc,
                "scope_because": _why}
    info.update({"argv": run.get("argv"),
                 "entered_ccp4_by": run.get("entered_ccp4_by")})
    try:
        s_out = gemmi.read_structure(str(pout))
    except (RuntimeError, ValueError, OSError) as exc:
        return {**info, "ran": False, "scope": refusal.SITE,
                "why": (f"the engine's output could not be read back "
                        f"({type(exc).__name__}: {exc}), so nothing it "
                        f"did can be written")}

    def keyed(s):
        out, twice = {}, []
        for ch in s[0]:
            for r in ch:
                for a in r:
                    k = _atom_key(back.get(ch.name, ch.name), r, a)
                    if k in out:
                        twice.append(k)
                    out[k] = a.pos
        return out, twice

    k_in, twice_in = keyed(s_in)
    k_out, twice_out = keyed(s_out)
    if twice_in or twice_out:
        return {**info, "ran": False, "scope": refusal.SITE,
                "why": (f"{len(twice_in) + len(twice_out)} atom identity "
                        f"(chain, residue, name, altloc) occurs twice in the "
                        f"engine's input or output, so its positions cannot "
                        f"be matched to the model. First: "
                        f"{(twice_in or twice_out)[0]}")}
    in_zone = {(chain.name, r.seqid.num, (r.seqid.icode or " ").strip())
               for r in zone}
    zone_keys = {k for k in k_in if k[:3] in in_zone}
    lost = sorted(zone_keys - set(k_out))
    added = sorted(k for k in set(k_out) - set(k_in) if k[:3] in in_zone)
    if lost or added:
        return {**info, "ran": False, "scope": refusal.SITE,
                "why": (f"the engine returned the zone with {len(lost)} "
                        f"atom(s) missing and {len(added)} added, so its "
                        f"result does not describe the residues refined. "
                        f"First: {(lost or added)[0]}")}
    # A position that is not a finite number is refused before anything
    # is compared: a distance to it is NaN, and NaN compares False with
    # every bar, so a test written as "moved by more than" would pass it.
    nonfinite = sorted(k for k, q in k_out.items()
                       if not all(math.isfinite(v) for v in (q.x, q.y, q.z)))
    if nonfinite:
        return {**info, "ran": False, "scope": refusal.SITE,
                "why": (f"the engine wrote {len(nonfinite)} atom position(s) "
                        f"that are not finite numbers, the first "
                        f"{nonfinite[0]}, so its result is not a refinement "
                        f"and nothing it wrote is used")}
    outside = [(k, k_in[k].dist(k_out[k])) for k in k_in
               if k not in zone_keys and k in k_out
               and not k_in[k].dist(k_out[k]) <= ZONE_OUTSIDE_EPS]
    if outside:
        k, d = max(outside, key=lambda t: t[1])
        return {**info, "ran": False, "scope": refusal.SITE,
                "why": (f"the engine moved {len(outside)} atom(s) outside "
                        f"the zone it was given, the furthest {k} by "
                        f"{d:.3f} A, so its result is not a refinement of "
                        f"that zone")}
    return {**info, "ran": True,
            "positions": {k: k_out[k] for k in zone_keys}}


def op_zone(st, chain, res, lib: dict, ops: list, *, density,
            maps_path: str, exe: str, work: pathlib.Path,
            tag: str, judged: bool = False) -> list:
    """Correct standard bond and angle outliers at one residue by refining
    the zone around it against the map.

    `ops` are the `angle` and `bond` operations at this residue. One
    refinement serves all of them: the zone is `zone_of(chain, res)`,
    refined by coot-mini-rsr at `ZONE_WEIGHT` under the monomer library's
    restraints, from the model as it now stands in memory, so an earlier
    accepted operation carries into it. Returns one result per operation,
    in order, in the shape the rigid operations return, with
    `could_not_run` in place of `declined` where the refinement did not
    run.

    Each targeted restraint is recorded before and after against the
    library, unrounded as well as rounded, with whether it reaches
    `TARGET_Z`, and against the report's own mean and sigma where the
    operation carries them, with whether it clears `REPORT_OUTLIER_Z`.
    The restraints of the zone and the peptide-link restraints of the
    zone and its two junctions pushed from inside `COLLATERAL_Z` to past
    it, the restraints that could not be measured on the result, the
    declared links of the zone, every per-pair contact of a zone residue
    that crosses or deepens past the clash bar (the comparison
    `clash_verdict` makes, symmetry mates included), the largest shift,
    the peptide planes and the density at every moved atom are recorded.

    `judged=False`, the default and the call of every transport on which
    no judge runs, applies the result only where the engine ran and
    returned the zone atom for atom, every target reaches `TARGET_Z`
    against the library and, where the row carries the report's figures,
    clears `REPORT_OUTLIER_Z` against them, no restraint of the zone and
    no peptide-link restraint is pushed past `COLLATERAL_Z`, and no
    per-pair contact crosses or deepens past the clash bar; otherwise the
    zone is restored and every operation of it is declined with the
    reason. `judged=True` is passed by the driver, whose cycle judge
    decides (`ZONE_RECORDED_NOT_DECIDING`): the result is applied
    wherever the engine ran and returned the zone atom for atom.

    An atom at occupancy zero keeps its position whatever the engine
    returned for it, and is listed under the refinement's
    `zero_occupancy_atoms_held`.
    """
    results: list = [None] * len(ops)
    targets = []
    for i, op in enumerate(ops):
        kind = (op.get("op") or "").strip()
        names = [str(x) for x in (op.get("atoms") or [])]
        need = 2 if kind == "bond" else 3
        if len(names) != need:
            results[i] = {"declined": f"a {kind} operation needs {need} "
                                      f"atom names"}
            continue
        altloc = op.get("altloc", "") or ""
        at, _ = measure._atoms_by_name(res, altloc)
        missing = [n for n in names if n not in at]
        if missing:
            results[i] = {"declined": f"atom {missing[0]} is not modelled "
                                      f"in this residue conformation, so "
                                      f"the {kind} does not exist here"}
            continue
        rt = lib[res.name.strip().upper()].rt
        ref = _target_reference(rt, kind, names)
        if ref is None and kind == "angle":
            # The per-monomer table does not define it. The rigid
            # operation names the table that does, a LINK for an angle
            # across the peptide bond, and moves nothing on that path.
            results[i] = op_angle(st, res, rt, op, chain=chain,
                                  index=list(chain).index(res))
            continue
        if ref is None:
            results[i] = {"declined": f"the library defines no bond "
                                      f"{'-'.join(names)} for {res.name}"}
            continue
        if not ref.esd:
            results[i] = {"declined": f"the library gives this {kind} no "
                                      f"standard deviation, so no Z can be "
                                      f"computed"}
            continue
        targets.append((i, op, kind, names, altloc, ref,
                        _target_value(at, names)))
    if not targets:
        return results

    zone = zone_of(chain, res)
    window = _window_of(chain, res, ZONE_HALF_WIDTH)
    in_zone_keys = {(r.seqid.num, (r.seqid.icode or " ").strip())
                    for r in zone}
    held = [_label(chain.name, r) for r in window
            if (r.seqid.num, (r.seqid.icode or " ").strip())
            not in in_zone_keys]
    labels = getattr(getattr(density, "maps", None), "best_labels", None)
    if not labels:
        why = ("the map's 2mFo-DFc column labels are not known, so the "
               "refinement cannot be told which coefficients to read")
        for i, *_ in targets:
            results[i] = {"could_not_run": why,
                          "scope": refusal.RUN_EVIDENCE}
        return results
    atoms = [(r, a) for r in zone for a in r]
    before_pos = {_atom_key(chain.name, r, a):
                  gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for r, a in atoms}
    altloc0 = targets[0][4]

    def restore():
        for r, a in atoms:
            p0 = before_pos[_atom_key(chain.name, r, a)]
            a.pos = gemmi.Position(p0.x, p0.y, p0.z)

    def zone_z():
        out = {}
        for r in zone:
            comp = lib.get(r.name.strip().upper())
            if comp is not None:
                out[(r.seqid.num, (r.seqid.icode or " ").strip())] = \
                    _residue_restraints(comp.rt, r, altloc0)
        return out

    def planes():
        out = {}
        for r in zone:
            out.update(_peptide_planes(st, chain.name, r.seqid.num,
                                       r.seqid.icode))
        return out

    def contacts():
        return {_label(chain.name, r): _overlaps(st, list(r), r, ns=None,
                                                 chain_name=chain.name)
                for r in zone}

    zone_links = _links_of_the_zone(st, chain, zone)
    z_before, planes_before, contacts_before = zone_z(), planes(), contacts()
    links_before = _peptide_link_restraints(st, chain, zone)
    declared_before = _link_distances(st, zone_links)
    run = _refine_zone(st, chain, zone, maps_path=maps_path, labels=labels,
                       exe=exe, work=work, tag=tag)
    refinement = {k: v for k, v in run.items() if k != "positions"}
    refinement["residues_held_outside_the_zone_short_of_a_non_standard_"
               "residue"] = held
    if not run.get("ran"):
        for i, *_ in targets:
            results[i] = {"could_not_run": run.get("why"),
                          "scope": run.get("scope") or refusal.UNDECLARED,
                          "refinement": refinement}
        return results

    # ZERO-OCCUPANCY ATOMS ARE HELD. An atom at occupancy zero is one the
    # depositor declared unobserved, and the decision loop holds it fixed
    # (`orchestrate.driver.zero_occupancy_held`). The engine refines the
    # zone with every atom free, so its position for such an atom is not
    # taken up: the atom stays where it was, and every measurement of the
    # zone below is made with it there.
    moved, held_zero = [], []
    for r, a in atoms:
        k = _atom_key(chain.name, r, a)
        p = run["positions"][k]
        if before_pos[k].dist(p) > ZONE_MOVE_EPS:
            if a.occ <= 0:
                held_zero.append({"atom": f"{_label(chain.name, r)} "
                                          f"{a.name}",
                                  "engine_shift_A":
                                      round(before_pos[k].dist(p), 3)})
                continue
            a.pos = gemmi.Position(p.x, p.y, p.z)
            moved.append((r, a, before_pos[k]))
    refinement["zero_occupancy_atoms_held"] = held_zero

    # The targets, against the library and, where the row came from a
    # report, against the report's own mean and sigma.
    per_target, short = [], []
    for i, op, kind, names, altloc, ref, obs in targets:
        at, _ = measure._atoms_by_name(res, altloc)
        got = _target_value(at, names)
        z0 = (obs - ref.value) / ref.esd
        z1 = (got - ref.value) / ref.esd
        unit = 4 if kind == "bond" else 3
        row = {f"{'length' if kind == 'bond' else 'angle'}_before":
               round(obs, unit),
               f"{'length' if kind == 'bond' else 'angle'}_after":
               round(got, unit),
               "ideal": round(ref.value, unit),
               "z_before": round(z0, 2), "z_after": round(z1, 2),
               "z_before_unrounded": z0, "z_after_unrounded": z1,
               "reaches_target_z": bool(abs(z1) <= TARGET_Z),
               **_against_report(op, got)}
        per_target.append((i, row))
        if abs(z1) > TARGET_Z:
            short.append(f"{kind} {'-'.join(names)} at Z {z1:+.2f} against "
                         f"the library, outside TARGET_Z {TARGET_Z}")
        if row.get("clears_the_report_threshold") is False:
            short.append(f"{kind} {'-'.join(names)} at Z "
                         f"{row['z_after_against_report']:+.2f} against the "
                         f"report's own mean and sigma, at or past its "
                         f"REPORT_OUTLIER_Z {REPORT_OUTLIER_Z}")

    z_after = zone_z()
    pushed, not_measured = [], []
    for r in zone:
        if (r.seqid.num, (r.seqid.icode or " ").strip()) not in z_before:
            not_measured.append(f"{_label(chain.name, r)}: the library "
                                f"defines no {r.name}")
    for rk, zs in z_before.items():
        za = z_after.get(rk, {})
        for key, v0 in zs.items():
            v1 = za.get(key)
            if v0 is None or v1 is None:
                not_measured.append(f"{chain.name}/{rk[0]}{rk[1]} {key[0]} "
                                    f"{'-'.join(key[1])}: no Z on the "
                                    f"{'input' if v0 is None else 'result'}")
                continue
            if abs(v0) <= COLLATERAL_Z and abs(v1) > COLLATERAL_Z:
                pushed.append(f"{chain.name}/{rk[0]}{rk[1]} {key[0]} "
                              f"{'-'.join(key[1])} Z {v0:+.2f} to {v1:+.2f}")

    links_after = _peptide_link_restraints(st, chain, zone)
    link_rows, link_pushed = [], []
    link_not_measured = list(links_before["not_measured"]) + [
        f"on the result: {w}" for w in links_after["not_measured"]]
    for k in sorted(links_before["values"]):
        if k not in links_after["values"]:
            link_not_measured.append(f"{k[0]} {k[1]}: measured on the input "
                                     f"and not on the result")
            continue
        (v0, z0), (v1, z1) = links_before["values"][k], \
            links_after["values"][k]
        row = {"peptide_bond": k[0], "restraint": k[1], "before": v0,
               "after": v1, "z_before": z0, "z_after": z1}
        if k[1].startswith("omega"):
            # Recorded as a dihedral, with no Z: it is not compared
            # against COLLATERAL_Z.
            row["carries_no_z"] = True
        elif z0 is None or z1 is None:
            link_not_measured.append(f"{k[0]} {k[1]}: no Z on the "
                                     f"{'input' if z0 is None else 'result'}")
        elif abs(z0) <= COLLATERAL_Z and abs(z1) > COLLATERAL_Z:
            row["pushed_past_collateral_z"] = True
            link_pushed.append(f"{k[0]} {k[1]} Z {z0:+.2f} to {z1:+.2f}")
        link_rows.append(row)
    for k in sorted(set(links_after["values"]) - set(links_before["values"])):
        link_not_measured.append(f"{k[0]} {k[1]}: measured on the result "
                                 f"and not on the input")
    declared_after = _link_distances(st, zone_links)

    # The density at every moved atom, before and after, per residue
    # conformation so that atom names are unique inside each sample.
    groups: dict = {}
    for r, a, p0 in moved:
        groups.setdefault((_label(chain.name, r), measure.altloc_of(a)),
                          []).append((a, p0))
    per_residue, worst = [], None
    for (lab, alt), members in groups.items():
        v = density.support([a for a, _ in members],
                            [p for _, p in members],
                            claim=evidence.RESTRAINT)
        after = v["after"]["atoms"]
        before = (v["before"] or {}).get("atoms") or []
        rows = []
        for b, a in zip(before, after):
            change = a["sigma_raw"] - b["sigma_raw"]
            rows.append({"atom": a["atom"],
                         "sigma_before": b["sigma"],
                         "sigma_after": a["sigma"],
                         "change_sigma": round(change, 2),
                         "difference_sigma_before": b["difference_sigma"],
                         "difference_sigma_after": a["difference_sigma"]})
            if worst is None or -change > worst[0]:
                worst = (-change, f"{lab} {a['atom']}")
        per_residue.append({
            "residue": lab, "altloc": alt, "atoms": rows,
            "outcome_under_the_restraint_rule": v["outcome"],
            "the_restraint_rule_would_have_permitted_it":
            v["permits_automatic_move"],
            "why_under_the_restraint_rule": v["why"]})
    density_record = {
        "decides": False,
        "condition": ZONE_DENSITY_NOT_A_CONDITION,
        "per_residue": per_residue,
        "n_atoms_sampled": sum(len(p["atoms"]) for p in per_residue),
        "largest_fall_sigma": None if worst is None else round(worst[0], 2),
        "largest_fall_at": None if worst is None else worst[1],
        "residues_the_restraint_rule_would_have_refused": [
            p["residue"] for p in per_residue
            if not p["the_restraint_rule_would_have_permitted_it"]],
    }

    planes_after = planes()
    plane_rows = [{"plane": f"{k[0]}/{k[1]}-{k[2]}",
                   "rms_before_A": round(planes_before[k], 4),
                   "rms_after_A": round(planes_after[k], 4),
                   "tilted_past_plane_eps": bool(
                       planes_after[k] > planes_before[k] + PLANE_EPS)}
                  for k in sorted(planes_before) if k in planes_after]
    contacts_after = contacts()
    worsened = []
    for lab, b_map in contacts_before.items():
        worsened += [f"{lab}: {w}" for w in
                     clash_verdict(b_map, contacts_after.get(lab, {}))
                     ["worsened"]]
    shifts = [(a.pos.dist(p0), f"{_label(chain.name, r)} {a.name}")
              for r, a, p0 in moved]
    big = max(shifts, default=(0.0, None))
    recorded, for_the_judge = [], []
    if short:
        recorded.append("the target was not reached: " + "; ".join(short))
    if worsened:
        recorded.append(f"{len(worsened)} contact(s) of the zone cross or "
                        f"deepen past the {CLASH} A clash bar: "
                        + "; ".join(worsened[:3])
                        + (" ..." if len(worsened) > 3 else ""))
    for i, op, kind, names, altloc, ref, obs in targets:
        row = dict(per_target)[i]
        if not abs(row["z_after_unrounded"]) < abs(row["z_before_unrounded"]):
            for_the_judge.append(
                f"the target {kind} {'-'.join(names)} is not closer to the "
                f"library's ideal: |Z| {abs(row['z_before']):.2f} to "
                f"{abs(row['z_after']):.2f}")
    if pushed:
        for_the_judge.append(
            f"{len(pushed)} restraint(s) of the zone inside COLLATERAL_Z "
            f"on the input are past it on the result: "
            + "; ".join(pushed[:4]) + (" ..." if len(pushed) > 4 else ""))
    if link_pushed:
        for_the_judge.append(
            f"{len(link_pushed)} peptide-link restraint(s) inside "
            f"COLLATERAL_Z on the input are past it on the result: "
            + "; ".join(link_pushed[:4])
            + (" ..." if len(link_pushed) > 4 else ""))
    if not_measured or link_not_measured:
        both = not_measured + link_not_measured
        for_the_judge.append(
            f"{len(both)} restraint(s) of the zone could not be compared "
            f"against COLLATERAL_Z: " + "; ".join(both[:4])
            + (" ..." if len(both) > 4 else ""))
    shared = {
        "correction_route": "zone_real_space_refinement",
        "refinement": refinement,
        "residues_refined": [_label(chain.name, r) for r in zone],
        "atoms_moved": [f"{_label(chain.name, r)} {a.name}"
                        for r, a, _ in moved],
        "moved_atom_keys": [list(_atom_key(chain.name, r, a))
                            for r, a, _ in moved],
        "largest_shift_A": round(big[0], 3),
        "largest_shift_at": big[1],
        "density_condition": ZONE_DENSITY_NOT_A_CONDITION,
        "density": density_record,
        "density_fell_sigma": density_record["largest_fall_sigma"],
        "density_fell_at_atom": density_record["largest_fall_at"],
        "peptide_planes": plane_rows,
        "collateral": {
            "restraints_of_the_zone_pushed_past_collateral_z": pushed,
            "peptide_link_restraints": link_rows,
            "peptide_link_restraints_pushed_past_collateral_z": link_pushed,
            "peptide_link_restraints_not_measured": link_not_measured,
            "restraints_of_the_zone_not_measured": not_measured,
            "declared_links_of_the_zone": [
                {"link": k, "distance_before_A": declared_before.get(k),
                 "distance_after_A": declared_after.get(k)}
                for k in declared_before],
        },
        "contacts_worsened": worsened,
        "recorded_not_deciding": recorded,
        "for_the_cycle_judge": for_the_judge,
        "judged_by_the_cycle": bool(judged),
        "what_decides": (ZONE_RECORDED_NOT_DECIDING if judged
                         else ZONE_DECIDES_WITHOUT_A_JUDGE),
    }
    if not judged:
        # No judge runs on this call, so the operation's own conditions
        # decide, and a zone that fails one is restored and declined with
        # every condition it failed.
        failed = []
        if short:
            failed.append("the zone refinement did not correct the "
                          "target: " + "; ".join(short))
        if pushed or link_pushed:
            both = pushed + link_pushed
            failed.append("the zone refinement would push restraints "
                          "that were inside COLLATERAL_Z past it: "
                          + "; ".join(both[:4])
                          + (f" (and {len(both) - 4} more)"
                             if len(both) > 4 else ""))
        if worsened:
            failed.append("the zone refinement would create a clash: "
                          + "; ".join(worsened[:3])
                          + (f" (and {len(worsened) - 3} more)"
                             if len(worsened) > 3 else "")
                          + f", past the {CLASH} A at which a contact is "
                            f"a clash")
        why = ". ".join(failed)
        if why:
            restore()
            for i, row in per_target:
                results[i] = {"declined": why, **row, **shared,
                              "atoms_moved": [], "moved_atom_keys": []}
            return results
    for i, row in per_target:
        results[i] = {"applied": True, **row, **shared}
    return results


def zone_report_lines(rec: dict) -> list:
    """The lines both transports print about the zone refinement of one
    `apply` record: each zone correction with its target and what it
    recorded, each operation that did not run with the reason, and that
    no cycle judge ran on the written file, so the operation's own
    conditions decided (`ZONE_DECIDES_WITHOUT_A_JUDGE`)."""
    out = []
    zone = [o for o in rec.get("operations_applied") or []
            if o.get("correction_route") == "zone_real_space_refinement"]
    if zone:
        out.append("\nCORRECTED BY ZONE REFINEMENT, applied under the "
                   "operation's own conditions:")
        for o in zone:
            unit = "length" if o.get("op") == "bond" else "angle"
            out.append(f"  {o.get('op'):9} {o.get('chain')}/{o.get('seqid')} "
                       f"{'-'.join(o.get('atoms') or [])}: "
                       f"{o.get(unit + '_before')} -> {o.get(unit + '_after')}, "
                       f"library Z {o.get('z_before')} -> {o.get('z_after')}"
                       + (f", report Z {o.get('z_after_against_report')}"
                          if o.get("z_after_against_report") is not None
                          else "")
                       + f"; refined {', '.join(o.get('residues_refined') or [])}")
            for w in o.get("recorded_not_deciding") or []:
                out.append(f"      recorded, not deciding: {w}")
            for w in o.get("for_the_cycle_judge") or []:
                out.append(f"      recorded: {w}")
        out.append("  No judge ran on this file. The operation applied each "
                   "zone refinement above only where its target reached "
                   "TARGET_Z, no satisfied restraint or peptide-link "
                   "restraint was pushed past COLLATERAL_Z and no contact, "
                   "symmetry mates included, crossed or deepened past the "
                   "clash bar. The clashscore and the rotamer outliers were "
                   "not measured; a driver cycle's judge measures them.")
    if rec.get("operations_not_run"):
        out.append("\nNOT RUN, so nothing was established about them:")
        for o in rec["operations_not_run"]:
            out.append(f"  {o.get('op'):9} {o.get('chain')}/{o.get('seqid')} "
                       f"{'-'.join(o.get('atoms') or [])}")
            out.append(f"      {o.get('could_not_run')}")
    return out


_DISPATCH = {"angle": op_angle, "bond": op_bond, "tau": op_tau,
             "plane": op_plane,
             "idealise": op_idealise, "flip": op_flip,
             "rotamer": op_rotamer}

# A component carrying at least this many angle outliers is proposed for
# idealisation as a whole rather than one rotation per angle. A phosphate with
# six bad O-P-O angles has no good single rotation: the geometry has
# collapsed and the dictionary conformer is the answer.
COLLAPSE_AT = 3


def targets_from_report(report: str, st) -> tuple[list, dict]:
    """Outliers in `propose`'s shape, taken from a validation report.

    The report's outlier list and the restraint library's are different
    lists, and the caller chooses between them. The restraint library
    supplies the value to move toward; the report supplies which deviations
    the archive considers too large. The library's standard deviations are
    tighter, so the same bond is an outlier against one reference and not
    the other, and a pass run against the library's list answers a
    different question from one run against the report's.

    A report row does not carry everything an operation needs. Each such
    case is counted rather than inferred:

    * **No alternate conformation.** A row names a chain, a residue and the
      atoms, and never which conformer. Where the model gives that residue
      more than one, the row is counted as ambiguous and no operation is
      proposed for it, because choosing a conformer would move atoms the
      report did not identify.
    * **A planarity row names a group, not atoms.** There is no mapping
      from the report's group names to atom lists, so such a row becomes a
      whole-component idealisation, which is a larger move than the row
      describes. It is counted separately, and the acceptance conditions
      still decide whether it is applied.
    * **A residue absent from the model.** A row naming a residue the
      model does not carry is counted and skipped, because nothing binds
      the report to the model beyond the two paths supplied.
    * **A residue of another type.** A row whose residue name differs from
      the model's at that position is counted and skipped.

    Returns (outliers, accounting). The accounting is the denominator: a
    count of converted rows alone would hide every row that was dropped.
    """
    from ..triage.run import flags_from_report

    flags, _reader = flags_from_report(report)
    present, alts = {}, {}
    for ch in st[0]:
        for r in ch:
            # Both sides are keyed as strings. A report row's residue
            # number is a string and gemmi's is an int, so a key on the raw
            # values would never match.
            key = (ch.name, str(r.seqid.num), (r.seqid.icode or "").strip())
            present[key] = r.name.strip().upper()
            # `altloc_of`, not `a.altloc or ""`. gemmi returns the NUL
            # character for an atom with no alternative conformation and
            # NUL is truthy in Python, so the plain form would mark every
            # atom as having one and every residue would be skipped here
            # as ambiguous. The package normalises this in one place.
            alts[key] = {al for al in (measure.altloc_of(a) for a in r) if al}

    out, acc = [], {
        "rows_read": 0, "converted": 0,
        "skipped_residue_not_in_model": 0,
        "skipped_residue_type_differs": 0,
        "skipped_alternate_conformation": 0,
        "planarity_as_whole_component": 0,
        "examples_not_in_model": [], "examples_alternate": [],
    }
    for f in flags:
        kind = f.get("kind")
        if kind not in ("bond", "angle", "planarity"):
            continue
        acc["rows_read"] += 1
        key = (f["chain"], str(f["resnum"]).strip(),
               (f.get("icode") or "").strip())
        if key not in present:
            acc["skipped_residue_not_in_model"] += 1
            if len(acc["examples_not_in_model"]) < 6:
                acc["examples_not_in_model"].append(
                    f"{f['chain']}/{f.get('resname', '?')}{f['resnum']}")
            continue
        # The row's residue type must be the model's. A row naming GLY at
        # a position this model holds as ALA describes a different model,
        # and a target built from it would name atoms the residue does not
        # have. A matching position is not evidence that the two files are
        # the same structure; a residue name that disagrees is evidence
        # that they are not.
        want_name = str(f.get("resname") or "").strip().upper()
        if want_name and present[key] != want_name:
            acc["skipped_residue_type_differs"] = (
                acc.get("skipped_residue_type_differs", 0) + 1)
            acc.setdefault("examples_type_differs", [])
            if len(acc["examples_type_differs"]) < 6:
                acc["examples_type_differs"].append(
                    f"{f['chain']}/{f['resnum']}: the report says "
                    f"{want_name}, the model has {present[key]}")
            continue
        if alts.get(key):
            acc["skipped_alternate_conformation"] += 1
            if len(acc["examples_alternate"]) < 6:
                acc["examples_alternate"].append(
                    f"{f['chain']}/{f.get('resname', '?')}{f['resnum']} "
                    f"has conformer(s) {sorted(alts[key])}")
            continue

        atoms = f.get("atoms")
        if isinstance(atoms, str):
            atoms = [a for a in atoms.split("-") if a]
        try:
            seqid = int(str(f["resnum"]).strip())
        except (TypeError, ValueError):
            acc["skipped_residue_not_in_model"] += 1
            if len(acc["examples_not_in_model"]) < 6:
                acc["examples_not_in_model"].append(
                    f"{f['chain']}/{f.get('resname', '?')}{f['resnum']} "
                    f"(residue number is not an integer)")
            continue
        row = {"chain": f["chain"], "seqid": seqid,
               "icode": (f.get("icode") or "").strip(), "altloc": "",
               "comp": (f.get("resname") or "").strip().upper(),
               "z": f.get("z"), "observed": f.get("observed"),
               # The report's own target and sigma, under names that keep
               # them apart from the library's. The two differ: the archive
               # uses conformation-dependent means and the library one value
               # per angle type, so an operation that reaches the library's
               # ideal exactly is not at Z 0 against the report, and whether
               # its flag clears is computed from these two numbers.
               "report_mean": f.get("ideal"),
               "report_stdev": f.get("report_stdev"),
               # Carried from the report rather than inferred downstream:
               # the archive names the LINK record restraining an angle that
               # crosses one, and an operation that writes a one-residue
               # restraint for such an angle restrains a different angle.
               "link": f.get("link"),
               "spans_a_peptide_bond": library.spans_a_peptide_bond(
                   atoms, f.get("link")),
               "from_report": True}
        if kind == "planarity":
            acc["planarity_as_whole_component"] += 1
            row.update({"kind": "plane", "atoms": None,
                        "label": f.get("group") or "",
                        # "Peptide" or "Sidechain" in the report, which
                        # decides whether the plane is corrected here.
                        "plane_type": (str(f.get("group")
                                           or f.get("plane_type") or "")
                                       .strip().lower() or None)})
        else:
            row.update({"kind": kind, "atoms": atoms,
                        "label": "-".join(atoms or [])})
        out.append(row)
        acc["converted"] += 1

    acc["what_this_establishes"] = (
        "which deviations the REPORT considers too large, converted to "
        "targets. It does not establish that the library agrees any of them "
        "is an outlier, and it carries no alternate conformation, so a "
        "residue modelled in more than one is skipped rather than guessed "
        "at.")
    return out, acc


def _against_report(op: dict, observed_after: float) -> dict:
    """What the report will make of this value, where the report said so.

    The operation moves toward the restraint library's ideal and scores Z
    against the library's sigma. The archive scores the same measurement
    against its own conformation-dependent mean and its own sigma, and the
    two references differ: an angle landed exactly on the library's ideal
    is not at Z 0 in the next report. Whether the flag clears is computed
    from the report's two figures and recorded.

    Empty where the row did not come from a report, or came from one
    stating no sigma, because nothing can be computed then. An absent key
    is not a cleared flag.
    """
    mean, sd = op.get("report_mean"), op.get("report_stdev")
    if mean is None or not sd:
        return {}
    z = (observed_after - float(mean)) / float(sd)
    return {
        "z_after_against_report": round(z, 2),
        "report_mean": mean,
        "report_stdev": sd,
        "clears_the_report_threshold": bool(abs(z) < REPORT_OUTLIER_Z),
        "what_this_is": (
            f"the Z the archive's own reference gives this value after the "
            f"move, against its stated mean {mean} and sigma {sd}. The "
            f"operation moved toward the restraint library's ideal, which "
            f"is a different reference, so this is the figure that bears on "
            f"the next report and the library's Z is not. It is not a "
            f"prediction of that report: a re-refinement moves the atom "
            f"again."),
    }


def _report_reference(o: dict) -> dict:
    """The report's own expected value and sigma, carried onto the operation.

    Present only for a row that came from a report, which is the only
    source that states them. They are not the library's figures and carry
    their own names.
    """
    out = {}
    if o.get("report_mean") is not None:
        out["report_mean"] = o["report_mean"]
    if o.get("report_stdev") is not None:
        out["report_stdev"] = o["report_stdev"]
    # The observed value is carried for the link route. A row naming three
    # atoms across a peptide bond is satisfied by two framings: this
    # residue's CA and C with the next residue's N, and the previous
    # residue's CA and C with this residue's N. The link route separates
    # them on the value the report states, and declines to choose when it
    # has none.
    if o.get("observed") is not None:
        out["observed"] = o["observed"]
    return out


def _why(o: dict, noun: str, unit: str) -> str:
    """The sentence a proposal carries, naming whose expected value it quotes.

    A row from a report states the archive's own mean; a row this package
    measured states the library's. The sentence names which of the two it
    quotes, and says so where the source of the row states neither.
    """
    z = o.get("z")
    mean, sd = o.get("report_mean"), o.get("report_stdev")
    if mean is not None:
        sigma = f" sigma {sd}" if sd is not None else ""
        return (f"{noun} {o.get('observed')}{unit} against the report's "
                f"expected {mean}{sigma}, Z {z}")
    if o.get("ideal") is not None:
        return (f"{noun} {o.get('observed')}{unit} against the library's "
                f"ideal {o.get('ideal')}, Z {z}")
    return (f"{noun} {o.get('observed')}{unit} at Z {z}, with no expected "
            f"value stated by the source of this row")


def propose(outliers: list, *, st=None,
            zone_refinement: bool = False) -> list:
    """Operations for an outlier list, which may come from a report.

    The outlier list is the input and is not decided here. Supplied with a
    validation report's own list, these are proposals to clear what the
    archive flagged. Supplied with this package's measurement, they are
    proposals against the restraint library, whose standard deviations are
    tighter, and the two lists differ: see measure.measure()'s
    `counts_are_not_a_report`.

    A residue with `COLLAPSE_AT` or more angle and planarity rows is
    proposed for idealisation as a whole, which is a rigid operation.
    With `zone_refinement=True` and the structure `st` (entities set up),
    a residue `standard_polymer_residue` classifies as standard keeps its
    rows instead: its bond and angle rows are corrected by one zone
    refinement in `apply`, which needs the map that `zone_refinement`
    declares will be given. Without both, the collapse applies as before,
    and a run declared `geometry_only` keeps it.
    """
    chains = ({ch.name: ch for ch in st[0]} if st is not None else {})

    def _standard_at(chain, seqid, icode):
        ch = chains.get(str(chain))
        if ch is None:
            return False
        res = next((r for r in ch if r.seqid.num == seqid
                    and (r.seqid.icode or "").strip()
                    == (icode or "").strip()), None)
        return res is not None and standard_polymer_residue(ch, res)

    by_residue: dict = {}
    for o in outliers:
        key = (o.get("chain", ""), o.get("seqid"), o.get("icode", "") or "",
               o.get("altloc", "") or "")
        by_residue.setdefault(key, []).append(o)

    ops = []
    for (chain, seqid, icode, altloc), group in sorted(
            by_residue.items(), key=lambda kv: (str(kv[0][0]),
                                                kv[0][1] or 0)):
        base = {"chain": chain, "seqid": seqid, "icode": icode,
                "altloc": altloc}
        angles = [o for o in group if o.get("kind") == "angle"]
        planes = [o for o in group if o.get("kind") == "plane"]
        bonds = [o for o in group if o.get("kind") == "bond"]
        comp = (group[0].get("comp") or "").strip().upper()

        zone_route = bool(zone_refinement and st is not None
                          and _standard_at(chain, seqid, icode))
        if len(angles) + len(planes) >= COLLAPSE_AT and not zone_route:
            ops.append({**base, "op": "idealise", "atoms": None,
                        "because": f"{len(angles)} angle and {len(planes)} "
                                   f"planarity outlier(s) in one {comp}: the "
                                   f"group's internal geometry has collapsed "
                                   f"and no single rotation corrects it"})
            continue
        for o in planes:
            # A protein residue's side-chain plane is corrected by
            # projection. The peptide plane spans two residues, so
            # flattening it would move the main chain, and it is left for
            # a person. Any other component keeps the conformer route.
            _name = (o.get("resname") or o.get("comp") or comp
                     or "").strip().upper()
            _info = gemmi.find_tabulated_residue(_name) if _name else None
            _protein = bool(_info and _info.is_amino_acid())
            if _protein:
                if (o.get("plane_type") or "").strip().lower() == "peptide":
                    continue
                ops.append({**base, "op": "plane",
                            "because": (f"planarity outlier on a protein "
                                        f"side chain, RMS "
                                        f"{o.get('plane_rmsd')} A in the "
                                        f"report")})
                continue
            ops.append({**base, "op": "idealise", "atoms": o.get("atoms"),
                        "because": f"planarity {o.get('label') or ''} at RMS "
                                   f"{o.get('observed')} A, Z {o.get('z')}"})
        for o in angles:
            kind = ("tau" if [str(x) for x in o.get("atoms", [])]
                    == ["N", "CA", "C"] else "angle")
            ops.append({**base, "op": kind, "atoms": o.get("atoms"),
                        "because": _why(o, "angle", ""),
                        **_report_reference(o)})
        for o in bonds:
            ops.append({**base, "op": "bond", "atoms": o.get("atoms"),
                        "because": _why(o, "bond", " A"),
                        **_report_reference(o)})
    return ops


def _write_positions_into_document(block, st, moved_keys: set) -> int:
    """Write the moved atoms' coordinates back into the original _atom_site.

    The edit is applied as row edits inside the document that was read, as
    the ligand edit layer does: writing a model out through a parser drops
    mmCIF categories, and a deposition depends on the header they hold.
    Every moved atom must match exactly one row, and a count that is not
    one raises rather than writing to the wrong row.
    """
    from ..ligand.edit import AtomSiteEditor
    ed = AtomSiteEditor(block)
    want = {}
    for (model, chain, seqid, icode, comp, name, altloc), atom in moved_keys:
        want[(str(model), str(chain), str(seqid), icode, comp, name,
              altloc)] = atom
    written = 0
    matched: dict = {}
    moves: list = []
    for r in range(ed.n_rows()):
        key = (
            ed.value(r, "pdbx_PDB_model_num") or "1",
            (ed.value(r, "auth_asym_id")
             or ed.value(r, "label_asym_id") or ""),
            (ed.value(r, "auth_seq_id")
             or ed.value(r, "label_seq_id") or ""),
            ed.value(r, "pdbx_PDB_ins_code") or "",
            (ed.value(r, "label_comp_id")
             or ed.value(r, "auth_comp_id") or ""),
            (ed.value(r, "label_atom_id")
             or ed.value(r, "auth_atom_id") or ""),
            measure.altloc_of(type("A", (), {"altloc": ed.value(
                r, "label_alt_id") or ""})()),
        )
        atom = want.get(key)
        if atom is None:
            continue
        matched[key] = matched.get(key, 0) + 1
        try:
            _old = tuple(float(ed.value(r, t)) for t in
                         ("Cartn_x", "Cartn_y", "Cartn_z"))
            moves.append((ed.value(r, "id"), key[1], int(key[2]), _old,
                          (atom.pos.x, atom.pos.y, atom.pos.z)))
        except (TypeError, ValueError):
            pass
        for tag, v in (("Cartn_x", atom.pos.x), ("Cartn_y", atom.pos.y),
                       ("Cartn_z", atom.pos.z)):
            if not ed.set_value(r, tag, f"{v:.3f}"):
                raise GeometryError(
                    f"this file has no _atom_site.{tag} column, so a "
                    f"coordinate cannot be written. Nothing was written.")
        written += 1
    unmatched = [k for k in want if k not in matched]
    if unmatched:
        raise GeometryError(
            f"{len(unmatched)} moved atom(s) matched no _atom_site row, so "
            f"the model in memory and the document disagree about what is in "
            f"the file. Nothing was written. First: {unmatched[0]}")
    twice = [k for k, n in matched.items() if n > 1]
    if twice:
        raise GeometryError(
            f"{len(twice)} moved atom(s) matched more than one _atom_site "
            f"row, so writing would change a row that was not measured. "
            f"Nothing was written. First: {twice[0]}")
    _tls_records_follow(block, moves)
    return written


def _tls_records_follow(block, moves: list) -> int:
    """Recompute the anisotropic records of moved atoms where the record
    is the TLS contribution plus an isotropic residual: the contribution
    depends on the position, so a moved atom's record is otherwise stale
    and a later TLS restart no longer rebuilds the file. Returns how many
    records were rewritten."""
    an = block.find_mmcif_category("_atom_site_anisotrop.")
    if not moves or not len(an) or \
            not len(block.find_mmcif_category("_pdbx_refine_tls.")):
        return 0
    import math
    from ..refine import tls_restart as _tr
    try:
        groups = _tr.groups_of_block(block)
    except Exception:                                         # noqa: BLE001
        return 0
    tags = [t.split(".", 1)[1] for t in an.tags]
    if "id" not in tags:
        return 0
    cols = {k: tags.index(k) for k in
            ("U[1][1]", "U[2][2]", "U[3][3]", "U[1][2]", "U[1][3]",
             "U[2][3]") if k in tags}
    if len(cols) != 6:
        return 0
    by_id = {gemmi.cif.as_string(row[tags.index("id")]): row for row in an}
    biso = block.find("_atom_site.", ["id", "B_iso_or_equiv"])
    b_rows = {gemmi.cif.as_string(r[0]): r for r in biso}
    n = 0
    for atom_id, chain, seqnum, old, new in moves:
        row = by_id.get(str(atom_id))
        if row is None:
            continue
        v = {k: float(row[i]) for k, i in cols.items()}
        u = [[v["U[1][1]"], v["U[1][2]"], v["U[1][3]"]],
             [v["U[1][2]"], v["U[2][2]"], v["U[2][3]"]],
             [v["U[1][3]"], v["U[2][3]"], v["U[3][3]"]]]
        got = _tr.follow_move(groups, str(chain), int(seqnum), u, old, new)
        if got is None:
            continue
        for k, (a, b) in (("U[1][1]", (0, 0)), ("U[2][2]", (1, 1)),
                          ("U[3][3]", (2, 2)), ("U[1][2]", (0, 1)),
                          ("U[1][3]", (0, 2)), ("U[2][3]", (1, 2))):
            row[cols[k]] = f"{got[a][b]:.4f}"
        brow = b_rows.get(str(atom_id))
        if brow is not None:
            brow[1] = f"{8 * math.pi ** 2 * (got[0][0] + got[1][1] + got[2][2]) / 3:.2f}"
        n += 1
    return n


def apply(model: str, operations: list, out_dir: str, out_name: str = "",
          guard: ReadOnlyGuard | None = None, *, sf: str = "",
          geometry_only: bool = False, judged: bool = False) -> dict:
    """Apply geometry operations to a copy of `model`, written into `out_dir`.

    Each operation is accepted or declined on its own evidence, and the
    declines are in the record with the measurement that declined them. The
    model written contains the accepted operations and nothing else.

    Moving coordinates requires density evidence. `sf` is the reflection
    file the map is computed from. Every accepted operation is measured
    against that map at its new coordinates, and only the `supported` and
    `supported_no_worse` outcomes permit an automatic move; see
    `depverdict.geometry.evidence` for the vocabulary and the thresholds.
    The evidence is bound to this model by cell and space group, and the
    digests of both files are recorded.

    The exception is a bond or angle at a standard amino acid inside a
    polymer, which is corrected by `op_zone`: the zone around it is
    refined against the same map, with the target, the collateral
    restraints, the contacts and the density at every moved atom
    recorded. What decides depends on `judged`. With `judged=False`, the
    default and what both transports pass, no judge follows the call, so
    the operation refuses a zone whose target does not reach `TARGET_Z`
    (or the report's `REPORT_OUTLIER_Z`), which pushes a restraint or a
    peptide-link restraint past `COLLATERAL_Z`, or which worsens a
    contact past the clash bar, symmetry mates included
    (`ZONE_DECIDES_WITHOUT_A_JUDGE`), and the final pass refuses any
    restraint pushed past `COLLATERAL_Z`, inside a zone or not. With
    `judged=True`, which the driver passes because its cycle judge
    follows, the zone result is applied wherever the engine ran, the
    final pass records the restraints a refined zone pushed without
    refusing on them, and the judge decides
    (`ZONE_RECORDED_NOT_DECIDING`). Where that refinement cannot run the
    operation is listed in `operations_not_run` with the reason, and
    where nothing was applied `ZoneRefinementFailed` is raised.

    `geometry_only=True` runs without a map and has to be declared. The
    operations are then measured against the restraint library alone, the
    record says so in `density_assessed`, and the output is not a
    statement that the data supports the result. With neither `sf` nor
    `geometry_only`, a request to move atoms is refused.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    if sf and geometry_only:
        raise evidence.EvidenceError(
            "sf and geometry_only were both given. One asks for the "
            "operations to be measured against the data and the other "
            "declares that they will not be. Nothing was written.")
    if not sf and not geometry_only and operations:
        raise evidence.EvidenceMissing(
            "a coordinate edit was requested with no density evidence. "
            "Pass sf= with the reflection file so each operation can be "
            "measured against the map at its new coordinates, or pass "
            "geometry_only=True to declare a run that is measured against "
            "the restraint library alone. Nothing was written.")
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not str(mp).lower().endswith((".cif", ".mmcif")):
        raise GeometryError(
            f"{mp} is not mmCIF. Geometry edits are applied as row edits to "
            f"_atom_site so that nothing else in the file can change, and "
            f"writing a model out through a parser loses the header, which "
            f"for a deposition is the part that matters. Convert first: "
            f"gemmi convert in.pdb out.cif, check the result, then edit that.")

    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    doc = gemmi.cif.read(str(mp))
    block = doc.sole_block()
    cats_before = set(block.get_mmcif_category_names())

    before_measure = measure.measure(st)
    lib = library.restraints({r.name.strip().upper()
                              for ch in st[0] for r in ch})

    # The density evidence is built once and bound to this model. A map
    # that cannot be put on a sigma scale, or that is of another crystal,
    # refuses the run: proceeding would be an undeclared geometry-only run.
    density = None
    if sf:
        sfp = guard.register(sf)
        try:
            maps = D.Maps(str(sfp))
            # `DensityEvidence` compares the frame itself. The explicit
            # call makes that comparison visible in this function, to a
            # reader and to the source-level test of map frames, at the
            # cost of comparing one cell and one space group twice.
            maps.assert_matches_model(st)
            density = evidence.DensityEvidence(maps, st, str(mp), str(sfp))
        except (ValueError, OSError) as exc:
            raise evidence.EvidenceError(
                f"the reflection file {sfp} could not be used as evidence "
                f"for this model: {exc} Nothing was written. Pass a map of "
                f"this crystal, or declare geometry_only=True and accept "
                f"that the result is not measured against the data."
            ) from exc

    applied, declined, not_run = [], [], []
    moved_keys = set()
    chains = {ch.name: ch for ch in st[0]}
    # The zone refinement's engine, located once on first use, and the
    # operations at a residue already handed to it.
    engine: dict = {}
    zone_handled: set = set()
    rigid_at_standard = 0
    # The residues of every zone refinement that was applied, which the
    # final pass reports rather than refuses on.
    zone_residues_applied: set = set()

    def _residue_key(o):
        return (str(o.get("chain", "")), o.get("seqid"),
                (o.get("icode") or "").strip(), o.get("altloc", "") or "")

    def _harvest(ch, residues, snaps):
        """Every atom of these residues that moved, for the write."""
        for r_, snap_ in zip(residues, snaps):
            for _k, a in enumerate(r_):
                if a.pos.dist(snap_[_k]) > 1e-9:
                    moved_keys.add((
                        (str(getattr(st[0], "num", 1) or 1), ch.name,
                         r_.seqid.num, (r_.seqid.icode or "").strip(),
                         r_.name.strip().upper(), a.name,
                         measure.altloc_of(a)), a))
    # One neighbour search for the whole run, over the structure as read.
    # Building it per operation would make the clash check quadratic in the
    # size of the model.
    _ns = symmetry.neighbor_search(st, 5.0)

    for i, op in enumerate(operations or []):
        if i in zone_handled:
            continue
        kind = (op.get("op") or "").strip()
        fn = _DISPATCH.get(kind)
        if fn is None:
            raise GeometryError(
                f"operation {i} is {kind!r}, which is not one of: "
                + ", ".join(OPERATIONS + ("bond",)))
        ch = chains.get(str(op.get("chain", "")))
        if ch is None:
            declined.append({**op, "declined":
                             f"no chain {op.get('chain')!r} in the model"})
            continue
        want_icode = (op.get("icode") or "").strip()
        res = next((r for r in ch
                    if r.seqid.num == op.get("seqid")
                    and (r.seqid.icode or "").strip() == want_icode), None)
        if res is None:
            declined.append({**op, "declined":
                             f"no residue {op.get('seqid')}{want_icode} in "
                             f"chain {op.get('chain')}"})
            continue
        comp = lib.get(res.name.strip().upper())
        if comp is None:
            declined.append({**op, "declined":
                             f"the restraint library defines no {res.name}, "
                             f"so there is no ideal value to move toward and "
                             f"no standard deviation to judge the result"})
            continue
        if kind in ZONE_KINDS and standard_polymer_residue(ch, res):
            if density is None:
                rigid_at_standard += 1
            else:
                # Every bond and angle operation at this residue is judged
                # on one refinement of its zone.
                group = [(j, o) for j, o in enumerate(operations)
                         if j >= i and j not in zone_handled
                         and (o.get("op") or "").strip() in ZONE_KINDS
                         and _residue_key(o) == _residue_key(op)]
                zone_handled.update(j for j, _ in group)
                public = [{k: v for k, v in o.items()
                           if not k.startswith("_")} for _, o in group]
                if "exe" not in engine:
                    try:
                        engine["exe"] = coot_rsr.find_mini_rsr()
                    except coot_rsr.MiniRsrUnavailable as exc:
                        engine["exe"], engine["why"] = None, str(exc)
                if engine["exe"] is None:
                    not_run += [{**p, "could_not_run": engine["why"],
                                 "scope": refusal.ENVIRONMENT}
                                for p in public]
                    continue
                zone = zone_of(ch, res)
                snaps = [[gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                          for a in r_] for r_ in zone]
                results = op_zone(
                    st, ch, res, lib, [{**o, "_ns": _ns} for _, o in group],
                    density=density, maps_path=str(sfp),
                    exe=engine["exe"], work=out / ZONE_WORK_DIR,
                    tag=f"{ch.name}_{res.seqid.num}{want_icode}_{i}",
                    judged=judged)
                for p, r in zip(public, results):
                    if "could_not_run" in r:
                        not_run.append({**p, **r})
                    elif "applied" in r:
                        applied.append({**p, **r})
                        if r.get("correction_route") == \
                                "zone_real_space_refinement":
                            zone_residues_applied.update(
                                (ch.name, z.seqid.num,
                                 (z.seqid.icode or "").strip())
                                for z in zone)
                    else:
                        declined.append({**p, **r})
                _harvest(ch, zone, snaps)
                continue
        # Keyed by position in the residue, not by id(). gemmi hands out a
        # new Python wrapper for the same atom on every iteration, so an
        # id() does not identify an atom from one pass to the next.
        # Iteration order is stable.
        snapshot = [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in res]
        if kind == "tau":
            idx = list(ch).index(res)
            nxt = list(ch)[idx + 1] if idx + 1 < len(ch) else None
            r = fn(st, res, comp.rt,
                   {**op, "_ns": _ns, "_density": density}, next_res=nxt)
        elif kind == "angle":
            # As for tau, the residue is located among its neighbours: an
            # angle whose three atoms span the peptide bond is defined by
            # the library's LINK table and not by either residue's own.
            # The neighbours are read only on the path where the
            # per-monomer lookup found nothing.
            r = fn(st, res, comp.rt,
                   {**op, "_ns": _ns, "_density": density},
                   chain=ch, index=list(ch).index(res))
        else:
            r = fn(st, res, comp.rt,
                   {**op, "_ns": _ns, "_density": density})
        if "applied" not in r:
            declined.append({**{k: v for k, v in op.items()
                                if not k.startswith("_")}, **r})
            continue
        _harvest(ch, [res], [snapshot])
        applied.append({**{k: v for k, v in op.items()
                           if not k.startswith("_")}, **r})

    # What the zone refinement was given and with what, on every record,
    # so a run that did not use it says why.
    zone_summary = {
        "half_width": ZONE_HALF_WIDTH, "weight": ZONE_WEIGHT,
        "weight_factor_of_default": ZONE_WEIGHT_FACTOR,
        "operations_routed_to_it": len(zone_handled),
        "engine": engine.get("exe"),
        "engine_unavailable_because": engine.get("why"),
        "density": ZONE_DENSITY_NOT_A_CONDITION,
        "judged_by_the_cycle": bool(judged),
        "what_decides": (ZONE_RECORDED_NOT_DECIDING if judged
                         else ZONE_DECIDES_WITHOUT_A_JUDGE),
        "not_used_because": (
            None if not rigid_at_standard else
            f"this run was declared geometry_only, so there is no map to "
            f"refine against, and {rigid_at_standard} bond or angle "
            f"operation(s) at a standard amino acid took the rigid "
            f"operation, measured against the restraint library alone"),
    }

    if not applied:
        # All-declined is a terminal result and its reasons are kept. The
        # record carries every decline, so a caller can tell this state
        # from an error raised in this layer and can count the declined
        # proposals.
        record = {
            "model": str(model), "output": None,
            "operations_applied": [],
            "operations_declined": declined,
            "operations_not_run": not_run,
            "atoms_moved": 0,
            "state": ("zone_refinement_did_not_run" if not_run
                      else "all_proposals_declined" if declined
                      else "nothing_proposed"),
            "what_this_is": (
                f"{len(not_run)} operation(s) needed the zone refinement "
                f"and it did not run, so nothing was established about "
                f"them and no rigid operation stood in for it. No model "
                f"was written." if not_run else
                "every operation was declined by an acceptance condition, "
                "which is the conditions working rather than a failure. No "
                "model was written because none was needed."),
            "zone_refinement": zone_summary,
            # Stated on every record this function produces, including the
            # one that travels on an exception, so a consumer deciding
            # whether a result was measured against the data reads the
            # same field in either shape.
            "density_assessed": density is not None,
            "density_evidence": (density.provenance() if density is not None
                                 else None),
            "density_not_assessed_because": (
                None if density is not None else
                "this run was declared geometry_only, so no operation was "
                "measured against the experimental data"),
        }
        # The record is written to disk before the raise, as well as
        # carried on the exception. The declines are the result here, and
        # an orchestrator deciding what to do next reads them from the
        # artefact, which also separates "every operation was refused"
        # from a run that did not complete.
        record["record_written_although_no_model_was"] = True
        try:
            rec_path = safe_destination(out, "geometry_edits.json", guard)
            rec_path.write_text(json.dumps(record, indent=2))
            record["record"] = str(rec_path)
        except Exception as exc:
            # A failure to write the record does not replace the result.
            # The reasons the operations declined are reported either way,
            # and the write failure is named in the record.
            record["record"] = None
            record["record_not_written_because"] = f"{type(exc).__name__}: {exc}"

        if not_run:
            # Not `AllDeclined`: nothing about these operations was
            # measured and refused, so the record must not read as the
            # acceptance conditions working.
            _scope = refusal.widest(d.get("scope") for d in not_run)
            record["scope"] = _scope
            raise ZoneRefinementFailed(
                f"no operation was applied, so no model was written. "
                f"{len(not_run)} standard bond or angle correction(s) "
                f"need the zone refinement and it did not run: "
                + "; ".join(str(d.get("could_not_run"))[:200]
                            for d in not_run[:3])
                + ". No rigid operation was substituted.", record,
                scope=_scope)
        if not declined:
            # An empty operation list is neither "every proposal declined"
            # nor a completed run, so it raises its own type, carrying the
            # same record. `AllDeclined` would report declines that do not
            # exist, and returning the record would let a caller that
            # reads only the return value take an empty request for a
            # completed one.
            raise NothingProposed(
                "the operation list was empty, so nothing was attempted "
                "and no model was written. This is not a statement that "
                "the model needs no correction: nothing was examined.",
                record)
        raise AllDeclined(
            f"no operation was applied, so no model was written. "
            f"{len(declined)} were declined: "
            + "; ".join(str(d.get("declined"))[:120] for d in declined[:3]),
            record)

    written = _write_positions_into_document(block, st, moved_keys)
    cats_after = set(block.get_mmcif_category_names())
    lost = sorted(cats_before - cats_after)
    if lost:
        raise GeometryError(
            f"the edit would have dropped these mmCIF categories: "
            f"{', '.join(lost)}. Nothing was written. This is a bug in "
            f"depverdict, not in your file.")

    name = out_name or (mp.stem + "_geometry_fixed.cif")
    try:
        dest = safe_destination(out, name, guard)
    except UnsafeDestination as exc:
        raise GeometryError(str(exc)) from exc

    # The candidate is staged, not published. The final pass below can
    # refuse the finished file, so it is written beside the destination
    # under a name that cannot be mistaken for a result, measured there,
    # and renamed into place only once the pass is clean. Until then no
    # file exists at the destination. On a refusal the staged file is
    # removed and the reason is raised with a machine-readable record.
    #
    # The staged name keeps the extension, because the staged file is read
    # back to be measured and gemmi does not read a file whose name has a
    # suffix after `.cif`. A leading dot marks it as not a result and
    # keeps it out of a glob for the output.
    staged = safe_destination(out, ".candidate." + name, guard)
    staged.write_text(doc.as_string())

    after_st = gemmi.read_structure(str(staged))
    after_st.setup_entities()
    after_measure = measure.measure(after_st)

    # A full pass over the finished file, which the per-operation checks do
    # not replace, for two reasons.
    #
    # Operations are not independent. Three bond corrections on one residue
    # each move a fragment the previous one had settled, so each is checked
    # against the state at its own moment and none against the state the
    # file ends in.
    #
    # The per-operation condition that a rigid transform preserves internal
    # distances to 1e-6 A holds in memory. Coordinates are serialised to
    # three decimals, so the figure for the written file is about 1.5e-3 A,
    # and the record states the two separately.
    #
    # The comparison is against the state before any operation ran, over
    # every restraint in the model rather than the touched residues, and
    # its result is recorded whether or not it finds anything, so that a
    # clean pass can be told from one that did not run.
    def _by_key(m):
        return {(r["chain"], r["seqid"], r["icode"], r["altloc"], r["kind"],
                 tuple(r["atoms"])): r for r in m["all_restraints"]}

    b_all, a_all = _by_key(before_measure), _by_key(after_measure)
    common = b_all.keys() & a_all.keys()
    degraded_all = [
        {"chain": k[0], "seqid": k[1], "icode": k[2], "altloc": k[3],
         "kind": k[4], "atoms": list(k[5]),
         "z_before": b_all[k]["z"], "z_after": a_all[k]["z"]}
        for k in common
        if abs(b_all[k]["z"]) <= COLLATERAL_Z
        and abs(a_all[k]["z"]) > COLLATERAL_Z]
    # On a call the cycle's judge follows (`judged=True`), a restraint a
    # zone refinement pushed is recorded on that operation and here, and
    # is the judge's to weigh, so it does not refuse the write. Every
    # other one does, and on a call no judge follows every one does.
    in_zone = [d for d in degraded_all
               if judged
               and (str(d["chain"]), d["seqid"],
                    str(d["icode"] or "").strip()) in zone_residues_applied]
    degraded = [d for d in degraded_all if d not in in_zone]
    lost = sorted(b_all.keys() - a_all.keys())
    gained = sorted(a_all.keys() - b_all.keys())

    final_pass = {
        "restraints_compared": len(common),
        "evaluable_before_only": len(lost),
        "evaluable_after_only": len(gained),
        "satisfied_before_and_violated_after": len(degraded),
        "examples": degraded[:10],
        "inside_an_applied_zone_refinement_recorded_not_refusing":
            in_zone,
        "rigid_guarantee_in_memory_A": RIGID_EPS,
        "rigid_guarantee_in_the_written_file_A": 1.5e-3,
        "what_this_covers": (
            "every restraint the library defines for this model, measured on "
            "the file as written and compared against the file as read, so "
            "it covers interactions between operations and the loss of "
            "precision at serialisation. "
            + ("Each accepted operation was also measured against the "
               "experimental density at its new coordinates; this final "
               "pass is over restraints and does not re-sample the map."
               if density is not None else
               "It does NOT cover agreement with the density, which no "
               "operation in this GEOMETRY-ONLY run consulted.")),
    }
    if degraded:
        # Nothing is published. The staged candidate is removed, so there
        # is no file at the destination, and the record travels on the
        # exception.
        staged.unlink(missing_ok=True)
        exc = GeometryError(
            f"the finished file has {len(degraded)} restraint(s) that were "
            f"satisfied before the edit and are not after, which no "
            f"individual operation saw because each was checked against the "
            f"state at its own moment: "
            + "; ".join(f"{d['chain']}/{d['seqid']} {d['kind']} "
                        f"{'-'.join(d['atoms'])} Z {d['z_before']:+.2f} to "
                        f"{d['z_after']:+.2f}" for d in degraded[:4])
            + (f" (and {len(degraded) - 4} more)" if len(degraded) > 4
               else "")
            + f". NO MODEL WAS PUBLISHED: the candidate was staged, "
            f"measured, refused and removed, so {dest} does not exist. "
            f"Re-run with the offending operations removed.")
        exc.record = {"published": False, "destination": str(dest),
                      "degraded": degraded, "final_pass": final_pass}
        # A property of the sites edited: where every violated restraint
        # lies in a residue an applied operation edited, the refusal is
        # about those sites and says nothing about any other (SITE).
        _edited = {(str(o.get("chain")), str(o.get("seqid")),
                    str(o.get("icode") or "").strip()) for o in applied}
        _edited |= {(str(c), str(n), str(i or "").strip())
                    for c, n, i in zone_residues_applied}
        if _edited and all((str(d["chain"]), str(d["seqid"]),
                            str(d["icode"] or "").strip()) in _edited
                           for d in degraded):
            exc.scope = "SITE"
            exc.record["scope_because"] = (
                "every restraint the final pass found violated lies in a "
                "residue an applied operation edited")
        raise exc

    # The file on disk is what is measured, not the structure in memory.
    # Coordinates are written to three decimals, so a value held at full
    # precision in memory is not the value a reader will get, and the counts
    # that go in the record are the ones from the file.
    if after_st[0].count_atom_sites() != st[0].count_atom_sites():
        staged.unlink(missing_ok=True)
        raise GeometryError(
            f"the written file has {after_st[0].count_atom_sites()} atoms "
            f"against {st[0].count_atom_sites()} in the edited model. A "
            f"geometry operation moves atoms and never adds or removes one. "
            f"NO MODEL WAS PUBLISHED: the candidate was staged, measured, "
            f"refused and removed.")

    # Every final check has passed, so the candidate becomes the result.
    # The rename is the publication and the last step: before it there is
    # no file at the destination.
    staged.replace(dest)

    _n_zone = sum(1 for o in applied if o.get("correction_route")
                  == "zone_real_space_refinement")
    record = {
        "input": str(mp),
        "output": str(dest),
        # Whether the data was consulted, as a field rather than as a
        # sentence, so a consumer can refuse a geometry-only result
        # without parsing prose.
        "density_assessed": density is not None,
        "density_evidence": (density.provenance() if density is not None
                             else None),
        "density_not_assessed_because": (
            None if density is not None else
            "this run was declared geometry_only, so no operation was "
            "measured against the experimental data and nothing here is a "
            "statement that the data supports the result"),
        "restraint_library": before_measure["library"],
        "conformer_source": "wwPDB Chemical Component Dictionary, for the "
                            "idealise operation only",
        "operations_requested": operations,
        "operations_applied": applied,
        "operations_declined": declined,
        # Operations the zone refinement could not be run for. They are
        # counted as neither applied nor declined, because nothing was
        # established about them.
        "operations_not_run": not_run,
        "zone_refinement": zone_summary,
        "atom_rows_rewritten": written,
        "atoms_moved": len(moved_keys),
        "final_pass": final_pass,
        "outliers_before": before_measure["counts"],
        "outliers_after": after_measure["counts"],
        "restraints_evaluated": after_measure["restraints_evaluated"],
        # The category difference is recomputed from the two category sets.
        # `lost` is rebound above to the restraint keys that were evaluable
        # before the edit and not after, which are reported under their own
        # key below. A non-empty category difference raises before anything
        # is written, so this field is empty by construction here, as it is
        # for the other writers that report under this key.
        "mmcif_categories_lost": sorted(cats_before - cats_after),
        "restraints_evaluable_before_only": [list(k) for k in lost],
        "inputs_unchanged": guard.verify_unchanged(),
        "scope": (
            f"{len(applied)} operation(s) applied and {len(declined)} "
            f"declined"
            + (f", and {len(not_run)} not run because the zone refinement "
               f"they need could not run" if not_run else "")
            + ((f". {_n_zone} operation(s) were corrected by zone "
                f"refinement for a driver cycle whose judge decides whether "
                f"the result is kept, on the targets and collateral "
                f"restraints under each operation's `for_the_cycle_judge`, "
                f"the clashscore, the rotamer outliers and the contacts at "
                f"the moved atoms" if judged else
                f". {_n_zone} operation(s) were corrected by zone "
                f"refinement and applied without a judge, under the "
                f"operation's own conditions: each target reached TARGET_Z, "
                f"no satisfied restraint or peptide-link restraint was "
                f"pushed past COLLATERAL_Z and no contact, symmetry mates "
                f"included, crossed or deepened past the clash bar; the "
                f"clashscore and the rotamer outliers were not measured")
               if _n_zone else "")
            + f". A decline is this operation refusing to leave the "
            f"model worse, and the measurement that declined it is in this "
            f"record. A full pass over the finished file compared "
            f"{final_pass['restraints_compared']} restraint(s) against the "
            f"input and found "
            f"{final_pass['satisfied_before_and_violated_after']} that were "
            f"satisfied before and are not after. Counts before and after "
            f"are against the restraint "
            f"library named above and are NOT a validation report's counts. "
            f"Nothing here is evidence that the fit to the data improved: "
            f"that requires a re-refinement and a new report."),
    }
    rec_path = safe_destination(out, "geometry_edits.json", guard)
    rec_path.write_text(json.dumps(record, indent=2))
    record["inputs_unchanged"] = guard.verify_unchanged()
    rec_path.write_text(json.dumps(record, indent=2))
    record["record"] = str(rec_path)
    return record
