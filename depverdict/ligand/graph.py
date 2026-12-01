# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The heavy-atom skeleton, and what the experiment allows comparing with it.

Scope. A SMILES string fixes bond order, aromaticity, tautomer and
protonation. An X-ray experiment at ordinary resolution observes none of
those. It observes electron density, from which atomic positions and elements
are inferred. "Does the modelled ligand match this SMILES" is therefore
answered on:

  * the elements present and their counts;
  * the heavy-atom connectivity, inferred from interatomic distances;
  * the configuration at a stereocentre, where the geometry is good enough and
    the reference declares one.

Bond orders in the model are not inferred here. Where an order is needed it is
taken from the reference chemistry (the CCD entry or the user's SMILES), which
is a declaration, and the comparison records that it did so. A bond order
inferred from a refined bond length would restate the restraint dictionary,
so its agreement with a SMILES would not be evidence.

Matching is done two ways:

  by name   the deposition-relevant comparison. OneDep validates atom names
            against the CCD, so a correct compound with wrong names is still a
            wrong file. This is the default and it is cheap.

  by graph  an induced-subgraph isomorphism, used when the names are wrong or
            absent. It is slower, it can be ambiguous on symmetric molecules,
            and its product is a name mapping, which is what renaming to CCD
            nomenclature is derived from.

An ambiguous graph match is reported as ambiguous. Choosing one of several
mappings and renaming atoms from it would permute a ligand's names with no
indication that it had.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Covalent radii (Angstrom), Cordero et al. 2008 values for the elements that
# appear in ligands. Metals are absent: a metal-ligand contact is
# coordination, not a covalent bond, and including it merges a metal and
# everything around it into one connected component.
COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02, "AS": 1.19, "SE": 1.20,
    "BR": 1.20, "TE": 1.38, "I": 1.39,
}
# Two atoms are bonded when they are closer than the sum of covalent radii plus
# this.
#
# The value is measured. The conventional 0.45 A is calibrated on first-row
# elements and does not transfer to the second row: phosphorus has a covalent
# radius of 1.07 A, so 0.45 A admits a P-P distance of up to 2.59 A, and the
# CCD's own ideal conformer for ATP has PA...PB at 2.585 A. A triphosphate has
# no P-P bond. Two spurious bonds change those atoms' degrees, so at 0.45 A a
# correctly modelled ATP does not match its own CCD definition and the atom
# renaming that depends on that match is unavailable.
#
# bench/benchmark_bond_perception.py sweeps the tolerance against the CCD's own
# declared bond tables, metal coordination excluded because this rule does not
# attempt it (bench/bond_perception.json):
#
#   tolerance   CCD conformers exact    deposited instances exact   spurious
#   0.30        99.96% of 2,475         100.00% of 600              0
#   0.35        99.96% of 2,475         100.00% of 600              0
#   0.40        99.88%                  100.00%                     3
#   0.45        99.31%                  100.00%                    25
#   0.50        99.23%                   99.67%                    27
#
# 0.35 is taken: it is the widest value with no spurious bond in either arm, so
# it keeps as much tolerance for strained geometry as the measurement allows.
# The table above is the five rows of the sweep that apply no coordination
# cap. The other five are in bench/bond_perception.json and only help at 0.45
# and above, so the code applies no cap. The spurious bonds at 0.45 and above
# are polyphosphates (AP5, 5FA, NAD analogues), the same P-P case as ATP.
#
# The single residual miss at 0.35 is 3JI, whose declared O1L-N1 bond is
# 2.266 A in the CCD's own conformer. No N-O single bond is 2.27 A, so this is
# a property of the reference geometry and the tolerance is not widened for
# it.
#
# Both arms are idealised or refined geometry with restraints applied. A badly
# distorted ligand refined without restraints can still break perception, so
# a graph match is never the only evidence for an identity claim.
BOND_TOLERANCE = 0.35
MIN_BOND = 0.4          # below this the two atoms are the same atom twice

# Tolerance for calling an observed contact a covalent bond, as opposed to
# perceiving a ligand's own connectivity (BOND_TOLERANCE above, which is
# wider). Both the undeclared-link check and the test fixture that plants an
# undeclared link use `bonding_distance_max`, so the fixture asserts the same
# condition the check applies.
COVALENT_LINK_TOLERANCE = 0.25


def bonding_distance_max(element_a: str, element_b: str,
                         tolerance: float = COVALENT_LINK_TOLERANCE):
    """Longest distance at which these two elements count as bonded.

    None when either element has no covalent radius here, which is the case for
    metals: a metal-ligand contact is coordination, and calling it a covalent
    bond would report a LINK on every structure with a zinc in it.
    """
    ra = COVALENT_RADII.get((element_a or "").upper())
    rb = COVALENT_RADII.get((element_b or "").upper())
    if ra is None or rb is None:
        return None
    return ra + rb + tolerance


METALS = {
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR", "MN", "FE",
    "CO", "NI", "CU", "ZN", "GA", "RB", "SR", "Y", "ZR", "NB", "MO", "TC", "RU",
    "RH", "PD", "AG", "CD", "IN", "SN", "SB", "CS", "BA", "LA", "CE", "PR",
    "ND", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "HF",
    "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB", "BI", "U",
}


@dataclass
class Graph:
    """A heavy-atom skeleton. Names may be empty (a SMILES has none)."""
    names: list = field(default_factory=list)       # list[str], index-aligned
    elements: list = field(default_factory=list)    # list[str], upper case
    bonds: set = field(default_factory=set)         # set[frozenset[int, int]]
    coords: list = field(default_factory=list)      # list[(x, y, z)] or []
    source: str = ""
    # Metal-ligand contacts the CCD declares as bonds and this package does not
    # model. Recorded so a match that ignored them cannot be read as a
    # statement about the metal's coordination.
    coordination_bonds_dropped: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)

    def adjacency(self) -> list:
        adj = [set() for _ in range(self.n)]
        for b in self.bonds:
            i, j = tuple(b)
            adj[i].add(j)
            adj[j].add(i)
        return adj

    def degree(self) -> list:
        return [len(s) for s in self.adjacency()]

    def element_counts(self) -> dict:
        out: dict = {}
        for e in self.elements:
            out[e] = out.get(e, 0) + 1
        return out

    def index_of(self, name: str) -> int | None:
        try:
            return self.names.index(name)
        except ValueError:
            return None


def _radius(element: str) -> float | None:
    return COVALENT_RADII.get((element or "").upper())


def graph_from_positions(names: list, elements: list, coords: list,
                         source: str = "model") -> Graph:
    """Connectivity inferred from distances. Metals are left unbonded.

    Two atoms are bonded when their distance is above `MIN_BOND` and at most
    the sum of their covalent radii plus `BOND_TOLERANCE`. A bond missed here
    becomes a false "different compound", the more costly error. A spurious
    bond becomes a degree mismatch, which is visible.
    """
    g = Graph(names=list(names), elements=[(e or "").upper() for e in elements],
              coords=list(coords), source=source)
    n = g.n
    for i in range(n):
        ri = _radius(g.elements[i])
        if ri is None:
            continue                    # metal, or an element with no radius
        xi, yi, zi = g.coords[i]
        for j in range(i + 1, n):
            rj = _radius(g.elements[j])
            if rj is None:
                continue
            xj, yj, zj = g.coords[j]
            d2 = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
            cut = ri + rj + BOND_TOLERANCE
            if MIN_BOND ** 2 < d2 <= cut * cut:
                g.bonds.add(frozenset((i, j)))
    return g


def graph_from_residue(res, altloc: str = "") -> Graph:
    """Heavy-atom graph of one gemmi Residue.

    Alternative conformations are separated: two altlocs of the same ligand sit
    within a covalent radius of each other, and merging them produces a molecule
    with roughly twice the atoms and no meaningful connectivity.
    """
    names, els, xyz = [], [], []
    for a in res:
        if a.element.name.upper() == "H" or a.element.name == "D":
            continue
        al = (a.altloc or "").strip()
        if altloc and al and al != altloc:
            continue
        names.append(a.name)
        els.append(a.element.name.upper())
        xyz.append((a.pos.x, a.pos.y, a.pos.z))
    return graph_from_positions(names, els, xyz, source="model")


def graph_from_residue_like(inst) -> Graph:
    """Heavy-atom graph from an `inventory.Instance`.

    The inventory record is the canonical form the rest of the ligand layer
    passes around, so the checks do not each re-walk a gemmi structure and
    disagree about what counts as an atom.
    """
    heavy = inst.heavy
    return graph_from_positions([a.name for a in heavy],
                                [a.element for a in heavy],
                                [(a.x, a.y, a.z) for a in heavy],
                                source="model")


def graph_from_component(comp, use_ideal: bool = True) -> Graph:
    """Reference graph from a CCD component: bonds declared, not inferred.

    Coordination bonds are dropped, so that the reference obeys the same
    convention as the model. `graph_from_positions` does not perceive a
    metal-ligand contact, and `match` is an induced isomorphism, in which a
    bond present in the reference and absent from the model is a mismatch
    rather than a missing atom. With the coordination bonds kept, no
    metal-containing component (haem, chlorophyll, cobalamin, the iron-sulfur
    clusters) matches its own CCD definition, even from the CCD's own ideal
    conformer. bench/benchmark_bond_perception.py applies the same exclusion
    to its denominator.

    The metal is then an isolated vertex matched on element alone, so the
    comparison says nothing about its coordination. The bonds left out are
    listed in `coordination_bonds_dropped`.
    """
    heavy = [a for a in comp.atoms if a.element != "H"]
    names = [a.name for a in heavy]
    els = [a.element for a in heavy]
    idx = {nm: i for i, nm in enumerate(names)}
    g = Graph(names=names, elements=els, source=f"CCD:{comp.code}")
    dropped = []
    for b in comp.bonds:
        i, j = idx.get(b.a), idx.get(b.b)
        if i is None or j is None:
            continue
        if (els[i].upper() not in COVALENT_RADII
                or els[j].upper() not in COVALENT_RADII):
            dropped.append((b.a, b.b))
            continue
        g.bonds.add(frozenset((i, j)))
    g.coordination_bonds_dropped = dropped
    return g


def graph_from_smiles(smiles: str) -> Graph:
    """Heavy-atom graph from a SMILES. Needs RDKit.

    Raises when RDKit is absent or cannot parse the SMILES. No SMILES parser
    is implemented here: a second chemistry toolkit without RDKit's testing
    would produce failures that read as findings about the user's ligand.
    """
    try:
        from rdkit import Chem
    except ImportError as e:
        raise ImportError(
            "comparing against a SMILES needs RDKit, which is an optional "
            "dependency: pip install 'depverdict[ligand]' (or pip install rdkit). "
            "Without it, a SMILES can still be refuted on molecular formula and "
            "heavy-atom count, which is weaker evidence and is labelled as "
            "such.") from e
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse the SMILES: {smiles!r}")
    g = Graph(source="smiles")
    keep = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        keep[atom.GetIdx()] = g.n
        g.names.append("")
        g.elements.append(atom.GetSymbol().upper())
    for bond in mol.GetBonds():
        i = keep.get(bond.GetBeginAtomIdx())
        j = keep.get(bond.GetEndAtomIdx())
        if i is not None and j is not None:
            g.bonds.add(frozenset((i, j)))
    return g


# ---------------------------------------------------------------------------
# Induced-subgraph isomorphism
# ---------------------------------------------------------------------------

def match(small: Graph, big: Graph, limit: int = 64) -> list:
    """All mappings of `small` onto an induced subgraph of `big`.

    Returns a list of dicts {small_index: big_index}, at most `limit` of them.
    An empty list means the skeleton of `small` does not occur in `big` at all.
    More than one mapping means the molecule has a symmetry (a phenyl ring, a
    sulfate, a tert-butyl) and the atom naming cannot be decided from the
    skeleton alone.

    "Induced" matters. Without the induced condition, a cyclohexane ring matches
    a hexane chain, because every bond of the chain is present in the ring. The
    induced condition also requires non-bonds to correspond, which is what makes
    the match a statement about the molecule rather than about its bonds.
    """
    if small.n == 0 or small.n > big.n:
        return []
    sadj, badj = small.adjacency(), big.adjacency()
    sdeg, bdeg = small.degree(), big.degree()

    # Candidate sets first: same element, and degree in `big` at least the
    # degree in `small` (the model may be missing atoms, so a model atom can
    # have fewer neighbours than its reference counterpart, never more).
    cands = []
    for i in range(small.n):
        c = [j for j in range(big.n)
             if big.elements[j] == small.elements[i] and bdeg[j] >= sdeg[i]]
        if not c:
            return []
        cands.append(c)

    # Most constrained first, and connected to what is already mapped, which
    # keeps the search from exploring disconnected fragments independently.
    order, placed = [], set()
    remaining = sorted(range(small.n), key=lambda i: (len(cands[i]), -sdeg[i]))
    while remaining:
        nxt = None
        for i in remaining:
            if placed and (sadj[i] & placed):
                nxt = i
                break
        if nxt is None:
            nxt = remaining[0]
        order.append(nxt)
        placed.add(nxt)
        remaining.remove(nxt)

    out: list = []
    mapping: dict = {}
    used: set = set()
    # `limit` truncates the solution set. A caller that needs to know whether
    # the molecule's symmetry explains the ambiguity has to know the set was
    # complete, so truncation is detectable by len(result) == limit.

    def feasible(si: int, bj: int) -> bool:
        if bj in used:
            return False
        for sk, bk in mapping.items():
            s_bond = frozenset((si, sk)) in small.bonds
            b_bond = frozenset((bj, bk)) in big.bonds
            if s_bond != b_bond:
                return False            # induced: non-bonds must match too
        return True

    def recurse(pos: int) -> None:
        if len(out) >= limit:
            return
        if pos == len(order):
            out.append(dict(mapping))
            return
        si = order[pos]
        for bj in cands[si]:
            if feasible(si, bj):
                mapping[si] = bj
                used.add(bj)
                recurse(pos + 1)
                del mapping[si]
                used.discard(bj)
                if len(out) >= limit:
                    return

    recurse(0)
    return out


def equivalence_classes(g: Graph, limit: int = 512) -> tuple:
    """Orbits of `g`'s atoms under its own automorphisms, and whether the
    automorphism search was truncated.

    Two atoms in the same orbit are topologically indistinguishable: the four
    oxygens of a sulfate, the two ortho carbons of a phenyl, the three methyls
    of a tert-butyl. The CCD gives them distinct names, but nothing in the
    connectivity, and nothing in an electron density map at ordinary
    resolution, says which is which. An assignment among them is a convention,
    not a measurement.

    The orbits separate harmless ambiguity from real ambiguity. A graph match
    with several solutions that differ only within orbits has one chemical
    answer. A match whose solutions differ across orbits does not, and
    renaming from it would permute a ligand's atom names with no indication
    that it had.
    """
    autos = match(g, g, limit=limit)
    truncated = len(autos) >= limit
    parent = list(range(g.n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for m in autos:
        for i, j in m.items():
            union(i, j)
    orbits: dict = {}
    for i in range(g.n):
        orbits.setdefault(find(i), set()).add(i)
    return list(orbits.values()), truncated


def ambiguity_of(maps: list, reference: Graph) -> dict:
    """Is the disagreement between candidate mappings only molecular symmetry?

    Returns the model-atom indices whose image differs between mappings, and
    whether every such difference stays inside one orbit of the reference.
    """
    if len(maps) <= 1:
        return {"differing_atoms": [], "symmetry_only": True,
                "orbits_truncated": False}
    orbits, truncated = equivalence_classes(reference)
    orbit_of = {}
    for k, o in enumerate(orbits):
        for i in o:
            orbit_of[i] = k
    differing, symmetry_only = [], True
    for i in maps[0]:
        images = {m.get(i) for m in maps}
        if len(images) > 1:
            differing.append(i)
            if len({orbit_of.get(j) for j in images}) > 1:
                symmetry_only = False
    return {"differing_atoms": sorted(differing),
            "symmetry_only": symmetry_only,
            "orbits_truncated": truncated}


def compare_by_name(model: Graph, comp) -> dict:
    """Name-based comparison against a CCD component. The deposition question.

    Missing atoms are not an error on their own: an unmodelled disordered tail
    is ordinary and correct practice. Atom names absent from the CCD are
    reported separately, because OneDep validates names and rejects them.
    """
    ref_names = comp.heavy_atom_names
    model_names = set(model.names)
    missing = sorted(ref_names - model_names)
    unknown = sorted(model_names - comp.all_atom_names)
    wrong_element = []
    for i, nm in enumerate(model.names):
        ref_el = comp.element_of(nm)
        if ref_el and ref_el.upper() != model.elements[i].upper():
            wrong_element.append({"atom": nm, "model": model.elements[i],
                                  "ccd": ref_el.upper()})
    # Leaving atoms (OXT and its kin) are present in the CCD entry but are lost
    # when the component is linked, so their absence is expected rather than a
    # defect and is counted separately.
    leaving = {a.name for a in comp.atoms if a.leaving}
    return {
        "code": comp.code,
        "n_model_heavy": model.n,
        "n_ccd_heavy": comp.n_heavy,
        "missing_atoms": [m for m in missing if m not in leaving],
        "missing_leaving_atoms": [m for m in missing if m in leaving],
        "unknown_atom_names": unknown,
        "wrong_element": wrong_element,
        "element_counts_model": model.element_counts(),
        "element_counts_ccd": comp.element_counts(),
    }


# The cap on the mapping solution set. A module constant rather than a default
# argument so that a test can lower it: the refusal when the cap is reached is
# what the test exercises, and reaching the real cap needs a molecule with
# hundreds of automorphisms, which takes minutes. Real components reach it
# (VCH, WC1 and 46I each return exactly 256).
MATCH_LIMIT = 256


def compare_by_graph(model: Graph, reference: Graph,
                    limit: int | None = None) -> dict:
    """Skeleton comparison, with the name mapping and an ambiguity flag.

    The mapping returned is the one that agrees with the model's existing names
    wherever several mappings are equally valid, so an atom already carrying
    its CCD name keeps it and the proposed renaming is the smallest that
    reaches CCD nomenclature.
    """
    limit = MATCH_LIMIT if limit is None else limit
    maps = match(model, reference, limit=limit)
    amb = ambiguity_of(maps, reference) if maps else {
        "differing_atoms": [], "symmetry_only": True, "orbits_truncated": False}
    res = {
        "reference": reference.source,
        "n_model_heavy": model.n,
        "n_reference_heavy": reference.n,
        "n_mappings": len(maps),
        "mappings_truncated": len(maps) >= limit,
        "skeleton_matches": bool(maps),
        "complete": bool(maps) and model.n == reference.n,
        "ambiguous": len(maps) > 1,
        "ambiguity_is_symmetry_only": bool(amb["symmetry_only"]),
        "mapping": {},
        "atoms_assigned_arbitrarily": [],
        "unmatched_reference_atoms": [],
        "element_counts_model": model.element_counts(),
        "element_counts_reference": reference.element_counts(),
        "coordination_bonds_excluded": list(
            getattr(reference, "coordination_bonds_dropped", []) or []),
        "limits": ("Heavy-atom skeleton only. Bond order, aromaticity, tautomer "
                   "and protonation are not observed by the experiment and are "
                   "not compared."
                   + (" Metal coordination was EXCLUDED from both graphs, so "
                      "this match says nothing about the metal's environment: "
                      "the metal is matched on its element alone."
                      if getattr(reference, "coordination_bonds_dropped", None)
                      else "")),
    }
    if maps:
        named = reference.names and all(reference.names)
        # Prefer the mapping that keeps the most existing names unchanged.
        def agreement(m):
            if not named:
                return 0
            return sum(1 for i, j in m.items()
                       if model.names[i] == reference.names[j])
        m = max(maps, key=agreement) if named else maps[0]
        if named:
            res["mapping"] = {model.names[i] or str(i): reference.names[j]
                              for i, j in m.items()}
            res["unmatched_reference_atoms"] = sorted(
                set(reference.names) - {reference.names[j] for j in m.values()})
            res["atoms_assigned_arbitrarily"] = sorted(
                model.names[i] or str(i) for i in amb["differing_atoms"])
            res["renaming"] = {model.names[i]: reference.names[j]
                               for i, j in m.items()
                               if model.names[i] != reference.names[j]}
            res["n_atoms_to_rename"] = len(res["renaming"])
        else:
            res["mapping"] = {model.names[i] or str(i): j for i, j in m.items()}
            res["unmatched_reference_atoms"] = sorted(
                set(range(reference.n)) - set(m.values()))
        if amb["differing_atoms"]:
            res["ambiguity_note"] = (
                "Several mappings fit. "
                + ("They differ only within sets of topologically "
                   "indistinguishable atoms, so any one of them is chemically "
                   "equivalent and the assignment among those atoms is a "
                   "naming convention rather than a measurement. The atoms "
                   "concerned are listed."
                   if amb["symmetry_only"] else
                   "They differ in ways molecular symmetry does NOT explain, "
                   "so the atom correspondence is genuinely undetermined and "
                   "no renaming should be derived from it.")
                + (" The automorphism search was truncated, so treat the "
                   "symmetry conclusion as provisional."
                   if amb["orbits_truncated"] else ""))
    return res


# ---------------------------------------------------------------------------
# Chirality, without CIP
# ---------------------------------------------------------------------------

def _signed_volume(c, a, b, d) -> float:
    ax, ay, az = a[0] - c[0], a[1] - c[1], a[2] - c[2]
    bx, by, bz = b[0] - c[0], b[1] - c[1], b[2] - c[2]
    dx, dy, dz = d[0] - c[0], d[1] - c[1], d[2] - c[2]
    cx = by * dz - bz * dy
    cy = bz * dx - bx * dz
    cz = bx * dy - by * dx
    return ax * cx + ay * cy + az * cz


#: The wwPDB's own planarity bar on the chiral volume, in cubic Angstrom.
#: The value is the archive's. The X-ray validation report help states it
#: in these words: "for the Calpha of amino acids this is 2.6 or -2.6
#: Angstrom^3 for L or D configurations... If the absolute volume is less
#: than 0.7 Angstrom^3, the chiral centre has been modelled as a planar
#: moiety which is very likely to be erroneous." The same text appears in
#: the report schema's documentation for the `chiral-outlier` element.
#:
#: Using the bar requires the volume computed here to be on the same
#: scale, and it is: over 59 real deposited entries the N/CA/C/CB volume of a
#: standard amino acid has median +2.514 with 15,722 of 15,726 above 1.5,
#: against the published +/-2.6. `tests/test_chirality_narrowing.py`
#: asserts that anchor, which is the precondition for using the bar.
PLANAR_BAR_A3 = 0.7

#: Verdicts one declared stereocentre can carry.
AGREES = "AGREES"
INVERTED = "INVERTED"
PLANAR_IN_MODEL = "PLANAR_IN_MODEL"
NO_VERDICT_REFERENCE_FLAT = "NO_VERDICT_REFERENCE_FLAT"
NOT_A_STEREOCENTRE = "NOT_A_STEREOCENTRE"
NO_VERDICT_ORBITS_TRUNCATED = "NO_VERDICT_ORBITS_TRUNCATED"

_ORBIT_CACHE: dict = {}


def component_orbits(comp, limit: int = 512) -> tuple:
    """(atom name -> orbit index, whether the automorphism search truncated).

    Two atoms in one orbit of the reference graph's automorphism group are
    topologically indistinguishable, so the sign of a chiral volume taken
    over them reports which of two arbitrary names the depositor wrote
    first and nothing about the molecule. Over the whole dictionary, 1,177
    of 83,943 declared centres have two interchangeable substituents.

    Cached per component code: the automorphism search is the expensive
    part and a structure holds many copies of one component.
    """
    key = comp.code
    if key in _ORBIT_CACHE:
        return _ORBIT_CACHE[key]
    g = graph_from_component(comp)
    orbits, truncated = equivalence_classes(g, limit=limit)
    by_name = {}
    for i, orb in enumerate(orbits):
        for idx in orb:
            if idx < len(g.names):
                by_name[g.names[idx]] = i
    adj = g.adjacency()
    neighbours = {nm: sorted(g.names[j] for j in adj[i])
                  for i, nm in enumerate(g.names)}
    out = (by_name, truncated, neighbours)
    _ORBIT_CACHE[key] = out
    return out


def _interchangeable_neighbours(comp, centre: str) -> list:
    """Pairs of the centre's dictionary neighbours that share an orbit."""
    by_name, truncated, neighbours = component_orbits(comp)
    if centre not in neighbours:
        return []
    nbrs = neighbours[centre]
    pairs = []
    for i, a in enumerate(nbrs):
        for b in nbrs[i + 1:]:
            if a in by_name and b in by_name and by_name[a] == by_name[b]:
                pairs.append(f"{a}/{b}")
    return pairs


def chirality_rows(model: Graph, comp, ideal_coords: dict | None = None,
                   planar_bar: float = PLANAR_BAR_A3) -> tuple:
    """(rows, coverage) for every stereocentre the dictionary declares.

    The quantity is the signed chiral volume over the centre and exactly
    three bonded heavy neighbours chosen by sorted atom name, the same
    ordering applied to the model and to the dictionary's own conformer.
    R/S is not computed: assigning CIP descriptors needs the full ranking
    rules, and an incomplete implementation of them is wrong on the
    substituted centres that matter most.

    Three conditions must hold before a sign carries a configuration, and
    each failure is a distinct verdict rather than a skip:

    1. The centre is a stereocentre. Two neighbours in one orbit of the
       reference graph are interchangeable, so the sign reports a naming
       convention. Without this condition, 8 rows in 2 of 59 real deposited
       entries are reported as inverted at an FAD terminal phosphate,
       where exchanging the names O1P and O2P in the model alone flips
       the sign and makes all eight agree. Where the automorphism search
       on the reference graph truncated, the question is not settled and
       the verdict is `NO_VERDICT_ORBITS_TRUNCATED`.
    2. The model's own volume is past the archive's planarity bar. Below
       it the configuration is not determined, which is a finding about
       the model and is reported as one.
    3. The reference conformer's volume is past the same bar. Below it the
       dictionary's own sign carries no configuration, so the verdict is
       `NO_VERDICT_REFERENCE_FLAT` and nothing is reported against the
       model. 188 declared centres over 128 codes have a flat own
       conformer.

    Coverage is returned with the rows. Every centre that could not be
    compared is counted by reason, in the shape the archive's own report
    prints per chain: outliers, analysed, observed in coordinates, defined
    in the dictionary.
    """
    coverage = {"defined": 0, "observed": 0, "analysed": 0, "outliers": 0,
                "unmeasured": {}, "planar_bar_A3": planar_bar}

    def unmeasured(reason):
        coverage["unmeasured"][reason] = \
            coverage["unmeasured"].get(reason, 0) + 1

    stereo_centres = {a.name for a in comp.atoms if a.stereo in ("R", "S")}
    coverage["defined"] = len(stereo_centres)
    if not stereo_centres:
        return [], coverage
    if not ideal_coords:
        for _nm in stereo_centres:
            unmeasured("no reference conformer for this component")
        return [], coverage

    adj = model.adjacency()
    pos = {nm: model.coords[i] for i, nm in enumerate(model.names)
           if i < len(model.coords)}
    out = []
    seen = set()
    for i, nm in enumerate(model.names):
        if nm not in stereo_centres or nm in seen:
            continue
        seen.add(nm)
        coverage["observed"] += 1
        nbrs = sorted(model.names[j] for j in adj[i])
        if len(nbrs) < 3:
            # The anomeric carbon is the common case and is not a defect:
            # GLC C1 and NAG C1 take their third substituent from the next
            # residue, and the graph is built per residue, so C1 reads
            # two-coordinate. It is also the centre the archive flags most
            # often, so it is counted as unmeasured with its reason.
            unmeasured(f"{nm}: fewer than three bonded heavy neighbours "
                       f"modelled in this residue")
            continue
        trio = nbrs[:3]
        if not all(n in pos for n in trio) or nm not in pos:
            unmeasured(f"{nm}: a trio atom has no coordinate in the model")
            continue
        if not all(n in ideal_coords for n in trio) or nm not in ideal_coords:
            unmeasured(f"{nm}: the centre or a trio atom is absent from "
                       f"the reference conformer")
            continue
        v_model = _signed_volume(pos[nm], *[pos[n] for n in trio])
        v_ref = _signed_volume(ideal_coords[nm],
                               *[ideal_coords[n] for n in trio])
        _by_name, truncated, _nb = component_orbits(comp)
        same_orbit = _interchangeable_neighbours(comp, nm)
        if same_orbit:
            verdict = NOT_A_STEREOCENTRE
            why = (f"the dictionary declares {nm} as a stereocentre and "
                   f"its substituents {', '.join(same_orbit)} are "
                   f"interchangeable in its own connectivity, so the sign "
                   f"of the volume reports which name was written first")
        elif truncated:
            verdict = NO_VERDICT_ORBITS_TRUNCATED
            why = ("the automorphism search on the reference graph "
                   "truncated, so whether the substituents are "
                   "distinguishable was not established")
        elif abs(v_model) < planar_bar:
            verdict = PLANAR_IN_MODEL
            why = (f"the model's volume is {v_model:.2f} A^3, inside the "
                   f"wwPDB's own {planar_bar} A^3 planarity bar, so the "
                   f"centre is modelled as a planar moiety")
        elif abs(v_ref) < planar_bar:
            verdict = NO_VERDICT_REFERENCE_FLAT
            why = (f"the reference conformer's own volume is "
                   f"{v_ref:.2f} A^3, inside the {planar_bar} A^3 bar, so "
                   f"the dictionary's sign carries no configuration to "
                   f"compare against")
        elif v_model * v_ref < 0:
            verdict = INVERTED
            why = ("the model's volume and the reference conformer's have "
                   "opposite signs over the same three names")
        else:
            verdict = AGREES
            why = "the two volumes have the same sign"

        if verdict in (AGREES, INVERTED, PLANAR_IN_MODEL):
            coverage["analysed"] += 1
        else:
            unmeasured(f"{nm}: {verdict}")
        if verdict in (INVERTED, PLANAR_IN_MODEL):
            coverage["outliers"] += 1
        out.append({
            "atom": nm,
            "ccd_stereo": next(a.stereo for a in comp.atoms
                               if a.name == nm),
            "neighbours_used": trio,
            "chiral_volume_model_A3": round(v_model, 2),
            "chiral_volume_ccd_A3": round(v_ref, 2),
            "verdict": verdict,
            "why": why,
            "interchangeable_substituents": same_orbit,
            # `inverted` and `near_planar` restate the verdict as booleans
            # for readers of those two keys. `near_planar` describes the
            # model side alone: a flat reference conformer has its own
            # verdict and does not set it.
            "inverted": verdict == INVERTED,
            "near_planar": verdict == PLANAR_IN_MODEL,
        })
    return out, coverage


def chirality(model: Graph, comp, ideal_coords: dict | None = None) -> list:
    """`chirality_rows` without the coverage, for a caller that wants rows."""
    rows, _coverage = chirality_rows(model, comp, ideal_coords)
    return rows
