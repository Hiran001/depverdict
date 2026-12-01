# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Identify a modelled component against the libraries.

A check can report that `17` of `24` atom names are absent from the CCD
entry for the code the depositor used. That finding has two possible
causes with opposite remedies: the names are wrong for the right
component, or the component code is wrong for the modelled compound.
This module runs the tests that separate the two.

`identify` compares the name set. A component's atom names are a closed
set in the dictionary. If every modelled name appears in candidate X,
none is missing and the counts agree, the names in the file are the
names of X. If no candidate matches that cleanly no code is returned,
because a near match is not an identity.

`resolve_component` decides the compound without comparing the name
set, from element composition, the measured ring state, connectivity
and, between two remaining candidates, the handedness of the one
centre that distinguishes them.

`advise` applies `resolve_component` to every non-polymer component of
a model and returns the corrections, which it writes to a copy on
request.

Scope. The result states which component the modelled atoms, or their
names, are of. Not assessed: whether the geometry is right, whether the
stereochemistry is right beyond the one centre used to separate two
candidates, and whether the depositor meant this compound. A decision
to change a component code rests on the result together with the
depositor's intent.
"""
from __future__ import annotations

import pathlib
import shutil
import tempfile

from .ccd import library_file as _library_file

def _cif_text(value) -> str:
    """A CIF value as text: quotes removed by the CIF rules, nothing else.

    A name such as `C1'` is written quoted, and removing quote characters
    from both ends of the token removes the prime with them.
    """
    import gemmi
    if value is None:
        return ""
    return gemmi.cif.as_string(str(value)).strip()

#: Where component definitions are read from. The CCP4 monomer library
#: supplies atom names, elements, bonds, ideal coordinates and component
#: names. The CCD is read separately, by `_ccd_index`, to enumerate
#: candidate codes.
def _library_roots() -> list:
    """The monomer library, as `geometry.library.chosen` selects it.

    One locator serves the whole package, and its rule is the library the
    refinement program reads, so a component is identified against the
    definitions REFMAC will restrain it to. Empty where no library is
    available, which every reader here reports as not found.
    """
    from ..geometry import library as _library
    try:
        return [("monomer-library", pathlib.Path(_library.chosen()["path"]))]
    except _library.LibraryUnavailable:
        return []


def library_atoms(code: str) -> set | None:
    """The heavy-atom names a library defines for `code`, or None.

    None means not found, which is distinct from an empty set: a
    component with no atoms would match every model trivially.
    """
    import gemmi
    c = (code or "").strip().upper()
    if not c:
        return None
    for _, root in _library_roots():
        f = _library_file(root, c)
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
            if not len(t):
                continue
            names = {_cif_text(r[0]) for r in t
                     if _cif_text(r[1]).upper() != "H"}
            if names:
                return names
    return None


#: Heavy-atom count, and heavy-atom composition, to component codes.
#: Built once per process: the dictionary is 527 MB and holds 52190
#: components, so reading it once per residue examined would take
#: minutes on a model with twenty ligand instances.
_CCD_BY_COUNT: dict = {}


def _ccd_index(ccd_path=None) -> dict:
    """Build the count index once. Empty dict if the CCD is absent."""
    global _CCD_BY_COUNT
    if _CCD_BY_COUNT:
        return _CCD_BY_COUNT
    import gemmi
    # The dictionary the rest of the package reads, chosen by its one
    # locator: `$DEPVERDICT_CCD` where set, otherwise the fullest copy on this
    # machine.
    if ccd_path is None:
        from . import ccd as _ccdmod
        ccd_path = _ccdmod.find_ccd()
    if ccd_path is None:
        return {}
    p = pathlib.Path(ccd_path)
    if not p.is_file():
        return {}
    import collections
    idx: dict = {}
    # Keyed on composition as well as on the atom count. The count
    # alone returns 1975 candidates at 23 heavy atoms, and each would
    # then cost a dictionary file opened to read its formula. The
    # composition is the filter that decides the compound, so the
    # index carries it, and the count key is kept beside it for
    # callers that have only the count.
    for b in gemmi.cif.read(str(p)):
        t = b.find("_chem_comp_atom.", ["type_symbol"])
        if not len(t):
            continue
        c = collections.Counter(_cif_text(r[0]).upper() for r in t
                                if _cif_text(r[0]).upper() != "H")
        if not c:
            continue
        idx.setdefault(sum(c.values()), []).append(b.name)
        idx.setdefault(tuple(sorted(c.items())), []).append(b.name)
    _CCD_BY_COUNT = idx
    return idx


def candidates_from_composition(comp: dict, ccd_path=None) -> list:
    """Component codes whose heavy-atom composition is exactly `comp`.

    This is the filter that decides the compound. The atom count alone
    does not: at 23 heavy atoms the dictionary offers 1975 components.
    """
    key = tuple(sorted({k.upper(): v for k, v in comp.items()}.items()))
    return list(_ccd_index(ccd_path).get(key, []))


def candidates_from_ccd(n_atoms: int, ccd_path=None) -> list:
    """Component codes in the CCD whose heavy-atom count is `n_atoms`.

    The count is the cheap filter. It is not the test: the test is the
    name set, applied by `identify` to each candidate.
    """
    return list(_ccd_index(ccd_path).get(n_atoms, []))


def library_formula(code: str) -> dict | None:
    """Heavy-atom element counts a library defines for `code`, or None.

    The formula separates compounds that the name set does not. A model
    of one compound can carry the atom names of a related compound's
    dictionary, for example when both were built from one template, and
    the name set then returns the related compound's codes. The element
    counts separate them on one atom: `C12 N2 O3` against `C12 N1 O3`,
    say. An atom name is free text, and an element is not.
    """
    import collections
    import gemmi
    c = (code or "").strip().upper()
    if not c:
        return None
    for _, root in _library_roots():
        f = _library_file(root, c)
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
            if not len(t):
                continue
            counts = collections.Counter(
                _cif_text(r[1]).upper() for r in t
                if _cif_text(r[1]).upper() != "H")
            if counts:
                return dict(counts)
    return None


def ring_is_open(model, chain: str, seqid, code: str) -> dict:
    """Has the ligand acylated a serine, measured from the coordinates?

    A beta-lactam that has acylated a serine has an open ring, and the
    dictionary carries separate components for the two states, one
    code for the closed bicyclic form and another for the open,
    acylated one. Names and
    formula do not separate two components that differ only in
    connectivity, so the state is measured: the shortest distance from
    a carbon of the ligand to a serine OG within 2.2 A.

    Returns the measurement and a reading of it. A distance of at most
    1.8 A is read as a covalent bond, so the ring opened onto that
    serine. A longer distance, or no serine OG within 2.2 A, is read as
    not acylated: an unacylated ligand in a binding site is a valid and
    different result.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    ns = gemmi.NeighborSearch(st, 5.0).populate()
    want = str(seqid)
    best = None
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name != code or str(r.seqid.num) != want:
                continue
            for at in r:
                if at.element.name != "C":
                    continue
                for m in ns.find_atoms(at.pos, '\0', radius=2.2):
                    cra = m.to_cra(st[0])
                    if cra.residue.name != "SER" or cra.atom.name != "OG":
                        continue
                    d = at.pos.dist(cra.atom.pos)
                    if best is None or d < best["distance"]:
                        best = {"distance": round(d, 3),
                                "ligand_atom": at.name,
                                "serine": f"{cra.chain.name}/"
                                          f"{cra.residue.seqid.num}"}
    if best is None:
        return {"measured": True, "acylated": False, "nearest_serine": None,
                "reading": ("no serine OG lies within 2.2 A of any ligand "
                            "carbon, so this instance is not acylated onto "
                            "a serine. The CLOSED-ring component is "
                            "indicated. This is a measurement about this "
                            "instance and not about the compound.")}
    covalent = best["distance"] <= 1.8
    return {"measured": True, "acylated": covalent, **best,
            "reading": (
                f"the ligand's {best['ligand_atom']} is {best['distance']} A "
                f"from {best['serine']} OG. "
                + ("That is a covalent bond, so the ring is OPEN and the "
                   "open-form component is indicated."
                   if covalent else
                   "That is longer than a covalent bond, so no acylation "
                   "is established and the closed-ring component is "
                   "indicated."))}


def identify(modelled_names, declared_code: str, *,
             extra_candidates=()) -> dict:
    """Which component's atom names are these?

    Returns a dict always carrying `decided`. `decided` is true when
    exactly one candidate matches and it is not the declared code, and
    the result then names `code` and the evidence. Otherwise `why`
    gives the reason.
    """
    names = {str(n).strip() for n in modelled_names if str(n).strip()}
    if not names:
        return {"decided": False,
                "why": "no modelled atom names were supplied, so nothing "
                       "was compared"}
    seen, exact = {}, []
    pool = [c for c in (list(extra_candidates) + [declared_code]) if c]
    for code in dict.fromkeys(pool):
        lib = library_atoms(code)
        if lib is None:
            seen[code] = "no dictionary found for this code"
            continue
        missing = names - lib
        seen[code] = (f"library {len(lib)} atom(s), shared "
                      f"{len(names & lib)}, unmatched {len(missing)}")
        # Exact means every modelled name is defined and the counts
        # agree. A model that uses a subset of a larger component's
        # names is not that component, and accepting it would relabel
        # a fragment as the whole molecule.
        if not missing and len(lib) == len(names):
            exact.append(code)
    if len(exact) == 1 and exact[0] != (declared_code or "").upper():
        return {"decided": True, "code": exact[0],
                "declared": declared_code,
                "evidence": seen,
                "basis": (f"every one of the {len(names)} modelled atom "
                          f"names is defined by {exact[0]} and none is "
                          f"missing, and the counts agree. The declared "
                          f"code {declared_code} gives "
                          f"{seen.get(declared_code, 'no match')}."),
                "what_this_does_not_establish": (
                    "that the geometry or the stereochemistry is right, "
                    "or that the depositor intended this compound. It "
                    "establishes that the NAMES in the file are the "
                    "names of this component.")}
    if len(exact) > 1:
        return {"decided": False, "evidence": seen,
                "why": (f"{len(exact)} components match exactly ({exact}), "
                        f"so the name set does not separate them and a "
                        f"choice here would be a guess")}
    return {"decided": False, "evidence": seen,
            "why": ("no candidate matched every modelled name with an "
                    "equal count. A NEAR match is not reported as an "
                    "identity: that is how a wrong component is applied.")}


#: Explicit (closed, open) pairs of component codes. The table is
#: empty: the ring state is measured from the model
#: (`modelled_ring_is_open`) and each candidate is filtered by what the
#: dictionary says it is (`is_closed_ring_component`), so no entry in a
#: table decides a component. Two codes for one compound are not
#: necessarily its two ring states: two codes can both be closed forms
#: of one compound (each name reading `...BICYCLO...`) and differ only in
#: whether one stereocentre is specified.
RING_PAIRS = ()


def is_closed_ring_component(code: str) -> bool | None:
    """Does the dictionary describe `code` as a closed bicyclic form?

    Read from the component's own name: True when the name contains
    `BICYCLO`. Returns None when no dictionary entry is found, which is
    distinct from False: an unknown component is not an open one. A
    closed component whose name does not state its ring system reads
    as False (a component named only by its trivial name). `resolve_component`
    applies the connectivity test to the candidates this one keeps.
    """
    import gemmi
    c = (code or "").strip().upper()
    for _, root in _library_roots():
        f = _library_file(root, c) if c else None
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            nm = (b.find_value("_chem_comp.name") or "").upper()
            if nm:
                return "BICYCLO" in nm
    return None


def modelled_ring_is_open(model, chain, seqid, code) -> dict:
    """Is the modelled ring open, measured from the coordinates?

    A closed beta-lactam is bicyclic and its ring nitrogen carries
    three bonds. Acylation breaks the amide C-N, leaving that nitrogen
    with two. For each atom whose name begins with `N`, the heavy atoms
    within 1.75 A are counted, and the ring is read as closed when any
    such atom has three or more. The counts are returned with the
    reading.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    want = str(seqid)
    lig = None
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name == code and str(r.seqid.num) == want:
                lig = r
                break
        if lig:
            break
    if lig is None:
        return {"measured": False,
                "why": f"no {code} numbered {want} in chain {chain}"}
    pos = {a.name: a.pos for a in lig if a.element.name != "H"}
    counts = {}
    for n in [k for k in pos if k.startswith("N")]:
        counts[n] = sum(1 for o in pos
                        if o != n and pos[n].dist(pos[o]) < 1.75)
    three = [n for n, c in counts.items() if c >= 3]
    return {"measured": True, "bonds_at_nitrogen": counts,
            "closed": bool(three),
            "reading": (
                f"nitrogen bond counts {counts}. "
                + ("A nitrogen carrying three bonds is present, which is "
                   "the bicyclic closed form."
                   if three else
                   "No nitrogen carries three bonds, so the bicyclic "
                   "ring is NOT closed in this model: the beta-lactam "
                   "is open."))}


def _bond_signature(names, bonds) -> dict:
    """Connectivity features that separate candidates without chirality.

    No stereochemistry enters this signature. It is built from counts:
    a carbon either carries two terminal carbons or it does not.
    """
    import collections
    deg = collections.Counter()
    adj = collections.defaultdict(set)
    for a, b in bonds:
        deg[a] += 1
        deg[b] += 1
        adj[a].add(b)
        adj[b].add(a)
    gem = sum(1 for c in names if c.startswith("C")
              and len([x for x in adj[c]
                       if x.startswith("C") and deg[x] == 1]) >= 2)
    return {"gem_dimethyl": gem,
            "heavy_atoms": len(names),
            "bonds": len(bonds)}


def _model_bonds(model, chain, seqid, code):
    """Heavy-atom names and bonds of one modelled instance."""
    import itertools
    import gemmi
    st = gemmi.read_structure(str(model))
    want = str(seqid)
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name == code and str(r.seqid.num) == want:
                pos = {a.name: a.pos for a in r if a.element.name != "H"}
                el = {a.name: a.element.name.upper() for a in r
                      if a.element.name != "H"}
                # The cutoff depends on the two elements. C-S bonds
                # run to 1.85 A, so a flat 1.75 A would sever the
                # thiazolidine ring: a two-ring molecule would read as
                # a tree and no topology match could succeed.
                rad = {"C": 0.77, "N": 0.75, "O": 0.73, "S": 1.02,
                       "P": 1.06, "SE": 1.16, "CL": 0.99, "F": 0.71,
                       "BR": 1.14, "I": 1.33}
                bonds = [
                    (a, b) for a, b in itertools.combinations(sorted(pos), 2)
                    if pos[a].dist(pos[b]) <
                    (rad.get(el[a], 0.8) + rad.get(el[b], 0.8)) * 1.25]
                return sorted(pos), bonds
    return None, None


def _library_bonds(code):
    """Heavy-atom names and bonds a library defines for `code`."""
    import gemmi
    c = (code or "").strip().upper()
    for _, root in _library_roots():
        f = _library_file(root, c) if c else None
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
            bd = b.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"])
            if not len(at) or not len(bd):
                continue
            names = [_cif_text(r[0]) for r in at
                     if _cif_text(r[1]).upper() != "H"]
            keep = set(names)
            bonds = [(_cif_text(r[0]), _cif_text(r[1])) for r in bd
                     if _cif_text(r[0]) in keep
                     and _cif_text(r[1]) in keep]
            return names, bonds
    return None, None


def _topology_signature(atoms, bonds, rounds: int = 3):
    """A name-independent description of how a molecule is connected.

    Iterative refinement of (element, sorted neighbour labels). Two
    molecules with the same multiset of final labels are connected the
    same way, whatever their atoms are called.

    The signature does not depend on atom names, which can coincide
    with a dictionary's as strings while labelling different atoms: a
    model of one compound can match a related compound's name set in
    full and share only a third of its bonds. It also separates ring
    states that a component name does not state: a closed component
    named only by its trivial name has a different signature from its
    open form.
    """
    import collections
    adj = collections.defaultdict(list)
    for a, b in bonds:
        adj[a].append(b)
        adj[b].append(a)
    lab = dict(atoms)
    for _ in range(rounds):
        lab = {k: lab[k] + "(" + ",".join(sorted(lab[n] for n in adj[k]))
               + ")" for k in atoms}
    return collections.Counter(lab.values())


def resolve_component(model, chain, seqid, declared_code,
                      candidates=()) -> dict:
    """`_resolve_measured`, with the candidate pool accounted for.

    Two things the measurement cannot say about itself. Whether a
    dictionary was read at all: with none, no candidate was considered,
    and the record says so rather than describing the compound. And which
    candidates were not compared: a candidate is described from the
    monomer library, so a component the dictionary defines and the library
    does not is not compared. Those are named on the record as
    `candidates_not_considered`, beside the decision.
    """
    if not candidates and not _ccd_index():
        return {"decided": False, "found": True, "dictionary_read": False,
                "why": ("no Chemical Component Dictionary was found on "
                        "this machine, so no candidate was considered. "
                        "This is not a statement about the component.")}
    res = _resolve_measured(model, chain, seqid, declared_code, candidates)
    comp = res.get("formula")
    if not res.get("found") or not comp:
        return res
    pool = list(candidates) or candidates_from_composition(comp)
    dropped = sorted(c for c in dict.fromkeys(pool)
                     if c and library_formula(c) is None)
    res["candidates_of_this_composition"] = len(set(pool))
    if dropped:
        res["candidates_not_considered"] = dropped
    return res


def _resolve_measured(model, chain, seqid, declared_code,
                      candidates=()) -> dict:
    """Which component is this, decided from composition and geometry.

    The candidates are `candidates`, or every component with the
    modelled heavy-atom composition, together with the declared code.
    The tests are applied in order, each to the candidates the previous
    one left, and the first that leaves exactly one candidate decides.
    The name set is not compared: names say which dictionary they came
    from, which is not always the compound that was modelled.

    1. Element composition, which says which compound it is. Two
       related compounds can differ by one nitrogen.
    2. Ring state. `modelled_ring_is_open` measures whether the bicyclic
       ring is closed in the model, and the candidates the dictionary
       describes as that form are kept (`is_closed_ring_component`).
    3. Connectivity. The candidates whose topology signature equals the
       model's are kept, then those with the model's number of
       gem-dimethyl carbons.
    4. Handedness, when exactly two candidates remain
       (`_separate_by_chirality`).

    If no candidate has the modelled composition the result is
    undecided. A later filter that would leave no candidate is not
    applied.

    Returns `decided` with the code and `separated_by` naming the test
    that decided. Otherwise it returns the remaining candidates and
    the reason. A near match is never promoted. The serine distance
    from `ring_is_open` is returned as `ring` and decides nothing
    while `RING_PAIRS` is empty.
    """
    import collections
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    want = str(seqid)
    names, comp = None, None
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name == declared_code and str(r.seqid.num) == want:
                names = [a.name for a in r if a.element.name != "H"]
                comp = dict(collections.Counter(
                    a.element.name.upper() for a in r
                    if a.element.name != "H"))
                break
        if names:
            break
    if names is None:
        return {"decided": False, "found": False,
                "why": (f"no residue {declared_code} numbered {want} was "
                        f"found in chain {chain or 'any'}, so nothing was "
                        f"compared")}
    pool = list(candidates) or candidates_from_composition(comp)
    pool = [c for c in dict.fromkeys(list(pool) + [declared_code]) if c]

    by_formula = [c for c in pool if library_formula(c) == comp]
    if not by_formula:
        return {"decided": False, "found": True, "formula": comp,
                "why": ("no candidate's element composition matches the "
                        "modelled one, so the compound is not among the "
                        "candidates considered. Supply the CCD code.")}
    if len(by_formula) == 1:
        return {"decided": True, "found": True, "code": by_formula[0],
                "formula": comp, "separated_by": "element composition",
                "basis": (f"the modelled composition is "
                          f"{_fmt(comp)} and {by_formula[0]} is the only "
                          f"candidate with it")}

    ring = ring_is_open(model, chain, seqid, declared_code)
    shape = modelled_ring_is_open(model, chain, seqid, declared_code)
    # Candidates are filtered by what the dictionary says each one is,
    # against what the model measures. No table of pairs is consulted.
    if shape.get("measured"):
        keep = [c for c in by_formula
                if is_closed_ring_component(c) is shape["closed"]]
        if len(keep) == 1:
            return {"decided": True, "found": True, "code": keep[0],
                    "formula": comp, "separated_by": "measured ring state",
                    "ring": ring, "ring_shape": shape,
                    "basis": (f"{len(by_formula)} candidates share the "
                              f"composition {_fmt(comp)}; {shape['reading']} "
                              f"{keep[0]} is the only one the dictionary "
                              f"describes as that form")}
        if keep:
            by_formula = keep
    # Topology is applied next, because it separates candidates that
    # the component's own description does not. A candidate whose
    # connectivity is not the model's is not the model's compound.
    if len(by_formula) > 1:
        mn, mb = _model_bonds(model, chain, seqid, declared_code)
        if mn:
            import gemmi as _g
            _st = _g.read_structure(str(model))
            _el = None
            for _ch in _st[0]:
                if chain and _ch.name != chain:
                    continue
                for _r in _ch:
                    if _r.name == declared_code and \
                       str(_r.seqid.num) == str(seqid):
                        _el = {a.name: a.element.name.upper() for a in _r
                               if a.element.name != "H"}
                        break
                if _el:
                    break
            if _el:
                msig = _topology_signature(_el, mb)
                exact = []
                for c in by_formula:
                    ln, lb = _library_bonds(c)
                    if ln is None:
                        continue
                    lel = _library_elements(c)
                    if not lel:
                        continue
                    if _topology_signature(lel, lb) == msig:
                        exact.append(c)
                if len(exact) == 1:
                    return {"decided": True, "found": True, "code": exact[0],
                            "formula": comp,
                            "separated_by": "measured connectivity",
                            "ring": ring, "ring_shape": shape,
                            "basis": (f"{exact[0]} is the only candidate "
                                      f"whose connectivity matches the "
                                      f"model's across all "
                                      f"{len(_el)} atom environments")}
                if exact:
                    by_formula = exact

    # Connectivity narrows further, without using chirality. Two
    # candidates with the same composition and ring state can still
    # differ in substitution: one carries a gem-dimethyl and the other
    # a single methyl on a different ring. That is a count, not a
    # stereochemical assignment.
    if len(by_formula) > 1:
        mn, mb = _model_bonds(model, chain, seqid, declared_code)
        if mn:
            sig = _bond_signature(mn, mb)
            keep2 = []
            for c in by_formula:
                ln, lb = _library_bonds(c)
                if ln is None:
                    continue
                if _bond_signature(ln, lb)["gem_dimethyl"] == sig["gem_dimethyl"]:
                    keep2.append(c)
            if len(keep2) == 1:
                return {"decided": True, "found": True, "code": keep2[0],
                        "formula": comp,
                        "separated_by": "measured connectivity",
                        "ring": ring, "ring_shape": shape,
                        "basis": (f"the model carries "
                                  f"{sig['gem_dimethyl']} gem-dimethyl "
                                  f"carbon(s) and {keep2[0]} is the only "
                                  f"remaining candidate that does")}
            if keep2:
                by_formula = keep2
    for closed, open_ in RING_PAIRS:
        if set(by_formula) == {closed, open_}:
            pick = open_ if ring["acylated"] else closed
            return {"decided": True, "found": True, "code": pick,
                    "formula": comp, "separated_by": "ring state",
                    "ring": ring,
                    "basis": (f"{closed} and {open_} share the composition "
                              f"{_fmt(comp)} and differ only in ring "
                              f"state. {ring['reading']}"),
                    "what_this_does_not_establish": (
                        "that the modelled geometry is correct, only "
                        "which component the model is of")}
    # Stereochemistry, where composition and topology leave a tie.
    #
    # Two epimers of one molecule are identical in composition and in
    # the topology signature, so everything above returns them as a
    # tie: two components with one formula over the same heavy atoms and
    # the same connectivity, named `(2R,4S)` and `(2S,4S)`, for example.
    #
    # The centre is measured, not taken from the name. An IUPAC name's
    # locants are not a dictionary's atom labels: for such a pair the
    # atom a dictionary labels `C2` can be a planar carbon whose signed
    # volume is near zero in both libraries. The distinguishing centre is
    # therefore found as the atom whose signed volume has opposite
    # sign in the candidates' own ideal coordinates, which needs no
    # name parsing and no numbering map.
    #
    # It decides only on an unambiguous reading: exactly one such
    # centre, present in the model with all three neighbours, and both
    # library magnitudes clear of planarity. Anything else stays
    # undecided with the reason, because a near-planar centre or a
    # missing neighbour cannot carry the assignment.
    if len(by_formula) == 2:
        _st = _separate_by_chirality(model, chain, seqid, by_formula)
        if _st.get("decided"):
            return {"decided": True, "found": True, "code": _st["code"],
                    "formula": comp, "separated_by": "chirality",
                    "ring": ring, "chirality": _st,
                    "basis": _st["basis"],
                    "what_this_does_not_establish": (
                        "that the modelled geometry is correct, only "
                        "which component the model is of. The centre "
                        "was measured from the deposited coordinates "
                        "against each candidate's own ideal "
                        "coordinates")}
        _why_st = _st.get("why")
    else:
        _why_st = None
    return {"decided": False, "found": True, "formula": comp,
            "candidates": by_formula, "ring": ring,
            "chirality": _st if len(by_formula) == 2 else None,
            "why": (f"{len(by_formula)} candidates share the modelled "
                    f"composition ({by_formula}) and they are not a known "
                    f"ring-state pair, so nothing here separates them"
                    + (f". Chirality was tried: {_why_st}"
                       if _why_st else ""))}


#: A signed volume below this is read as planar and cannot carry a
#: chirality assignment. The measured epimer pair sits at |3.17| and
#: |3.18| in their own ideal coordinates, and the carboxylate carbon
#: that an IUPAC locant points at sits at |0.001|, so the two
#: populations are three orders of magnitude apart and this bar lies
#: well clear of both.
CHIRAL_VOLUME_FLOOR = 0.5


def _signed_volume(c, a, b, d) -> float:
    """The signed volume of three substituent vectors about `c`.

    Its sign is the handedness. Its magnitude is not a chirality
    measure and is used here only to refuse a near-planar centre.
    """
    v = [[x[i] - c[i] for i in range(3)] for x in (a, b, d)]
    cx = v[1][1] * v[2][2] - v[1][2] * v[2][1]
    cy = v[1][2] * v[2][0] - v[1][0] * v[2][2]
    cz = v[1][0] * v[2][1] - v[1][1] * v[2][0]
    return v[0][0] * cx + v[0][1] * cy + v[0][2] * cz


def _library_ideal(code):
    """Heavy-atom ideal coordinates and bonds, from the block holding them.

    The block is selected by content, not by order. A monomer file's
    first block can hold only `_chem_comp`, with the coordinates in a
    later block of the same file.
    """
    import gemmi
    c = (code or "").strip().upper()
    if not c:
        return {}, []
    for _, root in _library_roots():
        f = _library_file(root, c)
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            rows = b.find("_chem_comp_atom.",
                          ["atom_id", "type_symbol", "x", "y", "z"])
            if not len(rows):
                continue
            pos = {}
            for r in rows:
                n = _cif_text(r[0])
                if _cif_text(r[1]).upper() == "H":
                    continue
                try:
                    pos[n] = (float(r[2]), float(r[3]), float(r[4]))
                except (ValueError, IndexError):
                    continue
            if not pos:
                continue
            bonds = [(_cif_text(r[0]), _cif_text(r[1]))
                     for r in b.find("_chem_comp_bond.",
                                     ["atom_id_1", "atom_id_2"])]
            return pos, bonds
    return {}, []


def _modelled_positions(model, chain, seqid):
    """Heavy-atom coordinates of one modelled instance.

    Matched on chain and sequence number only. The component code is
    the quantity being decided, and the caller holds candidate codes
    that the model does not necessarily carry.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    want = str(seqid)
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if str(r.seqid.num) != want:
                continue
            out = {}
            for a in r:
                if a.element.name == "H":
                    continue
                out[a.name] = (a.pos.x, a.pos.y, a.pos.z)
            if out:
                return out
    return {}


def _heavy_neighbours(bonds, atom, have):
    return sorted({y if x == atom else x for x, y in bonds
                   if atom in (x, y)} & set(have))


def _separate_by_chirality(model, chain, seqid, candidates):
    """Decide between two candidates by a measured stereocentre.

    The centre is found by measurement. The distinguishing atom is the
    one whose signed volume has opposite sign in the two candidates'
    own ideal coordinates. A chemical name's locants are not a
    dictionary's atom labels and are not used: for one measured pair
    the atom labelled `C2` is a planar carboxylate carbon.

    The result is undecided, with the reason, where ideal coordinates
    are missing for a candidate, where there is no such centre or more
    than one, where the model does not carry the centre with all three
    neighbours, or where the modelled volume is inside
    `CHIRAL_VOLUME_FLOOR`. A centre whose volume is inside that floor
    in either library is not counted as distinguishing.
    """
    a_code, b_code = sorted(candidates)[:2]
    a_pos, a_bonds = _library_ideal(a_code)
    b_pos, b_bonds = _library_ideal(b_code)
    if not a_pos or not b_pos:
        return {"decided": False,
                "why": (f"ideal coordinates are not available for "
                        f"{a_code if not a_pos else b_code}, so no "
                        f"centre could be compared")}

    common = sorted(set(a_pos) & set(b_pos))
    centres = []
    for at in common:
        nb = _heavy_neighbours(a_bonds, at, common)
        if len(nb) < 3:
            continue
        use = nb[:3]
        va = _signed_volume(a_pos[at], *[a_pos[n] for n in use])
        vb = _signed_volume(b_pos[at], *[b_pos[n] for n in use])
        if (abs(va) < CHIRAL_VOLUME_FLOOR
                or abs(vb) < CHIRAL_VOLUME_FLOOR):
            continue
        if (va > 0) != (vb > 0):
            centres.append((at, use, va, vb))

    if len(centres) != 1:
        return {"decided": False, "n_centres": len(centres),
                "centres": [c[0] for c in centres],
                "why": (f"{len(centres)} centre(s) distinguish {a_code} "
                        f"from {b_code} in their ideal coordinates"
                        + (": exactly one is required, because two "
                           "centres can disagree and nothing here "
                           "would arbitrate"
                           if len(centres) > 1 else
                           ", so they do not differ in a handedness "
                           "this measurement can read"))}

    at, use, va, vb = centres[0]
    mpos = _modelled_positions(model, chain, seqid)
    missing = [n for n in [at] + list(use) if n not in mpos]
    if missing:
        return {"decided": False, "centre": at,
                "why": (f"the distinguishing centre is {at} and the "
                        f"model does not carry {', '.join(missing)}, so "
                        f"its handedness cannot be measured")}

    mv = _signed_volume(mpos[at], *[mpos[n] for n in use])
    if abs(mv) < CHIRAL_VOLUME_FLOOR:
        return {"decided": False, "centre": at, "model_volume": mv,
                "why": (f"the modelled centre {at} is planar within "
                        f"{CHIRAL_VOLUME_FLOOR} ({mv:+.3f}), so the "
                        f"model does not express a handedness here")}

    pick = a_code if (mv > 0) == (va > 0) else b_code
    return {"decided": True, "code": pick, "centre": at,
            "neighbours": list(use),
            "volumes": {a_code: va, b_code: vb, "model": mv},
            "basis": (f"{a_code} and {b_code} share the modelled "
                      f"composition and connectivity and differ in "
                      f"handedness at {at} alone, whose three heavy "
                      f"neighbours are {', '.join(use)}. The signed "
                      f"volume there is {va:+.3f} in {a_code}'s ideal "
                      f"coordinates, {vb:+.3f} in {b_code}'s, and "
                      f"{mv:+.3f} in this model, which matches "
                      f"{pick}. The centre was found by measurement "
                      f"rather than from either name's locants")}


def _fmt(d) -> str:
    return " ".join(f"{k}{v}" for k, v in sorted(d.items()))


def identify_for_policy(model: str, chain: str, seqid, code: str,
                        **kwargs) -> dict:
    """The entry point the decision policy calls. Measures only.

    Returns the identification for one modelled instance, with the
    evidence, in the shape the driver records. It writes nothing and
    moves no atom: changing a component code is a claim about what the
    molecule is, and that decision belongs to the depositor. This
    function supplies the measurement the decision needs.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    want = str(seqid)
    names = None
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name == code and str(r.seqid.num) == want:
                names = [a.name for a in r if a.element.name != "H"]
                break
        if names:
            break
    if names is None:
        # An instance that is not found is reported as not found, with
        # `found` False, so that the result is not read as a
        # measurement of the molecule.
        return {"decided": False, "found": False,
                "why": (f"no residue {code} numbered {want} was found in "
                        f"chain {chain or 'any'}, so nothing was "
                        f"compared. This is not a statement about the "
                        f"component.")}
    cands = list(kwargs.get("candidates") or ())
    if not cands:
        cands = candidates_from_ccd(len(names))
    # The full resolution is run, not the name set alone. Names say
    # which dictionary they came from, which is not always the compound
    # that was modelled. The composition decides the compound and the
    # measured ring state decides the form. The name-set result is
    # added when the resolution is undecided.
    res = resolve_component(model, chain, seqid, code,
                            candidates=tuple(cands) + (code,))
    if not res.get("decided"):
        res["by_name_set"] = identify(names, code,
                                      extra_candidates=tuple(cands) + (code,))
    res["found"] = True
    res["n_modelled_atoms"] = len(names)
    res["chain"] = chain
    res["seqid"] = want
    return res


def advise(model, structure_factors=None, *, apply_to=None,
           supplied: dict | None = None,
           read_elsewhere: dict | None = None,
           names: dict | None = None) -> dict:
    """Identify every modelled component and propose the corrections.

    The user-facing entry point. It walks the model, resolves each
    component of four or more heavy atoms that is not a standard
    polymer residue or water against the libraries
    (`resolve_component`), and returns the operations that would
    correct the ones whose code is not the modelled compound.

    `supplied` maps `chain/seqid` to a CCD code the user states the
    component is. Such a component is not identified: its code is taken
    as given, a code change is proposed where it differs from the file's,
    and its hand is compared with that code.

    `read_elsewhere` maps `chain/seqid` to the reason a component is read
    by another step, such as a name the user gave it
    (`ligand.by_name`). Such a component is neither identified nor
    proposed for, and is listed under `read_elsewhere` with the reason.

    `names` maps `chain/seqid` to the name a component is known by. Those
    components are resolved by name first (`ligand.by_name`) and recoded
    where `ligand.by_name.run` writes the recode; a named component is
    not identified here whatever the outcome, and every other component
    is. The name record is returned under `by_name`.

    Every component's stereochemistry is read as well (`stereo.assess`):
    the model's hand at each centre against the dictionary, and where they
    differ, the dictionary's stereoisomers with the same connectivity and
    how far each is from the model. It is reported and never blocks.

    `apply_to` writes a corrected copy to that directory and returns
    its path. The supplied file is never modified. With `apply_to`
    unset nothing is written and the proposal is returned alone,
    because changing what a structure says it contains is the
    depositor's decision. `structure_factors` is accepted and not read.

    A component code that is not the modelled compound has three
    consequences: the archive records the wrong chemistry, REFMAC
    refuses the file with a library name clash so the structure cannot
    be refined, and a paired refinement comparison cannot run.

    A code is proposed only where the evidence separates it from every
    other candidate. Two candidates that differ only in stereochemistry
    are decided by the handedness of the one centre that distinguishes
    them, where that centre can be measured in the model
    (`_separate_by_chirality`). Otherwise no code is proposed or
    applied. The remaining candidates are returned under `undecided`
    when the declared code is not among them, and the instance is not
    listed when it is.
    """
    if names:
        from . import by_name as _by_name
        return _by_name.identify_with_names(
            model, apply_to, codes=supplied, names=names,
            read_elsewhere=read_elsewhere)
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    seen, proposals, settled, unsettled = set(), [], [], []
    stereochemistry, given, elsewhere = [], [], []
    from . import stereo as _stereo

    def _hand(chain, seqid, code, named=None):
        try:
            stereochemistry.append(_stereo.assess(
                model, chain, seqid, code, supplied=named))
        except Exception as exc:                              # noqa: BLE001
            stereochemistry.append({
                "where": f"{chain}/{seqid}", "code": code, "assessed": False,
                "why": (f"the stereochemistry could not be read: "
                        f"{type(exc).__name__}: {exc}")})
    for ch in st[0]:
        for r in ch:
            key = (ch.name, r.seqid.num, r.name)
            if r.name in ("HOH", "WAT") or key in seen:
                continue
            seen.add(key)
            # Standard polymer residues and water are skipped. Other
            # components share their composition (`0XC` and `4CS` share
            # lysine's), and listing those as candidates would not be
            # a finding.
            info = gemmi.find_tabulated_residue(r.name)
            if info and (info.is_amino_acid() or info.is_nucleic_acid()
                         or info.is_water()):
                continue
            heavy = [a for a in r if a.element.name != "H"]
            if len(heavy) < 4:
                continue                      # ions and tiny solvent
            _why = (read_elsewhere or {}).get(f"{ch.name}/{r.seqid.num}")
            if _why:
                elsewhere.append({"chain": ch.name, "seqid": r.seqid.num,
                                  "declared": r.name, "why": _why})
                continue
            # THE USER NAMED IT: used as given, and not identified.
            _named = (supplied or {}).get(f"{ch.name}/{r.seqid.num}")
            if _named:
                _named = str(_named).strip().upper()
                given.append({"chain": ch.name, "seqid": r.seqid.num,
                              "declared": r.name, "named": _named})
                if _named != r.name:
                    proposals.append({
                        "op": "set_code", "chain": ch.name,
                        "seqid": r.seqid.num, "from": r.name, "to": _named,
                        "separated_by": "named by the user",
                        "basis": "the user's statement of the compound"})
                    settled.append(key)
                _hand(ch.name, r.seqid.num, r.name, _named)
                continue
            _hand(ch.name, r.seqid.num, r.name)
            res = resolve_component(model, ch.name, r.seqid.num, r.name)
            if not res.get("found"):
                continue
            # ONE CENTRE DOES NOT DECIDE A STEREOISOMER. Where the code
            # was chosen by the hand at one centre, it is proposed only if
            # the model is exactly that stereoisomer at every centre.
            _h = stereochemistry[-1] if stereochemistry else {}
            if (res.get("decided") and res["code"] != r.name
                    and res.get("separated_by") == "chirality"
                    and _h.get("assessed")
                    and res["code"] not in (
                        _h.get("modelled_stereoisomer_in_the_dictionary")
                        or [])):
                unsettled.append({
                    "chain": ch.name, "seqid": r.seqid.num,
                    "declared": r.name,
                    "candidates": [x["code"] for x in _h.get(
                        "stereoisomers_in_the_dictionary") or []],
                    "why": ("the hand at one centre separated "
                            f"{res['code']} from {r.name}, and at every "
                            "centre the model is neither: "
                            + str(_h.get("reading") or ""))})
                continue
            if res.get("decided") and res["code"] != r.name:
                proposals.append({
                    "op": "set_code", "chain": ch.name,
                    "seqid": r.seqid.num, "from": r.name,
                    "to": res["code"],
                    "separated_by": res.get("separated_by"),
                    "basis": res.get("basis"),
                })
                settled.append(key)
            elif (not res.get("decided") and res.get("candidates")
                  and r.name not in res["candidates"]):
                # An instance is listed as undecided only when the
                # declared code is not among the remaining candidates.
                # Where it is among them, the evidence is consistent
                # with what the depositor wrote.
                unsettled.append({
                    "chain": ch.name, "seqid": r.seqid.num,
                    "declared": r.name, "candidates": res["candidates"],
                    "why": res.get("why"),
                })
    out = {"proposals": proposals, "undecided": unsettled,
           "stereochemistry": stereochemistry,
           "identity_supplied_by_the_user": given,
           "read_elsewhere": elsewhere,
           "model": str(model), "applied": None,
           "what_this_does_not_establish": (
               "that the modelled geometry is correct. It establishes "
               "which component the modelled atoms are of.")}
    if apply_to and proposals:
        from . import edit as _edit
        from .. import convert as _conv
        target = str(model)
        # The editor takes mmCIF only: its edits are row edits to
        # `_atom_site`, and a PDB written back through a parser loses
        # its header. A PDB model is therefore converted first by
        # `convert.to_mmcif`, which runs pdb_extract and carries the
        # depositor's own LINK records across rather than deriving
        # connectivity from distance.
        conv, _scratch = None, None
        if _conv.is_pdb_format(model):
            # The conversion is written to a separate scratch
            # directory, not to `apply_to`. The converted file is an
            # input to the edit, and the editor's guard refuses to
            # write where an input lives.
            _scratch = tempfile.mkdtemp(prefix="depverdict_identify_")
            conv = _conv.to_mmcif(model, out_dir=_scratch)
            if conv.get("converted"):
                target = conv["path"]
            else:
                out["applied"] = None
                out["not_applied_because"] = conv.get("reason")
                return out
        ops = recode_operations(model, proposals)
        if not ops:
            out["applied"] = None
            out["not_applied_because"] = (
                "no proposal could be mapped onto its component by "
                "connectivity, and a code set without the atom names is "
                "a file REFMAC still refuses")
            if _scratch:
                shutil.rmtree(_scratch, ignore_errors=True)
            return out
        try:
            res = _edit.apply(target, ops, str(apply_to))
        finally:
            # The converted copy is an input to the edit and nothing
            # else, so it is removed once the edit is written.
            if _scratch:
                shutil.rmtree(_scratch, ignore_errors=True)
        out["applied"] = res.get("xyzout") or res.get("output")
        if conv and conv.get("converted"):
            out["converted_first"] = conv["note"]
    return out


def recode_operations(model, proposals: list) -> list:
    """The ligand edit operations that recode each proposal.

    Each proposal is `{"chain", "seqid", "from", "to"}`. Each correction
    is two operations, `set_code` and `rename_atoms`: setting the code
    alone leaves REFMAC reporting a library name clash, because the
    modelled atom names are not the component's. The atom mapping is
    derived from the connectivity (`atom_mapping`).

    A proposal that cannot be mapped atom for atom contributes nothing
    and carries `not_applied_because`; one that can carries
    `atoms_renamed` and `symmetry_equivalent`. The operations go to
    `ligand.edit.apply`, which keeps `_chem_comp`,
    `_pdbx_entity_nonpoly` and the `_struct_conn` rows naming the
    component consistent with the new code.
    """
    ops = []
    for q in proposals:
        m = atom_mapping(model, q["chain"], q["seqid"], q["from"], q["to"])
        if not m.get("mapped"):
            q["not_applied_because"] = m.get("why")
            continue
        # `code` on the `set_code` operation is the old code and is
        # required. The editor keys the `_chem_comp` synchronisation on
        # it, so without it `_atom_site` would carry the new component
        # while `_chem_comp` still declared the old one, and the
        # deposition check would report a modelled component with no
        # `_chem_comp` row.
        ops.append({"op": "set_code", "chain": q["chain"],
                    "seqid": q["seqid"], "code": q["from"], "to": q["to"]})
        ops.append({"op": "rename_atoms", "chain": q["chain"],
                    "seqid": q["seqid"], "code": q["to"],
                    "mapping": m["mapping"]})
        q["atoms_renamed"] = m["n_atoms"]
        q["symmetry_equivalent"] = m["symmetry_equivalent"]
    return ops


#: The CCD release status of a component that can be written as a
#: recode target. Any other status (OBS, WDRN, HOLD, HPUB) or none is
#: never a target: the archive does not accept a new deposition of it.
CURRENT_RELEASE_STATUS = "REL"

#: What a recode before the baseline rests on, stated once for the
#: record and the documentation.
EXACT_MATCH_RULE = (
    "a component is recoded only where its modelled coordinates are one "
    "dictionary stereoisomer exactly: the InChIKey computed from the "
    "coordinates on the dictionary's graph equals the key the CCD states "
    "for that code, no declared centre is planar in the model, and the "
    "code is a different one whose CCD release status is "
    f"{CURRENT_RELEASE_STATUS}. A component the user named is compared "
    "with the named code only, by the same test, and nothing is "
    "searched. Every other reading is recorded and nothing is written "
    "for it")


def release_status(code: str) -> str | None:
    """The CCD's `pdbx_release_status` for `code`, upper case.

    None where the CCD here does not hold the code, and an empty string
    where it holds the code and states no status.
    """
    from . import ccd as _ccdmod
    c = _ccdmod.shared()
    code = (code or "").strip().upper()
    if not code or code not in c:
        return None
    comp = c.get(code)
    return str(getattr(comp, "release_status", "") or "").strip().upper()


def _exact_target(h: dict, named: str | None) -> tuple:
    """`(target or None, why)` for one component's stereo reading `h`.

    `h` is `stereo.assess` on the component, with `supplied=named` where
    the user named it. The target is a code the component is exactly,
    under `EXACT_MATCH_RULE`; `why` says why it is, or why there is none.
    """
    from . import stereo as _stereo
    code = h.get("code") or ""
    if not h.get("assessed"):
        return None, (f"the hand could not be read, so no stereoisomer was "
                      f"matched: {h.get('why')}")
    planar = h.get("planar_in_model") or []
    if planar:
        return None, (f"the model is planar at {', '.join(planar)}, so it "
                      f"is not exactly any stereoisomer there")
    if named:
        km = h.get("model_inchikey")
        kn = _stereo.ccd_inchikey(named)
        status = release_status(named)
        if named == code:
            return None, (f"the named code is the code the model carries"
                          + ("" if not h.get("differ_at") else
                             f", and the model's hand differs from it at "
                             f"{', '.join(h['differ_at'])}"))
        if h.get("differ_at"):
            return None, (f"the model's hand differs from {named}, the "
                          f"code named for it, at "
                          f"{', '.join(h['differ_at'])}, so it is not "
                          f"{named} as built")
        if not kn or km != kn:
            return None, (f"the InChIKey of the coordinates on {named}'s "
                          f"graph ({km}) is not the key the CCD states for "
                          f"{named} ({kn}), so the model is not {named} "
                          f"exactly")
        if status != CURRENT_RELEASE_STATUS:
            return None, (f"{named} has CCD release status "
                          f"{status or 'unstated'}, and only a "
                          f"{CURRENT_RELEASE_STATUS} code is written")
        return named, (f"the model is {named}, the code named for it, at "
                       f"every centre ({h.get('n_centres')} judged), and "
                       f"its InChIKey is the one the CCD states for "
                       f"{named}")
    if not h.get("differ_at"):
        return None, (f"the model's hand agrees with {code} at every "
                      f"judged centre ({h.get('n_centres')})"
                      if h.get("n_centres") else
                      f"{code} declares no stereocentre the model lets "
                      f"be judged")
    exact = [x for x in (h.get("modelled_stereoisomer_in_the_dictionary")
                         or []) if x != code]
    current = [x for x in exact
               if release_status(x) == CURRENT_RELEASE_STATUS]
    other = [f"{x} ({release_status(x) or 'unstated'})" for x in exact
             if x not in current]
    if len(current) == 1:
        return current[0], (
            f"the model's hand differs from {code} at "
            f"{', '.join(h['differ_at'])}, and the modelled stereoisomer is "
            f"{current[0]} in the dictionary at every centre")
    if len(current) > 1:
        return None, (f"the modelled stereoisomer is each of "
                      f"{', '.join(current)} in the dictionary, so which "
                      f"code is meant is not decided by the coordinates")
    return None, ((f"the modelled stereoisomer is only "
                   f"{', '.join(other)} in the dictionary, and a code that "
                   f"is not {CURRENT_RELEASE_STATUS} is never written. "
                   if other else "")
                  + (h.get("reading") or
                     f"no component in the dictionary is the modelled "
                     f"stereoisomer"))


def identify_and_recode(model: str, out_dir=None, *,
                        supplied: dict | None = None,
                        withhold: str = "",
                        read_elsewhere: dict | None = None) -> dict:
    """Identify every component, and recode one only on an exact match.

    The reading is `advise`'s, the identification `--identify` and the
    server's `identify_components` run: each component of four or more
    heavy atoms that is not water or a standard polymer residue, its
    composition and its hand at every stereocentre (`stereo.assess`).
    `supplied` maps `chain/seqid` to a code the user names, and such a
    component is compared with that code and not searched.
    `read_elsewhere` maps `chain/seqid` to the reason another step reads
    a component, such as a name the user gave it (`ligand.by_name`); such
    a component is neither identified nor recoded here, and is listed
    under `read_elsewhere`.

    A component is recoded under `EXACT_MATCH_RULE` and no other: a
    code `advise` proposes from composition or atom names is recorded
    under `proposals_not_written`, because a code the coordinates do not
    fix at every centre is a claim about the compound that is the
    depositor's. The recode goes through `recode_operations` and
    `ligand.edit.apply`, so `_chem_comp` and the link records naming the
    component follow the code. Nothing is moved.

    The model is mmCIF where a recode is to be written, since the editor
    edits `_atom_site` rows. A copy is written into `out_dir` and the
    supplied file is never modified. With `out_dir` None, or with
    `withhold` stating a reason, nothing is written and each warranted
    recode is recorded as such with the reason.

    Returns one row per component read: where, the code, the code the
    user named, the reading, the code it is exactly (`recode_warranted_to`),
    whether it was recoded, and why or why not. `working_model` is the
    recoded copy where one was written and the input otherwise.

    ON NOTHING: a model with no component this reads returns an empty
    `components` list and the input as `working_model`; that says no
    component was read, not that every component was checked.
    """
    reading = advise(model, supplied=supplied, read_elsewhere=read_elsewhere)
    named_at = {f"{g['chain']}/{g['seqid']}": g["named"]
                for g in reading.get("identity_supplied_by_the_user") or []}
    rows, proposals = [], []
    for h in reading.get("stereochemistry") or []:
        where = str(h.get("where") or "")
        chain, _, seqid = where.partition("/")
        named = named_at.get(where)
        target, why = _exact_target(h, named)
        row = {"where": where, "code": h.get("code"),
               "identity_named_by_the_user": named,
               "compared_with": h.get("compared_with"),
               "assessed": bool(h.get("assessed")),
               "differ_at": list(h.get("differ_at") or []),
               "planar_in_model": list(h.get("planar_in_model") or []),
               "modelled_stereoisomer_in_the_dictionary":
                   h.get("modelled_stereoisomer_in_the_dictionary"),
               "model_inchikey": h.get("model_inchikey"),
               "reading": (h.get("reading") or h.get("planar_reading")
                           or h.get("why")),
               "recode_warranted_to": target,
               "recoded": False, "recoded_to": None, "why": why}
        if named and named != h.get("code") and not target:
            row["for_the_depositor"] = (
                f"{where} was named as {named} and is not recoded to it: "
                f"{why}. The run's hand question compares it with "
                f"{named}.")
        rows.append(row)
        if target:
            proposals.append({"chain": chain, "seqid": int(seqid),
                              "from": h.get("code"), "to": target,
                              "row": row})
    out = {"ran": True, "model": str(model), "working_model": str(model),
           "written": None, "edit_record": None,
           "rule": EXACT_MATCH_RULE, "components": rows, "recoded": [],
           "proposals_not_written": [
               {k: q.get(k) for k in ("chain", "seqid", "from", "to",
                                      "separated_by", "basis")}
               for q in reading.get("proposals") or []],
           "undecided": reading.get("undecided") or [],
           "read_elsewhere": reading.get("read_elsewhere") or [],
           "not_read_here": (
               "water, standard polymer residues and components of fewer "
               "than four heavy atoms, which carry no stereocentre this "
               "rule could match"),
           "what_this_does_not_establish": (
               "which hand is right, or that the recoded component fits "
               "the density. A recode states which dictionary component "
               "the modelled atoms already are; it moves nothing and "
               "fits nothing")}
    if not proposals:
        return out
    why_not = withhold or ("" if out_dir else
                           "no output directory was given, so nothing "
                           "was written")
    if why_not:
        for q in proposals:
            q["row"]["why"] += f". Not written: {why_not}"
        return out
    ops = recode_operations(model, proposals)
    for q in proposals:
        if q.get("not_applied_because"):
            q["row"]["why"] += (f". Not written: the atoms could not be "
                                f"mapped onto {q['to']} by connectivity: "
                                f"{q['not_applied_because']}")
    if not ops:
        return out
    from . import edit as _edit
    try:
        rec = _edit.apply(str(model), ops, str(out_dir))
    except Exception as exc:                                  # noqa: BLE001
        for q in proposals:
            if not q.get("not_applied_because"):
                q["row"]["why"] += (f". Not written: the ligand edit "
                                    f"refused it: {type(exc).__name__}: "
                                    f"{exc}")
        return out
    out["written"] = out["working_model"] = rec["output"]
    out["edit_record"] = rec.get("record")
    for q in proposals:
        if q.get("not_applied_because"):
            continue
        q["row"]["recoded"] = True
        q["row"]["recoded_to"] = q["to"]
        q["row"]["atoms_renamed"] = q.get("atoms_renamed")
        out["recoded"].append({"where": q["row"]["where"],
                               "from": q["from"], "to": q["to"]})
    return out


def _library_elements(code) -> dict | None:
    """Atom name to element for a library component, heavy atoms only."""
    import gemmi
    c = (code or "").strip().upper()
    for _, root in _library_roots():
        f = _library_file(root, c) if c else None
        if f is None:
            continue
        try:
            doc = gemmi.cif.read(str(f))
        except Exception:                                     # noqa: BLE001
            continue
        for b in doc:
            at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
            if len(at):
                return {_cif_text(r[0]): _cif_text(r[1]).upper()
                        for r in at
                        if _cif_text(r[1]).upper() != "H"}
    return None


def _connectivity_labels(atoms: dict, bonds, rounds: int = 6) -> dict:
    """A label per atom from its element and its neighbourhood.

    `atoms` is `{name: element}`. Each round appends to an atom's label
    the sorted labels of its bonded neighbours, so after a few rounds
    two atoms share a label only where the molecule's own connectivity
    cannot tell them apart. The label says which atoms may correspond
    between two descriptions of one molecule, and nothing more.
    """
    import collections
    adj = collections.defaultdict(list)
    for a, b in bonds:
        adj[a].append(b)
        adj[b].append(a)
    lab = dict(atoms)
    for _ in range(rounds):
        lab = {k: lab[k] + "|" + ",".join(sorted(lab[n] for n in adj[k]))
               for k in atoms}
    return lab


#: The most assignments the mapping search tries before it stops and
#: reports that it did. The label refinement leaves a handful of
#: interchangeable atoms on a drug-sized molecule, so a typical search
#: ends in tens of steps. The limit bounds a highly symmetric molecule.
MAPPING_SEARCH_LIMIT = 200000


def _bond_consistent_assignment(ml: dict, ll: dict, mb, lb) -> tuple:
    """`(mapping, why)`: model atoms onto library atoms, every bond kept.

    The labels say which atoms may correspond. They do not say which
    do. Atoms the refinement cannot tell apart are interchangeable one
    class at a time, and not independently across classes: the two
    ortho carbons of a phenyl are one class and the two meta carbons
    another, and each ortho is bonded to one particular meta. Taking
    the first free candidate in each class would pair an ortho with
    the wrong meta about half the time, depending only on the order
    the atoms are written in, and would name an atom as bonded to one
    that sits across the ring.

    The assignment is therefore searched: each model atom takes a
    library atom of its own label whose bonds to the atoms already
    assigned are bonds the library has, and a choice that cannot be
    completed is undone. Atoms are taken in an order that keeps each
    new one bonded to an earlier one where the molecule allows, so a
    wrong choice is found at the next atom and not at the end.

    Returns `(None, reason)` where no such assignment exists or the
    search limit is reached, and never a partial one.
    """
    import collections
    lib_bonds = {frozenset(b) for b in lb}
    adj = collections.defaultdict(set)
    for a, b in mb:
        adj[a].add(b)
        adj[b].add(a)
    by_lab = collections.defaultdict(list)
    for name, lab in ll.items():
        by_lab[lab].append(name)
    for name, lab in ml.items():
        if lab not in by_lab:
            return None, (f"atom {name} of the model has no counterpart: "
                          f"the connectivity differs, so this is not a "
                          f"rename")
    # Most constrained first, then outward through the bonds.
    names = sorted(ml, key=lambda n: (len(by_lab[ml[n]]), n))
    order, seen = [], set()
    for start in names:
        if start in seen:
            continue
        queue = [start]
        seen.add(start)
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for nxt in sorted(adj[cur],
                              key=lambda n: (len(by_lab[ml[n]]), n)):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    mapping: dict = {}
    used: set = set()
    steps = [0]

    def place(i: int) -> bool:
        if i == len(order):
            return True
        a = order[i]
        for cand in by_lab[ml[a]]:
            if cand in used:
                continue
            steps[0] += 1
            if steps[0] > MAPPING_SEARCH_LIMIT:
                return False
            if any(n in mapping
                   and frozenset((cand, mapping[n])) not in lib_bonds
                   for n in adj[a]):
                continue
            mapping[a] = cand
            used.add(cand)
            if place(i + 1):
                return True
            del mapping[a]
            used.discard(cand)
        return False

    ok = place(0)
    if steps[0] > MAPPING_SEARCH_LIMIT:
        return None, (f"the search for a mapping that keeps every bond "
                      f"reached its limit of {MAPPING_SEARCH_LIMIT} "
                      f"assignments without finishing, so no rename is "
                      f"proposed")
    if not ok:
        return None, ("no assignment of the model's atoms keeps every "
                      "bond, so the two are not the same molecule and "
                      "this is not a rename")
    return mapping, ""


def atom_mapping(model, chain, seqid, code, target) -> dict:
    """Map the model's atom names onto `target`'s, by connectivity.

    Names cannot supply the mapping. Atom names can coincide with a
    dictionary's as strings while labelling different atoms: a model of
    one compound can match a related compound's name set in full and
    share only a third of its bonds. Setting the component code
    without renaming the atoms leaves REFMAC reporting a library name
    clash, so the structure still cannot be refined.

    The mapping is a graph isomorphism. Atoms are labelled by element
    and neighbourhood, then assigned so that every bond is kept
    (`_bond_consistent_assignment`). Where the labels leave atoms
    indistinguishable, as for the two methyls of a gem-dimethyl or the
    ortho pair of a phenyl, they are interchangeable by construction
    and either assignment is correct.

    No partial map is returned. A rename that covers some atoms and
    not others would produce a file that is neither the depositor's
    nor the dictionary's.
    """
    import collections

    def refine(atoms, bonds, rounds=6):
        adj = collections.defaultdict(list)
        for a, b in bonds:
            adj[a].append(b)
            adj[b].append(a)
        lab = dict(atoms)
        for _ in range(rounds):
            lab = {k: lab[k] + "|" + ",".join(sorted(lab[n] for n in adj[k]))
                   for k in atoms}
        return lab

    mn, mb = _model_bonds(model, chain, seqid, code)
    if not mn:
        return {"mapped": False,
                "why": f"no {code} numbered {seqid} in chain {chain}"}
    import gemmi
    st = gemmi.read_structure(str(model))
    mel = None
    for ch in st[0]:
        if chain and ch.name != chain:
            continue
        for r in ch:
            if r.name == code and str(r.seqid.num) == str(seqid):
                mel = {a.name: a.element.name.upper() for a in r
                       if a.element.name != "H"}
                break
        if mel:
            break
    lel = _library_elements(target)
    ln, lb = _library_bonds(target)
    if not mel or not lel or ln is None:
        return {"mapped": False,
                "why": f"no dictionary connectivity for {target}"}
    if len(mel) != len(lel):
        return {"mapped": False,
                "why": (f"the model has {len(mel)} heavy atoms and "
                        f"{target} defines {len(lel)}; a rename cannot "
                        f"reconcile a different atom count")}

    ml, ll = _connectivity_labels(mel, mb), _connectivity_labels(lel, lb)
    mapping, why = _bond_consistent_assignment(ml, ll, mb, lb)
    if mapping is None:
        return {"mapped": False, "why": f"{why} ({target})"}
    # How many atoms had a choice: every member of a class but one.
    ambiguous = len(ml) - len(set(ml.values()))
    if len(set(mapping.values())) != len(mapping):
        return {"mapped": False,
                "why": "the mapping is not one to one, so it is not a "
                       "rename"}
    # The result is checked before it is returned: under the mapping
    # every bond of the model is a bond of the library and every bond
    # of the library is reached. A mapping that fails this is not
    # returned, because a rename built on it would name atoms as
    # bonded that are not.
    carried = {frozenset((mapping[a], mapping[b])) for a, b in mb}
    wanted = {frozenset(b) for b in lb}
    if carried != wanted:
        return {"mapped": False,
                "why": (f"the mapping found does not carry the model's "
                        f"bonds onto {target}'s: "
                        f"{len(carried - wanted)} model bond(s) land on "
                        f"no library bond and {len(wanted - carried)} "
                        f"library bond(s) are not reached. No rename is "
                        f"proposed")}
    return {"mapped": True, "mapping": mapping, "target": target,
            "n_atoms": len(mapping),
            "symmetry_equivalent": ambiguous,
            "note": (f"{len(mapping)} atom(s) mapped onto {target} by "
                     f"connectivity. {ambiguous} were interchangeable by "
                     f"symmetry, where either assignment is correct.")}
