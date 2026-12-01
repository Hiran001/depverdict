#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Per-atom evidence for a side chain, and the truncation a depositor may ask for.

A side chain whose outer atoms are not supported by the map has three
treatments, and they make different claims:

  * **truncate** it to its last ordered atom, which claims the missing
    atoms were not observed. SEQRES is unchanged and the residue stays in
    the sequence, modelled in part. It is not reversed by the next
    refinement.
  * **set the occupancy to zero**, which claims the atoms are there and
    contribute nothing measurable at this resolution.
  * **leave it at full length at a high B factor**, which claims the atoms
    are mobile rather than absent.

The map does not choose between those. This module measures and the
depositor decides: `evidence()` returns observations and a recommendation
derived from them, and `truncate()` acts only when told exactly what to
remove.

The evidence is a per-atom profile rather than a minimum. A minimum is a
summary statistic over a set, and where the density stops is a question
about order. One glutamate, the negative control in
`tests/test_sidechain_evidence.py`, shows the difference: in bond order
from CB outward its 2mFo-DFc values do not fall, `OE1`, one of the two
outermost atoms, is the strongest in the side chain, and `OE2`, the
other, reads below zero.

The minimum, below zero at `OE2`, suggests a truncation candidate, and the
profile shows there is no truncation point. The profile is therefore
returned in
bond order, unsorted and unsummarised, with `monotonic_outward` beside it,
so that a cut point is not read from a profile that does not decay.

Bond order comes from the library. The order is a breadth-first walk from
CB over the CCP4 monomer library's own `_chem_comp_bond` list for the
component, restricted to the heavy atoms the model carries. A per-residue
table held in code would be a second copy of the chemistry: the one in
`depverdict.diagnose.density` lists PRO as `CB-CG, CG-CD` and does not carry
the `CD-N` bond that closes its ring, because that bond ends on a
main-chain atom.

The pocket around each atom is reported as well, because a 2mFo-DFc peak at
a modelled atom says there is density there and does not say the density is
that atom's. `OE1` above sits within 4 A of an ordered tryptophan NE1, a
symmetry image of another glutamate's OE2 and a cryoprotectant molecule,
so its density may be ordered solvent the side chain was built into.
Every non-hydrogen atom within `POCKET_RADIUS` of
each side-chain atom is reported, symmetry images included, with the
partner's own B factor and occupancy.

Scope: nothing is refined, moved or rebuilt, and the choice between the
three treatments is not made here. `recommend()` and `plan_truncations()`
name candidate cut points and remove nothing. `truncate()` deletes exactly
the atoms beyond the cut point it is given, over the component's own bond
graph, and refuses everything else.
"""
from __future__ import annotations

import json

import gemmi

from .. import symmetry
from ..diagnose import density as D
from ..safety import ReadOnlyGuard, safe_destination
from . import fix as _fix
from . import library
from . import measure

#: The backbone, taken from `depverdict.diagnose.density` rather than copied,
#: so that "side chain" means the same thing in both modules. It is a
#: property of the polymer and not a per-residue-type table.
MAINCHAIN = D.MAINCHAIN

#: How far from each side-chain atom the pocket is reported. 4.0 A reaches
#: every hydrogen bond and every van der Waals contact that bears on
#: whether a peak belongs to the modelled atom or to something else; it is
#: wider than a clash radius because the question is occupancy of a site,
#: not a steric defect.
POCKET_RADIUS = 4.0

#: The smallest rise in support along the chain that this map can resolve.
#:
#: Derived from the two thresholds this package already uses rather than
#: chosen: half the span between `density.ORDERED` (1.2) and
#: `density.WEAK` (0.6), which is 0.30 sigma. The same number is the bar
#: `density_fit.MIN_GAIN_SIGMA` requires before a refit is worth making
#: and the fall `geometry.evidence.MAX_FALL_SIGMA` permits before support
#: is held to have dropped, both for the same reason: below it two sigma
#: values at one map and one resolution are not distinguishable, so a
#: smaller rise is not evidence that the profile fails to decay.
MONOTONIC_TOLERANCE = (D.ORDERED - D.WEAK) / 2.0


class SidechainError(ValueError):
    """Base for everything this module refuses."""


class TruncationRefused(SidechainError):
    """A truncation was asked for and not performed. Nothing was written."""


class RingClosesOnMainChain(TruncationRefused):
    """The side chain is a ring closing back on the main chain.

    There is no last ordered atom in a ring: removing any of its atoms
    leaves the remaining ones bonded to the backbone at one end and to
    nothing at the other, and breaks a bond the restraint library defines.
    The refusal is a property of the component's bond graph, which no
    density value bears on, so it is made before any map is read.
    """


class FragmentWouldBreak(TruncationRefused):
    """The removal would leave an atom bonded to nothing that stays.

    A truncated side chain has to be a connected fragment growing from the
    backbone, or the file describes atoms detached from the residue they
    are numbered in.

    The test is connectivity of what remains rather than terminality of
    what goes; `remainder_is_connected` gives the reason. With a cut point
    supplied as `keep_through` on a side chain that is intact from CB it
    does not fire, because the set `descendants` returns is the complement
    of what the backbone can still reach. It can fire where an inner atom
    is missing from the model, and it guards a removal set computed any
    other way. The predicate is exercised directly on a disconnecting
    removal in `tests/test_sidechain_evidence.py`.
    """


class AltlocAmbiguous(TruncationRefused):
    """The residue carries alternate conformations and none was named."""


class LibraryHasNoComponent(TruncationRefused):
    """The restraint library does not define this component.

    A lookup returning nothing is an error here and not a skip: without a
    bond list there is no bond order, no ring test and no connectivity
    test, so nothing about a proposed removal can be established.
    """


class EvidenceNotDeclared(TruncationRefused):
    """Atoms were to be deleted with no statement of what that rests on.

    Deleting an atom is a claim that it was not observed. Either the map
    this claim is made against is passed, so the evidence travels in the
    record, or the caller states in `without_density_because` that the
    decision was made on something else and accepts that the record will
    say the data was not consulted here.
    """


# ---------------------------------------------------------------- the graph

def _heavy_library_graph(comp_or_rt) -> dict:
    """{atom: set of bonded atoms} over the component's heavy atoms.

    The library's whole definition, not the modelled subset: the ring test
    below is a statement about the component, and a proline whose CD was
    never modelled still has a ring in its chemistry.

    Takes either a `gemmi.ChemComp` or its `.rt`. Given the ChemComp,
    hydrogen is excluded by element, which is exact. Given only the
    restraint table there are no elements to read, so names beginning H or
    D are excluded instead. The two agree on every component scanned in
    `tests/test_sidechain_evidence.py`. A component naming a heavy atom
    `D1` would be mis-sorted by the name rule, and that scan would show
    it.
    """
    rt = getattr(comp_or_rt, "rt", comp_or_rt)
    g = _fix.bond_graph(rt)
    atoms = getattr(comp_or_rt, "atoms", None)
    if atoms is not None:
        heavy = {a.id for a in atoms if a.el.name not in ("H", "D")}
        heavy &= set(g)
    else:
        heavy = {a for a in g if not a.upper().startswith(("H", "D"))}
    return {a: {b for b in g[a] if b in heavy} for a in heavy}


def ring_closes_on_main_chain(rt) -> dict:
    """Does a ring in this component join the side chain to the main chain?

    Derived from the bond list rather than from a list of names. A bond
    between a main-chain atom and a side-chain atom that is not a bridge
    lies on a cycle, and a cycle through that bond contains both a
    main-chain and a side-chain atom. `fix.fragment_beyond` returns None
    for exactly that case.

    Over the twenty standard amino acids plus thirty modified residues the
    CCP4 monomer library defines, this is true of four: `PRO`, `HYP`
    (4-hydroxyproline), `PCA` (pyroglutamate) and `DPR` (D-proline), each
    through the same two bonds `CA-CB` and `N-CD`. The scan is re-run by
    `tests/test_sidechain_evidence.py`, which checks the list against the
    library. `PYL` and `LLP` carry rings and are not in it, because their
    rings lie wholly inside the side chain, a distinction a list of names
    does not make.
    """
    g = _heavy_library_graph(rt)
    present = set(g)
    bonds = []
    for m in sorted(a for a in g if a in MAINCHAIN):
        for s in sorted(g[m]):
            if s in MAINCHAIN:
                continue
            if _fix.fragment_beyond(g, hinge=m, toward=s,
                                    present=present) is None:
                bonds.append(f"{m}-{s}")
    return {
        "ring": bool(bonds),
        "bonds_on_the_ring": bonds,
        "derived_from": "the component's _chem_comp_bond list",
        "why": (
            f"the bond(s) {', '.join(bonds)} join the main chain to the "
            f"side chain and lie on a cycle, so this side chain has no "
            f"outermost atom and nothing can be truncated from it"
            if bonds else
            "no main-chain to side-chain bond lies on a cycle, so the side "
            "chain hangs off the backbone and has outermost atoms"),
    }


def bond_order(rt, present: set) -> list:
    """[(atom, bonds from CB)] for the side chain, CB outward.

    Breadth-first from CB over the library's bonds, restricted to the
    heavy atoms in `present`, which is what the model carries. Atoms at
    one depth are ordered by name so the result does not depend on the
    file's row order or on a set's iteration order.

    An atom the model carries that is not reachable from CB through
    modelled side-chain atoms is appended with a depth of None. That
    happens when an inner atom is missing from the model, and reporting it
    as depth 0 or dropping it would both make a broken side chain look
    like an intact one.
    """
    g = _heavy_library_graph(rt)
    side = {a for a in present
            if a in g and a not in MAINCHAIN}
    out, seen = [], set()
    if "CB" in side:
        front, depth = ["CB"], 0
        seen = {"CB"}
        while front:
            for name in front:
                out.append((name, depth))
            nxt = []
            for name in front:
                for nb in sorted(g.get(name, ())):
                    if nb in side and nb not in seen:
                        seen.add(nb)
                        nxt.append(nb)
            front, depth = sorted(nxt), depth + 1
    for name in sorted(side - seen):
        out.append((name, None))
    return out


def descendants(rt, present: set, keep_through: str) -> set:
    """Side-chain atoms strictly beyond `keep_through`, away from CB.

    Every modelled side-chain atom whose every path to CB passes through
    `keep_through`. On a branched side chain that is the branch at
    `keep_through` and no other: keeping ILE through CG1 removes CD1 and
    keeps CG2, which hangs off CB by its own bond.

    Raises `RingClosesOnMainChain` on a component whose side chain is a
    ring closing on the main chain, because "beyond" is not defined there,
    and `TruncationRefused` when `keep_through` is not a modelled
    side-chain atom. A caller is expected to run
    `ring_closes_on_main_chain` first; the check here covers a caller that
    did not.
    """
    ring = ring_closes_on_main_chain(rt)
    if ring["ring"]:
        raise RingClosesOnMainChain(ring["why"])
    g = _heavy_library_graph(rt)
    side = {a for a in present if a in g and a not in MAINCHAIN}
    if keep_through not in side:
        raise TruncationRefused(
            f"{keep_through} is not a modelled side-chain atom of this "
            f"residue. It carries: "
            + ", ".join(n for n, _ in bond_order(rt, present)))
    # Everything reachable from CB without using `keep_through` is kept;
    # the rest of the side chain is beyond it. Computed as a reachability
    # question rather than by depth, so a branch that does not pass through
    # `keep_through` survives whatever its depth.
    reach, stack = set(), []
    if "CB" in side and "CB" != keep_through:
        reach, stack = {"CB"}, ["CB"]
    while stack:
        cur = stack.pop()
        for nb in g.get(cur, ()):
            if nb in side and nb not in reach and nb != keep_through:
                reach.add(nb)
                stack.append(nb)
    return side - reach - {keep_through}


def remainder_is_connected(rt, present: set, remove: set) -> dict:
    """Would what is left still hang together, and off the backbone?

    The property tested is connectivity of what remains, not terminality
    of what goes, and the two differ on a routine truncation. Peeling one
    terminal atom at a time cannot remove an intact aromatic ring, because
    once the hydroxyl is off every ring atom still has two neighbours, yet
    truncating a tyrosine to CB is routine. The case to refuse is an atom
    left bonded to nothing that stays: removing CG of an aspartate while
    keeping OD1 and OD2 leaves two oxygens detached from the residue they
    are numbered in.

    Every atom that stays must therefore reach the main chain through
    atoms that stay. `orphaned` names the ones that would not.
    """
    g = _heavy_library_graph(rt)
    live = {a for a in present if a in g} - set(remove)
    seen = {a for a in live if a in MAINCHAIN}
    stack = sorted(seen)
    while stack:
        cur = stack.pop()
        for nb in g.get(cur, ()):
            if nb in live and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    orphaned = sorted(live - seen)
    return {"connected": not orphaned, "orphaned": orphaned,
            "atoms_left": sorted(live)}


# ---------------------------------------------------------- the measurement

def alternates(res) -> set:
    """The alternate conformations this residue carries, blank excluded."""
    return {measure.altloc_of(a).strip().upper() for a in res
            if measure.altloc_of(a).strip()}


def chain_median_b(chain) -> float | None:
    """Median heavy-atom B factor over a chain, or None if it has none."""
    bs = sorted(a.b_iso for r in chain for a in r
                if not a.element.is_hydrogen)
    if not bs:
        return None
    n = len(bs)
    return bs[n // 2] if n % 2 else (bs[n // 2 - 1] + bs[n // 2]) / 2.0


def profile(res, rt, maps, *, altloc: str = "",
            median_b: float | None = None) -> list:
    """The side chain atom by atom, in bond order from CB outward.

    Not sorted by value and not summarised. Each row carries the two map
    values, the B factor against the chain's median and the occupancy,
    which are the four quantities that separate "this atom is absent" from
    "this atom is mobile" from "this atom is in the wrong place".

    `map_2fofc_sigma` is None where no map was given. That is a missing
    measurement and every consumer here treats it as one: nothing is
    ranked, compared or recommended from a row that has it.
    """
    want = (altloc or "").strip().upper()
    if not want:
        # One conformer, chosen deterministically. Keyed by name alone, a
        # residue with alternates would take each value from whichever
        # row the file lists first, so the profile would depend on row
        # order. The blank-altloc atoms belong to every conformer; where
        # there are alternates the lowest-lettered one is taken, and
        # `evidence` records which.
        want = next(iter(sorted(alternates(res))), "")
    atoms = {}
    for a in res:
        if a.element.is_hydrogen:
            continue
        al = measure.altloc_of(a).strip().upper()
        if want and al and al != want:
            continue
        atoms.setdefault(a.name.strip(), a)
    rows = []
    for name, depth in bond_order(rt, set(atoms)):
        a = atoms[name]
        two = dfc = None
        if maps is not None:
            two, dfc = maps.at(a.pos)
        rows.append({
            "atom": name,
            "bonds_from_cb": depth,
            "map_2fofc_sigma": None if two is None else round(two, 2),
            "map_fofc_sigma": None if dfc is None else round(dfc, 2),
            "b_iso": round(a.b_iso, 1),
            "occupancy": round(a.occ, 2),
            "altloc": measure.altloc_of(a).strip().upper(),
            "b_minus_chain_median": (None if median_b is None
                                     else round(a.b_iso - median_b, 1)),
        })
    return rows


def monotonic(rows: list, rt,
              tolerance: float = MONOTONIC_TOLERANCE) -> dict:
    """Does support fall going outward, and by how much does it not?

    Every bonded pair whose depths differ by one is an outward step, and
    the step's rise is the outer atom's sigma minus the inner one's. A
    bond between two atoms at the same depth closes a ring and is not an
    outward step, so it is listed separately and carries no rise.

    `monotonic_outward` is false when any step rises by more than
    `tolerance`. The steps are all returned, so a caller that wants a
    different bar has the measurement.

    No verdict is given on an unread map: where any step has an unmeasured
    end, `monotonic_outward` is None and `steps_unmeasured` counts them.
    It is also None for a side chain with no outward step.
    """
    g = _heavy_library_graph(rt)
    depth = {r["atom"]: r["bonds_from_cb"] for r in rows}
    sigma = {r["atom"]: r["map_2fofc_sigma"] for r in rows}
    steps, ring_bonds, unmeasured = [], [], 0
    for a in sorted(depth):
        for b in sorted(g.get(a, ())):
            if b not in depth:
                continue
            da, db = depth[a], depth[b]
            if da is None or db is None or db != da + 1:
                if db == da and a < b:
                    ring_bonds.append(f"{a}-{b}")
                continue
            if sigma[a] is None or sigma[b] is None:
                unmeasured += 1
                continue
            steps.append({"from": a, "to": b,
                          "rise_sigma": round(sigma[b] - sigma[a], 2)})
    rises = [s["rise_sigma"] for s in steps]
    out = {
        "steps": steps,
        "ring_bonds_not_outward_steps": ring_bonds,
        "steps_unmeasured": unmeasured,
        "tolerance_sigma": tolerance,
        "max_outward_rise_sigma": max(rises) if rises else None,
        "rises_past_tolerance": [s for s in steps
                                 if s["rise_sigma"] > tolerance],
    }
    if unmeasured:
        # A partial comparison gives no verdict: deciding from the steps
        # that were measured would report a decaying profile over a side
        # chain whose outer atoms were not read. The measured steps are
        # still returned for a caller with its own rule.
        out["monotonic_outward"] = None
        out["why"] = (f"{unmeasured} of {len(steps) + unmeasured} outward "
                      f"step(s) have an end whose density was not read, so "
                      f"the profile was only partly compared and no "
                      f"verdict on its decay is given")
    elif not steps:
        out["monotonic_outward"] = None
        out["why"] = ("this side chain has no outward step, so the "
                      "question does not arise")
    else:
        bad = out["rises_past_tolerance"]
        out["monotonic_outward"] = not bad
        out["why"] = (
            f"support rises going outward by {max(rises):+.2f} sigma at "
            + ", ".join(f"{s['from']}->{s['to']}" for s in bad[:3])
            + f", past the {tolerance:.2f} this map can resolve, so the "
              f"density does not stop anywhere along this side chain"
            if bad else
            f"no outward step rises by more than {tolerance:.2f} sigma "
            f"(largest {max(rises):+.2f}), so support decays outward")
    return out


def pocket(st, res, *, chain_name: str, ns=None,
           radius: float = POCKET_RADIUS, altloc: str = "") -> dict:
    """{side-chain atom: [every other non-hydrogen atom within `radius`]}.

    Symmetry images are included. A side chain at a crystal contact has
    neighbours that a search of the asymmetric unit does not find, and one
    of them may be what a peak at its tip belongs to. Where no search is
    passed, one is built through `symmetry.neighbor_search`, which refuses
    a structure whose symmetry images are not set up rather than reporting
    the asymmetric unit alone.

    The residue's own atoms are excluded, every alternate conformation of
    them included, because the question is what else could occupy the
    site. A symmetry image of the same residue is not excluded: it is a
    different molecule in the crystal and a real neighbour. Each partner
    carries its own B factor and occupancy, because an ordered partner and
    a half-occupied one bear differently on whose density a peak is.
    """
    if ns is None:
        ns = symmetry.neighbor_search(st, radius)
    want = (altloc or "").strip().upper()
    if not want:
        want = next(iter(sorted(alternates(res))), "")
    out: dict = {}
    for a in res:
        if a.element.is_hydrogen or a.name.strip() in MAINCHAIN:
            continue
        al = measure.altloc_of(a).strip().upper()
        if want and al and al != want:
            continue
        near = []
        for mark in ns.find_atoms(a.pos, "\0", radius=radius):
            cra = mark.to_cra(st[0])
            if cra.atom.element.is_hydrogen:
                continue
            same_residue = (
                cra.chain.name == chain_name
                and cra.residue.seqid.num == res.seqid.num
                and (cra.residue.seqid.icode or "").strip()
                == (res.seqid.icode or "").strip()
                and mark.image_idx == 0)
            if same_residue:
                continue
            d = st.cell.find_nearest_pbc_image(a.pos, cra.atom.pos,
                                               mark.image_idx).dist()
            near.append({
                "chain": cra.chain.name,
                "seqid": cra.residue.seqid.num,
                "icode": (cra.residue.seqid.icode or "").strip(),
                "comp": cra.residue.name.strip().upper(),
                "atom": cra.atom.name.strip(),
                "altloc": measure.altloc_of(cra.atom).strip().upper(),
                "element": cra.atom.element.name,
                "symmetry_image": int(mark.image_idx),
                "distance_A": round(d, 2),
                "partner_b_iso": round(cra.atom.b_iso, 1),
                "partner_occupancy": round(cra.atom.occ, 2),
            })
        near.sort(key=lambda r: (r["distance_A"], r["chain"], r["seqid"],
                                 r["atom"]))
        out[a.name.strip()] = near
    return out


# ------------------------------------------------------- what follows from it

#: What a recommendation may ask for. Five values and not a sentence, so a
#: consumer can act on one without parsing prose, and so that "nothing is
#: indicated" and "the evidence does not decide" stay distinguishable: the
#: first is a finding about the side chain, the second is a finding about
#: the evidence.
NONE = "no_operation_is_indicated"
UNDECIDED = "the_evidence_does_not_decide"
CANDIDATE = "truncation_candidate"
NOT_AVAILABLE = "truncation_is_not_available_on_this_residue"
NO_VERDICT = "nothing_was_measured"


def weak_crown(rows: list, rt, bar: float = D.WEAK) -> dict:
    """The unsupported outer part of the side chain, and the cut that removes it.

    Built as a reachability question and not as a peel, for the reason
    `remainder_is_connected` gives. What is kept is everything the main
    chain can reach through atoms the map supports, and what is left over
    is the outer part. That part is a legitimate truncation only if every
    atom in it is unsupported: a supported atom lying outside an
    unsupported one means the weak atom is buried, and removing it would
    take a supported atom with it. The crown is then empty and the buried
    atoms are named.

    `keep_through` is the atom a caller would pass to `truncate`, and it
    is filled in only when some atom's whole branch is exactly the crown.
    Where it is None a crown exists and no single cut expresses it, for
    example one oxygen of a carboxylate unsupported while the other is
    strong: taking one oxygen off a carboxylate makes a different
    chemical group rather than a shorter side chain.
    """
    g = _heavy_library_graph(rt)
    sigma = {r["atom"]: r["map_2fofc_sigma"] for r in rows}
    present = set(sigma)
    supported = {a for a, v in sigma.items() if v is not None and v >= bar}
    live = {a for a in present if a in g} | {a for a in g if a in MAINCHAIN}
    keep = {a for a in live if a in MAINCHAIN}
    stack = sorted(keep)
    while stack:
        cur = stack.pop()
        for nb in g.get(cur, ()):
            if nb in live and nb not in keep and nb in supported:
                keep.add(nb)
                stack.append(nb)
    outside = sorted(a for a in present if a not in keep and a not in MAINCHAIN)
    # Two sets with distinct names. `blocking` is the supported atoms that
    # lie outside the keep set, which is what makes a cut impossible.
    # `buried` is the unsupported atoms a cut would have to remove and
    # cannot, which is the set the record names as unsupported.
    blocking = sorted(a for a in outside if a in supported)
    buried = sorted(a for a in outside if a not in supported)
    crown = [] if blocking else outside
    keep_through = None
    if crown:
        want = set(crown)
        fits = [a for a in sorted(present)
                if a not in want and a not in MAINCHAIN
                and descendants(rt, present, a) == want]
        if fits:
            # The deepest such atom, with the name as a tie-break, so the
            # choice is deterministic. Every candidate's descendants are
            # exactly the crown, so none removes an atom the map supports.
            depth = {r["atom"]: r["bonds_from_cb"] for r in rows}
            keep_through = max(fits, key=lambda a: (depth.get(a) or 0, a))
    return {"bar_sigma": bar, "remove": sorted(crown),
            "keep_through": keep_through,
            "unsupported_atoms_that_cannot_be_taken_off": buried,
            "supported_atoms_beyond_them": blocking}


def recommend(rows: list, rt, mono: dict, ring: dict,
              pocket_map: dict | None = None,
              *, ordered: float = D.ORDERED, weak: float = D.WEAK) -> dict:
    """What the measurements imply, computed from them and from nothing else.

    Every branch is reachable and `tests/test_sidechain_evidence.py` fires
    each one. That test also prints how many fire on one real structure
    and which are demonstrated against a map stub instead.

    The recommendation does not assert that an operation is correct. Its
    strongest statement is that the map stops somewhere, with the atom
    named, which is a statement about the map. Whether to truncate there,
    set the occupancy to zero or keep the side chain at full length is the
    depositor's choice, and all three remain available.
    """
    sig = [r["map_2fofc_sigma"] for r in rows]
    names = [r["atom"] for r in rows]

    if not rows:
        return {"branch": "no_side_chain_atoms", "action": NONE,
                "because": "this component has no side-chain atom beyond "
                           "the backbone, so there is nothing to truncate "
                           "and nothing to measure"}
    if all(r["bonds_from_cb"] is None for r in rows):
        return {"branch": "no_cb_not_a_side_chain", "action": NONE,
                "because": f"this component carries no CB, so its "
                           f"{len(rows)} non-backbone atom(s) do not hang "
                           f"off a backbone and none of them is a side "
                           f"chain. A water, an ion, a cryoprotectant and "
                           f"a ligand all land here, and truncating one is "
                           f"a different operation with different rules"}
    if ring["ring"]:
        return {"branch": "ring_closes_on_main_chain",
                "action": NOT_AVAILABLE,
                "because": ring["why"] + ". The treatments that remain are "
                           "zero occupancy and full length at a high B "
                           "factor, and both are the depositor's choice"}
    adrift = [r["atom"] for r in rows if r["bonds_from_cb"] is None]
    if adrift:
        return {"branch": "side_chain_is_broken_before_these_atoms",
                "action": NO_VERDICT,
                "atoms_not_joined_to_cb": adrift,
                "because": f"{', '.join(adrift)} cannot be reached from CB "
                           f"through atoms this model carries, so an inner "
                           f"atom of this side chain is missing from the "
                           f"file. The profile has a gap in it and no "
                           f"statement about where support stops can be "
                           f"made from it: a cut point computed here would "
                           f"describe the gap rather than the density. "
                           f"Modelled, CB outward: "
                           + ", ".join(f"{r['atom']}"
                                       for r in rows
                                       if r["bonds_from_cb"] is not None)}
    if any(s is None for s in sig):
        n = sum(1 for s in sig if s is None)
        return {"branch": "density_not_read", "action": NO_VERDICT,
                "because": f"{n} of {len(sig)} side-chain atom(s) have no "
                           f"map value, so nothing was compared and no "
                           f"statement about support is made either way"}
    if len(rows) == 1:
        return {"branch": "single_atom_side_chain", "action": NONE,
                "because": f"the side chain is {names[0]} alone. Removing "
                           f"it would make this residue a glycine, which "
                           f"is a change to the sequence and not a "
                           f"truncation"}
    if min(sig) >= ordered:
        return {"branch": "every_atom_supported", "action": NONE,
                "because": f"every side-chain atom is at or above "
                           f"{ordered} sigma (weakest {names[sig.index(min(sig))]} "
                           f"at {min(sig):.2f}), so the map supports the "
                           f"side chain as modelled"}
    if mono.get("monotonic_outward") is False:
        step = mono["rises_past_tolerance"][0]
        contested = _contested(rows, mono, pocket_map, ordered)
        out = {"branch": "profile_not_monotonic", "action": UNDECIDED,
               "because": f"support does not decay outward: it rises "
                          f"{step['rise_sigma']:+.2f} sigma from "
                          f"{step['from']} to {step['to']}, past the "
                          f"{mono['tolerance_sigma']:.2f} this map can "
                          f"resolve. There is no last ordered atom, so no "
                          f"truncation point exists, whatever the weakest "
                          f"atom reads"}
        if contested:
            out["contested_atoms"] = contested
            out["because"] += (
                ". AND THE PEAK AT THE OUTER END MAY NOT BE THIS SIDE "
                "CHAIN'S: "
                + "; ".join(
                    f"{c['atom']} at {c['map_2fofc_sigma']:.2f} sigma sits "
                    f"{c['nearest']['distance_A']} A from "
                    f"{c['nearest']['chain']}/{c['nearest']['seqid']} "
                    f"{c['nearest']['comp']} {c['nearest']['atom']}"
                    + (" across a symmetry image"
                       if c["nearest"]["symmetry_image"] else "")
                    + f", with {c['within_3_8_A']} candidate partner(s) "
                      f"inside 3.8 A"
                    for c in contested))
        return out
    if max(sig) < weak:
        return {"branch": "whole_side_chain_unsupported", "action": UNDECIDED,
                "because": f"no side-chain atom reaches {weak} sigma "
                           f"(strongest {names[sig.index(max(sig))]} at "
                           f"{max(sig):.2f}), so a truncation has nowhere "
                           f"to stop: cutting to CB would keep an atom the "
                           f"map does not support either. Zero occupancy "
                           f"and full length at a high B factor are the "
                           f"live readings"}
    if min(sig) >= weak:
        return {"branch": "no_atom_unsupported", "action": NONE,
                "because": f"the weakest side-chain atom is "
                           f"{names[sig.index(min(sig))]} at {min(sig):.2f} "
                           f"sigma, which is at or above {weak} and below "
                           f"{ordered}. That is weak and it is not absent, "
                           f"and removing an atom the map still carries is "
                           f"a claim the data does not support"}
    crown = weak_crown(rows, rt, bar=weak)
    if not crown["remove"]:
        return {
            "branch": "unsupported_atoms_are_buried", "action": UNDECIDED,
            "unsupported_atoms": crown["unsupported_atoms_that_cannot_be_"
                                       "taken_off"],
            "supported_atoms_beyond_them": crown[
                "supported_atoms_beyond_them"],
            "because": "the atom(s) the map does not support, "
                       + ", ".join(
                           crown["unsupported_atoms_that_cannot_be_taken_off"])
                       + ", lie inside "
                       + ", ".join(crown["supported_atoms_beyond_them"])
                       + ", which it does support, so nothing can be taken "
                         "off the outside and a truncation would have to "
                         "remove supported atoms too"}
    if crown["keep_through"] is None:
        return {"branch": "no_cut_removes_exactly_the_unsupported_atoms",
                "action": UNDECIDED,
                "remove_would_be": crown["remove"],
                "because": "the unsupported atom(s) are "
                           + ", ".join(crown["remove"])
                           + ", and no single cut point removes "
                           + ("that and nothing else: it is part of a "
                              "branch whose other atoms the map supports. "
                              "Removing it alone makes"
                              if len(crown["remove"]) == 1 else
                              "those and nothing else: they are part of a "
                              "branch whose other atoms the map supports. "
                              "Removing them alone makes")
                           + " a different chemical group rather than a "
                             "shorter side chain, so the live readings are "
                             "a different conformation, partial occupancy, "
                             "or full length"}
    one = len(crown["remove"]) == 1
    listed = ", ".join(f"{r['atom']} at {r['map_2fofc_sigma']:.2f}"
                       for r in rows if r["atom"] in crown["remove"])
    return {"branch": "truncation_candidate", "action": CANDIDATE,
            "keep_through": crown["keep_through"],
            "remove_would_be": crown["remove"],
            "because": (
                f"support decays outward with no rise past "
                f"{mono['tolerance_sigma']:.2f} sigma, and {listed} "
                + (f"sits below {weak} sigma while everything inside it is "
                   f"supported. Truncating through "
                   f"{crown['keep_through']} would remove exactly that "
                   f"atom."
                   if one else
                   f"sit below {weak} sigma while everything inside them is "
                   f"supported. Truncating through "
                   f"{crown['keep_through']} would remove exactly those "
                   f"atoms.")
                + " It is one of three readings and the other two, zero "
                  "occupancy and full length at a high B factor, are not "
                  "excluded by anything measured here")}


def _contested(rows: list, mono: dict, pocket_map: dict | None,
               ordered: float) -> list:
    """Atoms at the outer end of a rise, on real density, in an occupied site.

    The glutamate in the module docstring is the pattern. One outermost
    oxygen is the strongest atom in its side chain and the outer end of
    a rise, and the pocket around it holds an ordered polar atom, a
    symmetry image of another carboxylate oxygen and a cryoprotectant
    oxygen, each within 4 A. The density is real, and the profile does
    not settle which atom it belongs to.

    The rule is deliberately narrow. Only the outer end of a step that
    rises past tolerance is considered, and only if that atom is at or
    above `ordered`. A weak atom's neighbours carry no information, and
    every buried carbon in a protein has a polar atom somewhere inside
    3.8 A, so a wider rule would fire on almost every residue. A partner
    counts when it is N, O or S and within 3.8 A.
    """
    if not pocket_map:
        return []
    outer = {st["to"] for st in (mono.get("rises_past_tolerance") or [])}
    by_name = {r["atom"]: r for r in rows}
    out = []
    for name in sorted(outer):
        r = by_name.get(name)
        if r is None or r["map_2fofc_sigma"] is None:
            continue
        if r["map_2fofc_sigma"] < ordered:
            continue
        near = [p for p in (pocket_map.get(name) or [])
                if p["distance_A"] <= 3.8
                and p["element"].upper() in ("N", "O", "S")]
        if near:
            out.append({"atom": name,
                        "map_2fofc_sigma": r["map_2fofc_sigma"],
                        "nearest": near[0], "within_3_8_A": len(near)})
    return out


# ------------------------------------------------------------ the entry point

def evidence(st, res, rt, maps, *, chain_name: str, altloc: str = "",
             ns=None, median_b: float | None = None,
             radius: float = POCKET_RADIUS) -> dict:
    """Everything a depositor needs about one side chain, and no decision.

    `recommendation` is derived from the fields beside it, so it can be
    checked against the values it rests on.

    `maps` may be None. Every map field is then None and the
    recommendation says nothing was measured, which is neither a pass nor
    a finding that the side chain is supported.
    """
    alts = sorted(alternates(res))
    used = (altloc or "").strip().upper() or next(iter(alts), "")
    rows = profile(res, rt, maps, altloc=used, median_b=median_b)
    mono = monotonic(rows, rt)
    ring = ring_closes_on_main_chain(rt)
    pock = pocket(st, res, chain_name=chain_name, ns=ns, radius=radius,
                  altloc=used)
    sig = [r["map_2fofc_sigma"] for r in rows
           if r["map_2fofc_sigma"] is not None]
    return {
        "chain": chain_name,
        "seqid": res.seqid.num,
        "icode": (res.seqid.icode or "").strip(),
        "comp": res.name.strip().upper(),
        "altloc": used,
        "alternate_conformations_present": alts,
        "alternate_conformation_read": (
            used or None),
        "alternate_conformation_chosen_because": (
            None if not alts or (altloc or "").strip() else
            f"this residue carries {', '.join(alts)} and none was named, "
            f"so the lowest-lettered conformer was read. Ask for the "
            f"others by name: a profile keyed on atom name alone would "
            f"otherwise depend on the order of the rows in the file"),
        "profile": rows,
        "profile_is_in_bond_order_from_cb": True,
        "bond_order_from": "the monomer library's _chem_comp_bond list",
        "library": library.chosen(),
        "monotonic": mono,
        "ring": ring,
        "pocket": pock,
        "pocket_radius_A": radius,
        "pocket_excludes": (
            "this residue's own atoms at image 0, every alternate "
            "conformation of them included, and hydrogens. A SYMMETRY "
            "IMAGE of this same residue is reported: it is a different "
            "molecule in the crystal"),
        "pocket_includes_symmetry_images": True,
        "chain_median_b": (None if median_b is None else round(median_b, 1)),
        "map_read": maps is not None,
        "map": getattr(maps, "path", None),
        # The minimum is reported for consumers that use it. It is a
        # summary over a set and does not locate where support stops; the
        # profile is what a truncation decision is made from.
        "sidechain_min_sigma": min(sig) if sig else None,
        "sidechain_min_sigma_is_not_a_truncation_point": (
            "a minimum says how weak the weakest atom is and says nothing "
            "about WHERE support stops. On one glutamate of a real "
            "structure it read below zero at OE2 while OE1, the other "
            "outermost atom, was the strongest atom in the side chain"),
        "recommendation": recommend(rows, rt, mono, ring, pock),
    }


def residue_evidence(st, maps, *, chain: str, seqid: int, icode: str = "",
                     altloc: str = "", ns=None,
                     radius: float = POCKET_RADIUS) -> dict:
    """`evidence` for one residue named by chain and number.

    Locates the residue and its restraints, and raises where either lookup
    returns nothing or the residue number matches more than one residue.
    """
    ch = next((c for c in st[0] if c.name == str(chain)), None)
    if ch is None:
        raise SidechainError(
            f"no chain {chain!r} in this model. It has: "
            + ", ".join(c.name for c in st[0]))
    want = (icode or "").strip()
    hits = [r for r in ch if r.seqid.num == int(seqid)
            and (r.seqid.icode or "").strip() == want]
    if not hits:
        raise SidechainError(
            f"no residue {seqid}{want} in chain {chain}")
    if len(hits) > 1:
        raise SidechainError(
            f"{len(hits)} residues are numbered {seqid}{want} in chain "
            f"{chain}: " + ", ".join(r.name for r in hits)
            + ". Name one with an insertion code.")
    res = hits[0]
    comp = res.name.strip().upper()
    lib = library.restraints([comp])
    if comp not in lib:
        raise LibraryHasNoComponent(
            f"the restraint library at {library.chosen()['path']} defines "
            f"no {comp}, so there is no bond list, no bond order, no ring "
            f"test and no terminality test. Nothing was measured.")
    return evidence(st, res, lib[comp].rt, maps, chain_name=ch.name,
                    altloc=altloc, ns=ns, median_b=chain_median_b(ch),
                    radius=radius)


# -------------------------------------------------------------- the operation

def _coordinate_block(doc, path):
    """The one block carrying `_atom_site`, in a document of any size.

    A deposition file routinely holds several data blocks: the coordinates
    in one, and the refinement record, the restraint dictionaries and the
    processing logs in others. Such a file is accepted here, where gemmi's
    `sole_block()` would refuse it.

    Exactly one block must carry the category. Zero means this is not a
    coordinate file, and two would leave the edit to choose between copies
    of a structure. Both raise, and the message names what was found.
    """
    hits = [b for b in doc if b.find_loop("_atom_site.id")]
    if not hits:
        hits = [b for b in doc if b.find_mmcif_category("_atom_site.")]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(b.name for b in doc) or "none"
    raise TruncationRefused(
        f"{path} has {len(doc)} data block(s) and {len(hits)} of them "
        f"carry `_atom_site`; this edit needs exactly one. The blocks "
        f"are: {names}.")

def truncate(model: str, out_dir: str, *, chain: str, seqid: int,
             keep_through: str, icode: str = "", altloc: str | None = None,
             maps=None, without_density_because: str = "",
             out_name: str = "", guard: ReadOnlyGuard | None = None) -> dict:
    """Remove the side-chain atoms beyond `keep_through`, and nothing else.

    The cut point is not chosen here. The residue and the last atom to
    keep are both the caller's, because the three readings of a weak side
    chain (truncate, zero occupancy, full length at a high B factor) are a
    depositor's choice and the map does not decide between them.
    `evidence()` informs that choice.

    A model that is not mmCIF, a chain or residue that does not match
    exactly one residue, and a component the restraint library does not
    define are refused first. The remaining refusals are made in this
    order, all of them before any map is read, so that a request that
    cannot be carried out is refused without consulting the density:

      1. a component whose side chain is a ring closing back on the main
         chain, decided on the bond graph alone. `PRO` is the common case,
         and `RingClosesOnMainChain` is raised.
      2. a residue carrying alternate conformations with none named,
         which is `AltlocAmbiguous`.
      3. a cut point that is not a modelled side-chain atom, or that has
         nothing beyond it, so the operation would remove no atom.
      4. a removal that would leave an atom bonded to nothing that stays,
         which is `FragmentWouldBreak`.
      5. a request with neither a map nor a statement of what the decision
         rests on instead, which is `EvidenceNotDeclared`. Deleting an
         atom is a claim that it was not observed, so the record says what
         that claim was measured against, or that it was not measured.

    The edit is a row delete inside the document that was read, as for
    every other coordinate operation in this package, so the header
    survives. The mmCIF categories are checked to be unchanged and the row
    count to have fallen by exactly the number of atoms removed. The
    result is staged, read back from disk and checked (atom count, the
    residue still present, the removed atoms gone, no atom left bonded to
    nothing) before it is moved to its destination.

    SEQRES is unchanged, which is the purpose of truncating rather than
    deleting the residue: the polymer still contains it and the model
    describes part of it. `_atom_site.id` values are left as they are, so
    the file has gaps in that series, which mmCIF permits.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    if not str(mp).lower().endswith((".cif", ".mmcif")):
        raise TruncationRefused(
            f"{mp} is not mmCIF. This edit is a row delete inside the file "
            f"that was read, so that the header a deposition needs cannot "
            f"be lost; writing a model back out through a parser drops it. "
            f"Convert first: gemmi convert in.pdb out.cif.")
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    st.setup_cell_images()

    ch = next((c for c in st[0] if c.name == str(chain)), None)
    if ch is None:
        raise TruncationRefused(
            f"no chain {chain!r} in {mp}. It has: "
            + ", ".join(c.name for c in st[0]))
    want_ic = (icode or "").strip()
    hits = [r for r in ch if r.seqid.num == int(seqid)
            and (r.seqid.icode or "").strip() == want_ic]
    if len(hits) != 1:
        raise TruncationRefused(
            f"{len(hits)} residues match chain {chain} number {seqid}"
            f"{want_ic}, and exactly one is needed. Nothing was written.")
    res = hits[0]
    comp = res.name.strip().upper()
    lib = library.restraints([comp])
    if comp not in lib:
        raise LibraryHasNoComponent(
            f"the restraint library defines no {comp}, so there is no bond "
            f"list and neither the ring test nor the connectivity test can "
            f"be run. Nothing was written.")
    rt = lib[comp].rt

    # (1) The ring, first and before any density. It is a property of the
    # component and not of the data: a proline side chain closes CB-CG-CD
    # back onto the backbone N, so it has no outermost atom and removing
    # any of it breaks a bond the library defines. No map value bears on
    # that.
    ring = ring_closes_on_main_chain(rt)
    if ring["ring"]:
        raise RingClosesOnMainChain(
            f"{comp} {chain}/{seqid}{want_ic} cannot be truncated: "
            f"{ring['why']}. This is decided on the component's bond list "
            f"before any map is read, because no density check can reach "
            f"it. The treatments that remain are zero occupancy and full "
            f"length at a high B factor. Nothing was written.")

    # (2) Which conformer. Removing atoms from every conformer at once
    # changes what each of them claims, so the caller names one or says
    # explicitly that it means all of them.
    alts = sorted(alternates(res))
    if alts and altloc is None:
        raise AltlocAmbiguous(
            f"{comp} {chain}/{seqid}{want_ic} carries alternate "
            f"conformations {', '.join(alts)} and none was named. Removing "
            f"atoms from every conformer at once changes what each one "
            f"claims; name the conformer, or pass altloc='*' to truncate "
            f"all of them together and say so in the record. Nothing was "
            f"written.")
    all_alts = (altloc == "*")
    want_alt = "" if all_alts else (altloc or "")
    if want_alt and want_alt.upper() not in alts:
        raise AltlocAmbiguous(
            f"{comp} {chain}/{seqid}{want_ic} carries no conformer "
            f"{want_alt!r}. It carries "
            + (", ".join(alts) if alts else "no alternate conformation at "
                                            "all, so name none")
            + ". Nothing was written.")

    # (3) The cut point, which the caller supplies. `descendants` refuses
    # an atom the residue does not carry and otherwise returns the branch
    # beyond it.
    present = {a.name.strip() for a in res if not a.element.is_hydrogen}
    keep = keep_through.strip()
    remove = descendants(rt, present, keep)
    if not remove:
        raise TruncationRefused(
            f"nothing lies beyond {keep} in {comp} {chain}/{seqid}"
            f"{want_ic}, so this truncation would remove no atom. Its "
            f"side chain, CB outward: "
            + ", ".join(n for n, _ in bond_order(rt, present))
            + ". Nothing was written.")

    # (4) What remains must still be joined to the backbone, so that the
    # file describes one connected fragment.
    rest = remainder_is_connected(rt, present, remove)
    if not rest["connected"]:
        raise FragmentWouldBreak(
            f"removing {', '.join(sorted(remove))} would leave "
            f"{', '.join(rest['orphaned'])} bonded to nothing that stays, "
            f"so the result would not be a connected fragment. Nothing "
            f"was written.")

    # (5) What the deletion rests on. Removing atoms is a claim that they
    # were not observed, so either the map the claim is made against is
    # recorded or the caller states what it was made on instead.
    if maps is None and not without_density_because.strip():
        raise EvidenceNotDeclared(
            f"removing {', '.join(sorted(remove))} from {comp} {chain}/"
            f"{seqid}{want_ic} is a claim that those atoms were not "
            f"observed, and nothing here says what that rests on. Pass "
            f"maps= so the per-atom evidence travels in the record, or "
            f"state it in without_density_because= and accept that the "
            f"record will say the data was not consulted. Nothing was "
            f"written.")

    # The evidence is for one conformer. Where every conformer is
    # truncated together the profile is the lowest-lettered one's, and the
    # record says so.
    ev = evidence(st, res, rt, maps, chain_name=ch.name,
                  altloc=want_alt, median_b=chain_median_b(ch))

    doc = gemmi.cif.read(str(mp))
    block = _coordinate_block(doc, mp)
    cats_before = sorted(block.get_mmcif_category_names())
    from ..ligand.edit import AtomSiteEditor
    ed = AtomSiteEditor(block)
    rows_before = ed.n_rows()
    rows = ed.select(ch.name, res.seqid.num, comp, icode=want_ic,
                     altloc=(None if all_alts or not want_alt
                             else want_alt))
    doomed = [r for r in rows
              if (ed.value(r, "label_atom_id")
                  or ed.value(r, "auth_atom_id")).strip() in remove]
    # One row for every atom to remove. The model in memory and the
    # document are two readings of one file, and a count that does not
    # match means they disagree about its contents.
    want_rows = sum(1 for a in res
                    if a.name.strip() in remove
                    and not a.element.is_hydrogen
                    and (all_alts or not want_alt
                         or measure.altloc_of(a).strip().upper()
                         in ("", want_alt.upper())))
    if len(doomed) != want_rows:
        raise TruncationRefused(
            f"{len(doomed)} _atom_site row(s) match the {want_rows} atom(s) "
            f"to remove, so the file and the model disagree about what is "
            f"in this residue. Nothing was written.")
    n = ed.delete(doomed)

    cats_after = sorted(block.get_mmcif_category_names())
    if cats_after != cats_before:
        raise TruncationRefused(
            f"the edit changed the mmCIF categories in the file: lost "
            f"{sorted(set(cats_before) - set(cats_after))}, gained "
            f"{sorted(set(cats_after) - set(cats_before))}. Nothing was "
            f"written. This is a bug in depverdict, not in your file.")
    if ed.n_rows() != rows_before - n:
        raise TruncationRefused(
            f"_atom_site went from {rows_before} to {ed.n_rows()} rows "
            f"while {n} were removed. Nothing about this edit can be "
            f"trusted. This is a bug in depverdict.")

    name = out_name or (mp.stem + "_truncated.cif")
    dest = safe_destination(out, name, guard)
    staged = safe_destination(out, ".candidate." + name, guard)
    staged.write_text(doc.as_string())

    # The postconditions are measured on the file written to disk, which
    # is what a reader will get, rather than on the document in memory.
    after = gemmi.read_structure(str(staged))
    after.setup_entities()
    if after[0].count_atom_sites() != st[0].count_atom_sites() - n:
        staged.unlink(missing_ok=True)
        raise TruncationRefused(
            f"the written file has {after[0].count_atom_sites()} atoms "
            f"against {st[0].count_atom_sites() - n} expected. NO MODEL "
            f"WAS PUBLISHED: the candidate was staged, measured, refused "
            f"and removed.")
    a_res = next((r for r in after[0][ch.name]
                  if r.seqid.num == res.seqid.num
                  and (r.seqid.icode or "").strip() == want_ic), None)
    if a_res is None:
        staged.unlink(missing_ok=True)
        raise TruncationRefused(
            f"{comp} {chain}/{seqid}{want_ic} is absent from the written "
            f"file. A truncation shortens a side chain and never removes "
            f"a residue. NO MODEL WAS PUBLISHED.")
    # Measured on the conformer that was edited. Taking every atom of the
    # residue would read the other conformer's copies of the removed atom
    # names as atoms that survived the delete, and refuse a correct
    # per-conformer truncation.
    left = {a.name.strip() for a in a_res
            if not a.element.is_hydrogen
            and (all_alts or not want_alt
                 or measure.altloc_of(a).strip().upper()
                 in ("", want_alt.upper()))}
    still = sorted(left & set(remove))
    if still:
        staged.unlink(missing_ok=True)
        raise TruncationRefused(
            f"{', '.join(still)} are still in the written file. NO MODEL "
            f"WAS PUBLISHED.")
    g = _heavy_library_graph(rt)
    loose = sorted(a for a in left
                   if a in g and not (g[a] & left))
    if loose:
        staged.unlink(missing_ok=True)
        raise TruncationRefused(
            f"{', '.join(loose)} are left bonded to nothing in the written "
            f"file, so the residue is not a connected fragment. NO MODEL "
            f"WAS PUBLISHED.")
    staged.replace(dest)

    record = {
        "input": str(mp),
        "output": str(dest),
        "operation": "sidechain_truncate",
        "chain": ch.name, "seqid": res.seqid.num, "icode": want_ic,
        "comp": comp,
        "altloc": ("every conformer" if all_alts else (want_alt or None)),
        "keep_through": keep,
        "atoms_removed": sorted(remove),
        "atom_rows_removed": n,
        "atoms_left_in_the_residue": sorted(left),
        "remainder_connected_to_the_backbone": True,
        "mmcif_categories_before": len(cats_before),
        "mmcif_categories_after": len(cats_after),
        "mmcif_categories_unchanged": cats_after == cats_before,
        "seqres_unchanged": True,
        "what_the_file_now_claims": (
            f"{comp} {ch.name}/{res.seqid.num}{want_ic} is modelled through "
            f"{keep} and the atoms beyond it were not observed. The polymer "
            f"sequence is unchanged, so the residue is still a {comp} that "
            f"is modelled in part. This is one of three readings of a weak "
            f"side chain; zero occupancy and full length at a high B factor "
            f"make different claims and neither is excluded by this file."),
        "evidence_is_for_one_conformer_only": (
            f"every conformer ({', '.join(alts)}) was truncated and the "
            f"profile recorded below is "
            f"{ev['alternate_conformation_read']}'s alone"
            if all_alts and alts else None),
        "density_assessed": maps is not None,
        "density_not_assessed_because": (
            None if maps is not None else without_density_because.strip()),
        "evidence": ev,
        "library": library.chosen(),
        "what_this_does_not_establish": (
            "that the truncation is correct. The cut point was given by "
            "the caller and this operation checked only that it is "
            "chemically possible: that the component's side chain is not a "
            "ring on the main chain, that every removed atom was terminal "
            "when it went, and that the file still describes a connected "
            "fragment. Whether the data supports the cut is what `evidence` "
            "reports and what a validation report judges."),
    }
    rec_path = safe_destination(out, "sidechain_truncation.json", guard)
    rec_path.write_text(json.dumps(record, indent=2))
    record["record"] = str(rec_path)
    return record


#: The field `diagnose.density.sidechain_support` uses for connectivity.
#: Named once, and `plan_truncations` raises when a support row lacks it,
#: because an absent key would read as unsupported for every atom and the
#: plan would stub the whole model.
_JOINED = "joined_to_CB_through_density"


def plan_truncations(st, maps, threshold: float) -> dict:
    """Where each side chain should be cut so no unsupported atom remains.

    An atom is unsupported here when it is below `threshold` or is not
    joined to CB through supported atoms. For every residue carrying a CB,
    the cut is the deepest atom whose `descendants` set still contains
    every unsupported side-chain atom. That is the smallest removal
    `truncate` can express which leaves no unsupported atom modelled,
    because `truncate` removes a subtree over the component's bond graph
    and not a linear prefix: keeping ILE through CG1 removes CD1 and
    leaves CG2, which hangs off CB by its own bond.

    Where the unsupported atoms sit on two branches their only common
    ancestor is CB and both branches go. `supported_atoms_removed` counts
    the supported atoms removed as a result, per residue and in total.

    CB is never removed. Its position is fixed by the backbone, and a
    residue stubbed at CB is the conventional form of "the side chain was
    not observed".

    A residue is skipped, with its reason, where no cut is defined for it:
    alternate conformations, because truncating one conformer is not
    truncating the residue; a side-chain ring closing on the main chain,
    where "beyond" has no meaning; a component the restraint library or
    the density module's bond table does not define; and a residue for
    which no single cut point's subtree covers every unsupported atom.
    Every skip is returned, so the count examined and the count skipped
    are both available.

    Nothing is proposed for a residue whose side chain is wholly
    supported. An empty plan is a measurement, and the result states how
    many residues were examined to reach it.

    Returns {"threshold", "examined", "plan", "skipped",
    "atoms_to_remove", "supported_atoms_removed",
    "what_an_empty_plan_means"}.
    """
    from ..diagnose.density import sidechain_support

    plan, skipped, examined = [], [], 0
    for ch in st[0]:
        for res in ch:
            if not any(a.name == "CB" for a in res):
                continue
            examined += 1
            site = {"chain": ch.name, "seqid": res.seqid.num,
                    "icode": (res.seqid.icode or "").strip(),
                    "resname": res.name}
            try:
                lib = library.restraints([res.name])
            except Exception as exc:                        # noqa: BLE001
                skipped.append({**site, "why": "the restraint library "
                                "refused %s: %s" % (res.name, exc)})
                continue
            if res.name not in lib:
                skipped.append({**site, "why": "the restraint library "
                                "defines no %s" % res.name})
                continue
            rt = lib[res.name].rt
            # The `ring` key is required to be present. An absent key would
            # be falsy for every component, and PRO would then reach the
            # cut search.
            _ring = ring_closes_on_main_chain(rt)
            if "ring" not in _ring:
                raise KeyError(
                    "ring_closes_on_main_chain returned %r with no 'ring' "
                    "field; this decides whether a component can be "
                    "truncated at all." % sorted(_ring))
            if _ring["ring"]:
                skipped.append({**site, "why": _ring.get("why") or
                                "the side-chain ring closes on the main "
                                "chain, so no atom is 'beyond' another"})
                continue

            sup = sidechain_support(res, maps, threshold=threshold)
            confs = sup.get("conformers") or {}
            if len(confs) > 1:
                skipped.append({**site, "why": "%d alternate conformations"
                                % len(confs)})
                continue
            if not sup.get("bond_table") or not confs:
                skipped.append({**site, "why": "no bond table for %s"
                                % res.name})
                continue
            rows = list(confs.values())[0].get("atoms") or []
            if not rows:
                skipped.append({**site, "why": "no side-chain atom rows"})
                continue

            ok = {}
            for a in rows:
                if _JOINED not in a:
                    raise KeyError(
                        "a support row for %s carries no %r; it has %r. "
                        "This decides every cut point, so a missing field "
                        "raises rather than defaulting."
                        % (res.name, _JOINED, sorted(a)))
                ok[a["atom"]] = bool(a.get("supported")) and bool(a[_JOINED])
            if "CB" not in ok:
                skipped.append({**site, "why": "no CB in the support rows"})
                continue
            unsupported = {n for n, good in ok.items()
                           if not good and n != "CB"}
            if not unsupported:
                continue

            present = {a.name.strip() for a in res
                       if not a.element.is_hydrogen}
            try:
                depths = bond_order(rt, present)
            except Exception as exc:                        # noqa: BLE001
                skipped.append({**site, "why": "bond_order refused: %s"
                                % exc})
                continue
            deepest_first = [n for n, d in sorted(
                [(n, d) for n, d in depths if d is not None],
                key=lambda x: -x[1])]

            chosen = None
            for name in deepest_first:
                if name not in present:
                    continue
                try:
                    sub = descendants(rt, present, name)
                except Exception:                           # noqa: BLE001
                    continue
                if sub and unsupported <= sub:
                    chosen = (name, sorted(sub))
                    break
            if chosen is None:
                skipped.append({**site, "why":
                                "no cut point's subtree covers every "
                                "unsupported atom (%s); this operation "
                                "removes a subtree and cannot express "
                                "that removal"
                                % ", ".join(sorted(unsupported))})
                continue
            keep, removed = chosen
            plan.append({
                **site,
                "keep_through": keep,
                "removed": removed,
                "n_removed": len(removed),
                "unsupported_atoms": sorted(unsupported),
                "supported_atoms_removed": sum(1 for n in removed
                                               if ok.get(n)),
            })

    return {
        "threshold": threshold,
        "examined": examined,
        "plan": plan,
        "skipped": skipped,
        "atoms_to_remove": sum(p["n_removed"] for p in plan),
        "supported_atoms_removed": sum(p["supported_atoms_removed"]
                                       for p in plan),
        "what_an_empty_plan_means": (
            "every modelled side-chain atom of every residue examined "
            "clears the threshold. It is a measurement over %d residue(s) "
            "and not a failure to run." % examined),
    }
