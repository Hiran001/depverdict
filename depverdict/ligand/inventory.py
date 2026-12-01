# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The ligand inventory, and the diff between two inventories.

A step that transforms a model can lose or alter a ligand without raising.
This module supplies the comparison of the ligands before and after such a
step. A ligand changes in ordinary work, without an error message, in these
ways:

* REFMAC has no dictionary for the component, so refinement stops, or runs with
  the monomer unrestrained, or the user adds `make newligand noexit` and the
  component survives with invented geometry. A run can complete with the
  ligand missing atoms.
* an mmCIF to PDB round trip loses a component whose code does not fit the
  legacy format, or renumbers it into a chain that the next program drops.
* any step that copies a structure can drop a residue. This package's own water
  pruning rebuilds chains residue by residue.
* occupancy, element or altloc can change in a conversion without a single atom
  being removed, which an atom count does not detect.

The inventory is therefore canonical and name-based, the diff reports every
category of change separately, and `assert_preserved` raises rather than
returning a flag, so that the outcome does not depend on a caller reading it.

Nothing here modifies anything. It reads two structures and reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

WATER_NAMES = {"HOH", "DOD", "WAT"}

# A ligand that moves this far between two models is reported, even if every
# atom is still present. It is not an error: refinement moves ligands, and a
# 2 A shift in a poorly ordered ligand at 3 A resolution can be correct.
MOVED_A = 1.0

# A displacement at or beyond this, and beyond the component's own extent, is
# not a refinement of that component: its centroid has left the volume the
# component occupied, so the two placements do not describe the same modelled
# ligand. Both quantities are needed. The extent alone judges a one-atom
# component (a metal, an ion, whose extent is zero) relocated by any shift at
# all, and a floor alone lets a large component drift inside a bound that is
# small relative to its own size.
#
# The floor is a chosen bound, not a measured one. The largest ligand centroid
# shift in a 10-cycle refinement of the package's refinement fixture is 0.60 A
# over its 5 ligand instances, which is one entry and not a survey, and the 2 A
# shift the tolerance above treats as possibly correct is well inside it. A
# displacement under the bound is not evidence that a placement is right: every
# shift at or beyond MOVED_A is reported in `moved_beyond_tolerance` whatever
# this bound says.
RELOCATED_FLOOR_A = 5.0


class LigandLost(RuntimeError):
    """Raised when a ligand or ligand atom present before a step is gone after."""


@dataclass
class Atom:
    name: str
    element: str
    occ: float
    b_iso: float
    altloc: str
    x: float
    y: float
    z: float


@dataclass
class Instance:
    """One modelled ligand copy, the unit a depositor works with."""
    chain: str
    seqid: int
    icode: str
    code: str
    het_flag: str = "H"
    entity_id: str = ""
    atoms: list = field(default_factory=list)       # list[Atom]

    @property
    def key(self) -> str:
        return f"{self.chain}/{self.code}{self.seqid}{self.icode.strip()}"

    @property
    def heavy(self) -> list:
        return [a for a in self.atoms if a.element.upper() not in ("H", "D")]

    @property
    def n_heavy(self) -> int:
        return len(self.heavy)

    @property
    def altlocs(self) -> list:
        return sorted({a.altloc for a in self.atoms if a.altloc.strip()})

    @property
    def centroid(self) -> tuple:
        h = self.heavy or self.atoms
        if not h:
            return (0.0, 0.0, 0.0)
        n = len(h)
        return (sum(a.x for a in h) / n, sum(a.y for a in h) / n,
                sum(a.z for a in h) / n)

    @property
    def extent(self) -> float:
        """Largest distance from the centroid to a heavy atom.

        The radius of the volume this instance occupies. It is what decides
        whether a displacement has carried the instance out of that volume,
        which is a property of the component's own size rather than of a
        constant. Zero for a one-atom component.
        """
        c = self.centroid
        h = self.heavy or self.atoms
        return max((_dist(c, (a.x, a.y, a.z)) for a in h), default=0.0)

    @property
    def mean_b(self) -> float:
        h = self.heavy
        return round(sum(a.b_iso for a in h) / len(h), 2) if h else 0.0

    @property
    def occupancies(self) -> list:
        return sorted({round(a.occ, 2) for a in self.heavy})

    def atom_names(self) -> set:
        return {a.name for a in self.heavy}

    def element_counts(self) -> dict:
        out: dict = {}
        for a in self.heavy:
            out[a.element.upper()] = out.get(a.element.upper(), 0) + 1
        return out

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(key=self.key, n_heavy=self.n_heavy, mean_b=self.mean_b,
                 centroid=[round(v, 3) for v in self.centroid],
                 occupancies=self.occupancies, altlocs=self.altlocs)
        return d

    def summary(self) -> dict:
        """The record without the atom list, for reports and for the diff."""
        d = self.as_dict()
        d["atoms"] = [a.name for a in self.heavy]
        return d


def is_water(name: str) -> bool:
    return (name or "").strip().upper() in WATER_NAMES


def inventory(st, model_index: int = 0, include_waters: bool = False) -> list:
    """Every non-polymer, non-water component instance in the model.

    Selection is by `het_flag` and by name, because the two can disagree. A
    structure read from a PDB file where HETATM was lost, or one built
    programmatically, can carry a ligand with `het_flag` unset. Keying only on
    the flag would then return an empty inventory, which reads exactly like a
    structure with no ligands. Apart from water, a residue is therefore left
    out only when its `het_flag` is not `H` and it carries a standard residue
    name.
    """
    out = []
    model = st[model_index]
    for chain in model:
        for res in chain:
            name = (res.name or "").strip().upper()
            if is_water(name):
                if not include_waters:
                    continue
            else:
                polymer = (res.het_flag != "H")
                # A standard residue flagged as polymer is not a ligand. Any
                # other component is listed whatever the flag says, including
                # a modified residue inside a chain.
                if polymer and _looks_polymeric(chain, res):
                    continue
            inst = Instance(chain=chain.name, seqid=res.seqid.num,
                            icode=(res.seqid.icode or " "), code=res.name,
                            het_flag=res.het_flag,
                            entity_id=str(getattr(res, "subchain", "") or ""))
            for a in res:
                inst.atoms.append(Atom(
                    name=a.name, element=a.element.name.upper(),
                    occ=float(a.occ), b_iso=float(a.b_iso),
                    altloc=(a.altloc or "").strip(),
                    x=a.pos.x, y=a.pos.y, z=a.pos.z))
            if inst.atoms:
                out.append(inst)
    return out


_STANDARD = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL",
    "A", "C", "G", "U", "T", "DA", "DC", "DG", "DT", "DU", "N",
}


def _looks_polymeric(chain, res) -> bool:
    """True when the residue name is in `_STANDARD`.

    `_STANDARD` holds the amino-acid and nucleotide names read as polymer,
    with MSE, SEC and PYL among them. The test is on the name alone and is
    used only to keep the polymer out of the ligand inventory. A non-standard
    residue covalently inside a chain (a modified amino acid) is therefore
    listed as a ligand: it needs a CCD entry and a `_struct_conn` link.
    """
    return (res.name or "").strip().upper() in _STANDARD


def by_key(inv: list) -> dict:
    return {i.key: i for i in inv}


def _dist(a: tuple, b: tuple) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _pair(before: list, after: list) -> tuple:
    """Match instances across two inventories: by key, then by position.

    Position is used because some edits change the key. Renaming UNL to its
    real code, or moving a ligand to a new chain, is not a ligand lost and a
    different one gained, and it is not reported as one.
    """
    pairs, used_after = [], set()
    a_by_key = by_key(after)
    for b in before:
        a = a_by_key.get(b.key)
        if a is not None and id(a) not in used_after:
            pairs.append((b, a))
            used_after.add(id(a))
    # Pass 2 matches by position and does not depend on input order. Every
    # candidate pair is sorted by distance and the pairs are taken in order,
    # a cheap approximation to a minimum-cost assignment. A greedy walk over
    # `before` in list order would pair the first instance with the nearest
    # survivor, which for two copies 1 A apart can name the wrong one as lost.
    unpaired_b = [b for b in before if not any(x is b for x, _ in pairs)]
    cand = sorted(
        ((_dist(b.centroid, a.centroid), bi, ai)
         for bi, b in enumerate(unpaired_b)
         for ai, a in enumerate(after) if id(a) not in used_after),
        key=lambda t: t[0])
    taken_b = set()
    for dist, bi, ai in cand:
        # 2.0 A is generous: it has to tolerate a refined shift while refusing
        # to pair two different ligands in the same pocket.
        if dist > 2.0:
            break
        b, a = unpaired_b[bi], after[ai]
        if bi in taken_b or id(a) in used_after:
            continue
        # Proximity alone must not pair two different compounds: a lost ATP and
        # a glycerol 1 A away are not the same ligand. An intended code change
        # (UNL to ATP) keeps the element counts, so it still pairs.
        if b.code != a.code and b.element_counts() != a.element_counts():
            continue
        pairs.append((b, a))
        taken_b.add(bi)
        used_after.add(id(a))
    lost = [b for b in before if not any(x is b for x, _ in pairs)]
    gained = [a for a in after if id(a) not in used_after]
    return pairs, lost, gained


# The categories no step may produce, and from which `preserved` is derived.
#
# The boolean separates what a refinement may do to a ligand from what no
# step may do, because it gates a refinement (depverdict.refine.refmac) and a
# water prune (depverdict.refine.run), and a refinement moves atoms by design.
# Movement inside the relocation bound is reported and does not clear the
# boolean, while every category here does. The boolean is derived from all of
# them, so that a duplicated instance, a changed component code, a halved
# occupancy, an atom-name exchange and a displacement across the cell each
# clear it.
MUST_NOT_HAPPEN = (
    "instances_lost",
    "instances_gained",
    "atoms_lost",
    "atoms_gained",
    "atoms_renamed",
    "element_counts_changed",
    "occupancy_changed",
    "code_changed",
    "relocated",
)


def _alt(atom) -> str:
    """An atom's altloc label, empty where it carries none.

    gemmi gives an atom without one the character NUL, which `strip`
    keeps, so it is removed here before labels are compared or recorded.
    """
    return (atom.altloc or "").replace("\0", "").strip()


def _at(atom) -> tuple:
    return (round(atom.x, 2), round(atom.y, 2), round(atom.z, 2))


#: The order in which the heavy atoms of a paired instance are matched,
#: before to after. Each stage takes only atoms no earlier stage took. The
#: first four match on position held to 0.01 A, so a name change at an
#: unchanged position is a renaming. The last two match on name, so an atom
#: that moved under its own name is the same atom. An altloc label is used
#: where it agrees and is not required, because a relabelled conformer is
#: not covered by `preserved`.
_ATOM_MATCH_STAGES = (
    lambda x: (_at(x), x.name, _alt(x)),
    lambda x: (_at(x), x.name),
    lambda x: (_at(x), _alt(x)),
    lambda x: (_at(x),),
    lambda x: (x.name, _alt(x)),
    lambda x: (x.name,),
)


def _account_atoms(b, a) -> tuple:
    """Match each heavy atom of `b` to at most one heavy atom of `a`.

    Returns `(renamed, lost, gained)`: the matched pairs `(before, after)`
    whose names differ, the atoms of `b` nothing matched, and the atoms of
    `a` nothing matched, each in the order of its own instance. The
    accounting is per atom and not per name, because one name can belong
    to an atom in each of several conformers: a conformer renamed beside
    another that was lost reports the renaming and the loss, and a
    conformer renamed beside another that keeps the name reports the
    renaming alone.
    """
    free_b, free_a, renamed = list(b.heavy), list(a.heavy), []
    for key in _ATOM_MATCH_STAGES:
        pools: dict = {}
        for x in free_b:
            pools.setdefault(key(x), []).append(x)
        unmatched_a = []
        for y in free_a:
            pool = pools.get(key(y))
            if not pool:
                unmatched_a.append(y)
                continue
            x = pool.pop(0)
            if x.name != y.name:
                renamed.append((x, y))
        left = {id(x) for pool in pools.values() for x in pool}
        free_b = [x for x in free_b if id(x) in left]
        free_a = unmatched_a
    order = {id(y): k for k, y in enumerate(a.heavy)}
    renamed.sort(key=lambda p: order[id(p[1])])
    return renamed, free_b, free_a


def _atoms_record(inst, atoms: list) -> dict:
    """One entry of `atoms_lost` or `atoms_gained` for one instance."""
    alts: dict = {}
    for x in atoms:
        if _alt(x):
            alts.setdefault(x.name, set()).add(_alt(x))
    # The structured key travels with the record, so that a caller matches
    # a loss to a request on chain and sequence number without parsing the
    # formatted "chain/CODEseqid" string.
    return {"ligand": inst.key, "atoms": sorted({x.name for x in atoms}),
            "altlocs": {n: sorted(v) for n, v in sorted(alts.items())},
            "chain": inst.chain, "seqid": inst.seqid,
            "icode": inst.icode.strip(), "code": inst.code}


def diff(before: list, after: list, moved_tolerance: float = MOVED_A,
         relocated_floor: float = RELOCATED_FLOOR_A) -> dict:
    """What happened to the ligands between two models.

    Every category is reported separately, because they mean different things.
    An atom lost is a defect. A ligand moved is refinement. A code changed is
    usually a deliberate edit, and should match what the user asked for.

    `preserved` is True when no category in `MUST_NOT_HAPPEN` is populated, and
    `changed` names the ones that are. A refinement may move atoms and change B
    factors: a shift at or beyond `moved_tolerance` is reported in
    `moved_beyond_tolerance` and leaves `preserved` True, because a 2 A shift of
    a poorly ordered ligand at 3 A resolution can be correct. A shift that
    carries the centroid out of the volume the instance occupied is `relocated`
    and is not treated as movement of that ligand.

    Atoms are accounted for one by one (`_account_atoms`). A name change at
    an unchanged position is `atoms_renamed`, and the atom it accounts for
    is in neither `atoms_lost` nor `atoms_gained`. A loss or a gain beside a
    renaming is still reported, including a name the renaming gave to an
    atom other than the one that carried it before, and the loss of one
    conformer of an atom whose other conformers remain. Each entry of the
    three carries the instance's chain, sequence number, insertion code and
    code, and each renaming the altloc label of the atom renamed, so a
    caller reconciles them with a request without parsing a string.
    `altlocs` in a loss or a gain names the conformers of the atoms listed
    that carry an altloc label.

    A step that changes one of these properties by design is reconciled
    against the request by the caller that made it, not by this boolean:
    depverdict.ligand.edit records which losses were requested, and
    depverdict.refine.refmac.run takes require_ligands_preserved=False for a
    refinement intended to change what it changes, which the caller then
    records.

    ON TWO EMPTY INVENTORIES the diff is SILENT: nothing is populated and
    `preserved` is True, because a model with no ligands has nothing to
    compare. That result describes a model with no ligands and is not evidence
    about one that has them. Whether the model has ligands is established by
    `inventory`, which selects by name as well as by flag.

    Not covered by `preserved`: B factors; altloc labels; atom order; any
    displacement inside the relocation bound; a redistribution of the same
    occupancy values between atoms of one instance, since occupancy is
    compared as the set of distinct values per instance at two decimal places;
    and an atom-name exchange between atoms whose coordinates have also moved,
    since `atoms_renamed` matches a name against a position held to 0.01 A.
    """
    pairs, lost, gained = _pair(before, after)
    atoms_lost, atoms_gained, renamed, el_changed = [], [], [], []
    occ_changed, moved, code_changed, relocated = [], [], [], []
    for b, a in pairs:
        # A name change at an unchanged position: the atom was not lost, it
        # was relabelled, and it is reported as a renaming rather than as
        # one atom lost and another gained.
        pair_renamed, pair_lost, pair_gained = _account_atoms(b, a)
        renamed += [{"ligand": a.key, "from": x.name, "to": y.name,
                     "altloc": _alt(x), "chain": a.chain, "seqid": a.seqid,
                     "icode": a.icode.strip(), "code": a.code}
                    for x, y in pair_renamed]
        if pair_lost:
            atoms_lost.append(_atoms_record(b, pair_lost))
        if pair_gained:
            atoms_gained.append(_atoms_record(a, pair_gained))
        if b.code != a.code:
            code_changed.append({"from": b.key, "to": a.key})
        b_el, a_el = b.element_counts(), a.element_counts()
        if b_el != a_el:
            el_changed.append({"ligand": b.key, "before": b_el, "after": a_el})
        if b.occupancies != a.occupancies:
            occ_changed.append({"ligand": b.key, "before": b.occupancies,
                                "after": a.occupancies})
        d = _dist(b.centroid, a.centroid)
        # Inclusive: a shift exactly at the tolerance is reported.
        if d >= moved_tolerance:
            moved.append({"ligand": b.key, "shift_A": round(d, 2)})
        # Size-aware, because the same shift means different things for a
        # 27-atom ligand and for a single ion. The bound travels with the
        # record so a reader can see which of the two quantities set it.
        bound = max(b.extent, relocated_floor)
        if d >= bound:
            relocated.append({"ligand": b.key, "shift_A": round(d, 2),
                              "bound_A": round(bound, 2),
                              "own_extent_A": round(b.extent, 2),
                              "floor_A": relocated_floor})

    n_before = sum(i.n_heavy for i in before)
    n_after = sum(i.n_heavy for i in after)
    out = {
        "n_instances_before": len(before),
        "n_instances_after": len(after),
        "n_heavy_atoms_before": n_before,
        "n_heavy_atoms_after": n_after,
        "instances_lost": [i.summary() for i in lost],
        "instances_gained": [i.summary() for i in gained],
        "atoms_lost": atoms_lost,
        "atoms_gained": atoms_gained,
        "atoms_renamed": renamed,
        "element_counts_changed": el_changed,
        "occupancy_changed": occ_changed,
        "code_changed": code_changed,
        "moved_beyond_tolerance": moved,
        "moved_tolerance_A": moved_tolerance,
        "relocated": relocated,
        "relocated_floor_A": relocated_floor,
    }
    # Derived from the categories, so a category added to the record cannot be
    # left out of the verdict by an expression that names its own subset.
    out["changed"] = [k for k in MUST_NOT_HAPPEN if out[k]]
    out["preserved"] = not out["changed"]
    out["preserved_excludes"] = (
        "B factors, altloc labels, atom order, any displacement inside "
        "relocated_floor_A or the instance's own extent, a redistribution of "
        "the same occupancy values between atoms of one instance, and an "
        "atom-name exchange between atoms that also moved")
    return out


NAMED_PER_CATEGORY = 6


def _listing(items: list, render, n_named: int = NAMED_PER_CATEGORY) -> str:
    """Up to `n_named` entries, with the denominator whenever it truncates.

    A one-line summary of a model carrying many instances is unreadable in
    full, so the list is truncated and states how many entries it stands for.
    """
    shown = ", ".join(render(x) for x in items[:n_named])
    if len(items) > n_named:
        shown += f" ({n_named} of {len(items)} named)"
    return shown


def _occ(values: list) -> str:
    return "/".join(f"{v:g}" for v in values)


def summarise_diff(d: dict) -> str:
    """One line describing everything a `diff` found, for a person to read.

    Every populated category appears in it. This sentence is the whole report
    of the diff in the refinement result, in the water-pruning record and in
    the text both drivers print, so a category left out of it would be
    reported nowhere.

    It is defined here once so that every caller gives the same description,
    and it stays on one line because the callers embed it in a message.
    """
    bits = []
    if d.get("instances_lost"):
        bits.append("ligands gone: "
                    + _listing(d["instances_lost"], lambda i: i["key"]))
    if d.get("instances_gained"):
        bits.append("ligands appeared: "
                    + _listing(d["instances_gained"], lambda i: i["key"]))
    if d.get("atoms_lost"):
        bits.append("atoms gone: " + _listing(
            d["atoms_lost"],
            lambda x: f"{x['ligand']} ({_listing(x['atoms'], str)})"))
    if d.get("atoms_gained"):
        bits.append("atoms appeared: " + _listing(
            d["atoms_gained"],
            lambda x: f"{x['ligand']} ({_listing(x['atoms'], str)})"))
    if d.get("atoms_renamed"):
        bits.append("atoms renamed: " + _listing(
            d["atoms_renamed"],
            lambda x: f"{x['ligand']} {x['from']} to {x['to']}"))
    if d.get("element_counts_changed"):
        bits.append("element composition changed: " + _listing(
            d["element_counts_changed"], lambda x: x["ligand"]))
    if d.get("code_changed"):
        bits.append("component code changed: " + _listing(
            d["code_changed"], lambda x: f"{x['from']} to {x['to']}"))
    if d.get("occupancy_changed"):
        bits.append("occupancy changed: " + _listing(
            d["occupancy_changed"],
            lambda x: f"{x['ligand']} {_occ(x['before'])} to "
                      f"{_occ(x['after'])}"))
    # A relocated instance is named here with its displacement, so leaving it
    # out of the movement clause below drops nothing: that clause would report
    # the same shift against the smaller bound.
    relocated = d.get("relocated") or []
    if relocated:
        bits.append("relocated out of the volume it occupied: " + _listing(
            relocated,
            lambda x: f"{x['ligand']} by {x['shift_A']} A, bound "
                      f"{x['bound_A']} A"))
    moved = [x for x in (d.get("moved_beyond_tolerance") or [])
             if x["ligand"] not in {y["ligand"] for y in relocated}]
    if moved:
        bits.append(f"moved beyond {d.get('moved_tolerance_A', MOVED_A)} A: "
                    + _listing(moved,
                               lambda x: f"{x['ligand']} by {x['shift_A']} A"))
    if not bits:
        return (f"{d.get('n_instances_after', 0)} ligand instance(s), "
                f"{d.get('n_heavy_atoms_after', 0)} heavy atoms, every "
                f"component and atom present, none moved beyond "
                f"{d.get('moved_tolerance_A', MOVED_A)} A")
    # Both counts, so the figure a reader quotes carries its denominator.
    return (f"{d.get('n_instances_before', 0)} -> "
            f"{d.get('n_instances_after', 0)} ligand instance(s), "
            f"{d.get('n_heavy_atoms_before', 0)} -> "
            f"{d.get('n_heavy_atoms_after', 0)} heavy atoms; "
            + "; ".join(bits))


def assert_preserved(before: list, after: list, what: str = "this step") -> dict:
    """Raise unless the ligands came through unchanged in every respect that
    no step may change.

    `diff` lists those respects in `MUST_NOT_HAPPEN`, and its docstring states
    what the verdict does not cover. The guard raises so that a caller cannot
    proceed past a failed comparison: the exception is the control and the
    message is the report.
    """
    d = diff(before, after)
    # `diff` over two in-memory inventories always sets a boolean. The policy
    # for an unknown is stated here as well, so that this guard and the other
    # one in the package give the same answer: unknown raises.
    if d.get("preserved") is None:
        raise LigandLost(
            f"{what}: whether the ligands survived could not be determined. "
            f"{d.get('why', '')} This is not a pass.")
    if d["preserved"]:
        return d
    # Through `summarise_diff`, so the message cannot name a narrower set of
    # categories than the verdict was derived from.
    msg = (f"{what} did not preserve the ligands. {summarise_diff(d)}"
           f". Categories: {', '.join(d['changed'])}.")
    # A missing restraint dictionary is the usual cause of a loss and has
    # nothing to do with a code, occupancy or naming change, so the hint
    # follows the categories rather than being printed over all of them.
    if d["instances_lost"] or d["atoms_lost"] or d["element_counts_changed"]:
        msg += (
            " A refinement program that has no restraint dictionary for a "
            "component is the usual cause; check the monomer library with "
            "depverdict.ligand.restraints.coverage() and generate restraints "
            "before refining again.")
    raise LigandLost(msg)


def text_report(inv: list) -> str:
    lines = [f"{len(inv)} ligand instance(s), "
             f"{sum(i.n_heavy for i in inv)} heavy atoms"]
    codes: dict = {}
    for i in inv:
        codes[i.code] = codes.get(i.code, 0) + 1
    if codes:
        lines.append("  composition: " +
                     ", ".join(f"{n}x {c}" for c, n in
                               sorted(codes.items(), key=lambda kv: -kv[1])))
    for i in inv:
        alt = f" altloc {'/'.join(i.altlocs)}" if i.altlocs else ""
        occ = ",".join(f"{o:g}" for o in i.occupancies)
        lines.append(f"  {i.key:<16} {i.n_heavy:>3} heavy atoms  "
                     f"occ {occ:<10} mean B {i.mean_b:>6.1f}{alt}")
    return "\n".join(lines)
