# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which work is invoked when, declared as phases rather than as a sort.

The precondition and the phases, in the order they are worked:

    precondition            identify the components present. It
                            measures only and moves no atom, so it is
                            ranked ahead of the sequence and admitted
                            in every phase.
    refine                  a refinement of the whole model
    non_negotiable          standard geometry, backbone first
    protein_discretionary   clashes, rotamers and Ramachandran outliers
                            on the protein, corrected only where the
                            density supports the move
    ligand                  the user-inserted component and any ion,
                            once the protein is settled
    solvent                 the ordered waters, and the review of each
                            ion the depositor did not declare against
                            its own difference density, last

The driver measures the model again after every accepted cycle, so each
decision within a phase is taken on the current state.

A ranking orders the work and a phase gates it. `gate` admits a decision
only in a phase that owns its subject and route, except that a route
whose operations all measure and move no atom is admitted in every
phase. `driver.run` reads a refusal as the current phase having no
further work on offer, which holds because `policy` ranks earlier-phase
work first, and advances to the next phase. The sequence only moves
forward. A refused decision whose owning phase, as the gate reads its
subject from the model, has already been left is not run: the driver
records it under `left_behind_after_their_phase` and asks for the next
decision, and the same decision offered again ends the run with
`decision_refused`. A refused decision owned by the current phase or a
later one advances the run to it. A run offered work that no phase owns,
once every phase has been left, stops with `phases_exhausted`. A
decision that names no route cannot be placed; it is admitted and
recorded as unplaced.

Saturation is a full pass that produced no accepted change. It is not
"no issues remain": a non-negotiable that the density declines is still
outstanding and would be declined again on the next pass, so an exit
keyed on nothing remaining would not terminate. A phase that is left
reports what it left and why, so "none remained" and "three remained
and each was refused, with its measurement" are distinguishable.

Not decided here: whether an individual operation is right, which is
the branches' work, and whether a written model is kept, which is the
pre-write gate's and the driver's judge. This module decides only what
may be proposed now.
"""
from __future__ import annotations

#: The subjects, in the order they are worked: the protein, then the
#: ligand, then the solvent.
#:
#: The protein comes first because a ligand pose is only meaningful
#: against a pocket that has stopped moving. Waters come last, in a
#: phase of their own, because a water fills what the ligand leaves and
#: is reviewed once the ligand is settled.
#:
#: `policy` reads this tuple through its own accessors, so the ranking
#: and the phase table share one definition.
SUBJECT_ORDER = ("protein", "ligand", "solvent")

#: The distance within which a contact counts as coordinating a metal.
#: A metal-ligand distance depends on the metal and the donor, so the
#: bar is generous: it answers whether anything coordinates the ion at
#: all, not whether a bond is ideal.
METAL_COORDINATION_MAX_A = 3.0
#: How many such contacts describe a coordination sphere. A single
#: contact is as likely to be a clash as a coordinating bond.
METAL_COORDINATION_MIN_CONTACTS = 2

#: Whether an ion may be deleted is decided by the depositor's
#: `structural_ions` input, declared in `depverdict.inputs`, and not by
#: the two bars above. The coordinates cannot settle it: a coordination
#: distance does not separate a zinc held by three cysteines from a
#: sodium that sits near three carbonyls, nor a catalytic magnesium
#: from a cryoprotectant ion in a surface pocket. The bars measure
#: whether something is nearby, which is a different question from
#: whether the ion belongs to the protein's chemistry. They define how
#: a coordination sphere is counted ("this ion has 3 contacts within
#: 3.0 A"), for describing an ion to a depositor who supplied no list,
#: and no removal decision reads them.
#:
#: The default protects the ion. An ion the depositor did not declare
#: is removable only where its own difference density refutes it, and
#: an ion with no measurement at its site is protected. A declared ion
#: is never removable. A deleted structural metal cannot be recovered
#: from a deposited model, whereas a retained buffer ion is a flag that
#: can still be cleared by hand.
ION_DEFAULT_WHEN_NOT_DECLARED = "structural_unless_the_density_refutes_it"


def parse_structural_ions(value):
    """The depositor's list, from the string a transport carries.

    Three states are kept apart:

      * `""` or `None`  -> `None`: no list was supplied. No ion is
        declared, so each is reviewed against its own difference
        density.
      * `"none"`        -> `frozenset()`: the depositor states that
        none of them is structural. Each is reviewed against its own
        difference density.
      * `"A/301,B/301"` -> those two, which are never removed; every
        other ion is reviewed.

    An empty list and an absent list are distinguished so that the
    depositor's statement that no ion is structural is not read as
    silence. Both leave every ion to the density review. They differ in
    what the record says the depositor stated, and a run given no list
    asks the depositor which ions are structural.

    `none` (also `no` and `nil`, in any case) is a sentinel and not a
    residue. A `CHAIN/SEQID` always carries a `/`, so the two cannot
    collide. Entries are separated by commas or semicolons.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() in ("none", "no", "nil"):
        return frozenset()
    out = set()
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.add(part)
    return frozenset(out) if out else None


#: How negative the difference map must be to refute an undeclared ion.
#:
#: The same value `refine.waters` applies to a water. It is declared
#: separately because the two are separate decisions about separate
#: kinds of atom, and a shared constant would couple them. A value this
#: negative is the map indicating that no atom belongs at that
#: position, which is different from weak density.
ION_REFUTED_SIGMA = -3.0


def ion_is_removable(where, *, structural_ions=None,
                     density_refutes=None) -> dict:
    """Whether this ion may be deleted, and on whose authority.

    Four states:

      * Declared structural -> never removable, whatever the density.
        The depositor has stated it is part of the structure and no
        measurement here outranks that.
      * Not declared, and the density refutes it -> removable, on the
        authority of the difference map. The map indicates that no
        atom belongs there, which is evidence about the crystal rather
        than about a statistic.
      * Not declared, and the density does not refute it -> protected.
        A structural metal and a buffer ion cannot be told apart here,
        and a validation statistic does not decide it: a zinc held by
        three cysteines shows contacts under `2.3` Angstrom, so a
        clash metric flags it, and deleting it would improve that
        metric while destroying the site.
      * Not declared, and the density was not measured -> protected.

    An ion is not declared where a list was supplied that does not name
    it, and where no list was supplied at all. A list that leaves an
    ion off states that the ion is not part of the structure. It does
    not state that the ion is absent from the crystal, so the same
    measurement decides in both cases. `declared` in the verdict says
    whether a list was supplied, so the record keeps the two apart.

    `density_refutes` is a measurement: mFo-DFc at the ion's own
    position below `ION_REFUTED_SIGMA`. `None` means it was not
    measured, which is not the same as measured and negative and does
    not license a deletion.

    Returns a verdict with its reason rather than a bare boolean,
    because four states collapse to two booleans and a caller has to
    be able to say which one it is looking at.
    """
    key = str(where or "").strip()
    declared_set = (None if structural_ions is None else
                    {str(x).strip() for x in structural_ions
                     if str(x).strip()})

    if declared_set is not None and key in declared_set:
        return {
            "removable": False,
            "where": key,
            "declared": True,
            "authority": "the depositor",
            "because": ("the depositor declared this ion as part of "
                        "the structure, which no measurement here "
                        "outranks"),
        }

    # Not declared. The density decides, and only a refutation counts.
    listed = (
        f"a structural-ion list was supplied naming "
        f"{len(declared_set)} ion(s) and this is not one of them"
        if declared_set is not None else
        "no structural-ion list was supplied")
    if density_refutes is True:
        return {
            "removable": True,
            "where": key,
            "declared": declared_set is not None,
            "authority": "the difference map",
            "because": (
                f"{listed}, and the difference map refutes this ion at "
                f"below {ION_REFUTED_SIGMA} sigma, which is the map "
                f"stating there should not be an atom here rather than "
                f"a statistic improving when it is removed"),
        }

    return {
        "removable": False,
        "where": key,
        "declared": declared_set is not None,
        "authority": None,
        "because": (
            f"{listed} and the difference map does not refute this ion"
            + (", and it was not measured"
               if density_refutes is None else "")
            + ". Nothing here can tell a structural metal from a "
              "buffer one: a zinc held by three cysteines shows "
              "contacts under 2.3 Angstrom, so a clash metric calls "
              "it a problem and deleting it would improve that metric "
              "while destroying the site. Supply --structural-ions to "
              "declare it, or supply maps so the density can decide"),
    }


def density_refutes(min_fofc_sigma):
    """Whether one mFo-DFc value at an ion refutes it.

    `True` where the value is below `ION_REFUTED_SIGMA`, `False` where
    it is not, and `None` where no number was measured. The three are
    kept apart because `ion_is_removable` reads `None` as not measured,
    which protects the ion.
    """
    if isinstance(min_fofc_sigma, bool) or \
            not isinstance(min_fofc_sigma, (int, float)):
        return None
    return float(min_fofc_sigma) < ION_REFUTED_SIGMA


def ion_density_from_state(state) -> dict:
    """mFo-DFc at each non-polymer residue of a state record, by site.

    Read from `density.per_residue_fit.non_polymer`, which the state
    record fills from `diagnose.density.residue_density` on the map the
    state was measured with: `min_fofc_sigma` is the lowest mFo-DFc, in
    sigma, over the residue's heavy atoms, which for a monatomic ion is
    the value at the ion's own position.

    Keyed `CHAIN/SEQID`. Each value carries `min_fofc_sigma` and the
    instrument that measured it.

    ON NOTHING: SILENT. A record with no map, or with no such node,
    gives an empty mapping, so every ion reads as not measured and is
    protected.
    """
    node = (((state or {}).get("density") or {})
            .get("per_residue_fit") or {}).get("non_polymer")
    if not isinstance(node, dict) or node.get("status") != "MEASURED":
        return {}
    out = {}
    for r in node.get("value") or []:
        if isinstance(r, dict) and r.get("where"):
            out[str(r["where"])] = {
                "min_fofc_sigma": r.get("min_fofc_sigma"),
                "comp": r.get("resname"),
                "measured_by": node.get("measured_by")}
    return out


def ion_pairs(value) -> list:
    """`ions_to_remove` as `(chain, seqid)` pairs.

    Accepts a sequence of two-element pairs, the form
    `refine.run.review_waters` takes, whether tuples or the lists a
    serialised decision carries. Raises `ValueError` on any entry that
    is not a pair with an integer residue number, because a removal
    instruction that cannot be read cannot be checked.
    """
    out = []
    for item in value or ():
        if isinstance(item, (str, bytes)) or \
                not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                f"{item!r} is not a (chain, seqid) pair")
        c, n = item
        try:
            out.append((str(c), int(n)))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{item!r} carries no integer residue number") from exc
    return out


def is_monatomic_ion_instance(inst) -> bool:
    """`_is_monatomic_ion` on a `ligand.inventory` instance."""
    atoms = list(getattr(inst, "atoms", None) or [])
    if len(atoms) != 1:
        return False
    name = str(getattr(atoms[0], "element", "") or "").upper()
    return bool(name) and name not in _NOT_AN_ION


def set_aside_named_ions(inv: list, pairs) -> tuple:
    """Split an inventory into the instances still compared and the
    monatomic ions named for removal.

    An instance is set aside only where its `(chain, seqid)` is named in
    `pairs` AND it is a monatomic ion. A named residue that is not an
    ion stays in the comparison, so its loss is still a loss.

    Returns `(kept, set_aside)`.
    """
    want = {(str(c), int(n)) for c, n in (pairs or ())}
    kept, aside = [], []
    for inst in inv or []:
        if (str(inst.chain), int(inst.seqid)) in want and \
                is_monatomic_ion_instance(inst):
            aside.append(inst)
        else:
            kept.append(inst)
    return kept, aside


#: What `inputs.structural_ions` in a state record means, carried
#: beside the list so the record reads on its own.
STRUCTURAL_IONS_INPUT_MEANS = (
    "the depositor's list of structural ions, as the run was given it. "
    "`declared: false` means no list was supplied. A declared ion is "
    "never removed; every other modelled ion is reviewed against its "
    "own difference density in the solvent phase and removed only "
    "where the map refutes it")


def structural_ions_input(parsed) -> dict:
    """The depositor's parsed list as a state record carries it.

    `parsed` is the output of `parse_structural_ions`. The driver
    writes this under `inputs.structural_ions` of each state it hands
    to a chooser, so a policy reading only the state decides on the
    same list the phase gate applies.
    """
    return {"declared": parsed is not None,
            "ions": sorted(parsed or ()),
            "means": STRUCTURAL_IONS_INPUT_MEANS}


class Phase:
    """One stage, with what it may propose and when it may be left."""

    def __init__(self, name, *, subjects, routes, exit_when,
                 what_it_is, cannot=(), ion_routes=(),
                 whole_model_routes=()):
        self.name = name
        self.subjects = tuple(subjects)
        self.routes = tuple(routes)
        self.exit_when = exit_when
        self.what_it_is = what_it_is
        self.cannot = tuple(cannot)
        self.ion_routes = tuple(ion_routes)
        self.whole_model_routes = tuple(whole_model_routes)

    def admits(self, subject: str, route: str) -> bool:
        """Whether this phase may propose that work at all. A route in
        `whole_model_routes` works the whole model, so it is admitted
        whatever subject the gate read."""
        return ((subject in self.subjects and route in self.routes)
                or route in self.whole_model_routes)

    def admits_on_an_ion(self, route: str) -> bool:
        """Whether this phase may propose that route on a monatomic ion.

        An ion's subject is `ligand`, which orders the work that moves
        it with the ligand. Its review against its own difference
        density runs with the waters, after the ligand has settled, so
        the phase that runs it names the route here rather than taking
        `ligand` as a subject, which would admit every ligand route on
        every ligand.
        """
        return route in self.ion_routes

    def __repr__(self):                                       # noqa: D105
        return f"<Phase {self.name}>"


#: Every route the engine knows, grouped by the phase that owns it. The
#: gate admits a route only where a phase owns it or every operation on
#: it measures without moving an atom, and
#: `tests/test_orchestrate_phases.py` asserts that every route the
#: policy knows satisfies one of the two.
#:
#: In this tier `covalent_geometry`, `covalent_geometry_by_refinement`
#: and `planarity` carry operations that write coordinates.
#: `link_angle` carries one operation, `link.resolve_flagged_angle`,
#: which measures only and moves no atom: it reports that a LINK angle
#: is out. It is listed here because the diagnostic belongs to standard
#: geometry, and as a measurement it is admitted in every phase.
NON_NEGOTIABLE_ROUTES = ("covalent_geometry",
                         "covalent_geometry_by_refinement",
                         "link_angle",
                         # Planarity, which the standard names beside
                         # bond length, bond angle and chirality. It
                         # has its own route because the operation
                         # that addresses it has not been judged
                         # independently, so it is not ranked on the
                         # rate measured for the bond-angle correction.
                         "planarity",
                         # Chirality, the fourth: a standard residue's
                         # CA read at the hand opposite to the one its
                         # code declares.
                         "ca_hand")
DISCRETIONARY_ROUTES = ("declash", "rotamer_ncs", "flip",
                        # `coot_rsr` is not admitted: all-atom
                        # real-space refinement through Coot is a
                        # direct command and not a loop route.
                        "real_space_refit",
                        "sidechain_truncation",
                        # The local rotamer outliers, offered a library
                        # rotamer where this model's own density
                        # supports one. Its own route: the target is
                        # chosen on the map and not by consensus.
                        "rotamer_by_density")
#: The route of the whole-model refinement, which is the first phase.
BASELINE_ROUTES = ("baseline_refinement",)
#: Waters last: the unsupported ones are removed, then ordered waters are
#: placed at unmodelled difference density.
SOLVENT_ROUTES = ("prune_solvent", "place_waters")
#: The route the solvent phase admits on a monatomic ion: the review of
#: an ion the depositor did not declare against its own difference
#: density, which removes it only where the map refutes it.
ION_REVIEW_ROUTES = ("prune_solvent",)

def deletion_routes() -> frozenset:
    """Routes carrying an operation that removes atoms.

    Derived from the operations' own claims (`policy.CLAIMS_DELETION`),
    so an operation added later changes this set without a list being
    edited.

    A route is a deletion route if any operation on it deletes. That is
    the opposite quantifier from `_measurement_routes`, for the opposite
    reason: admitting a measurement everywhere is safe only if nothing
    on the route writes, while protecting an ion is safe only if no
    deleting operation on the route escapes the protection.

    The structural-ion protection applies to these routes and to no
    others. A route that moves an ion leaves it in the model with its
    element. A deletion removes it, and that cannot be recovered from a
    deposited structure.
    """
    from . import policy as _policy
    out = set()
    for op in _policy.OPERATIONS:
        if op.claims != _policy.CLAIMS_DELETION:
            continue
        r = _policy.ROUTE_OF_OPERATION.get(op.name)
        if isinstance(r, str):
            out.add(r)
    return frozenset(out)
#: The ligand's own routes: identifying it, which moves no atom, and
#: rebuilding a centre modelled at the opposite hand to its declared
#: definition, which moves that component's atoms. The driver holds the
#: rebuild's write to the ligand inventory with only the rebuilt
#: component's position set aside (`driver.LIGAND_ROUTES_HOLDING_THE_REST`).
LIGAND_ROUTES = ("component_identity", "ligand_hand")

#: The route of the one whole-model refinement proposed once a hand
#: correction has been kept and none is left to propose
#: (`policy.follow_up_refinement`). It names no residue and
#: falls due in the phase that ran that correction, so the phases that run
#: hand corrections, and the one between them, admit it on the whole model
#: rather than on a subject. The solvent phase does not: it touches neither
#: the protein nor the ligand.
FOLLOW_UP_ROUTES = ("follow_up_refinement",)

#: The subject the gate records for a decision on a whole-model route.
WHOLE_MODEL = "whole model"

PHASES = (
    Phase(
        "refine",
        subjects=("protein",),
        # The whole-model refinement, and only that. The targeted
        # restrained refinement, which corrects named backbone outliers
        # and needs a report naming them, belongs to the next phase, so
        # this phase has work to propose where no report is available.
        routes=BASELINE_ROUTES,
        exit_when="no_accepted_change",
        what_it_is=(
            "a refinement of the whole model by standard procedure, "
            "proposed once and judged on the free set. It is not "
            "proposed where the arm cannot reproduce the model's own "
            "displacement treatment, which is a ruling-out and not a "
            "failure, and the run carries on either way"),
        cannot=("fix an individual outlier: that is the next phase",
                "touch a ligand or a water as its target, although a "
                "refinement moves every atom in the model"),
    ),
    Phase(
        "non_negotiable",
        subjects=("protein",),
        routes=NON_NEGOTIABLE_ROUTES,
        whole_model_routes=FOLLOW_UP_ROUTES,
        exit_when="no_accepted_change",
        what_it_is=(
            "standard geometry, which holds whatever the data says. "
            "Backbone before side chain, by the branch order: a "
            "main-chain outlier goes to a restrained refinement and a "
            "side-chain one to a local rotation the density can "
            "refuse"),
        cannot=("touch a clash, a rotamer or a Ramachandran outlier",
                "touch a ligand or a water"),
    ),
    Phase(
        "protein_discretionary",
        # Protein only. A clashing water is not cleared during protein
        # work: waters have a phase of their own, after the ligand.
        subjects=("protein",),
        routes=DISCRETIONARY_ROUTES,
        whole_model_routes=FOLLOW_UP_ROUTES,
        exit_when="no_accepted_change",
        what_it_is=(
            "clashes, rotamers and Ramachandran outliers on the "
            "PROTEIN, fixed only where this model's own density "
            "supports the move. A flag that accurately describes weak "
            "data is left alone"),
        cannot=("run before every non-negotiable pass has saturated",
                "touch a ligand or a water: each has a later phase",
                "delete a water or an ion: neither is a protein row, "
                "and `prune_solvent` belongs to the solvent phase"),
    ),
    Phase(
        # The user's inserted component and any ion, worked once the
        # protein is settled. Waters have a phase of their own, after
        # this one.
        "ligand",
        subjects=("ligand",),
        routes=LIGAND_ROUTES + NON_NEGOTIABLE_ROUTES
        + DISCRETIONARY_ROUTES,
        whole_model_routes=FOLLOW_UP_ROUTES,
        exit_when="no_accepted_change",
        what_it_is=(
            "the user-inserted component and any ion, worked only "
            "once the protein is frozen, because a pose is only "
            "meaningful against a pocket that has stopped moving"),
        cannot=("run before the protein phases have saturated",
                "touch a water: that is the last phase",
                "decide whether an ion is structural. That is the "
                "depositor's statement, through `structural_ions`. An "
                "ion the list does not name is reviewed against its "
                "own difference density in the solvent phase"),
    ),
    Phase(
        # Waters last, in a phase of their own. The water review is
        # whole-model and one operation: it triages every ordered water
        # in one call rather than taking targets, so a separate phase
        # expresses "run this when everything else has stopped
        # changing", and its timing does not depend on how a
        # recommendation ranks against the ligand's.
        #
        # It follows the ligand because a water fills what the ligand
        # leaves: picking waters against a pose that is still moving
        # places solvent in a site the ligand will occupy.
        "solvent",
        subjects=("solvent",),
        routes=SOLVENT_ROUTES + DISCRETIONARY_ROUTES,
        # The density review of the ions the depositor did not declare
        # runs here, once the ligand has settled, on the prune route.
        ion_routes=ION_REVIEW_ROUTES,
        exit_when="no_accepted_change",
        what_it_is=(
            "the ordered waters, last, once the protein is frozen and "
            "the ligand is settled. A water fills what the ligand "
            "leaves, so this cannot run earlier without placing "
            "solvent in a site the ligand will occupy. Each ion the "
            "depositor did not declare is reviewed here against its "
            "own difference density and removed only where the map "
            "refutes it"),
        cannot=("run before the protein and the ligand have saturated",
                "touch the protein or the ligand",
                "delete a declared ion, or an undeclared one whose own "
                "difference density does not refute it. The water "
                "triage is gated on water residue names; an ion leaves "
                "the model only where a decision names it in "
                "`ions_to_remove` and the structural-ion protection "
                "admits it"),
    ),
)

#: Identification is not a phase. It is a precondition: `phase_index`
#: ranks its route ahead of every phase, and it moves no atom, which
#: is what makes it safe to do first. Inside the loop a component is
#: identified and not recoded, and its geometry is corrected only once
#: the protein is settled. The end-to-end chain identifies every
#: component before the loop and before its baseline report, and
#: recodes one only where its coordinates are one current dictionary
#: stereoisomer exactly (`ligand.identify.identify_and_recode`).
#:
#: A component whose code is not in the dictionary cannot be refined
#: or scored: `density-fitness`, for one, stops with `missing
#: information for compound`.
PRECONDITIONS = ("ligand.identify_component",)


def _measurement_routes():
    """Routes every one of whose operations moves no atom.

    Derived from `policy.OPERATIONS`, never listed here, so a new
    operation changes this set without a list being edited.

    A measurement is admitted by every phase because the ordering
    governs what changes the model. A clash list, a per-residue density
    verdict or a MolProbity gate reading can be taken at any point
    without correcting anything out of turn. `PRECONDITIONS` holds
    identification for the same reason: it claims *measures only, moves
    no atom*.

    All or nothing, per route. A route carrying even one operation that
    writes coordinates is not a measurement route, because admitting it
    everywhere would admit that write everywhere.
    """
    from . import policy as _policy
    by_route = {}
    for op in _policy.OPERATIONS:
        r = _policy.ROUTE_OF_OPERATION.get(op.name)
        if not isinstance(r, str):
            continue
        by_route.setdefault(r, []).append(
            op.claims == _policy.CLAIMS_NOTHING)
    return frozenset(r for r, flags in by_route.items() if all(flags))


def phase_named(name: str) -> Phase:
    for p in PHASES:
        if p.name == name:
            return p
    raise KeyError(f"no phase named {name!r}; the phases are "
                   f"{[p.name for p in PHASES]}")


def admits(phase_name: str, subject: str, route: str) -> bool:
    """Whether the named phase may propose that subject and route."""
    return phase_named(phase_name).admits(subject, route)


def next_phase(name: str):
    """The phase after this one, or None at the end of the sequence."""
    names = [p.name for p in PHASES]
    i = names.index(name)
    return PHASES[i + 1] if i + 1 < len(names) else None


def saturated(history: list, phase_name: str) -> dict:
    """Whether this phase has stopped producing accepted changes.

    Saturation is a pass with no accepted change, not an empty issue
    list. A non-negotiable the density declines stays outstanding and
    is declined again next pass, so an exit keyed on "nothing remains"
    would never fire.

    The record lists what the phase left behind, with the reason for
    each refusal, so "none remained" and "three remained, each refused
    with its measurement" are distinguishable.
    """
    mine = [h for h in (history or []) if h.get("phase") == phase_name]
    if not mine:
        return {"saturated": False, "passes": 0, "accepted": 0,
                "why": "this phase has not run"}
    accepted = [h for h in mine if h.get("accepted")]
    last = mine[-1]
    refused = [h for h in mine if not h.get("accepted")]
    return {
        "saturated": not last.get("accepted"),
        "passes": len(mine),
        "accepted": len(accepted),
        "left_behind": [
            {"where": h.get("where"), "route": h.get("route"),
             "why_refused": h.get("why")} for h in refused],
        "why": (f"{len(accepted)} accepted and {len(refused)} refused "
                f"over {len(mine)} pass(es). "
                + ("the last pass accepted nothing, so no further "
                   "pass of this phase would differ"
                   if not last.get("accepted") else
                   "the last pass accepted a change, so another is "
                   "worth running")),
        "what_this_does_not_say": (
            "that nothing is left. A refusal on the density is an "
            "answer and the row stays outstanding; this says only "
            "that further passes of THIS phase would not change it"),
    }


#: Components that are neither protein nor a ligand of interest.
#:
#: This set is deliberately wider than `refine.waters.WATER_NAMES`,
#: the set the prune operation acts on: it adds `SOL` and `H2O`. The
#: two answer different questions. This one asks "is this solvent, for
#: ordering purposes". A name it misses, and gemmi does not tabulate
#: as water, is ordered as a ligand, one phase earlier. The
#: operation's narrower set decides what is deleted.
_SOLVENT_NAMES = frozenset({"HOH", "DOD", "WAT", "SOL", "H2O"})


def _subject_of(row_or_rec, state=None) -> str:
    """Whose defect this is: the protein, solvent, or a ligand.

    This is the single definition. `policy` delegates to it, so the
    ranking and the phase table classify a row the same way.

    Read from the component, not from the operation. The same operation
    corrects a protein bond and a ligand bond, so keying on the
    operation would put both in one tier. A name in `_SOLVENT_NAMES`,
    or one gemmi tabulates as water, is solvent; an amino acid or a
    nucleotide is protein; any other component is a ligand.

    Defaults to `protein` where the component is unknown. A row that
    cannot be attributed is more likely polymer than not, and a protein
    correction ordered too early costs nothing, whereas a ligand
    correction ordered too early is fitted against a pocket that then
    moves.
    """
    comp = ""
    for field in ("comp", "resname", "component", "code"):
        v = (row_or_rec or {}).get(field)
        if isinstance(v, str) and v.strip():
            comp = v.strip().upper()
            break
    if not comp:
        extra = (row_or_rec or {}).get("extra") or {}
        v = extra.get("comp") or extra.get("resname")
        if isinstance(v, str):
            comp = v.strip().upper()
    if not comp:
        return "protein"
    if comp in _SOLVENT_NAMES:
        return "solvent"
    try:
        import gemmi as _g
        info = _g.find_tabulated_residue(comp)
        if info is not None:
            if info.is_water():
                return "solvent"
            if info.is_amino_acid() or info.is_nucleic_acid():
                return "protein"
    except Exception:                                         # noqa: BLE001
        pass
    return "ligand"


def subject_rank(r: dict) -> int:
    """Where this recommendation's subject sits in `SUBJECT_ORDER`.

    Public, because the ranking in `policy` calls it from another
    module.
    """
    s = _subject_of(r)
    try:
        return SUBJECT_ORDER.index(s)
    except ValueError:
        return len(SUBJECT_ORDER)


#: Elements that are never an ion worth protecting on their own.
#: Carbon, nitrogen, oxygen and sulfur as a lone residue are far more
#: likely a modelling fragment or a misread peak than a coordinating
#: centre.
_NOT_AN_ION = frozenset({"C", "N", "O", "S", "H", "D"})


def _is_monatomic_ion(res) -> bool:
    """Whether this residue is a single-atom ion.

    An operational definition: a residue carrying exactly one atom whose
    element is not C, N, O, S, H or D is treated as an ion. ZN, MG, CA,
    NA, CL, BR and FE all satisfy it.

    Applies to monatomic ions only. A polyatomic ion such as sulfate,
    phosphate, acetate or nitrate carries several atoms, reads as an
    ordinary ligand here and is not covered by the ion protection. An
    undeclared polyatomic ion is therefore ordered and handled like any
    other ligand.
    """
    try:
        atoms = list(res)
    except Exception:                                         # noqa: BLE001
        return False
    if len(atoms) != 1:
        return False
    name = ""
    try:
        name = (atoms[0].element.name or "").upper()
    except Exception:                                         # noqa: BLE001
        return False
    return bool(name) and name not in _NOT_AN_ION


def _precondition_routes() -> frozenset:
    """Routes of the operations named in `PRECONDITIONS`.

    Derived from that tuple and the policy's route map, so the
    precondition is stated once, as an operation, and its route follows.
    """
    from . import policy as _policy
    return frozenset(
        r for r in (_policy.ROUTE_OF_OPERATION.get(name)
                    for name in PRECONDITIONS)
        if isinstance(r, str))


def phase_index(rec: dict) -> int:
    """Where in the pipeline this recommendation's work belongs.

    This is the ranking's outermost key, so the order `policy` proposes
    work in and the order the gate admits it in have one definition.
    `driver.run` advances the phase when the top-ranked decision is not
    owned by the current phase, inferring that the phase has nothing
    left, and the gate only moves forward. That inference requires the
    ranking to put earlier-phase work first, and sorting on this index
    provides it: a whole-model refinement, in the first phase, sorts
    ahead of a covalent correction whatever their clearance rates.

    The subject is read from the component where the record carries
    one, otherwise from the route when exactly one single-subject phase
    owns it, otherwise the unattributed default. A whole-model
    recommendation names no residue by design. `policy` attaches the
    component read from the model to every recommendation before it
    ranks, so for a recommendation this matches the gate. A decision
    carries no component, and on a route several phases declare this
    reading can differ from the gate's, which reads the model at the
    decision's site; `driver.run` therefore takes a refused decision's
    owner from the gate's verdict and not from this index.

    A precondition sorts before the pipeline, at index -1. Identifying
    a component moves no atom and has to be settled before anything
    runs: a component code no dictionary defines stops a refinement.

    Any other route that only measures sorts with the work it informs,
    which is the earliest phase that declares the route. A diagnostic
    therefore does not outrank a correction of an earlier phase, and is
    not taken before a refinement that moves every atom. A measuring
    route no phase declares sorts with the first phase, because it
    changes nothing.

    A recommendation no phase owns sorts last, at index `len(PHASES)`,
    and the gate reports it as owned by no phase when it is offered.
    One that names no route sorts there too.
    """
    route = (rec or {}).get("route")
    if not isinstance(route, str):
        return len(PHASES)
    if route in _precondition_routes():
        return -1
    if route in _measurement_routes():
        for i, ph in enumerate(PHASES):
            if route in ph.routes:
                return i
        return 0
    has_comp = any(isinstance((rec or {}).get(k), str)
                   and (rec or {}).get(k).strip()
                   for k in ("comp", "resname", "component", "code"))
    if has_comp:
        subject = _subject_of(rec)
    else:
        owners = [ph for ph in PHASES if route in ph.routes]
        if len(owners) == 1 and len(owners[0].subjects) == 1:
            subject = owners[0].subjects[0]
        else:
            subject = UNATTRIBUTED
    for i, ph in enumerate(PHASES):
        if ph.admits(subject, route):
            return i
    return len(PHASES)


def subject_at(model: str, where) -> dict:
    """Whose defect sits at `where` in this model, read from the model.

    The model is the authority, not the recommendation. A row carries
    whatever its producer put on it and a decision carries a declared
    subset of fields, so keying the phase gate on a row's `comp` would
    make the gate depend on which branch produced the row.

    `where` is the `CHAIN/SEQID` form. A row that names no residue
    cannot be attributed, and that is reported rather than guessed: see
    `UNATTRIBUTED`.
    """
    out = {"where": where, "subject": None, "comp": None,
           "how": None}
    if not isinstance(where, str) or "/" not in where:
        out["how"] = ("the row names no CHAIN/SEQID, so the model "
                      "cannot be asked what is there")
        return out
    chain_id, _, seq = where.partition("/")
    try:
        import gemmi
        st = gemmi.read_structure(str(model))
        st.setup_entities()
    except Exception as exc:                                  # noqa: BLE001
        out["how"] = f"the model could not be read: {exc}"
        return out
    want = seq.strip()
    for model_obj in st:
        for ch in model_obj:
            if ch.name != chain_id.strip():
                continue
            for res in ch:
                if str(res.seqid.num) == want:
                    out["comp"] = res.name
                    out["subject"] = _subject_of({"comp": res.name})
                    # The atom count and the elements, so a caller can
                    # recognise a monatomic ion. `_subject_of` returns
                    # `ligand` for ZN and for a drug alike, which
                    # suits the ordering; the ion protection needs to
                    # know which is which.
                    out["n_atoms"] = len(res)
                    out["elements"] = sorted(
                        {a.element.name for a in res})
                    out["is_monatomic_ion"] = _is_monatomic_ion(res)
                    out["how"] = (f"read from the model: "
                                  f"{chain_id}/{want} is {res.name}")
                    return out
        break
    out["how"] = (f"{where} was not found in the model, so the "
                  f"subject is unattributed")
    return out


#: What an unattributed row is treated as.
#:
#: A row the model cannot place is a row no phase can admit on its
#: subject. It is treated as the protein rather than refused, so the
#: work proceeds under the earliest phase: a protein correction ordered
#: too early costs nothing, whereas a ligand correction ordered too
#: early is fitted against a pocket that then moves.
#:
#: The gate records `subject_was_assumed`, so an unattributable row is
#: visible in the log.
UNATTRIBUTED = "protein"


def gate(decision: dict, *, model: str, phase_name: str,
         structural_ions=None, ion_density=None) -> dict:
    """Whether the current phase may run this decision.

    Returns a verdict with its reason rather than a bare boolean. A
    refusal means that the current phase does not own the work, or that
    the structural-ion protection refuses the deletion, in which case
    `refused_by` says so. `driver.run` advances the sequence on a
    refusal.

    `ion_density` is `ion_density_from_state` of the state the decision
    was taken on: mFo-DFc at each ion's own position. An ion with no
    entry reads as not measured and is protected. Where a deletion
    route meets ions and the protection admits every one, the verdict
    lists them under `ions_admitted_for_removal`, with the measurement
    for each under `ions`.
    """
    route = (decision or {}).get("route")
    at = subject_at(model, (decision or {}).get("where"))
    subject = at["subject"]
    assumed = False
    if subject is None and isinstance(route, str) and any(
            route in ph.whole_model_routes for ph in PHASES):
        # A whole-model route names no residue by design, and its phase
        # admits it on the route, whatever the subject.
        subject = WHOLE_MODEL
        at = dict(at)
        at["how"] = (f"the decision names no residue: {route} works the "
                     f"whole model, and a phase that declares it admits it "
                     f"as such")
    if subject is None:
        # A state-scope decision names no residue by design, so the
        # route decides the subject rather than the default. `S11` is
        # state-scope because the prune operation triages every water
        # itself and takes no targets, so its decision carries an
        # empty `where`, and the solvent phase admits it on the
        # subject its route implies.
        #
        # The route is used only where exactly one phase declares it
        # and that phase has one subject. The phase's subject is then
        # what the route is for, and with no residue named it is the
        # only source available.
        _by_route = [ph for ph in PHASES
                     if isinstance(route, str) and route in ph.routes]
        if len(_by_route) == 1 and len(_by_route[0].subjects) == 1:
            subject = _by_route[0].subjects[0]
            at = dict(at)
            at["how"] = (
                f"the decision names no residue, which a state-scope "
                f"branch does by design, so the subject is taken from "
                f"the route: {route} belongs to the "
                f"{_by_route[0].name} phase, whose subject is "
                f"{subject}")
        else:
            subject, assumed = UNATTRIBUTED, True

    ph = phase_named(phase_name)
    ok = ph.admits(subject, route) if isinstance(route, str) else False
    # A monatomic ion is reviewed on the routes the phase names for it,
    # whose subject is otherwise `ligand`.
    on_an_ion = (not ok and isinstance(route, str)
                 and bool(at.get("is_monatomic_ion"))
                 and ph.admits_on_an_ion(route))
    ok = ok or on_an_ion

    # The ion protection. A deletion route meeting a monatomic ion is
    # refused unless the ion is not declared in the depositor's
    # `structural_ions` list AND its own difference density refutes
    # it. The ions are the decision's own site, where that is a
    # monatomic ion, and every residue the decision names in
    # `ions_to_remove`. A named residue that is not a monatomic ion is
    # refused outright: the explicit list is the one path by which a
    # non-water leaves the prune operation.
    #
    # It is asked before the phase question and independently of it,
    # because the phase orders when work happens and this decides
    # whether this particular atom may be removed at all.
    ions_checked, ions_admitted = [], []

    def _refused_by_protection(because, **extra):
        out = {
            "admitted": False,
            "phase": phase_name,
            "subject": subject,
            "subject_was_assumed": assumed,
            "subject_read_how": at["how"],
            "comp": at["comp"],
            "route": route,
            "where": (decision or {}).get("where"),
            "refused_by": "the structural-ion protection",
            "ions": ions_checked,
            "because": because}
        out.update(extra)
        return out

    if isinstance(route, str) and route in deletion_routes():
        try:
            named = ion_pairs(((decision or {}).get("kwargs") or {})
                              .get("ions_to_remove"))
        except ValueError as exc:
            return _refused_by_protection(
                f"`ions_to_remove` cannot be read, so no ion it names "
                f"can be checked: {exc}")
        targets = []
        if at.get("is_monatomic_ion"):
            targets.append(((decision or {}).get("where"), at))
        for c, n in named:
            w = f"{c}/{n}"
            if any(t[0] == w for t in targets):
                continue
            at_w = subject_at(model, w)
            if not at_w.get("is_monatomic_ion"):
                return _refused_by_protection(
                    f"`ions_to_remove` names {w}, which is "
                    f"{at_w.get('comp') or 'not found in the model'} "
                    f"and not a monatomic ion. The explicit list removes "
                    f"ions only: {at_w.get('how')}")
            targets.append((w, at_w))
        for w, at_w in targets:
            meas = (ion_density or {}).get(str(w)) or {}
            fofc = meas.get("min_fofc_sigma")
            verdict_ion = dict(ion_is_removable(
                w, structural_ions=structural_ions,
                density_refutes=density_refutes(fofc)))
            verdict_ion.update({
                "comp": at_w.get("comp"),
                "min_fofc_sigma": fofc,
                "refuted_below_sigma": ION_REFUTED_SIGMA,
                "measured_by": meas.get("measured_by")})
            ions_checked.append(verdict_ion)
            if not verdict_ion["removable"]:
                return _refused_by_protection(
                    f"{at_w.get('comp')} at {w} is a monatomic ion and "
                    f"{route} would delete it: "
                    + verdict_ion["because"],
                    ion=verdict_ion)
            ions_admitted.append(str(w))

    # A measurement is admitted by every phase, because the ordering
    # governs what changes the model. The set is derived from the
    # operations' own claims.
    measuring = isinstance(route, str) and route in _measurement_routes()
    if measuring and not ok:
        return {
            "admitted": True,
            "measurement": True,
            "phase": phase_name,
            "subject": subject,
            "subject_was_assumed": assumed,
            "subject_read_how": at["how"],
            "comp": at["comp"],
            "route": route,
            "where": (decision or {}).get("where"),
            "because": (
                f"every operation on the {route} route moves no atom, "
                f"so it is admitted in any phase: the ordering governs "
                f"what CHANGES the model, not what measures it"),
        }

    verdict = {
        "admitted": ok,
        "phase": phase_name,
        "subject": subject,
        "subject_was_assumed": assumed,
        "subject_read_how": at["how"],
        "comp": at["comp"],
        "route": route,
        "where": (decision or {}).get("where"),
    }
    if ions_checked:
        verdict["ions"] = ions_checked
        verdict["ions_admitted_for_removal"] = ions_admitted
    if ok:
        verdict["because"] = (
            f"the {phase_name} phase owns {route} on a monatomic ion, "
            f"the review of an undeclared ion against its own "
            f"difference density" if on_an_ion else
            f"the {phase_name} phase owns {route} on a {subject} row")
        return verdict

    if not isinstance(route, str):
        # A decision the gate cannot classify is admitted and recorded
        # as unplaced. The contract of `driver.run` is that `choose`
        # is the caller's and owes only `operation_id` and `kwargs`;
        # a route is something `policy.decide_next` adds, so a caller
        # other than the policy supplies none. A gate that cannot
        # tell which phase owns a decision has no basis to refuse it,
        # and `unplaced` makes a run driven by such a caller visible
        # as unordered rather than reading as gated.
        verdict["admitted"] = True
        verdict["unplaced"] = True
        verdict["because"] = (
            "the decision names no route, so this gate cannot place it "
            "in a phase. It is admitted and recorded as unplaced: the "
            "ordering was NOT enforced for it")
        return verdict

    owner = [p.name for p in PHASES
             if p.admits(subject, route)
             or (at.get("is_monatomic_ion") and p.admits_on_an_ion(route))]
    verdict["owned_instead_by"] = owner
    verdict["because"] = (
        f"the {phase_name} phase does not own {route} on a {subject} "
        f"row"
        + (f"; {owner[0]} does" if owner else
           "; no phase does, which is a gap in the phase table and not "
           "a property of this structure"))
    return verdict
