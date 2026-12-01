# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The phase machine: what is invoked when, and what gates it.

The order these controls encode: a whole-model refinement, then standard
geometry on the protein, then the protein's clashes and rotamers where
density supports the move, then the ligand once the protein is settled,
and the waters last. With no list of structural ions from the depositor,
the gate admits no deletion of a monatomic ion.
"""
import pytest

from depverdict.orchestrate import phases as PH
from depverdict.orchestrate import policy as P


@pytest.fixture
def a_real_model(tmp_path):
    """A model that can be read, so `subject_at` classifies its components.

    `subject_at` returns early on a model it cannot open, before the
    line that classifies a component, so a control given an unreadable
    path exercises only that early return.

    Returns a path carrying one protein residue, one ligand and one
    water, so a control can assert a different subject for each rather
    than the unattributed default.
    """
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for seq, name, atom in (("126", "TRP", "CA"),
                            ("702", "PNM", "C1"),
                            ("901", "HOH", "O")):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(seq)
        a = gemmi.Atom()
        a.name = atom
        a.element = gemmi.Element("O" if atom == "O" else "C")
        a.pos = gemmi.Position(float(seq[0]), 1.0, 1.0)
        res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    out = tmp_path / "m.cif"
    st.make_mmcif_document().write_file(str(out))
    return str(out)


def test_the_gate_classifies_a_component_from_a_READABLE_model(
        a_real_model):
    """`subject_at` classifies a component it reads from the model.

    `subject_at` has two paths, and one returns before classifying.
    This exercises the other: protein, ligand and solvent are each read
    from a model that opens.
    """
    got = {}
    for where, want in (("A/126", "protein"), ("A/702", "ligand"),
                        ("A/901", "solvent")):
        out = PH.subject_at(a_real_model, where)
        got[where] = (out["subject"], out["comp"])
        assert out["subject"] == want, (where, out)
        # The subject is read from the model, not assumed.
        assert "read from the model" in (out["how"] or ""), out
    assert got["A/126"][1] == "TRP", got
    assert got["A/901"][1] == "HOH", got


def test_the_gate_refuses_a_ligand_in_the_protein_phases(a_real_model):
    """The protein phases refuse a covalent correction on a ligand.

    The subject is read from a model that opens, so the refusal is made
    on the subject. `test_the_protein_phases_refuse_the_users_ligand`
    covers the other path: with an unreadable model the subject is
    assumed, and the gate cannot refuse on it.
    """
    for phase in ("refine", "non_negotiable",
                  "protein_discretionary"):
        v = PH.gate({"route": "covalent_geometry", "where": "A/702"},
                    model=a_real_model, phase_name=phase)
        assert v["subject"] == "ligand", (phase, v)
        assert v["subject_was_assumed"] is False, (phase, v)
        assert v["admitted"] is False, (
            f"the {phase} phase admitted a LIGAND covalent correction: "
            f"{v}")
        assert v["owned_instead_by"] == ["ligand"], (phase, v)
    # The ligand phase admits it, so the refusal above is an ordering
    # and not a blanket block.
    v = PH.gate({"route": "covalent_geometry", "where": "A/702"},
                model=a_real_model, phase_name="ligand")
    assert v["admitted"] is True, v


def test_a_water_is_worked_in_the_SECOND_part_not_the_protein_one(
        a_real_model):
    """A water is worked in the solvent phase, after the protein and the
    ligand.

    The order has two parts, the protein and then everything else, and
    within the second part a water follows the ligand. Clearing a
    clashing water during protein work is common practice in manual
    refinement, and it is not the order this phase table encodes.
    """
    v = PH.gate({"route": "prune_solvent", "where": "A/901"},
                model=a_real_model, phase_name="solvent")
    assert v["subject"] == "solvent", v
    assert v["subject_was_assumed"] is False, v
    assert v["admitted"] is True, v

    # No earlier phase admits it, the ligand phase included. A phase
    # shared with the ligand would leave the timing to whichever
    # recommendation ranked higher.
    for phase in ("refine", "non_negotiable",
                  "protein_discretionary", "ligand"):
        r = PH.gate({"route": "prune_solvent", "where": "A/901"},
                    model=a_real_model, phase_name=phase)
        assert r["admitted"] is False, (phase, r)
        assert r["owned_instead_by"] == ["solvent"], (phase, r)


def test_the_subject_order_is_READ_from_one_definition(a_real_model):
    """The subject order has one definition, in `phases`, and the ranking
    reads it.

    `policy` reaches the order and the non-negotiable routes through
    accessors that return the `phases` objects, so the order the phase
    table enforces and the order the ranking expresses are one
    definition.
    """
    assert P._subject_order() == PH.SUBJECT_ORDER
    assert P._non_negotiable_routes() == PH.NON_NEGOTIABLE_ROUTES
    # The ranking uses it, shown through `_rank` rather than by reading
    # the constant: an accessor that nothing calls would satisfy the
    # two assertions above.
    recs = [{"route": "covalent_geometry", "where": "A/702",
             "comp": "PNM"},
            {"route": "declash", "where": "A/901", "comp": "HOH"},
            {"route": "declash", "where": "A/126", "comp": "TRP"}]
    order = P._rank([dict(r) for r in recs], P.ROUTE_EVIDENCE_DEFAULT)
    subjects = [PH._subject_of(r) for r in order]
    # Two parts: the protein, then everything that is not the protein,
    # with a water after the ligand inside the second part.
    assert subjects == ["protein", "ligand", "solvent"], subjects


def test_the_phase_order_is_the_operators_order():
    assert [p.name for p in PH.PHASES] == [
        "refine", "non_negotiable", "protein_discretionary", "ligand",
        "solvent"]
    # One subject per phase, which makes the timing of each step
    # unambiguous. A phase holding two subjects would leave the order
    # within it to the ranking.
    for ph in PH.PHASES:
        assert len(ph.subjects) == 1, (ph.name, ph.subjects)


def test_the_subject_order_is_TWO_PARTS():
    """Protein, then everything that is not the protein.

    Within the second part a water comes after the ligand, because a
    water fills what the ligand leaves.
    """
    assert PH.SUBJECT_ORDER == ("protein", "ligand", "solvent")
    assert PH.SUBJECT_ORDER[0] == "protein"
    assert PH.SUBJECT_ORDER.index("ligand") < \
        PH.SUBJECT_ORDER.index("solvent")

    # The phase table agrees, and each phase carries one subject, so
    # the order of the three tiers is the order of the phases.
    assert [p.subjects[0] for p in PH.PHASES] == [
        "protein", "protein", "protein", "ligand", "solvent"]
    # Water is last.
    assert PH.PHASES[-1].name == "solvent"
    assert PH.PHASES[-1].subjects == ("solvent",)


def test_the_non_negotiable_phase_refuses_a_clash():
    """The gate, not the sort.

    A ranking would only place the clash lower. Under the phase order
    a clash waits for standard geometry, and the gate is what makes it
    wait.
    """
    v = PH.gate({"route": "declash", "where": "A/126"},
                model="/nonexistent.cif",
                phase_name="non_negotiable")
    assert v["admitted"] is False
    assert v["owned_instead_by"] == ["protein_discretionary"]


def test_the_protein_phases_refuse_the_users_ligand():
    """With an unreadable model the subject is assumed, and the verdict
    says so.

    The decision is a covalent correction at a ligand's site. Covalent
    geometry is the non-negotiable tier, so this is the case where the
    subject outranks the class: the correction holds whatever the data
    says and still waits for the protein. Here the model cannot be
    read, so the assertion is that the assumption is recorded. The
    refusal is asserted in
    `test_the_gate_refuses_a_ligand_in_the_protein_phases`, on a model
    that opens.
    """
    for phase in ("refine", "non_negotiable",
                  "protein_discretionary"):
        v = PH.gate({"route": "covalent_geometry", "where": "A/702",
                     "comp": "PNM"}, model="/nonexistent.cif",
                    phase_name=phase)
        # The model cannot be read, so the subject is assumed protein
        # and the gate cannot refuse on the subject. The assumption is
        # recorded.
        assert v["subject_was_assumed"] is True, phase


def test_a_decision_the_gate_cannot_classify_is_ADMITTED():
    """A decision that names no route is admitted and recorded as unplaced.

    `driver.run`'s contract is that `choose` is the caller's and owes
    only `operation_id` and `kwargs`. A route is something
    `policy.decide_next` adds, so a caller other than the policy sends
    decisions that carry none.

    A gate that cannot establish which phase owns a decision has no
    basis to refuse it: an absence of information is not evidence that
    the work is out of turn. The verdict says the order was not
    enforced, so a run the gate could not order does not read as gated.
    """
    v = PH.gate({"operation_id": "stub.op", "where": "A/1"},
                model="/nonexistent.cif", phase_name="refine")
    assert v["admitted"] is True
    assert v["unplaced"] is True
    assert "NOT enforced" in v["because"]


def test_an_unattributable_row_is_recorded_as_assumed():
    """An unattributable row is treated as protein, and the assumption is
    recorded.

    Defaulting to protein is the conservative direction: a protein
    correction ordered too early costs nothing, while a ligand
    correction ordered too early is what the ordering exists to
    prevent. An unrecorded default would be indistinguishable from a
    measurement, so the verdict says the subject was assumed.
    """
    v = PH.gate({"route": "covalent_geometry", "where": "A/126"},
                model="/nonexistent.cif", phase_name="non_negotiable")
    assert v["subject_was_assumed"] is True
    assert v["subject"] == PH.UNATTRIBUTED
    assert "could not be read" in v["subject_read_how"]


def test_saturation_is_a_pass_with_no_accepted_change():
    """Not an empty issue list, which would never fire.

    A non-negotiable the density declines stays outstanding and is
    declined again next pass.
    """
    # A phase that has not run is not saturated.
    s = PH.saturated([], "non_negotiable")
    assert s["saturated"] is False
    assert "has not run" in s["why"]

    # A phase whose last pass was accepted is not saturated.
    h = [{"phase": "non_negotiable", "accepted": True}]
    assert PH.saturated(h, "non_negotiable")["saturated"] is False

    # A phase whose last pass accepted nothing is saturated.
    h = [{"phase": "non_negotiable", "accepted": True},
         {"phase": "non_negotiable", "accepted": False,
          "where": "A/126", "route": "covalent_geometry",
          "why": "the density declined it"}]
    s = PH.saturated(h, "non_negotiable")
    assert s["saturated"] is True
    assert s["accepted"] == 1
    # It reports what it left, with the reason. "None remained" and
    # "one remained and was refused" are different results.
    assert s["left_behind"] == [
        {"where": "A/126", "route": "covalent_geometry",
         "why_refused": "the density declined it"}]
    assert "does not say" in " ".join(s).lower() or \
        "what_this_does_not_say" in s


def test_saturation_counts_only_its_own_phase():
    """A later phase's acceptance must not un-saturate an earlier one."""
    h = [{"phase": "non_negotiable", "accepted": False},
         {"phase": "protein_discretionary", "accepted": True}]
    assert PH.saturated(h, "non_negotiable")["saturated"] is True
    assert PH.saturated(h, "protein_discretionary")["saturated"] \
        is False


def test_every_route_the_policy_knows_is_owned_by_some_phase():
    """A route in no phase can never be proposed under the gate.

    The gate stops a run with `phases_exhausted` when nothing owns a
    decision, so a route no phase admits could never run. This control
    fails on such a route before a run meets it.
    """
    # The invariant is behavioural: no route may dead-end the gate. Two
    # mechanisms satisfy it, a phase that admits the route and the
    # measurement path that admits a route moving no atom, and both
    # are consulted here. Reading `Phase.routes` alone would test only
    # the first and fail on a route the gate admits.
    known = sorted({r for r in P.ROUTE_OF_OPERATION.values()
                    if isinstance(r, str)})
    assert known, "the route map is empty, so this control is vacuous"
    # Over (phase, subject) pairs, not over phases alone. Probed with
    # one subject, a route owned only for solvent would read as owned
    # by no phase.
    dead = []
    for route in known:
        if any(ph.admits(subject, route)
               or route in PH._measurement_routes()
               for ph in PH.PHASES
               for subject in PH.SUBJECT_ORDER):
            continue
        dead.append(route)
    assert not dead, (
        f"no phase admits these routes, so the gate would stop a run "
        f"that proposed one with phases_exhausted: {dead}")


def test_the_measurement_path_does_not_admit_a_route_that_WRITES():
    """The bound on the measurement path: a route that writes is not on
    it.

    A route is a measurement route only if every operation on it moves
    no atom. One that writes coordinates is still gated, because
    admitting measurements in every phase would otherwise admit that
    write in every phase.
    """
    measuring = PH._measurement_routes()
    assert measuring, "nothing was classified, so this is vacuous"
    for route in measuring:
        ops = [o for o in P.OPERATIONS
               if P.ROUTE_OF_OPERATION.get(o.name) == route]
        assert ops, route
        for op in ops:
            assert op.claims == P.CLAIMS_NOTHING, (route, op.name,
                                                   op.claims)
    # A writing route is not in the set: declash moves atoms, and the
    # non-negotiable phase refuses it.
    assert "declash" not in measuring
    v = PH.gate({"route": "declash", "where": "A/1"},
                model="/nonexistent.cif", phase_name="non_negotiable")
    assert v["admitted"] is False
    assert not v.get("measurement")


def test_link_angle_is_a_diagnostic_and_fixes_nothing():
    """`link_angle` is a diagnostic route: it measures and moves no atom.

    `link_angle` sits in the non-negotiable tier beside
    `covalent_geometry`, and every operation on it claims *measures
    only, moves no atom*. The corrective route of the pair is
    `covalent_geometry`, which writes. The control keeps that
    difference visible to a reader of the tier.
    """
    ops = [o for o in P.OPERATIONS
           if P.ROUTE_OF_OPERATION.get(o.name) == "link_angle"]
    assert ops, "link_angle has no operations at all"
    assert all(o.claims == P.CLAIMS_NOTHING for o in ops), [
        (o.name, o.claims) for o in ops]
    # The corrective route in the tier is covalent_geometry, and it
    # writes.
    cov = [o for o in P.OPERATIONS
           if P.ROUTE_OF_OPERATION.get(o.name) == "covalent_geometry"]
    assert any(o.claims != P.CLAIMS_NOTHING for o in cov), [
        (o.name, o.claims) for o in cov]


def test_the_ranking_and_the_phase_table_agree():
    """The dependency the driver's gate rests on, asserted.

    The gate advances the phase when the top-ranked decision is not
    owned by the current phase, reasoning that the phase therefore has
    nothing further to offer. That is sound only because `_rank` puts
    earlier-phase work first. If the ranking stopped ordering by
    subject and class, the gate would advance prematurely and skip
    non-negotiable work.
    """
    T = P.ROUTE_EVIDENCE_DEFAULT
    recs = [{"route": "declash", "where": "A/1"},
            {"route": "covalent_geometry", "where": "A/2"}]
    order = [r["route"] for r in P._rank([dict(r) for r in recs], T)]
    assert order[0] == "covalent_geometry", order
    # The phase that owns the first comes before the phase that owns
    # the second.
    names = [p.name for p in PH.PHASES]
    first = next(p.name for p in PH.PHASES
                 if p.admits("protein", order[0]))
    second = next(p.name for p in PH.PHASES
                  if p.admits("protein", order[1]))
    assert names.index(first) <= names.index(second), (first, second)


def test_identification_is_a_precondition_and_not_a_phase():
    """Identifying a component moves no atom, so it runs before the
    sequence as a precondition. Correcting the component waits for the
    ligand phase."""
    assert PH.PRECONDITIONS == ("ligand.identify_component",)
    for ph in PH.PHASES:
        assert "ligand.identify_component" not in ph.routes, ph.name


def test_the_last_phase_has_no_successor():
    assert PH.next_phase("solvent") is None
    assert PH.next_phase("ligand").name == "solvent"
    assert PH.next_phase("refine").name == "non_negotiable"


def test_every_route_a_PHASE_declares_exists_in_the_policy():
    """The reverse direction: every route a phase declares is carried by
    an operation.

    `test_every_route_the_policy_knows_is_owned_by_some_phase` checks
    that no policy route can dead-end the gate. This checks the other
    direction: a phase declaring a route that no operation carries
    would read as a capability and could never be routed to.
    """
    known = {r for r in P.ROUTE_OF_OPERATION.values()
             if isinstance(r, str)}
    assert known, "the route map is empty, so this control is vacuous"
    invented = []
    for ph in PH.PHASES:
        for route in ph.routes:
            if route not in known:
                invented.append(f"{ph.name} declares {route}")
    assert not invented, (
        "these phases declare routes no operation carries, so the "
        "capability reads as available and can never fire: "
        + "; ".join(invented))


def test_an_ion_is_decided_by_the_DEPOSITOR_not_by_geometry():
    """Whether an ion may be deleted is the depositor's statement, not a
    distance rule.

    The distinction between a structural ion and a crystallographic
    one is not recoverable from the coordinates: a coordination
    distance cannot separate a zinc held by three cysteines from a
    sodium sitting near three carbonyls. The deciding input is
    therefore the depositor's list of structural ions.
    """
    # No list: nothing is removable, which is the safe direction.
    v = PH.ion_is_removable("A/301")
    assert v["removable"] is False
    assert v["declared"] is False
    assert "no structural-ion list was supplied" in v["because"]

    # Declared structural: protected, and for a different reason, which
    # the verdict states so that a caller can tell the two apart.
    v2 = PH.ion_is_removable("A/301", structural_ions=["A/301"])
    assert v2["removable"] is False
    assert v2["declared"] is True
    assert "depositor declared" in v2["because"]

    # Not in the list, once a list exists: a candidate for removal,
    # and only where the map refutes it, because an undeclared ion is
    # removed only on a refutation. Without the refuting case the
    # mechanism would be a blanket block.
    v3 = PH.ion_is_removable("B/999", structural_ions=["A/301"])
    assert v3["removable"] is False, v3
    assert v3["declared"] is True
    v3r = PH.ion_is_removable("B/999", structural_ions=["A/301"],
                              density_refutes=True)
    assert v3r["removable"] is True, v3r
    assert v3r["declared"] is True

    # An empty list is a supplied list, and it is not the same as no
    # list: the depositor has said none of the ions is structural. Each
    # ion is then removable only on a refutation, as with no list; the
    # verdict's `declared` keeps the depositor's statement visible.
    v4 = PH.ion_is_removable("A/301", structural_ions=[],
                             density_refutes=True)
    assert v4["removable"] is True, v4
    assert v4["declared"] is True, v4
    assert PH.ion_is_removable(
        "A/301", structural_ions=[])["removable"] is False


def test_the_geometry_bars_no_longer_DECIDE_anything():
    """The two coordination bars are reported as an observation and do
    not decide a removal.

    "This ion has 3 contacts within 3.0 A" is worth telling a
    depositor who supplied no list. It is not a reason to delete the
    ions that fall short.
    """
    import inspect
    src = inspect.getsource(PH.ion_is_removable)
    for name in ("METAL_COORDINATION_MAX_A",
                 "METAL_COORDINATION_MIN_CONTACTS"):
        assert name not in src, (
            f"{name} is consulted by the removal decision, so an ion's "
            f"fate rests on a distance that cannot tell a "
            f"structural metal from a buffer one")
    # The constants exist, because the observation is reported.
    assert PH.METAL_COORDINATION_MAX_A == 3.0
    assert PH.METAL_COORDINATION_MIN_CONTACTS == 2


def test_declining_the_ion_list_costs_a_deletion_and_never_a_model():
    """The asymmetry that sets the default.

    A deleted structural metal is an irreversible error in a deposited
    model. A retained buffer ion is a flag that can still be cleared by
    hand. So the default is to protect: with no list supplied, no ion
    is removable, and the list is an input a depositor may decline.
    """
    from depverdict import inputs as I
    assert "structural_ions" in I.PURPOSES["refine"]["declinable"]
    # The default is "structural unless the difference map refutes
    # it": an undeclared ion is removable on evidence from the map and
    # not on a statistic.
    assert PH.ION_DEFAULT_WHEN_NOT_DECLARED == (
        "structural_unless_the_density_refutes_it")
    assert PH.ion_is_removable("A/301")["removable"] is False


def test_the_three_ion_states_are_kept_apart():
    """An empty list is not an absent list.

    `""` and `None` mean nobody was asked, and every ion is protected.
    `"none"` means the depositor says none of them is structural, and
    every ion becomes a candidate. Collapsing the two would make the
    depositor's statement read as no statement and protect them all.

    `none` is safe as a sentinel because a CHAIN/SEQID always carries
    a `/` and cannot be the word.
    """
    assert PH.parse_structural_ions(None) is None
    assert PH.parse_structural_ions("") is None
    assert PH.parse_structural_ions("   ") is None
    assert PH.parse_structural_ions("none") == frozenset()
    assert PH.parse_structural_ions("NONE") == frozenset()
    assert PH.parse_structural_ions("A/301,B/301") == frozenset(
        {"A/301", "B/301"})
    # Semicolons and spaces are accepted, because a depositor may paste
    # either.
    assert PH.parse_structural_ions("A/301; B/301") == frozenset(
        {"A/301", "B/301"})

    # The record differs between the two states, which is the reason
    # they are kept apart. In both, no ion is declared, so the
    # difference map decides alike. What differs is whether the
    # depositor made a statement, which the verdict carries and which
    # decides whether the run asks.
    for refutes in (None, False, True):
        nobody = PH.ion_is_removable(
            "A/301", structural_ions=PH.parse_structural_ions(""),
            density_refutes=refutes)
        said_none = PH.ion_is_removable(
            "A/301", structural_ions=PH.parse_structural_ions("none"),
            density_refutes=refutes)
        assert nobody["removable"] is said_none["removable"] is \
            (refutes is True), (refutes, nobody, said_none)
        assert nobody["declared"] is False and said_none["declared"] is True
    assert "no structural-ion list was supplied" in nobody["because"]
    assert "a structural-ion list was supplied" in said_none["because"]


def test_the_ion_declaration_reaches_both_transports():
    """The ion declaration is reachable from the CLI and from the server.

    Asserted: the CLI flag, the server parameter, and the pass-through
    on each. The pass-through is read from the source rather than
    exercised, because running the loop needs REFMAC and a map.
    """
    import ast
    import inspect
    import pathlib

    from depverdict.orchestrate import driver

    assert "structural_ions" in inspect.signature(
        driver.run).parameters

    root = pathlib.Path(driver.__file__).parent.parent
    # The server module imports the optional MCP package, so its
    # signature is read from the parsed source and the control runs
    # whether or not that package is installed.
    improve = next(
        n for n in ast.walk(ast.parse((root / "server.py").read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "improve")
    assert "structural_ions" in {
        a.arg for a in improve.args.args + improve.args.kwonlyargs}
    cli_src = (root / "cli.py").read_text()
    assert "--structural-ions" in cli_src
    assert "structural_ions=getattr(" in cli_src, (
        "the CLI declares the flag and does not pass it to the loop")
    srv_src = (root / "server.py").read_text()
    assert "structural_ions=structural_ions or None" in srv_src, (
        "the server declares the parameter and does not pass it on")


@pytest.fixture
def a_model_with_ions(tmp_path):
    """ZN monatomic, HOH water, SO4 polyatomic.

    Three residues because only the comparison separates the cases:
    the protection must fire on the ion, must not fire on the water,
    and does not reach the polyatomic one.
    """
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for seq, name, atoms in (
            ("301", "ZN", [("ZN", "ZN")]),
            ("901", "HOH", [("O", "O")]),
            ("401", "SO4", [("S", "S"), ("O1", "O"), ("O2", "O"),
                            ("O3", "O"), ("O4", "O")])):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(seq)
        for an, el in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(float(seq[0]), 1.0, 1.0)
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    out = tmp_path / "ions.cif"
    st.make_mmcif_document().write_file(str(out))
    return str(out)


def test_the_gate_refuses_to_delete_an_UNDECLARED_ion(a_model_with_ions):
    """The gate consults the structural-ion protection, before the phase
    question.

    A deletion route meeting a monatomic ion is refused by the
    protection unless the depositor's list says the ion is not
    structural. The protection is asked first: an ion's subject is
    `ligand` and `prune_solvent` is owned by the solvent phase, so
    asked second, this decision would be refused by the phase and the
    protection would not be consulted.
    """
    v = PH.gate({"route": "prune_solvent", "where": "A/301"},
                model=a_model_with_ions, phase_name="solvent",
                structural_ions=None)
    assert v["admitted"] is False, v
    assert v.get("refused_by") == "the structural-ion protection", v
    assert "no structural-ion list was supplied" in v["because"], v

    # Declared structural: still refused, and by the protection rather
    # than by the phase, which the verdict names.
    v2 = PH.gate({"route": "prune_solvent", "where": "A/301"},
                 model=a_model_with_ions, phase_name="solvent",
                 structural_ions=frozenset({"A/301"}))
    assert v2["admitted"] is False, v2
    assert v2.get("refused_by") == "the structural-ion protection", v2
    assert "depositor declared" in v2["because"], v2


def test_the_protection_does_not_fire_on_a_WATER(a_model_with_ions):
    """The negative case: the protection does not apply to a water.

    A water is what the prune route exists to remove. If the ion
    protection caught it, the route could never run while the
    protection appeared to work.
    """
    v = PH.gate({"route": "prune_solvent", "where": "A/901"},
                model=a_model_with_ions, phase_name="solvent",
                structural_ions=None)
    assert v["admitted"] is True, v
    assert v.get("refused_by") is None, v


def test_a_MOVE_route_is_not_touched_by_the_ion_protection(
        a_model_with_ions):
    """The protection guards deletion, not movement.

    A moved ion is still in the model and still carries its element. A
    deleted one is gone, and that is the irreversible error in a
    deposited structure. A protection that also blocked movement would
    stop a legitimate geometry correction on a metal site.
    """
    v = PH.gate({"route": "covalent_geometry", "where": "A/301"},
                model=a_model_with_ions, phase_name="ligand",
                structural_ions=None)
    assert v["admitted"] is True, v
    assert v.get("refused_by") is None, v


def test_a_polyatomic_ion_is_NOT_covered_and_that_is_recorded(
        a_model_with_ions):
    """Scope: the protection applies to monatomic ions, and a polyatomic
    ion is treated as a ligand.

    Sulfate, phosphate, acetate and nitrate carry several atoms, so
    they read as ordinary ligands. That is the safe direction for a
    protection keyed on the depositor's list: an undeclared sulfate is
    treated like any other ligand and does not become deletable on an
    undeclared rule.
    """
    at = PH.subject_at(a_model_with_ions, "A/401")
    assert at["comp"] == "SO4"
    assert at["is_monatomic_ion"] is False, at
    assert at["n_atoms"] == 5, at
    # The monatomic ion is recognised, so the assertion above is not
    # vacuous.
    zn = PH.subject_at(a_model_with_ions, "A/301")
    assert zn["is_monatomic_ion"] is True, zn
    # A water's single oxygen is not an ion, which is what `_NOT_AN_ION`
    # is for: without it every water would be protected and the prune
    # route could not run.
    w = PH.subject_at(a_model_with_ions, "A/901")
    assert w["is_monatomic_ion"] is False, w


def test_the_deletion_routes_are_DERIVED_from_the_operations_claims():
    """The deletion routes are derived from the operations' claims, not
    listed.

    The operation table carries a deletion claim, so the set of routes
    on which an operation removes atoms follows from it, and an
    operation added later changes the set. A route is a deletion route
    if any operation on it deletes.
    """
    derived = PH.deletion_routes()
    assert derived, "no deletion route was derived, so this is vacuous"
    assert not hasattr(PH, "DELETION_ROUTES"), (
        "a hand list stands beside the derivation, and the two "
        "will diverge the first time either is edited")

    # Every derived route carries a deleting operation, and every
    # deleting operation's route is in the set.
    for op in P.OPERATIONS:
        route = P.ROUTE_OF_OPERATION.get(op.name)
        if op.claims == P.CLAIMS_DELETION:
            assert route in derived, (op.name, route, sorted(derived))
    for route in derived:
        assert any(op.claims == P.CLAIMS_DELETION
                   and P.ROUTE_OF_OPERATION.get(op.name) == route
                   for op in P.OPERATIONS), route

    # The water prune is one of them: it claims a deletion.
    prune = next(o for o in P.OPERATIONS if o.name == "solvent.prune")
    assert prune.claims == P.CLAIMS_DELETION, prune.claims
    assert "prune_solvent" in derived

    # A route that only moves atoms is not one, so the ion protection
    # does not block a geometry correction on a metal site.
    assert "covalent_geometry" not in derived
    assert "declash" not in derived
