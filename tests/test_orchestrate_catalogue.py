# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on the operation catalogue.

The first three sections hold the properties the catalogue is built to
provide:

  1. Every operation named exists, with the signature the record claims. A
     hand-maintained catalogue diverges from the code the first time either
     moves, most often through a renamed function, and this control detects
     it.
  2. Every coordinate-writing function in geometry, refine and ligand is in
     the catalogue or is an internal step of something that is. An operation
     missing from the catalogue cannot be chosen by an orchestrator, or
     asked about.
  3. The preconditions reject something on a real structure. If every
     operation were always available, the decision surface would tell the
     caller nothing.

Each of the first two carries a demonstration that it fails on a constructed
defect.
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import ast
import json
import pathlib

import pytest

from depverdict.orchestrate import catalogue as C

# The case structure, located by role through `case_fixtures`. These tests
# read it and write nothing. Where it is absent, the tests that need it
# skip and report that nothing was compared.
CASE_MODEL = pathlib.Path(
    case_fixtures.path("full_round5_model"))


def _skip_without_the_case():
    pytest.skip(f"{CASE_MODEL} is not on this machine, so no real state was "
                f"built and nothing was compared. NOT A PASS.")


# ======================================================================
# 1. The signature control
# ======================================================================

def test_every_catalogued_operation_exists_with_the_signature_claimed():
    """Import every entry point and compare the record against the code."""
    import importlib
    import inspect

    cat = C.catalogue()
    assert cat["operations"], "the catalogue is empty"

    for op_id, rec in cat["operations"].items():
        call = rec["call"]
        mod = importlib.import_module(call["module"])
        fn = getattr(mod, call["function"], None)
        assert fn is not None, (
            f"{op_id} names {call['module']}.{call['function']}, which does "
            f"not exist. If it was renamed, rename it in the catalogue.")
        assert callable(fn), f"{op_id} names a non-callable"

        sig = inspect.signature(fn)
        assert call["signature"] == f"{call['function']}{sig}", (
            f"{op_id}: the catalogue records {call['signature']!r} and the "
            f"code has {call['function']}{sig}")

        live_required = [p.name for p in sig.parameters.values()
                         if p.default is inspect._empty
                         and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        assert call["required"] == live_required, (
            f"{op_id}: required arguments drifted, catalogue "
            f"{call['required']} against code {live_required}")

        # The named constants a caller may want to read are real attributes.
        for name in call["constants"]:
            assert hasattr(mod, name), (
                f"{op_id} quotes {call['module']}.{name}, which is gone")


def test_the_signature_control_fails_on_a_renamed_function():
    """The demonstration: a record pointing at a name that does not exist
    raises, so the control above can fail."""
    with pytest.raises(AttributeError):
        C.signature_of("geometry.fix", "apply_renamed_by_someone")


def test_the_evidence_refusals_are_read_from_the_code():
    """`refuses_with` is derived from the `raise` statements, so it states
    what the writer does."""
    cat = C.catalogue()["operations"]
    assert "EvidenceMissing" in str(cat["geometry.angle"]["evidence"]), (
        "the covalent route refuses to move atoms without density or an "
        "explicit opt-out, and the record must say so from the source")
    assert cat["geometry.angle"]["evidence"]["opt_out"] == "geometry_only"
    assert cat["sidechain.truncate"]["evidence"]["opt_out"] == \
        "without_density_because"


# ======================================================================
# 2. The completeness control
# ======================================================================

def test_a_scratch_declaration_does_not_excuse_a_real_writer():
    """The declaration can fail.

    `SCRATCH_ONLY` excuses a function that writes a derived copy so an
    external tool can read it, and it propagates to a caller whose only
    route to a write is through one. Either half could hide a real writer,
    so each is asserted against a constructed case: the declaration here,
    and the propagation in the planted-module tests below.
    """
    import copy
    cov = C.coverage()
    # 1. Every declared entry is a writer the walk found. A declaration
    #    for a function that does not write excuses nothing.
    writers = C.coordinate_writers()
    for name in C.SCRATCH_ONLY:
        assert name in writers, (
            f"{name} is declared scratch-only and the source walk does "
            f"not find it writing at all, so the declaration excuses "
            f"nothing and hides that it is stale")
    # 2. Every declared entry carries a reason.
    for name, why in C.SCRATCH_ONLY.items():
        assert why and len(why.split()) >= 8, (
            f"{name} is declared with no usable reason: {why!r}")
    # 3. With the declaration removed, the writer is reported as missing
    #    or as accounted for another way, so it is in one of the two lists.
    saved = dict(C.SCRATCH_ONLY)
    try:
        C.SCRATCH_ONLY.clear()
        bare = C.coverage()
        assert not bare.get("scratch_only"), bare.get("scratch_only")
        for name in saved:
            assert (name in bare["missing_from_catalogue"]
                    or name in bare["accounted_for"]), (
                f"{name} vanished from both lists once its declaration "
                f"was removed, so the coverage figure is not a total")
    finally:
        C.SCRATCH_ONLY.update(saved)
    # 4. The declaration is in force again afterwards.
    assert C.coverage().get("scratch_only") == cov.get("scratch_only")


def test_every_coordinate_writer_is_accounted_for():
    """Walk the source. Nothing that writes coordinates may be invisible."""
    cov = C.coverage()
    writers = C.coordinate_writers()

    print("\ncoordinate-writing functions found by walking "
          + ", ".join(C.PACKAGES) + ":")
    for name in sorted(writers):
        print(f"  {name:42s} {writers[name]['writes']:34s} "
              f"{cov['accounted_for'].get(name, 'MISSING')}")

    assert writers, (
        "the source walk found NO coordinate writers, which is not a clean "
        "result, it is a broken detector")
    assert not cov["missing_from_catalogue"], (
        "these write coordinates and are in no catalogue entry, so an "
        "orchestrator cannot see them: "
        + json.dumps(cov["missing_from_catalogue"], indent=1))


def test_the_completeness_control_fails_when_an_operation_is_dropped(
        monkeypatch):
    """The demonstration. Remove one entry point from the catalogued set and
    the walk must name it as missing."""
    full = C.catalogued_functions()
    assert "refine.carry.carry" in full
    monkeypatch.setattr(C, "catalogued_functions",
                        lambda: full - {"refine.carry.carry"})
    cov = C.coverage()
    C.catalogue.cache_clear()          # nothing built under the patch stands
    assert "refine.carry.carry" in cov["missing_from_catalogue"], (
        "dropping a coordinate writer from the catalogue did not make the "
        "completeness control fire, so it is not a control")


def test_the_write_detector_discriminates_coordinates_from_records():
    """A positive and a negative on the discriminator itself.

    These modules write JSON records, REFMAC keyword scripts and logs through
    `write_text` as well. A detector that counted those would name every
    function that keeps a record, so a `write_text` call counts only where
    the value written is a document rendered with `as_string()`.
    """
    def kind(src):
        call = ast.parse(src, mode="eval").body
        return C._coordinate_write_kind(call)

    assert kind("st.write_pdb(str(dest))")
    assert kind("doc.write_file(str(staged))")
    assert kind("dest.write_text(doc.as_string())")
    assert kind("pruned.make_mmcif_document().write_file(str(target))")

    assert kind("p.write_text(json.dumps(rec, indent=1))") is None
    assert kind("logout.write_text(log)") is None
    assert kind("kwout.write_text(script)") is None
    assert kind("open(p).read()") is None


def test_every_external_process_is_classified():
    """A binary this package launches is named as writing coordinates or not.
    An unclassified one is a gap in the table, never a clean result."""
    cov = C.coverage()
    assert cov["external_processes_found"] > 0, (
        "no external process found at all, which means the scan is broken: "
        "this package drives REFMAC and coot-mini-rsr")
    assert not cov["external_processes_unclassified"], (
        "these binaries are launched and BINARY_WRITES_COORDINATES does not "
        "say whether they write coordinates: "
        + json.dumps(cov["external_processes_unclassified"], indent=1))


def test_the_runtime_dispatch_table_is_catalogued_entry_by_entry():
    """`fix._DISPATCH` maps names to functions at run time and no static walk
    follows it, so every name in it is catalogued as its own operation."""
    note = C.coverage()["dispatch_tables_not_followed"]
    assert note["dispatches"], "the dispatch table was not found"
    assert not note["not_catalogued"], (
        f"these run-time dispatch targets are in no catalogue entry: "
        f"{note['not_catalogued']}")


def test_the_coverage_statement_says_what_it_cannot_find():
    cov = C.coverage()
    assert cov["what_the_detector_cannot_find"], (
        "a scanner reports the coverage of what it can parse, not of the "
        "repository, and must say so in its own output")


# ======================================================================
# 3. The preconditions, on a real state
# ======================================================================

def _real_state() -> dict:
    """A state record measured from the real structure, not typed.

    Only what this file can establish by reading goes in. Everything else is
    left out, so the predicates over it come back UNDECIDED, which is the
    answer this catalogue gives when nothing was measured.
    """
    import gemmi

    from depverdict.geometry import library, measure

    st = gemmi.read_structure(str(CASE_MODEL))
    st.setup_entities()
    m = measure.measure(st)
    try:
        lib_ok = bool(library.chosen().get("path"))
    except Exception:                                   # noqa: BLE001
        lib_ok = False
    return {
        "model": {
            "path": str(CASE_MODEL),
            "format": "mmcif",
            "atom_count": sum(len(r) for ch in st[0] for r in ch),
        },
        "flags": {
            "angle_outliers": m["counts"]["angle_outliers"],
            "bond_outliers": m["counts"]["bond_outliers"],
            "plane_outliers": m["counts"]["plane_outliers"],
        },
        "toolchain": {"monomer_library": lib_ok},
    }


def test_the_preconditions_reject_at_least_one_operation_on_a_real_state():
    """The negative control: if every operation were always available, the
    preconditions would constrain nothing.

    The discriminating pair on this structure: the local geometry measure
    finds bond outliers and no angle outliers, so the bond correction has
    something to do and the angle correction does not.
    """
    if not CASE_MODEL.is_file():
        _skip_without_the_case()
    state = _real_state()
    print("\nstate measured from " + CASE_MODEL.name + ": "
          + json.dumps(state["flags"]))

    surface = C.surface(state)
    print("counts: " + json.dumps(surface["counts"]))
    for row in surface["rejected"]:
        print(f"  REJECTED {row['id']}: "
              + "; ".join(u["predicate"]["state_key"] + " observed "
                          + repr(u["observed"]) for u in row["unmet"]))

    assert surface["rejected"], (
        "no operation was rejected on a real structure. Either the state is "
        "not being read or the preconditions do not constrain anything.")

    angle = C.availability("geometry.angle", state)
    bond = C.availability("geometry.bond", state)
    assert state["flags"]["angle_outliers"] == 0, (
        "this control rests on this structure having no angle outlier by the "
        "local measure; it now has "
        f"{state['flags']['angle_outliers']} and the control must be rebuilt "
        "on a case that still discriminates")
    assert angle["verdict"] == C.REJECTED, angle
    assert state["flags"]["bond_outliers"] > 0
    assert bond["verdict"] == C.AVAILABLE, bond


def test_an_empty_state_is_undecided_and_never_available():
    """An empty state makes nothing available.

    With no state at all, nothing was compared. Every operation carrying a
    precondition comes back UNDECIDED, and none comes back available.
    """
    surface = C.surface({})
    with_preconditions = {o.id for o in C.OPERATIONS if o.preconditions}
    available = {r["id"] for r in surface["available"]}
    assert not (available & with_preconditions), (
        "an empty state made these available, which is the optimistic end of "
        f"a bound reported as the answer: "
        f"{sorted(available & with_preconditions)}")
    undecided = {r["id"] for r in surface["undecided"]}
    assert with_preconditions <= undecided, (
        f"these were neither undecided nor rejected on an empty state: "
        f"{sorted(with_preconditions - undecided)}")


def test_a_missing_key_is_undecided_rather_than_unmet():
    p = C.Predicate("flags.angle_outliers", ">", 0, "why")
    assert p.check({})["verdict"] == C.UNDECIDED
    assert p.check({"flags": {"angle_outliers": None}})["verdict"] == \
        C.UNDECIDED
    assert p.check({"flags": {"angle_outliers": 0}})["verdict"] == "unmet"
    assert p.check({"flags": {"angle_outliers": 3}})["verdict"] == "met"


def test_a_predicate_cannot_name_an_undocumented_state_key():
    """A precondition a caller cannot go and measure is not checkable."""
    with pytest.raises(ValueError):
        C.Predicate("flags.invented_by_nobody", ">", 0, "why")


def test_target_preconditions_are_reported_as_unevaluated_without_a_target():
    """An operation whose per-residue conditions were not evaluated says so,
    rather than returning a verdict that reads as if they had been."""
    state = {"model": {"format": "mmcif"},
             "maps": {"available": True, "matches_model": True},
             "toolchain": {"molprobity": True}}
    got = C.availability("real_space.torsion_refit", state)
    assert got["target_preconditions_evaluated"] is False
    assert "NOT evaluated" in got["note"]

    held = dict(state)
    rejected = C.availability(
        "real_space.torsion_refit", held,
        {"residue": {"has_sidechain_torsion": True,
                     "in_disordered_segment": True}})
    assert rejected["verdict"] == C.REJECTED, (
        "a torsion refit inside a disordered segment must be refused: the "
        "density is weak because the region is mobile, so the refit moves "
        "atoms without the data deciding where they go")


# ======================================================================
# 4. The record itself
# ======================================================================

def test_what_each_operation_asserts_agrees_with_the_writer_s_own_branch():
    """The claim is read out of `fix.py`'s `_check(..., target, ...)` branch.

    A restraint correction and a conformation change are held to different
    acceptance rules, so the claim decides which rule an operation meets.
    The catalogue derives it from the writer's own branch, and each
    hand-written claim is compared with the derived one.
    """
    derived = C.fix_operation_claims()
    assert set(derived) == {"angle", "bond", "tau", "idealise", "flip",
                            "rotamer", "plane"}, derived
    assert derived["angle"] == C.CLAIM_RESTRAINT
    assert derived["plane"] == C.CLAIM_RESTRAINT
    assert derived["bond"] == C.CLAIM_RESTRAINT
    assert derived["rotamer"] == C.CLAIM_CONFORMATION

    for op in C.OPERATIONS:
        if op.module == "geometry.fix" and op.sub_operation:
            claim = C._claim_of(op)
            assert claim["agrees_with_hand_written"] is True, (
                f"{op.id}: the catalogue says {op.claim!r} and fix.py's own "
                f"branch says {claim['claim']!r}")


def test_every_operation_states_what_it_asserts_and_what_it_cannot_do():
    for op_id, rec in C.catalogue()["operations"].items():
        assert rec["asserts"].strip(), f"{op_id} says nothing about its claim"
        assert rec["cannot"], (
            f"{op_id} lists nothing it cannot do. An agent will propose it "
            f"for a job it structurally cannot perform.")
        assert rec["claim"] in C._CLAIM_MEANS, op_id


def test_every_coordinate_writer_states_its_evidence_position():
    """A writer either requires density evidence or says, in the record, what
    it rests on instead. Every writer states one of the two."""
    for op_id, rec in C.catalogue()["operations"].items():
        if not rec["writes_coordinates"]:
            continue
        ev = rec["evidence"]
        assert ev["without_it"].strip(), (
            f"{op_id} writes coordinates and the record does not say what "
            f"happens without density evidence")
        if ev["required"]:
            assert ev["argument"], f"{op_id} requires evidence via no argument"


def test_every_cost_is_measured_or_says_why_not():
    """A cost quoted with no generator behind it is a guess that reads like a
    measurement."""
    unmeasured = []
    cat = C.catalogue()
    on = cat["costs_measured_on"]
    for op_id, rec in cat["operations"].items():
        cost = rec["cost"]
        if cost.get("measured"):
            assert "seconds" in cost and cost["n_counts"], op_id
            assert cost["on"], (
                f"{op_id} quotes a cost and does not point at what it was "
                f"measured on")
            assert on.get("atom_count", 0) > 0, (
                "the catalogue quotes measured costs and does not say what "
                "structure they were measured on")
        else:
            assert cost.get("because"), (
                f"{op_id} has no measured cost and no reason given")
            unmeasured.append(op_id)
    print(f"\n{len(unmeasured)} operations carry no measured cost: "
          f"{unmeasured}")


def test_the_cost_table_names_its_own_generator_and_what_it_ran_on():
    if not C.MEASURED_COSTS:
        pytest.skip("no cost table in this build, so nothing was checked "
                    "about it. NOT A PASS.")
    assert C.MEASURED_COSTS["generator"].endswith("measure_costs")
    on = C.MEASURED_COSTS["measured_on"]
    assert on["atom_count"] > 0
    assert on.get("model_sha256_12"), (
        "the cost table does not identify the structure it ran on. The "
        "inputs are unpublished coordinates held outside this repository, "
        "so they are identified by digest rather than by path, and a table "
        "that identifies them by neither has no provenance.")
    assert "/home/" not in json.dumps(C.MEASURED_COSTS), (
        "the cost table names an absolute home path, which names both an "
        "account and an unpublished structure")
    for key, row in C.MEASURED_COSTS["costs"].items():
        assert "seconds" in row and "n" in row and "n_counts" in row, key


def test_the_catalogue_is_plain_serialisable_data():
    text = json.dumps(C.catalogue())
    assert json.loads(text)["operations"]


def test_every_record_says_which_fields_were_derived():
    for op_id, rec in C.catalogue()["operations"].items():
        prov = rec["provenance"]
        assert prov["asserts"] == C.HAND_WRITTEN, op_id
        assert prov["call"].startswith(C.DERIVED), op_id
        assert prov["writes_coordinates"].startswith(C.DERIVED), op_id


def test_the_claim_vocabulary_matches_the_writer_s_own_constants():
    """Mirrored constants, compared rather than assumed."""
    from depverdict.geometry import evidence
    assert C.CLAIM_RESTRAINT == evidence.RESTRAINT
    assert C.CLAIM_CONFORMATION == evidence.CONFORMATION


def test_the_state_contract_documents_every_key_a_predicate_reads():
    for op in C.OPERATIONS:
        for p in op.preconditions:
            assert p.path in C.STATE_KEYS, (f"{op.id}: {p.path}")
        for p in op.target_preconditions:
            assert p.path in C.TARGET_STATE_KEYS, (f"{op.id}: {p.path}")


def test_the_arms_that_have_never_been_independently_tested_say_so():
    """The catalogue records whether each operation has been judged by an
    instrument that had no part in selecting it. One operation is asserted
    at each of four statuses, `VALIDATED`, `PARTIALLY_REPAIRED`,
    `UNVALIDATED` and `NOT_ATTRIBUTABLE`, and every status other than
    `UNVALIDATED` carries a note saying what the test was."""
    ops = C.catalogue()["operations"]
    assert ops["geometry.angle"]["independently_tested"] == C.VALIDATED
    assert ops["real_space.torsion_refit"]["independently_tested"] == \
        C.PARTIALLY_REPAIRED
    assert ops["coot_rsr.all_atom_refit"]["independently_tested"] == \
        C.UNVALIDATED
    assert ops["refine.refmac"]["independently_tested"] == C.NOT_ATTRIBUTABLE
    for op_id, rec in ops.items():
        if rec["independently_tested"] != C.UNVALIDATED:
            assert rec["independently_tested_note"].strip(), (
                f"{op_id} claims a test status and does not say what the "
                f"test was")


def test_the_routes_that_cannot_reach_an_inter_residue_angle_say_which_can():
    """A limit is recorded together with the operation that handles the case.

    An angle whose three atoms span the peptide bond is defined by the
    library's LINK records and not by either residue's own restraint set, so
    the rotation the geometry route performs cannot reach it: the fragment to
    move lies in the other residue. Both routes that resolve such a target
    say so and name the operation that applies it, so a caller reading the
    limit is given the route to use.
    """
    ops = C.catalogue()["operations"]
    for op_id in ("link.resolve", "geometry.angle"):
        cannot = " ".join(ops[op_id]["cannot"]).lower()
        assert "peptide" in cannot or "inter-residue" in cannot, op_id
        assert "refine.local" in cannot, (
            f"{op_id} states the limit and does not name the operation that "
            f"applies the target it resolves")
    assert "refine.local" in ops, (
        "two records point at refine.local and the catalogue has no such "
        "operation")


def test_every_operation_named_inside_another_record_exists():
    """A cross-reference to an operation that is not in the catalogue sends
    the caller to a call that does not exist. Every record is checked,
    whether or not it carries a cross-reference."""
    import re

    ops = C.catalogue()["operations"]
    ids = set(ops)
    pattern = re.compile(r"`([a-z_]+\.[a-z_]+)`")
    for op_id, rec in ops.items():
        text = " ".join(list(rec["cannot"]) + [rec["asserts"],
                                               rec["independently_tested_note"]])
        for token in pattern.findall(text):
            if token in ids:
                continue
            # A module path or an attribute is not an operation id. Only a
            # token shaped like one and absent from the catalogue is a defect,
            # so the test is whether its family is one the catalogue has.
            head = token.split(".")[0]
            assert not any(i.startswith(head + ".") for i in ids), (
                f"{op_id} names `{token}`, which looks like an operation id "
                f"in a family the catalogue has and is not one of: "
                f"{sorted(i for i in ids if i.startswith(head + '.'))}")


# ======================================================================
# 5. The evidence field, checked against the behaviour
# ======================================================================

def _entry_point(op_id: str):
    """The callable the catalogue's own `call` block names.

    The call is resolved from the record rather than imported by name,
    because these tests check the entry point the record's `call` block
    names, which is the one a caller of the catalogue is given.

    Resolving it this way also leaves no literal `fix.apply(...)` call site
    in this file. `test_every_edit_declares_its_evidence.py` reads the
    source for such call sites and requires each to name `sf=` or
    `geometry_only=`, and its subject is a driver that produces a result.
    These tests produce none: they assert that a call naming neither
    raises, which a call site naming one of them could not test. The
    source-level half of the same property is asserted in the test below.
    """
    import importlib
    call = C.catalogue()["operations"][op_id]["call"]
    return getattr(importlib.import_module(call["module"]), call["function"])


def test_the_covalent_route_really_refuses_to_move_atoms_without_evidence():
    """The record says a coordinate edit with no density evidence is refused,
    and this asserts the behaviour.

    The refusal is taken before the model is parsed and before any output
    path is created, so the call is made against a real input file with a
    placeholder target, and nothing is written.
    """
    from depverdict.geometry import evidence

    if not CASE_MODEL.is_file():
        _skip_without_the_case()

    rec = C.catalogue()["operations"]["geometry.angle"]["evidence"]
    assert rec["required"] is True

    # The source-level half: the writer's body raises it.
    assert any(name.endswith("EvidenceMissing")
               for name in C.raises_of("geometry.fix", "apply")), (
        "the catalogue says this route refuses an edit with no density "
        "evidence and the function body raises no such thing")

    apply_fn = _entry_point("geometry.angle")
    out = "/tmp/depverdict-catalogue-control-never-written"

    with pytest.raises(evidence.EvidenceMissing):
        apply_fn(str(CASE_MODEL),
                 [{"op": "angle", "chain": "A", "seqid": 1}], out)
    assert not pathlib.Path(out).exists(), (
        "the refusal created an output directory, so 'nothing was written' "
        "is not quite true")

    # The two routes to a permitted call are alternatives: naming both is
    # refused.
    with pytest.raises(evidence.EvidenceError):
        apply_fn(str(CASE_MODEL),
                 [{"op": "angle", "chain": "A", "seqid": 1}], out,
                 sf="some.mtz", geometry_only=True)


def test_an_empty_operation_list_is_not_treated_as_an_edit():
    """An empty operation list is not an edit. The refusal above concerns
    moving atoms, so a request that moves none is not refused for lacking
    evidence. It is refused for having nothing to do, which is a different
    answer."""
    from depverdict.geometry import evidence

    if not CASE_MODEL.is_file():
        _skip_without_the_case()
    apply_fn = _entry_point("geometry.angle")
    with pytest.raises(Exception) as got:
        apply_fn(str(CASE_MODEL), [],
                 "/tmp/depverdict-catalogue-control-empty-list")
    assert not isinstance(got.value, evidence.EvidenceMissing), (
        "an empty operation list was refused for lacking density evidence, "
        "which confuses 'nothing to do' with 'not permitted'")


def test_a_cost_measured_over_nothing_says_so():
    """A timing whose n is 0 is measured on an empty case. The number is a
    floor, and the record carries a note saying so, so that a caller does
    not read it as the cost of the operation doing its work."""
    for op_id, rec in C.catalogue()["operations"].items():
        cost = rec["cost"]
        if cost.get("measured") and cost.get("n") == 0:
            assert cost.get("note"), (
                f"{op_id} has a cost measured over n=0 and no note saying "
                f"the operation was not exercised")


# ======================================================================
# 6. The catalogue against the real state producer
#
# `state.state_brief()` is the other half of this surface and it is a
# separate module, so these tests run the real producer and check that what
# it emits is readable here, including the parts it reports as NOT MEASURED.
# ======================================================================

CASE_MAPS = pathlib.Path(
    case_fixtures.path("full_maps"))
CASE_REPORT = pathlib.Path(
    case_fixtures.path("full_round5_report"))

_BRIEFS: dict = {}


def _brief(**kw):
    """One brief per argument set, built once. `recalculate=False` keeps it
    read-only: no refinement runs and nothing is written."""
    key = tuple(sorted(kw.items()))
    if key not in _BRIEFS:
        from depverdict.orchestrate import state
        _BRIEFS[key] = state.state_brief(str(CASE_MODEL), recalculate=False,
                                         **kw)
    return _BRIEFS[key]


def test_an_unmeasured_quantity_becomes_an_absent_key_and_not_a_zero():
    """A brief built from the model alone measures no flags. The adapter must
    drop them rather than carry a None through, so the predicates over them
    answer UNDECIDED instead of comparing against nothing."""
    if not CASE_MODEL.is_file():
        _skip_without_the_case()
    flat = C.from_state_brief(_brief())
    assert "angle_outliers" not in flat.get("flags", {}), (
        "an unmeasured flag count reached the catalogue's state, which is "
        "how 'nothing was measured' turns into 'nothing is wrong'")
    got = C.availability("geometry.angle", flat)
    assert got["verdict"] == C.UNDECIDED, got
    assert any(u["predicate"]["state_key"] == "flags.angle_outliers"
               for u in got["undecided"])


def test_the_real_state_producer_fills_the_keys_the_predicates_read():
    if not (CASE_MODEL.is_file() and CASE_MAPS.is_file()
            and CASE_REPORT.is_file()):
        _skip_without_the_case()
    flat = C.from_state_brief(_brief(maps=str(CASE_MAPS),
                                     report=str(CASE_REPORT)))
    for path in ("flags.angle_outliers", "flags.rsrz_outliers",
                 "flags.clashing_pairs", "flags.rotamer_outliers",
                 "maps.available", "model.format"):
        node, parts = flat, path.split(".")
        for part in parts:
            assert isinstance(node, dict) and part in node, (
                f"the state brief produced nothing for {path}, which a "
                f"precondition reads")
            node = node[part]

    surface = C.surface(flat)
    print("\nreal decision surface: " + json.dumps(surface["counts"]))
    for row in surface["rejected"]:
        print(f"  REJECTED {row['id']}: "
              + "; ".join(f"{u['predicate']['state_key']}="
                          f"{u['observed']!r}" for u in row["unmet"]))
    assert surface["rejected"], (
        "every operation was available on a real structure, so the "
        "preconditions constrain nothing")
    assert surface["available"], (
        "nothing at all was available on a structure with 14 angle flags, "
        "127 real-space flags and a map, which means the predicates are not "
        "reading the state")


def test_a_residue_in_a_mobile_segment_refuses_the_fitting_operations():
    """A residue in a mobile segment is refused both fitting operations.
    The density there is weak because the region is mobile, so a refit
    moves atoms without the data deciding where they go. The state brief
    measures the segments and the preconditions read them."""
    if not (CASE_MODEL.is_file() and CASE_MAPS.is_file()
            and CASE_REPORT.is_file()):
        _skip_without_the_case()
    brief = _brief(maps=str(CASE_MAPS), report=str(CASE_REPORT))
    flat = C.from_state_brief(brief)

    dnf = brief["disordered_regions"].get("do_not_fit") or {}
    if dnf.get("status") != "MEASURED" or not dnf.get("value"):
        pytest.skip("this structure has no segment the brief calls mobile, "
                    "so nothing was compared. NOT A PASS.")
    print("\ndo_not_fit segments: " + ", ".join(dnf["value"]))

    chain, span = str(dnf["value"][0]).split("/", 1)
    lo, hi = (int(x) for x in span.split("-", 1))
    inside = lo + 1
    assert inside <= 139, (
        "this control must stay at or below residue 139 on these structures; "
        f"the first mobile segment starts at {lo}")

    target = C.target_from_state_brief(brief, chain, inside)
    assert target["residue"]["in_disordered_segment"] is True, target
    for op_id in ("real_space.torsion_refit", "coot_rsr.all_atom_refit"):
        got = C.availability(op_id, flat, target)
        assert got["verdict"] == C.REJECTED, (op_id, got)
        assert any(u["predicate"]["state_key"]
                   == "residue.in_disordered_segment"
                   for u in got["unmet"]), got

    # A residue the scan did not put in a segment is a measured negative on
    # that key, so the operation is not rejected: it is available, or
    # UNDECIDED where another quantity was not measured.
    other = next((c.name for c in __import__("gemmi").read_structure(
        str(CASE_MODEL))[0] if c.name != chain), None)
    if other:
        outside = C.target_from_state_brief(brief, other, 50)
        assert outside["residue"]["in_disordered_segment"] is False
        got = C.availability("real_space.torsion_refit", flat, outside)
        assert got["verdict"] in (C.AVAILABLE, C.UNDECIDED), got
        assert got["verdict"] != C.REJECTED


def test_the_clash_key_carries_the_pair_count_and_not_the_residue_count():
    """`value` counts residues carrying a close contact and `n_pairs` counts
    the contacts. The catalogue's key is the pair count, and taking the wrong
    one would rename the quantity without changing its name."""
    if not (CASE_MODEL.is_file() and CASE_REPORT.is_file()):
        _skip_without_the_case()
    brief = _brief(maps=str(CASE_MAPS), report=str(CASE_REPORT))
    clash = brief["validation_flags"]["clash"]
    if clash.get("status") != "MEASURED":
        pytest.skip("the clash class was not measured, so nothing was "
                    "compared. NOT A PASS.")
    flat = C.from_state_brief(brief)
    assert flat["flags"]["clashing_pairs"] == clash["n_pairs"]


def test_the_call_graph_resolves_the_edges_the_completeness_control_needs():
    """The completeness control rests on the call graph. These edges put the
    refinement drivers in the writer set: neither writes a coordinate file
    itself.

    The function-import edge is included because `from .fix import x` binds
    a function. Bound as a module alias, every call through it would be
    unresolved, giving a smaller graph and fewer writers found.
    """
    graph = C.call_graph()
    assert "refine.refmac.run" in graph["refine.paired._score"]
    assert "refine.paired._score" in graph["refine.paired.run"]
    assert "geometry.coot_rsr.refine_one" in \
        graph["geometry.coot_rsr.refine_flagged"]
    assert "geometry.fix._write_positions_into_document" in \
        graph["geometry.real_space.apply_fits"], (
            "a `from .fix import ...` edge did not resolve, so the call "
            "graph is smaller than the code")


def test_the_writer_set_contains_the_known_writers_and_not_the_known_readers():
    """A positive and a negative on the whole detector, named rather than
    counted: a detector that found nothing would also report nothing missing.
    """
    writers = C.coordinate_writers()
    for name in ("geometry.fix.apply", "geometry.real_space.apply_fits",
                 "geometry.sidechain.truncate", "refine.refmac.run",
                 "refine.carry.carry", "ligand.edit.apply"):
        assert name in writers, f"{name} writes coordinates and was not found"
    for name in ("geometry.measure.measure", "refine.cycle.judge",
                 "refine.waters.triage", "geometry.link.link_angles"):
        assert name not in writers, (
            f"{name} writes no coordinates and the detector says it does, "
            f"which makes the whole set unreadable")


def test_the_completeness_control_fires_on_a_newly_appearing_writer(
        monkeypatch):
    """The second demonstration: a route that writes coordinates and has no
    catalogue entry is named as missing. Dropping an entry tests the
    catalogue side, and this tests the walk."""
    real = dict(C.coordinate_writers())
    real["geometry.newroute.apply_something"] = {
        "writes": "in_process",
        "evidence": [{"line": 1, "how": "gemmi.cif.Document.write_file()"}],
        "via": []}
    monkeypatch.setattr(C, "coordinate_writers", lambda: real)
    cov = C.coverage()
    C.catalogue.cache_clear()
    assert "geometry.newroute.apply_something" in \
        cov["missing_from_catalogue"], (
            "a new public coordinate writer did not show up as missing, so "
            "the next route added to this package would be invisible to the "
            "orchestrator and nothing would say so")


def _leaves(subpackage: str) -> list:
    """Module names in one depverdict subpackage, for resolving a constant.

    A catalogue entry names the module whose function is the operation.
    The constant it applies may be defined in a sibling, and the test
    below records where it was found.
    """
    import pathlib as _pl
    here = _pl.Path(__file__).resolve().parent.parent / "depverdict" / subpackage
    if not here.is_dir():
        return []
    return sorted(f.stem for f in here.glob("*.py")
                  if not f.stem.startswith("_"))


def test_every_named_constant_exists_in_the_module_it_names():
    """Every constant a catalogue entry names is defined in a module.

    The catalogue refuses a predicate against an undocumented state key,
    because a caller cannot measure one. A named constant has the same
    property: a caller reads the catalogue to find the bar in force, and
    a name no module defines leaves nothing to read.
    """
    import importlib
    import json

    missing = {}
    for op in C.OPERATIONS:
        names = getattr(op, "constants", ()) or ()
        if not names:
            continue
        mod_name = getattr(op, "module", "")
        if not mod_name:
            missing[op.id] = {"module": "", "names": list(names),
                              "why": "the entry names constants and no module"}
            continue
        try:
            mod = importlib.import_module(f"depverdict.{mod_name}")
        except Exception as exc:                          # noqa: BLE001
            missing[op.id] = {"module": mod_name, "names": list(names),
                              "why": f"not importable: {exc}"}
            continue
        # A constant may be defined in a sibling module. The water entry
        # names `refine.run`, whose `review_waters` is the operation,
        # while the bars it applies are defined in `refine.waters`. Each
        # name is resolved through the named module first and then
        # through the listed subpackages, and where it was found is
        # recorded. Only a constant no module defines is refused.
        absent, elsewhere = [], {}
        for n in names:
            if hasattr(mod, n):
                continue
            found = None
            for sibling in ("geometry", "refine", "ligand", "diagnose",
                            "validate", "orchestrate"):
                for leaf in _leaves(sibling):
                    try:
                        m2 = importlib.import_module(
                            f"depverdict.{sibling}.{leaf}")
                    except Exception:                     # noqa: BLE001
                        continue
                    if hasattr(m2, n):
                        found = f"{sibling}.{leaf}"
                        break
                if found:
                    break
            if found:
                elsewhere[n] = found
            else:
                absent.append(n)
        if absent:
            missing[op.id] = {"module": mod_name, "absent": absent,
                              "resolved_elsewhere": elsewhere,
                              "defines": sorted(k for k in dir(mod)
                                                if k.isupper())[:20]}
    assert not missing, (
        "these entries name constants their module does not define, so a "
        "caller reading the catalogue for the bar in force finds nothing:\n"
        + json.dumps(missing, indent=1))


def test_the_constant_control_can_fail():
    """The negative control: without it the test above passes when
    OPERATIONS is empty or when no entry names a constant."""
    import importlib

    named = [op for op in C.OPERATIONS
             if (getattr(op, "constants", ()) or ())]
    assert named, ("no catalogue entry names a constant, so the check above "
                   "asserts nothing")
    # At least one named constant resolves in its named module, so the
    # check above is reading modules.
    resolved = 0
    for op in named:
        try:
            mod = importlib.import_module(f"depverdict.{op.module}")
        except Exception:                                 # noqa: BLE001
            continue
        resolved += sum(1 for n in op.constants if hasattr(mod, n))
    assert resolved > 0, ("no named constant resolved in any module, so the "
                          "check above is not reading anything")


# -- the scratch declaration, against a planted caller ---------------------

_PLANTED_MIXED = '''
import gemmi

from ..geometry.rotamer import single_block_copy


def drive_and_write(model_path, scratch, out_path):
    """Public, uncatalogued, and it writes the caller's own coordinates."""
    single_block_copy(model_path, scratch)
    _mid(model_path, out_path)
    return out_path


def _mid(model_path, out_path):
    return _real(model_path, out_path)


def _real(model_path, out_path):
    doc = gemmi.cif.read(model_path)
    doc.write_file(out_path)
    return out_path
'''

_PLANTED_SCRATCH_ONLY = '''
from ..geometry.rotamer import single_block_copy


def measure_something(model_path, scratch, other):
    single_block_copy(model_path, scratch)
    return _stage_again(other, scratch)


def _stage_again(model_path, scratch):
    return single_block_copy(model_path, scratch)
'''


def _coverage_with_planted(monkeypatch, tmp_path, source: str) -> dict:
    """`coverage()` over the real packages plus one planted module.

    The module is planted in a temporary directory and declared to the walk,
    so the control is exercised on a constructed case and nothing is written
    inside the package.
    """
    planted = tmp_path / "_planted.py"
    planted.write_text(source, encoding="utf-8")
    real = C._source_files()
    monkeypatch.setattr(
        C, "_source_files", lambda: real + (("refine._planted", planted),))
    for fn in (C.call_graph, C.coordinate_writers, C.catalogue):
        fn.cache_clear()
    try:
        return C.coverage()
    finally:
        monkeypatch.undo()
        for fn in (C.call_graph, C.coordinate_writers, C.catalogue):
            fn.cache_clear()


def test_the_scratch_declaration_does_not_excuse_a_mixed_route_caller(
        monkeypatch, tmp_path):
    """A caller that reaches a declared scratch writer and a real writer is
    named, whichever order the walk meets the two routes in.

    `via` is read as the whole set of routes, so it is computed against the
    final writer set. Taken at the pass that inserts the caller it would
    hold only the routes known by then, and a caller met before the private
    step that carries its real write would be excused on the scratch route
    alone.
    """
    cov = _coverage_with_planted(monkeypatch, tmp_path, _PLANTED_MIXED)
    name = "refine._planted.drive_and_write"
    assert name in cov["missing_from_catalogue"], (
        "a public uncatalogued function that writes coordinates through a "
        "private step was excused by the scratch declaration: "
        + json.dumps(cov["scratch_only"].get(name)))
    assert name not in cov["scratch_only"]


def test_the_scratch_declaration_still_excuses_a_scratch_only_caller(
        monkeypatch, tmp_path):
    """The complementary case: a caller whose every route ends at the
    declared scratch writer is not reported as missing, including when one
    route runs through a private step the walk meets after it."""
    cov = _coverage_with_planted(
        monkeypatch, tmp_path, _PLANTED_SCRATCH_ONLY)
    name = "refine._planted.measure_something"
    assert name not in cov["missing_from_catalogue"], (
        "a caller whose only writes are the declared scratch copy was "
        "accused: " + json.dumps(cov["missing_from_catalogue"].get(name)))
    assert name in cov["scratch_only"]


# -- the state names which restraint dictionary -----------------------------

def test_the_state_names_the_monomer_library_and_not_only_that_it_exists():
    """A library Z is a comparison against one dictionary.

    Two CCP4 releases define different ideals and different sigmas, so the
    same model and the same report give different library Z on two machines.
    A state that carries the predicate alone cannot tell them apart.
    """
    from depverdict.geometry import library
    try:
        lib = library.chosen()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"no CCP4 monomer library on this machine: {exc}")
    tc = C.machine_state()["toolchain"]
    assert tc["monomer_library"] is True
    assert tc["monomer_library_path"] == lib["path"]
    assert tc["monomer_library_source"] == lib["source"]
    assert tc["monomer_library_components"] == lib["components"]
    for field in ("version", "update"):
        if lib.get(field) is None:
            assert f"monomer_library_{field}" not in tc
        else:
            assert tc[f"monomer_library_{field}"] == lib[field]
    # Every key this emits is documented, so a caller knows what it means.
    for key in tc:
        assert f"toolchain.{key}" in C.STATE_KEYS, (
            f"toolchain.{key} is emitted and not documented")
    print(f"\nmonomer library in the state: {tc['monomer_library_path']} "
          f"version {tc.get('monomer_library_version')} update "
          f"{tc.get('monomer_library_update')} "
          f"({tc['monomer_library_components']} components)")


def test_no_library_leaves_the_predicate_false_and_the_provenance_absent(
        monkeypatch):
    """The negative case: an unknown dictionary is UNDECIDED, never a blank.

    An empty string would read as a named dictionary to every predicate over
    it, so the keys are absent and the predicate answers UNDECIDED.
    """
    from depverdict.geometry import library

    def unavailable():
        raise library.LibraryUnavailable("nothing was found")

    monkeypatch.setattr(library, "chosen", unavailable)
    tc = C.machine_state()["toolchain"]
    assert tc["monomer_library"] is False
    assert not [k for k in tc if k.startswith("monomer_library_")], (
        "a library that could not be selected still named one: "
        + json.dumps({k: v for k, v in tc.items()
                      if k.startswith("monomer_library")}))


def test_a_library_with_no_path_names_nothing(monkeypatch):
    """The other way a selection can come back empty."""
    from depverdict.geometry import library
    monkeypatch.setattr(library, "chosen", lambda: {
        "path": "", "source": "configured", "components": 0,
        "version": "", "update": ""})
    tc = C.machine_state()["toolchain"]
    assert tc["monomer_library"] is False
    assert not [k for k in tc if k.startswith("monomer_library_")]


def test_a_library_carrying_no_version_says_why_rather_than_nothing(
        monkeypatch):
    """Absent with a reason, which is what separates a dictionary whose
    version could not be read from one nobody asked about."""
    from depverdict.geometry import library
    monkeypatch.setattr(library, "chosen", lambda: {
        "path": "/nowhere/monomers", "source": "configured",
        "components": 11, "version": None, "update": None,
        "version_absent_because": "list/mon_lib_list.cif is not in this "
                                  "copy, so it carries no version string"})
    tc = C.machine_state()["toolchain"]
    assert tc["monomer_library"] is True
    assert tc["monomer_library_path"] == "/nowhere/monomers"
    assert "monomer_library_version" not in tc
    assert "monomer_library_update" not in tc
    assert "list/mon_lib_list.cif" in \
        tc["monomer_library_version_absent_because"]


_PLANTED_ABSOLUTE_IMPORT = '''
from depverdict.refine.carry import carry


def drive_a_carry(from_model, to_model):
    """Public, uncatalogued, and its only route to a write is an absolute
    import of this package."""
    return carry(from_model, to_model)
'''


def test_a_writer_reached_through_an_absolute_import_is_still_found(
        monkeypatch, tmp_path):
    """`from depverdict.refine.carry import carry` is the same edge as
    `from ..refine.carry import carry`.

    The absolute form carries a prefix the walk's own module names do not,
    so the prefix is removed before the module is resolved. A writer
    reachable only through such an import is then in the walk, and is
    reported as missing from the catalogue.
    """
    cov = _coverage_with_planted(
        monkeypatch, tmp_path, _PLANTED_ABSOLUTE_IMPORT)
    name = "refine._planted.drive_a_carry"
    assert name in cov["missing_from_catalogue"], (
        "a coordinate writer reachable only through an absolute import of "
        "this package was invisible to the walk: "
        + json.dumps(cov["missing_from_catalogue"]))
    assert cov["missing_from_catalogue"][name]["via"] == ["refine.carry.carry"]


_PLANTED_SCRATCH_ONLY_RECURSIVE = """
from ..geometry.rotamer import single_block_copy


def stage_each(model_path, scratch, remaining):
    single_block_copy(model_path, scratch)
    if remaining:
        return stage_each(model_path, scratch, remaining[1:])
    return scratch
"""

_PLANTED_SCRATCH_ONLY_MUTUAL = """
from ..geometry.rotamer import single_block_copy


def stage_a(model_path, scratch, n):
    single_block_copy(model_path, scratch)
    if n:
        return stage_b(model_path, scratch, n - 1)
    return scratch


def stage_b(model_path, scratch, n):
    single_block_copy(model_path, scratch)
    if n:
        return stage_a(model_path, scratch, n - 1)
    return scratch
"""

_PLANTED_RECURSIVE_MIXED = """
import gemmi

from ..geometry.rotamer import single_block_copy


def stage_each(model_path, scratch, out_path, remaining):
    single_block_copy(model_path, scratch)
    if remaining:
        return stage_each(model_path, scratch, out_path, remaining[1:])
    return _real(model_path, out_path)


def _real(model_path, out_path):
    doc = gemmi.cif.read(model_path)
    doc.write_file(out_path)
    return out_path
"""


def test_a_recursive_scratch_only_caller_is_not_accused(
        monkeypatch, tmp_path):
    """`via` is the complete set of routes, so a function that recurses
    carries itself, and a pair that recurse through each other carry each
    other. Built upwards, the exemption can admit neither, and a function
    whose only write is the declared scratch copy would be reported as
    missing for recursing. The exemption is therefore settled downwards:
    a caller is removed only when one of its routes reaches something that
    is not scratch.
    """
    cov = _coverage_with_planted(
        monkeypatch, tmp_path, _PLANTED_SCRATCH_ONLY_RECURSIVE)
    name = "refine._planted.stage_each"
    assert name not in cov["missing_from_catalogue"], (
        "a recursive caller whose only write is the declared scratch copy "
        "was accused: "
        + json.dumps(cov["missing_from_catalogue"].get(name)))
    assert name in cov["scratch_only"]


def test_mutually_recursive_scratch_only_callers_are_not_accused(
        monkeypatch, tmp_path):
    """The same property for a pair, which a self-reference test does not
    cover: each is in the other's `via`."""
    cov = _coverage_with_planted(
        monkeypatch, tmp_path, _PLANTED_SCRATCH_ONLY_MUTUAL)
    for fn in ("stage_a", "stage_b"):
        name = f"refine._planted.{fn}"
        assert name not in cov["missing_from_catalogue"], (
            f"{fn} writes only the declared scratch copy and was accused: "
            + json.dumps(cov["missing_from_catalogue"].get(name)))
        assert name in cov["scratch_only"]


def test_a_recursive_caller_that_also_reaches_a_real_writer_is_named(
        monkeypatch, tmp_path):
    """The bound on the exemption: settling it downwards does not excuse a
    cycle that reaches a real writer."""
    cov = _coverage_with_planted(
        monkeypatch, tmp_path, _PLANTED_RECURSIVE_MIXED)
    name = "refine._planted.stage_each"
    assert name in cov["missing_from_catalogue"], (
        "a recursive caller that writes the depositor's coordinates was "
        "excused: " + json.dumps(cov["scratch_only"].get(name)))
    assert name not in cov["scratch_only"]



# ------------------------------- a declared loop step is a real one

def test_every_declared_loop_step_writes_coordinates_and_is_called():
    """A declaration is checked against the code it describes.

    A coordinate writer the loop runs between operations is declared in
    `LOOP_STEPS` and so needs no catalogue row. Each declared name must
    be a function the source walk finds writing coordinates, and the
    driver must call it. A name that is declared and no longer called,
    or no longer a writer, fails here.
    """
    import pathlib
    writers = C.coordinate_writers()
    driver = ast.parse((pathlib.Path(C.__file__).parent
                        / "driver.py").read_text())
    called = {n.func.attr for n in ast.walk(driver)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert C.LOOP_STEPS, "no loop step is declared, so nothing was checked"
    for name, what in C.LOOP_STEPS.items():
        assert name in writers, f"{name} is declared and writes no coordinates"
        assert name.rsplit(".", 1)[-1] in called, (
            f"{name} is declared as a loop step and the driver does not "
            f"call it")
        assert len(what) > 40, name
    cov = C.coverage()
    assert set(cov["loop_steps"]) == set(C.LOOP_STEPS)
    for name in C.LOOP_STEPS:
        assert cov["accounted_for"][name].startswith("a step of the decision")
