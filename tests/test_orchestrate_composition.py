# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The policy tree and the driver, read together.

Established here: a decision the tree produces is executable by the
driver, and the history row the driver writes is readable by the tree.
These are two halves of one composition. The arms drive
`policy.decide_next` against a row `driver.iterate` wrote, so the path
that reads a row's decision back as an identity runs on the writer's
own output.

The first three properties below are the composition itself. The rest
are what carrying a decision through the loop depends on. Each has an
arm here.

1. The vocabulary. A recommendation names an operation by the function
   that implements it. The driver resolves a catalogue id, and for one
   function there may be several, differing in the sub-operation and
   therefore in what the cycle asserts. The two names are declared
   independently, in `policy.OPERATIONS` and in the catalogue, so they
   are compared.

2. The identity. A caller deciding what to run next has to know what it
   has already run. The identity of a proposal is the operation, the
   site and the arguments, and all three are needed: on the operation
   alone, one angle correction at one residue stops any angle
   correction anywhere else in the structure from being proposed again.

3. The arguments. An operation's required arguments come from the row
   that justified the recommendation, and for some operations the state
   record does not carry what the operation needs. A recommendation
   whose arguments were not built is passed over with the reason and is
   not driven with the arguments absent: `real_space.apply_fits` reads
   an absent target set as every residue in the structure, and raises
   nothing.

4. What the row keeps. A deciding caller that ranks its recommendations
   knows the site, the rule that fired, the measurements it fired on,
   what it passed over and whether it overrode the ranking, and none of
   that is recoverable from the row afterwards. Each absence is a
   stated default rather than a null, because a null cannot be told
   from a writer that does not record the field at all. The readable
   log is rendered and read, so a field in the record and absent from
   the document is detected.

5. Whether a filter could be applied at all. A branch reading a flag
   with `.get` treats a row that does not carry it as a measured False.
   For the flag saying whether an angle spans a polymer link, that is
   the difference between declining a row and restraining it at the
   wrong pair, which REFMAC accepts without a message.

6. Whether a site names a residue. A row's `where` is a display string
   and the insertion code is concatenated to the number, so reading it
   as an identity by dropping the code addresses a different residue
   wherever the plain one is absent.

7. Whether an argument can be accepted. An argument no operation
   declares and no signature names is refused at the boundary that
   owns the arguments, rather than raising inside the call and being
   recorded as the operation failing.

Not established: that any recommendation would improve a structure, or
that any operation works. Every arm runs a stub. A validation report on
a written model answers the first, and nothing in this file writes one.

No arm needs a crystallographic program: no CCP4, no REFMAC, no
MolProbity, no map and no case coordinates. This holds with
`depverdict.ccp4.root` and every program finder emptied. An unset
environment variable does not test it, because `root` searches absolute
candidate directories compiled into the module and finds an
installation whatever the environment says.

The one external input is `tests/synthetic/synthetic.cif`, which
`tests/make_synthetic.py` generates and the fast gate regenerates.
Absent, `main()` returns `2`, the status for a control that could not
run, and names the path and which arms did not run.
"""
from __future__ import annotations

import ast
import contextlib
import os
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from depverdict.orchestrate import catalogue, driver          # noqa: E402
from depverdict.orchestrate import policy as P                # noqa: E402
from depverdict.refine import cycle                           # noqa: E402

import test_orchestrate_driver as D                         # noqa: E402

MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"
POLICY_SRC = ROOT / "depverdict" / "orchestrate" / "policy.py"

results: list = []


def check(label, ok, detail="") -> bool:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          + (f"  [{detail}]" if detail and not ok else ""))
    return bool(ok)


# ------------------------------------------------------- the vocabulary

def _value_strings(node) -> list:
    """Every string this expression can evaluate to, not every string in it.

    A branch that chooses between two catalogue ids writes a conditional
    whose condition carries strings of its own, so walking the whole
    node would collect a record key and a class name as though they were
    catalogue ids. Only the value positions are read.
    """
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.IfExp):
        return _value_strings(node.body) + _value_strings(node.orelse)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: list = []
        for e in node.elts:
            out += _value_strings(e)
        return out
    return []


def declared_recommendations(path=None) -> list:
    """Every `_rec` call that recommends an operation, read from source.

    Parsed rather than collected from a run, as `declared_branch_ids`
    is: a run exercises only the branches that fire on the state in
    hand, and parsing also covers a branch written against a state no
    test supplies.
    """
    src = pathlib.Path(path or POLICY_SRC).read_text()
    out = []
    for node in ast.walk(ast.parse(src)):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_rec"):
            continue
        kws = {kw.arg: kw for kw in node.keywords}
        op = kws.get("operation")
        op = op.value.value if (
            op is not None and isinstance(op.value, ast.Constant)
            and isinstance(op.value.value, str)) else None
        if op is None:
            continue
        action = node.args[1] if len(node.args) > 1 else None
        if not (isinstance(action, ast.Name) and action.id == "RECOMMEND"):
            continue
        bid = node.args[0]
        out.append({
            "branch": bid.value if isinstance(bid, ast.Constant) else "?",
            "operation": op,
            "catalogue_ids": (_value_strings(kws["catalogue_id"].value)
                              if "catalogue_id" in kws else []),
            "line": node.lineno})
    return out


def vocabulary_arm() -> None:
    """Every id a RECOMMEND can name resolves, and names the same callable.

    That an id resolves says the catalogue carries a row of that name.
    The second half compares two independent declarations of one fact:
    the row's callable against the one the policy's own table declares
    for the operation. A renamed function or a re-pointed catalogue row
    is then a failure here rather than a cycle logged under the wrong
    claim.
    """
    declared = declared_recommendations()
    print(f"  {len(declared)} RECOMMEND(s) naming an operation, over "
          f"{len(catalogue.OPERATIONS)} catalogue row(s)")
    # An empty parse is not a pass: a parse that matched nothing would
    # print no failure and establish nothing.
    if not check("the source parse found at least one RECOMMEND",
                 bool(declared)):
        return
    for rec in declared:
        ids = rec["catalogue_ids"]
        if not check(f"{rec['branch']} names a catalogue id", bool(ids),
                     f"line {rec['line']} recommends {rec['operation']} "
                     f"and names none"):
            continue
        for oid in ids:
            try:
                record = driver.resolve(oid)
            except driver.DecisionRefused as exc:
                check(f"{rec['branch']} -> {oid} resolves", False, str(exc))
                continue
            check(f"{rec['branch']} -> {oid} resolves", True)
            call = record["call"]
            own = P._OPERATION.get(rec["operation"])
            if own is None:
                check(f"{rec['operation']} is in the policy's own table",
                      False, f"{rec['branch']} names it and the table "
                             f"does not carry it")
                continue
            check(f"{oid} calls what the policy declares for "
                  f"{rec['operation']}",
                  call.get("module") == own.module
                  and call.get("function") == own.func,
                  f"catalogue says {call.get('module')}."
                  f"{call.get('function')}, policy says "
                  f"{own.module}.{own.func}")


def construction_arm() -> None:
    """A RECOMMEND naming an operation and no catalogue id raises.

    The static parse above covers a recommendation written as a literal
    `_rec` call. This covers a branch that builds its recommendation at
    run time, in a shape the parse does not match.
    """
    bid = "S01_no_class_was_measured"
    why = [P.ev("a path", 1, "==", 1, "none")]
    try:
        P._rec(bid, P.RECOMMEND, "a reason", why,
               operation="geometry.apply")
        check("a RECOMMEND naming no catalogue id raises", False,
              "it was accepted")
    except P.PolicyError as exc:
        check("a RECOMMEND naming no catalogue id raises",
              "catalogue id" in str(exc), str(exc)[:80])
    # The other actions are not required to carry one. Nothing drives a
    # NO OPERATION or a DEPOSITOR DECISION, and both name a function so
    # that a reader can find the measurement behind the reading.
    try:
        r = P._rec(bid, P.NO_OPERATION, "a reason", why,
                   operation="link.resolve_flagged_angle")
        check("a NO OPERATION may name a function and no catalogue id",
              r["operation"] == "link.resolve_flagged_angle"
              and r["catalogue_id"] is None)
    except P.PolicyError as exc:
        check("a NO OPERATION may name a function and no catalogue id",
              False, str(exc)[:80])


# --------------------------------------------------------- the identity

@contextlib.contextmanager
def tree_recommending(recs):
    """Put a fixed ranking in front of `decide_next`.

    The arms below are about the adapter, so the ranking is supplied
    rather than measured: a state record that happened to produce two
    comparable recommendations would make the arm depend on the
    record's content instead of on the reading under test.
    """
    original = P.decide
    P.decide = lambda state: {"recommended": list(recs),
                              "not_recommended": [], "empty_because": None}
    try:
        yield
    finally:
        P.decide = original


def operation_of(oid):
    """The policy's own name for whatever the catalogue id calls.

    Derived rather than typed: a fixture pairing one operation name
    with another's catalogue id is what the definitional check below
    refuses, so a mistyped pairing would report that check failing on
    correct code.
    """
    try:
        call = driver.resolve(oid)["call"]
    except driver.DecisionRefused:
        return "real_space.apply_fits"
    for op in P.OPERATIONS:
        if op.module == call.get("module") and op.func == call.get("function"):
            return op.name
    return "real_space.apply_fits"


def rec(oid, where, kwargs, operation=None):
    """A recommendation in the shape `decide` emits, for one operation.

    `operation` is derived from the catalogue id unless a caller states
    one, so only an arm that is about the mismatch carries one.
    """
    return {"branch": "a probe", "question": "?", "action": P.RECOMMEND,
            "where": where, "because": "a probe",
            "fired_on": [P.ev("a path", 1, "==", 1, "none")],
            "operation": operation or operation_of(oid),
            "catalogue_id": oid,
            "route": "real_space_refit", "rank_within_route": 1.0,
            "kwargs": dict(kwargs)}


def a_real_row(tmp, where, kwargs, override=None):
    """A history row `driver.iterate` emitted, not one built here.

    The row shape is the thing under test, so it has to come from the
    writer. The operation is a stub that writes a real model with a real
    atom moved in it and the state briefs are constructed, so no
    crystallographic program is involved.
    """
    oid = "real_space.torsion_refit"
    key = P.proposal_key(oid, where, kwargs)
    decision = {"operation_id": oid, "kwargs": dict(kwargs),
                "where": where, "proposal_key": key,
                "chosen_by": "a probe", "because": "a probe",
                "branch": "a probe"}
    if override is not None:
        decision["override"] = override
    resolved = D.stub_resolved(op_id=oid)
    before = D.brief(MODEL)
    original_resolve, original_state = driver.resolve, driver.state_of
    driver.resolve = lambda _oid: resolved
    driver.state_of = lambda model, **kw: {
        **D.brief(model), "model": {**D.brief(model)["model"],
                                    "path": str(model),
                                    "sha256_12": D.sha12(model)}}
    try:
        row = driver.iterate(str(MODEL), decision, str(tmp),
                             state_before=before, secondary=False,
                             iteration=1)
    finally:
        driver.resolve, driver.state_of = original_resolve, original_state
    return row, key


def identity_arm(tmp) -> None:
    """The three arms that separate the full reading from a partial one.

    Arm one fails if the identity is read from `row["operation"]`, which
    `iterate` writes as a block of metadata about the callable: building
    the set then raises `TypeError: unhashable type: 'dict'`. Arms two
    and three fail if the key is the operation alone, which no other arm
    in this file detects.
    """
    where, kwargs = "A/1", {"targets": [["A", 1]]}
    row, key = a_real_row(tmp / "row", where, kwargs)
    check("the row the driver wrote carries the proposal key",
          row["decision"].get("proposal_key") == key,
          f"row carries {row['decision'].get('proposal_key')!r}")
    check("the row's `operation` field is a block of metadata, not a name",
          isinstance(row.get("operation"), dict))
    oid = "real_space.torsion_refit"

    def proposed(recommendation):
        """What the adapter proposes, or the exception, against the row.

        A reading that takes the identity from `row["operation"]` raises
        `TypeError: unhashable type: 'dict'` here rather than returning
        a wrong answer, and an uncaught raise reports no arm at all. The
        exception is therefore caught and reported against the arm, so
        the output names what was being checked when it happened.
        """
        with tree_recommending([recommendation]):
            try:
                return P.decide_next({}, [row]), None
            except Exception as exc:                        # noqa: BLE001
                return None, f"{type(exc).__name__}: {exc}"

    out, raised = proposed(rec(oid, where, kwargs))
    check("the same proposal is not proposed again",
          raised is None and out is None,
          raised or f"returned {out and out['operation_id']!r}")

    out, raised = proposed(rec(oid, "B/42", kwargs))
    check("the same operation at a DIFFERENT site is proposed",
          raised is None and out is not None and out["where"] == "B/42",
          raised or "the identity collapsed to the operation alone, so "
          "one correction blocks every other site")

    out, raised = proposed(rec(oid, where, {"targets": [["A", 9]]}))
    check("the same operation at the same site with DIFFERENT arguments "
          "is proposed",
          raised is None and out is not None
          and out["kwargs"] == {"targets": [["A", 9]]},
          raised or "the identity ignored the arguments, so a second "
          "edit to one residue cannot be proposed")

    # Order independence: two spellings of one proposal produce one key,
    # so a proposal already run is recognised however its arguments are
    # ordered.
    check("the key is order independent",
          P.proposal_key(oid, where, {"a": 1, "b": 2})
          == P.proposal_key(oid, where, {"b": 2, "a": 1}))


def persisted_decision_arm(tmp) -> None:
    """Everything the deciding caller said survives into the row.

    A caller that ranks its recommendations knows the site, the rule
    that fired, the measurements it fired on, what it passed over and
    whether it overrode the ranking. None of that is recoverable from
    the row afterwards, so a row that drops it cannot be read back by
    the caller that wrote it, which is what `decide_next` does every
    cycle.

    Each absence is a stated default rather than a null, because a null
    cannot be told from a writer that does not record the field at all.
    """
    where, kwargs = "A/1", {"targets": [["A", 1]]}
    row, key = a_real_row(tmp / "persisted", where, kwargs)
    d = row["decision"]
    for field in ("where", "proposal_key", "branch", "fired_on", "route",
                  "rank_within_route", "skipped_above", "override",
                  "operation_id", "chosen_by", "because", "kwargs_given"):
        check(f"the row persists `{field}`", field in d,
              f"keys: {sorted(d)}")
    check("an override the caller did not record is STATED, not null",
          d.get("override") == "NOT STATED by the caller",
          repr(d.get("override")))

    # A recorded override is kept in the row, including
    # `departs_from_tree`, which `record_override` computes.
    tree = {"recommended": [rec("real_space.torsion_refit", where, kwargs)],
            "not_recommended": [], "ranking": {"basis": "a probe"},
            "empty_because": None}
    override = P.record_override(
        tree, chose={"operation_id": "real_space.torsion_refit",
                     "where": "Z/999"},
        by="a probe", because="a different site")
    row2, _ = a_real_row(tmp / "with_override", where, kwargs,
                         override=override)
    got = row2["decision"].get("override")
    check("a recorded override survives into the row",
          isinstance(got, dict) and got.get("departs_from_tree") is True,
          repr(got)[:120])
    # The readable log is rendered and read. A field persisted into the
    # record and absent from the readable log is a disagreement between
    # the record and the document a person reads.
    import json
    d = tmp / "rendered"
    d.mkdir(parents=True, exist_ok=True)
    log = d / "decision_log.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in (row, row2)) + "\n")
    text = driver._render(log, d / "DECISION_LOG.md",
                          {"criteria": dict(cycle.CRITERIA),
                           "required_criteria": list(driver.REQUIRE)})
    check("the readable log prints the override and its figure",
          "OVERRODE" in text and "departs_from_tree: True" in text,
          text[:200])
    check("the readable log names the rule that fired",
          "rule that fired: a probe" in text, text[:200])
    check("and a row carrying no override prints no override block",
          text.count("OVERRODE") == 1,
          f"{text.count('OVERRODE')} override blocks for 2 rows, one of "
          f"which recorded none")


def refusal_arm() -> None:
    """A row with no recoverable identity raises. It is not skipped.

    A skipped row means the proposal it records is made again every
    cycle and the loop does not advance, with no message. The set of
    done proposals exists to prevent that.
    """
    for label, row in (
            ("a row with no decision block",
             {"iteration": 1, "operation": {"module": "m"}}),
            ("a row whose decision names no operation",
             {"iteration": 1, "decision": {"chosen_by": "x"}}),
            ("a row whose decision is not a mapping",
             {"iteration": 1, "decision": "stub.op"})):
        try:
            P._key_of_history_row(row)
            check(f"{label} raises", False, "it returned a key")
        except P.PolicyError:
            check(f"{label} raises", True)
    # A row written by another deciding caller is still read. The
    # driver's own suites supply a `choose` that carries no proposal key,
    # so a reading that required one would refuse every row those suites
    # produce.
    try:
        k = P._key_of_history_row(
            {"decision": {"operation_id": "stub.op", "kwargs_given": {}}})
        check("a row carrying no proposal key is read from its own fields",
              isinstance(k, str) and "stub.op" in k)
    except P.PolicyError as exc:
        check("a row carrying no proposal key is read from its own fields",
              False, str(exc)[:80])


def arguments_arm() -> None:
    """A recommendation whose arguments are absent is passed over, with
    the reason.

    Where nothing can be driven the adapter raises rather than returning
    None. `driver.run` records None as the deciding caller proposing no
    further operation, which is a statement about the structure, and
    here the tree proposed work that the adapter could not execute.
    """
    missing = rec("refine.external.solve", "B/79", {})
    with tree_recommending([missing]):
        try:
            P.decide_next({}, [])
            check("a recommendation whose required argument is absent is "
                  "not driven", False, "it was returned")
        except P.PolicyError as exc:
            check("a recommendation whose required argument is absent is "
                  "not driven", "targets" in str(exc), str(exc)[:100])

    runnable = rec("real_space.torsion_refit", "A/1",
                   {"targets": [["A", 1]]})
    with tree_recommending([missing, runnable]):
        out = P.decide_next({}, [])
    ok = out is not None and out["operation_id"] == "real_space.torsion_refit"
    check("the next one down is proposed instead", ok,
          f"returned {out and out['operation_id']!r}")
    check("and what was passed over is carried with the reason",
          ok and len(out.get("skipped_above") or []) == 1
          and "targets" in str(out["skipped_above"][0]["why"]),
          f"skipped_above={out and out.get('skipped_above')!r}")

    # The definitional refusal: an id the catalogue does not carry, and an
    # id whose row calls something other than what the policy declares.
    with tree_recommending([rec("not.a.catalogue.id", "A/1", {})]):
        try:
            P.decide_next({}, [])
            check("an id the catalogue does not carry raises", False,
                  "it was returned")
        except P.PolicyError as exc:
            check("an id the catalogue does not carry raises",
                  "catalogue does not carry" in str(exc), str(exc)[:90])
    with tree_recommending([rec("sidechain.truncate", "A/1",
                                {"chain": "A", "seqid": 1,
                                 "keep_through": "CB"},
                                operation="real_space.apply_fits")]):
        try:
            P.decide_next({}, [])
            check("an id calling a different function raises", False,
                  "it was returned")
        except P.PolicyError as exc:
            check("an id calling a different function raises",
                  "different callables" in str(exc), str(exc)[:90])


def residue_identity_arm() -> None:
    """`where` is a display string, read as an identity or refused.

    `state` writes `where` as the chain, an oblique, the residue number
    and the insertion code with nothing between the last two, and the
    altloc is not in it at all. The policy's `_seqid` drops the
    insertion code, which is right for the magnitude comparison it
    serves and wrong for naming a residue an operation will edit: B/79
    and B/79A are different residues, and an argument built by dropping
    the code addresses the wrong one wherever the plain residue is
    absent. Such an argument raises nothing and a model is written, so
    `_where_parts` returns the insertion code, or refuses with a reason.
    """
    p = P._where_parts("B/79")
    check("a plain site parses", p["ok"] and p["chain"] == "B"
          and p["seqid"] == 79 and p["icode"] == "", repr(p))
    p = P._where_parts("B/79A")
    check("an insertion code is RETURNED rather than dropped",
          p["ok"] and p["seqid"] == 79 and p["icode"] == "A", repr(p))
    check("and `_seqid` is the reading that drops it",
          P._seqid("B/79A") == 79)
    for bad in ("", "B", "B/", "79", "B/seven", "B/79AB"):
        p = P._where_parts(bad)
        check(f"{bad!r} is refused with a reason",
              not p["ok"] and bool(p.get("why")), repr(p))


def link_status_arm() -> None:
    """An absent link statement is not a measured "lies in one residue".

    The route that restrains an angle to the report's own target writes a
    REFMAC keyword naming one residue for all three atoms, so it cannot
    restrain an angle that spans a polymer link: such a restraint lands
    on the wrong pair and REFMAC accepts it without a message. The
    filter that keeps those rows out reads a flag, and a row that does
    not carry the flag is counted as not stated and is not proposed.
    """
    def row(**kw):
        # The row states its component, because this arm is about the
        # link statement and the state it builds names no model. A row
        # with neither is one whose subject cannot be established, which
        # is reported as such and has its own control.
        r = {"where": "A/10", "resname": "VAL", "atoms": ["CB", "CA", "C"],
             "report_mean": 110.0, "report_stdev": 1.5}
        r.update(kw)
        return r

    fn = P.BRANCHES["S07_correct_the_angles_under_the_report_s_own_targets"].fn

    def proposed(rows):
        state = {"validation_flags": {"angle": {
            "status": "MEASURED", "value": len(rows), "outliers": rows,
            "measured_by": "a probe"}}}
        return fn(state, {})

    out = proposed([row(spans_a_peptide_bond=False)])
    check("a row stated to lie within one residue is proposed",
          out is not None
          and len((out.get("kwargs") or {}).get("targets") or []) == 1,
          repr(out and out.get("kwargs")))

    out = proposed([row()])
    check("a row carrying NO link statement is not proposed",
          out is None or not ((out.get("kwargs") or {})
                              .get("targets") or []),
          # `out` may be None, which is the branch saying nothing: with
          # no row it can restrain, it returns nothing rather than
          # reporting that every one of zero angles is inside the bar.
          # The detail is built for either shape, because it is
          # evaluated whether or not the check fails.
          f"it built "
          f"{len(((out or {}).get('kwargs') or {}).get('targets') or [])} "
          f"target(s) from a row whose link status was never established")

    out = proposed([row(spans_a_peptide_bond=True)])
    check("a row stated to span a link is not proposed",
          out is None or not ((out.get("kwargs") or {})
                              .get("targets") or []))

    out = proposed([row(spans_a_peptide_bond=False),
                    row(where="A/11"),
                    row(where="A/12", spans_a_peptide_bond=True)])
    stated = out is not None and out.get("link_status_not_stated") == 1
    check("and the count with no statement is reported, not dropped",
          stated, repr(out and out.get("link_status_not_stated")))


def unknown_argument_arm() -> None:
    """An argument the operation cannot accept is refused by name.

    The refusal is made in `driver._build_kwargs`, the boundary that
    owns the arguments, before the call. Forwarded instead, an argument
    such as a count derived from a recommendation raises `TypeError`
    inside the call and is recorded as the operation failing.
    """
    def takes_two(*, model, out_dir, targets=None):
        return {"output": None}

    r = D.stub_resolved(takes_two, required=("model", "out_dir"),
                        optional={"targets": None})
    try:
        driver._build_kwargs(r, {"operation_id": "stub.op",
                                 "kwargs": {"n_targets": 3}},
                             model="m.cif", out_dir="o", maps=None,
                             reflections=None)
        check("an argument the operation does not accept is refused",
              False, "it was forwarded")
    except driver.DecisionRefused as exc:
        check("an argument the operation does not accept is refused",
              "n_targets" in str(exc), str(exc)[:90])
    built = driver._build_kwargs(
        r, {"operation_id": "stub.op", "kwargs": {"targets": [["A", 1]]}},
        model="m.cif", out_dir="o", maps=None, reflections=None)
    check("a declared argument still passes",
          built["kwargs"]["targets"] == [["A", 1]])
    check("and the check reports that it ran",
          built["unknown_arguments_checked"] is True)
    # The coverage of the check is stated. An operation whose signature
    # takes any keyword name cannot be checked this way, and the record
    # says so.
    loose = D.stub_resolved(required=("model", "out_dir"))
    built = driver._build_kwargs(
        loose, {"operation_id": "stub.op", "kwargs": {"anything": 1}},
        model="m.cif", out_dir="o", maps=None, reflections=None)
    check("an operation accepting any keyword name says it was not checked",
          built["unknown_arguments_checked"] is False)


def main() -> int:
    results.clear()
    if not MODEL.is_file():
        print(f"  {MODEL} is absent, and the round-trip arms need a real")
        print("  model to move an atom in. Run tests/make_synthetic.py.")
        print("  DID NOT RUN: the identity arms, which are the ones that")
        print("  read a row the driver wrote. NOT A PASS: nothing was")
        print("  compared, so nothing was established.")
        return 2
    tmp = ROOT / "tests" / f"_composition_tmp_{os.getpid()}"
    print("  the vocabulary")
    vocabulary_arm()
    construction_arm()
    print("  the identity")
    try:
        identity_arm(tmp)
        persisted_decision_arm(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    refusal_arm()
    print("  the arguments")
    arguments_arm()
    residue_identity_arm()
    link_status_arm()
    unknown_argument_arm()
    print(f"\n  {sum(results)} of {len(results)} checks pass")
    print("  WHAT THIS DOES NOT CHECK: whether any recommendation would "
          "improve a structure, and whether any operation works. Every "
          "arm runs a stub, so what is established is that a decision "
          "the tree produced is resolvable and that the history reading "
          "is consistent with the row the driver writes.")
    return 0 if all(results) else 1


def test_orchestrate_composition():
    """The pytest entry point, so an ordinary run collects this file."""
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())


def test_the_two_tables_agree_about_what_an_operation_claims():
    """`policy.OPERATIONS.claims` and the catalogue row's `claim` agree.

    The two are declarations of one fact, held in different files. The
    policy table states what an operation claims, and the catalogue row
    states the same thing for the row a decision resolves.

    The field is descriptive rather than behavioural: no acceptance
    condition is chosen from it. It is read by anything that describes
    the operation, including a generated capability document, so the
    two tables are compared here and a document built from either says
    the same.

    A truncation, for example, claims `deletion` in both. It asserts
    that the atoms beyond the cut were not observed, which is a claim
    about the experiment and not about where a group sits, and the next
    refinement does not reverse it.
    """
    from depverdict.orchestrate import driver as _drv

    compared, missing, bad = 0, [], []
    for op in P.OPERATIONS:
        try:
            rec = _drv.resolve(op.name)["record"]
        except Exception:                                     # noqa: BLE001
            # An operation name that is not a catalogue id is covered
            # by the vocabulary arm above, so there is nothing to
            # compare here.
            missing.append(op.name)
            continue
        got = rec.get("claim")
        if not got:
            missing.append(op.name)
            continue
        compared += 1
        if got != op.claims:
            bad.append(f"{op.name}: policy {op.claims!r} vs "
                       f"catalogue {got!r}")

    # Not a pass if nothing was compared: an empty comparison would
    # report the same as full agreement.
    assert compared, (
        f"no operation's claim could be compared, so nothing was "
        f"established; {len(missing)} had no catalogue claim")
    assert not bad, "; ".join(bad)
    print(f"\n  claims compared: {compared} of {len(P.OPERATIONS)}; "
          f"{len(missing)} have no catalogue row to compare against")
