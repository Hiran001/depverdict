#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the policy read fields a real state carries?

The policy's branches cite the quantities they fired on by path, as
strings like `validation_flags.angle.outliers[3].z_library`. Those paths
are the contract between the policy and the state builder, and this
control checks that the two halves name the same fields. Each cited path
must end in a field name that appears as a string literal in some module
of the package other than the policy, or be declared in `DECLARED` with
its reason. Three are declared:
`validation_flags.<kind>.outliers[N].z_library`,
`...outliers[N].density.worst_fall_sigma` and
`sequence.settled_to_seqid`. No state builder writes any of them.

A branch that reads a field nothing writes cannot fire on a state the
builder produces, and a branch that stands aside only where such a field
is present fires on every row. Tests that build a row by hand with the
keys the policy reads detect neither case, so the paths are read here
from the policy's source and compared with the producer.

Not checked: that a path the state writes carries a sensible value, or
that a branch's logic is right. The control checks that the two halves
of the contract name the same fields.

Usage: ./.venv/bin/python -m pytest tests/test_policy_reads_a_real_state.py
"""
from __future__ import annotations

import ast
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
POLICY = ROOT / "depverdict" / "orchestrate" / "policy.py"
STATE = ROOT / "depverdict" / "orchestrate" / "state.py"
DRIVER = ROOT / "depverdict" / "orchestrate" / "driver.py"

#: Paths the policy cites that no state builder writes, each with the
#: reason it is tolerated. A path listed here is printed by the test, so
#: an allowance stays visible and is not read as agreement.
DECLARED = {
    "validation_flags.*.outliers[*].z_library":
        "the library Z for a report-flagged restraint. It is arithmetic "
        "on three fields the row carries, `observed`, `library_ideal` "
        "and `library_sigma`. It is not computed, for a measured "
        "reason: over the 148 reports in "
        "bench/downloads/valreports_cohort that declare an angle "
        "outlier, 4954 rows, R15 recommends 3558 rows without it and "
        "1654 with it, R13 taking 1942 of them as DEPOSITOR DECISION at "
        "its order of 220 against R15 at 240. On one model, 11 of 11 "
        "corrections cleared the archive's flag while the library Z "
        "passed 5.0 on one of them, so supplying this quantity without "
        "first settling which reference governs would switch off 53 "
        "per cent of the only route here with an independent clearance "
        "measurement. Which of the two branches should decide first "
        "is not settled by this control. The absence is named in "
        "`coverage.extensions_absent` on every run.",
    "validation_flags.*.outliers[*].density.worst_fall_sigma":
        "the density a proposed move would cost. It exists only after an "
        "operation has been proposed and the state brief proposes "
        "nothing, so it is null on every row of every real state. The "
        "suppressing branch, R16, does not rest on it.",
    "sequence.settled_to_seqid":
        "the highest residue number whose identity the record calls "
        "settled. Nothing in the package writes it, and the state has no "
        "`sequence` block, so the branch reading it, R01, cannot fire on "
        "a state the builder writes.",
}


def _cited_paths() -> set:
    """Every quantity path the policy's branches cite, from its source.

    Read from the AST and not by running the policy, because a branch
    that never fires cites nothing at runtime, and that is the case this
    control is for.
    """
    tree = ast.parse(POLICY.read_text())
    out = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", None) or getattr(fn, "attr", None)
        if name != "ev" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            out.add(first.value)
        elif isinstance(first, ast.JoinedStr):
            # An f-string: keep the literal parts and mark the holes, so
            # `...outliers[{i}].z_library` normalises the same way a
            # plain string does.
            parts = []
            for v in first.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                else:
                    parts.append("*")
            out.add("".join(parts))
    return out


def _normalise(p: str) -> str:
    p = re.sub(r"\[[^\]]*\]", "[*]", p)
    p = re.sub(r"\{[^}]*\}", "*", p)
    # A path naming one flag class stands for all of them.
    p = re.sub(r"^validation_flags\.[a-z_]+\.", "validation_flags.*.", p)
    return p.strip()


def _written_leaves() -> set:
    """Every bare string literal anywhere in the package except the policy.

    The scan is broad by design. The question is whether a field name
    exists anywhere in the producer, and a narrow scan would report a
    field as missing because it is built in a helper the scan did not
    open. Over the whole package, a miss means that nothing in depverdict
    writes the name.

    The policy itself is excluded, so that a name it uses does not count
    as written.
    """
    out = set()
    for f in sorted((ROOT / "depverdict").rglob("*.py")):
        if f.resolve() == POLICY.resolve():
            continue
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:                                 # pragma: no cover
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if v and " " not in v and "." not in v and len(v) < 60:
                    out.add(v)
    return out


def _is_a_path(p: str) -> bool:
    """A cited string that names a quantity, not a label for one.

    Several branches cite a human label rather than a path, such as
    `gap_rsr (derived)` or `validation_flags.<class>`. Those name no
    field and testing them against the producer would report a gap that
    is a wording choice.
    """
    if "(" in p or "<" in p or ">" in p:
        return False
    return bool(p) and p != "*"


def test_every_path_the_policy_cites_has_a_leaf_the_state_writes():
    cited = {_normalise(p) for p in _cited_paths()}
    assert cited, "no cited path was found, so this control checked nothing"
    written = _written_leaves()
    missing = []
    skipped = sorted(p for p in cited if not _is_a_path(p))
    for path in sorted(p for p in cited if _is_a_path(p)):
        leaf = path.rsplit(".", 1)[-1].replace("[*]", "")
        if not leaf or leaf == "*":
            continue
        if leaf not in written:
            missing.append(path)

    undeclared = [p for p in missing if p not in DECLARED]
    for p in sorted(set(missing) & set(DECLARED)):
        print("DECLARED, and still unwritten: %s\n    %s"
              % (p, DECLARED[p]))
    print("%d cited path(s); %d skipped as a label rather than a path: %s"
          % (len(cited), len(skipped), skipped))
    assert not undeclared, (
        "the policy cites %d path(s) whose leaf no orchestration module "
        "writes, and they are not declared: %s. A branch reading a field "
        "nothing produces cannot fire, and its tests pass because they "
        "build the row by hand."
        % (len(undeclared), undeclared))


def test_the_declared_gaps_are_still_gaps_and_not_quietly_fixed():
    """A declared path that something writes fails here.

    The declaration is then removed, so the control above covers the
    path and `DECLARED` holds only paths that are unwritten.
    """
    written = _written_leaves()
    fixed = [p for p in DECLARED
             if p.rsplit(".", 1)[-1].replace("[*]", "") in written]
    assert not fixed, (
        "these paths are declared as unwritten and something now writes "
        "them: %s. Remove the declaration so the control covers them."
        % fixed)


#: One state carrying every extension `CONTRACT` declares. The control
#: below removes one at a time, so the fixture is the positive arm and
#: each removal is a negative arm.
def _state_with_every_extension() -> dict:
    def node(value, **extra):
        return {"status": "MEASURED", "value": value,
                "measured_by": "tests/test_policy_reads_a_real_state.py",
                **extra}

    def row(kind):
        return {"where": "A/10", "atoms": ["N", "CA", "CB"],
                "observed": 120.0, "z": -6.0, "report_mean": 111.0,
                "report_stdev": 1.5, "spans_a_peptide_bond": False,
                "z_library": -2.0, "library_ideal": 111.0,
                "library_sigma": 4.5, "ceiling_against_report": 0.0,
                "still_past_the_report_s_bar": True,
                "density": {"verdict": "SUPPORTED",
                            "worst_fall_sigma": 0.1},
                "kind_for_the_fixture": kind}
    return {
        "model": {"chains": node(["A", "B"]), "n_atoms": node(1000)},
        "validation_flags": {
            "angle": node(1, residues=["A/10"], outliers=[row("angle")]),
            "bond": node(1, residues=["A/10"], outliers=[row("bond")]),
            "plane": node(1, residues=["A/10"], outliers=[row("plane")]),
            "rsrz": node(1, residues=["A/10"],
                         outliers=[{"where": "A/10", "rsrz": 3.1}]),
            "chirality": node(0, residues=[], outliers=[]),
        },
        "hand": {"ligand": node(0, sites=[], n_read=0),
                 "ca": node(0, sites=[], n_measured=0)},
        "inputs": {"ligand_identity": {}},
        "sidechain_evidence": {"A/10": {
            "recommendation": {"action": "none", "branch": "fixture",
                               "because": "the fixture supplies the "
                                          "key and nothing more"}}},
        "sequence": {"settled_to_seqid": 60},
        "refit_reach": {"rsr_median": 0.05},
        "rsr_per_rsrz": {"by_type": {"LEU": 0.01}},
        "route_evidence": {"covalent_geometry": {"offered": 1, "applied": 1,
                                                 "cleared": 1}},
        "operations_available": {"angle": ["geometry.angle"]},
    }


def _drop(state: dict, path: str) -> None:
    """Remove exactly the quantity `path` names, in place.

    A row-level path loses its leaf from every row of the classes it
    applies to. Anything else loses its last component.
    """
    P = _policy()
    m = P._ROW_EXTENSION.match(path)
    if m is not None:
        cls, leaf = m.group(1), m.group(2)
        classes = (("bond", "angle", "plane") if cls == "<class>"
                   else (cls,))
        for c in classes:
            for r in state["validation_flags"][c]["outliers"]:
                r.pop(leaf, None)
        return
    parts = path.split(".")
    node = state
    for part in parts[:-1]:
        assert isinstance(node, dict) and part in node, (
            "the fixture does not supply %r, so this control cannot test "
            "it either way. Add it to _state_with_every_extension(): a "
            "declared extension no fixture carries is an extension this "
            "control does not cover." % path)
        node = node[part]
    assert parts[-1] in node, (
        "the fixture does not supply %r, so this control cannot test it "
        "either way. Add it to _state_with_every_extension()." % path)
    node.pop(parts[-1], None)


def _policy():
    """The policy module of this tree, or a refusal naming what it got.

    The venv installs `depverdict` as an editable package whose finder
    maps the name to one fixed directory, so under `python -I` a module
    imported before this helper runs resolves there and is cached. The
    rest of this file reads `POLICY` as source from `ROOT`, so a cached
    module from elsewhere would have the two halves describing two
    trees. That is not a pass: the module measured would not be the tree
    whose source is read.
    """
    import importlib
    import sys
    sys.path.insert(0, str(ROOT))
    mod = importlib.import_module("depverdict.orchestrate.policy")
    got = pathlib.Path(mod.__file__).resolve()
    assert got == POLICY.resolve(), (
        "this control reads %s as source and imported %s as a module, so "
        "it would report on a tree it is not in. Run this file on its "
        "own, or import it first in the session." % (POLICY, got))
    return mod


def test_every_declared_extension_is_named_in_coverage_when_it_is_absent():
    """Every extension `CONTRACT` declares is named in the coverage
    block when a record lacks it.

    The policy's contract states that an extension field a record lacks
    is listed in `coverage.extensions_absent` on every run, so that a
    reader can see which branches had no input. The block is derived
    from `CONTRACT`, so every declared extension reaches it, including
    the three row-level ones that R13, R15 and R17 rest on.

    Both arms are run for each extension. With the extension present
    the path must be absent from the block, and with it removed the path
    must be named, so a block that named everything would fail.
    """
    P = _policy()
    assert P.EXTENSION_FIELDS, "no extension is declared, so this checked nothing"
    present_but_named, absent_but_unnamed = [], []
    for path in P.EXTENSION_FIELDS:
        full = P.decide(_state_with_every_extension())
        if path in full["coverage"]["extensions_absent"]:
            present_but_named.append(path)
        st = _state_with_every_extension()
        _drop(st, path)
        got = P.decide(st)["coverage"]
        if path not in got["extensions_absent"]:
            absent_but_unnamed.append(path)
    print("%d extension(s) declared; each tested present and absent"
          % len(P.EXTENSION_FIELDS))
    assert not present_but_named, (
        "these extensions ARE supplied and the coverage block still "
        "reports them absent, which is a control that cannot fail: %s"
        % present_but_named)
    assert not absent_but_unnamed, (
        "these extensions were removed from the state and "
        "coverage.extensions_absent does not name them, so a branch "
        "resting on one said nothing and the record reads as agreement: "
        "%s" % absent_but_unnamed)


def test_a_row_level_extension_with_no_rows_is_not_counted_as_a_gap():
    """An empty comparison is not evidence, and it is not a gap either.

    Where no row of the relevant class exists there is nothing for the
    field to be absent from, so the path belongs in
    `extensions_not_testable` with its reason and not in
    `extensions_absent`. Reporting it as a gap would fault a record that
    is correct.
    """
    P = _policy()
    st = _state_with_every_extension()
    for cls in ("bond", "angle", "plane"):
        st["validation_flags"][cls] = {
            "status": "MEASURED", "value": 0, "measured_by": "the control",
            "residues": [], "outliers": []}
    cov = P.decide(st)["coverage"]
    named = {e["path"] for e in cov["extensions_not_testable"]}
    row_paths = {p for p, _, _ in P._row_extension_targets()}
    assert row_paths, "no row-level extension is declared"
    assert row_paths <= named, (
        "a row-level extension with no rows to test is not reported as "
        "untestable: %s" % sorted(row_paths - named))
    assert not (row_paths & set(cov["extensions_absent"])), (
        "a row-level extension was counted as a gap over a record with "
        "no rows of its class: %s"
        % sorted(row_paths & set(cov["extensions_absent"])))
    for e in cov["extensions_not_testable"]:
        assert e.get("because"), (
            "%s is reported untestable with no reason" % e["path"])


def test_the_suppressing_branch_does_not_rest_on_an_unwritten_field():
    """R16 is answerable from a state the builder makes.

    No state sets `row["density"]["worst_fall_sigma"]`, so a branch that
    stood aside only where it is present would fire on every angle and
    bond row and no covalent correction could be recommended. R16
    therefore also consults `maps_used`.
    """
    src = POLICY.read_text()
    i = src.index("def _r16(")
    body = src[i:src.index("@branch", i + 10)]
    assert "maps_used" in body, (
        "R16 does not consult maps_used, so it has nothing it can "
        "answer from a real state")
