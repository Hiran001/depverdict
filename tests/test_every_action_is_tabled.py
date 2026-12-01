# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every action the command line dispatches has a row in the one-action table.

The command line runs one action per invocation and refuses a second.
The refusal reads a table. The dispatch that follows runs in source
order and returns on the first match, so an action with no row in the
table would be invisible to the refusal: placed early it would win
without notice, and placed late it would lose, so that the write the
user asked for does not happen while the run exits 0.

The set of actions is derived from the source and not from a list held
here, because a list kept in a test agrees with itself whatever the
dispatch does. The control reads `main`, collects every dispatch branch
that returns, and requires its test to read a flag the table also reads.
"""
from __future__ import annotations

import ast
import pathlib
import shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLI = ROOT / "depverdict" / "cli.py"
SYNTH = ROOT / "tests" / "synthetic"

#: Dispatch branches that are not actions, keyed by the flags their test
#: reads, each with the reason. Any other branch that returns is an
#: action and needs a row.
NOT_ACTIONS = {
    (): "the refusal itself, which reads the table and no flag",
    ("report",): "how the default check's findings are printed",
    ("strict",): "the default check's exit status under --strict",
}


def _dests(node) -> set:
    out = set()
    for n in ast.walk(node):
        if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id == "a"):
            out.add(n.attr)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "getattr" and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "a"
                and isinstance(n.args[1], ast.Constant)):
            out.add(n.args[1].value)
    return out


def _table_and_branches():
    tree = ast.parse(CLI.read_text())
    main = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    line, table = None, {}
    for n in ast.walk(main):
        if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id == "_ACTIONS"
                        for t in n.targets)):
            line = n.lineno
            for k, v in zip(n.value.keys, n.value.values):
                table[k.value] = _dests(v)
    assert line, "the one-action table was not found in main()"
    branches = []

    def walk(stmts):
        """Dispatch branches at any depth, without entering one.

        A branch is an `if` that returns. Its own inner tests are that
        action's validation of its inputs and are not descended into.
        A `try` or `with` wrapping several branches is descended into,
        because actions are dispatched inside such blocks and a walk of
        the top level alone would not see them.
        """
        for n in stmts:
            if getattr(n, "lineno", 0) <= line and not isinstance(
                    n, (ast.Try, ast.With)):
                continue
            if isinstance(n, ast.If):
                if any(isinstance(x, ast.Return) for x in ast.walk(n)):
                    branches.append((n.lineno,
                                     tuple(sorted(_dests(n.test)))))
                continue
            if isinstance(n, ast.Try):
                walk(n.body)
            elif isinstance(n, ast.With):
                walk(n.body)

    walk(main.body)
    return table, branches


def test_the_walk_finds_the_table_and_the_dispatch():
    """A walk that found nothing would let the control below pass over an
    empty set, so the table and the branch list have minimum sizes."""
    table, branches = _table_and_branches()
    assert len(table) >= 40, len(table)
    assert len(branches) >= 30, len(branches)
    assert "--improve" in table and "--check-delivery" in table


def test_every_dispatch_branch_that_returns_reads_a_tabled_flag():
    table, branches = _table_and_branches()
    tabled = set().union(*table.values())
    untabled = [(ln, d) for ln, d in branches if not (set(d) & tabled)]
    unexplained = [(ln, d) for ln, d in untabled if d not in NOT_ACTIONS]
    assert not unexplained, (
        "these dispatch branches return and read no flag the one-action "
        "table reads, so each can silently win or lose beside another "
        "action: " + ", ".join(f"cli.py:{ln} {list(d)}"
                               for ln, d in unexplained))
    # Every declared exception still has a branch. A reason kept for a
    # branch that is gone would be an exemption with no subject.
    seen = {d for _, d in untabled}
    stale = sorted(str(k) for k in NOT_ACTIONS if k not in seen)
    assert not stale, f"declared exceptions with no branch: {stale}"


def _inputs(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for name in ("synthetic.cif", "synthetic_maps.mtz", "synthetic.mtz",
                 "synthetic_notes.md"):
        shutil.copy(SYNTH / name, d / name)
    return d


@pytest.mark.parametrize("pair", [
    ("--apply-unsupported", "trim", "--geometry"),
    ("--advise-unsupported", "--apply-unsupported", "trim"),
    ("--advise-ligand-geometry", "--geometry"),
])
def test_an_action_that_had_no_row_is_refused_beside_another(tmp_path, pair,
                                                             capsys):
    """Each of these pairs is two actions: the run is refused with exit
    status 2 and nothing is written."""
    from depverdict import cli
    d = _inputs(tmp_path)
    rc = cli.main([str(d / "synthetic.cif"), *pair,
                   "--maps", str(d / "synthetic_maps.mtz"),
                   "--out-dir", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2, (rc, err[:200])
    assert "separate actions" in err, err[:300]
    assert not (tmp_path / "out").exists(), "something was written"


def test_one_of_them_alone_still_runs(tmp_path, capsys):
    from depverdict import cli
    d = _inputs(tmp_path)
    rc = cli.main([str(d / "synthetic.cif"), "--advise-unsupported",
                   "--maps", str(d / "synthetic_maps.mtz")])
    err = capsys.readouterr().err
    assert rc == 0, (rc, err[:300])
    assert "separate actions" not in err


def test_unmerged_data_can_be_given_to_the_delivery_check(tmp_path, capsys):
    """`--unmerged` beside `--check-delivery` is an input to the delivery
    check and not a second action, so the pair is not refused."""
    from depverdict import cli
    d = _inputs(tmp_path)
    rc = cli.main([str(d / "synthetic.cif"), "--check-delivery",
                   "--sf", str(d / "synthetic.mtz"),
                   "--unmerged", str(d / "synthetic_notes.md")])
    io = capsys.readouterr()
    assert "separate actions" not in io.err, io.err[:300]
    # The delivery check ran: it prints its own verdict in either case.
    assert ("REFUSED" in io.out + io.err) or rc == 0, (rc, io.out[:200])
