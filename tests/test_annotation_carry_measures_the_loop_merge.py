# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The annotation-carry benchmark and its control measure the loop's merge.

`bench/measure_annotation_carry.py` records how much annotation a merge
keeps across a refinement, and `tests/test_carry_annotation.py` asserts
that record. A figure measured on a function the refinement loop does not
call says nothing about the model a user receives. The merge the loop
calls is read from `orchestrate.driver.one_block_model`, and every merge
call in the benchmark and in its control must be that function.

Both of those files need REFMAC, so this control reads their source rather
than running them, and runs without any refinement program.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DRIVER = ROOT / "depverdict" / "orchestrate" / "driver.py"
BENCH = ROOT / "bench" / "measure_annotation_carry.py"
CONTROL = ROOT / "tests" / "test_carry_annotation.py"

#: The two merges `depverdict.refine.carry` defines.
MERGES = ("carry", "merge_values")
#: The names the three files bind the module to.
MODULE_NAMES = ("carry", "_carry")


def _merge_calls(tree) -> list:
    """The merge each `carry.<merge>(...)` call in `tree` names."""
    return [n.func.attr for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr in MERGES and isinstance(n.func.value, ast.Name)
            and n.func.value.id in MODULE_NAMES]


def _in_function(path, name):
    tree = ast.parse(path.read_text())
    fns = [n for n in ast.walk(tree)
           if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(fns) == 1, f"{path.name} defines {len(fns)} `{name}`"
    return fns[0]


def test_the_matcher_sees_either_merge():
    """The matcher is shown to tell the two merges apart, so an empty or
    one-sided result below is a fact about the files."""
    tree = ast.parse("carry.carry(a, b, c)\n_carry.merge_values(a, b, c)\n"
                     "other.carry(a)\n")
    assert _merge_calls(tree) == ["carry", "merge_values"]


def test_the_loop_merges_with_one_function():
    got = _merge_calls(_in_function(DRIVER, "one_block_model"))
    assert got and len(set(got)) == 1, (
        f"`one_block_model` calls {got}: the merge the loop uses is not one "
        f"function, so there is no single merge to measure")


def test_the_benchmark_and_its_control_measure_the_loop_s_merge():
    want = set(_merge_calls(_in_function(DRIVER, "one_block_model")))
    for path in (BENCH, CONTROL):
        got = _merge_calls(ast.parse(path.read_text()))
        assert got, f"{path.name} calls no merge, so it measures none"
        assert set(got) == want, (
            f"{path.name} calls {sorted(set(got))} and the refinement loop "
            f"calls {sorted(want)}: the figure it records or asserts is "
            f"about a merge no user's model passes through")
