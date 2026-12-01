# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Read a check's own source, for controls that a run cannot establish.

A run exercises only the branches its fixture reaches. A branch that would
promote a severity past what the measurement supports need not be reached
by any fixture, so a control that only runs the check does not see it. The
functions here read the source instead.

They are shared by the suites rather than copied into each one, so that
every suite applies the same rule.
"""
from __future__ import annotations

import ast
import inspect
import textwrap


def severities_emitted(fn) -> set:
    """Every severity a `Finding(...)` in this function is built with.

    The severity is `Finding`'s second positional argument. A call that
    passes it some other way is reported as `NOT PASSED POSITIONALLY`
    rather than ignored, so a rewrite cannot hide a promotion by changing
    the call style.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    out = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", ""))
        if name != "Finding":
            continue
        if len(node.args) < 2:
            out.add("NOT PASSED POSITIONALLY")
            continue
        out |= _severity_names(node.args[1], _locals(tree))
    return out


def _locals(tree) -> dict:
    """name -> the severity names it can hold, for a local assignment.

    A check that chooses between two severities writes
    `severity = INFO if analysed else UNCHECKED` and passes the variable,
    so reading the call alone gives the variable's name and not the
    severities it can hold. Both branches of a conditional are collected,
    because the call can emit either.
    """
    out: dict = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        got = _severity_names(node.value, {})
        if got:
            out.setdefault(target.id, set()).update(got)
    return out


def _severity_names(node, known: dict) -> set:
    """Every severity name this expression can evaluate to."""
    if isinstance(node, ast.Name):
        return set(known.get(node.id, {node.id}))
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.Constant):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return (_severity_names(node.body, known)
                | _severity_names(node.orelse, known))
    return {"NOT A NAME"}


def names_mentioned(fn) -> set:
    """Every attribute and name the function's source refers to.

    For a control that asserts a function does not consult something, for
    example the author numbering of a residue, which adjacency is never
    derived from.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Name):
            out.add(node.id)
    return out
