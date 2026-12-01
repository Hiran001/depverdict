# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Where identification sits in the loop and in the end-to-end chain, as
the policy's comment states it.

The subject-ordering comment in `orchestrate.policy` says what the loop
and the chain do with ligand identity, and each statement in it is
checked against the code that does it: the identification route sorts
ahead of every phase, the phase gate admits it in any phase because it
moves no atom, its operation claims nothing inside the loop, and the
end-to-end chain calls the package's identification, which recodes only
on an exact stereoisomer match, before its baseline request. The comment
must not say that identity is settled before the loop runs, which is
true of the chain's route and not of `--improve`.

On nothing: the comment is located by the function it documents, and a
missing function fails rather than reading as an empty comment.
"""
from __future__ import annotations

import ast
import inspect
import pathlib
import textwrap

from depverdict import endtoend
from depverdict.orchestrate import phases, policy

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"


def _comment_above(func_name: str) -> str:
    lines = inspect.getsource(policy).splitlines()
    at = next(i for i, ln in enumerate(lines)
              if ln.startswith(f"def {func_name}("))
    out = []
    for ln in reversed(lines[:at]):
        if not ln.startswith("#:"):
            break
        out.append(ln[2:].strip())
    assert out, f"no comment above {func_name}"
    return " ".join(reversed(out))


def test_the_comment_states_what_the_loop_does_with_identity():
    text = _comment_above("_subject_order")
    assert "settled before the loop runs" not in text, text
    assert "recodes nothing" in text, text
    assert "phase_index" in text and "any phase" in text, text
    # The chain identifies before its baseline report, so the comment
    # names the call that does it and does not say that the chain
    # recodes nothing.
    assert "identify_and_recode" in text, text
    assert "before its baseline" in text, text
    assert "Neither the loop nor" not in text, text


def test_each_statement_in_the_comment_holds():
    route = policy.ROUTE_OF_OPERATION["ligand.identify_component"]
    assert phases.phase_index({"route": route}) == -1
    assert policy._OPERATION["ligand.identify_component"].claims == \
        policy.CLAIMS_NOTHING
    for ph in phases.PHASES:
        got = phases.gate({"route": route, "where": ""}, model=str(SYNTH),
                          phase_name=ph.name)
        assert got["admitted"] is True, (ph.name, got)
    # The end-to-end chain calls the package's identification before its
    # baseline request, so the statement checked is the order: the
    # identification call precedes the first `fetch_report.fetch` in
    # `chain`, and the helper it calls reaches
    # `ligand.identify.identify_and_recode`, which reads through `advise`,
    # the identification `--identify` runs.
    def _calls(fn):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        return [(n.lineno, n.func.attr if isinstance(n.func, ast.Attribute)
                 else getattr(n.func, "id", ""))
                for n in ast.walk(tree) if isinstance(n, ast.Call)]
    chain_calls = _calls(endtoend.chain)
    ident = [ln for ln, name in chain_calls
             if name == "_identify_before_the_baseline"]
    fetch = [ln for ln, name in chain_calls if name == "fetch"]
    assert ident and fetch, (ident, fetch)
    assert min(ident) < min(fetch), (ident, fetch)
    assert "identify_and_recode" in {
        name for _, name in _calls(endtoend._identify_before_the_baseline)}
    from depverdict.ligand import identify as _ident
    assert "advise" in {name for _, name in
                        _calls(_ident.identify_and_recode)}
