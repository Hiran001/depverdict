# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The end-to-end chain gives the local loop every input its own route gives it.

Two routes run the same decision loop: the loop's own (`--improve`, the
`improve` tool) and the end-to-end chain, which wraps it between two
archive reports. An input the first passes and the second omits is an
option a caller supplied and the run did not use, with nothing in the
record to say so. The comparison is made on the parsed call sites, so it
covers a route whether or not a suite happens to execute it.

On nothing: a route whose call into the loop cannot be found fails here,
because zero keywords compared is not agreement.
"""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent / "depverdict"

# The archive report is the chain's own (it fetches one). The phase gate,
# the R-free interval, `secondary` and `molprobity_timeout` keep the loop's
# defaults on both routes.
SUPPLIED_BY_THE_CHAIN_ITSELF = {"report"}


def _loop_calls(path):
    """Every call of the driver's `run`, as {lineno: set of keywords}."""
    tree = ast.parse(path.read_text())
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("_drv", "_driver")):
            continue
        out[node.lineno] = {k.arg for k in node.keywords if k.arg}
    return out


def test_the_chain_passes_every_input_the_loop_route_passes():
    own = {}
    for name in ("cli.py", "server.py"):
        for line, kws in _loop_calls(ROOT / name).items():
            own[f"{name}:{line}"] = kws
    chain = _loop_calls(ROOT / "endtoend.py")
    assert own, "no call into the loop was found on its own route"
    assert len(chain) == 1, chain
    passed = next(iter(chain.values()))
    wanted = set().union(*own.values())
    missing = wanted - passed
    assert not missing, (
        f"the end-to-end chain omits {sorted(missing)}, which the "
        f"loop's own route passes at {sorted(own)}")
    assert SUPPLIED_BY_THE_CHAIN_ITSELF <= passed


def test_both_transports_hand_the_chain_the_same_inputs():
    """The command line and the server each pass the dictionary and the ions."""
    for name in ("cli.py", "server.py"):
        tree = ast.parse((ROOT / name).read_text())
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "chain"]
        assert len(calls) == 1, (name, len(calls))
        kws = {k.arg for k in calls[0].keywords if k.arg}
        assert {"libin", "structural_ions"} <= kws, (name, sorted(kws))


def test_the_chain_declares_both_inputs():
    tree = ast.parse((ROOT / "endtoend.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "chain")
    declared = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    assert {"libin", "structural_ions"} <= declared, sorted(declared)
