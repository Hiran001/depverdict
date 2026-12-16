# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every surface that explains the R-free bar gives the same basis for it.

The bar on R-free against the run's input (`--r-free-max-rise`,
`r_free_max_rise`) is explained in the README, GUIDE.md, both copies of
AGENT_BRIEF.md, the command line's help and the server's `improve` and
`end_to_end` tools. What each arm establishes, on every surface:

  * **The basis for relaxing it is the program's own archive comparison.**
    Up to `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']` the program's own
    comparison of two archive reports treats an R-free change as noise, and
    the surface says the bar "may be relaxed" for a poorly refined model.
  * **The bar's anchor is stated.** The bar is measured against the run's
    input, so once a whole-model refinement is kept it rarely decides a
    later cycle.
  * **It decides only where measured.** Each surface carries its own
    sentence saying so (`WHERE_MEASURED`): that where an R-free is not
    measured the comparison is not made, or that the bar, or the decision
    it makes, applies where both values are measured.
  * **No spread between repeat runs is given as the reason.** No surface
    gives the variation of R-free between repeat runs, or a spread of one
    cycle's rise, as the reason for the default or for relaxing it.

Text is compared with its whitespace collapsed, so a line break inside a
phrase does not hide it. Nothing needs CCP4; the server arms need the
`mcp` package and are skipped with that reason where it is absent.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

BASIS = "comparison of two archive reports treats an R-free change as noise"
ANCHOR = "rarely decides a later cycle"
RELAX = "may be relaxed"
MEASURED = re.compile(r"not measured|where (both R-free values are|it is) "
                      r"measured|measures both")
SPREAD_AS_REASON = ("run-to-run variation", "0.0001 to 0.0002",
                    "0.0001` to `0.0002", "single cycle's rise differed")

#: The sentence on each surface that says where R-free decides.
WHERE_MEASURED = {
    "README.md": ["Where either is not measured the comparison is not made"],
    "GUIDE.md": [
        "Where either R-free is not measured the comparison is not made",
        "R-free, which a refinement must have measured on both models",
        "R-free against the run's input decides each round where it is "
        "measured"],
    "AGENT_BRIEF.md": [
        "Where both R-free values are measured, that bar decides for every "
        "operation",
        "R-free against the run's input deciding the cycle where it is "
        "measured"],
    "depverdict/guidance/AGENT_BRIEF.md": [
        "Where both R-free values are measured, that bar decides for every "
        "operation",
        "R-free against the run's input deciding the cycle where it is "
        "measured"],
    "--help": ["Where either R-free is not measured the comparison is not "
               "made"],
}


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def _help() -> str:
    from depverdict import cli
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        cli.main(["--help"])
    return out.getvalue()


def _surface(name: str) -> str:
    """One surface's text, read alone, so an arm about one surface does not
    depend on another existing."""
    if name == "--help":
        return _help()
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["README.md", "GUIDE.md", "AGENT_BRIEF.md",
                                  "depverdict/guidance/AGENT_BRIEF.md",
                                  "--help"])
def test_the_surface_states_the_basis_the_anchor_and_where_measured(name):
    t = _flat(_surface(name))
    assert RELAX in t, f"{name}: does not say the bar may be relaxed"
    assert BASIS in t, f"{name}: does not give the archive comparison basis"
    assert ANCHOR in t, f"{name}: does not state what the bar is measured against"
    assert MEASURED.search(t), f"{name}: does not say where R-free is measured"


@pytest.mark.parametrize("name", sorted(WHERE_MEASURED))
def test_the_surface_says_where_r_free_decides(name):
    t = _flat(_surface(name))
    missing = [w for w in WHERE_MEASURED[name] if w not in t]
    assert not missing, f"{name} does not say {missing}"


@pytest.mark.parametrize("name", ["README.md", "GUIDE.md", "AGENT_BRIEF.md",
                                  "depverdict/guidance/AGENT_BRIEF.md",
                                  "--help"])
def test_no_surface_gives_a_spread_between_runs_as_the_reason(name):
    t = _flat(_surface(name))
    found = [p for p in SPREAD_AS_REASON if p in t]
    assert not found, f"{name} says {found}"


def _server():
    if importlib.util.find_spec("mcp") is None:
        pytest.skip("NOT RUN, not a pass: the mcp package is not installed, "
                    "so the server cannot be imported")
    from depverdict import server
    return server


def _doc(fn):
    return _flat(getattr(fn, "__doc__", None) or getattr(
        getattr(fn, "fn", None), "__doc__", "") or "")


def test_the_server_s_improve_states_the_same_basis():
    s = _server()
    t = _doc(s.improve)
    assert RELAX in t and BASIS in t and ANCHOR in t, t[-900:]
    assert "where either is not measured the comparison is not made" in t
    assert not [p for p in SPREAD_AS_REASON if p in t]


def test_the_server_s_end_to_end_states_where_measured_and_the_range():
    s = _server()
    t = _doc(s.end_to_end)
    assert "applied where both R-free values are measured" in t, t[:900]
    assert BASIS in t, t[:900]
    assert not [p for p in SPREAD_AS_REASON if p in t]


def test_the_basis_names_the_tolerance_the_code_applies():
    """The ceiling the documents explain is the archive comparison's
    tolerance in the code, so the basis and the figure cannot part."""
    from depverdict import endtoend
    from depverdict.refine import cycle
    assert cycle.r_free_max_rise_ceiling() == \
        endtoend.ARCHIVE_TOLERANCE["DCC_Rfree"]
    t = _flat(_surface("README.md"))
    assert f"`{cycle.r_free_max_rise_ceiling():.4f}`" in t
