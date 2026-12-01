#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does a correction's best case reach the archive's bar?

The question a depositor needs answered about a flagged angle is not
whether the restraint library also calls it an outlier. It is whether
moving it to the library's ideal would clear the flag the archive
raised. Those are different questions and they give different answers:
over the eleven angles one wwPDB report flagged on one model, the
library's own Z passes 5.0 on one, while all eleven were corrected and
the archive confirmed they cleared.

The quantity that answers the question is the report's own Z for an
angle sitting exactly on the library's ideal,

    (library_ideal - report_mean) / report_stdev

which is the best case an operation can reach, because an operation
lands near the ideal rather than on it and a re-refinement moves the
atom again.

Two cases are guarded, each of which would return a plausible answer
rather than an error.

A link angle and a missing angle. A peptide link angle is `CA-C-N` or
`C-N-CA`, and every one of those names also appears in the component's
own table, because the N belongs to the next residue. The names alone
cannot settle it. A lookup by names returns `not_in_table` with a
detail saying that whether the angle spans a link was not decided, so
that it is not read as the library having no opinion on an angle its
LINK records define. A caller that knows the angle spans a link says
so and gets `spans_a_link`.

A ceiling computed from a missing figure. With any of the three absent
the arithmetic would still run if a None were read as a zero, and would
return a number that looks like a ceiling. No ceiling is returned.

Usage: ./.venv/bin/python -m pytest tests/test_ceiling.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from library_guard import need_library                      # noqa: E402

import pytest

from depverdict.geometry.library import angle_reference, ceiling_against_report


# ---------------------------------------------------------------- lookup

def test_a_within_residue_angle_resolves_to_the_library_value():
    need_library()
    r = angle_reference("ARG", ["CB", "CA", "C"])
    assert r["found"] is True
    assert r["component"] == "ARG"
    # The value and esd are the library's, read rather than stated here:
    # they are asserted as a pair being present and numeric, and the
    # exact figures belong to the library and move with its version.
    assert isinstance(r["value"], float) and r["value"] > 0
    assert isinstance(r["esd"], float) and r["esd"] > 0


def test_the_outer_two_atoms_are_a_set_not_an_order():
    """A report may name an angle either way round; the library stores one."""
    need_library()
    a = angle_reference("ARG", ["CB", "CA", "C"])
    b = angle_reference("ARG", ["C", "CA", "CB"])
    assert a["found"] and b["found"]
    assert a["value"] == b["value"] and a["esd"] == b["esd"]


def test_the_middle_atom_is_the_vertex_and_is_not_interchangeable():
    """Permuting the vertex names a different angle, or none."""
    r = angle_reference("ARG", ["CA", "CB", "C"])
    assert r["found"] is False


def test_an_unknown_component_is_never_called_a_link_angle():
    """The invariant, not the wording.

    A code the library does not really define may still be answered for,
    with a table carrying other angles. Whatever reason comes back, it
    must not be `spans_a_link`: that would tell a reader the library
    defines this angle in its LINK records, which is a positive claim
    the atom names cannot support either way.
    """
    r = angle_reference("ZZQ", ["CB", "CA", "C"])
    assert r["found"] is False
    assert r["why"] != "spans_a_link"
    assert "NOT DECIDED" in r["detail"] or r["why"] == "no_component"


def test_three_atoms_are_required_and_the_reason_is_not_a_missing_component():
    r = angle_reference("ARG", ["CB", "CA"])
    assert r["found"] is False
    assert r["why"] == "not_three_atoms"


def test_a_link_angle_is_told_from_a_missing_one_only_by_the_caller():
    """The names alone cannot settle it, and the reason says which it is."""
    need_library()
    bare = angle_reference("PRO", ["CA", "C", "N"])
    assert bare["found"] is False
    # Not claimed as a link, because nothing here establishes that.
    assert bare["why"] == "not_in_table"
    assert "NOT DECIDED" in bare["detail"], (
        "the reason must say the question was not decided, or a reader "
        "takes it as the library having no opinion on a link angle")
    hinted = angle_reference("PRO", ["CA", "C", "N"], spans_a_link=True)
    assert hinted["why"] == "spans_a_link"


# --------------------------------------------------------------- ceiling

def test_the_ceiling_is_the_report_z_at_the_library_ideal():
    # Landing a full sigma above the report's mean is Z +1 by its own
    # reference, whatever the library's own spread says.
    assert ceiling_against_report(111.0, 110.0, 1.0) == pytest.approx(1.0)
    assert ceiling_against_report(108.0, 110.0, 2.0) == pytest.approx(-1.0)


@pytest.mark.parametrize("value,mean,sd", [
    (None, 110.0, 1.0),
    (111.0, None, 1.0),
    (111.0, 110.0, None),
    (111.0, 110.0, 0),
])
def test_a_missing_figure_gives_no_ceiling_rather_than_a_number(
        value, mean, sd):
    """None is not zero, and a zero sigma is not a sigma."""
    assert ceiling_against_report(value, mean, sd) is None


# ------------------------------------------------------ on a flag row

def _row(**over):
    base = {"atoms": ["CB", "CA", "C"], "observed": 100.0, "z": -5.14,
            "report_mean": 109.46, "report_stdev": 1.84, "resname": "ARG",
            "chain": "A", "resnum": 32.0, "icode": "", "altcode": ""}
    base.update(over)
    return base


def test_a_flag_row_carries_both_references_and_the_ceiling():
    need_library()
    from depverdict.orchestrate.state import _flag_row
    r = _flag_row("A/32", _row(), "angle")
    assert r["library"]["found"] is True
    assert r["ceiling_against_report"] is not None
    assert r["spans_a_peptide_bond"] is False
    # The report's own figures are untouched by the lookup.
    assert r["report_mean"] == 109.46 and r["report_stdev"] == 1.84


def test_a_link_row_is_marked_and_gets_no_ceiling():
    need_library()
    from depverdict.orchestrate.state import _flag_row
    r = _flag_row("A/42", _row(atoms=["CA", "C", "N"], resname="PRO"),
                  "angle")
    assert r["spans_a_peptide_bond"] is True
    assert r["ceiling_against_report"] is None
    assert r["library"]["why"] == "spans_a_link"


def test_a_bond_row_is_not_given_an_angle_ceiling():
    """The ceiling is an angle quantity and a bond's reference differs."""
    from depverdict.orchestrate.state import _flag_row
    r = _flag_row("A/32", _row(), "bond")
    assert r["ceiling_against_report"] is None
    assert r["library"]["why"] == "not_an_angle"


def test_a_row_whose_component_is_unknown_gets_no_ceiling_and_a_reason():
    from depverdict.orchestrate.state import _flag_row
    r = _flag_row("A/32", _row(resname="ZZQ"), "angle")
    assert r["ceiling_against_report"] is None
    assert r["library"]["found"] is False
    assert r["library"]["why"] != "spans_a_link"
    assert r["library"].get("detail")


# ----------------------------------------------------------- the branch

def test_the_bar_is_declared_and_says_what_would_refute_it():
    from depverdict.orchestrate.policy import decide
    bars = {t["name"]: t for t in decide({}).get("thresholds", [])}
    assert "CEILING_CLEARS_Z" in bars
    b = bars["CEILING_CLEARS_Z"]
    assert b["value"] == 4.0
    # CHOSEN, not MEASURED: the data in hand admits any bar from 2.5 to
    # 5.0, and a bar presented as measured would overstate what is known.
    assert b["source"] == "CHOSEN"
    text = " ".join(str(v) for v in b.values())
    assert "REFUTE" in text.upper(), (
        "a chosen bar must say what would show it wrong, or it cannot be "
        "tested later")
