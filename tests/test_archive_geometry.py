#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the archive-geometry check.

The check runs the instrument the wwPDB declares using and splits its
output into outliers and a near-bar band. The arms cover three properties:

  - **no outlier is dropped.** The report writes one atom per line and
    the numbers on the last, so a row is assembled across lines and a
    parser that loses one loses an outlier. `rows_unparsed` is asserted,
    and a planted malformed row raises the count.
  - **a run that did not happen is not reported clean.** A missing
    Phenix and a model Phenix refuses are both `not_assessed`, which is
    not a pass, and neither produces `clean`.
  - **the conformation-dependent classification is right.** A wrong one
    would send a caller to correct a target no dictionary can reach, or
    keep them from one that a dictionary can.

The parser arms run on captured program output rather than on invented
text, so the format being parsed is the format the program emits.

Run: ./.venv/bin/python -I -m pytest tests/test_archive_geometry.py -q
"""
from __future__ import annotations

import pytest

from depverdict.diagnose import archive_geometry as A

# Captured verbatim from `molprobity.molprobity ... cdl=True`. Two bonds
# and three angles, spanning above-bar and near-bar, with one angle whose
# atoms are all backbone or CB and two that include a side-chain atom.
REAL = """
                        ----------Bond lengths----------

  atoms                 ideal   model   delta   sigma   slack  residual   deviation
   B 176  THR  CA
   B 176  THR  CB          1.53     1.63    -0.10  1.63e-02  4.13e+01   6.4*sigma
   B 302  THR  CA
   B 302  THR  CB          1.52     1.59    -0.06  1.40e-02  1.94e+01   4.4*sigma

  Min. delta:    0.000 (Z=  0.000)
  Max. delta:    0.105 (Z=  6.424)
  Mean delta:    0.012 (Z=  0.719)

                        ----------Bond angles----------

  atoms                   ideal    model    delta   sigma  residual   deviation
   B 334  LEU  N
   B 334  LEU  CA
   B 334  LEU  CB        111.00   100.76    10.24  1.81e+00  3.20e+01   5.7*sigma
   A 305  THR  CA
   A 305  THR  CB
   A 305  THR  OG1       109.60    98.33    11.27  1.50e+00  5.65e+01   7.5*sigma
   B  14  ARG  CA
   B  14  ARG  CB
   B  14  ARG  CG        114.10   104.51     9.59  2.00e+00  2.30e+01   4.8*sigma

  Min. delta:    0.000 (Z=  0.000)
  Max. delta:   11.270 (Z=  7.513)
  Mean delta:    0.888 (Z=  0.485)
"""

CLEAN = """
                        ----------Bond lengths----------
  All restrained atoms within 4.0 sigma of ideal values.
  Min. delta:    0.000 (Z=  0.000)
                        ----------Bond angles----------
  All restrained atoms within 4.0 sigma of ideal values.
  Min. delta:    0.000 (Z=  0.000)
"""


# ------------------------------------------------------------------ parsing

def test_every_row_of_real_output_parses():
    rows, unparsed = A._parse(REAL)
    assert unparsed == 0, f"{unparsed} row(s) of real output did not parse"
    assert len(rows) == 5, [r["atoms"] for r in rows]


def test_the_sigma_and_ideal_are_read_from_the_row():
    rows, _ = A._parse(REAL)
    by = {(r["chain"], r["resnum"], tuple(r["atoms"])): r for r in rows}
    thr = by[("A", 305, ("CA", "CB", "OG1"))]
    assert thr["sigmas"] == pytest.approx(7.5)
    assert thr["ideal"] == pytest.approx(109.60)
    assert thr["kind"] == "angle"
    bond = by[("B", 176, ("CA", "CB"))]
    assert bond["sigmas"] == pytest.approx(6.4)
    assert bond["kind"] == "bond"


def test_a_clean_report_yields_no_rows_and_no_unparsed():
    rows, unparsed = A._parse(CLEAN)
    assert rows == []
    assert unparsed == 0


def test_an_atom_count_is_not_assumed():
    """A bond has two atoms and an angle three, read from the row rather
    than from the section heading."""
    rows, _ = A._parse(REAL)
    for r in rows:
        assert len(r["atoms"]) == (2 if r["kind"] == "bond" else 3), r


# ------------------------------------------------- the near-bar separation

def test_the_bar_and_the_near_bar_band_are_separated():
    rows, _ = A._parse(REAL)
    above = [r for r in rows if r["sigmas"] >= A.ARCHIVE_BAR]
    near = [r for r in rows if A.NEAR_BAR <= r["sigmas"] < A.ARCHIVE_BAR]
    assert {r["sigmas"] for r in above} == {6.4, 5.7, 7.5}
    assert {r["sigmas"] for r in near} == {4.4, 4.8}


def test_the_bar_is_the_archives_not_this_packages():
    """5.0 is the threshold the wwPDB flags standard geometry at. A bar of
    this package's own choosing would make the check's verdict
    incomparable with the report it is meant to anticipate."""
    assert A.ARCHIVE_BAR == 5.0
    assert A.NEAR_BAR < A.ARCHIVE_BAR


# ------------------------------------------- conformation dependence

def test_backbone_only_restraints_are_conformation_dependent():
    assert A.conformation_dependent(["N", "CA", "CB"]) is True
    assert A.conformation_dependent(["C", "CA", "CB"]) is True
    assert A.conformation_dependent(["N", "CA", "C"]) is True
    assert A.conformation_dependent(["CA", "CB"]) is True


def test_a_side_chain_atom_takes_it_out_of_scope():
    assert A.conformation_dependent(["CA", "CB", "OG1"]) is False
    assert A.conformation_dependent(["CA", "CB", "CG"]) is False
    assert A.conformation_dependent(["CB", "CG", "CD"]) is False


def test_the_classification_is_carried_on_every_parsed_row():
    rows, _ = A._parse(REAL)
    by = {(r["chain"], r["resnum"]): r for r in rows}
    assert by[("B", 334)]["conformation_dependent"] is True    # N-CA-CB
    assert by[("A", 305)]["conformation_dependent"] is False   # CA-CB-OG1
    assert by[("B", 14)]["conformation_dependent"] is False    # CA-CB-CG


# ------------------------------------------------------- not a pass arms

def test_no_phenix_is_not_assessed_and_never_clean(monkeypatch):
    monkeypatch.setattr(A.phenix, "describe",
                        lambda: {"usable": False, "why": "none located"})
    r = A.assess("/nonexistent/model.cif")
    assert r["state"] == "not_assessed"
    assert r["state"] != "clean"
    assert "none located" in str(r["why"])


def test_a_model_phenix_refuses_is_not_assessed_with_the_reason(monkeypatch):
    """Phenix refuses a model carrying components it has no restraints
    for, rather than guessing. The refusal is reported as `not_assessed`,
    with the reason, and not as a clean result."""
    class Proc:
        returncode = 1
        stdout = ("Sorry: Fatal problems interpreting model file:\n"
                  "  Number of atoms with unknown nonbonded energy type "
                  "symbols: 52\n")
        stderr = ""
    monkeypatch.setattr(A.phenix, "describe", lambda: {"usable": True})
    monkeypatch.setattr(A.phenix, "run",
                        lambda *a, **k: (Proc(), "subshell"))
    r = A.assess("/some/model.cif")
    assert r["state"] == "not_assessed"
    assert "restraint_dictionary" in r["why"]


def test_phenix_unenterable_is_not_assessed(monkeypatch):
    monkeypatch.setattr(A.phenix, "describe", lambda: {"usable": True})
    monkeypatch.setattr(A.phenix, "run", lambda *a, **k: None)
    r = A.assess("/some/model.cif")
    assert r["state"] == "not_assessed"


# ----------------------------------------------------------- the decision

def _assessed(monkeypatch, text, with_dict=True):
    class Proc:
        returncode = 0
        stdout = text
        stderr = ""
    monkeypatch.setattr(A.phenix, "describe", lambda: {"usable": True})
    monkeypatch.setattr(A.phenix, "run",
                        lambda *a, **k: (Proc(), "direct"))
    return A.assess("/m.cif", "/d.cif" if with_dict else "")


def test_a_clean_model_is_told_to_do_nothing(monkeypatch):
    r = _assessed(monkeypatch, CLEAN)
    assert r["state"] == "clean"
    assert r["above_bar"] == []
    assert r["near_bar_rows"] == []
    assert "nothing" in r["decision"]["do"]


def test_outliers_send_the_caller_to_phenix_with_cdl(monkeypatch):
    r = _assessed(monkeypatch, REAL)
    assert r["state"] == "outliers"
    assert "cdl=True" in r["decision"]["do"]


def test_a_near_bar_only_model_is_told_to_recheck_after_refining(monkeypatch):
    near_only = REAL.replace("6.4*sigma", "4.6*sigma") \
                    .replace("5.7*sigma", "4.5*sigma") \
                    .replace("7.5*sigma", "4.9*sigma")
    r = _assessed(monkeypatch, near_only)
    assert r["above_bar"] == []
    assert len(r["near_bar_rows"]) == 5
    assert "re-run this check" in r["decision"]["do"]


def test_the_decision_states_its_asymmetry(monkeypatch):
    """The decision states which of its two possible errors costs more."""
    r = _assessed(monkeypatch, REAL)
    assert "deposition" in str(r["decision"].get("worse_error", ""))


def test_no_dictionary_is_recorded_as_a_limit(monkeypatch):
    r = _assessed(monkeypatch, CLEAN, with_dict=False)
    assert "limit" in r["decision"]
    assert "restraint dictionary" in r["decision"]["limit"]
    r2 = _assessed(monkeypatch, CLEAN, with_dict=True)
    assert "limit" not in r2["decision"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))


# ------------------------------------------ an unparsed row is not clean

MALFORMED = """
                        ----------Bond angles----------

  atoms                   ideal    model    delta   sigma  residual   deviation
   B 334  LEU  N
   B 334  LEU  CA
   B 334  LEU  CB        111.00   100.76    10.24  1.81e+00  3.20e+01   5.7*sigma
   A 305  THR  CA
   A 305  THR  CB
   A 305  THR  OG1       NOTANUMBER  98.33  11.27  1.50e+00  5.65e+01   7.5*sigma

  Min. delta:    0.000 (Z=  0.000)
"""


def test_a_row_that_does_not_parse_is_counted(monkeypatch):
    rows, unparsed = A._parse(MALFORMED)
    assert unparsed >= 1, "a malformed row must be counted, not dropped"


def test_an_unparsed_row_forbids_a_clean_verdict(monkeypatch, ):
    """A row that could not be parsed forbids `clean`: the count of
    unparsed rows restrains the verdict as well as being reported."""
    # The planted row is placed inside an open section. CLEAN closes on a
    # `Min. delta` line, which ends the section, and a row appended after
    # that line is not read as a row at all (rows_unparsed 0, state
    # 'clean'). The section heading is therefore repeated before the
    # planted row, which gives rows_unparsed 1.
    clean_but_lossy = (
        CLEAN
        + "                        ----------Bond angles----------\n"
        + "   X 1  ALA  CB        BAD  BAD  BAD  1.0e+00  1.0e+00"
          "   9.9*sigma\n")

    class Proc:
        returncode = 0
        stdout = clean_but_lossy
        stderr = ""
    monkeypatch.setattr(A.phenix, "describe", lambda: {"usable": True})
    monkeypatch.setattr(A.phenix, "run", lambda *a, **k: (Proc(), "direct"))
    r = A.assess("/m.cif", "/d.cif")
    # Asserted unconditionally, so that a fixture that stops producing an
    # unparsed row fails this arm.
    assert r["rows_unparsed"] >= 1, r
    assert r["state"] == "not_assessed", r
    assert "could not be parsed" in r["why"]
    assert r["state"] != "clean"


def test_a_fully_parsed_clean_report_is_still_clean(monkeypatch):
    """The negative half: the refusal does not fire on fully parsed output."""
    class Proc:
        returncode = 0
        stdout = CLEAN
        stderr = ""
    monkeypatch.setattr(A.phenix, "describe", lambda: {"usable": True})
    monkeypatch.setattr(A.phenix, "run", lambda *a, **k: (Proc(), "direct"))
    r = A.assess("/m.cif", "/d.cif")
    assert r["rows_unparsed"] == 0
    assert r["state"] == "clean"
