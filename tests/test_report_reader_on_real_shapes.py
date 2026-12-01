# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two shapes of a wwPDB standalone validation report that the reader handles.

**A residue carrying an alternate conformation indicator.** A report writes
`1:A:217[A]:ARG:HH11`. The row pattern accepts a bracketed altloc as well as
an insertion-code letter, so a contact involving an alternate conformer is
matched and its section does not read SHORT.

**A declaration wrapped across a line break.** Text extraction can break
`Sometimes sidechains can be flipped ... All (5) such` / `sidechains are
listed below:` across two lines. The declaration is recognised across the
break, so the row scan of the preceding section stops there. Otherwise rows
of the flip table would be read into the rotamer list, which would then read
LONG.

The join is narrow in both directions, and each has its own arm here. A join
that fired where the next line is a declaration of its own would count that
declaration twice, once from the watermark fragment above it and once from
itself. A declaration spanning three lines is not matched.
"""
import re

import pytest

from depverdict.diagnose import valreport_pdf as vp


# ------------------------------------------- alternate conformation rows

ALTLOC_ROW = ("  1:A:217[A]:ARG:HH11      1:A:217[A]:ARG:HG2  "
              "         1.80             0.47")
PLAIN_ROW = ("  1:A:144:GLU:HA          1:A:144:GLU:OE1      "
             "      2.00             0.60")
ICODE_ROW = ("  1:A:52A:SER:OG           1:B:91:GLU:OE2       "
             "     2.41             0.42")


def test_a_contact_at_an_alternate_conformer_matches():
    m = re.search(vp.CONTACT_ROW, ALTLOC_ROW)
    assert m, "a row naming 217[A] did not match"
    assert m.group(3) == "217[A]", m.groups()


def test_a_plain_contact_still_matches():
    """A row with a plain residue number matches beside the bracketed form,
    and its residue group is the number alone."""
    m = re.search(vp.CONTACT_ROW, PLAIN_ROW)
    assert m and m.group(3) == "144", m.groups() if m else None


def test_an_insertion_code_still_matches():
    m = re.search(vp.CONTACT_ROW, ICODE_ROW)
    assert m and m.group(3) == "52A", m.groups() if m else None


def test_the_pattern_has_not_become_permissive():
    """The residue group refuses what is not a residue: a letter inside the
    number, an altloc of two characters, and a line that is not a row."""
    for bad in ("  1:A:2x17:ARG:HH11       1:A:3:ARG:HG2    1.80   0.47",
                "  1:A:217[AB]:ARG:HH11    1:A:3:ARG:HG2    1.80   0.47",
                "  not a row at all"):
        assert not re.search(vp.CONTACT_ROW, bad), bad


# ------------------------------------------------- wrapped declarations

WRAPPED = ["Sometimes sidechains can be flipped to improve bonding. All (5) such",
           "sidechains are listed below:",
           " Mol     Chain    Res     Type"]
PLAIN_DECL = ["All (9) Ramachandran outliers are listed below:",
              " Mol     Chain    Res     Type"]
FRAGMENT_THEN_DECL = ["   cr",
                      "All (21) bond angle outliers are listed below:"]


def test_a_wrapped_declaration_is_seen():
    assert vp.declares(WRAPPED, 0), "the wrapped declaration was missed"


def test_a_plain_declaration_is_seen():
    assert vp.declares(PLAIN_DECL, 0)


def test_a_fragment_above_a_declaration_is_not_a_declaration():
    """The over-count arm. A watermark fragment joined with the declaration
    below it would match, and the declaration would be counted twice. The
    join does not fire where the next line declares on its own."""
    assert not vp.declares(FRAGMENT_THEN_DECL, 0), (
        "the fragment above a declaration was counted as one")
    assert vp.declares(FRAGMENT_THEN_DECL, 1), (
        "the real declaration below it was missed")


def test_a_declaration_spanning_three_lines_is_not_claimed():
    """The join reaches one line, as the docstring of `declares` states, so
    a declaration spanning three lines is not matched."""
    three = ["All (5) such", "sidechains are", "listed below:"]
    assert not vp.declares(three, 0)


def test_the_last_line_does_not_run_off_the_end():
    assert not vp.declares(["All (5) such"], 0)
    assert not vp.declares([], 0)


# ------------------------------------ a list above a wrapped declaration

def test_a_section_scan_stops_at_a_wrapped_declaration():
    """The rotamer list does not absorb the flip table below it."""
    lines = (["All (2) residues with a non-rotameric sidechain are listed below:",
              " Mol     Chain    Res     Type",
              "  1       A       29      VAL",
              "  1       B       29      VAL"]
             + WRAPPED
             + ["  1       A       66      ASN",
                "  1       A       98      ASN"])
    decl, row, fields = vp.DECLARED["rotamer"]
    hit = vp._find_declaration(lines, decl)
    assert hit, "the rotamer declaration was not found"
    rows, extra, dupes = vp._rows_after(lines, hit[0], row, fields, 2)
    assert len(rows) == 2, rows
    assert extra == 0, (
        f"{extra} row(s) past the declared count: the scan ran into the "
        f"table below")
    assert dupes == 0, dupes
