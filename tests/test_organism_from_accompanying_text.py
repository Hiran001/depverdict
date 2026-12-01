# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The organism requirement searches the supplied files before asking a person.

The source organism is required and is recorded in the coordinate file. A
sequence file supplied with it commonly names the organism in its header,
so the finding quotes each candidate with the header it came from and the
depositor has a name to compare against.

The severity does not change. The requirement is unmet whatever the
accompanying text says, because a FASTA header is what was typed when the
file was made and is not an identification of the construct that was
crystallised. The arms below assert that the severity is REQUIRED in every
case where the coordinate file lacks the item.

On text with no header, the finding says that the text was searched and
names no organism, which is a different statement from saying nothing
about the text.
"""
import pathlib

from depverdict.checks import metadata

HERE = pathlib.Path(__file__).resolve().parent

ONE = (">example_1 hypothetical protein "
       "[Nullibacter exemplaris strain 1]\nMSDNKIEQLAKEGFTVRPAYQDLSG\n")
TWO = (ONE + ">example_2 hypothetical protein "
       "[Nullibacter exemplaris strain 2]\nATGLKEVRDSFNQIPAH\n")
SAME_TWICE = (ONE + ">OTHER.1 another construct "
              "[Nullibacter exemplaris strain 1]\nMSDNK\n")


# -------------------------------------------------- the extraction itself

def test_one_header_yields_one_candidate_with_its_source():
    got = metadata.organism_candidates(ONE)
    assert len(got) == 1, got
    name, header = got[0]
    assert name == "Nullibacter exemplaris strain 1"
    assert header.startswith(">example_1")
    assert "[Nullibacter exemplaris strain 1]" in header


def test_two_different_organisms_are_both_returned():
    got = metadata.organism_candidates(TWO)
    assert [n for n, _ in got] == ["Nullibacter exemplaris strain 1",
                                   "Nullibacter exemplaris strain 2"], got


def test_the_same_organism_twice_is_one_candidate():
    """De-duplicated on the organism, so two constructs from one source do
    not read as a disagreement."""
    got = metadata.organism_candidates(SAME_TWICE)
    assert len(got) == 1, got


def test_prose_mentioning_an_organism_is_not_matched():
    """The pattern is narrow by design: a FASTA header with the organism
    in square brackets, not an attempt to read an organism out of a
    sentence. A looser rule would guess, and a guess written into a
    deposition is worse than a gap."""
    for text in ("The protein was expressed from Nullibacter exemplaris.",
                 "Source: [Nullibacter exemplaris strain 1] per the notes.",
                 ">a header with no brackets at all\nMKLT\n",
                 ">a header with [] empty brackets\nMKLT\n"):
        assert metadata.organism_candidates(text) == [], text


def test_empty_and_absent_text_yield_nothing():
    assert metadata.organism_candidates("") == []
    assert metadata.organism_candidates(None) == []


# ------------------------------------------- the finding it travels in

class _Cif:
    """A coordinate file stating nothing, so every requirement is unmet."""

    def __init__(self, values=None):
        self._v = values or {}

    def column(self, cat, key):
        return self._v.get(f"{cat}.{key}", [])


class _Ctx:
    def __init__(self, notes_text="", values=None):
        self.cif = _Cif(values)
        self.notes_text = notes_text
        self.model_path = "controlled.cif"
        self.cif_path = "controlled.cif"


def _organism_finding(ctx):
    out = [f for f in metadata.required_fields(ctx)
           if "organism" in f.summary]
    assert len(out) == 1, out
    return out[0]


def test_the_candidate_is_reported_and_the_severity_does_not_move():
    f = _organism_finding(_Ctx(ONE))
    assert f.severity == metadata.REQUIRED, f.severity
    assert "Nullibacter exemplaris strain 1" in f.evidence
    assert ">example_1" in f.evidence
    assert "not an identification" in f.fix


def test_two_organisms_are_reported_as_not_settling_it():
    f = _organism_finding(_Ctx(TWO))
    assert f.severity == metadata.REQUIRED
    assert "2 different organisms" in f.evidence
    assert "does not settle" in f.fix


def test_text_with_no_header_says_it_was_searched():
    """Distinct from saying nothing: the finding lets a reader tell a
    search that found nothing from a search that did not run."""
    f = _organism_finding(_Ctx("A methods draft with no sequence header."))
    assert f.severity == metadata.REQUIRED
    assert "was searched and" in f.evidence
    assert "names no organism" in f.evidence


def test_with_no_text_no_claim_is_made_about_it():
    f = _organism_finding(_Ctx(""))
    assert f.severity == metadata.REQUIRED
    assert "searched" not in f.evidence
    assert "accompanying text" not in f.evidence


def test_an_organism_in_the_coordinate_file_raises_nothing():
    """The negative control. A check that always reported the organism
    missing would pass every arm above, and this arm would fail it."""
    ctx = _Ctx(ONE, values={
        "_entity_src_gen.pdbx_gene_src_scientific_name":
            ["Nullibacter exemplaris"]})
    out = [f for f in metadata.required_fields(ctx)
           if "organism" in f.summary]
    assert out == [], out
