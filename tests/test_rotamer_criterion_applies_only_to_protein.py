"""On a model with no protein side chain the rotamer criterion is not
applicable (zero, flagged), not unmeasured; a protein model is measured."""
from depverdict.refine import cycle


def test_an_rna_only_model_is_not_applicable(tmp_path):
    m = tmp_path / "rna.pdb"
    m.write_text(
        "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1\n"
        "ATOM      1  P     G A   1       0.000   0.000   0.000  1.00 20.00           P\n"
        "ATOM      2  P     C A   2       5.000   0.000   0.000  1.00 20.00           P\n"
        "END\n")
    r = cycle.rotamer_outliers(str(m))
    assert r["applicable"] is False and r["n"] == 0, r


def test_a_protein_side_chain_is_detected(tmp_path):
    m = tmp_path / "p.pdb"
    m.write_text(
        "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1\n"
        "ATOM      1  CA  LEU A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "END\n")
    assert cycle._has_protein_side_chain(str(m)) is True
