# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the warhead scan.

A negative result from this check is meaningful only if the patterns fire.
The warhead classes of beta-lactamase inhibitors (beta-lactam,
diazabicyclooctane and boronate) therefore each have a positive control
built from a real inhibitor, and the negative controls are ligands that
carry no warhead.

The patterns are applied to a molecule built from a restraint dictionary's
connectivity, so the controls build dictionaries rather than SMILES where
the point is to exercise that path.
"""
import pytest

from depverdict.ligand import warhead

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem                                    # noqa: E402


def _matches(smiles: str) -> set:
    """Which warhead names match a molecule built from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"the test's own SMILES does not parse: {smiles}"
    found = set()
    for name, smarts, _nuc, _why in warhead.WARHEADS:
        q = Chem.MolFromSmarts(smarts)
        assert q is not None, f"the SMARTS for {name} does not compile"
        if mol.GetSubstructMatches(q):
            found.add(name)
    return found


# ------------------------------------------------- positive controls

def test_every_smarts_compiles():
    for name, smarts, _n, _w in warhead.WARHEADS:
        assert Chem.MolFromSmarts(smarts) is not None, name


def test_a_penicillin_is_found_as_a_beta_lactam():
    # benzylpenicillin
    s = "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"
    assert "beta_lactam" in _matches(s)


def test_a_carbapenem_is_found_as_a_beta_lactam():
    # meropenem core
    s = "C[C@@H]1[C@@H]2[C@H](C)C(=O)N2[C@H](C(=O)O)C1"
    assert "beta_lactam" in _matches(s)


def test_avibactam_is_found_as_a_diazabicyclooctane():
    s = "O=C1N2CCC[C@@H]2CN1OS(=O)(=O)O"
    found = _matches(s)
    assert "diazabicyclooctane" in found, found


def test_a_boronic_acid_inhibitor_is_found():
    # vaborbactam-like cyclic boronate
    s = "OB1OCCC1"
    assert "boronic_acid_or_ester" in _matches("OB(O)c1ccccc1")
    assert "boronic_acid_or_ester" in _matches(s)


def test_a_sulfonyl_fluoride_is_found():
    assert "sulfonyl_fluoride" in _matches("O=S(=O)(F)c1ccccc1")


def test_an_aldehyde_is_found_and_a_ketone_is_not():
    assert "aldehyde" in _matches("O=Cc1ccccc1")
    assert "aldehyde" not in _matches("CC(=O)c1ccccc1")


def test_a_nitrile_and_a_chloroacetamide_are_found():
    assert "nitrile" in _matches("N#Cc1ccccc1")
    assert "chloroacetamide" in _matches("ClCNC(=O)c1ccccc1")


def test_a_michael_acceptor_is_found():
    assert "michael_acceptor_vinyl_carbonyl" in _matches("C=CC(=O)OC")
    assert "michael_acceptor_vinyl_sulfone" in _matches("C=CS(=O)(=O)c1ccccc1")


# ------------------------------------------------- negative controls

def test_an_ordinary_amide_is_not_a_warhead():
    """The pattern set does not fire on every carbonyl.

    A scan that flagged every amide would flag most ligands and carry no
    information.
    """
    found = _matches("CC(=O)Nc1ccccc1")
    assert not found, found


def test_an_aryl_sulfonamide_is_not_a_sulfonyl_fluoride():
    """A sulfonamide and a sulfonyl fluoride differ in one atom, and only
    the fluoride is a warhead."""
    found = _matches("O=S(=O)(Nc1ccccc1)c1ccccc1")
    assert "sulfonyl_fluoride" not in found, found


def test_a_phenol_is_not_an_activated_ester():
    found = _matches("Oc1ccccc1")
    assert not found, found


def test_a_fused_beta_lactam_is_found_which_a_ring_COUNT_pattern_misses():
    """Control against a ring-count pattern.

    `[C;R1]` means "in exactly one ring". A penicillin's beta-lactam is
    fused to a thiazolidine, so its atoms are in two, and a pattern
    written with `[C;R1]` misses every penicillin, cephalosporin and
    carbapenem while matching a bare monocyclic lactam. The module's
    pattern tests ring size instead. The fixture is asserted to be fused,
    so that the ring-count pattern does miss it.
    """
    from rdkit import Chem as _C
    pen = _C.MolFromSmiles(
        "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O")
    old_pattern = _C.MolFromSmarts("C1(=O)N[C;R1][C;R1]1")
    assert not pen.GetSubstructMatches(old_pattern), (
        "the fixture is not fused, so this control guards nothing")
    assert "beta_lactam" in _matches(
        "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O")


def test_a_five_membered_lactam_is_not_a_beta_lactam():
    """Ring size has to be four: a five-membered lactam does not match."""
    assert "beta_lactam" not in _matches("O=C1CCCN1")


def test_a_cyclic_urea_is_not_a_beta_lactam():
    """A five-membered urea has a carbonyl flanked by two nitrogens.

    It is not strained and does not acylate, and the beta-lactam pattern
    requires a four-membered ring.
    """
    found = _matches("O=C1NCCN1")
    assert "beta_lactam" not in found, found


# ------------------------------- the dictionary path, and the real ligand

def test_the_dictionary_path_builds_a_molecule_and_scans_it(tmp_path):
    """A minimal dictionary carrying a beta-lactam must come back positive."""
    d = tmp_path / "lac.cif"
    d.write_text("""data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
LAC LAC
data_comp_LAC
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
LAC C1 C 0
LAC O1 O 0
LAC N1 N 0
LAC C2 C 0
LAC C3 C 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
LAC C1 O1 DOUBLE n
LAC C1 N1 SINGLE n
LAC N1 C2 SINGLE n
LAC C2 C3 SINGLE n
LAC C3 C1 SINGLE n
""")
    r = warhead.scan(str(d))
    assert r["component"] == "LAC"
    assert r["heavy_atoms"] == 5
    assert r["patterns_applied"] == len(warhead.WARHEADS)
    assert r["n_warheads"] >= 1, r
    assert any(h["warhead"] == "beta_lactam" for h in r["warheads"]), r


def test_a_dictionary_with_no_bonds_is_NOT_ASSESSED(tmp_path):
    """On an empty input the scan raises and does not report "no warhead"."""
    d = tmp_path / "empty.cif"
    d.write_text("""data_comp_list
loop_
_chem_comp.id
EMP
data_comp_EMP
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
EMP C1 C
""")
    with pytest.raises(warhead.WarheadScanUnavailable):
        warhead.scan(str(d))


def test_the_negative_verdict_states_what_it_does_not_establish(tmp_path):
    d = tmp_path / "ph.cif"
    d.write_text("""data_comp_list
loop_
_chem_comp.id
PHE
data_comp_PHE
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
PHE C1 C
PHE C2 C
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
PHE C1 C2 SINGLE n
""")
    r = warhead.scan(str(d))
    assert r["verdict"] == "no_pattern_in_this_set_matched"
    assert "NOT a finding that the ligand is non-covalent" in \
        r["what_a_negative_means"]
    assert len(r["patterns"]) == len(warhead.WARHEADS)
