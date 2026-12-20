# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the second AceDRG run from the CCD entry's coordinates.

AceDRG searches for a starting conformer and, for some components, finds
none and writes nothing. `restraints.generate` then runs it once more from
the coordinates the CCD entry carries. These arms require that the second
run happens for that failure and for no other, that it needs coordinates to
start from, that its outcome is judged as any run's is, and that a component
whose first run succeeds is generated as before. AceDRG and the CCD are
stand-ins, so these run anywhere.
"""
import pathlib
import types

import pytest

from depverdict.ligand import restraints

ATOMS = [("C1", "C", "0.0", "0.0", "0.0"), ("O1", "O", "1.4", "0.0", "0.0"),
         ("H1", "H", "?", "?", "?")]


def _entry(atoms):
    rows = "\n".join(f"ZQX {n} {e} {x} {y} {z}" for n, e, x, y, z in atoms)
    return ("data_ZQX\nloop_\n_chem_comp_atom.comp_id\n"
            "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
            "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
            "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
            "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n" + rows + "\n")


DICTIONARY = ("data_comp_ZQX\nloop_\n_chem_comp_atom.comp_id\n"
              "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
              "ZQX C1 C\nZQX O1 O\nloop_\n_chem_comp_bond.comp_id\n"
              "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
              "ZQX C1 O1\n")


@pytest.fixture
def acedrg(monkeypatch, tmp_path):
    """A stand-in AceDRG. `plan` lists, per call, (exit code, text printed,
    whether a dictionary is written); `calls` records each argument list."""
    state = types.SimpleNamespace(plan=[], calls=[], atoms=ATOMS)

    class Component:
        heavy_atom_names = {"C1", "O1"}

    class Dictionary:
        path = "stand-in"

        def get(self, code):
            return Component()

        def block_text(self, code):
            return _entry(state.atoms)

    def run(args, timeout=None, cwd=None, extra_env=None, **_k):
        state.calls.append(list(args))
        rc, text, writes = state.plan[len(state.calls) - 1]
        stem = pathlib.Path(args[args.index("-o") + 1])
        tmp = stem.parent / f"{stem.name}_TMP"
        tmp.mkdir(exist_ok=True)
        (tmp / f"{stem.name}_mol_0_cod.log").write_text(
            f"call {len(state.calls)}\n")
        if writes:
            stem.with_suffix(".cif").write_text(DICTIONARY)
        return types.SimpleNamespace(returncode=rc, stdout=text,
                                     stderr=""), "stand-in"
    monkeypatch.setattr(restraints, "find_acedrg", lambda: "acedrg")
    monkeypatch.setattr(restraints, "shared", Dictionary)
    monkeypatch.setattr(restraints._ccp4, "run", run)
    monkeypatch.setattr(restraints._ccp4, "root", lambda: "stand-in")
    return state


NONE_FOUND = (1, restraints.NO_STARTING_CONFORMER + "\n", False)
WRITTEN = (0, "done\n", True)


def test_no_conformer_is_retried_from_the_ccd_coordinates(acedrg, tmp_path):
    acedrg.plan = [NONE_FOUND, WRITTEN]
    r = restraints.generate(str(tmp_path / "o"), code="ZQX")
    assert len(acedrg.calls) == 2
    assert "-p" not in acedrg.calls[0]
    assert acedrg.calls[1] == acedrg.calls[0] + ["-p"]
    assert r["starting_conformer"] == "the CCD entry's coordinates"
    assert restraints.NO_STARTING_CONFORMER in pathlib.Path(
        r["first_attempt_log"]).read_text()
    assert r["atom_names_match_ccd"] is True
    # The defect classifier reads the second run's internal log only.
    logs = list((tmp_path / "o").glob("*_TMP/*_cod.log"))
    assert [p.read_text() for p in logs] == ["call 2\n"]


def test_a_first_run_that_succeeds_is_not_repeated(acedrg, tmp_path):
    acedrg.plan = [WRITTEN]
    r = restraints.generate(str(tmp_path / "o"), code="ZQX")
    assert len(acedrg.calls) == 1 and "-p" not in acedrg.calls[0]
    assert r["starting_conformer"] == "acedrg's own search"
    assert r["first_attempt_log"] is None


def test_another_failure_is_not_retried(acedrg, tmp_path):
    acedrg.plan = [(1, "valence of an atom exceeds its limit\n", False)]
    with pytest.raises(restraints.AceDRGFailed) as e:
        restraints.generate(str(tmp_path / "o"), code="ZQX")
    assert len(acedrg.calls) == 1
    assert "second run" not in str(e.value)


def test_an_entry_without_coordinates_is_not_retried(acedrg, tmp_path):
    acedrg.atoms = [ATOMS[0], ("O1", "O", "?", "?", "?")]
    acedrg.plan = [NONE_FOUND]
    with pytest.raises(restraints.AceDRGFailed) as e:
        restraints.generate(str(tmp_path / "o"), code="ZQX")
    assert len(acedrg.calls) == 1
    assert "does not carry coordinates" in str(e.value)


def test_a_second_run_that_fails_is_a_failure(acedrg, tmp_path):
    acedrg.plan = [NONE_FOUND, (1, "still nothing\n", False)]
    with pytest.raises(restraints.AceDRGFailed) as e:
        restraints.generate(str(tmp_path / "o"), code="ZQX")
    assert len(acedrg.calls) == 2
    assert "this is the second run" in str(e.value)
    assert "still nothing" in str(e.value)


def test_a_smiles_is_not_retried(acedrg, tmp_path):
    acedrg.plan = [NONE_FOUND]
    with pytest.raises(restraints.AceDRGFailed):
        restraints.generate(str(tmp_path / "o"), smiles="CO", name="ZQX")
    assert len(acedrg.calls) == 1
