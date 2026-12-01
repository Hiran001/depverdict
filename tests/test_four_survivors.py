# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for four checks that the mutation-coverage scan reports on.

The mutation-coverage scan disables a check by making its body return
nothing, and asks whether any suite notices. The four checks here are
`ligand.occupancy`, `entity.tag_declared`, `numbers.header_freshness` and
`density.unsupported_atoms`. Each has an arm that fires and an arm that
stays silent, and in every arm the check itself decides on an input this
file builds:

  - `ligand.occupancy`: a four-atom acetate whose atoms carry 0.5 and
    1.0 with no alternative conformation fires; one occupancy
    throughout is silent.
  - `entity.tag_declared`: a declared sequence beginning with a
    histidine tag fires; a sequence without one is silent.
  - `numbers.header_freshness`: a validation report whose modification
    time is an hour before the model's fires; a report written after the
    model is silent. The times are set with `os.utime` on the files this
    file writes.
  - `density.unsupported_atoms`: on the generated synthetic package with
    its maps the check reports every atom supported, as a measured INFO
    finding and not as unchecked; with one residue moved ten Angstrom into
    solvent it raises a WARNING naming that residue.

Every arm runs `python -s -m depverdict` in a child interpreter whose
working directory is the tree this file sits in, so the child imports
that tree, inside the coverage scan's sandbox as well. Before the first
child runs, `child_interpreter.imports_tree` asks where a child imports
`depverdict` from, and where the answer is another copy of the package
every arm is reported as not run.

Not established here: that each check's threshold is right, or that its
finding is worded usefully.

ON NOTHING: the two density arms read the generated synthetic package
and report NOT RUN where it is absent; `tests/make_synthetic.py` builds
it. Every other arm builds its own input.

Run: ./.venv/bin/python -I tests/test_four_survivors.py
Exit 1 when an arm failed, 2 when no arm ran, otherwise 0.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from cannot_run import not_run, run_script_arms             # noqa: E402
from child_interpreter import CHILD_FLAGS, premise_failure  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The interpreter running this arm, not a path inside the tree. The
# coverage scan copies the input directories into a sandbox and `.venv`
# is not one of them, so a path into the venv would not exist there.
PY = sys.executable
SYNTHETIC = ROOT / "tests" / "synthetic"


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""


def _premise() -> None:
    """Refuse to run a child that would import another copy of the package."""
    why = premise_failure(ROOT)
    if why:
        not_run(why, NotRunHere)


def _report(model, *args, notes=()) -> dict:
    """The deposition check's JSON report on `model`, from a child.

    The child's working directory is ROOT, so `-m depverdict` resolves to
    the tree this file sits in.
    """
    _premise()
    argv = [PY, *CHILD_FLAGS, "-m", "depverdict", str(model), "--json", *args]
    if notes:
        argv += ["--notes", *[str(n) for n in notes]]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900,
                       cwd=str(ROOT))
    try:
        return json.loads(r.stdout)
    except ValueError:
        raise AssertionError(
            f"the child wrote no JSON report (exit {r.returncode}): "
            f"{(r.stderr or r.stdout or '')[-400:]}")


def _written(td: pathlib.Path, files: dict) -> list:
    """Write `files` (name -> (text, age in seconds)) and set their times.

    A file's modification time is set that many seconds before now, so
    the order of two files is a property of the input rather than of how
    quickly they were written.
    """
    now = time.time()
    out = []
    for name, (text, age) in files.items():
        q = td / name
        q.write_text(text)
        os.utime(q, (now - age, now - age))
        out.append(q)
    return out


def _real(rep: dict, check: str) -> list:
    """Findings this check raised, excluding its own not-run notice.

    A check that could not run emits an UNCHECKED finding under its own
    name. Counting those as the check firing would let a positive arm
    pass without the check deciding anything.
    """
    return [f for f in rep.get("findings", [])
            if f.get("check") == check
            and (f.get("severity") or "").upper() != "UNCHECKED"]


# ------------------------------------------------- ligand.occupancy
HEAD = """data_test
_entry.id TEST
_cell.length_a 50.0
_cell.length_b 50.0
_cell.length_c 50.0
_cell.angle_alpha 90.0
_cell.angle_beta 90.0
_cell.angle_gamma 90.0
_symmetry.space_group_name_H-M 'P 1'
"""

ACETATE_HEAD = HEAD + """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
"""

ACETATE_ATOMS = (("C", "C", 10.0, 10.0, 10.0), ("O", "O", 11.2, 10.0, 10.0),
                 ("OXT", "O", 9.4, 11.1, 10.0), ("CH3", "C", 9.3, 8.7, 10.0))


def _acetate(occs) -> str:
    """A four-atom acetate with no alternative conformation."""
    assert len(occs) == len(ACETATE_ATOMS), occs
    out = ACETATE_HEAD
    for i, ((nm, el, x, y, z), o) in enumerate(zip(ACETATE_ATOMS, occs), 1):
        out += (f"HETATM {i} {el} {nm} . ACT B 2 . {x} {y} {z} {o} 20.0 "
                f"101 A 1\n")
    return out


def test_ligand_occupancy_fires_on_mixed_occupancies() -> None:
    with tempfile.TemporaryDirectory() as td:
        (m,) = _written(pathlib.Path(td), {
            "m.cif": (_acetate(["0.50", "1.00", "0.50", "1.00"]), 0)})
        hits = _real(_report(m), "ligand.occupancy")
    assert hits, (
        "a ligand with atoms at 0.50 and 1.00 and no alternative "
        "conformation raised nothing")
    print("  ok   ligand.occupancy fires on mixed occupancies in one "
          "component")


def test_ligand_occupancy_silent_on_one_occupancy() -> None:
    with tempfile.TemporaryDirectory() as td:
        (m,) = _written(pathlib.Path(td), {
            "m.cif": (_acetate(["1.00"] * 4), 0)})
        hits = _real(_report(m), "ligand.occupancy")
    assert not hits, (
        f"a ligand with one occupancy throughout raised {len(hits)}: "
        f"{[h.get('summary') for h in hits]}")
    print("  ok   ligand.occupancy is silent on one occupancy throughout")


# --------------------------------------------- entity.tag_declared
ATOM_HEAD = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_model_num
"""

TAG = HEAD + """_entity.id 1
_entity.type polymer
loop_
_entity_poly.entity_id
_entity_poly.pdbx_seq_one_letter_code_can
1 HHHHHHGSMKV
""" + ATOM_HEAD + "ATOM 1 N N MET A 1 1.0 1.0 1.0 1.00 20.0 1 1\n"

NOTAG = TAG.replace("HHHHHHGSMKV", "MKVLATGSNE")


def test_entity_tag_declared_fires_on_a_his_tag() -> None:
    with tempfile.TemporaryDirectory() as td:
        (m,) = _written(pathlib.Path(td), {"m.cif": (TAG, 0)})
        hits = _real(_report(m), "entity.tag_declared")
    assert hits, "a declared sequence beginning HHHHHHGS raised nothing"
    print("  ok   entity.tag_declared fires on a declared affinity tag")


def test_entity_tag_declared_silent_without_one() -> None:
    with tempfile.TemporaryDirectory() as td:
        (m,) = _written(pathlib.Path(td), {"m.cif": (NOTAG, 0)})
        hits = _real(_report(m), "entity.tag_declared")
    assert not hits, (
        f"a sequence with no tag raised {len(hits)}: "
        f"{[h.get('summary') for h in hits]}")
    print("  ok   entity.tag_declared is silent on a sequence with no tag")


# ---------------------------------------- numbers.header_freshness
#: The file name marks the note as a validation report, which is how the
#: check selects the notes it compares.
REPORT_NAME = "validation_report.txt"


def test_header_freshness_fires_on_an_older_report() -> None:
    """A report an hour older than the model does not describe it."""
    with tempfile.TemporaryDirectory() as td:
        m, rep = _written(pathlib.Path(td), {
            "m.cif": (_acetate(["1.00"] * 4), 0),
            REPORT_NAME: ("a validation report\n", 3600)})
        hits = _real(_report(m, notes=[rep]), "numbers.header_freshness")
    assert hits, (
        "a validation report modified an hour before the model raised "
        "nothing")
    assert all(h.get("severity") == "WARNING" for h in hits), hits
    print("  ok   numbers.header_freshness warns on a report older than "
          "the model")


def test_header_freshness_silent_on_a_newer_report() -> None:
    """A report written after the model raises nothing."""
    with tempfile.TemporaryDirectory() as td:
        m, rep = _written(pathlib.Path(td), {
            "m.cif": (_acetate(["1.00"] * 4), 3600),
            REPORT_NAME: ("a validation report\n", 0)})
        hits = _real(_report(m, notes=[rep]), "numbers.header_freshness")
    assert not hits, (
        f"a report written after the model raised {len(hits)}: "
        f"{[h.get('summary') for h in hits]}")
    print("  ok   numbers.header_freshness is silent on a report newer "
          "than the model")


# ------------------------------------- density.unsupported_atoms
def _synthetic() -> tuple:
    """The generated synthetic model and its maps, or NOT RUN."""
    model = SYNTHETIC / "synthetic.cif"
    maps = SYNTHETIC / "synthetic_maps.mtz"
    missing = [q.name for q in (model, maps) if not q.is_file()]
    if missing:
        not_run(f"the synthetic package is incomplete here "
                f"({', '.join(missing)}); tests/make_synthetic.py builds it",
                NotRunHere)
    return model, maps


def test_density_unsupported_atoms_measures_a_supported_model() -> None:
    """On the model its maps were computed from, every atom is supported.

    The finding is required to be a measurement: an INFO finding with
    `measured` true. A not-run notice is excluded, so an arm that passed
    because no map was read is not possible.
    """
    model, maps = _synthetic()
    hits = _real(_report(model, "--maps", str(maps)),
                 "density.unsupported_atoms")
    assert hits, (
        "with a map supplied, density.unsupported_atoms reported nothing "
        "measured on the model the map was computed from")
    assert all(h.get("measured") for h in hits), hits
    assert [h.get("severity") for h in hits] == ["INFO"], (
        f"on the model its maps were computed from, the check reported "
        f"{[(h.get('severity'), h.get('summary')) for h in hits]}")
    print(f"  ok   density.unsupported_atoms measures the synthetic model: "
          f"{hits[0].get('summary')}")


def test_density_unsupported_atoms_warns_on_a_residue_in_solvent() -> None:
    """One residue moved ten Angstrom along x leaves its density behind."""
    import gemmi
    model, maps = _synthetic()
    doc = gemmi.cif.read(str(model))
    rows = doc.sole_block().find(
        "_atom_site.", ["auth_asym_id", "auth_seq_id", "Cartn_x"])
    keys = []
    for row in rows:
        k = (row[0], row[1])
        if k not in keys:
            keys.append(k)
    first_chain = [k for k in keys if k[0] == keys[0][0]]
    chain, seq = first_chain[len(first_chain) // 2]
    moved = 0
    for row in rows:
        if (row[0], row[1]) == (chain, seq):
            row[2] = f"{float(row[2]) + 10.0:.3f}"
            moved += 1
    assert moved, f"no atom of {chain}/{seq} was moved"
    with tempfile.TemporaryDirectory() as td:
        q = pathlib.Path(td) / "moved.cif"
        doc.write_file(str(q))
        hits = _real(_report(q, "--maps", str(maps)),
                     "density.unsupported_atoms")
    warned = [h for h in hits if h.get("severity") == "WARNING"]
    assert warned, (
        f"with {moved} atom(s) of {chain}/{seq} moved ten Angstrom into "
        f"solvent the check raised "
        f"{[(h.get('severity'), h.get('summary')) for h in hits]}")
    where = f"{chain}/{seq}"
    assert any(where in (h.get("evidence") or "") for h in warned), (
        f"the WARNING does not name the moved residue {where}: "
        f"{[h.get('evidence') for h in warned]}")
    print(f"  ok   density.unsupported_atoms warns on {where} moved into "
          f"solvent")


ARMS = (
    test_ligand_occupancy_fires_on_mixed_occupancies,
    test_ligand_occupancy_silent_on_one_occupancy,
    test_entity_tag_declared_fires_on_a_his_tag,
    test_entity_tag_declared_silent_without_one,
    test_header_freshness_fires_on_an_older_report,
    test_header_freshness_silent_on_a_newer_report,
    test_density_unsupported_atoms_measures_a_supported_model,
    test_density_unsupported_atoms_warns_on_a_residue_in_solvent,
)


if __name__ == "__main__":
    raise SystemExit(run_script_arms(
        ARMS, NotRunHere,
        "each of the four checks fires on an input built to trigger it "
        "and is silent on one built not to"))
