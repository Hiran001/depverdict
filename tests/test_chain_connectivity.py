#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `entity.chain_connectivity`: the declared bond, not the gap.

Every structure has disordered regions, and a rule that reports the
residues flanking one as a break would fault correct work: adjacency taken
from the order residues sit in a coordinate chain reports 310 pairs across
71 of 200 released entries. The arm in which a position is declared and not
modelled therefore requires silence.

Every arm is paired. A declared bond at 3.0 Angstrom fires, and the same
pair at 1.53 Angstrom, 0.2 Angstrom longer than a peptide bond, does not. A
chain whose ordinals skip is silent, and one whose author numbering skips
is still measured.

The source is read as well as the behaviour. The false-positive result
rests on adjacency coming from the ordinal and not from author numbering,
and a run would not show an edit that brought author numbering back, so
the function that computes adjacency is asserted not to refer to a
residue's number.

Run: ./.venv/bin/python tests/test_chain_connectivity.py
Exit 0 every arm that could run passed, 1 one failed, 2 nothing ran.
"""
from __future__ import annotations

import os as _os
import pathlib
import shutil
import sys as _sys
import tempfile

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import gemmi                                                # noqa: E402

import depverdict.run as R                                    # noqa: E402
from check_source import names_mentioned, severities_emitted  # noqa: E402
from cannot_run import not_run, skip_types               # noqa: E402
from depverdict.checks import entity                          # noqa: E402
from depverdict.geometry import link as linkmod               # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"

_HEAD = """data_t
_entry.id T
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
%(seq)s
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
%(atoms)s
"""


class NotRun(Exception):
    """An input this arm needs is absent, so it established nothing."""


def not_run_(reason: str):
    """This file's reason, through the one shared helper.

    Skips under pytest and raises NotRun for this file's own
    runner, so a machine lacking an input reports NOT RUN and
    not a failure.
    """
    not_run(reason, NotRun)
def _residue(serial: int, comp: str, ordinal: int, auth: int, x0: float):
    """N, CA and C of one residue on the x axis, C last at x0 + 3.0."""
    rows = []
    for i, (el, name, dx) in enumerate(
            (("N", "N", 0.0), ("C", "CA", 1.5), ("C", "C", 3.0))):
        rows.append(
            f"ATOM {serial + i} {el} {name} . {comp} A 1 {ordinal} ? "
            f"{x0 + dx:.3f} 0.000 0.000 1.00 20.00 {auth} A 1")
    return rows


def _fixture(path: pathlib.Path, separation: float, *,
             ordinals=(1, 2), auths=(1, 2), seq_len=2) -> pathlib.Path:
    """Two residues whose C-to-N separation is exactly `separation`."""
    atoms = _residue(1, "ALA", ordinals[0], auths[0], 0.0)
    atoms += _residue(4, "GLY", ordinals[1], auths[1], 3.0 + separation)
    seq = "\n".join(f"1 {n} {'ALA' if n == 1 else 'GLY'}"
                    for n in range(1, seq_len + 1))
    path.write_text(_HEAD % {"seq": seq, "atoms": "\n".join(atoms)})
    return path


def _record(path: pathlib.Path) -> dict:
    return entity.measure_polymer_links(R.build_context(str(path)))


def _findings(path: pathlib.Path) -> list:
    return entity.chain_connectivity(R.build_context(str(path)))


# --------------------------------------------------------------- the arms

def test_a_declared_bond_that_is_not_there_fires():
    with tempfile.TemporaryDirectory() as t:
        p = _fixture(pathlib.Path(t) / "broken.cif", 3.0)
        rec = _record(p)
        fs = _findings(p)
    assert rec["verdict"] == "MEASURED", rec
    assert rec["pairs"] == 1 and len(rec["findings"]) == 1, rec
    assert abs(rec["findings"][0]["dist"] - 3.0) < 1e-3, rec["findings"]
    assert [f.severity for f in fs] == ["BLOCKER"], \
        [(f.severity, f.summary) for f in fs]
    return f"1 declared pair at 3.0 A -> BLOCKER"


def test_a_bad_bond_is_not_a_break():
    """The negative control. 1.53 A is a bad bond, not a missing one.

    Bond quality is the archive's own `bond-outlier` with `link="yes"`, a
    different instrument, so this check does not report it as a break.
    """
    with tempfile.TemporaryDirectory() as t:
        p = _fixture(pathlib.Path(t) / "strained.cif", 1.53)
        rec = _record(p)
        fs = _findings(p)
    assert rec["pairs"] == 1 and not rec["findings"], rec
    assert not [f for f in fs if f.severity == "BLOCKER"], \
        [f.summary for f in fs]
    return "1 declared pair at 1.53 A -> no finding"


def test_a_normal_peptide_bond_is_silent():
    with tempfile.TemporaryDirectory() as t:
        p = _fixture(pathlib.Path(t) / "ok.cif", 1.33)
        rec = _record(p)
    assert rec["peptide_measured"] == 1 and not rec["findings"], rec
    return f"1.33 A measured, range {rec['peptide_min']}"


def test_an_unmodelled_declared_position_is_not_a_break():
    """The arm the false-positive result rests on.

    Three declared positions, the middle one not modelled, the two
    flanking residues 9 Angstrom apart. They are not ordinal-adjacent, so
    the check never asks about them.
    """
    with tempfile.TemporaryDirectory() as t:
        p = _fixture(pathlib.Path(t) / "gap.cif", 9.0,
                     ordinals=(1, 3), auths=(1, 3), seq_len=3)
        rec = _record(p)
        fs = _findings(p)
    assert rec["pairs"] == 0, rec
    assert not rec["findings"], rec
    assert not [f for f in fs if f.severity == "BLOCKER"], \
        [f.summary for f in fs]
    return "ordinals 1 and 3 with position 2 declared and unmodelled -> " \
           "0 pairs asked about"


def test_author_numbering_is_neither_the_test_nor_consulted():
    """Both halves: the behaviour and the source.

    A numbering skip across a real bond is still measured, and the
    function that establishes adjacency does not refer to a residue's
    number.
    """
    with tempfile.TemporaryDirectory() as t:
        p = _fixture(pathlib.Path(t) / "renumbered.cif", 1.33,
                     ordinals=(1, 2), auths=(10, 400))
        rec = _record(p)
    assert rec["peptide_measured"] == 1 and not rec["findings"], rec
    used = names_mentioned(entity._pairs_by_ordinal)
    assert "seqid" not in used, (
        f"_pairs_by_ordinal refers to {sorted(used)}; adjacency must come "
        f"from the ordinal alone, and author numbering is wrong in both "
        f"directions: 219 of 522 numbering-skip pairs in the cohort are at "
        f"peptide-bond distance, and the one pair with consecutive "
        f"numbering past the bar is a ligand numbered inside a polymer's "
        f"author chain at 23.75 A")
    assert "icode" not in used and "num" not in used, sorted(used)
    return "a 390-residue numbering skip is still measured, and " \
           "_pairs_by_ordinal reads no residue number"


def test_the_two_empty_inputs_are_two_different_answers():
    """SILENT for no polymer at all; NOT A PASS for polymer undeclared."""
    with tempfile.TemporaryDirectory() as t:
        water = pathlib.Path(t) / "water.cif"
        water.write_text(
            "data_t\n_entry.id T\nloop_\n_atom_site.group_PDB\n"
            "_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
            "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
            "_atom_site.pdbx_PDB_model_num\n"
            "HETATM 1 O O . HOH A 1 . ? 0.0 0.0 0.0 1.0 30.0 1 A 1\n")
        silent = _findings(water)
        rec_silent = _record(water)

        # Polymer residues present, no `_entity_poly`: the ordinary state
        # of a REFMAC output, which writes `_entity_poly_seq` and not
        # `_entity_poly`. The two residues are 9.9 A apart so that the
        # verdict visibly does not come from the geometry.
        nodecl = pathlib.Path(t) / "nodecl.cif"
        src = _fixture(pathlib.Path(t) / "full.cif", 9.9).read_text()
        head, atoms = src.split("loop_\n_atom_site.group_PDB", 1)
        nodecl.write_text("data_t\n_entry.id T\nloop_\n"
                          "_atom_site.group_PDB" + atoms)
        unchecked = _findings(nodecl)
        rec_unchecked = _record(nodecl)
    assert silent == [], [f.summary for f in silent]
    assert rec_silent["verdict"] == "NO_POLYMER_DECLARED", rec_silent
    assert [f.severity for f in unchecked] == ["UNCHECKED"], \
        [(f.severity, f.summary) for f in unchecked]
    assert unchecked[0].measured is False, unchecked[0]
    assert rec_unchecked["polymer_like_residues"] == 2, rec_unchecked
    return ("one water -> SILENT; two amino acids with no `_entity_poly` "
            "-> UNCHECKED naming the absent category")


def test_the_bar_is_imported_and_not_restated():
    """One definition of the bar, in the module that derived it."""
    import inspect
    src = inspect.getsource(entity.measure_polymer_links)
    assert "from ..geometry.link import" in src, src[:200]
    assert "1.71" not in src and "1.7" not in src, (
        "the bar must not be restated here: a copy diverges from "
        "geometry.link the first time either is edited")
    assert linkmod.C_N_BONDED_MAX == 1.71, linkmod.C_N_BONDED_MAX
    return (f"imported C_N_BONDED_MAX {linkmod.C_N_BONDED_MAX}, "
            f"C_N_BONDED_MIN {linkmod.C_N_BONDED_MIN}")


def test_a_blocker_is_confined_to_the_measured_state():
    got = severities_emitted(entity.chain_connectivity)
    assert got == {"BLOCKER", "UNCHECKED"}, sorted(got)
    import inspect
    src = inspect.getsource(entity.measure_polymer_links)
    assert "CLASSIFIED_LINKS" in src, (
        "the nucleic O3'-P arm must be measured and NOT classified: no bar "
        "for that bond is derived in this package")
    return f"the check builds findings at {sorted(got)} and nothing else"


def test_a_planted_break_in_a_real_entry_is_found_and_nothing_else_is():
    """The positive control on a released entry, and the only one available.

    No released entry in the cohort carries this defect, so the positive
    evidence is planted: every atom of chain A residue 17 of 1A0L is moved
    3 Angstrom along x, and exactly the two pairs involving it must fire
    while the other 970 stay silent.
    """
    base = COHORT / "1A0L.cif"
    if not base.exists():
        not_run_(f"{base} is absent")
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "planted.cif"
        shutil.copy(base, p)
        st = gemmi.read_structure(str(p))
        moved = 0
        for ch in st[0]:
            if ch.name != "A":
                continue
            for res in ch:
                if res.seqid.num == 17:
                    for a in res:
                        a.pos = gemmi.Position(a.pos.x + 3.0, a.pos.y,
                                               a.pos.z)
                        moved += 1
        assert moved == 7, moved
        st.setup_entities()
        doc = st.make_mmcif_document()
        doc.write_file(str(p))
        rec = _record(p)
        clean = _record(base)
    assert clean["verdict"] == "MEASURED" and not clean["findings"], clean
    got = sorted(round(f["dist"], 3) for f in rec["findings"])
    assert len(rec["findings"]) == 2, rec["findings"]
    assert got == [2.183, 2.594], got
    assert rec["pairs"] == clean["pairs"], (rec["pairs"], clean["pairs"])
    return (f"{moved} atoms moved 3.0 A -> {len(rec['findings'])} findings "
            f"at {got} A of {rec['pairs']} pairs; the unmoved file has none")


def test_the_cohort_accuses_nothing_and_counts_what_it_cannot_measure():
    """Released entries, which are presumed correct, and the Calpha case.

    1A1Q is 531 CA atoms and 3 zinc, declared `CA ATOMS ONLY`: every pair
    is unmeasurable and is counted, not reported as a break.
    """
    want = ("1A0L", "1L2J", "4LK2", "1FB7", "1A1Q")
    missing = [k for k in want if not (COHORT / f"{k}.cif").exists()]
    if missing:
        not_run_(f"cohort files absent: {missing}")
    out = {}
    for code in want:
        rec = _record(COHORT / f"{code}.cif")
        out[code] = (len(rec["findings"]),
                     rec["states"].get("measured", 0),
                     rec["states"].get("link_atom_not_modelled", 0))
    assert all(n == 0 for n, _m, _u in out.values()), out
    assert out["1A1Q"][2] == 526, out["1A1Q"]
    assert out["1A0L"][1] == 972, out["1A0L"]
    return f"(findings, measured, unmeasurable) per entry {out}"


ARMS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


_SKIPS = skip_types(NotRun)


def main() -> int:
    ran = passed = 0
    notrun, failed = [], []
    for fn in ARMS:
        name = fn.__name__[5:].replace("_", " ")
        try:
            detail = fn()
        # `_SKIPS` and not `NotRun` alone. Under pytest the signal is
        # _pytest.outcomes.Skipped, which derives from BaseException,
        # so a clause naming only NotRun would let it end the suite
        # in place of a NOT RUN line.
        except _SKIPS as e:
            notrun.append(name)
            print(f"  NOT RUN  {name}\n             {e}")
            continue
        except AssertionError as e:
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             {e}")
            continue
        except Exception as e:                              # noqa: BLE001
            # A control that raised did not pass. It is reported as a
            # failure with its exception, so the suite still prints its
            # summary.
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             raised "
                  f"{type(e).__name__}: {e}")
            continue
        ran += 1
        passed += 1
        print(f"  PASS     {name}\n             {detail}")
    print(f"\n  {passed} of {ran} arms that could run passed; "
          f"{len(notrun)} could not run")
    print("  WHAT THIS DOES NOT ESTABLISH: that the check finds a REAL "
          "defect of this kind. No released entry in the cohort carries "
          "one, so the only positive evidence is planted, and released "
          "entries are the output of curation rather than a sample of "
          "what reaches it. Sensitivity on real defects is unmeasured.")
    if failed:
        return 1
    if not ran:
        print("  NOT A PASS: no arm ran, so nothing was established.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
