#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The TLS expansion joins every value to its atom by `_atom_site.id`.

What this guards. `expand_tls_into_adp` reads each atom's group
membership from the `_atom_site` loop and writes its new B factor and
anisotropic row there. gemmi's parsed list follows the model/chain/
residue hierarchy and the loop follows the file's own order. mmCIF
permits a file whose chains are interleaved, and water placement
appends rows at the end of the loop while gemmi files each water with
its chain, so the two orders differ on files the refinement loop
produces. A join by position would put every value on another atom.

The arms:

  * on a file whose orders disagree, the expansion completes and every
    atom, matched by id, carries the B factor and the anisotropic record
    the same file gives when its rows are in parse order;
  * a repeated id cannot name one row, and is refused with nothing
    written;
  * on a real file the join's precondition holds: every id is unique
    and the ids are the parsed serials, as a set.

With no real fixture: NOT A PASS. The real-file arm skips and states
that nothing was compared.

Run: ./.venv/bin/python -I -m pytest tests/test_tls_join_alignment.py -q
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suite runs both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so it is
# added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib

import gemmi
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: A real file carrying TLS records, used only to establish that the
#: orders agree on ordinary input. Its absence is NOT A PASS.
REAL = case_fixtures.path("trunc_deposited_model")


def _interleaved(path):
    """An mmCIF whose `_atom_site` order is not gemmi's hierarchy order.

    Two chains, their rows alternating. gemmi groups by chain, so its
    parsed list is A,A,A,A,B,B,B,B while the loop is A,B,A,B,A,B,A,B.
    This is legal mmCIF, and it is the shape a positional join
    mishandles.
    """
    rows = []
    for i in range(4):
        for ch in ("A", "B"):
            n = len(rows) + 1
            rows.append(
                f"ATOM {n} C CA . ALA {ch} {i + 1} ? "
                f"{10.0 + n:.3f} {20.0 + n:.3f} {30.0 + n:.3f} "
                f"1.00 {20.0 + n:.2f} ? {i + 1} ALA {ch} CA 1 1")
    # A TLS group, so the operation reaches the join rather than refusing
    # earlier for having no tensors. One group covers every atom, with a T
    # large enough that the expansion changes the B factors, and L and S of
    # zero so the arithmetic is trivial and the control isolates the
    # ordering.
    tls = ("loop_\n"
           "_pdbx_refine_tls.id\n"
           "_pdbx_refine_tls.origin_x\n_pdbx_refine_tls.origin_y\n"
           "_pdbx_refine_tls.origin_z\n"
           "_pdbx_refine_tls.T[1][1]\n_pdbx_refine_tls.T[2][2]\n"
           "_pdbx_refine_tls.T[3][3]\n_pdbx_refine_tls.T[1][2]\n"
           "_pdbx_refine_tls.T[1][3]\n_pdbx_refine_tls.T[2][3]\n"
           "_pdbx_refine_tls.L[1][1]\n_pdbx_refine_tls.L[2][2]\n"
           "_pdbx_refine_tls.L[3][3]\n_pdbx_refine_tls.L[1][2]\n"
           "_pdbx_refine_tls.L[1][3]\n_pdbx_refine_tls.L[2][3]\n"
           "_pdbx_refine_tls.S[1][1]\n_pdbx_refine_tls.S[2][2]\n"
           "_pdbx_refine_tls.S[3][3]\n_pdbx_refine_tls.S[1][2]\n"
           "_pdbx_refine_tls.S[1][3]\n_pdbx_refine_tls.S[2][3]\n"
           "_pdbx_refine_tls.S[2][1]\n_pdbx_refine_tls.S[3][1]\n"
           "_pdbx_refine_tls.S[3][2]\n"
           "1 15.0 25.0 35.0 "
           "0.1000 0.1000 0.1000 0.0000 0.0000 0.0000 "
           "0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 "
           "0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 "
           "0.0000 0.0000 0.0000\n"
           "loop_\n_ccp4_refine_tls_group.id\n"
           "_ccp4_refine_tls_group.refine_tls_id\n"
           "_ccp4_refine_tls_group.selection_details\n"
           "1 1 'all'\n")
    text = ("data_test\n"
            "_entry.id test\n"
            "loop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "_atom_site.pdbx_formal_charge\n_atom_site.auth_seq_id\n"
            "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
            "_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
            "_atom_site.pdbx_tls_group_id\n"
            + "\n".join(rows) + "\n\n" + tls)
    path.write_text(text)
    return path


def test_the_two_orders_differ_on_an_interleaved_file(tmp_path):
    """The premise. If gemmi preserved file order the guard would have
    nothing to detect, so the two orders are shown to differ on this
    fixture before the guard is tested against it."""
    f = _interleaved(tmp_path / "interleaved.cif")
    doc = gemmi.cif.read(str(f))
    block = doc.sole_block()
    ids = [gemmi.cif.as_string(x).strip()
           for x in block.find_values("_atom_site.id")]
    st = gemmi.read_structure(str(f))
    st.setup_entities()
    flat = [a for mo in st for ch in mo for r in ch for a in r]
    serials = [str(a.serial) for a in flat]
    assert len(ids) == len(serials), (
        "the lengths must match, or this fixture tests the length check "
        "rather than the ordering")
    assert serials != ids, (
        f"gemmi preserved the file's order on this fixture, so it does "
        f"not exercise the hazard: {serials} against {ids}")
    n_wrong = sum(1 for a, b in zip(serials, ids) if a != b)
    print(f"  {n_wrong} of {len(ids)} rows would be written to the wrong "
          f"atom by a positional join")
    assert n_wrong >= 2


def _rows_in_parse_order(src, dest):
    """The same file with its `_atom_site` rows sorted into gemmi's
    hierarchy order. Every id, value and category is unchanged, so the
    two files describe the same atoms and differ only in row order."""
    doc = gemmi.cif.read(str(src))
    b = doc.sole_block()
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    order = [str(a.serial) for mo in st for ch in mo for r in ch for a in r]
    t = b.find_mmcif_category("_atom_site.")
    tags = list(t.tags)
    rows = [[t[i][j] for j in range(len(tags))] for i in range(len(t))]
    pos = {x: k for k, x in enumerate(order)}
    rid = tags.index("_atom_site.id")
    rows.sort(key=lambda r: pos[gemmi.cif.as_string(r[rid]).strip()])
    t.erase()
    new = b.init_mmcif_loop("_atom_site.", [x.split(".", 1)[1] for x in tags])
    for r in rows:
        new.add_row(r)
    doc.write_file(str(dest))
    return dest


def _by_id(path):
    """{atom id: (B, the six U components or None)} as the file states."""
    b = gemmi.cif.read(str(path)).sole_block()
    out = {gemmi.cif.as_string(i).strip(): [float(gemmi.cif.as_string(v)),
                                            None]
           for i, v in zip(b.find_values("_atom_site.id"),
                           b.find_values("_atom_site.B_iso_or_equiv"))}
    for r in b.find("_atom_site_anisotrop.", [
            "id", "U[1][1]", "U[2][2]", "U[3][3]",
            "U[1][2]", "U[1][3]", "U[2][3]"]):
        out[gemmi.cif.as_string(r[0]).strip()][1] = tuple(
            float(gemmi.cif.as_string(r[k])) for k in range(1, 7))
    return {k: tuple(v) for k, v in out.items()}


def test_the_expansion_writes_by_id_when_the_orders_differ(tmp_path):
    """The expansion completes on an interleaved file, and the reason
    is beside the expectation: the refinement loop reaches this function
    on every TLS restart with cycles, and a water-placed model keeps its
    rows out of parse order, so a refusal here would stop every
    refinement after a water placement. Every atom, matched by id,
    carries the B factor and anisotropic record that the same file gives
    with its rows in parse order, and the fixture's B factors differ row
    to row, so a value written one row off fails the comparison."""
    from depverdict.fix import tls

    (tmp_path / "in").mkdir()
    f = _interleaved(tmp_path / "in" / "interleaved.cif")
    ordered = _rows_in_parse_order(f, tmp_path / "in" / "ordered.cif")
    rec = tls.expand_tls_into_adp(str(f), str(tmp_path / "out"),
                                  accept_undecided=True)
    ref = tls.expand_tls_into_adp(str(ordered), str(tmp_path / "out_ref"),
                                  accept_undecided=True)
    assert rec["joined_by"] == "_atom_site.id"
    assert rec["rows_not_in_parse_order"] >= 2, rec
    assert ref["rows_not_in_parse_order"] == 0, ref
    got, want = _by_id(rec["output"]), _by_id(ref["output"])
    assert set(got) == set(want) and len(got) == 8
    assert all(v[1] is not None for v in got.values()), got
    wrong = sorted(k for k in want if got[k] != want[k])
    assert not wrong, [(k, got[k], want[k]) for k in wrong[:3]]
    # Each written B exceeds the deposited one, so the comparison above is
    # between two expansions and not between two unchanged files.
    dep = _by_id(f)
    assert all(got[k][0] > dep[k][0] for k in got), (got, dep)
    print(f"  {len(got)} atoms expanded by id, "
          f"{rec['rows_not_in_parse_order']} of them out of parse order")


def test_a_repeated_id_is_refused(tmp_path):
    """Where two rows carry one id, the row a value belongs to cannot be
    identified, so the expansion refuses and writes nothing."""
    from depverdict.fix import tls

    (tmp_path / "in").mkdir()
    f = _interleaved(tmp_path / "in" / "interleaved.cif")
    doc = gemmi.cif.read(str(f))
    col = doc.sole_block().find_values("_atom_site.id")
    col[1] = gemmi.cif.as_string(col[0])
    doc.write_file(str(f))
    out = tmp_path / "out"
    with pytest.raises(tls.TLSRepairRefused) as e:
        tls.expand_tls_into_adp(str(f), str(out), accept_undecided=True)
    assert e.value.record["repeated_ids"] == ["1"], e.value.record
    assert not list(out.glob("*.cif")), (
        "a model was written from a file whose ids do not name one row each")


def test_the_join_precondition_holds_on_a_real_file(tmp_path):
    """On ordinary input every id is unique and the ids are the parsed
    serials, as a set, so the join refuses nothing a real file carries."""
    cif = REAL if REAL.is_file() else None
    if cif is None:
        pytest.skip(
            "NOT A PASS: no real mmCIF was available, so that the join "
            "accepts ordinary input is NOT established here")
    # The module's own block selector. A refmac mmCIF carries 33 data
    # blocks and `sole_block()` raises on it, so the control selects the
    # coordinate block the same way the code under test does and both
    # read the same rows.
    from depverdict.fix.tls import _coordinate_block

    block = _coordinate_block(gemmi.cif.read(str(cif)))
    ids = [gemmi.cif.as_string(x).strip()
           for x in block.find_values("_atom_site.id")]
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    serials = [str(a.serial) for a in
               [a for mo in st for ch in mo for r in ch for a in r]]
    assert ids, "the file carries no _atom_site.id, so nothing was compared"
    assert len(set(ids)) == len(ids), "an id is repeated"
    assert set(serials) == set(ids), (
        f"{len(set(serials) ^ set(ids))} id(s) differ between the loop and "
        f"the parsed atoms")
    print(f"  {len(ids)} unique ids, equal to the parsed serials")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
