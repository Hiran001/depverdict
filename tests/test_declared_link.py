# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A declared link whose atoms the coordinates do not bond is reported.

`ligand.declared_link` reads every covalent, disulfide and
metal-coordination link the model declares, in `_struct_conn` or in
LINK and SSBOND records, and reports one that joins atoms that are not
at bonding distance or that names an atom the model does not contain.
A record that names the wrong atom, which an atom rename that does not
reach `_struct_conn` leaves behind, is the case this exists for.

Each arm that asserts silence also asserts that the check measured
something, so an unregistered or inert check cannot pass it.

Every model is written here, so the controls name no file on this
machine and run anywhere. The one arm that needs `pdb_extract` skips,
saying it did not run, where that program is absent.
"""
from __future__ import annotations

import dataclasses
import pathlib

import gemmi
import pytest

NAME = "ligand.declared_link"

# Serine OG to ligand C2 is 1.345 A. C7 is 4.95 A from OG and C3 is
# 2.5 A from it, so a record naming either is a record naming the
# wrong atom.
SER = ("A", "SER", 10, [("N", "N", (0.0, 0.0, 0.0), ""),
                        ("CA", "C", (1.45, 0.0, 0.0), ""),
                        ("CB", "C", (2.0, 1.4, 0.0), ""),
                        ("OG", "O", (3.4, 1.5, 0.0), ""),
                        ("C", "C", (2.0, -1.2, 0.8), ""),
                        ("O", "O", (1.4, -2.2, 1.2), "")], False)
LIG = ("A", "LIG", 301, [("C2", "C", (4.3, 2.5, 0.0), ""),
                         ("O4", "O", (4.0, 3.7, 0.0), ""),
                         ("C3", "C", (5.8, 2.2, 0.0), ""),
                         ("C7", "C", (8.3, 2.2, 0.0), "")], True)


def _write(tmp_path: pathlib.Path, residues, links, name="m.cif",
           cell=40.0) -> pathlib.Path:
    """An mmCIF of `residues` with `links` as `_struct_conn` rows.

    A residue is `(chain, code, number, atoms, het)` and an atom is
    `(name, element, xyz, altloc)`. A link is `(id, type, partner1,
    partner2)` with a partner `(chain, code, number, atom, symmetry)`.
    The rows are written as text, so a row may name any atom and any
    `conn_type_id`, including ones the model does not carry.
    """
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(cell, cell, cell, 90, 90, 90)
    model = gemmi.Model("1")
    chains: dict = {}
    for ch, code, num, atoms, het in residues:
        res = gemmi.Residue()
        res.name, res.seqid = code, gemmi.SeqId(str(num))
        res.het_flag = "H" if het else "A"
        for an, el, xyz, alt in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso = (0.5 if alt else 1.0), 20.0
            if alt:
                a.altloc = alt
            res.add_atom(a)
        chains.setdefault(ch, gemmi.Chain(ch)).add_residue(res)
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    text = st.make_mmcif_document().as_string()
    if links:
        cols = ["id", "conn_type_id"]
        for side in ("ptnr1", "ptnr2"):
            cols += [f"{side}_auth_asym_id", f"{side}_label_comp_id",
                     f"{side}_auth_seq_id", f"{side}_label_atom_id",
                     f"pdbx_{side}_label_alt_id", f"{side}_symmetry"]
        lines = ["loop_"] + [f"_struct_conn.{c}" for c in cols]
        for lid, typ, p1, p2 in links:
            vals = [lid, typ]
            for ch, code, num, atom, sym in (p1, p2):
                vals += [ch, code, str(num), atom, ".", sym]
            lines.append(" ".join(vals))
        text = text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"
    p = tmp_path / name
    p.write_text(text)
    return p


def _check():
    """The check, as the registry holds it."""
    import depverdict.run  # noqa: F401
    from depverdict.checks.registry import _REGISTRY
    got = [fn for n, fn, _ in _REGISTRY if n == NAME]
    assert len(got) == 1, f"{NAME} is registered {len(got)} times"
    return got[0]


def _findings(path, **kw) -> list:
    from depverdict import run
    return _check()(run.build_context(str(path), **kw))


def _sev(findings, sev) -> list:
    return [f for f in findings if f.severity == sev]


def _wrong(atom="C7", typ="covale", lid="covale1"):
    return (lid, typ, ("A", "LIG", 301, atom, "1_555"),
            ("A", "SER", 10, "OG", "1_555"))


# ----------------------------------------------------------- registration

def test_it_is_registered_in_the_ligand_family_and_placed_in_needs():
    """Registered once, beside `ligand.undeclared_link`, and placed in the
    needs table as a judgement on the model, so a finding from it is not
    listed as something nobody placed."""
    from depverdict import needs
    from depverdict.checks.registry import _REGISTRY
    _check()
    names = [n for n, _, _ in _REGISTRY]
    assert NAME.split(".")[0] == "ligand"
    assert names.index(NAME) == names.index("ligand.undeclared_link") + 1
    assert NAME in needs.JUDGEMENTS
    reqs = [rq for n, _, rq in _REGISTRY if n == NAME][0]
    assert reqs == (), f"the check needs nothing beyond a model: {reqs}"


# ---------------------------------------------- a record naming the wrong atom

def test_a_link_naming_the_wrong_atom_is_a_blocker(tmp_path):
    """The rename case: the record names C7, 4.95 A from OG, while C2 is
    the bonded atom."""
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C7")]))
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1, [(f.severity, f.summary) for f in got]
    f = blk[0]
    assert f.check == NAME and f.measured is True
    assert "1 declared covalent link(s) join atoms that are not bonded" \
        in f.summary, f.summary
    assert "covale1 A/LIG301/C7 to A/SER10/OG (covalent) at 4.95 A" \
        in f.evidence, f.evidence
    assert "against a bar of 1.99 A" in f.evidence, f.evidence
    assert "0.6 A" in f.basis, f.basis
    assert not _sev(got, "INFO"), "a flagged run carries no all-bonded line"


def test_the_same_record_naming_the_bonded_atom_is_not_reported(tmp_path):
    """The negative of the arm above, on the same model: only the atom
    the record names differs."""
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C2")]))
    assert not _sev(got, "BLOCKER") and not _sev(got, "WARNING"), \
        [(f.severity, f.summary) for f in got]
    info = _sev(got, "INFO")
    assert len(info) == 1 and info[0].measured is True, got
    assert info[0].summary.startswith("1 declared link(s) measured"), \
        info[0].summary


def test_a_record_two_angstrom_and_a_half_out_is_still_not_a_bond(tmp_path):
    """C3 sits 2.5 A from OG, past the 1.99 A bar by half an Angstrom:
    the bar, not the size of the error, decides."""
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C3")]))
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1 and "at 2.5 A against" in blk[0].evidence, \
        [(f.severity, f.evidence) for f in got]


def test_the_count_is_the_total_and_the_listing_says_what_it_left_out(
        tmp_path):
    links = [_wrong("C7", lid=f"covale{i}") for i in range(1, 15)]
    got = _findings(_write(tmp_path, [SER, LIG], links))
    (f,) = _sev(got, "BLOCKER")
    assert f.summary.startswith("14 declared covalent link(s)"), f.summary
    assert "and 2 more" in f.evidence, f.evidence
    assert f.evidence.count(" at 4.95 A against") == 12


def test_the_report_and_the_loop_read_the_link_the_same_way(tmp_path):
    """The check shares the measurement the orchestration state records,
    so the two cannot disagree about a link."""
    from depverdict.orchestrate import state as S
    p = _write(tmp_path, [SER, LIG], [_wrong("C7"), _wrong("C2", lid="c2"),
                                      _wrong("C9", lid="c3")])
    st = gemmi.read_structure(str(p))
    node = S.declared_links(st, str(p))
    got = _findings(p)
    reported = sum(int(f.summary.split()[0]) for f in _sev(got, "BLOCKER"))
    assert node["value"] == reported == 2, (node["rows"], got)


# --------------------------------------------- a record naming an absent atom

def test_a_link_naming_an_absent_atom_is_a_blocker(tmp_path):
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C9")]))
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1, [(f.severity, f.summary) for f in got]
    assert "name an atom the model does not contain" in blk[0].summary
    assert "A/LIG301/C9 not modelled" in blk[0].evidence, blk[0].evidence
    assert "A/SER10/OG not modelled" not in blk[0].evidence


def test_a_record_naming_another_component_at_that_position_is_absent(
        tmp_path):
    """The coordinates hold LIG at A/301 and the record says NAG, which
    is what a recode that did not reach the record leaves behind."""
    link = ("covale1", "covale", ("A", "NAG", 301, "C2", "1_555"),
            ("A", "SER", 10, "OG", "1_555"))
    got = _findings(_write(tmp_path, [SER, LIG], [link]))
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1 and "A/NAG301/C2 not modelled" in blk[0].evidence, \
        [(f.severity, f.evidence) for f in got]


# ----------------------------------------- what must NOT read as a broken link

def test_a_two_conformer_ligand_whose_record_states_no_conformer(tmp_path):
    """A record with no alternate location, on a ligand modelled in two
    conformations, is measured over both and reads as bonded.

    Conformer A of C2 sits 2.16 A from OG, past the bar, and conformer B
    sits 1.345 A from it. Only a measurement over every conformer reads
    the link as bonded."""
    lig2 = ("A", "LIG", 301, [("C2", "C", (4.6, 3.3, 0.0), "A"),
                              ("C2", "C", (4.3, 2.5, 0.0), "B"),
                              ("O4", "O", (4.0, 3.7, 0.0), "A"),
                              ("O4", "O", (4.0, 3.7, 0.3), "B")], True)
    got = _findings(_write(tmp_path, [SER, lig2], [_wrong("C2")]))
    assert not _sev(got, "BLOCKER") and not _sev(got, "WARNING"), got
    assert len(_sev(got, "INFO")) == 1, got


def test_a_link_to_a_symmetry_mate_is_measured_at_that_image(tmp_path):
    """OG and C2 are 39.0 A apart in the asymmetric unit and 1.3 A apart
    across the cell edge. The record states the operator, and the link
    is read as bonded."""
    ser = ("A", "SER", 10, [("CB", "C", (1.5, 10.6, 10.0), ""),
                            ("OG", "O", (0.3, 10.0, 10.0), "")], False)
    lig = ("A", "LIG", 301, [("C2", "C", (39.0, 10.0, 10.0), ""),
                             ("O4", "O", (38.2, 11.0, 10.0), "")], True)
    link = ("covale1", "covale", ("A", "LIG", 301, "C2", "1_555"),
            ("A", "SER", 10, "OG", "1_655"))
    got = _findings(_write(tmp_path, [ser, lig], [link]))
    assert not _sev(got, "BLOCKER"), [(f.severity, f.evidence) for f in got]
    assert len(_sev(got, "INFO")) == 1, got


@pytest.mark.parametrize("metal,el,z,want", [
    ("ZN", "ZN", 2.2, "INFO"),
    ("K", "K", 3.35, "INFO"),
    ("ZN", "ZN", 5.5, "WARNING"),
])
def test_a_metal_link_is_judged_against_a_coordination_distance(
        tmp_path, metal, el, z, want):
    """Zinc at 2.2 A is bonded. Potassium at 3.35 A is an ordinary alkali
    contact, read as long and named at INFO. A metal 5.5 A from its
    declared partner is not a contact of any metal, and is reported at
    WARNING rather than BLOCKER."""
    ion = ("A", metal, 401, [(metal, el, (3.4, 1.5, z), "")], True)
    link = ("metalc1", "metalc", ("A", metal, 401, metal, "1_555"),
            ("A", "SER", 10, "OG", "1_555"))
    got = _findings(_write(tmp_path, [SER, ion], [link]))
    assert not _sev(got, "BLOCKER"), [(f.severity, f.summary) for f in got]
    flagged = [f for f in got if f.severity == want]
    assert len(flagged) == 1, [(f.severity, f.summary) for f in got]
    if want == "WARNING":
        assert "metal-coordination link(s) join atoms that are not bonded" \
            in flagged[0].summary, flagged[0].summary
    if z == 3.35:
        assert "read as long and not judged" in flagged[0].evidence, \
            flagged[0].evidence


def test_a_hydrogen_bond_row_is_counted_and_not_judged(tmp_path):
    """A hydrogen bond is not a bond a refinement restrains to a length.
    Declared between atoms 5 A apart, it is counted in the evidence and
    reported as nothing."""
    hb = ("hydrog1", "hydrog", ("A", "LIG", 301, "C7", "1_555"),
          ("A", "SER", 10, "OG", "1_555"))
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C2"), hb]))
    assert not _sev(got, "BLOCKER") and not _sev(got, "WARNING"), got
    (info,) = _sev(got, "INFO")
    assert "not judged: 1 hydrog" in info.evidence, info.evidence


# ----------------------------------------------- the kinds gemmi does not type

def test_a_covale_sugar_row_is_measured_as_covalent(tmp_path):
    """gemmi returns a `covale_sugar` row with no type, so a measurement
    reading only typed links would pass it unread. The check measures
    it as covalent."""
    from depverdict.orchestrate import state as S
    p = _write(tmp_path, [SER, LIG], [_wrong("C7", typ="covale_sugar")])
    st = gemmi.read_structure(str(p))
    assert st.connections[0].type == gemmi.ConnectionType.Unknown
    assert S.declared_links(st, str(p))["n_links_read"] == 0
    got = _findings(p)
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1 and "at 4.95 A" in blk[0].evidence, \
        [(f.severity, f.summary) for f in got]


# -------------------------------------------------- disulfide, and severity

def test_a_disulfide_whose_cysteines_are_apart_is_a_blocker(tmp_path):
    cys = [("A", "CYS", n, [("CB", "C", (x, 21.8, 20.0), ""),
                            ("SG", "S", (x, 20.0, 20.0), "")], False)
           for n, x in ((20, 10.0), (30, 12.04), (40, 18.0))]
    ok = ("disulf1", "disulf", ("A", "CYS", 20, "SG", "1_555"),
          ("A", "CYS", 30, "SG", "1_555"))
    far = ("disulf2", "disulf", ("A", "CYS", 20, "SG", "1_555"),
           ("A", "CYS", 40, "SG", "1_555"))
    got = _findings(_write(tmp_path, cys, [ok, far]))
    (blk,) = _sev(got, "BLOCKER")
    assert "1 declared disulfide link(s)" in blk.summary, blk.summary
    assert "disulf2" in blk.evidence and "disulf1" not in blk.evidence


# ---------------------------------------------------------- the PDB format

def _pdb(tmp_path, atom) -> pathlib.Path:
    cif = _write(tmp_path, [SER, LIG], [_wrong(atom)], name="src.cif")
    st = gemmi.read_structure(str(cif))
    p = tmp_path / "m.pdb"
    p.write_text(st.make_pdb_string())
    assert any(ln.startswith("LINK") and atom in ln
               for ln in p.read_text().splitlines()), p.read_text()
    return p


def test_a_pdb_link_record_naming_the_wrong_atom_is_a_blocker(tmp_path):
    """A PDB-format model declares the link in a LINK record, read
    directly."""
    got = _findings(_pdb(tmp_path, "C7"), convert_pdb=False)
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1 and "at 4.95 A" in blk[0].evidence, \
        [(f.severity, f.summary) for f in got]


def test_a_pdb_link_record_survives_the_conversion_route(tmp_path):
    """The default route converts a PDB-format model before checking it,
    and the depositor's LINK record is carried across."""
    from depverdict import convert
    if not convert.available().get("usable"):
        pytest.skip("NOT RUN, not a pass: pdb_extract is not installed, "
                    "so the conversion route was not exercised")
    import shutil
    from depverdict import run
    ctx = run.build_context(str(_pdb(tmp_path, "C7")))
    try:
        assert ctx.model_was_converted, ctx.input_notes
        got = _check()(ctx)
    finally:
        # The conversion writes to a directory of its own, removed here
        # so the control leaves nothing behind.
        conv = pathlib.Path(ctx.model_path).parent
        if conv.name.startswith("depverdict_cif_"):
            shutil.rmtree(conv, ignore_errors=True)
    blk = _sev(got, "BLOCKER")
    assert len(blk) == 1 and "at 4.95 A" in blk[0].evidence, \
        [(f.severity, f.summary) for f in got]


# ------------------------------------------------------------- on nothing

def test_a_model_declaring_no_link_is_silent(tmp_path):
    assert _findings(_write(tmp_path, [SER, LIG], [])) == []


def test_rows_the_reader_did_not_return_are_not_passed(tmp_path):
    """Two rows in `_struct_conn` and one link from the reader: the row
    not read is counted at UNCHECKED, beside the verdict on the one
    that was."""
    from depverdict import run
    two = _write(tmp_path, [SER, LIG], [_wrong("C2"), _wrong("C2", lid="c2")],
                 name="two.cif")
    one = _write(tmp_path, [SER, LIG], [_wrong("C2")], name="one.cif")
    ctx = run.build_context(str(two))
    st = gemmi.read_structure(str(one))
    st.setup_entities()
    got = _check()(dataclasses.replace(ctx, st=st))
    (un,) = _sev(got, "UNCHECKED")
    assert un.measured is False
    assert un.summary.startswith("1 of 2 `_struct_conn` row(s)"), un.summary
    assert len(_sev(got, "INFO")) == 1, got


def test_a_measurement_that_raises_is_not_a_pass(tmp_path, monkeypatch):
    from depverdict.orchestrate import state as S

    def boom(*a, **k):
        raise RuntimeError("planted")
    monkeypatch.setattr(S, "declared_links", boom)
    got = _findings(_write(tmp_path, [SER, LIG], [_wrong("C7")]))
    assert [f.severity for f in got] == ["UNCHECKED"], got
    assert got[0].measured is False and "planted" in got[0].evidence


# ------------------------------------------------------------ the user route

def test_the_deposition_run_reports_it_and_is_not_ready(tmp_path):
    """Through `depverdict.run.run`, the route every caller of the
    deposition check takes."""
    from depverdict import report, run
    res = run.run(str(_write(tmp_path, [SER, LIG], [_wrong("C7")])))
    mine = [f for f in res["findings"] if f["check"] == NAME]
    assert [f["severity"] for f in mine] == ["BLOCKER"], mine
    assert report.verdict(res)["ready"] is False
