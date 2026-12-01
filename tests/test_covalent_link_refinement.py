# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A covalent link between a ligand and a polymer residue is refined with
its modifications applied.

The fixture is built here: the package's synthetic chain with a component
from the monomer library's own ideal coordinates (AIX, an opened
penicillin carrying an aldehyde carbon) bonded through that carbon to a
serine OG, declared in `_struct_conn`, with structure factors calculated
from the model. The refinement is asked to write its riding hydrogens
(`hout YES`), so what the program generated is read from its own output:
neither the hydrogen the bond replaces on the ligand (H15) nor the
serine's HG may be there, and no hydrogen of either residue may sit
within 1.5 A of the other residue's linked atom. `refmac5` given the
same model generates both.

The refinement arms need REFMAC, refmacat, AceDRG and the monomer
library's AIX; without them they report NOT RUN. The could-not-run arms
take refmacat or AceDRG away through the finders the package uses, and
the postcondition and description arms need only the monomer library.

On nothing: a model with no such link is refined by `refmac5` exactly as
before, and the record says no link was declared.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import subprocess
import sys

import gemmi
import pytest

def _library_found():
    """Whether the library these tests read can be chosen, asked the way
    the code under test asks it."""
    from depverdict.geometry import library
    try:
        library.chosen()
        return True
    except library.LibraryUnavailable:
        return False


_NEEDS_LIBRARY = pytest.mark.skipif(
    not _library_found(),
    reason="NOT RUN, not a pass: no CCP4 monomer library is installed")

from depverdict import ccp4
from depverdict.refine import covalent, refmac

HERE = pathlib.Path(__file__).resolve().parent
HOUT_YES = ["make hydrogen ALL hout YES", "refi bref ISOT", "solvent YES",
            "weight AUTO"]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_covalent_fixture", HERE / "make_covalent_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fixture(tmp_path):
    try:
        return _builder().write(tmp_path / "in")
    except LookupError as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")


def _programs_or_skip():
    missing = [p for p in ("refmac5", "refmacat", "acedrg")
               if not (ccp4.find_program(p) or shutil.which(p))]
    if missing:
        pytest.skip(f"NOT RUN, not a pass: {', '.join(missing)} not "
                    f"installed here, so the refinement cannot run")


def _hydrogens_near_the_link(path, fx):
    st = gemmi.read_structure(str(path))
    ser = st[0][fx["ser"][0]][str(fx["ser"][1])][0]
    lig = st[0][fx["ligand"][0]][str(fx["ligand"][1])][0]
    og, c = ser.find_atom("OG", "*"), lig.find_atom(fx["atom"], "*")
    near = [f"{r.name} {a.name} {a.pos.dist(other.pos):.2f}"
            for r, other in ((lig, og), (ser, c)) for a in r
            if a.element.is_hydrogen and a.pos.dist(other.pos) < 1.5]
    names = {(r.name, a.name) for r in (ser, lig) for a in r}
    return near, names


@pytest.fixture(scope="module")
def refined(tmp_path_factory):
    _programs_or_skip()
    tmp = tmp_path_factory.mktemp("covalent")
    fx = _fixture(tmp)
    res = refmac.run(fx["model"], fx["sf"], str(tmp / "out"),
                     keywords=HOUT_YES, ncyc=2)
    return fx, res


def test_the_leaving_hydrogens_are_not_generated(refined):
    fx, res = refined
    near, names = _hydrogens_near_the_link(res["xyzout"], fx)
    assert any(a.startswith("H") for _, a in names), (
        "the output carries no hydrogens at all, so this control cannot "
        "see the defect: `hout YES` did not take effect")
    assert ("SER", "HG") not in names, names
    assert ("AIX", fx["leaving_hydrogen"]) not in names, names
    assert near == [], near


def test_the_link_restraints_are_listed_by_the_program(refined):
    fx, res = refined
    log = pathlib.Path(res["log"]).read_text()
    assert "Link confirmed: id= SER-AIX atom1= A/SER 10/OG" in log, (
        [x for x in log.splitlines() if "ink" in x][:10])
    assert "Link unidentified" not in log
    assert "may be suboptimal" not in log
    rec = res["covalent_links"]
    assert rec["applied"] is True and rec["route"] == "refmacat", rec
    assert res["ran_as"].startswith("refmacat")
    (link,) = rec["links"]
    assert link["deletes"] == {"polymer": ["HG"], "ligand": ["H15"]}, link
    assert pathlib.Path(rec["restraints_prepared"]).is_file()
    assert not list(pathlib.Path(res["xyzout"]).parent.glob("*.org"))


def test_the_default_keywords_write_no_hydrogens_and_keep_the_link(
        tmp_path, refined):
    fx, _ = refined
    res = refmac.run(fx["model"], fx["sf"], str(tmp_path / "out"), ncyc=1)
    st = gemmi.read_structure(res["xyzout"])
    assert not any(a.element.is_hydrogen for ch in st[0] for r in ch
                   for a in r)
    assert res["ligands"]["preserved"] is True, res["ligands"]
    assert [(k["polymer"]["atom"], k["ligand"]["atom"])
            for k in covalent.declared_links(res["xyzout"])] == [
        ("OG", fx["atom"])]
    assert res["covalent_links"]["applied"] is True


def test_a_held_refinement_imposes_its_restraints_through_the_route(
        tmp_path, refined):
    """The protein phase holds every ligand and its linked residue. The
    harmonic restraints have to reach the program through refmacat as
    they do through refmac5, and the held atoms come back unmoved."""
    fx, _ = refined
    res = refmac.run(fx["model"], fx["sf"], str(tmp_path / "out"), ncyc=1,
                     hold_ligands=True)
    held = res["held"]
    assert held["restraints_imposed"] and held["restraints_imposed"] > 0
    assert {tuple(h[:2]) for h in held["residues"]} >= {("A", 10),
                                                         ("B", 1)}, held
    assert res["covalent_links"]["applied"] is True


def test_a_tls_restart_keeps_the_link(tmp_path, refined):
    """A model refined under TLS is restarted from its groups; the copy
    the program refines must still declare the link."""
    fx, _ = refined
    spec = importlib.util.spec_from_file_location(
        "repair", HERE / "test_tls_repair.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    from depverdict.fix import tls as fix_tls
    R.MODEL = pathlib.Path(fx["model"])
    (tmp_path / "tls").mkdir()
    src = R._expandable(R._fixture(tmp_path / "tls",
                                   program_record="U values: residual only"))
    doc = gemmi.cif.read(str(src))
    b = doc.sole_block()
    b.find_mmcif_category("_pdbx_refine_tls_group.").erase()
    g = b.init_mmcif_loop("_pdbx_refine_tls_group.", [
        "id", "refine_tls_id", "beg_auth_asym_id", "beg_auth_seq_id",
        "end_auth_asym_id", "end_auth_seq_id"])
    g.add_row(["1", "1", "A", "1", "A", "38"])
    for row in b.find("_atom_site.", ["auth_asym_id", "pdbx_tls_group_id"]):
        row[1] = "1" if row[0] == "A" else "."
    doc.write_file(str(src))
    total = fix_tls.expand_tls_into_adp(str(src), str(tmp_path / "total"))
    assert covalent.declared_links(total["output"]), (
        "the TLS fixture lost the link before the refinement")
    res = refmac.run(total["output"], fx["sf"], str(tmp_path / "out"),
                     ncyc=1)
    assert res["tls_restart"] is not None, "the restart path was not taken"
    assert res["covalent_links"] and res["covalent_links"]["applied"], res[
        "covalent_links"]


def _long_code(tmp_path, fx):
    """The fixture with its ligand under a five-character code, which
    REFMAC cannot read, and the ligand's dictionary under the same code."""
    from depverdict.refine import longcode
    d = tmp_path / "long"
    d.mkdir()
    longcode.rename_in_model(fx["model"], str(d / "model.cif"),
                             {"AIX": "A1AIX"})
    from depverdict.geometry import library
    src = pathlib.Path(library.chosen()["path"]) / "a" / "AIX.cif"
    longcode.rename_in_dictionary(str(src), str(d / "A1AIX.cif"),
                                  {"AIX": "A1AIX"})
    return str(d / "model.cif"), str(d / "A1AIX.cif")


@_NEEDS_LIBRARY
def test_a_component_rename_keeps_the_link_record(tmp_path):
    """The long-code substitution renames a component and nothing else;
    the link record names the component by code, so it is renamed with
    it rather than dropped."""
    fx = _fixture(tmp_path)
    model, _ = _long_code(tmp_path, fx)
    got = covalent.declared_links(model)
    assert [(k["polymer"]["atom"], k["ligand"]["code"], k["ligand"]["atom"])
            for k in got] == [("OG", "A1AIX", fx["atom"])], got


def test_a_long_code_ligand_is_refined_with_its_link(tmp_path, refined):
    fx, _ = refined
    model, dictionary = _long_code(tmp_path, fx)
    res = refmac.run(model, fx["sf"], str(tmp_path / "out"), ncyc=1,
                     libin=dictionary)
    assert res["component_code_substituted"]["mapping"], res[
        "component_code_substituted"]
    rec = res["covalent_links"]
    assert rec and rec["applied"] is True, rec
    out = covalent.declared_links(res["xyzout"])
    assert [(k["ligand"]["code"], k["ligand"]["atom"]) for k in out] == [
        ("A1AIX", fx["atom"])], out


def test_a_linked_ligand_no_dictionary_defines_stops_as_before(
        tmp_path, refined):
    """A ligand no dictionary defines cannot have its link described.
    refmac5 runs and stops on the component, naming it, exactly as for a
    model with no link, so the remedy put to the depositor is unchanged."""
    fx, _ = refined
    from depverdict.refine import longcode
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "model.cif"
    # A code the wwPDB reserves for depositors and never assigns.
    longcode.rename_in_model(fx["model"], str(model), {"AIX": "01"})
    assert covalent.declared_links(str(model)), "the fixture lost its link"
    with pytest.raises(refmac.RefmacFailed) as e:
        refmac.run(str(model), fx["sf"], str(tmp_path / "out"), ncyc=1)
    assert not isinstance(e.value, refmac.CovalentLinkNotApplied), e.value
    assert [x["code"] for x in e.value.no_restraint_dictionary_for] == [
        "01"], e.value.no_restraint_dictionary_for


def test_a_local_refinement_holds_through_the_route(tmp_path, refined):
    """`refine.local` supplies its own `exte harmonic` lines; on the
    refmacat route they are rewritten to the form servalcat reads, and
    the program reports imposing them."""
    fx, _ = refined
    from depverdict.refine import local
    rec = local.refine_locally(fx["model"], fx["sf"], str(tmp_path / "out"),
                               targets=[("A", 20)], ncyc=1, baseline=False)
    assert rec["restraints_imposed"] and rec["restraints_imposed"] > 0, rec
    r = rec["restrained"]
    assert r["covalent_links"]["applied"] is True
    assert not any(" first " in k for k in r["keywords"]
                   if k.lower().startswith("exte")), r["keywords"][:3]


# --------------------------------------------------------- could not run

def test_without_refmacat_nothing_is_refined(tmp_path, monkeypatch):
    from depverdict.geometry import library as _lib
    if not _lib.candidates():
        import pytest as _pt
        _pt.skip("could not run: no CCP4 monomer library is installed")
    fx = _fixture(tmp_path)
    real = ccp4.find_program
    monkeypatch.setattr(ccp4, "find_program",
                        lambda n, under=None: None if n == "refmacat"
                        else real(n, under))
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which",
                        lambda n, *a, **k: None if n == "refmacat"
                        else real_which(n, *a, **k))
    if not (ccp4.find_program("refmac5") or real_which("refmac5")):
        pytest.skip("NOT RUN, not a pass: no refmac5 here")
    out = tmp_path / "out"
    with pytest.raises(refmac.CovalentLinkNotApplied) as e:
        refmac.run(fx["model"], fx["sf"], str(out), ncyc=1)
    assert "refmacat" in str(e.value) and "could-not-run" in str(e.value)
    assert not (out / "refined.mmcif").exists()
    assert isinstance(e.value, refmac.RefmacFailed)


def test_without_acedrg_nothing_is_refined(tmp_path, monkeypatch):
    _programs_or_skip()
    fx = _fixture(tmp_path)
    from depverdict.ligand import restraints

    def absent():
        raise restraints.AceDRGNotFound("acedrg not found (test)")
    monkeypatch.setattr(restraints, "find_acedrg", absent)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_cache"))
    out = tmp_path / "out"
    with pytest.raises(refmac.CovalentLinkNotApplied) as e:
        refmac.run(fx["model"], fx["sf"], str(out), ncyc=1)
    assert "acedrg not found" in str(e.value)
    assert not (out / "refined.mmcif").exists()


# ------------------------------------------- description and postcondition

def _library_or_skip(*codes):
    from depverdict.geometry import library
    try:
        ml = covalent._monlib(codes)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    missing = [c for c in codes if c not in library.loaded_components(ml)]
    if missing:
        pytest.skip(f"NOT RUN, not a pass: the library has no {missing}")
    return ml


def _as_modelled(ml, code, drop=()):
    """The component's heavy atoms as a model carries them."""
    r = gemmi.Residue()
    r.name = code
    for a in ml.monomers[code].atoms:
        if a.is_hydrogen() or a.id in drop:
            continue
        at = gemmi.Atom()
        at.name, at.element = a.id, a.el
        r.add_atom(at)
    return r


def test_the_leaving_atoms_are_read_from_the_dictionaries():
    ml = _library_or_skip("SER", "AIX", "LYS", "CYS", "NAG")
    leave = {c: covalent._leaving(ml, c, a, _as_modelled(ml, c))[0]
             for c, a in (("SER", "OG"), ("AIX", "C15"), ("CYS", "SG"))}
    assert leave == {"SER": ["HG"], "AIX": ["H15"], "CYS": ["HG"]}, leave
    # Three hydrogens: which and how many leave is not stated.
    got, why = covalent._leaving(ml, "LYS", "NZ", _as_modelled(ml, "LYS"))
    assert got is None and "hydrogens" in why, why
    # A heavy atom the dictionary bonds to the linked atom and the model
    # does not carry is the leaving group, and the atom keeps its
    # hydrogen.
    got, why = covalent._leaving(ml, "NAG", "C1",
                                 _as_modelled(ml, "NAG", drop=("O1",)))
    assert got == ["O1"], (got, why)
    assert covalent._leaving(ml, "ZZZQ", "C1", None)[0] is None


def test_a_model_with_no_link_runs_as_before(tmp_path, monkeypatch):
    synth = HERE / "synthetic" / "synthetic.cif"
    mtz = HERE / "synthetic" / "synthetic.mtz"
    if not (synth.is_file() and mtz.is_file()):
        # Built here where an earlier arm has not built it, so this
        # control runs on a fresh clone whatever runs before it.
        built = tmp_path / "synthetic"
        subprocess.run([sys.executable, str(HERE / "make_synthetic.py"),
                        str(built)], check=True, capture_output=True)
        synth, mtz = built / "synthetic.cif", built / "synthetic.mtz"
    assert covalent.declared_links(str(synth)) == []
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: no refmac5 here")
    seen = {}

    class Stop(Exception):
        pass

    def fake_run(argv, **kw):
        seen["argv"] = list(argv)
        raise Stop()
    monkeypatch.setattr(refmac.ccp4, "run", fake_run)
    with pytest.raises(Stop):
        refmac.run(str(synth), str(mtz), str(tmp_path / "out"), ncyc=1)
    assert seen["argv"][0] == refmac.find_refmac(), seen["argv"][:2]
    assert "--keep_original_output" not in seen["argv"]
    assert "--ligand" not in seen["argv"]


def _prepared(tmp_path, fx, extra_h):
    """A prepared-restraint file as refmacat writes one, with `extra_h`
    hydrogens added on the named residues."""
    st = gemmi.read_structure(fx["model"])
    for (chain, seq, name, near) in extra_h:
        res = st[0][chain][str(seq)][0]
        p = res.find_atom(near, "*").pos
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element("H")
        a.pos = gemmi.Position(p.x + 0.5, p.y, p.z)
        res.add_atom(a)
    for ch in st[0]:
        ch.name = ch.name + "_p"
    path = tmp_path / "prepared.crd"
    st.make_mmcif_document().write_file(str(path))
    return str(path)


@_NEEDS_LIBRARY
def test_a_bond_to_a_metal_is_not_a_link_and_keeps_its_type(tmp_path):
    """A metal bond is a coordination whatever type the file gives it:
    it is not described as a covalent link, and where the program's
    output retypes it `covale` the input's type is put back."""
    fx = _fixture(tmp_path)
    st = gemmi.read_structure(fx["model"])
    st.setup_entities()
    asp = st[0]["A"]["11"][0]
    zn_res = gemmi.Residue()
    zn_res.name, zn_res.seqid, zn_res.het_flag = "ZN", gemmi.SeqId(1, " "), "H"
    zn = gemmi.Atom()
    zn.name, zn.element = "ZN", gemmi.Element("Zn")
    p = asp.find_atom("CB", "*").pos
    zn.pos, zn.occ, zn.b_iso = gemmi.Position(p.x, p.y, p.z + 2.1), 1.0, 30.0
    zn_res.add_atom(zn)
    ch = gemmi.Chain("C")
    ch.add_residue(zn_res)
    st[0].add_chain(ch)
    st.setup_entities()
    m = st[0]
    for name, kind in (("metal1", gemmi.ConnectionType.MetalC),
                       ("metal2", gemmi.ConnectionType.Covale)):
        con = gemmi.Connection()
        con.name, con.type = name, kind
        con.partner1 = gemmi.make_address(m["A"], m["A"]["11"][0],
                                          m["A"]["11"][0].find_atom("CB",
                                                                    "*"))
        con.partner2 = gemmi.make_address(m["C"], m["C"][0], m["C"][0][0])
        st.connections.append(con)
        if name == "metal1":
            path_in = tmp_path / "with_metal.cif"
            st.make_mmcif_document().write_file(str(path_in))
            st.connections.pop()
    path_out = tmp_path / "as_written.cif"
    st.make_mmcif_document().write_file(str(path_out))
    # Only the serine link is a covalent link, in either file.
    for path in (path_in, path_out):
        got = covalent.declared_links(str(path))
        assert [(k["polymer"]["atom"], k["ligand"]["code"]) for k in got] \
            == [("OG", "AIX")], got
    rec = covalent.restore_output(str(path_out), str(path_in))
    assert list(rec["connection_types"].values()) == [["covale", "metalc"]]
    back = gemmi.read_structure(str(path_out))
    kinds = sorted(str(c.type) for c in back.connections)
    assert kinds == ["ConnectionType.Covale", "ConnectionType.MetalC"], kinds


@_NEEDS_LIBRARY
def test_a_link_printed_with_an_alternate_location_is_confirmed(tmp_path):
    fx = _fixture(tmp_path)
    links = covalent.declared_links(fx["model"])
    for k in links:
        k.update({"link_id": "SER-AIX",
                  "deletes": {"polymer": ["HG"], "ligand": ["H15"]}})
    log = ("Link confirmed: id= SER-AIX atom1= A/SER 10A/OG.A "
           "atom2= B/AIX 1/C15.A image= 0 dist= 1.33 ideal= 1.33\n")
    got = covalent.verify(links, log, _prepared(tmp_path, fx, []))
    assert got["applied"] is True, got["problems"]
    other = log.replace("A/SER 10A", "A/SER 11A")
    got = covalent.verify(links, other, _prepared(tmp_path, fx, []))
    assert got["applied"] is False


def test_the_postcondition_fails_on_a_leaving_hydrogen(tmp_path):
    from depverdict.geometry import library as _lib
    if not _lib.candidates():
        import pytest as _pt
        _pt.skip("could not run: no CCP4 monomer library is installed")
    fx = _fixture(tmp_path)
    links = covalent.declared_links(fx["model"])
    for k in links:
        k.update({"link_id": "SER-AIX",
                  "deletes": {"polymer": ["HG"], "ligand": ["H15"]}})
    ok_log = ("Link confirmed: id= SER-AIX atom1= A/SER 10/OG "
              "atom2= B/AIX 1/C15 image= 0 dist= 1.33 ideal= 1.33\n")
    clean = covalent.verify(links, ok_log, _prepared(tmp_path, fx, []))
    assert clean["applied"] is True, clean
    kept = covalent.verify(links, ok_log, _prepared(
        tmp_path, fx, [("B", 1, "H15", "C15")]))
    assert kept["applied"] is False
    assert any("H15" in p for p in kept["problems"]), kept["problems"]
    unconfirmed = covalent.verify(links, "", _prepared(tmp_path, fx, []))
    assert unconfirmed["applied"] is False
    simple = covalent.verify(links, ok_log + (
        " Link unidentified (simple bond will be used): atom1= A/SER 10/OG "
        "atom2= B/AIX 1/C15 image= 0 dist= 1.33 ideal= 1.43\n"),
        _prepared(tmp_path, fx, []))
    assert simple["applied"] is False
    unread = covalent.verify(links, ok_log, None)
    assert unread["applied"] is False


def _confirmed(dist=None, ideal=1.33):
    tail = (f" image= 0 dist= {dist:.2f} ideal= {ideal:.2f}"
            if dist is not None else "")
    return ("Link confirmed: id= SER-AIX atom1= A/SER 10/OG "
            f"atom2= B/AIX 1/C15{tail}\n")


def _linked(fx, deletes):
    links = covalent.declared_links(fx["model"])
    for k in links:
        k.update({"link_id": "SER-AIX", "deletes": deletes})
    return links


def test_the_bonded_bar_is_the_one_the_state_applies_to_a_declared_link():
    from depverdict.orchestrate import state
    assert covalent.LINK_BONDED_SLACK_A == state.DECLARED_LINK_SLACK_A


@_NEEDS_LIBRARY
def test_a_confirmed_link_between_atoms_that_are_not_bonded_fails(tmp_path):
    """The program confirms a link by id whatever the two atoms' distance,
    and prints that distance on the same line. A link whose atoms are not
    bonded, in what the program was given or in what it wrote, fails."""
    fx = _fixture(tmp_path)
    links = _linked(fx, {"polymer": ["HG"], "ligand": ["H15"]})
    prepared = _prepared(tmp_path, fx, [])
    far = covalent.verify(links, _confirmed(6.0), prepared)
    assert far["applied"] is False
    assert any("6.00 A apart" in p and "1.33 A" in p
               for p in far["problems"]), far["problems"]
    st = gemmi.read_structure(fx["model"])
    og = st[0]["A"]["10"][0].find_atom("OG", "*")
    c15 = st[0]["B"]["1"][0].find_atom("C15", "*")
    bar = (og.element.covalent_r + c15.element.covalent_r
           + covalent.LINK_BONDED_SLACK_A)
    assert covalent.verify(links, _confirmed(bar + 0.03),
                           prepared)["applied"] is False
    near = covalent.verify(links, _confirmed(bar - 0.03), prepared)
    assert near["applied"] is True, near["problems"]
    # No distance on the line: read from the prepared file, which holds
    # the fixture's bond.
    bare = covalent.verify(links, _confirmed(None), prepared)
    assert bare["applied"] is True, bare["problems"]
    assert bare["links"][0]["distance_read_from"].startswith(
        "the prepared file"), bare["links"][0]
    assert abs(bare["links"][0]["distance_reported_A"] - 1.33) < 0.05
    # The written model.
    ok = covalent.verify(links, _confirmed(1.33), prepared,
                         written=fx["model"])
    assert ok["applied"] is True, ok["problems"]
    assert abs(ok["links"][0]["distance_written_A"] - 1.33) < 0.05
    for a in st[0]["B"]["1"][0]:
        a.pos = gemmi.Position(a.pos.x + 4.0, a.pos.y, a.pos.z)
    moved = tmp_path / "written_moved.cif"
    st.make_mmcif_document().write_file(str(moved))
    got = covalent.verify(links, _confirmed(1.33), prepared,
                          written=str(moved))
    assert got["applied"] is False
    assert any("the written model has the linked atoms" in p
               for p in got["problems"]), got["problems"]
    absent = covalent.verify(links, _confirmed(1.33), prepared,
                             written=str(tmp_path / "never_written.cif"))
    assert absent["applied"] is False, absent


@_NEEDS_LIBRARY
def test_a_hydrogen_within_reach_of_a_library_defined_link_fails(tmp_path):
    """A link the library defines deletes no atom by name, so the distance
    test is the only one that reaches a hydrogen left beside the link."""
    fx = _fixture(tmp_path)
    links = _linked(fx, {"polymer": None, "ligand": None})
    clean = covalent.verify(links, _confirmed(1.33),
                            _prepared(tmp_path, fx, []))
    assert clean["applied"] is True, clean["problems"]
    st = gemmi.read_structure(fx["model"])
    og = st[0]["A"]["10"][0].find_atom("OG", "*")
    h = gemmi.Atom()
    h.name, h.element = "HX1", gemmi.Element("H")
    h.pos = gemmi.Position(og.pos.x + 1.0, og.pos.y, og.pos.z)
    st[0]["B"]["1"][0].add_atom(h)
    for ch in st[0]:
        ch.name = ch.name + "_p"
    path = tmp_path / "prepared_h.crd"
    st.make_mmcif_document().write_file(str(path))
    got = covalent.verify(links, _confirmed(1.33), str(path))
    assert got["applied"] is False
    assert any("HX1 1.00" in p for p in got["problems"]), got["problems"]
