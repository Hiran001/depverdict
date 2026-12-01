#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A component identified from the name it is known by, and recoded to it.

`ligand.by_name` takes a name such as "ampicillin", finds the released
components the local Chemical Component Dictionary names so, and lets the
modelled atoms decide among them. The arms cover the four outcomes and the
ways the command line, the server and the end-to-end chain reach them:

  - an acyl-enzyme built from AIX's ideal coordinates, coded and named
    wrongly, is recoded to AIX by the name "ampicillin", with ZZ7 (whose
    one extra atom is a leaving atom at the link) ranked below it, the
    link naming the renamed atom at its old distance, and every centre
    agreeing;
  - the same with two centres reflected is recoded and reports exactly
    those two centres, which are not corrected;
  - glucose built from GLC's ideal coordinates fits several components
    named "glucose", among them the epimers GLC and BGC, and the depositor
    is asked, with each one's agreement at every centre;
  - myo-inositol named "glucose" is contained in none of them and is
    refused with the nearest listed;
  - a name the copy does not hold reports the copy and its date, never
    that the compound does not exist, and the command line exits 1;
  - a recode whose link record is left behind is refused by the editor's
    distance assertion;
  - no socket is opened, and the module imports no network library;
  - the command line and the server reach the same function with the same
    arguments, for --identify and for --end-to-end;
  - the end-to-end chain writes a recode by name before its first report
    only where the model is that stereoisomer exactly, and otherwise asks;
    a blocker the name resolves is checked again on the recoded copy, and
    a named component the name did not recode is not searched;
  - a partial match, a pair separated only by leaving atoms with no link,
    another instance left under the old code, and a dictionary copy that
    a fuller local copy outnumbers are each put to the depositor and not
    written, and the command line exits 1; a copy past the age bar is
    recorded as a warning and the recode is written;
  - a name matching more than the cap of released components is refused
    as too broad before any is compared, whole-name matches listed first;
  - a blocker at a named component that is not about its code stops the
    chain whatever the name resolves to;
  - a declared centre the model cannot judge is named with its reason;
  - the read-back refuses each kind of wrong file, and the exact rule
    refuses an InChIKey that differs where every declared centre agrees;
  - a link record naming atoms further apart than a bond is not read as
    one, a failed conversion is recorded rather than raised, and a name
    the copy does not hold states the match rule and suggests spellings.

Every fixture is built here from the dictionary's own ideal coordinates,
so no file on this machine is read and the control runs anywhere with a
dictionary. Without one, or without a component an arm needs, the arm
reports NOT RUN, which is not a pass.

Run: ./.venv/bin/python -B tests/test_ligand_by_name.py
Exit 0 every arm that could run passed, 1 one failed, 2 nothing ran.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import json
import math
import os as _os
import pathlib
import sys as _sys
import tempfile

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_ROOT))
_sys.path.insert(0, str(_ROOT / "tests"))

import gemmi                                                # noqa: E402

from cannot_run import not_run, run_script_arms             # noqa: E402


class NotRun(Exception):
    """An input this arm needs is absent, so it established nothing."""


def _bn():
    """The module under test, imported where it is used, so each arm
    fails on its own where the module is absent."""
    from depverdict.ligand import by_name
    return by_name


def _ccd(*codes):
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except ccd.CCDNotFound as exc:
        not_run(f"no local Chemical Component Dictionary: {exc}", NotRun)
    for code in codes:
        if code not in c:
            not_run(f"the dictionary here has no {code}", NotRun)
    return c


@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _tmp() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp(prefix="by_name_ctl_"))


def _copy_held_current(arm):
    """Run `arm` with the dictionary copy's age held inside the package's
    bar, so that what the arm asserts about a write does not depend on the
    day it runs. The age rule has its own arm, with the bar moved instead.
    """
    @functools.wraps(arm)
    def held():
        from depverdict.ligand import ccd
        with _patched(ccd, "_CCD_STALE_DAYS", 10 ** 6):
            return arm()
    return held


def _strings(obj):
    """Every string inside a record, keys included."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


# --------------------------------------------------------------- fixtures

def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _reflect_through_plane(p, a, b, c):
    """`p` reflected through the plane of `a`, `b`, `c`: its distance to
    each of the three is unchanged and the signed volume about it flips."""
    n = _unit(_cross(_sub(b, a), _sub(c, a)))
    d = sum(n[i] * (p[i] - a[i]) for i in range(3))
    return [p[i] - 2 * d * n[i] for i in range(3)]


def _scrambled(names, elements):
    """Each name moved to the next atom of the same element, cyclically.

    The names stay dictionary-like and land on the wrong atoms, which is
    the case a recode by name has to rename through, not around.
    """
    by_el = {}
    for n, e in zip(names, elements):
        by_el.setdefault(e, []).append(n)
    out = {}
    for e, ns in by_el.items():
        ordered = sorted(ns, key=lambda s: (len(s), s))
        for i, n in enumerate(ordered):
            out[n] = ordered[(i + 1) % len(ordered)]
    return out


def _branch(comp, centre, via):
    """Every atom, hydrogens included, reached from `via` without `centre`."""
    adj = {}
    for b in comp.bonds:
        adj.setdefault(b.a, set()).add(b.b)
        adj.setdefault(b.b, set()).add(b.a)
    seen, todo = {via}, [via]
    while todo:
        for n in adj.get(todo.pop(), ()):
            if n != centre and n not in seen:
                seen.add(n)
                todo.append(n)
    assert centre not in seen, f"{via} is in a ring through {centre}"
    return seen


def _component_model(path, source, *, as_code, reflect=(), serine_at=None,
                     scramble=True, drop=(), hydrogens=False, pdb=False):
    """One component at A/301 from `source`'s ideal coordinates.

    `drop` names heavy atoms left out of the model. `hydrogens` writes the
    dictionary's hydrogens under their own names, less the one a serine
    link replaces. `pdb` writes PDB format instead of mmCIF.

    `as_code` is the code the residue is written under. `reflect` is a
    list of `(centre, substituent)`: the substituent's branch is reflected
    through the plane of the centre and its two other heavy neighbours,
    which keeps every bond length and inverts that centre alone.
    `serine_at` names the atom a serine OG at A/70 is bonded to, 1.334 A
    along that atom's hydrogen, with a `_struct_conn` covalent row naming
    both. Returns the path and the name map applied.
    """
    c = _ccd(source)
    comp = c.get(source)
    from depverdict.ligand import graph as gr
    ref = gr.graph_from_component(comp)
    adj = ref.adjacency()
    xyz = {a.name: [a.x, a.y, a.z] for a in comp.atoms if a.x is not None}
    heavy = [a for a in comp.atoms if a.element != "H"
             and a.name not in drop]
    for centre, via in reflect:
        i = ref.names.index(centre)
        rest = [ref.names[j] for j in sorted(adj[i]) if ref.names[j] != via]
        assert len(rest) == 2 and via in {ref.names[j] for j in adj[i]}, \
            (centre, via)
        plane = [xyz[centre], xyz[rest[0]], xyz[rest[1]]]
        for n in _branch(comp, centre, via):
            xyz[n] = _reflect_through_plane(xyz[n], *plane)
    rename = (_scrambled([a.name for a in heavy],
                         [a.element for a in heavy]) if scramble else
              {a.name: a.name for a in heavy})
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    if serine_at:
        hyd = next(b.b if b.a == serine_at else b.a for b in comp.bonds
                   if serine_at in (b.a, b.b)
                   and comp.element_of(b.b if b.a == serine_at else b.a)
                   == "H")
        u = _unit(_sub(xyz[hyd], xyz[serine_at]))
        og = [xyz[serine_at][i] + 1.334 * u[i] for i in range(3)]
        p = _unit(_cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9
                         else [1.0, 0.0, 0.0]))
        q = _unit(_cross(u, p))
        ang = math.radians(70.0)
        d1 = [u[i] * math.cos(ang) + p[i] * math.sin(ang) for i in range(3)]
        cb = [og[i] + 1.42 * d1[i] for i in range(3)]
        d2 = [d1[i] * math.cos(ang) + q[i] * math.sin(ang) for i in range(3)]
        ca = [cb[i] + 1.53 * d2[i] for i in range(3)]
        ser = gemmi.Residue()
        ser.name, ser.seqid, ser.het_flag = "SER", gemmi.SeqId("70"), "A"
        for nm, el, pos in (("N", "N", [ca[0] + 1.0, ca[1] + 1.0, ca[2]]),
                            ("CA", "C", ca), ("CB", "C", cb),
                            ("OG", "O", og),
                            ("C", "C", [ca[0] + 1.0, ca[1] - 1.0, ca[2]]),
                            ("O", "O", [ca[0] + 1.6, ca[1] - 1.6, ca[2]])):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(el)
            a.pos, a.occ, a.b_iso = gemmi.Position(*pos), 1.0, 20.0
            ser.add_atom(a)
        ch.add_residue(ser)
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = as_code, gemmi.SeqId("301"), "H"
    riders = ([a for a in comp.atoms if a.element == "H"
               and not (serine_at and a.name == hyd)
               and a.name in xyz] if hydrogens else [])
    for at in heavy + riders:
        a = gemmi.Atom()
        a.name = rename.get(at.name, at.name)
        a.element = gemmi.Element(at.element)
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz[at.name]), 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.assign_label_seq_id()
    if serine_at:
        con = gemmi.Connection()
        con.name, con.type = "covale1", gemmi.ConnectionType.Covale
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"), as_code,
                                         rename[serine_at])
        con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("70"), "SER", "OG")
        st.connections.append(con)
    path.parent.mkdir(parents=True, exist_ok=True)
    if pdb:
        st.write_pdb(str(path))
    else:
        st.make_mmcif_document().write_file(str(path))
    return path, rename


#: The two centres the inverted arm reflects, each through a terminal
#: branch so that no ring atom moves: the amine at C4 and the carboxylate
#: at C12.
REFLECTED = (("C4", "N2"), ("C12", "C2"))


def _acyl_enzyme(tmp, reflect=(), **kw):
    """The open form of ampicillin, AIX, bonded through C15 to a serine OG,
    written under the code AMP with every name on the wrong atom."""
    _ccd("AIX", "AIC", "ZZ7")
    name = "model.pdb" if kw.get("pdb") else "model.cif"
    return _component_model(tmp / "in" / name, "AIX", as_code="AMP",
                            reflect=reflect, serine_at="C15", **kw)


def _two_instances(tmp):
    """The acyl-enzyme twice, as chains A and B, each instance under AMP
    with its own serine link and its own label_asym_id."""
    model, rename = _acyl_enzyme(tmp)
    st = gemmi.read_structure(str(model))
    b = st[0]["A"].clone()
    b.name = "B"
    for res in b:
        for at in res:
            at.pos = gemmi.Position(at.pos.x + 30, at.pos.y, at.pos.z)
    st[0].add_chain(b)
    con = st.connections[0]
    c2 = gemmi.Connection()
    c2.name, c2.type = "covale2", con.type
    c2.partner1 = gemmi.AtomAddress("B", gemmi.SeqId("301"), "AMP",
                                    con.partner1.atom_name)
    c2.partner2 = gemmi.AtomAddress("B", gemmi.SeqId("70"), "SER", "OG")
    st.connections.append(c2)
    for res in st[0]["B"]:
        res.subchain = "B" + res.subchain[1:] if res.subchain else "Bx"
    st.setup_entities()
    st.assign_label_seq_id()
    p = tmp / "two" / "model.cif"
    p.parent.mkdir(parents=True)
    st.make_mmcif_document().write_file(str(p))
    subchains = {r.subchain for ch in st[0] for r in ch if r.name == "AMP"}
    assert len(subchains) == 2, subchains
    return p


def _hand_by_name(path, code):
    """The verdict at each declared centre, reading the file's own names
    against `code`, by the package's chirality instrument."""
    from depverdict.ligand import graph as gr
    comp = _ccd(code).get(code)
    st = gemmi.read_structure(str(path))
    res = next(r for ch in st[0] for r in ch if r.seqid.num == 301)
    rows, _cov = gr.chirality_rows(gr.graph_from_residue(res), comp,
                                   comp.ideal_coords())
    return {r["atom"]: r["verdict"] for r in rows}


def _link(path):
    st = gemmi.read_structure(str(path))
    out = []
    for con in st.connections:
        a = st[0].find_cra(con.partner1).atom
        b = st[0].find_cra(con.partner2).atom
        out.append((con.partner1.res_id.name, con.partner1.atom_name,
                    con.partner2.atom_name,
                    round(a.pos.dist(b.pos), 3) if a and b else None))
    return out


def _row(result, where="A/301"):
    rows = [r for r in result["components"] if r["where"] == where]
    assert len(rows) == 1, result["components"]
    return rows[0]


# ------------------------------------------------------------------- arms

@_copy_held_current
def test_a_name_recodes_the_acyl_enzyme_and_every_centre_agrees():
    bn = _bn()
    tmp = _tmp()
    model, rename = _acyl_enzyme(tmp)
    # The premise: the coordinates are AIX at every centre under AIX's
    # names, the file says AMP with names on the wrong atoms, and the
    # link is a bond.
    assert sum(1 for k, v in rename.items() if k != v) >= 20, rename
    assert _link(model) == [("AMP", rename["C15"], "OG", 1.334)], \
        _link(model)
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    cands = {c["code"]: c for c in row["candidates"]}
    assert set(cands) >= {"AIX", "AIC", "ZZ7"}, sorted(cands)
    assert cands["AIX"]["form"] == "complete", cands["AIX"]
    assert cands["ZZ7"]["form"] == "complete_but_for_the_link", cands["ZZ7"]
    assert cands["ZZ7"]["not_modelled"] == ["OXT"], cands["ZZ7"]
    assert cands["AIC"]["contains"] is False, cands["AIC"]
    assert row["dictionary"]["path"] and row["dictionary"]["newest_revision"]
    # Written, and read back from the written file.
    out = pathlib.Path(got["written"])
    assert out.is_file() and out.parent == tmp / "out", got["written"]
    assert got["recoded"] == [{"where": "A/301", "name": "ampicillin",
                               "from": "AMP", "to": "AIX"}], got["recoded"]
    st = gemmi.read_structure(str(out))
    res = next(r for ch in st[0] for r in ch if r.seqid.num == 301)
    comp = _ccd("AIX").get("AIX")
    assert res.name == "AIX"
    assert sorted(a.name for a in res) == sorted(comp.heavy_atom_names)
    assert _link(out) == [("AIX", "C15", "OG", 1.334)], _link(out)
    hand = row["hand"]
    assert hand["agree_at"] == ["C12", "C13", "C14", "C4"], hand
    assert hand["differ_at"] == [] and hand["planar_at"] == [], hand
    assert [lk["distance_after"] for lk in hand["links"]] == [1.334], hand
    assert _hand_by_name(out, "AIX") == {c: "AGREES" for c in
                                         ("C4", "C12", "C13", "C14")}
    blk = gemmi.cif.read(str(out)).sole_block()
    declared = {gemmi.cif.as_string(v)
                for v in blk.find_values("_chem_comp.id")}
    assert "AIX" in declared and "AMP" not in declared, declared
    assert "for_the_depositor" not in row, row
    assert bn.status(got) == 0
    # The input is untouched.
    assert gemmi.read_structure(str(model))[0]["A"][1].name == "AMP"


@_copy_held_current
def test_two_reflected_centres_are_reported_and_not_corrected():
    bn = _bn()
    tmp = _tmp()
    model, rename = _acyl_enzyme(tmp, reflect=REFLECTED)
    # The premise, read with AIX's names restored: exactly C4 and C12
    # are inverted, so the reflection did what the fixture says.
    back = {v: k for k, v in rename.items()}
    st = gemmi.read_structure(str(model))
    for ch in st[0]:
        for r in ch:
            if r.name == "AMP":
                for a in r:
                    a.name = back[a.name]
                r.name = "AIX"
    plain = tmp / "premise" / "aix_named.cif"
    plain.parent.mkdir(parents=True)
    st.make_mmcif_document().write_file(str(plain))
    verdicts = _hand_by_name(plain, "AIX")
    assert sorted(k for k, v in verdicts.items() if v == "INVERTED") == \
        ["C12", "C4"], verdicts
    from depverdict.ligand import graph as gr
    res = next(r for ch in gemmi.read_structure(str(plain))[0] for r in ch
               if r.name == "AIX")
    assert gr.compare_by_graph(
        gr.graph_from_residue(res),
        gr.graph_from_component(_ccd("AIX").get("AIX")))["complete"], \
        "the reflection changed the perceived bonds"
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    assert row["hand"]["differ_at"] == ["C12", "C4"], row["hand"]
    assert row["hand"]["agree_at"] == ["C13", "C14"], row["hand"]
    assert "C12" in row["for_the_depositor"] \
        and "C4" in row["for_the_depositor"], row
    # Recoded and NOT corrected: no atom moved, so the written file is
    # still inverted at exactly those two.
    out = pathlib.Path(got["written"])
    after = _hand_by_name(out, "AIX")
    assert sorted(k for k, v in after.items() if v == "INVERTED") == \
        ["C12", "C4"], after
    # Atoms its own connectivity cannot tell apart (the phenyl's ortho
    # pair, the gem-dimethyl, the carboxylate oxygens) may exchange names,
    # so "no atom moved" is asserted on the set of positions.
    def where_atoms_are(p):
        return sorted(tuple(round(c, 3) for c in a.pos.tolist())
                      for a in gemmi.read_structure(str(p))[0]["A"][1])
    assert where_atoms_are(model) == where_atoms_are(out)


def test_two_epimers_that_both_fit_are_put_to_the_depositor():
    bn = _bn()
    _ccd("GLC", "BGC")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "GLC",
                                as_code="UNL")
    # "glucose" names more released components than the cap, which
    # refuses it as too broad (its own arm). This arm is about the
    # outcomes past the cap, so the cap is lifted for it.
    with _patched(bn, "NAME_CANDIDATE_CAP", 10 ** 6):
        got = bn.run(str(model), {"A/301": "glucose"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    tied = {t["code"]: t for t in row["tied"]}
    assert {"GLC", "BGC"} <= set(tied), sorted(tied)
    # Released components only. The copy names obsolete components
    # "glucose" too, and none of them is a candidate.
    held = {x["code"] for x in row["named_but_not_released"]}
    if not held:
        not_run("this dictionary copy names no unreleased component "
                "'glucose', so the released-only rule is not exercised "
                "here", NotRun)
    assert not held & {c["code"] for c in row["candidates"]}, held
    assert tied["GLC"]["hand"]["differ_at"] == [], tied["GLC"]
    assert tied["BGC"]["hand"]["differ_at"] == ["C1"], tied["BGC"]
    assert got["written"] is None and got["recoded"] == []
    assert not (tmp / "out").exists() or not list((tmp / "out").rglob("*"))
    assert "GLC" in row["for_the_depositor"] \
        and "BGC" in row["for_the_depositor"]
    # A component that only CONTAINS the skeleton ranks below the tie.
    below = [c for c in row["candidates"] if c.get("contains")
             and c["form"] == "partial"]
    assert below and all("ranked_below_because" in c for c in below)
    assert bn.status(got) == 1


def test_a_skeleton_no_candidate_contains_is_refused_with_the_nearest():
    bn = _bn()
    _ccd("INS", "GLC")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "INS",
                                as_code="UNL")
    # "glucose" names more released components than the cap, which
    # refuses it as too broad (its own arm). This arm is about the
    # outcomes past the cap, so the cap is lifted for it.
    with _patched(bn, "NAME_CANDIDATE_CAP", 10 ** 6):
        got = bn.run(str(model), {"A/301": "glucose"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.NONE_FITS, row.get("reading")
    assert row["candidates_named"] > 0
    assert all(c.get("contains") is False for c in row["candidates"])
    assert row["nearest"] and len(row["nearest"]) <= bn.NEAREST_LISTED
    first = row["nearest"][0]
    assert first["shared_atom_environments"] > 0, first
    assert f"{len(row['candidates'])} candidate(s) measured" in \
        row["nearest_measure"], row["nearest_measure"]
    assert "not any component this dictionary copy" in row["reading"]
    assert got["written"] is None and bn.status(got) == 1


def test_an_unknown_name_reports_the_copy_and_its_date():
    bn = _bn()
    c = _ccd("AIX")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    name = "qqzx no such ligand name"
    got = bn.run(str(model), {"A/301": name}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.NAME_NOT_FOUND, row
    bd = c.build_date()
    assert str(c.path) in row["reading"], row["reading"]
    assert bd["date"] and bd["date"] in row["reading"], row["reading"]
    # Every string the record carries and every line printed for a
    # person, not the reading alone. The copy's own date record is the
    # dictionary module's text about the copy, which states that a code
    # released later reads like one that does not exist, and is left out.
    said_here = {k: v for k, v in row.items() if k != "dictionary"}
    for text in list(_strings(said_here)) + bn.describe(got):
        for said in ("does not exist", "nonexistent", "no such compound"):
            assert said not in text.lower(), text
    assert str(c.path) in row["for_the_depositor"], row["for_the_depositor"]
    assert got["written"] is None and bn.status(got) == 1
    from depverdict import cli
    with contextlib.redirect_stdout(open(_os.devnull, "w")):
        code = cli.main([str(model), "--identify", "--ligand-name",
                         f"A/301={name}", "--json"])
    assert code == 1, code


@_copy_held_current
def test_a_link_left_behind_is_refused_by_the_distance_assertion():
    bn = _bn()
    from depverdict.ligand import edit
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    with _patched(edit, "_sync_struct_conn_atoms", lambda block, ren: []):
        got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS, row
    why = row["recode"]["not_written_because"]
    assert "1.334 A apart before" in why, why
    assert got["written"] is None and bn.status(got) == 1
    assert not list((tmp / "out").glob("*.cif")) \
        if (tmp / "out").exists() else True


@_copy_held_current
def test_the_read_back_refuses_a_file_the_editor_let_through():
    """The postcondition is read from the written file, not from the call.

    With the editor's link synchronisation and its distance assertion
    both disabled, the editor writes a file whose link names the atom that
    now carries the old name. Only the read-back can refuse it.
    """
    bn = _bn()
    from depverdict.ligand import edit
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    with _patched(edit, "_sync_struct_conn_atoms", lambda block, ren: []), \
            _patched(edit, "_assert_links_name_the_same_atoms",
                     lambda before, after, reshaped: []):
        got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert got["written"] is None, got["written"]
    assert got["working_model"] == str(model)
    bad = got["written_and_failed_its_postconditions"]
    assert pathlib.Path(bad).is_file(), bad
    why = row["recode"]["not_written_because"]
    assert "failed its read-back" in why, why
    # Both of the read-back's link checks fire: the record names a
    # different atom, and that atom is not at the bonded distance.
    assert "where the rename gave" in why, why
    assert "link covale1 was 1.334 A and is" in why, why
    assert bn.status(got) == 1


def test_no_socket_is_opened_and_no_network_library_is_imported():
    bn = _bn()
    import socket
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    tried = []

    def refuse(*a, **k):
        tried.append(a[:1])
        raise OSError("a socket was asked for")
    with _patched(socket.socket, "connect", refuse), \
            _patched(socket, "create_connection", refuse), \
            _patched(socket, "getaddrinfo", refuse):
        got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    assert tried == [], tried
    assert _row(got)["outcome"] == bn.ONE_FITS
    # The modules the route runs: the search, the comparison, the hand,
    # the editor and the identification it hands on to.
    net = {"socket", "urllib", "http", "requests", "ftplib", "ssl",
           "httpx", "aiohttp"}
    here = pathlib.Path(bn.__file__).parent
    for mod in ("by_name", "ccd", "stereo", "graph", "edit", "identify"):
        src = (here / f"{mod}.py").read_text()
        imported = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and \
                    node.level == 0:
                imported.add(node.module.split(".")[0])
        assert not (imported & net), (mod, imported & net)


def test_the_command_line_and_the_server_reach_the_same_function():
    bn = _bn()
    try:
        from depverdict import server
    except Exception as exc:                                  # noqa: BLE001
        not_run(f"the server module could not be imported: {exc}", NotRun)
    from depverdict import cli
    from depverdict import endtoend as E
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    seen = []

    def record(*a, **k):
        seen.append((a, k))
        return {"proposals": [], "undecided": [], "stereochemistry": [],
                "by_name": {"components": []},
                "what_this_does_not_establish": ""}
    name = "(2R,4S)-2-x,5,5-dimethyl"
    where = str(tmp / "identified_here")
    with _patched(bn, "identify_with_names", record):
        with contextlib.redirect_stdout(open(_os.devnull, "w")):
            cli.main([str(model), "--identify", "--json",
                      "--ligand-name", f"A/301={name}",
                      "--ligand-identity", "B/9=TAR", "--out-dir", where])
        server.identify_components(str(model), out_dir=where,
                                   ligand_identity="B/9=TAR",
                                   ligand_name=f"A/301={name}")
    assert len(seen) == 2, seen
    # The whole call, positional arguments included: the output directory
    # travels positionally, and a transport that drops it writes nothing.
    assert seen[0] == seen[1], seen
    assert seen[0][0][1] == where, seen[0]
    assert seen[0][1]["names"] == {"A/301": name}, seen[0]

    chained = []

    def chain(*a, **k):
        chained.append(k.get("ligand_name"))
        raise E.ChainRefused("recorded")
    with _patched(E, "chain", chain):
        with contextlib.redirect_stdout(open(_os.devnull, "w")), \
                contextlib.redirect_stderr(open(_os.devnull, "w")):
            cli.main([str(model), "--end-to-end", "--sf", str(model),
                      "--out-dir", str(tmp / "e2e"),
                      "--ligand-name", f"A/301={name}"])
        server.end_to_end(str(model), str(tmp / "e2e2"),
                          structure_factors=str(model),
                          ligand_name=f"A/301={name}")
    assert chained == [{"A/301": name}, {"A/301": name}], chained
    # And unpatched, the two transports return one record.
    with contextlib.redirect_stdout(open(_os.devnull, "w")) as _:
        pass
    a = bn.identify_with_names(str(model), None,
                               names={"A/301": "ampicillin"})
    b = json.loads(server.identify_components(str(model),
                                              ligand_name="A/301=ampicillin"))
    ka = [(r["where"], r["outcome"], r.get("code"))
          for r in a["by_name"]["components"]]
    kb = [(r["where"], r["outcome"], r.get("code"))
          for r in b["by_name"]["components"]]
    assert ka == kb == [("A/301", bn.ONE_FITS, "AIX")], (ka, kb)
    # The named component is left to the name and not searched.
    assert [x["chain"] + "/" + str(x["seqid"]) for x in
            b["read_elsewhere"]] == ["A/301"], b["read_elsewhere"]


def test_a_server_name_carrying_commas_is_one_name():
    bn = _bn()
    got = bn.assignments("A/301=(2R,4S)-2-x,5,5-dimethyl, B/12=glucose")
    assert got == {"A/301": "(2R,4S)-2-x,5,5-dimethyl",
                   "B/12": "glucose"}, got
    assert bn.assignments(["A/301=ampicillin"]) == {"A/301": "ampicillin"}
    for bad in (["A301=ampicillin"], ["A/301="], ["A/301=x", "A/301=y"]):
        try:
            bn.assignments(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")


# ------------------------------------------------------- the chain's route

_REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="test" PDB-resolution="1.80" clashscore="5.00"
         percent-rota-outliers="2.00" percent-RSRZ-outliers="9.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"
         DataCompleteness="99.0"/>
</wwPDB-validation-information>
"""


def _chain_with_boundaries_replaced(tmp, model, **kw):
    """The chain run with the transfer, the deposition check, the input
    conversion and the loop replaced, so nothing is sent or refined."""
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    from depverdict.orchestrate import driver as D
    seen = {"sent": [], "loop_kwargs": None}

    def fetch(m, out_dir, **k):
        seen["sent"].append(str(m))
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "report.xml").write_text(_REPORT)
        return {"report_xml": str(od / "report.xml"), "sent": {"model": m}}

    def run(m, *a, **k):
        seen["loop_kwargs"] = dict(k)
        return {"stop_reason": "routes_exhausted", "stop_detail": "",
                "cycles_run": 0, "cycles_accepted": 0,
                "model_changed": False, "model_out": str(m),
                "questions_for_the_depositor": []}
    clean = {"findings": [], "counts": {}, "inputs_intact": True,
             "model": "in.cif", "structure_factors": "", "notes": [],
             "integrity": {"intact": True}}
    sf = tmp / "in" / "data.cif"
    sf.write_text("data_r\n_refln.index_h 1\n")
    with _patched(FR, "fetch", fetch), \
            _patched(FR, "prepare_inputs",
                     lambda m, s=None, out_dir=None: {
                         "model": str(m), "structure_factors": str(s),
                         "notes": []}), \
            _patched(E.run_mod, "run", lambda *a, **k: clean), \
            _patched(D, "run", run):
        out = E.chain(str(model), str(tmp / "run"),
                      structure_factors=str(sf),
                      **{FR.CONSENT_ARG: True}, **kw)
    return out, seen


@_copy_held_current
def test_the_chain_recodes_by_name_before_the_baseline_when_exact_or_hand_owed():
    """The chain writes a recode by name under the exact rule, and under
    the hand-owed rule where only the hand at declared centres differs;
    a component missing one of its atoms is not recoded."""
    _bn()
    try:
        import rdkit                                         # noqa: F401
    except ImportError:
        not_run("RDKit is absent, and the exact-stereoisomer test needs "
                "it", NotRun)
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    out, seen = _chain_with_boundaries_replaced(
        tmp, model, ligand_name={"A/301": "ampicillin"})
    byname = out["identification"]["by_name"]
    assert byname["recoded"] == [{"where": "A/301", "name": "ampicillin",
                                  "from": "AMP", "to": "AIX"}], byname
    sent = seen["sent"][0]
    assert sent == byname["written"] != str(model), (sent, byname)
    res = next(r for ch in gemmi.read_structure(sent)[0] for r in ch
               if r.seqid.num == 301)
    assert res.name == "AIX"
    assert seen["loop_kwargs"]["ligand_identity"] == {"A/301": "AIX"}, \
        seen["loop_kwargs"]
    steps = out["steps"]
    i_name = next(i for i, s in enumerate(steps)
                  if s.startswith("identify by name"))
    i_base = next(i for i, s in enumerate(steps)
                  if s.startswith("fetch_before"))
    assert i_name < i_base, steps

    # Two centres reflected: the model is AIX but for the hand at C4 and
    # C12. The code and the names are written, the two centres are owed
    # to the loop's hand correction, and the identity reaches the loop.
    tmp2 = _tmp()
    inv, _ = _acyl_enzyme(tmp2, reflect=REFLECTED)
    out2, seen2 = _chain_with_boundaries_replaced(
        tmp2, inv, ligand_name={"A/301": "ampicillin"})
    byname2 = out2["identification"]["by_name"]
    row = _row(byname2)
    assert row["outcome"] == "one_fits" and row["code"] == "AIX", row
    assert byname2["written"], row["recode"]
    assert byname2["recoded"] == [{"where": "A/301", "name": "ampicillin",
                                   "from": "AMP", "to": "AIX",
                                   "hand_owed": ["C12", "C4"]}], byname2
    assert row["recode"]["written_under"] == \
        _bn().HAND_OWED_RULE, row["recode"]
    assert "for_the_depositor" in row
    assert seen2["sent"][0] == byname2["written"] != str(inv)
    assert seen2["loop_kwargs"]["ligand_identity"] == {"A/301": "AIX"}
    assert any("hand owed at C12, C4" in x for x in out2["steps"]), \
        out2["steps"]

    # A heavy atom of the component not modelled: neither rule writes it.
    tmp3 = _tmp()
    part, _ = _acyl_enzyme(tmp3, drop=("C16",))
    out3, seen3 = _chain_with_boundaries_replaced(
        tmp3, part, ligand_name={"A/301": "ampicillin"})
    assert out3["identification"]["by_name"]["written"] is None
    assert seen3["sent"][0] == str(part)
    assert "A/301" not in (seen3["loop_kwargs"]["ligand_identity"] or {})


def test_the_chain_refuses_a_component_named_twice():
    _bn()
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    try:
        E.chain(str(model), str(tmp / "run"), structure_factors=str(model),
                ligand_identity={"A/301": "AIX"},
                ligand_name={"A/301": "ampicillin"},
                **{FR.CONSENT_ARG: True})
    except E.ChainRefused as exc:
        assert "A/301" in str(exc) and "Nothing has run" in str(exc), exc
    else:
        raise AssertionError("a component named by code and by name ran")
    assert not (tmp / "run").exists()


# ------------------------------------------- the chain through its real check

def _chain_through_the_real_check(tmp, model, **kw):
    """The chain with the transfer, the input conversion and the loop
    replaced, and the deposition check REAL.

    The fixture carries no real reflections, so the check reports
    `data.structure_factors_supplied`; that one finding is taken out of
    each check's output, exactly once, and every other finding is the
    check's own. Sockets are refused and counted.
    """
    import socket
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    from depverdict.orchestrate import driver as D
    seen = {"sent": [], "loop_kwargs": None, "checked": [], "sockets": []}
    real = E.run_mod.run

    def check(m, *a, **k):
        r = real(m, *a, **k)
        drop = [f for f in r.get("findings", [])
                if f.get("check") == "data.structure_factors_supplied"]
        assert len(drop) == 1, [f.get("check") for f in r["findings"]]
        r["findings"] = [f for f in r["findings"] if f not in drop]
        r["counts"] = dict(r.get("counts") or {})
        r["counts"]["BLOCKER"] = r["counts"].get("BLOCKER", 0) - 1
        seen["checked"].append(str(m))
        return r

    def refuse(*a, **k):
        seen["sockets"].append(a[:1])
        raise OSError("a socket was asked for")

    def fetch(m, out_dir, **k):
        seen["sent"].append(str(m))
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "report.xml").write_text(_REPORT)
        return {"report_xml": str(od / "report.xml"), "sent": {"model": m}}

    def run(m, *a, **k):
        seen["loop_kwargs"] = dict(k)
        return {"stop_reason": "routes_exhausted", "stop_detail": "",
                "cycles_run": 0, "cycles_accepted": 0,
                "model_changed": False, "model_out": str(m),
                "questions_for_the_depositor": []}
    sf = tmp / "in" / "data.cif"
    sf.write_text("data_r\n_refln.index_h 1\n")
    with _patched(FR, "fetch", fetch), \
            _patched(FR, "prepare_inputs",
                     lambda m, s=None, out_dir=None: {
                         "model": str(m), "structure_factors": str(s),
                         "notes": []}), \
            _patched(E.run_mod, "run", check), _patched(D, "run", run), \
            _patched(socket.socket, "connect", refuse), \
            _patched(socket, "create_connection", refuse), \
            _patched(socket, "getaddrinfo", refuse):
        out = E.chain(str(model), str(tmp / "run"),
                      structure_factors=str(sf),
                      **{FR.CONSENT_ARG: True}, **kw)
    return out, seen


def _need_rdkit(why):
    try:
        import rdkit                                         # noqa: F401
    except ImportError:
        not_run(f"RDKit is absent, and {why}", NotRun)


@_copy_held_current
def test_the_chain_resolves_a_name_past_the_blocker_it_addresses():
    bn = _bn()
    from depverdict import endtoend as E
    _need_rdkit("the exact-stereoisomer test needs it")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    out, seen = _chain_through_the_real_check(
        tmp, model, ligand_name={"A/301": "ampicillin"})
    assert seen["sockets"] == [], seen["sockets"]
    # The premise: the model as supplied carries the blocker a wrong code
    # causes, and nothing else blocks.
    dc = out["deposition_check"]
    assert dc["blockers"] >= 1, dc
    at = dc["blockers_at_named_components"]
    assert at["all"] and any(x.startswith("ligand.atom_names: A/AMP301:")
                             for x in at["at_named"]), at
    after = out["deposition_check_after_the_name"]
    byname = out["identification"]["by_name"]
    assert after["blockers"] == 0 and after["model"] == byname["written"], \
        after
    assert byname["recoded"] == [{"where": "A/301", "name": "ampicillin",
                                  "from": "AMP", "to": "AIX"}], byname
    assert seen["checked"] == [str(model), byname["written"]], seen
    assert out["verdict"] != E.BLOCKED, out.get("why")
    sent = seen["sent"][0]
    assert sent == byname["written"], (sent, byname["written"])
    res = next(r for ch in gemmi.read_structure(sent)[0] for r in ch
               if r.seqid.num == 301)
    assert res.name == "AIX"
    assert seen["loop_kwargs"]["ligand_identity"] == {"A/301": "AIX"}
    # A name that does not clear the blocker stops the chain as any
    # blocker does, with the name's record and its question. A component
    # missing one of its heavy atoms is not recoded by either rule.
    tmp2 = _tmp()
    part, _ = _acyl_enzyme(tmp2, drop=("C16",))
    out2, seen2 = _chain_through_the_real_check(
        tmp2, part, ligand_name={"A/301": "ampicillin"})
    assert out2["verdict"] == E.BLOCKED, out2.get("verdict")
    assert seen2["sent"] == [] and seen2["sockets"] == [], seen2
    assert seen2["checked"] == [str(part)], seen2["checked"]
    row = _row(out2["identification"]["by_name"])
    assert row["outcome"] == bn.ONE_FITS and row.get("for_the_depositor")
    assert "did not clear them" in out2["why"], out2["why"]
    # A component that is the named one but for its hand at two centres
    # is recoded under the hand-owed rule, so the code finding clears and
    # the chain continues; the loop's hand correction owns the centres.
    tmp3 = _tmp()
    inv, _ = _acyl_enzyme(tmp3, reflect=REFLECTED)
    out3, seen3 = _chain_through_the_real_check(
        tmp3, inv, ligand_name={"A/301": "ampicillin"})
    byname3 = out3["identification"]["by_name"]
    assert out3["verdict"] != E.BLOCKED, out3.get("why")
    assert out3["deposition_check_after_the_name"]["blockers"] == 0
    assert byname3["recoded"][0]["hand_owed"] == ["C12", "C4"], byname3
    assert seen3["loop_kwargs"]["ligand_identity"] == {"A/301": "AIX"}


@_copy_held_current
def test_a_name_the_chain_did_not_apply_is_not_searched():
    bn = _bn()
    _need_rdkit("the identification that could recode needs it")
    _ccd("GAL", "BGC", "GLC")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "GAL",
                                as_code="BGC")
    # "glucose" names more released components than the cap, which
    # refuses it as too broad (its own arm). This arm is about the
    # outcomes past the cap, so the cap is lifted for it.
    with _patched(bn, "NAME_CANDIDATE_CAP", 10 ** 6):
        out, seen = _chain_with_boundaries_replaced(
            tmp, model, ligand_name={"A/301": "glucose"})
    row = _row(out["identification"]["by_name"])
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    ident = out["identification"]
    assert ident["recoded"] == [], ident["recoded"]
    assert [f"{x['chain']}/{x['seqid']}" for x in
            ident["read_elsewhere"]] == ["A/301"], ident["read_elsewhere"]
    res = next(r for ch in gemmi.read_structure(seen["sent"][0])[0]
               for r in ch if r.seqid.num == 301)
    assert res.name == "BGC", res.name


def _pnn_named_ampicillin(bn):
    _ccd("PNN", "AIC")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "PNN",
                                as_code="UNL")
    return tmp, bn.run(str(model), {"A/301": "ampicillin"},
                       str(tmp / "out"))


@_copy_held_current
def test_a_partial_match_is_put_to_the_depositor_and_not_written():
    bn = _bn()
    tmp, got = _pnn_named_ampicillin(bn)
    row = _row(got)
    # Penicillin G's atoms are ampicillin's less the amine N2.
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIC", \
        row.get("reading")
    assert row["chosen"]["form"] == "partial", row["chosen"]["form"]
    assert row["chosen"]["absent"]["other"] == ["N2"], row["chosen"]
    assert got["written"] is None, got["written"]
    assert row["recode"]["writable"] is False, row["recode"]
    assert "not modelled" in row["recode"]["why"], row["recode"]
    assert "N2" in row["for_the_depositor"], row.get("for_the_depositor")
    assert bn.status(got) == 1
    assert any("not modelled: N2" in ln for ln in bn.describe(got)), \
        bn.describe(got)


def test_every_declared_centre_is_reported_with_a_reason():
    bn = _bn()
    tmp, got = _pnn_named_ampicillin(bn)
    hand = _row(got)["hand"]
    # AIC declares C4, and with N2 absent C4 has two heavy neighbours.
    assert hand["agree_at"] == ["C12", "C13", "C14"], hand
    assert hand["not_judged"].get("C4", "").startswith(
        "UNMEASURED: fewer than three"), hand["not_judged"]
    assert any("not judged at C4" in ln for ln in bn.describe(got)), \
        bn.describe(got)


@_copy_held_current
def test_the_link_still_separates_two_forms_when_an_atom_is_missing():
    bn = _bn()
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp, drop=("C1",))
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", \
        row.get("reading")
    cands = {c["code"]: c for c in row["candidates"]}
    assert cands["AIX"]["form"] == "partial", cands["AIX"]
    assert len(cands["AIX"]["absent"]["other"]) == 1, cands["AIX"]
    zz7 = cands["ZZ7"]
    assert zz7["absent"]["leaving_at_a_link"] == ["OXT"], zz7["absent"]
    assert "leaving atoms at a link" in zz7["ranked_below_because"], zz7
    assert got["written"] is None and bn.status(got) == 1


@_copy_held_current
def test_the_several_fit_reading_follows_the_measured_hand():
    bn = _bn()
    _ccd("GLC", "BGC", "GAL")
    tmp = _tmp()
    glc, _ = _component_model(tmp / "glc" / "model.cif", "GLC",
                              as_code="UNL")
    # "glucose" names more released components than the cap, which
    # refuses it as too broad (its own arm). This arm is about the
    # outcomes past the cap, so the cap is lifted for it.
    with _patched(bn, "NAME_CANDIDATE_CAP", 10 ** 6):
        row = _row(bn.run(str(glc), {"A/301": "glucose"}, None))
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    assert "with GLC only" in row["reading"], row["reading"]
    assert "nothing measured here separates them" not in row["reading"]
    assert "equally" not in row["for_the_depositor"]
    assert "agrees with GLC only" in row["for_the_depositor"]
    gal, _ = _component_model(tmp / "gal" / "model.cif", "GAL",
                              as_code="UNL")
    with _patched(bn, "NAME_CANDIDATE_CAP", 10 ** 6):
        row = _row(bn.run(str(gal), {"A/301": "glucose"}, None))
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    assert "GAL" not in [t["code"] for t in row["tied"]]
    assert all(t["hand"]["differ_at"] for t in row["tied"]), row["tied"]
    assert "agrees with none of them" in row["reading"], row["reading"]
    assert "separates them" not in row["reading"]
    try:
        import rdkit                                         # noqa: F401
    except ImportError:
        return
    assert "GAL" in (row["modelled_stereoisomer"]["codes"] or []), \
        row["modelled_stereoisomer"]
    assert "GAL" in row["for_the_depositor"], row["for_the_depositor"]


@_copy_held_current
def test_a_recode_that_is_not_written_exits_one():
    bn = _bn()
    from depverdict import cli
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp, hydrogens=True)
    st = gemmi.read_structure(str(model))
    assert sum(1 for a in st[0]["A"][1] if a.element.name == "H") > 10
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    assert row["recode"]["writable"] is False, row["recode"]
    assert "hydrogen" in row["recode"]["why"], row["recode"]["why"]
    assert got["written"] is None and bn.status(got) == 1
    with contextlib.redirect_stdout(open(_os.devnull, "w")):
        code = cli.main([str(model), "--identify", "--ligand-name",
                         "A/301=ampicillin", "--out-dir",
                         str(tmp / "cli")])
    assert code == 1, code


@_copy_held_current
def test_naming_one_of_two_instances_is_put_to_the_depositor():
    bn = _bn()
    tmp = _tmp()
    two = _two_instances(tmp)
    got = bn.run(str(two), {"A/301": "ampicillin"}, str(tmp / "one"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    assert got["written"] is None, got["written"]
    assert "_chem_comp" in row["recode"]["not_written_because"], row
    assert "B/301" in row["for_the_depositor"], row.get("for_the_depositor")
    assert bn.status(got) == 1
    both = bn.run(str(two), {"A/301": "ampicillin", "B/301": "ampicillin"},
                  str(tmp / "both"))
    assert both["written"], [r.get("recode") for r in both["components"]]
    blk = gemmi.cif.read(both["written"]).sole_block()
    declared = {gemmi.cif.as_string(v)
                for v in blk.find_values("_chem_comp.id")}
    assert "AIX" in declared and "AMP" not in declared, declared
    assert bn.status(both) == 0


# ------------------------------------------------------- the read-back checks

def _site(block, seqid="301"):
    """The written instance's `_atom_site` rows, by atom name."""
    tab = block.find("_atom_site.", ["auth_seq_id", "label_atom_id",
                                     "Cartn_x", "Cartn_y", "Cartn_z",
                                     "label_comp_id", "?auth_atom_id",
                                     "?auth_comp_id"])
    return tab, {gemmi.cif.as_string(r[1]): r for r in tab
                 if gemmi.cif.as_string(r[0]) == seqid}


def _rename(rows, old, new):
    _set_name(rows[old], new)


def _set_name(r, new):
    r[1] = new
    if r.has(6):
        r[6] = new


def _tampered(change):
    """`ligand.edit.apply` as written, then `change` made to the file it
    wrote: an editor that let a wrong file through."""
    from depverdict.ligand import edit
    real = edit.apply

    def apply(src, ops, out_dir, *a, **k):
        rec = real(src, ops, out_dir, *a, **k)
        doc = gemmi.cif.read(rec["output"])
        change(doc.sole_block())
        doc.write_file(rec["output"])
        return rec
    return _patched(edit, "apply", apply)


def _code_back(block):
    _tab, rows = _site(block)
    for r in rows.values():
        r[5] = "AMP"
        if r.has(7):
            r[7] = "AMP"


def _name_off(block):
    _tab, rows = _site(block)
    _rename(rows, "C1", "CX1")


def _nudged(block):
    _tab, rows = _site(block)
    r = rows["C1"]
    r[2] = f"{float(r[2]) + 0.05:.3f}"


def _names_swapped(block):
    _tab, rows = _site(block)
    n1, n2 = rows["N1"], rows["N2"]
    _set_name(n1, "N2")
    _set_name(n2, "N1")


def _c4_reflected(block):
    comp = _ccd("AIX").get("AIX")
    nbrs = sorted({b.b if b.a == "C4" else b.a for b in comp.bonds
                   if "C4" in (b.a, b.b)
                   and comp.element_of(b.b if b.a == "C4" else b.a) != "H"}
                  - {"N2"})
    _tab, rows = _site(block)

    def xyz(n):
        return [float(rows[n][i]) for i in (2, 3, 4)]
    new = _reflect_through_plane(xyz("N2"), xyz("C4"), *[xyz(n)
                                                         for n in nbrs])
    for i, v in zip((2, 3, 4), new):
        rows["N2"][i] = f"{v:.3f}"


def _undeclared(block):
    tab = block.find("_chem_comp.", ["id"])
    for r in tab:
        if gemmi.cif.as_string(r[0]) == "AIX":
            r[0] = "ZZZQ"


READ_BACK_CASES = (
    ("the code the file carries", _code_back, "carries AMP, not AIX"),
    ("the atom names", _name_off, "the written atom names"),
    ("a moved atom", _nudged, "atom(s) moved"),
    ("the graph naming", _names_swapped,
     "is not named as its graph correspondence"),
    ("the hand", _c4_reflected, "the hand read from the written file"),
    ("the declaration", _undeclared, "is declared in no _chem_comp row"))


@_copy_held_current
def test_the_read_back_refuses_each_kind_of_wrong_file():
    """One case per read-back check, each made by changing the file the
    editor wrote, and each asserting that check's own message."""
    bn = _bn()
    for label, change, said in READ_BACK_CASES:
        tmp = _tmp()
        model, _ = _acyl_enzyme(tmp)
        with _tampered(change):
            got = bn.run(str(model), {"A/301": "ampicillin"},
                         str(tmp / "out"))
        row = _row(got)
        why = row["recode"].get("not_written_because") or ""
        assert got["written"] is None, (label, got["written"])
        assert "failed its read-back" in why, (label, why)
        assert said in why, (label, said, why)
        assert bn.status(got) == 1, label


@_copy_held_current
def test_the_exact_rule_reads_the_inchikey_where_every_centre_agrees():
    """Maleic acid's coordinates named "fumaric acid". FUM declares no
    R or S centre, so the hand agrees vacuously, and only the InChIKey
    (the double bond's configuration) separates the two."""
    bn = _bn()
    _need_rdkit("the InChIKey needs it")
    _ccd("FUM", "MAE")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "MAE",
                                as_code="UNL")
    got = bn.run(str(model), {"A/301": "fumaric acid"}, str(tmp / "exact"),
                 exact_only=True)
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "FUM", \
        row.get("reading")
    assert row["chosen"]["form"] == "complete", row["chosen"]["form"]
    assert not row["hand"]["differ_at"] and not row["hand"]["planar_at"]
    assert row["chosen"]["exact"] is False, row["chosen"]["exact_why"]
    assert "InChIKey" in row["chosen"]["exact_why"], row["chosen"]
    assert got["written"] is None, got["written"]
    assert "InChIKey" in row["recode"]["not_written_because"], row["recode"]
    # Read without the exact rule, the recode is made as for a differing
    # hand, and the difference is put to the depositor.
    got = bn.run(str(model), {"A/301": "fumaric acid"}, str(tmp / "out"))
    row = _row(got)
    assert got["written"], row["recode"]
    assert "InChIKey" in row["for_the_depositor"], row.get("for_the_depositor")
    assert "not a declared centre" in row["for_the_depositor"]


def test_a_copy_that_cannot_exclude_a_better_candidate_writes_nothing():
    bn = _bn()
    from depverdict.ligand import ccd
    c = _ccd("AIX", "AIC", "ZZ7")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    # A copy without AIX, while the fuller copy is on this machine. The
    # age bar is held wide, so the fuller-copy rule alone decides.
    small = tmp / "copy" / "components.cif"
    small.parent.mkdir(parents=True)
    pad = [k for k in sorted(c.codes()) if k not in ("AIX", "AIC", "ZZ7")]
    with open(small, "w") as fh:
        for k in ["AIC", "ZZ7"] + pad[:400]:
            fh.write(c.block_text(k).rstrip("\n") + "\n")
    if not any(x["components"] > 402 for x in ccd.ccd_candidates()):
        not_run("no fuller dictionary copy is on this machine", NotRun)
    old = ccd._SHARED
    try:
        ccd._SHARED = ccd.CCD(str(small))
        with _patched(ccd, "_CCD_STALE_DAYS", 10 ** 6):
            got = bn.run(str(model), {"A/301": "ampicillin"},
                         str(tmp / "small"))
    finally:
        ccd._SHARED = old
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "ZZ7", row
    warn = row["dictionary"]["currency"]["warnings"]
    assert warn and "another copy on this machine" in warn[0], warn
    assert got["written"] is None and bn.status(got) == 1
    assert "cannot exclude a better one" in row["for_the_depositor"]
    # The full copy read past the age bar: the bar is moved and the copy
    # is not, so the arm does not depend on the day it runs. Age is a
    # recorded warning and not a block: the recode is written.
    with _patched(ccd, "_CCD_STALE_DAYS", -1):
        got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "aged"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    cur = row["dictionary"]["currency"]
    assert any("day bar" in w for w in cur["warnings"]), row["dictionary"]
    assert cur["blocks"] == [], cur
    assert got["written"] is not None and bn.status(got) == 0, got
    assert "cannot exclude a better one" not in (
        row.get("for_the_depositor") or "")
    assert any("day bar" in x for x in bn.describe(got)), bn.describe(got)


@_copy_held_current
def test_a_link_record_that_is_not_a_bond_is_not_read_as_one():
    """The link record still names C15, the atom ZZ7's leaving OXT hangs
    from, and the serine is moved 1.3 A further out along the bond, so the
    record names two atoms that are not bonded. Read as a bond, it would
    excuse OXT and AIX would be written; read as what it is, nothing in
    the model explains OXT's absence and the pair is put to the
    depositor."""
    bn = _bn()
    tmp = _tmp()
    model, rename = _acyl_enzyme(tmp)
    st = gemmi.read_structure(str(model))
    lig = next(r for r in st[0]["A"] if r.seqid.num == 301)
    ser = next(r for r in st[0]["A"] if r.seqid.num == 70)
    c15 = next(a for a in lig if a.name == rename["C15"]).pos
    og = next(a for a in ser if a.name == "OG").pos
    u = _unit(_sub(og.tolist(), c15.tolist()))
    for a in ser:
        a.pos = gemmi.Position(*[a.pos.tolist()[i] + 1.3 * u[i]
                                 for i in range(3)])
    broken = tmp / "broken" / "model.cif"
    broken.parent.mkdir(parents=True)
    st.make_mmcif_document().write_file(str(broken))
    assert _link(broken)[0][1:3] == (rename["C15"], "OG"), _link(broken)
    got = bn.run(str(broken), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    (lk,) = row["links"]
    assert lk["atom"] == rename["C15"], lk
    assert lk["bonded"] is False and lk["bond_distance"] > lk["bond_bar"], lk
    zz7 = next(c for c in row["candidates"] if c["code"] == "ZZ7")
    assert zz7["absent"]["leaving_with_no_link"] == ["OXT"], zz7["absent"]
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    assert got["written"] is None
    assert any("not read as a bond" in ln for ln in bn.describe(got))


@_copy_held_current
def test_an_unlinked_leaving_atom_is_put_to_the_depositor():
    """AIX's coordinates with no serine: AIX as modelled, or ZZ7 with its
    OXT not modelled. Nothing in the model says which."""
    bn = _bn()
    _ccd("AIX", "ZZ7")
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "AIX",
                                as_code="AMP")
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["links"] == [], row["links"]
    assert row["outcome"] == bn.SEVERAL_FIT, row.get("reading")
    assert [t["code"] for t in row["tied"]] == ["AIX", "ZZ7"], row["tied"]
    assert "OXT" in row["for_the_depositor"], row["for_the_depositor"]
    assert got["written"] is None and bn.status(got) == 1


@_copy_held_current
def test_a_failed_conversion_is_recorded_and_not_raised():
    bn = _bn()
    from depverdict import convert
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp, pdb=True)

    def fails(*a, **k):
        raise convert.ConversionError("the converter exited 1 and wrote "
                                      "no file")
    with _patched(convert, "to_mmcif", fails):
        got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out"))
    row = _row(got)
    assert row["outcome"] == bn.ONE_FITS and row["code"] == "AIX", row
    assert row["recode"]["refused"] is True, row["recode"]
    assert "conversion did not complete" in \
        row["recode"]["not_written_because"], row["recode"]
    assert got["written"] is None and bn.status(got) == 1
    if not convert.available().get("usable"):
        return
    import glob
    pattern = str(pathlib.Path(tempfile.gettempdir()) / "depverdict_by_name_*")
    before = set(glob.glob(pattern))
    got = bn.run(str(model), {"A/301": "ampicillin"}, str(tmp / "out2"))
    assert got["written"], _row(got)["recode"]
    assert pathlib.Path(got["written"]).parent == tmp / "out2" / "recoded"
    assert (tmp / "out2" / "as_mmcif").is_dir()
    assert set(glob.glob(pattern)) == before


def test_a_name_the_copy_does_not_hold_states_the_rule_and_suggests():
    bn = _bn()
    c = _ccd("AIX")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    if not [h for h in c.codes_for_name("penicillin G")
            if h["release_status"] == "REL"]:
        not_run("this copy names no released component 'penicillin G'",
                NotRun)
    got = bn.run(str(model), {"A/301": "penicillin-G"}, None)
    row = _row(got)
    assert row["outcome"] == bn.NAME_NOT_FOUND, row.get("reading")
    assert bn.MATCH_RULE in row["reading"], row["reading"]
    sugg = {s["name"]: s["released_components"] for s in row["suggestions"]}
    assert sugg.get("penicillin G", 0) >= 1, row["suggestions"]
    assert any("suggestion: 'penicillin G'" in ln
               for ln in bn.describe(got)), bn.describe(got)


def test_a_set_aside_component_names_its_replacement():
    bn = _bn()
    c = _ccd("GLC")
    agc = c.get("AGC")
    if agc is None or (agc.replaced_by or "").upper() != "GLC":
        not_run("this copy holds no AGC replaced by GLC", NotRun)
    tmp = _tmp()
    model, _ = _component_model(tmp / "in" / "model.cif", "GLC",
                                as_code="UNL")
    row = _row(bn.run(str(model), {"A/301": "alpha-D-glucose"}, None))
    held = {h["code"]: h for h in row["named_but_not_released"]}
    assert held["AGC"]["replaced_by"] == "GLC", held.get("AGC")


def test_two_spellings_of_one_component_are_one_component():
    bn = _bn()
    import socket
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    try:
        bn.assignments(["A/301=ampicillin,B/12=glucose"])
    except ValueError:
        pass
    else:
        raise AssertionError("one command-line item named two components")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    try:
        bn.identify_with_names(str(model), None, codes={"A/0301": "AIX"},
                               names={"A/301": "ampicillin"})
    except ValueError as exc:
        assert "A/301" in str(exc), exc
    else:
        raise AssertionError("A/0301 and A/301 were read as two components")
    sent = []

    def refuse(*a, **k):
        sent.append(a[:1])
        raise OSError("nothing is sent from this arm")
    with _patched(FR, "fetch", refuse), \
            _patched(socket.socket, "connect", refuse), \
            _patched(socket, "create_connection", refuse), \
            _patched(socket, "getaddrinfo", refuse):
        try:
            E.chain(str(model), str(tmp / "run"),
                    structure_factors=str(model),
                    ligand_identity={"A/0301": "AIX"},
                    ligand_name={"A/301": "ampicillin"},
                    **{FR.CONSENT_ARG: True})
        except E.ChainRefused as exc:
            assert "A/301" in str(exc), exc
        else:
            raise AssertionError("the chain read A/0301 and A/301 as two")
    assert sent == [] and not (tmp / "run").exists()


def test_a_name_given_to_an_action_that_does_not_read_it_is_refused():
    _bn()
    import io
    from depverdict import cli
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    err = io.StringIO()
    with contextlib.redirect_stdout(open(_os.devnull, "w")), \
            contextlib.redirect_stderr(err):
        code = cli.main([str(model), "--ligands", "--ligand-name",
                         "A/301=ampicillin"])
    assert code == 2, code
    assert "--ligand-name is read by --identify and --end-to-end" in \
        err.getvalue(), err.getvalue()


def test_a_name_naming_more_than_the_cap_is_refused_as_too_broad():
    bn = _bn()
    from depverdict.ligand import ccd
    c = _ccd("AIX")
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    n = bn.NAME_CANDIDATE_CAP + 1
    fake = [{"code": f"Q{i:02d}", "name": f"COMPOUND {i}",
             "release_status": "REL",
             "matched": [{"field": "_chem_comp.name", "text": "x",
                          "match": "term" if i % 2 else "whole"}]}
            for i in range(n)]
    compared = []

    def never(*a, **k):
        compared.append(a)
        raise AssertionError("a candidate was compared")
    with _patched(type(c), "codes_for_name", lambda self, name: fake), \
            _patched(bn, "_evaluate", never):
        got = bn.run(str(model), {"A/301": "acid"}, str(tmp / "broad"))
    row = _row(got)
    assert row["outcome"] == bn.NAME_TOO_BROAD, row
    assert compared == [] and got["written"] is None
    assert bn.status(got) == 1
    listed = row["listed"]
    assert len(listed) == n
    whole = [x["matched_as_a_whole_name"] for x in listed]
    assert whole == sorted(whole, reverse=True), whole
    assert "more specific name or the dictionary code" in row["why"]
    # A real name: "glucose" names far more released components than the
    # cap in any current copy, and the whole-name matches lead the list.
    _ccd("GLC", "BGC")
    glc, _ = _component_model(tmp / "glc" / "model.cif", "GLC",
                              as_code="UNL")
    real = _row(bn.run(str(glc), {"A/301": "glucose"}, None))
    if real["candidates_named"] <= bn.NAME_CANDIDATE_CAP:
        not_run("this copy names few enough components 'glucose' that the "
                "cap is not reached", NotRun)
    assert real["outcome"] == bn.NAME_TOO_BROAD, real.get("why")
    lead = [x["code"] for x in real["listed"]
            if x["matched_as_a_whole_name"]]
    assert {"GLC", "BGC"} <= set(lead), lead
    assert [x["code"] for x in real["listed"][:len(lead)]] == lead
    # At the cap itself the name is not refused as too broad.
    with _patched(type(c), "codes_for_name",
                  lambda self, name: fake[:bn.NAME_CANDIDATE_CAP]):
        got = bn.run(str(model), {"A/301": "acid"}, str(tmp / "at_cap"))
    assert _row(got)["outcome"] != bn.NAME_TOO_BROAD, _row(got)


def test_a_blocker_that_is_not_about_the_code_stops_the_chain():
    bn = _bn()
    from depverdict import endtoend as E
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    st = gemmi.read_structure(str(model))
    key = next(f"A/{r.name}{r.seqid.num}" for ch in st[0] for r in ch
               if r.seqid.num == 301)
    for check, cleared in (("ligand.atom_names", True),
                           ("ligand.component_known", True),
                           ("ligand.declared_link", False),
                           ("ligand.occupancy", False)):
        got = E._blockers_at_named_components(
            [{"severity": "BLOCKER", "check": check,
              "summary": f"{key}: a finding"}], str(model),
            {"A/301": "ampicillin"})
        assert got["all"] is cleared, (check, got)
    assert set(E.LIGAND_CODE_CHECKS) == {
        "ligand.atom_names", "ligand.component_known",
        "ligand.placeholder_code"}
    del bn


def test_the_refusal_without_consent_names_the_route_that_carries_a_name():
    """`--improve` reads no name. Where the call names a component, the
    refusal without consent names the local route that does."""
    from depverdict import endtoend as E
    from depverdict import fetch_report as FR
    tmp = _tmp()
    model, _ = _acyl_enzyme(tmp)
    for names, codes, names_the_route in (
            ({"A/301": "ampicillin"}, None, True),
            (None, {"A/301": "AIX"}, True),
            (None, None, False)):
        try:
            E.chain(str(model), str(tmp / "out"), ligand_name=names,
                    ligand_identity=codes)
        except FR.UploadRefused as exc:
            msg = str(exc)
        else:
            raise AssertionError("the chain ran without consent")
        assert "nothing has run" in msg.lower(), msg
        assert "--improve" in msg, msg
        got = ("--identify" in msg and "identify_components" in msg
               and "--improve reads no --ligand-name" in msg)
        assert got is names_the_route, (names, codes, msg)


ARMS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


if __name__ == "__main__":
    raise SystemExit(run_script_arms(
        ARMS, NotRun,
        "  A name is resolved against the local dictionary's released "
        "components, the modelled atoms decide among them, and a recode "
        "keeps every link at its distance."))
