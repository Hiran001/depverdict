#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""`_pdbx_entity_nonpoly` is required of non-polymer entities only.

The category carries one row per non-polymer entity. Demanding a row
for every modelled component asks a depositor to contradict their own
`_atom_site.label_entity_id`: a modified amino acid and a glycan
residue are written as HETATM and belong to a declared polymer or
branched entity.

Measured over 374 released entries: a demand made of every modelled
component warns on 34, of which 28 name only polymer components, 6 name
polymer or branched components, and none names a non-polymer entity.
The components are `MSE` (14), `BMA`, `MAN`, `DPR`, `ACE` and `PCA`.

Both arms are needed, because the first alone is satisfied by a check
that never fires:

  * a component the file assigns to a polymer or branched entity does
    not raise the warning;
  * a component assigned to a non-polymer entity and missing its row
    still raises it.

The exclusion reads the file's own `_entity.type`, so a component
nobody anticipated is handled by what the deposition says about it
rather than by a list of names here, which would go out of date.
"""
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi                                                  # noqa: E402

from depverdict import run as R                                 # noqa: E402
from depverdict.checks import ligand as Lg                      # noqa: E402

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def _write(path, entity_type):
    """A one-residue file whose single component sits in `entity_type`.

    The structure is built with gemmi and written, then the `_entity`
    and `_chem_comp` declarations are injected, because a hand-written
    `_atom_site` loop does not give gemmi a model and the check reads
    `ctx.st`. It is built here rather than read from disk, so the
    control carries its own input and runs on any machine.
    """
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid, res.het_flag = "XYZ", gemmi.SeqId("1"), "H"
    for nm, el, x in (("C1", "C", 2.0), ("O1", "O", 4.0)):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element(el)
        a.pos = gemmi.Position(x, 5.0, 5.0)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    ch.add_residue(res)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    doc = st.make_mmcif_document()
    b = doc.sole_block()

    # Replace whatever setup_entities declared with the single entity
    # this arm is about, and point every atom at it.
    for cat in ("_entity.", "_entity_poly.", "_entity_poly_seq.",
                "_pdbx_entity_nonpoly."):
        while True:
            t = b.find_mmcif_category(cat)
            if not t.loop and len(t) == 0:
                break
            b.find_mmcif_category(cat).erase()
            break
    loop = b.init_loop("_entity.", ["id", "type"])
    loop.add_row(["1", entity_type])
    loop = b.init_loop("_chem_comp.", ["id"])
    loop.add_row(["XYZ"])
    for row in b.find(["_atom_site.label_entity_id"]):
        row[0] = "1"
    # _pdbx_entity_nonpoly is left absent: that is the condition the
    # check is about.
    doc.write_file(str(path))


def _warns(path):
    ctx = R.build_context(str(path))
    return [x for x in Lg.declared_as_entity(ctx)
            if x.severity == "WARNING"
            and "_pdbx_entity_nonpoly" in str(x.summary)]


def main():
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)

        for etype in ("polymer", "branched"):
            p = root / f"{etype}.cif"
            _write(p, etype)
            w = _warns(p)
            check(f"a component in a {etype} entity does not demand a "
                  f"non-polymer row",
                  not w,
                  f"got {[str(x.summary)[:70] for x in w]}")

        p = root / "nonpoly.cif"
        _write(p, "non-polymer")
        w = _warns(p)
        check("a component in a non-polymer entity with no row STILL "
              "raises the warning",
              len(w) == 1 and "XYZ" in str(w[0].summary),
              f"got {[str(x.summary)[:70] for x in w]}")

        # Negative control for the exclusion: with the entity
        # categories absent there is no entity type to read, and the
        # check warns for the component as it does without the scope.
        p = root / "no_entity.cif"
        _write(p, "non-polymer")
        doc = gemmi.cif.read(str(p))
        doc.sole_block().find_mmcif_category("_entity.").erase()
        doc.write_file(str(p))
        try:
            w = _warns(p)
            check("with no _entity category the check is unchanged",
                  len(w) == 1,
                  f"got {len(w)} finding(s)")
        except Exception as e:                                # noqa: BLE001
            check("with no _entity category the check is unchanged",
                  False, f"{type(e).__name__}: {e}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print("  4 of 4 non-polymer-scope controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that every component a "
          "deposition should declare is caught. It establishes that the "
          "demand follows the file's own entity type.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
