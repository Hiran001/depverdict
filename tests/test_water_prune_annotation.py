#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Pruning waters does not cost the file its annotation.

The pruned copy is made by editing the source document: the condemned atom
rows are deleted from its own `_atom_site` loop and every other category is
carried untouched. A copy rebuilt with `make_mmcif_document()` from the gemmi
structure would hold what gemmi models and nothing else, without the
diffraction source, the detector, the wavelength, the expression system, the
crystallisation conditions and the refinement statistics.

A zero-removal prune is the sharpest case: nothing may change, and the file
must still be written with every category. Applies to an mmCIF input. For
any other input there is no document to preserve, and the record says so.

Run: ./.venv/bin/python -I tests/test_water_prune_annotation.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                 # noqa: E402
from depverdict.refine.run import review_waters                # noqa: E402

results = []
FIXTURE = HERE / "synthetic" / "synthetic.cif"

# Categories a deposition carries that a coordinate rebuild does not.
ANNOTATION = ("entity", "exptl", "refine", "diffrn", "symmetry", "cell",
              "struct", "audit_author", "entity_poly")


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def categories(path) -> set:
    doc = gemmi.cif.read(str(path))
    out = set()
    for item in doc.sole_block():
        tags = (list(item.loop.tags) if item.loop is not None
                else ([item.pair[0]] if item.pair else []))
        for t in tags:
            out.add(t.split(".", 1)[0].lstrip("_"))
    return out


def with_waters(src: pathlib.Path, dst: pathlib.Path, n: int) -> pathlib.Path:
    """The fixture with n waters added, under a deposition's annotation.

    The coordinates are rebuilt from the structure, which is what loses the
    annotation, and the annotation categories are then appended as text. The
    input is therefore a file carrying both, which is what a deposition is
    and what the prune has to preserve.
    """
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    # The waters go in their own chain, which is where a deposition puts
    # them. Added into the polymer chain instead, gemmi re-splits the
    # subchains on the way out and the polymer residue count moves for a
    # reason unrelated to the prune.
    protein = st[0][0]
    chain = gemmi.Chain("W")
    # One water is placed on top of a protein atom, so the triage has
    # something to condemn. Without it every water is KEEP and the control
    # would exercise only the zero case, not the removal path of the prune.
    anchor = None
    for res in protein:
        if res.name not in ("HOH", "DOD", "WAT"):
            for at in res:
                anchor = at.pos
                break
        if anchor is not None:
            break
    for i in range(n):
        w = gemmi.Residue()
        w.name, w.het_flag = "HOH", "H"
        w.seqid = gemmi.SeqId(900 + i, " ")
        a = gemmi.Atom()
        a.name, a.element = "O", gemmi.Element("O")
        if i == 0 and anchor is not None:
            a.pos = gemmi.Position(anchor.x + 1.1, anchor.y, anchor.z)
        else:
            a.pos = gemmi.Position(30.0 + i, 30.0, 30.0)
        a.occ, a.b_iso = 1.0, 25.0
        w.add_atom(a)
        chain.add_residue(w)
    st[0].add_chain(chain)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(dst))
    dst.write_text(dst.read_text() +
                   "\n_diffrn_source.pdbx_synchrotron_site   'APS'\n"
                   "_diffrn_detector.detector               'PIXEL'\n"
                   "_diffrn_radiation_wavelength.wavelength 0.9795\n"
                   "_entity_src_gen.pdbx_host_org_scientific_name 'E. coli'\n"
                   "_exptl_crystal_grow.pdbx_details        'PEG 3350'\n")
    return dst


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_wann_"))
    try:
        inp = root / "in"
        inp.mkdir()
        model = with_waters(FIXTURE, inp / "deposition.cif", 4)
        before = categories(model)
        check("the input carries annotation to lose",
              len(before & set(ANNOTATION)) >= 4
              and "diffrn_source" in before,
              f"{len(before)} categories")

        out = root / "out"
        out.mkdir()
        r = review_waters(str(model), out_dir=str(out))
        check("a pruned copy was written", bool(r.get("output")),
              str(r.get("output")))
        after = categories(r["output"])
        lost = sorted(before - after)
        check("no mmCIF category was lost", not lost,
              f"lost {lost}")
        check("and the record says the source document was preserved",
              (r.get("annotation") or {}).get("preserved_source_document")
              is True,
              str(r.get("annotation")))
        check("the record states the category counts",
              (r["annotation"].get("categories_in_input")
               == r["annotation"].get("categories_in_output")),
              f"{r['annotation'].get('categories_in_input')} in, "
              f"{r['annotation'].get('categories_in_output')} out")

        check("that run removed nothing, which is the sharpest case",
              r.get("waters_removed") == 0,
              f"{r.get('waters_removed')} removed")

        # The removal path, which the zero case does not exercise. With no
        # map and no report the only verdict reachable is REVIEW, so the
        # removal is requested explicitly.
        out2 = root / "out2"
        out2.mkdir()
        r2 = review_waters(str(model), out_dir=str(out2), remove_review=True)
        check("waters were actually removed in the second run",
              r2.get("waters_removed", 0) > 0,
              f"{r2.get('waters_removed')} of "
              f"{r2.get('n_waters_in_model')} removed")
        after2 = categories(r2["output"])
        check("and no category was lost when rows were deleted",
              not sorted(before - after2), f"lost {sorted(before - after2)}")
        check("the rows removed match the waters condemned",
              (r2["annotation"].get("atom_rows_removed")
               == r2.get("waters_removed")),
              f"{r2['annotation'].get('atom_rows_removed')} row(s) for "
              f"{r2.get('waters_removed')} water(s)")
        # The survivors keep their names. Residues taken from a chain are
        # references into the chain's own storage, so rebuilding the chain
        # from a list of them would empty each one. A water named "" is
        # not a water to any later reader, and a deposition carrying one
        # has atom rows with no component id.
        st_after = gemmi.read_structure(str(r2["output"]))
        n_w = sum(1 for ch in st_after[0] for res in ch
                  if res.name in ("HOH", "DOD", "WAT"))
        check("and the written file really holds fewer waters",
              n_w == r2["n_waters_in_model"] - r2["waters_removed"],
              f"{n_w} water(s) in the output")
        unnamed = [(ch.name, res.seqid.num) for ch in st_after[0]
                   for res in ch if not (res.name or "").strip()]
        check("every surviving residue still has a component name",
              not unnamed, f"{len(unnamed)} unnamed: {unnamed[:4]}")
        check("and the polymer count is unchanged by the prune",
              sum(1 for ch in st_after[0] for res in ch
                  if res.name not in ("HOH", "DOD", "WAT")) == 76,
              str(sum(1 for ch in st_after[0] for res in ch
                      if res.name not in ("HOH", "DOD", "WAT"))))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a carried category is still "
          "CORRECT after the edit. Refinement statistics computed before a "
          "water was removed describe the model before it, and this "
          "preserves them rather than recomputing them.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
