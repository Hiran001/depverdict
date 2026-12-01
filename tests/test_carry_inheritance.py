#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls: what `carry` does when the refinement is silent about a
category it is the authority on.

`FROM_REFINEMENT` names the categories whose value the refinement supplies.
When the refinement output carries one of them the annotated file's copy is
replaced, and that path has its own controls. When it carries none of them
the annotated file's copy is the only one, and the three possible readings
give different files: inherit it, drop it, or refuse the merge.
`INHERIT_WHEN_SILENT` declares which reading each category gets, and every
arm below drives one of them.

These cases are kept apart from tests/test_carry_annotation.py, which runs
REFMAC on a cohort entry and reports NOT RUN without CCP4 or without the
cohort. They need neither: they are built from minimal mmCIF written here,
so they run in any checkout. The refusals they exercise are reachable from
the deposited files of the cohort and not only from synthetic ones: 57 of
200 annotated cohort depositions carry `_atom_site_anisotrop`, and a REFMAC
output under the wrapper's default keywords carries none.

Not established: that the inherited categories are correct for the refined
model. They describe the earlier refinement, and are therefore reported
under `from_refinement_inherited`. Displacement parameters that a
refinement did supply follow the replace path; arm 3 asserts only that such
a merge is accepted and carries the refinement's values.

On a missing gemmi: exit 2, could not run.

Run: ./.venv/bin/python -I tests/test_carry_inheritance.py
Exit 0 every case holds, 1 a case fails, 2 this control could not run.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi  # noqa: F401
    from depverdict.refine import carry as C
except Exception as exc:                                  # noqa: BLE001
    print(f"  COULD NOT RUN  {type(exc).__name__}: {exc}")
    print("\n  0 of 0 controls ran. NOT A PASS: nothing was exercised.")
    raise SystemExit(2)

HEAD = """data_TEST
_entry.id TEST
_cell.length_a      30.000
_cell.length_b      40.000
_cell.length_c      50.000
_cell.angle_alpha   90.000
_cell.angle_beta    90.000
_cell.angle_gamma   90.000
_symmetry.space_group_name_H-M 'P 1'
_symmetry.entry_id TEST
"""

ATOMS = """loop_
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
ATOM 1 N N  . GLY A 1 1 ? %(x1)s 2.000 3.000 1.00 %(b)s 1 A 1
ATOM 2 C CA . GLY A 1 1 ? %(x2)s 2.000 3.000 1.00 %(b)s 1 A 1
ATOM 3 C C  . GLY A 1 1 ? %(x3)s 2.000 3.000 1.00 %(b)s 1 A 1
ATOM 4 O O  . GLY A 1 1 ? %(x4)s 2.000 3.000 1.00 %(b)s 1 A 1
"""

ANISO = """loop_
_atom_site_anisotrop.id
_atom_site_anisotrop.U[1][1]
_atom_site_anisotrop.U[2][2]
_atom_site_anisotrop.U[3][3]
_atom_site_anisotrop.U[1][2]
_atom_site_anisotrop.U[1][3]
_atom_site_anisotrop.U[2][3]
1 %(u)s %(u)s %(u)s 0.0000 0.0000 0.0000
2 %(u)s %(u)s %(u)s 0.0000 0.0000 0.0000
3 %(u)s %(u)s %(u)s 0.0000 0.0000 0.0000
4 %(u)s %(u)s %(u)s 0.0000 0.0000 0.0000
"""

REFINE = """_refine.entry_id TEST
_refine.pdbx_refine_id 'X-RAY DIFFRACTION'
_refine.ls_R_factor_R_work %(rwork)s
_refine.ls_R_factor_R_free %(rfree)s
"""

SOUND = """_atom_sites.entry_id TEST
_atom_sites.fract_transf_matrix[1][1] 0.033333
_refine_hist.cycle_id LAST
_refine_hist.pdbx_refine_id 'X-RAY DIFFRACTION'
_refine_hist.number_atoms_total 4
_refine_analyze.entry_id TEST
_refine_analyze.pdbx_refine_id 'X-RAY DIFFRACTION'
_refine_analyze.Luzzati_coordinate_error_obs 0.250
"""

# The categories an annotated deposition carries and REFMAC does not write,
# measured over the cohort. Named here so the sound arm asserts the real set.
SOUND_CATS = ("atom_sites", "refine_hist", "refine_analyze")


def write(path: pathlib.Path, *, atoms_x=(1.0, 2.0, 3.0, 4.0), b="10.00",
          aniso="", refine=True, sound=False, rwork="0.2000",
          rfree="0.2500", atom_site=True) -> pathlib.Path:
    """One minimal mmCIF, with exactly the categories asked for."""
    s = HEAD
    if atom_site:
        s += ATOMS % {"x1": f"{atoms_x[0]:.3f}", "x2": f"{atoms_x[1]:.3f}",
                      "x3": f"{atoms_x[2]:.3f}", "x4": f"{atoms_x[3]:.3f}",
                      "b": b}
    if aniso:
        s += ANISO % {"u": aniso}
    if refine:
        s += REFINE % {"rwork": rwork, "rfree": rfree}
    if sound:
        s += SOUND
    path.write_text(s)
    return path


fails: list[str] = []
checked = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not ok:
        fails.append(f"{name}: {detail}" if detail else name)


def cats_of(path) -> set:
    doc = gemmi.cif.read(str(path))
    return set(C._categories(C._coordinate_block(doc)))


def main() -> int:
    tmp = tempfile.TemporaryDirectory(prefix="carry_inherit_")
    t = pathlib.Path(tmp.name)
    (t / "in").mkdir()
    out = t / "out"
    out.mkdir()

    # 1. Every category is classified, so that an unclassified one is
    #    found here and not as a refusal at run time. `atom_site` is the
    #    one exclusion: it is owned by `_coordinate_block`, as arm 6
    #    demonstrates.
    table = getattr(C, "INHERIT_WHEN_SILENT", None)
    check("the reading of a silent category is declared in one table",
          isinstance(table, dict) and bool(table),
          "carry.INHERIT_WHEN_SILENT is absent or empty, so no category "
          "declares what its silence means" if not table else "")
    unclassified = sorted(set(C.FROM_REFINEMENT) - set(table or {}))
    check("every category the refinement is the authority on declares what "
          "its silence means, except the one owned upstream",
          unclassified == ["atom_site"],
          f"undeclared {unclassified}")

    # 2. The refusal. The annotated file is anisotropic and the
    #    refinement output has no anisotropic loop, as with REFMAC under
    #    isotropic displacement refinement.
    ann = write(t / "in" / "annotated.cif", aniso="0.1111", sound=True)
    ref = write(t / "in" / "refined.cif", atoms_x=(1.3, 2.3, 3.3, 4.3),
                b="30.00", rwork="0.1800", rfree="0.2200")
    check("the annotated file is anisotropic and the refinement output is "
          "not", "atom_site_anisotrop" in cats_of(ann)
          and "atom_site_anisotrop" not in cats_of(ref))
    try:
        C.carry(str(ref), str(ann), str(out / "a"))
        check("a silent anisotropic loop is refused", False, "it was merged")
    except C.CarryRefused as e:
        msg = str(e)
        check("a silent anisotropic loop is refused",
              "atom_site_anisotrop" in msg and "Nothing was written" in msg,
              msg[:70])
        check("and nothing was written when it refused",
              not list((out / "a").glob("*")))
    except Exception as e:                                # noqa: BLE001
        check("a silent anisotropic loop is refused", False,
              f"{type(e).__name__}: {str(e)[:60]}")

    # 3. The same case, accepted. The refinement supplies its own
    #    anisotropic loop, so there is nothing to inherit and the merge
    #    proceeds. This distinguishes the refusal from one that rejects
    #    every anisotropic entry.
    ref_a = write(t / "in" / "refined_aniso.cif",
                  atoms_x=(1.3, 2.3, 3.3, 4.3), b="30.00", aniso="0.3777",
                  rwork="0.1800", rfree="0.2200")
    try:
        rec = C.carry(str(ref_a), str(ann), str(out / "b"))
        got = gemmi.cif.read(rec["output"]).sole_block().find_values(
            "_atom_site_anisotrop.U[1][1]")
        check("a refinement that supplies its own anisotropic loop is merged",
              "atom_site_anisotrop" in rec["from_refinement_replaced"]
              and [v for v in got] == ["0.3777"] * 4,
              f"replaced {rec['from_refinement_replaced']}, "
              f"U[1][1] {list(got)[:1]}")
        check("and that merge reports nothing absent that matters",
              rec["from_refinement_absent"] == list(SOUND_CATS)
              and rec["from_refinement_inherited"] == list(SOUND_CATS),
              f"absent {rec['from_refinement_absent']}, inherited "
              f"{rec['from_refinement_inherited']}")
    except Exception as e:                                # noqa: BLE001
        check("a refinement that supplies its own anisotropic loop is merged",
              False, f"{type(e).__name__}: {str(e)[:60]}")

    # 4. The categories declared sound are inherited, not refused. Every
    #    annotated deposition in the cohort carries `atom_sites` and
    #    `refine_hist` and no REFMAC output carries either, so a rule that
    #    refused all silence would refuse every merge.
    ann_iso = write(t / "in" / "annotated_iso.cif", sound=True)
    try:
        rec = C.carry(str(ref), str(ann_iso), str(out / "c"))
        present = cats_of(rec["output"])
        check("the categories declared sound to inherit are inherited",
              rec["from_refinement_inherited"] == list(SOUND_CATS)
              and all(c in present for c in SOUND_CATS)
              and rec["from_refinement_dropped"] == [],
              f"inherited {rec['from_refinement_inherited']}")
    except Exception as e:                                # noqa: BLE001
        check("the categories declared sound to inherit are inherited",
              False, f"{type(e).__name__}: {str(e)[:60]}")

    # 5. A file that is not a refinement output is refused. `_refine` is
    #    what distinguishes one, and inheriting the annotated file's R
    #    factors would state them over coordinates they were not computed
    #    from.
    ref_nostat = write(t / "in" / "refined_nostat.cif",
                       atoms_x=(1.3, 2.3, 3.3, 4.3), b="30.00", refine=False)
    try:
        C.carry(str(ref_nostat), str(ann_iso), str(out / "d"))
        check("a coordinate file with no refinement statistics is refused",
              False, "it was merged")
    except C.CarryRefused as e:
        check("a coordinate file with no refinement statistics is refused",
              "'refine'" in str(e) and "Nothing was written" in str(e),
              str(e)[:70])
    except Exception as e:                                # noqa: BLE001
        check("a coordinate file with no refinement statistics is refused",
              False, f"{type(e).__name__}: {str(e)[:50]}")

    # 6. The guards that own `atom_site`, and the reason it is not in the
    #    table: both of its failure modes are refused earlier, so a branch
    #    for it inside the silence decision could not fire.
    #
    #    6a. No `_atom_site` loop at all. The composition comparison reaches
    #    the file first, and a structure with no model is refused with
    #    CarryRefused, not with an IndexError that a caller catching
    #    CarryRefused would miss.
    ref_noatoms = write(t / "in" / "refined_noatoms.cif", atom_site=False)
    try:
        C.carry(str(ref_noatoms), str(ann_iso), str(out / "e"))
        check("a file with no coordinates is refused", False, "it was merged")
    except C.CarryRefused as e:
        check("a file with no coordinates is refused",
              "carries no model" in str(e)
              and "Nothing was written" in str(e), str(e)[-60:])
    except Exception as e:                                # noqa: BLE001
        check("a file with no coordinates is refused", False,
              f"raised {type(e).__name__} rather than CarryRefused")

    #    6b. Two blocks carrying atoms, as written by a refinement program
    #    that emits the monomer descriptions it used. The block
    #    selector owns that condition and names the count. Exercised on the
    #    selector directly: `gemmi.read_structure` rejects such a document
    #    with a RuntimeError of its own before `carry` reaches the
    #    selector, so driving it through `carry` would pin that behaviour
    #    here rather than this guard.
    two = t / "in" / "two_blocks.cif"
    two.write_text(write(t / "in" / "one.cif").read_text()
                   + "\n"
                   + write(t / "in" / "two.cif").read_text().replace(
                       "data_TEST", "data_TEST_B", 1))
    try:
        C._coordinate_block(gemmi.cif.read(str(two)))
        check("two blocks carrying atoms are refused by the block selector",
              False, "a block was returned")
    except C.CarryRefused as e:
        check("two blocks carrying atoms are refused by the block selector",
              "data block carrying atoms" in str(e), str(e)[:62])
    except Exception as e:                                # noqa: BLE001
        check("two blocks carrying atoms are refused by the block selector",
              False, f"{type(e).__name__}: {str(e)[:50]}")

    # 7. The declared escape hatch drops the category rather than
    #    inheriting it, so it cannot produce the file the refusal prevents.
    try:
        rec = C.carry(str(ref), str(ann), str(out / "f"),
                      drop_when_refinement_silent=("atom_site_anisotrop",))
        check("a named category is dropped instead of inherited",
              rec["from_refinement_dropped"] == ["atom_site_anisotrop"]
              and "atom_site_anisotrop" not in cats_of(rec["output"]),
              f"dropped {rec['from_refinement_dropped']}")
        check("and the hatch cannot produce the inherited file",
              not gemmi.cif.read(rec["output"]).sole_block().find_values(
                  "_atom_site_anisotrop.U[1][1]"))
    except Exception as e:                                # noqa: BLE001
        check("a named category is dropped instead of inherited", False,
              f"{type(e).__name__}: {str(e)[:60]}")

    # 8. An undeclared category is refused, not inherited. Refusal is the
    #    default because a category added to FROM_REFINEMENT and not to the
    #    table would otherwise be inherited with no declared reading.
    #    Exercised by adding one.
    saved = C.FROM_REFINEMENT
    try:
        C.FROM_REFINEMENT = saved + ("refine_occupancy",)
        ann_extra = (t / "in" / "annotated_extra.cif")
        ann_extra.write_text(
            (t / "in" / "annotated_iso.cif").read_text()
            + "_refine_occupancy.entry_id TEST\n")
        try:
            C.carry(str(ref), str(ann_extra), str(out / "g"))
            check("a category with no declared reading of silence is "
                  "refused", False, "it was inherited")
        except C.CarryRefused as e:
            check("a category with no declared reading of silence is "
                  "refused",
                  "refine_occupancy" in str(e)
                  and "no reading of silence is declared" in str(e),
                  str(e)[:70])
        except Exception as e:                            # noqa: BLE001
            check("a category with no declared reading of silence is "
                  "refused", False, f"{type(e).__name__}: {str(e)[:50]}")
    finally:
        C.FROM_REFINEMENT = saved

    # 9. False-positive arm. The cost probe in the operation catalogue
    #    merges a model onto itself. An anisotropic model separates a
    #    refusal keyed on the refinement being silent about the category
    #    from one keyed on the category being present.
    try:
        rec = C.carry(str(ann), str(ann), str(out / "h"))
        check("merging an anisotropic model onto itself is not refused",
              rec["from_refinement_absent"] == []
              and "atom_site_anisotrop" in rec["from_refinement_replaced"],
              f"absent {rec['from_refinement_absent']}")
    except Exception as e:                                # noqa: BLE001
        check("merging an anisotropic model onto itself is not refused",
              False, f"{type(e).__name__}: {str(e)[:60]}")

    # 10. The table drives the decision, row by row, with the expectation
    #    read from the row rather than written here. Arms 2 to 5 drive four
    #    of the declarations by hand, which does not show that the code
    #    consults the table: a module reaching the same verdicts from a
    #    hardcoded list would pass them, and so would one that refuses a
    #    category the table declares sound to inherit.
    for cat, declared in sorted(C.INHERIT_WHEN_SILENT.items()):
        inherit = declared[0]
        if cat == "atom_site_anisotrop":
            extra = ANISO % {"u": "0.1111"}
        elif cat == "refine":
            extra = ""      # the base annotated file already carries it
        else:
            extra = f"_{cat}.entry_id TEST\n"
        a_row = write(t / "in" / f"row_{cat}_a.cif")
        a_row.write_text(a_row.read_text() + extra)
        r_row = write(t / "in" / f"row_{cat}_r.cif",
                      atoms_x=(1.3, 2.3, 3.3, 4.3), b="30.00",
                      refine=(cat != "refine"), rwork="0.1800",
                      rfree="0.2200")
        d_row = out / f"row_{cat}"
        name = (f"`{cat}` is declared "
                + ("sound to inherit and is inherited" if inherit
                   else "unsound to inherit and is refused"))
        try:
            rec = C.carry(str(r_row), str(a_row), str(d_row))
            check(name, inherit and rec["from_refinement_absent"] == [cat]
                  and rec["from_refinement_inherited"] == [cat]
                  and cat in cats_of(rec["output"]),
                  f"merged, absent {rec['from_refinement_absent']}, "
                  f"inherited {rec['from_refinement_inherited']}")
        except C.CarryRefused as e:
            check(name, (not inherit) and f"'{cat}'" in str(e)
                  and not list(d_row.glob("*")),
                  f"refused: {str(e)[:60]}")
        except Exception as e:                            # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {str(e)[:60]}")

    tmp.cleanup()
    print(f"\n  {checked - len(fails)} of {checked} controls pass")
    for f in fails:
        print(f"    FAILED: {f}")
    print("  WHAT THIS DOES NOT ESTABLISH: that an inherited category is "
          "correct for the refined model. It describes the earlier "
          "refinement, which is why it is reported rather than merged in "
          "silence.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
