# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The reference data is selected by what it is, not by where it sits.

A CCP4 9 installation ships two generations of the torsion distributions:
`rota8000` inside the MolProbity data package and `rota500` with Coot.
Searched directory-major, a directory earlier in the search order wins
with the older generation over a newer one in a directory later in it, and
the generation a verdict rests on then depends on how the release is laid
out. The reader therefore searches by generation first, newest first, and
by directory second.

An installation that places the newer generation first cannot show the
difference, so the selection is exercised against constructed directories
in which the older generation comes first.

Not assessed: whether the generation in use is the newest the library's
authors have published. The control reads directories and no external
source.

Run: ./.venv/bin/python -I tests/test_reference_data_selection.py
Exit 0 every case holds, 1 a case fails, 2 the module is unavailable.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


#: A minimal table file in the format the parser reads, with a name that
#: says which generation it is, so a selection can be checked by content.
def table_text(label: str) -> str:
    """A table in the format the library files use, copied from one of them.

    The header shape is the parser's input and is taken from
    `rota8000-leu.data` rather than from a reading of the parser, so the
    fixture has the format the library emits and not only the format the
    parser accepts.
    """
    return (f'# Table name/description: "{label}"\n'
            f"# Number of dimensions: 2\n"
            f"# For each dimension, 1 to 2: lower_bound  upper_bound  "
            f"number_of_bins  wrapping\n"
            f"#   x1: 0.0 360.0 72 true\n"
            f"#   x2: 0.0 360.0 72 true\n"
            f"# List of table coordinates and values. (Value is last "
            f"number on each line.)\n"
            f"2.5 142.5 8.858258997776577E-6\n"
            f"2.5 147.5 3.5433035991106306E-5\n"
            f"302.5 177.5 1.0\n")


def main() -> int:
    try:
        from depverdict.geometry import rotamer_lib as RL
    except ImportError as exc:
        print(f"could not import the library reader: {exc}. NOT A PASS.")
        return 2

    print(f"  generations, newest first: {RL.GENERATIONS}")
    check("the generation list is ordered newest first",
          RL.GENERATIONS[0] == "rota8000",
          f"{RL.GENERATIONS}, so 'newest first' is not what the list says")

    with tempfile.TemporaryDirectory(prefix="refdata_") as t:
        tmp = pathlib.Path(t)
        old_dir, new_dir = tmp / "a_older", tmp / "z_newer"
        old_dir.mkdir()
        new_dir.mkdir()
        # The order is inverted on purpose: the older generation sits in
        # the directory that comes first.
        (old_dir / "rota500-leu.data").write_text(table_text("Top500 Leu"))
        (new_dir / "rota8000-leu.data").write_text(
            table_text("Top8000 Leu"))

        real_dirs = RL._candidate_dirs
        real_cache = dict(RL._CACHE)
        RL._candidate_dirs = lambda: [old_dir, new_dir]
        RL._CACHE.clear()
        try:
            t8 = RL.table("LEU")
            pv = t8.provenance()
            check("with both generations reachable and the OLDER directory "
                  "searched first, the NEWER generation is selected",
                  pv["generation"] == "rota8000",
                  f"selected {pv['generation']} from {pv['path']}, so the "
                  f"search is deciding by directory order rather than by "
                  f"generation")
            check("and the table reports which file it read",
                  pv["path"].endswith("rota8000-leu.data"), pv["path"])

            # The negative half: with only the older generation present it
            # is selected, so the search is not hardcoding one name.
            RL._CACHE.clear()
            RL._candidate_dirs = lambda: [old_dir]
            pv2 = RL.table("LEU").provenance()
            check("with only the older generation present it is selected, "
                  "so the search is not pinned to one generation",
                  pv2["generation"] == "rota500", str(pv2))

            # And a directory holding nothing for this component is skipped
            # rather than ending the search.
            RL._CACHE.clear()
            RL._candidate_dirs = lambda: [tmp / "empty", new_dir]
            pv3 = RL.table("LEU").provenance()
            check("a directory with no table for the component is skipped "
                  "rather than winning because it came first",
                  pv3["generation"] == "rota8000", str(pv3))

            # Curation is read from the table's own name.
            RL._CACHE.clear()
            (new_dir / "rota8000-met.data").write_text(
                table_text("Top8000 Met"))
            (new_dir / "rota8000-arg.data").write_text(
                table_text("Top8000 Arg (xx* removed)"))
            RL._candidate_dirs = lambda: [new_dir]
            check("a table whose name says members were removed is "
                  "reported as curated",
                  RL.table("ARG").is_curated is True,
                  RL.table("ARG").name)
            check("and a table whose name does not is not",
                  RL.table("MET").is_curated is False,
                  RL.table("MET").name)
            check("the provenance says what an absent cell means, and the "
                  "two tables say different things",
                  RL.table("ARG").provenance()
                  ["what_an_absent_cell_means"]
                  != RL.table("MET").provenance()
                  ["what_an_absent_cell_means"],
                  "both tables give the same sentence, so the distinction "
                  "is not being made")
        finally:
            RL._candidate_dirs = real_dirs
            RL._CACHE.clear()
            RL._CACHE.update(real_cache)

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        print("  FAILURES:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that the generation in use is "
          "the newest published, or that either table is correct. It "
          "establishes that the search picks the generation rather than "
          "the directory, and that curation is read from the table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
