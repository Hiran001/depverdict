# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A depositor's script is read with its includes, external restraints kept.

A REFMAC script can carry restraints in a file it names with `@`. Reading
the script without the include refines under a protocol the depositor did
not use, so the include is followed relative to the script, its lines are
read like the script's own, and an include that cannot be found is named.
"""
from __future__ import annotations

from depverdict.refine import protocol as P

EXTE = ("exte angle first chain A resi 37 atom CA second chain A resi 37 "
        "atom CB third chain A resi 37 atom CG value 114.0 sigma 0.5")


def test_an_include_is_read_and_external_restraints_are_kept(tmp_path):
    (tmp_path / "restr.txt").write_text(EXTE + "\n")
    s = tmp_path / "refmac.txt"
    s.write_text("refi bref ISOT\n@restr.txt\nexternal weight scale 15.0\n"
                 "ncyc 20\nlabin FP=F SIGFP=SIGF FREE=FreeR_flag\nEND\n")
    got = P.refinement_keywords(str(s))
    assert EXTE in got["keywords"], got
    assert "external weight scale 15.0" in got["keywords"], got
    assert got["included"] == [str((tmp_path / "restr.txt").resolve())]
    assert not any(x.startswith("@") for x in got["left_out"]), got


def test_an_include_that_is_not_there_is_named(tmp_path):
    s = tmp_path / "refmac.txt"
    s.write_text("refi bref ISOT\n@missing.txt\nncyc 20\n")
    got = P.refinement_keywords(str(s))
    assert any("@missing.txt" in x and "not found" in x
               for x in got["left_out"]), got["left_out"]


def test_an_include_of_itself_stops(tmp_path):
    s = tmp_path / "refmac.txt"
    s.write_text("refi bref ISOT\n@refmac.txt\nncyc 20\n")
    got = P.refinement_keywords(str(s))
    assert any("deeper than" in x for x in got["left_out"]), got["left_out"]
