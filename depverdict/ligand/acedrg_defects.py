# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Tell an AceDRG defect apart from a bad input.

`generate()` raises the same `AceDRGFailed` whether the depositor handed
AceDRG an impossible molecule or AceDRG failed on an ordinary one. Those
need different actions: the first is the depositor's to fix, the second
is not fixable by them at all, and a depositor who reads "acedrg exited 0
and no dictionary was written" will rebuild a ligand that was never
wrong.

A failure is therefore matched against the signatures of defects traced to
AceDRG itself. A match changes the exception's type and the advice it
carries. It never changes the outcome: the generation still failed.

WHAT THIS DOES ON NOTHING. If no AceDRG log can be read, the verdict is
`NO_LOG`, which is distinct from finding no defect: nothing was examined,
and the result names the path that was searched.

Adding a signature here is a claim that a failure mode belongs to AceDRG
rather than to the input. Each one records how it was established.
"""
from __future__ import annotations

import pathlib
import re

#: An atom index this large is not an index into a ligand but a value read
#: from freed memory. The bar sits far above any real index: the largest
#: component in the CCD has a few hundred atoms.
_NOT_AN_INDEX = 10_000

_CORRUPT_TORSION = re.compile(r"iTor->atoms\[\d+\]\s+(-?\d+)")
#: AceDRG prints, for every torsion it promotes into the reduced set, the
#: position it found it at and that entry's own serial number. They agree
#: in a healthy run. Measured over 1,446 such pairs in 122 logs: 1,334
#: agree and 112 do not, and across 24 runs "any pair disagrees" matched
#: the restraint outcome 24 times out of 24. A disagreeing pair is
#: therefore the signal, and it does not depend on the contents of freed
#: memory.
_SELECTED_AT = re.compile(r"tors idx (\d+)")
_SERIAL_OF = re.compile(r"xxxxTorsion seriNumb (\d+)")
#: "can not find the torsion of atoms: C6, C7, C8, and C6": the first and
#: fourth atoms are identical, which only a three-membered ring can
#: enumerate.
_DEGENERATE = re.compile(
    r"can not find the torsion of atoms:\s*"
    r"(\w+),\s*(\w+),\s*(\w+),\s*and\s*(\w+)")


def _logs(out_dir: str | pathlib.Path, mon: str) -> list[pathlib.Path]:
    """Every AceDRG internal log for this run.

    AceDRG writes its detailed log to `<out>_TMP/<out>_mol_N_cod.log`,
    which is not the log `generate()` captures from stdout. The crash
    detail exists only there.
    """
    out = pathlib.Path(out_dir)
    found = sorted(out.glob(f"{mon}_TMP/*_cod.log"))
    if not found:                      # some routes name the stem differently
        found = sorted(out.glob("*_TMP/*_cod.log"))
    return found


def classify(out_dir: str | pathlib.Path, mon: str) -> dict:
    """Did this AceDRG failure carry a known AceDRG defect?

    Returns a dict with `verdict` in {DEFECT, NO_DEFECT_SIGNATURE, NO_LOG},
    and when it is DEFECT, a `defect` key naming it and `evidence` quoting
    the lines that decided it.
    """
    logs = _logs(out_dir, mon)
    if not logs:
        return {
            "verdict": "NO_LOG",
            "defect": None,
            "logs_read": 0,
            "looked_in": str(pathlib.Path(out_dir) / f"{mon}_TMP"),
            "note": ("no AceDRG internal log was found, so this failure was "
                     "not examined for a known defect. That is not the same "
                     "as finding none."),
        }

    corrupt: list[str] = []
    degenerate: list[str] = []
    shifted: list[str] = []
    pairs = 0
    for log in logs:
        text = log.read_text(errors="replace")
        pending: int | None = None
        for line in text.splitlines():
            m = _CORRUPT_TORSION.search(line)
            if m and abs(int(m.group(1))) > _NOT_AN_INDEX:
                corrupt.append(line.strip())
            d = _DEGENERATE.search(line)
            if d and d.group(1) == d.group(4):
                degenerate.append(line.strip())
            sel = _SELECTED_AT.search(line)
            if sel:
                pending = int(sel.group(1))
                continue
            ser = _SERIAL_OF.search(line)
            if ser and pending is not None:
                pairs += 1
                if int(ser.group(1)) != pending:
                    shifted.append(
                        f"tors idx {pending} but seriNumb {ser.group(1)}")
                pending = None

    # The discriminator is a corrupt entry or a shifted index pair, not the
    # degenerate torsion. Every molecule containing a three-membered ring
    # raises the degenerate torsion and nearly all of them go on to write a
    # dictionary, so keying on it would accuse correct runs. Measured: 9 of
    # 9 three-ring molecules raised it, 0 of 5 without did, and 14 of 14
    # still succeeded.
    if corrupt or shifted:
        # The log distinguishes two conditions.
        #
        # `corrupt` is a value far outside any ligand's atom range, which
        # means a destroyed vector element was read. That is the defect
        # having fired, unambiguously.
        #
        # `shifted` is the position and the serial disagreeing, which means
        # the lookup went into a container something had been removed from.
        # That is the exposure, where a build without the fix returns the
        # wrong value. It is not evidence that this build did: both prints
        # sit inside getTorsion itself and report the matched entry, so a
        # build carrying the upstream fix emits exactly the same lines.
        # Measured on a locally patched build: 2 disagreeing pairs of 10 on
        # the reproducer, and a dictionary whose torsions are sound.
        #
        # The result therefore does not tell a depositor that their
        # dictionary is affected when only the condition was established.
        # It names a one-command probe, because the two builds differ only
        # in behaviour.
        fired = bool(corrupt)
        return {
            "verdict": "DEFECT",
            "defect": "torsion_index_out_of_range",
            "logs_read": len(logs),
            "evidence": (corrupt[:2] + shifted[:2] + degenerate[:1]),
            "ring_implicated": bool(degenerate),
            "read_freed_memory": fired,
            "defect_fired": fired,
            "condition": ("a destroyed vector element was read"
                          if fired else
                          "a lookup into a filtered container, with no "
                          "out-of-range read seen"),
            "index_shifted_pairs": len(shifted),
            "index_pairs_examined": pairs,
            "what_it_is": (
                "AceDRG's getTorsion() returns a torsion's serial number "
                "where its caller uses the value as an index into the "
                "torsion container. Once any torsion has been filtered out "
                "the two differ, and for the last match the index runs one "
                "past the end, so the program reads freed memory and stops "
                "before writing a dictionary. When the stale index instead "
                "lands on a live entry, the run completes and stores a "
                "different torsion about the same bond from the one that "
                "was selected."),
            "whose_fault": (
                "AceDRG's, not the ligand's. A molecule that triggers this "
                "is not malformed and does not need rebuilding."),
            "what_to_do": (
                "Until a fixed AceDRG reaches your CCP4, "
                "the options are to generate restraints for this component "
                "another way, or to build it from a CCD definition if the "
                "component has a code."),
            "how_to_tell_if_this_build_is_affected": (
                "The log cannot tell you: a build carrying the upstream fix "
                "prints the same lines, because both values are printed "
                "inside getTorsion from the matched entry and neither "
                "depends on which one is returned. Probe the build instead: "
                "acedrg -i 'CC1(CC1)c1ncccn1' -o probe. A build without the "
                "fix writes no probe.cif and exits 0; one with it writes a "
                "dictionary."),
            "reproduces_with": "acedrg -i 'CC1(CC1)c1ccccn1' -o out",
        }

    return {
        "verdict": "NO_DEFECT_SIGNATURE",
        "defect": None,
        "logs_read": len(logs),
        "degenerate_torsions_seen": len(degenerate),
        "index_pairs_examined": pairs,
        "note": ("the AceDRG log carries no signature of a known AceDRG "
                 "defect, so this failure is most likely about the input. "
                 "A degenerate-torsion message alone is not a defect: "
                 "ordinary molecules with a three-membered ring raise it "
                 "and still succeed."),
    }


def selftest() -> int:
    """Arms: a defect, an ordinary three-ring success, no log at all,
    exposure without an out-of-range read, and a non-degenerate torsion.

    The third covers the empty case: a classifier that answered
    NO_DEFECT_SIGNATURE without reading a log would clear a failure it
    never examined.
    """
    import tempfile
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}"
              f"{(': ' + detail) if detail else ''}")

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)

        # 1. the defect
        d = root / "a" / "LIG_TMP"
        d.mkdir(parents=True)
        (d / "LIG_mol_0_cod.log").write_text(
            "Error: can not find the torsion of atoms: C2, C3, C4, and C2\n"
            "Tor 6\n iTor->atoms[0] 370857424\n iTor->atoms[1] 0\n")
        r = classify(root / "a", "LIG")
        check("a corrupt torsion index is reported as a defect",
              r["verdict"] == "DEFECT"
              and r["defect"] == "torsion_index_out_of_range", str(r["verdict"]))
        check("and it names the ring as implicated",
              r.get("ring_implicated") is True)

        # 2. an ordinary three-ring molecule that succeeded. It must not be
        #    called a defect, which would be a false positive against a
        #    correct run.
        d = root / "b" / "LIG_TMP"
        d.mkdir(parents=True)
        (d / "LIG_mol_0_cod.log").write_text(
            "Error: can not find the torsion of atoms: C2, C3, C4, and C2\n"
            "Tor 3\n iTor->atoms[0] 7\n iTor->atoms[1] 2\n")
        r = classify(root / "b", "LIG")
        check("a degenerate torsion ALONE is not called a defect",
              r["verdict"] == "NO_DEFECT_SIGNATURE", str(r["verdict"]))
        check("and the degenerate message is still counted",
              r.get("degenerate_torsions_seen") == 1)

        # 3. no log at all
        (root / "c").mkdir()
        r = classify(root / "c", "LIG")
        check("no log gives NO_LOG, not a clean bill",
              r["verdict"] == "NO_LOG" and r["defect"] is None, str(r["verdict"]))
        check("and it says where it looked",
              "LIG_TMP" in r.get("looked_in", ""))

        # 4. Exposure without an out-of-range read. The condition occurred
        #    and no destroyed element was read. It is still reported,
        #    because on a build without the fix this is the silent case.
        #    The result says which of the two it saw and does not assert
        #    that the build is affected, which the log cannot establish.
        d = root / "d" / "LIG_TMP"
        d.mkdir(parents=True)
        (d / "LIG_mol_0_cod.log").write_text(
            "tors idx 50\nxxxxTorsion seriNumb 51\n"
            "atom1 3\n atom2 4\natom 3 5\natom 4 6\n")
        r = classify(root / "d", "LIG")
        check("a stale lookup with no out-of-range read is still reported",
              r["verdict"] == "DEFECT", str(r["verdict"]))
        check("and is distinguished from the defect having fired",
              r.get("defect_fired") is False
              and r.get("index_shifted_pairs") == 1,
              f"fired={r.get('defect_fired')} "
              f"shifted={r.get('index_shifted_pairs')}")
        check("and it says the log cannot settle whether the build is "
              "affected, and gives the probe",
              "CC1(CC1)c1ncccn1" in
              r.get("how_to_tell_if_this_build_is_affected", ""))

        # 5. a non-degenerate 'can not find' must not be counted as one
        d = root / "e" / "LIG_TMP"
        d.mkdir(parents=True)
        (d / "LIG_mol_0_cod.log").write_text(
            "Error: can not find the torsion of atoms: C1, C2, C3, and C4\n")
        r = classify(root / "e", "LIG")
        check("a torsion with four distinct atoms is not degenerate",
              r.get("degenerate_torsions_seen") == 0,
              str(r.get("degenerate_torsions_seen")))

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that AceDRG still emits these "
          "strings. A future AceDRG that renames them makes every arm here "
          "pass and the classifier blind, which is why the reproducer is "
          "recorded in the result rather than only in a comment.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
