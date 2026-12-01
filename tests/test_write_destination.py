#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A writer writes inside its approved directory and nowhere else.

The output directory is checked when it is given. That check says nothing
about the file name placed inside it: an absolute name replaces the
directory outright, because that is what joining a path does, and a name
containing `..` climbs out of it. A writer whose directory was approved
could then write somewhere else, including over one of its own inputs.

One validator, `safety.safe_destination`, turns a directory and a name
into a destination, and a writer that takes a name calls it. A control
covering one writer establishes nothing about the next, so two are
exercised here, the ligand edit and the annotation carry, each with a
parent-directory name, an absolute name and a nested name. The validator
is then called directly for a hard link onto a registered input.

Both directions are asserted. A control that only shows a bad name refused
cannot tell a working rule from one that refuses everything, so an
ordinary name is required to succeed, for the ligand edit and for the
validator, in the same run.

Run: ./.venv/bin/python -I tests/test_write_destination.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from depverdict.ligand.edit import EditError, apply   # noqa: E402
from depverdict.refine.carry import CarryRefused, carry   # noqa: E402
from depverdict.safety import (ReadOnlyGuard, UnsafeDestination,   # noqa: E402
                             safe_destination)

FIXTURE = pathlib.Path(__file__).resolve().parent / "synthetic" / "synthetic.cif"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_dest_"))
    try:
        src = root / "in" / "m.cif"
        out = root / "out"
        src.parent.mkdir()
        out.mkdir()
        shutil.copy2(FIXTURE, src)
        before = src.read_bytes()

        for label, name in (("a parent-directory name", "../escaped.cif"),
                            ("an absolute name", str(src)),
                            ("a nested name", "sub/x.cif")):
            try:
                apply(str(src), [], str(out), out_name=name)
                check(label + " is refused", False, "it was written")
            except EditError as exc:
                check(label + " is refused", True, str(exc)[:58])

        check("nothing was written outside the output directory",
              not (root / "escaped.cif").exists())
        check("the input is byte-identical", src.read_bytes() == before)

        try:
            apply(str(src), [], str(out), out_name="fixed.cif")
            check("an ordinary name is written", (out / "fixed.cif").exists())
        except EditError as exc:
            check("an ordinary name is written", False, str(exc)[:58])

        # The annotation carry is a second writer with its own call to the
        # validator. An absolute out_name that names the annotated input
        # would overwrite an input, so it is one of the three names.
        ann = root / "in" / "annotated.cif"
        shutil.copy2(FIXTURE, ann)
        ann_before = ann.read_bytes()
        for label, name in (("the carry refuses a parent-directory name",
                             "../escaped.mmcif"),
                            ("the carry refuses an absolute name", str(ann)),
                            ("the carry refuses a nested name", "s/x.mmcif")):
            try:
                carry(str(src), str(ann), str(out), out_name=name)
                check(label, False, "it was written")
            except CarryRefused as exc:
                check(label, True, str(exc)[:52])
            except Exception as exc:                      # noqa: BLE001
                # An exception of another type is not this refusal.
                check(label, False,
                      f"refused as {type(exc).__name__}: {str(exc)[:40]}")
        check("the carry's annotated input is byte-identical",
              ann.read_bytes() == ann_before)
        check("and nothing escaped the output directory",
              not (root / "escaped.mmcif").exists())

        # The validator itself, called directly, for two cases: a
        # registered input under another name, which no writer above
        # reaches, and an ordinary name, whose returned path is compared
        # with the resolved destination.
        g = ReadOnlyGuard()
        g.register(str(src))
        link = out / "alias.cif"
        made_link = False
        try:
            link.hardlink_to(src)
            made_link = True
        except (OSError, NotImplementedError, AttributeError):
            pass
        if made_link:
            try:
                safe_destination(out, "alias.cif", g)
                check("a hardlink onto a registered input is refused",
                      False, "it was accepted")
            except UnsafeDestination as exc:
                check("a hardlink onto a registered input is refused",
                      True, str(exc)[:52])
            link.unlink()
        else:
            print("  note  hardlinks are unavailable here, so the alias "
                  "case did not run and is NOT counted as a pass")
        try:
            got = safe_destination(out, "plain.cif", g)
            check("the validator accepts an ordinary name",
                  got == (out / "plain.cif").resolve(), str(got))
        except UnsafeDestination as exc:
            check("the validator accepts an ordinary name", False,
                  str(exc)[:52])

        # A writer names its output after its input's stem with a suffix
        # of its own, so a run that keeps many cycles grows the name by
        # one suffix per kept cycle, past NAME_MAX (255 bytes).
        stem = "model" + "_geometry_fixed" * 19
        long1 = ".candidate." + stem + ".cif"
        long2 = ".candidate." + stem[:120] + "X" + stem[121:] + ".cif"
        name = ("a name grown past NAME_MAX is shortened, writable, and "
                "keeps its prefix and extension")
        try:
            d1 = safe_destination(out, long1)
            d1.write_text("x")
            check(name, len(d1.name.encode()) <= 255
                  and d1.name.startswith(".candidate.")
                  and d1.name.endswith(".cif"), d1.name[:40])
            check("two long names differing in the middle stay distinct",
                  safe_destination(out, long2) != d1)
            check("the shortening is deterministic",
                  safe_destination(out, long1) == d1)
        except (UnsafeDestination, OSError) as exc:
            check(name, False, f"{type(exc).__name__}: {exc}"[:60])
        try:
            safe_destination(out, "a" * 150 + "/" + "b" * 150 + ".cif")
            check("a long name carrying a separator is still refused",
                  False, "it was accepted")
        except UnsafeDestination as exc:
            check("a long name carrying a separator is still refused",
                  True, str(exc)[:52])
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: a writer that builds its own name "
          "and does not take one, and a race in which the destination "
          "becomes an alias between the check and the write.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
