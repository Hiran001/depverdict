#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The environment report never launches a program that opens a window.

Reading a version means running the program, and `coot -i` opens Coot's
main window. The environment report is called from the provenance stamp of
every benchmark run, so probing a graphical program would open windows on
the desktop of whoever runs a benchmark, with nothing on screen to explain
them. Graphical programs are therefore named and skipped, and the text
report gives the reason rather than calling the version unreadable.

Both directions are tested: a non-graphical program must still be probed,
so that the rule bounds version reporting without disabling it.

Run: ./.venv/bin/python -I tests/test_no_window_probes.py
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from depverdict import setup_cmd as S                           # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def main() -> int:
    check("the never-launch set names the viewers this suite ships beside",
          {"coot", "pymol", "ccp4mg"} <= S._NEVER_LAUNCH,
          f"{sorted(S._NEVER_LAUNCH)}")

    # A graphical program is not run. The probe is pointed at a script
    # that would write a file, and the file must not appear.
    import tempfile
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_win_"))
    marker = root / "it_ran"

    # The planted program is one this platform can run. Windows cannot
    # execute a `#!/bin/sh` script, and chmod is a no-op there, so a
    # batch file is planted instead. On Windows an executable carries an
    # extension, which the extension cases below cover.
    windows = sys.platform.startswith("win")
    suffix = ".bat" if windows else ""

    def plant(stem: str) -> pathlib.Path:
        q = root / f"{stem}{suffix}"
        if windows:
            q.write_text("@echo off\r\n"
                         f"echo ran > \"{marker}\"\r\n"
                         "echo version 1.2.3\r\n")
        else:
            q.write_text(f"#!/bin/sh\ntouch {marker}\n"
                         f"echo 'version 1.2.3'\n")
            q.chmod(0o755)
        return q

    fake = plant("coot")
    got = S._program_version(fake)
    check("a program named coot is not run at all",
          got is None and not marker.exists(),
          f"returned {got!r}, marker exists {marker.exists()}")

    # Every form the name takes on a platform that uses extensions. The
    # guard compares the lower-cased name both with and without its
    # extension, so `coot.exe` and `coot.bat`, the forms the program
    # takes on Windows, are refused as `coot` is.
    # Each one is planted and runnable, so that None can only mean the
    # name was refused. The probe returns None for an absent file too,
    # so a case pointed at a missing path would pass whether or not the
    # name was refused.
    for name in ("coot", "coot.exe", "coot.bat", "COOT.EXE", "Coot.Exe"):
        marker.unlink(missing_ok=True)
        q = root / name
        if windows:
            q.write_text("@echo off\r\n"
                         f"echo ran > \"{marker}\"\r\n"
                         "echo version 1.2.3\r\n")
        else:
            q.write_text(f"#!/bin/sh\ntouch {marker}\n"
                         f"echo 'version 1.2.3'\n")
            q.chmod(0o755)
        v = S._program_version(q)
        ran = marker.exists()
        check(f"a runnable program named {name} is refused by its name",
              v is None and not ran,
              "" if (v is None and not ran)
              else f"returned {v!r}, it ran {ran}")

    # The converse. The same program under another name is probed, so
    # the rule rests on the name and not on the probe being broken.
    other = plant("refmac5")
    got2 = S._program_version(other)
    check("a non-graphical program is still probed",
          got2 == "1.2.3" and marker.exists(),
          f"returned {got2!r}, marker exists {marker.exists()}")

    # The converse also holds with an extension, so the refusal is
    # specific to the names in the set.
    marker.unlink(missing_ok=True)
    ext = plant("refmac5" if windows else "refmac5.sh")
    if not windows:
        ext.chmod(0o755)
    got3 = S._program_version(ext)
    check("a non-graphical program with an extension is still probed",
          got3 == "1.2.3", f"returned {got3!r}")

    # The structured report carries no version for coot.
    data = S.doctor_data()
    pv = data.get("program_versions") or {}
    check("the structured report carries program versions",
          isinstance(pv, dict), f"{type(pv).__name__}")
    check("and coot is not among the versions it claims to have read",
          pv.get("coot") in (None, ""),
          f"coot {pv.get('coot')!r}")

    import shutil
    shutil.rmtree(root, ignore_errors=True)
    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether some other code path runs a "
          "graphical program. It covers the version probe only.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
