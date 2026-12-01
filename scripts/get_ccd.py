#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Fetch the wwPDB Chemical Component Dictionary. Runs on any platform.

scripts/get_ccd.sh performs the same operation and needs a POSIX shell. This
script is the portable route and is the one the documentation refers to.

components.cif is public reference data published by the wwPDB: the
dictionary the archive validates every deposition against, about 113 MB
compressed. The download sends no user file and uses no credential. It is a
separate setup step that the user runs deliberately. The installed package
imports no network library, which tests/test_suite.py asserts.

A CCP4 installation already provides a dictionary. The copy CCP4 bundles is
a snapshot of its own release cycle rather than the archive's current file,
and depverdict uses whichever available copy defines the most components.

Usage:
  python3 scripts/get_ccd.py            fetch if absent, else report
  python3 scripts/get_ccd.py --refresh  replace what is there
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import os
import pathlib
import shutil
import sys
import urllib.error
import urllib.request

URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
MIRROR = "https://files.rcsb.org/pub/pdb/data/monomers/components.cif.gz"
MIN_COMPONENTS = 30_000
STALE_DAYS = 90


def cache_dir() -> pathlib.Path:
    """Where the dictionary is written on this platform.

    `$XDG_CACHE_HOME/depverdict` where that variable is set. Otherwise
    `~/Library/Caches/depverdict` on macOS, `%LOCALAPPDATA%/depverdict` on
    Windows and `~/.cache/depverdict` elsewhere. The package's own search
    reads `$HOME/.cache/depverdict/components.cif`. A file written to one of
    the other locations is selected by setting `DEPVERDICT_CCD` to its path.
    """
    env = os.environ.get("XDG_CACHE_HOME")
    if env:
        return pathlib.Path(env) / "depverdict"
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Caches" / "depverdict"
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(
            pathlib.Path.home() / "AppData" / "Local")
        return pathlib.Path(base) / "depverdict"
    return pathlib.Path.home() / ".cache" / "depverdict"


def count_components(path: pathlib.Path) -> int:
    """How many components the file defines, counted not estimated."""
    n = 0
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("data_"):
                n += 1
    return n


def assert_complete(path: pathlib.Path) -> bool:
    """Require a complete dictionary: at least MIN_COMPONENTS components.

    Checked on both paths, the download and the copy already present. A copy
    on disk has unknown provenance: an interrupted run leaves a partial file,
    and a proxy can save an error page under a .cif name. Either would make
    ligand lookups miss.
    """
    n = count_components(path)
    if n < MIN_COMPONENTS:
        print(f"!! {path} defines only {n} components, which is not a "
              f"complete dictionary (expect roughly 50,000).")
        print("   It is truncated, or it is an error page saved with a .cif "
              "name. Re-run with --refresh to replace it.")
        return False
    print(f"components: {n}")
    return True


def report_age(path: pathlib.Path) -> None:
    ts = datetime.datetime.fromtimestamp(path.stat().st_mtime)
    days = (datetime.datetime.now() - ts).days
    print(f"written: {ts:%Y-%m-%d} ({days} days ago)")
    if days > STALE_DAYS:
        print(f"NOTE: this copy is over {STALE_DAYS} days old. A component "
              f"released since then reads as absent, and an absence is "
              f"reported as a blocking finding. Re-run with --refresh.")


def download(dest: pathlib.Path) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in (URL, MIRROR):
        print(f"==> downloading from {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as r, \
                    open(tmp, "wb") as out:
                shutil.copyfileobj(r, out)
        except (urllib.error.URLError, OSError) as e:
            print(f"    failed: {type(e).__name__}: {e}")
            tmp.unlink(missing_ok=True)
            continue
        print("==> unpacking")
        try:
            with gzip.open(tmp, "rb") as gz, open(dest, "wb") as out:
                shutil.copyfileobj(gz, out)
        except OSError as e:
            print(f"    could not unpack: {e}")
            tmp.unlink(missing_ok=True)
            dest.unlink(missing_ok=True)
            continue
        tmp.unlink(missing_ok=True)
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true",
                    help="replace an existing copy")
    a = ap.parse_args()

    dest = cache_dir() / "components.cif"
    if dest.is_file() and dest.stat().st_size > 0 and not a.refresh:
        print(f"already present: {dest}")
        if not assert_complete(dest):
            return 1
        report_age(dest)
        print("Re-run with --refresh to replace it.")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    if a.refresh and dest.exists():
        print(f"==> --refresh: replacing {dest}")
        dest.unlink()

    print(f"==> fetching the wwPDB Chemical Component Dictionary to {dest}")
    print("    This is public reference data. Nothing of yours is sent.")
    if not download(dest):
        print("NOT A PASS: no dictionary was fetched, so ligand chemistry "
              "will be reported as UNCHECKED rather than as correct.")
        return 1
    if not assert_complete(dest):
        return 1

    print(f"\n==> done. {dest}")
    print("    depverdict looks there automatically.")
    print("    PRECEDENCE: the most complete dictionary available is used, "
          "not the first one found, so a CCP4 installation's bundled "
          "snapshot does not mask this copy when this one is fuller.")
    print("    Confirm which copy is in use with:  depverdict --doctor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
