#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Replace a recorded absolute path with the project-relative one.

Rewrites the recorded paths of a JSON record and nothing else, so that a
record does not have to be regenerated, with every number in it, in order
to change a string. A regenerated record would differ in more than its
paths and would be harder to compare with the one it replaces.

Every value it touches is a filesystem location, never a measurement: only
the keys listed in `PATH_KEYS` are considered, and only a value that begins
with the home directory is rewritten. Each substitution is reported, with
the digest of the file before and after.

A file holding no such path is reported and left unwritten. A run that
rewrites nothing in any file exits 1 with NOT A PASS, because a transform
with nothing to do has not established anything about the files.

    ./.venv/bin/python -I bench/redact_paths.py FILE [FILE ...]
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HOME = str(pathlib.Path.home())

# Only these keys hold a path. Listed rather than matched, so a measurement
# whose value happens to look like a path is never touched.
PATH_KEYS = {"cwd", "interpreter", "command", "cache", "ccd_path", "ccd",
             "monomer_library", "directory", "sf_directory", "brief",
             "package", "path", "ccp4_root", "model", "maps", "output",
             "record",
             # The key list is the whole mechanism. A path written under
             # a key that is not listed is not rewritten, so a generator
             # that introduces a new path key has to add it here.
             "structure_factors", "sf", "report", "mapout", "hklout",
             "xyzout", "input", "round_record", "models", "maps_path"}

#: Keys whose value is a list of paths rather than one. walk() applies
#: `PATH_KEYS` to the members of a list under the list's own key, so of
#: these only `models`, which is in both sets, is rewritten.
PATH_LIST_KEYS = {"models", "inputs", "paths", "sources"}


def shorten(value: str) -> str:
    q = pathlib.Path(value)
    for cand in (q, q.resolve()):
        try:
            return str(cand.relative_to(ROOT))
        except ValueError:
            continue
    parts = q.resolve().parts
    return str(pathlib.Path(*parts[-2:])) if len(parts) > 1 else q.name


def walk(obj, changed, key=None):
    if isinstance(obj, dict):
        return {k: walk(v, changed, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [walk(v, changed, key) for v in obj]
    if (isinstance(obj, str) and key in PATH_KEYS
            and obj.startswith(HOME)):
        new = " ".join(shorten(a) if a.startswith(HOME) else a
                       for a in obj.split()) if key == "command" \
            else shorten(obj)
        changed.append((key, obj, new))
        return new
    return obj


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    total = 0
    for name in sys.argv[1:]:
        p = pathlib.Path(name)
        if not p.is_file():
            print(f"  {p} is absent")
            return 2
        before = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        data = json.loads(p.read_text())
        changed = []
        out = walk(data, changed)
        if not changed:
            print(f"  {p.name}: no recorded absolute path, nothing rewritten")
            continue
        p.write_text(json.dumps(out, indent=1))
        after = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  {p.name}: {before} -> {after}")
        for key, old, new in changed:
            print(f"      {key}: {old!r} -> {new!r}")
        total += len(changed)
    if not total:
        print("\n  NOT A PASS: nothing was rewritten, so nothing was "
              "established about these files.")
        return 1
    print(f"\n  {total} recorded path(s) rewritten. No measurement was "
          f"touched: every key rewritten is a filesystem location.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
