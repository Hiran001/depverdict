#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Keep the packaged guidance identical to the root guidance.

`depverdict/guidance/*.md` is what an installed wheel serves to a driving
model, and the root `INSTRUCTIONS.md` and `AGENT_BRIEF.md` are what a reader
of the repository sees. They are the same documents. The root copy is the
source and the packaged copy is written from it, so that the advice a
package serves is the advice the repository shows.

    scripts/sync_guidance.py            copy root -> packaged
    scripts/sync_guidance.py --check    exit 1 if they differ, change nothing

Exit 2 when a root document is absent, in which case nothing is compared.
The check runs in the fast gate and in CI.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAIRS = [("INSTRUCTIONS.md", "depverdict/guidance/INSTRUCTIONS.md"),
         ("AGENT_BRIEF.md", "depverdict/guidance/AGENT_BRIEF.md")]


def digest(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> int:
    check = "--check" in sys.argv
    differ, missing = [], []
    for src_rel, dst_rel in PAIRS:
        src, dst = ROOT / src_rel, ROOT / dst_rel
        if not src.exists():
            missing.append(src_rel)
            continue
        if not dst.exists() or digest(src) != digest(dst):
            differ.append((src_rel, dst_rel, src, dst))
    if missing:
        print(f"  source guidance absent: {', '.join(missing)}")
        print("  NOT A PASS: nothing was compared.")
        return 2
    if not differ:
        print(f"  {len(PAIRS)} guidance document(s) match their packaged copy")
        return 0
    for src_rel, dst_rel, src, dst in differ:
        if check:
            print(f"  DIFFERS  {src_rel} -> {dst_rel}")
        else:
            dst.write_bytes(src.read_bytes())
            print(f"  copied   {src_rel} -> {dst_rel}  ({digest(src)})")
    if check:
        print(f"\n  {len(differ)} packaged copy(ies) are out of date. Run "
              f"scripts/sync_guidance.py")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
