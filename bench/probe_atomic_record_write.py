#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Control: the coverage record is replaced atomically, never truncated.

`pathlib.Path.write_text` opens with `w` and so truncates before writing.
A reader arriving inside that window finds a file that exists, is not
empty, and does not parse. The coverage scan therefore writes its record
through a temporary sibling and `os.replace`, and this control holds it to
that.

Asserted:

1. the generator's source, read from the file, contains no
   `out_path.write_text`, the direct write onto the record path;
2. `os.replace` is used, which is atomic within a filesystem;
3. the temporary it writes through is a sibling of the target, because
   `os.replace` across filesystems is not atomic and `/tmp` is routinely
   a different one;
4. the behaviour: a reader polling a path while a writer replaces a large
   payload under it never sees a short or unparseable file, whereas the
   same loop against `write_text` does.

Point 4 is a race. The truncating arm is therefore repeated, with the
number of rounds doubling from 50 over at most six attempts, until the
reader observes a failure. If it never does, the control cannot
distinguish the two writers and reports NOT A PASS.

    ./.venv/bin/python -I bench/probe_atomic_record_write.py
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GEN = ROOT / "bench" / "measure_mutation_coverage.py"


def _read_arm(path, stop, seen):
    while not stop.is_set():
        try:
            t = path.read_text()
        except FileNotFoundError:
            seen.add("absent")
            continue
        if not t:
            seen.add("empty")
            continue
        try:
            json.loads(t)
        except ValueError:
            seen.add("unparseable")


def _hammer(writer, payload, rounds):
    """Run `writer` against a path while a reader polls it. Returns what
    the reader saw."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="probe_atomic_"))
    target = d / "record.json"
    target.write_text(payload)
    seen, stop = set(), threading.Event()
    t = threading.Thread(target=_read_arm, args=(target, stop, seen))
    t.start()
    try:
        for _ in range(rounds):
            writer(target, payload)
            time.sleep(0.001)
    finally:
        stop.set()
        t.join()
    for q in d.iterdir():
        q.unlink()
    d.rmdir()
    return seen


def _truncating(target, payload):
    target.write_text(payload)


def _atomic(target, payload):
    tmp = target.with_name(target.name + ".partial")
    tmp.write_text(payload)
    os.replace(tmp, target)


def main() -> int:
    fail = []

    def check(label, ok, detail=""):
        print(("  ok       " if ok else "  FAILED   ") + label
              + (("  " + detail) if detail and not ok else ""))
        if not ok:
            fail.append(label)

    if not GEN.is_file():
        print("NOT A PASS: %s is absent." % GEN)
        return 2
    src = GEN.read_text()

    print("the generator's source, read from the file")
    m = re.search(r"out_path\.write_text", src)
    check("no direct write_text onto the record path", m is None,
          "line %s" % (src[:m.start()].count("\n") + 1 if m else "-"))
    check("os.replace is used", "os.replace(" in src)
    check("the temporary is a SIBLING of the target, not under /tmp",
          "out_path.with_name(" in src)

    print("\nthe behaviour, as a race")
    payload = json.dumps({"rows": [{"i": i, "pad": "x" * 200}
                                   for i in range(4000)]}, indent=1)
    print("  payload %d bytes" % len(payload))

    bad = set()
    rounds = 50
    for attempt in range(6):
        bad = _hammer(_truncating, payload, rounds)
        print("  truncating arm, %d rounds: reader saw %s"
              % (rounds, ", ".join(sorted(bad)) or "nothing wrong"))
        if bad:
            break
        rounds *= 2
    if not bad:
        print("\nNOT A PASS: the truncating arm never produced a short "
              "read on this machine, so this control cannot distinguish "
              "the two writers and establishes nothing. It is NOT "
              "evidence that the atomic write is unnecessary.")
        return 1

    good = _hammer(_atomic, payload, rounds)
    print("  atomic arm,     %d rounds: reader saw %s"
          % (rounds, ", ".join(sorted(good)) or "nothing wrong"))
    check("the atomic writer never exposes a short or unparseable file",
          not good, "saw %s" % ", ".join(sorted(good)))

    print()
    if fail:
        print("NOT A PASS: %d control(s) failed: %s"
              % (len(fail), ", ".join(fail)))
        return 1
    print("every control passes. The truncating writer was caught "
          "exposing %s and the atomic one exposed nothing over the same "
          "number of rounds." % ", ".join(sorted(bad)))
    print("WHAT THIS DOES NOT CHECK: that os.replace is atomic on every "
          "filesystem. It is atomic within one, which is why the "
          "temporary must be a sibling, and that is asserted above from "
          "the source rather than assumed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
