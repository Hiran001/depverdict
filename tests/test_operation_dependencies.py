#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every writing operation declares what it reads and what it disturbs.

An operation that clears one standard while degrading another is the
ordinary case: correcting an angle moves atoms, and moving atoms can
introduce a clash. The declarations let a loop re-measure the quantities
an operation can disturb, rather than every quantity or none, so the
cost of a correction is measured in the pass that made it.

The declarations are paths into the state record, the same names the
judging quantities use, so a declaration and the quantity it names are
one string.

An empty `disturbs` is undeclared, not safe. A caller that reads empty
as "disturbs nothing" has assumed what it should have checked, so an
empty declaration on an operation that writes coordinates is a failure
here unless the operation is named in `MOVES_NO_ATOM`. The one operation
whose declaration is empty, `refine.carry`, is named there.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict.orchestrate.catalogue import OPERATIONS, WRITES  # noqa: E402
    from depverdict.orchestrate import state as _state              # noqa: E402
except Exception as exc:                                          # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

#: Operations from which a clash is not reachable. Each is named with its
#: own reason, so the exemption is a list of reasons and a new entry
#: needs one. An operation named here may leave `disturbs` empty and is
#: not required to declare the clashscore. It may still declare it.
MOVES_NO_ATOM = {
    # Writes header rows only.
    "refine.carry",
    # Renames a dictionary's atoms to match the model's. The dictionary
    # changes and no coordinate does.
    "ligand.retarget",
    # Removes side-chain atoms. A deletion cannot create a contact. The
    # catalogue declares the clashscore for this operation and the next
    # all the same, because the score is a rate over a count that a
    # deletion changes.
    "sidechain.truncate",
    # Removes atoms at occupancy 0. Those atoms contribute nothing to
    # Fcalc, so the map does not change either. Measured on one entry:
    # clashscore, rotamer outliers, and R and R-free at zero refinement
    # cycles were each identical before and after.
    "model.drop_zero_occupancy",
    # Removes ordered waters the data does not support. A deletion cannot
    # create a steric overlap, and the route clears a clash by removing
    # the water that makes it.
    "solvent.prune",
    # Changes a component code and atom names. Every restraint lookup
    # keys on those, so what a later refinement is judged against
    # changes and no coordinate does. Measured on two structures: 8155
    # atoms in and 8155 out, and 3964 in and 3964 out, coordinates
    # identical to three decimal places, with every covalent link
    # declaration preserved. A clash is a distance between atoms and no
    # distance changes.
    "ligand.identify",
}

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    writers = [o for o in OPERATIONS if o.kind == WRITES]
    check("the catalogue has writing operations to check",
          len(writers) > 0, f"{len(writers)}")

    # 1. Every writer declares what it disturbs, and each one that does
    #    not is named in the failure.
    undeclared = sorted(o.id for o in writers
                        if not o.disturbs and o.id not in MOVES_NO_ATOM)
    check("every writing operation declares what it disturbs",
          not undeclared, f"undeclared: {undeclared}")

    # Every operation the exemption names is in the catalogue, so the
    # list cannot keep an entry for an operation that is absent.
    missing = sorted(MOVES_NO_ATOM - {o.id for o in OPERATIONS})
    check("the moves-no-atom exemption names operations that exist",
          not missing, f"named but absent: {missing}")

    # 2. The names are paths into the record, so a declaration and the
    #    quantity it names are one string. A path is accepted if its
    #    first segment is a top-level key the record uses.
    known_roots = {"standard_geometry", "independent_quality",
                   "global_fit", "density", "validation_flags"}
    bad = sorted({p for o in writers for p in (o.reads + o.disturbs)
                  if p.split(".")[0] not in known_roots})
    check("every declared path names a known record section",
          not bad, f"unknown: {bad}")

    # 3. Every judging quantity is disturbed by some operation. A
    #    quantity no operation can affect would return the same verdict
    #    whatever was done.
    judged = set(_state.JUDGING_QUANTITIES)
    disturbed = {p for o in writers for p in o.disturbs}
    unreachable = sorted(judged - disturbed)
    check("every judging quantity is disturbed by some operation",
          not unreachable, f"no operation disturbs: {unreachable}")

    # 4. An atom-moving operation declares the clashscore, because
    #    moving an atom can create a contact.
    clash = "independent_quality.clashscore"
    movers = [o for o in writers if o.id not in MOVES_NO_ATOM]
    no_clash = sorted(o.id for o in movers if clash not in o.disturbs)
    check("every atom-moving operation declares it can clash",
          not no_clash, f"do not: {no_clash}")

    # 5. Reads and disturbs are tuples, so a declaration cannot be a
    #    bare string that iterates into characters.
    wrong = sorted(o.id for o in OPERATIONS
                   if not isinstance(o.reads, tuple)
                   or not isinstance(o.disturbs, tuple))
    check("declarations are tuples, not bare strings",
          not wrong, f"not tuples: {wrong}")

    # 6. An operation may disturb what it reads: a refinement changes the
    #    R-free it was chosen on, and a flip changes the clashscore it
    #    was chosen on. At least one writing operation names a path in
    #    both `reads` and `disturbs`, which shows the declarations can
    #    express it.
    self_disturbing = [o.id for o in writers
                       if set(o.reads) & set(o.disturbs)]
    check("the model can express an operation that disturbs what it reads",
          bool(self_disturbing), "none does, which the rotamer and "
                                 "refinement operations should")

    bad_arms = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad_arms)} of {len(results)} control(s) "
          f"passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a declaration is "
          "COMPLETE. It establishes that every writing operation makes "
          "one, that the names resolve to the record, that an "
          "atom-moving operation admits it can clash, and that every "
          "judged quantity is reachable by something.")
    return 1 if bad_arms else 0


if __name__ == "__main__":
    raise SystemExit(main())
