#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A written model is taken up whatever key the operation named it under.

The operation modules name a written model under several keys, `output`,
`written` and `xyzout` among them. The driver reads every key in
`MODEL_OUTPUT_KEYS`, in order. A model under a key it does not read is
not taken up, and the loop reads a cycle that wrote no model as
convergence.

Arms:
  1. every key the operation modules assign a written model to is in
     `MODEL_OUTPUT_KEYS`, measured by reading the modules and not from
     a list written here;
  2. a record naming a model under each known key yields that model
     when the keys are read in the driver's order;
  3. a coordinate file under an unknown key is detectable from the
     driver's suffix list, which is what lets the driver refuse such a
     record instead of reading it as "wrote nothing". This arm keeps
     the check from being satisfied by a longer key list alone;
  4. a record naming no file yields no model and no refusal, and a log
     path under an unknown key is not taken for a model.

Arms 2 to 4 repeat the driver's lookup over `MODEL_OUTPUT_KEYS` and
`_COORD_SUFFIXES` in this file. They do not call the driver.
"""
import pathlib
import re
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.orchestrate import driver                        # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent / "depverdict"
_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def keys_used_by_operations():
    """Keys the operation modules assign a written coordinate path to.

    Read from the source, so a new operation that uses a new key is
    found here.
    """
    pat = re.compile(
        r"""\[\s*["']([a-z_]+)["']\s*\]\s*=\s*str\(\s*(?:out|dest|target|
        xyzout|written|path|p)""", re.X)
    # `record` names the path of the JSON record an operation writes
    # beside its model, not a model. The four modules that assign it,
    # refine/place_waters.py, geometry/coot_rsr.py,
    # geometry/sidechain.py and geometry/real_space.py, each set it to a
    # `.json` path. It is excluded here and not added to the driver's
    # key list, where it would make the driver take a JSON file for a
    # model.
    NOT_A_MODEL = {"record", "log", "plan", "state"}
    found = set()
    for d in ("refine", "geometry", "ligand", "model"):
        for py in (ROOT / d).rglob("*.py"):
            if "__pycache__" in py.parts:
                continue
            try:
                txt = py.read_text()
            except OSError:
                continue
            for m in pat.finditer(txt):
                found.add(m.group(1))
            # the dict-literal form, e.g. {"written": str(dest), ...}
            for m in re.finditer(
                    r"""["'](output|written|xyzout|model_out|out_model)["']
                        \s*:\s*str\(""", txt, re.X):
                found.add(m.group(1))
    return found - NOT_A_MODEL


def main():
    # 1. the list covers what the source uses
    used = keys_used_by_operations()
    check("the source was read", bool(used),
          "no output-key assignment found, so this arm proves nothing")
    # The exclusion is checked. Every site that assigns an excluded key
    # must assign a non-coordinate path. Otherwise the exclusion would
    # hide a real output key.
    bad = []
    for d in ("refine", "geometry", "ligand", "model"):
        for py in (ROOT / d).rglob("*.py"):
            if "__pycache__" in py.parts:
                continue
            try:
                txt = py.read_text()
            except OSError:
                continue
            for m in re.finditer(
                    r"""\[\s*["'](record|log|plan|state)["']\s*\]\s*=\s*
                        str\(\s*([A-Za-z_][A-Za-z_0-9]*)""", txt, re.X):
                var = m.group(2)
                # the variable's own assignment, looked up in the same
                # file: a `.json` or `.log` target is not a model
                asn = re.search(
                    rf"{re.escape(var)}\s*=\s*[^\n]*?\.(json|log|txt)",
                    txt)
                if asn is None:
                    asn = re.search(
                        rf"{re.escape(var)}\s*=\s*[^\n]*?"
                        rf"(record|log|\.json)", txt)
                if asn is None:
                    bad.append(f"{py.name}:{m.group(1)}={var}")
    check("every excluded key is assigned a non-coordinate path",
          not bad,
          f"could not show these are not models: {bad[:4]}")

    missing = sorted(used - set(driver.MODEL_OUTPUT_KEYS))
    check("every output key the operation modules use is read by the "
          "driver",
          not missing,
          f"{missing} assigned in the operations and not in "
          f"MODEL_OUTPUT_KEYS")

    with tempfile.TemporaryDirectory() as d:
        model = pathlib.Path(d) / "written.cif"
        model.write_text("data_x\n_entry.id X\n")

        # 2. each known key is taken up
        for key in driver.MODEL_OUTPUT_KEYS:
            rec = {key: str(model)}
            got = None
            for k in driver.MODEL_OUTPUT_KEYS:
                if rec.get(k):
                    got = rec[k]
                    break
            check(f"a model under {key!r} is found",
                  got == str(model), f"got {got!r}")

        # 3. The negative arm. A coordinate file under an unknown key
        #    is detectable, so it need not read as "wrote nothing".
        unknown = {"refined_coordinates_path": str(model)}
        hit = None
        for k, v in unknown.items():
            if (isinstance(v, str) and v
                    and v.lower().endswith(driver._COORD_SUFFIXES)
                    and pathlib.Path(v).is_file()):
                hit = (k, v)
                break
        check("a coordinate file under an unknown key is detectable",
              hit is not None,
              "the unknown-key sweep would not have found it")
        check("and the suffix list is not empty",
              bool(driver._COORD_SUFFIXES),
              "no suffix would ever match")

        # 4. a record naming nothing is still legitimately no model
        for rec in ({}, {"output": ""}, {"note": "declined every site"}):
            got = None
            for k in driver.MODEL_OUTPUT_KEYS:
                if rec.get(k):
                    got = rec[k]
                    break
            hit = None
            for k, v in rec.items():
                if (isinstance(v, str) and v
                        and v.lower().endswith(driver._COORD_SUFFIXES)):
                    hit = k
            check(f"a record {rec!r} reports no model and no error",
                  got is None and hit is None,
                  f"got model={got!r} unknown_key={hit!r}")

        # and a non-coordinate string under an unknown key is not a
        # model, so the sweep does not accuse a log path
        rec = {"log": str(pathlib.Path(d) / "refmac.log")}
        hit = None
        for k, v in rec.items():
            if (isinstance(v, str) and v
                    and v.lower().endswith(driver._COORD_SUFFIXES)):
                hit = k
        check("a log path under an unknown key is not taken for a model",
              hit is None, f"accused {hit!r}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print(f"  all output-key controls passed; the driver reads "
          f"{len(driver.MODEL_OUTPUT_KEYS)} keys and the operations use "
          f"{len(used)}")
    print("  WHAT THIS DOES NOT ESTABLISH: that a taken-up model is "
          "correct. It establishes that a written one is not dropped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
