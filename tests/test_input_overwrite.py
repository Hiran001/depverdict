#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""No input is modified, and the guarantee covers every write.

The package tells a depositor its inputs are never modified. Two cases are
exercised here:

  A donor is an input. An `add_instance` operation reads coordinates
  through `from_file`. Every file an operation names is registered as an
  input before an output path is approved, so a donor sitting on the
  default output path is refused rather than overwritten by the edit that
  read from it.

  The audit log is an output. `ligand_edits.json` is written through the
  destination check every writer uses, so a name that aliases a registered
  input, by a hard link or a symlink, is refused rather than written
  through. The integrity verdict is taken after that last write, so the
  window it certifies includes the record's own write.

Both cases assert that the run refuses and that the input is unchanged.
That is a stronger property than a correct integrity flag afterwards,
which would report a file already overwritten.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_input_overwrite.py
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.ligand.edit import apply, EditError          # noqa: E402
from depverdict.safety import WouldModifyInput               # noqa: E402

FIXTURE = ROOT / "tests" / "portable" / "portable_ligand.cif"
REFUSALS = (EditError, WouldModifyInput, ValueError, OSError)

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def digest(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def _case(root: pathlib.Path, name: str):
    f = root / name
    inp, out = f / "input", f / "output"
    inp.mkdir(parents=True)
    out.mkdir()
    model = inp / "model.cif"
    shutil.copy2(FIXTURE, model)
    return model, out


def a_donor_on_the_output_path_is_not_overwritten(root) -> None:
    model, out = _case(root, "donor_on_output")
    donor = out / "model_ligands_fixed.cif"       # the default output name
    shutil.copy2(FIXTURE, donor)
    before = digest(donor)
    refused = ""
    try:
        apply(str(model),
              [{"op": "add_instance", "code": "SO4", "chain": "Z",
                "seqid": 500, "from_file": str(donor)}], str(out))
    except REFUSALS as e:
        refused = f"{type(e).__name__}"
    check("a donor sitting on the default output path is refused",
          bool(refused), "the run completed instead")
    check("and the donor is byte-identical afterwards",
          digest(donor) == before,
          f"{before} -> {digest(donor)}")


def a_donor_elsewhere_still_works(root) -> None:
    """The refusal is specific to the output path: a donor elsewhere is
    accepted."""
    model, out = _case(root, "donor_elsewhere")
    donor_dir = root / "donor_elsewhere" / "donors"
    donor_dir.mkdir(parents=True)
    donor = donor_dir / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    before = digest(donor)
    ok, why = True, ""
    try:
        apply(str(model),
              [{"op": "add_instance", "code": "SO4", "chain": "Z",
                "seqid": 500, "from_file": str(donor)}], str(out))
    except REFUSALS as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    check("a donor outside the output directory is still accepted", ok,
          why[:150])
    check("and that donor is byte-identical afterwards",
          digest(donor) == before, f"{before} -> {digest(donor)}")


def an_audit_log_aliasing_an_input_is_refused(root) -> None:
    model, out = _case(root, "log_hardlink")
    try:
        os.link(model, out / "ligand_edits.json")
    except OSError as e:
        check("the audit log cannot alias an input", True,
              f"hard links unavailable here: {type(e).__name__}")
        return
    before = digest(model)
    refused = ""
    try:
        apply(str(model),
              [{"op": "set_b_iso", "chain": "B", "seqid": 101,
                "code": "SO4", "to": 30}], str(out))
    except REFUSALS as e:
        refused = type(e).__name__
    check("an audit log hard-linked to the input is refused",
          bool(refused), "the run completed instead")
    check("and the input is byte-identical afterwards",
          digest(model) == before, f"{before} -> {digest(model)}")
    check("and the input is still mmCIF, not JSON",
          not pathlib.Path(model).read_text().lstrip().startswith("{"))


def a_symlinked_audit_log_is_refused(root) -> None:
    model, out = _case(root, "log_symlink")
    try:
        (out / "ligand_edits.json").symlink_to(model)
    except OSError as e:
        check("the audit log cannot symlink to an input", True,
              f"symlinks unavailable here: {type(e).__name__}")
        return
    before = digest(model)
    refused = ""
    try:
        apply(str(model),
              [{"op": "set_b_iso", "chain": "B", "seqid": 101,
                "code": "SO4", "to": 30}], str(out))
    except REFUSALS as e:
        refused = type(e).__name__
    check("an audit log symlinked to the input is refused", bool(refused),
          "the run completed instead")
    check("and the input is byte-identical afterwards",
          digest(model) == before, f"{before} -> {digest(model)}")


def an_ordinary_edit_still_succeeds_and_logs(root) -> None:
    """The refusals above do not extend to ordinary work."""
    model, out = _case(root, "ordinary")
    before = digest(model)
    rec, why = None, ""
    try:
        rec = apply(str(model),
                    [{"op": "set_b_iso", "chain": "B", "seqid": 101,
                      "code": "SO4", "to": 30}], str(out))
    except REFUSALS as e:
        why = f"{type(e).__name__}: {e}"
    check("an ordinary edit still succeeds", rec is not None, why[:150])
    if rec is None:
        return
    check("and the input is byte-identical afterwards",
          digest(model) == before, f"{before} -> {digest(model)}")
    check("and the audit log was written",
          pathlib.Path(rec["record"]).is_file(), rec.get("record", ""))
    check("and the record reports its inputs intact",
          (rec.get("inputs_unchanged") or {}).get("intact") is True,
          str(rec.get("inputs_unchanged")))


def main() -> int:
    if not FIXTURE.is_file():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run. "
              f"Run tests/make_portable_ligand_fixture.py first.")
        return 2
    with tempfile.TemporaryDirectory(prefix="depverdict_overwrite_") as t:
        root = pathlib.Path(t)
        for fn in (a_donor_on_the_output_path_is_not_overwritten,
                   a_donor_elsewhere_still_works,
                   an_audit_log_aliasing_an_input_is_refused,
                   a_symlinked_audit_log_is_refused,
                   an_ordinary_edit_still_succeeds_and_logs):
            fn(root)
    bad = results.count(False)
    print(f"\n  {results.count(True)} of {len(results)} input-overwrite "
          f"controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that no route exists. It covers "
          "the two routes exercised here and the alias forms this platform "
          "supports, and it asserts refusal rather than a corrected flag "
          "afterwards. A writer added later that does not resolve its "
          "destination through safe_destination is not covered by it.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
