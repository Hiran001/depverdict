#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.format.tls_needs_anisou.

The condition: a coordinate file stating TLS groups must carry the
anisotropic displacement parameters they imply. Without them the displacement
parameters are ambiguous, because a file refined with TLS can state either
the residual value or the total and nothing in the file says which. OneDep
refuses such a file.

It is the state a refinement program produces by default. *REFMAC5* writes
residual B factors and the TLS tensors separately and does not carry the
anisotropic loop through unless asked, so a model that goes in with one comes
out without it.

The arms. Beside the arms that must fire there are three that must not: TLS
with anisotropic parameters present, an ordinary isotropic refinement with
neither, and an anisotropic refinement with no TLS. Each is a file a
depositor legitimately submits, so a blocker against any of them would be a
false finding.

On an empty input. The check reads mmCIF categories, so on a PDB-format
model or an mmCIF that could not be parsed there is nothing to read. It
declares `requires=("cif",)`, which makes the framework report it UNCHECKED
rather than passed. That declaration is asserted here, so that a check which
could not run is not counted as one that found nothing.

Run: ./.venv/bin/python -I tests/test_tls_anisou.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.cif import Cif                                  # noqa: E402
from depverdict.checks import format as fmt                     # noqa: E402
from depverdict.checks.registry import (BLOCKER, Context,        # noqa: E402
                                      _REGISTRY)

ATOMS = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 1.000 1.000 1.000 1.00 20.00 1 A N 1
ATOM 2 C CA . ALA A 1 1 2.000 2.000 2.000 1.00 20.00 1 A CA 1
"""

ANISOU = """loop_
_atom_site_anisotrop.id
_atom_site_anisotrop.U[1][1]
_atom_site_anisotrop.U[2][2]
_atom_site_anisotrop.U[3][3]
_atom_site_anisotrop.U[1][2]
_atom_site_anisotrop.U[1][3]
_atom_site_anisotrop.U[2][3]
1 0.2500 0.2500 0.2500 0.0000 0.0000 0.0000
2 0.2500 0.2500 0.2500 0.0000 0.0000 0.0000
"""

#: Two spellings of the same header fact. A file carrying only the second
#: must block exactly as one carrying the first, or the condition is
#: satisfiable by choosing a category name.
TLS = {
    "_pdbx_refine_tls": """loop_
_pdbx_refine_tls.id
_pdbx_refine_tls.method
1 refined
2 refined
""",
    "_pdbx_refine_tls_group": """loop_
_pdbx_refine_tls_group.id
_pdbx_refine_tls_group.refine_tls_id
1 1
2 2
3 2
""",
}

fails: list = []
n = 0


def check(name: str, cond, detail: str = "") -> None:
    global n
    n += 1
    cond = bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}{(': ' + detail) if detail else ''}")


def build(path: pathlib.Path, tls: str | None, anisou: bool) -> pathlib.Path:
    body = "data_TEST\n_entry.id TEST\n"
    if tls is not None:
        body += TLS[tls]
    body += ATOMS
    if anisou:
        body += ANISOU
    path.write_text(body)
    return path


def findings(path: pathlib.Path) -> list:
    return fmt.tls_needs_anisou(Context(model_path=str(path), cif=Cif(str(path))))


def main() -> int:
    t = pathlib.Path(tempfile.mkdtemp(prefix="tlsanisou_"))

    # ---- The condition, in both spellings of the header category.
    for cat in TLS:
        got = findings(build(t / f"blocks_{cat}.cif", cat, anisou=False))
        check(f"TLS stated as {cat} with no anisotropic loop blocks",
              len(got) == 1 and got[0].severity == BLOCKER,
              f"{len(got)} finding(s)"
              + (f", {got[0].severity}" if got else ""))

    # The evidence is derived from the file, not a fixed sentence. The two
    # fixtures declare different numbers of groups, so a hardcoded message
    # cannot satisfy both.
    a = findings(build(t / "n_a.cif", "_pdbx_refine_tls", anisou=False))
    b = findings(build(t / "n_b.cif", "_pdbx_refine_tls_group", anisou=False))
    check("the evidence states the number of TLS records the file carries",
          a and b and "2 TLS group record(s)" in a[0].evidence
          and "3 TLS group record(s)" in b[0].evidence,
          f"{a[0].evidence[:24]!r} / {b[0].evidence[:24]!r}"
          if a and b else "a finding was absent")

    check("the fix names both ways out and names the system that refuses it",
          a and "TLSANL" in a[0].fix
          and ("remove" in a[0].fix and "records" in a[0].fix)
          and "OneDep" in a[0].fix)
    check("and it names the diagnostic that decides between them, because "
          "which route is right is a fact about the file rather than the "
          "depositor's preference",
          a and "diagnose_tls" in a[0].fix
          and "not interchangeable" in a[0].fix.lower())
    check("the finding points at the category a depositor must add",
          a and a[0].where == "_atom_site_anisotrop", a[0].where if a else "")

    # ---- The arms that must not fire. Each is a legitimate deposition.
    check("TLS with the anisotropic loop present does not block",
          findings(build(t / "tls_aniso.cif", "_pdbx_refine_tls",
                         anisou=True)) == [])
    check("an isotropic refinement with neither does not block",
          findings(build(t / "plain.cif", None, anisou=False)) == [])
    check("an anisotropic refinement with no TLS does not block",
          findings(build(t / "aniso_only.cif", None, anisou=True)) == [])

    # ---- The negative control for the passing arm. A pass is informative
    #      only if the same file fails once the thing it depends on is
    #      taken away, so the anisotropic loop is removed from the file
    #      that passed and the verdict must flip.
    p = t / "tls_aniso.cif"
    before = findings(p)
    p.write_text(p.read_text().replace(ANISOU, ""))
    after = findings(p)
    check("removing the anisotropic loop from the passing file flips it "
          "to a blocker",
          before == [] and len(after) == 1
          and after[0].severity == BLOCKER,
          f"{len(before)} finding(s) with the loop, {len(after)} without")

    # ---- On an input it cannot read. The check returns no findings, and
    #      its declared requirement is what marks it UNCHECKED.
    reg = {name: req for name, _fn, req in _REGISTRY}
    check("the check declares it requires mmCIF, so a model it cannot read "
          "is reported UNCHECKED rather than passed",
          "cif" in (reg.get("format.tls_needs_anisou") or ()),
          f"requires={reg.get('format.tls_needs_anisou')}")
    check("and with no parsed mmCIF it returns no findings rather than "
          "raising",
          fmt.tls_needs_anisou(Context(model_path="none.pdb", cif=None)) == [])

    print(f"\n  {n - len(fails)} of {n} controls pass")
    if fails:
        print("    FAILED: " + "; ".join(fails))
    print("  WHAT THIS DOES NOT ESTABLISH: that OneDep's rule is exactly "
          "this one. The condition is taken from the policy page and from a "
          "refusal observed on a real submission; no machine-readable "
          "statement of it is published, so the check is as good as that "
          "reading and no better.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
