#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A negated sentence does not swallow a disagreement found beside it.

`consistency.ligand_provenance` compares where the coordinate file says a
component came from with where the accompanying text says it came from. A
sentence such as "the buffer contained no sulfate" names the component and
a stage while saying where it was not, so reading it as an attribution
would report agreement on a contradiction. The check therefore excludes
such a sentence and says it could not compare it.

The exclusion and the disagreement are reported independently. The
condition for reporting an excluded sentence holds whenever the two stage
sets are disjoint, which includes every disagreement. If the exclusion
ended the comparison, one negated sentence anywhere in the text would
suppress a contradiction read elsewhere in it: a model attributing a
sulfate to purification and a text attributing it to crystallisation would
yield only "a statement about its origin could not be compared, because it
is negated".

A sentence that could not be read does not cancel one that was. Both
findings are reported.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                # noqa: E402
from depverdict.checks import consistency                      # noqa: E402
from depverdict.checks.registry import Context                 # noqa: E402
from depverdict.cif import Cif                                 # noqa: E402

CIF_PURIFICATION = """data_test
_exptl_crystal_grow.pdbx_details
;The sulfate ions are ammonium sulfate carried over from protein
 purification by affinity chromatography.
;
"""
CIF_CRYSTALLISATION = """data_test
_exptl_crystal_grow.pdbx_details
;The sulfate derives from the ammonium sulfate crystallisation additive in
 the reservoir.
;
"""

NOTES_CRYST = ("Sulfate was present in the crystallisation drop as 0.1 M "
               "ammonium sulfate from the additive screen.")
NOTES_CRYST_NEGATED = (
    NOTES_CRYST
    + " The purification buffer itself contained no sulfate or phosphate.")
NOTES_ONLY_NEGATED = (
    "The purification buffer itself contained no sulfate or phosphate.")

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def run(cif_text: str, notes: str) -> list:
    """Run the check over a one-sulfate model with this text.

    The mmCIF is written to a temporary file and read back through the
    package's own `Cif`, rather than hand-building a view: a check reads
    its input the way the runner gives it, and a fixture that bypasses the
    reader tests a path no user takes.
    """
    import tempfile
    td = tempfile.mkdtemp()
    path = pathlib.Path(td) / "model.cif"
    path.write_text(cif_text)
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = "SO4", gemmi.SeqId(1, " ")
    res.het_flag = "H"
    atom = gemmi.Atom()
    atom.name, atom.element = "S", gemmi.Element("S")
    atom.pos = gemmi.Position(0, 0, 0)
    atom.occ, atom.b_iso = 1.0, 20.0
    res.add_atom(atom)
    ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    ctx = Context(model_path=str(path), st=st, cif=Cif(str(path)),
                  notes_text=notes)
    return consistency.ligand_provenance(ctx)


def kinds(findings: list) -> set:
    out = set()
    for f in findings:
        m = f.summary.lower()
        if "different stages" in m:
            out.add("disagreement")
        elif "could not be compared" in m:
            out.add("negation")
        elif "share a stage" in m or "agree" in m:
            out.add("agreement")
    return out


def main() -> int:
    try:
        plain = run(CIF_PURIFICATION, NOTES_CRYST)
    except Exception as exc:                                # noqa: BLE001
        print(f"the check could not be run ({type(exc).__name__}: {exc}). "
              f"NOT A PASS.")
        return 2

    # 1. The disagreement alone.
    check("a disagreement with no negated sentence is reported",
          "disagreement" in kinds(plain), str(kinds(plain)))

    # 2. The same disagreement, with one negated sentence added.
    masked = run(CIF_PURIFICATION, NOTES_CRYST_NEGATED)
    k = kinds(masked)
    check("a negated sentence does not suppress the disagreement",
          "disagreement" in k, f"reported {sorted(k) or 'nothing'}")
    check("the unreadable sentence is still reported beside it",
          "negation" in k, f"reported {sorted(k) or 'nothing'}")

    # 3. The negative control. A negated sentence with no disagreement
    #    reports the negation and does not report a disagreement.
    only_neg = run(CIF_PURIFICATION, NOTES_ONLY_NEGATED)
    k2 = kinds(only_neg)
    check("a negated sentence alone reports that it could not compare",
          "negation" in k2, f"reported {sorted(k2) or 'nothing'}")
    check("a negated sentence alone does not invent a disagreement",
          "disagreement" not in k2, f"reported {sorted(k2)}")

    # 4. A negated sentence is never read as agreement, with or without
    #    a disagreement beside it.
    check("a negated sentence is never read as agreement",
          "agreement" not in k2 and "agreement" not in k,
          f"{sorted(k2)} / {sorted(k)}")

    # 5. Sources naming the same stage are not reported as disagreeing.
    agree = run(CIF_CRYSTALLISATION, NOTES_CRYST)
    check("sources naming the same stage are not reported as disagreeing",
          "disagreement" not in kinds(agree), str(kinds(agree)))

    bad = [n for n, ok, _ in results if not ok]
    print(f"\n  {len(results) - len(bad)} of {len(results)} control(s) passed")
    if bad:
        print(f"  FAILED: {'; '.join(bad)}")
        return 1
    print("  a sentence that could not be read does not cancel a "
          "disagreement that was")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
