#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.consistency.numbers_across_files.

Crystallographers write the two R factors together far more often than
separately. Against `R-work / R-free ........ 0.2352 / 0.2749`, a pattern
that reads forward from the `R-free` label matches the label, skips the
dots and captures `0.2352`, which is the R-work value, and would report a
conflict on a package whose text and model header agree exactly.

The paired form is therefore matched first and its span removed before the
single-label patterns run. The label pattern also accepts an underscore,
so `R_free` is read.

Run: ./.venv/bin/python -I tests/test_consistency.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.checks import consistency as C  # noqa: E402


class FakeCif:
    """Only what this check reads: one value per (category, item)."""

    def __init__(self, values):
        self.values = values

    def column(self, cat, item):
        v = self.values.get((cat, item))
        return [str(v)] if v is not None else []


def ctx_for(notes: str, rwork=0.2352, rfree=0.2749):
    from depverdict.checks.registry import Context
    return Context(model_path="t.cif", notes_text=notes,
                   cif=FakeCif({("_refine", "ls_R_factor_R_work"): rwork,
                                ("_refine", "ls_R_factor_R_free"): rfree}))


def run(notes, **kw):
    return C.numbers_across_files(ctx_for(notes, **kw))


class FakeRes:
    def __init__(self, name, het="H"):
        self.name = name
        self.het_flag = het


class FakeModel:
    """One chain of residues, which is all ligand_provenance reads."""

    def __init__(self, residues):
        self._res = residues

    def __iter__(self):
        return iter([self._res])


class FakeSt:
    def __init__(self, residues):
        self._m = FakeModel(residues)

    def __getitem__(self, i):
        return self._m


def prov_ctx(cif_details: str, notes: str, comps=("SO4",)):
    """A context for ligand_provenance: a grow record, some text, a het set."""
    from depverdict.checks.registry import Context
    return Context(
        model_path="t.cif", notes_text=notes,
        st=FakeSt([FakeRes(c) for c in comps]),
        cif=FakeCif({("_exptl_crystal_grow", "pdbx_details"): cif_details}))


PROV_CIF_PURIFICATION = (
    "0.2 M CaCl2, 0.05 M HEPES pH 7.5, 28% PEG 400. The sulfate ions in the "
    "model derive from ammonium sulfate used during protein purification.")
PROV_CIF_ADDITIVE = (
    "0.2 M CaCl2, 0.05 M HEPES pH 7.5, 28% PEG 400, supplemented with 0.1 M "
    "ammonium sulfate as a crystallisation additive. The sulfate ions in the "
    "model derive from this additive.")
# Phrased as a methods section phrases it: the sentence that mentions the
# component also names the stage it came from. The comparison is lexical and
# sentence-scoped, which PROV_NOTES_NEGATED below pins down.
PROV_NOTES_ADDITIVE = (
    "Crystals were grown with 0.1 M ammonium sulfate added as a "
    "crystallisation additive, which is the source of the modelled sulfate "
    "ions. No sulfate was present at any earlier step.")
PROV_NOTES_NEGATED = (
    "Purification buffers contained no sulfate at any step. Crystals were "
    "grown with 0.1 M ammonium sulfate added as a crystallisation additive, "
    "which is the source of the modelled sulfate ions.")


def provenance_controls(check):
    """Controls for consistency.ligand_provenance.

    Covered: a disagreement over provenance, agreement, a component the
    text does not name, a negated sentence, and the declared requirement
    for the text.
    """
    from depverdict.checks.registry import Context, _REGISTRY, unmet

    out = C.ligand_provenance(
        prov_ctx(PROV_CIF_PURIFICATION, PROV_NOTES_ADDITIVE))
    warn = [f for f in out if f.severity == "WARNING"]
    check("a disagreement over provenance is a WARNING", len(warn) == 1,
          f"got {[(f.severity, f.summary) for f in out]}")
    check("the finding names the component",
          bool(warn) and "SO4" in warn[0].summary)
    check("the evidence states both attributions",
          bool(warn) and "purification" in warn[0].evidence
          and "crystallisation" in warn[0].evidence,
          warn[0].evidence if warn else "")

    ok = C.ligand_provenance(prov_ctx(PROV_CIF_ADDITIVE, PROV_NOTES_ADDITIVE))
    check("agreement is reported, not silence",
          len(ok) == 1 and ok[0].severity == "INFO",
          f"got {[(f.severity, f.summary) for f in ok]}")

    # A component the text never mentions is not agreement. The check
    # reports that it compared nothing, at a severity the verdict counts
    # as missing coverage, so an unrelated document does not satisfy the
    # requirement for the text.
    quiet = C.ligand_provenance(
        prov_ctx(PROV_CIF_ADDITIVE, "The protein was purified to homogeneity."))
    check("a component absent from the text is reported as uncompared",
          len(quiet) == 1 and quiet[0].severity == "UNCHECKED"
          and "names none of the modelled components" in quiet[0].summary,
          f"got {[(f.severity, f.summary) for f in quiet]}")

    # A negated sentence is not an attribution. "Purification buffers
    # contained no sulfate" names the component and the stage, and
    # reading it as an attribution would overlap a model that says the
    # sulfate came from purification and report agreement over a
    # contradiction. Such a sentence is excluded, and the check reports
    # that it could not be compared.
    #
    # The fixture carries both a negated sentence and a real
    # disagreement: the model says purification and the text attributes
    # the sulfate to a crystallisation additive. A sentence that could not
    # be read does not cancel one that was, so two findings are expected.
    # The negation-only case, where no disagreement exists, is covered by
    # tests/test_provenance_negation_does_not_mask.py, which also asserts
    # that a negated sentence is never read as agreement.
    negated = C.ligand_provenance(
        prov_ctx(PROV_CIF_PURIFICATION, PROV_NOTES_NEGATED))
    summaries = [f.summary for f in negated]
    check("a negated statement is reported as uncomparable, not agreed",
          len(negated) == 2
          and all(f.severity == "WARNING" for f in negated)
          and any("could not be compared" in m for m in summaries)
          and any("different stages" in m for m in summaries),
          f"got {[(f.severity, f.summary) for f in negated]}")

    import depverdict.run  # noqa: F401
    for name in ("consistency.ligand_provenance",
                 "consistency.numbers_across_files"):
        req = [r for n, _, r in _REGISTRY if n == name]
        check(f"{name} declares it needs the text",
              bool(req) and "notes" in req[0], f"declares {req}")

    empty = Context(model_path="t.cif", notes_text="",
                    cif=FakeCif({}), st=FakeSt([FakeRes("SO4")]))
    got = unmet(empty, ("cif", "notes"))
    check("with no text supplied, the requirement is unmet",
          got == ["notes"], f"unmet reported {got}")


def main() -> int:
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    # 1. The paired form, in the shape a deposition package writes it.
    #    Both files agree, so nothing is reported.
    out = run("R-work / R-free ........ 0.2352 / 0.2749")
    check("the paired slash form with agreeing values reports nothing",
          not [x for x in out if "differs" in x.summary], f"got {[x.summary for x in out]}")

    # 2. The control must be able to fire: a paired form that genuinely
    #    disagrees is still caught, and on the right label.
    out = run("R-work / R-free ........ 0.2352 / 0.3100")
    check("a paired form that really disagrees is reported, as R-free",
          any("R-free" in x.summary for x in out)
          and not any("R-work differs" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 3. And the other way round, so the two are not simply swapped.
    out = run("R-work / R-free ........ 0.3000 / 0.2749")
    check("a disagreeing R-work in a paired form is reported as R-work",
          any("R-work" in x.summary for x in out)
          and not any("R-free differs" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 4. The separated prose form still works.
    out = run("refined to R_work = 0.2352 and R_free = 0.2749")
    check("the separated underscore form with agreeing values is quiet",
          not [x for x in out if "differs" in x.summary], f"got {[x.summary for x in out]}")

    # 5. The underscore form is matched, so a disagreement written that
    #    way is reported.
    out = run("refined to R_work = 0.2352 and R_free = 0.3100")
    check("a disagreement written with underscores is caught",
          any("R-free" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 6. Other paired separators crystallographers actually use.
    for sep, label in ((" and ", "and"), (", ", "comma")):
        out = run(f"R-work{sep}R-free were 0.2352{sep}0.2749")
        check(f"the paired form separated by {label} is read correctly",
              not [x for x in out if "differs" in x.summary], f"got {[x.summary for x in out]}")

    # 7. A table row, which is how Table 1 is usually drafted.
    out = run("| R_work / R_free | 0.2352 / 0.2749 |")
    check("a Table 1 row with agreeing values is quiet",
          not [x for x in out if "differs" in x.summary], f"got {[x.summary for x in out]}")

    # 8. A difference is not a value. In "cutting at 2.83 A ... lowers
    #    R-free by 0.005", the 0.005 is a change in R-free and is not
    #    compared with the header.
    out = run("cutting at 2.83 A improves every outer-shell statistic and "
              "lowers R-free by 0.005, while discarding about 10% of the data")
    check("a difference introduced by 'by' is not read as a value",
          not [x for x in out if "differs" in x.summary], f"got {[x.summary for x in out]}")

    # 9. The control must still fire on a real value stated the same way.
    out = run("the refinement gave R-free 0.3100 on the final model")
    check("a plainly stated R-free that disagrees is still caught",
          any("R-free" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 10. A number that cannot be an R factor is not read as one. This is a
    #     parsing guard, not a judgement about a refinement.
    out = run("R-free ........ 0.0040")
    check("a value outside the range an R factor can take is not read as one",
          not [x for x in out if "differs" in x.summary],
          f"got {[x.summary for x in out]}")

    # 11. And the boundary holds: a poor but real R-free is still read.
    out = run("R-free ........ 0.4200")
    check("a poor but plausible R-free is still read and reported",
          any("R-free" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 12. A percentage is the same quantity. It is converted to a fraction
    #     and compared, so a file that contradicts the header in per cent
    #     is reported.
    out = run("the final model has R-free = 31.00%")
    check("an R factor written as a percentage is compared, not ignored",
          any("R-free" in x.summary and "differs" in x.summary for x in out),
          f"got {[x.summary for x in out]}")
    out = run("the final model has R-free = 27.49%")
    check("and an agreeing percentage is quiet",
          not [x for x in out if "differs" in x.summary],
          f"got {[x.summary for x in out]}")

    # 13. A from-to sentence is not a contradiction. It states the final
    #     value last, and the earlier value is not a statement about the
    #     deposited model.
    out = run("R-free improved from 0.3100 to 0.2749 over the last three "
              "rounds")
    check("a from-to sentence ending on the header value is not a conflict",
          not [x for x in out if "differs" in x.summary],
          f"got {[x.summary for x in out]}")
    # And the converse: ending on a value that disagrees is still caught.
    out = run("R-free improved from 0.3600 to 0.3100 over the last three "
              "rounds")
    check("a from-to sentence ending on a disagreeing value is caught",
          any("differs" in x.summary for x in out),
          f"got {[x.summary for x in out]}")

    # 14. One value in a sentence that describes a change decides nothing,
    #     and the check reports it as uncompared.
    out = run("R-free was initially 0.3100")
    check("a single historical value is reported as uncompared, not as a "
          "conflict",
          any("could not be compared" in x.summary for x in out)
          and not [x for x in out if "differs" in x.summary],
          f"got {[x.summary for x in out]}")

    provenance_controls(check)

    print(f"\n  {checks - len(fails)} of {checks} consistency controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: which of two disagreeing values is "
          "correct. The check reports that the files disagree; the primary "
          "record settles which one is right.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
