# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Internal consistency of the numbers a depositor will quote.

A refinement statistic in a header is only meaningful if it was produced by a
refinement of the model it sits in. Hand edits, file surgery and version
shuffling all break that link silently, because nothing recomputes the header.

For example, a model edited without any refinement still carries the
statistics of the model it was derived from. Statistics belong to the model
they were computed from, and whether a header is current is settled by
provenance or by recomputing it rather than by the value it holds. Nothing
in the file itself flags that.
"""
from __future__ import annotations

import gemmi
import os
from .registry import check, Finding, Context, BLOCKER, WARNING, INFO


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


@check("numbers.r_factors", requires=("cif",))
def r_factors(ctx: Context) -> list[Finding]:
    if ctx.cif is None:
        return []
    rw = _f(next(iter(ctx.cif.column("_refine", "ls_R_factor_R_work")), None))
    rf = _f(next(iter(ctx.cif.column("_refine", "ls_R_factor_R_free")), None))
    res = _f(next(iter(ctx.cif.column("_refine", "ls_d_res_high")), None)) or \
          (ctx.mtz.resolution_high() if ctx.mtz else None)
    out = []
    if rw is None or rf is None:
        return [Finding("numbers.r_factors", WARNING,
                        "R-work and/or R-free not stated in the model header",
                        fix="Both are required for deposition.",
                        where=ctx.model_path)]

    if rf <= rw:
        # Severity by confidence. This ordering is unusual and it is not a
        # deposition-policy requirement: OneDep does not reject on it, and
        # the relation is a strong expectation rather than an identity. A
        # small free set makes the two statistics close enough that
        # sampling variation can reverse them, and rounding in the header
        # can do it at the margin. The three explanations are distinguished
        # by evidence this check does not hold, so it reports the
        # observation and names them.
        out.append(Finding(
            "numbers.r_factors", WARNING,
            f"R-free ({rf:.4f}) is not greater than R-work ({rw:.4f})",
            evidence="R-free is computed on reflections excluded from "
                     "refinement, so it is almost always the larger. Three "
                     "things produce this ordering: the two values swapped "
                     "in the header, a test set that was not genuinely "
                     "withheld, and sampling variation at a small free-set "
                     "size. Nothing here distinguishes them.",
            fix="Check the values are not swapped, then confirm from the "
                "refinement log that the free set was excluded throughout "
                "and report its size. A free set of a few hundred "
                "reflections carries enough variation to reverse the "
                "ordering without anything being wrong.",
            basis="an expectation about the two statistics, not a "
                  "deposition requirement",
            where=ctx.model_path))
    else:
        gap = rf - rw
        if gap < 0.010:
            out.append(Finding(
                "numbers.r_factors", WARNING,
                f"R-free minus R-work is only {gap:.4f}",
                evidence=f"R-work {rw:.4f}, R-free {rf:.4f}",
                fix="An unusually small gap can mean the test set leaked into "
                    "refinement, for example by regenerating it after the fact "
                    "or by NCS/twin-related reflections crossing the split.",
                where=ctx.model_path))
        elif gap > 0.080:
            out.append(Finding(
                "numbers.r_factors", WARNING,
                f"R-free exceeds R-work by {gap:.4f}",
                evidence=f"R-work {rw:.4f}, R-free {rf:.4f}",
                fix="A large gap suggests overfitting: too many parameters for "
                    "the data, or restraints too loose for the resolution.",
                where=ctx.model_path))

    if res:
        # No expectation of R-free against resolution is applied. Such a
        # comparison needs a sourced reference distribution, and none is
        # available offline. A line fitted to the entries at hand is
        # diagnostic only, since it is measured on the population it
        # would judge, and an unsourced one misfires on the entries whose
        # R-free is legitimately low: re-refined models and
        # atomic-resolution structures.
        #
        # The signals this check keeps need no reference data, because
        # they are relations between two numbers in the same file: R-free
        # not exceeding R-work, a gap below 0.010, which is too small to
        # be consistent with a genuinely withheld test set, and a gap
        # above 0.080, which suggests overfitting.
        out.append(Finding(
            "numbers.r_factors", INFO,
            f"R-work {rw:.4f} / R-free {rf:.4f} at {res:.2f} A",
            evidence="No expectation for R-free at this resolution is "
                     "applied. Whether a value is plausible for the data is "
                     "not assessed here.",
            where=ctx.model_path))
    return out


@check("numbers.header_freshness")
def header_freshness(ctx: Context) -> list[Finding]:
    """A validation report older than the model does not describe it.

    Each supplied note whose file name marks it as a validation report is
    compared with the coordinate file by modification time, and reported
    when it is more than 60 seconds older.
    """
    out = []
    if not os.path.exists(ctx.model_path):
        return []
    m_time = os.path.getmtime(ctx.model_path)
    for p in ctx.notes_paths:
        if not os.path.exists(p):
            continue
        low = os.path.basename(p).lower()
        if not any(k in low for k in ("valid", "report", "wwpdb", "pdb_val")):
            continue
        if os.path.getmtime(p) < m_time - 60:
            out.append(Finding(
                "numbers.header_freshness", WARNING,
                f"validation report is older than the coordinate file",
                evidence=f"{os.path.basename(p)} predates "
                         f"{os.path.basename(ctx.model_path)}",
                fix="Re-validate the current coordinates. A report cannot "
                    "describe a model written after it.",
                where=p))
    return out


@check("numbers.atom_counts", requires=("cif",))
def atom_counts(ctx: Context) -> list[Finding]:
    """Atom counts stated in the header must match the coordinates."""
    if ctx.cif is None or ctx.st is None:
        return []
    stated = _f(next(iter(ctx.cif.column("_refine_hist", "pdbx_number_atoms_protein")), None))
    if stated is None:
        return []
    # Counting follows the convention _refine_hist uses, on three points
    # confirmed against released entries:
    #   - alternate conformations are counted once, not once per altloc
    #   - hydrogens are excluded
    #   - modified residues such as MSE are HETATM in the file but count as
    #     protein (7 MSE residues of 8 atoms account for 56 atoms)
    MODIFIED_AA = {"MSE", "SEC", "PYL", "CSO", "CSD", "KCX", "LLP", "PCA",
                   "SEP", "TPO", "PTR", "MLY", "M3L", "HYP", "CME", "OCS"}
    # The quantity is pdbx_number_atoms_protein, so the count has to be of
    # protein. Counting every polymer residue makes a protein-nucleic complex
    # disagree with its own correct header by exactly the nucleic-acid count.
    # Residue kind comes from gemmi's tabulated residue table, after the
    # modified amino acids listed above, so an unusual base or a modified
    # nucleotide is classed as that table classes it.
    def _kind(resname: str) -> str:
        if resname in MODIFIED_AA:
            return "protein"
        try:
            info = gemmi.find_tabulated_residue(resname)
        except Exception:
            info = None
        if info is not None:
            if info.is_nucleic_acid():
                return "nucleic"
            if info.is_amino_acid():
                return "protein"
        return "other"

    counted = {"protein": 0, "nucleic": 0, "other": 0}
    # The count under the other altloc convention is kept as well, so which
    # one the header used is measured rather than assumed. Over the 200
    # entries of bench/cohort.json, 10 headers differ from the once-per-name
    # count by more than the tolerance, and 3 of those match the count of
    # every alternate conformation to the atom: 1NNX states 780 against 727
    # collapsed and 780 expanded, 1XSZ states 6066 against 5642 and 6066,
    # 2FT7 states 965 against 915 and 965. A header that agrees only under
    # that convention is consistent with its coordinates, so it is reported
    # at INFO rather than at WARNING.
    altloc = {"protein": 0, "nucleic": 0, "other": 0}
    for ch in ctx.st[0]:
        for r in ch:
            if r.name == "HOH":
                continue
            if r.het_flag == "H" and r.name not in MODIFIED_AA:
                continue
            heavy = [a for a in r if a.element.name != "H"]
            counted[_kind(r.name)] += len({a.name for a in heavy})
            altloc[_kind(r.name)] += len(heavy)
    # An ATOM record that is neither amino acid nor nucleic acid is counted
    # with protein, which is the convention _refine_hist uses for anything
    # polymeric that is not nucleic.
    actual = counted["protein"] + counted["other"]
    actual_altloc = altloc["protein"] + altloc["other"]

    # Conventions still vary across the archive, so a small difference is not
    # evidence of a stale header. Only a difference of more than 10 atoms and
    # more than 2 per cent is reported, and the finding states the caveat.
    diff = abs(actual - stated)
    if diff > max(10, 0.02 * max(actual, stated)):
        if (actual_altloc != actual
                and abs(actual_altloc - stated)
                <= max(10, 0.02 * max(actual_altloc, stated))):
            return [Finding(
                "numbers.atom_counts", INFO,
                f"header states {int(stated)} protein atoms, which is the "
                f"count with every alternate conformation counted "
                f"({actual_altloc}) and not the count once per atom name "
                f"({actual})",
                evidence=f"both conventions are in use across the archive. "
                         f"The header agrees with one of them to within "
                         f"{abs(actual_altloc - stated)} atom(s), so it is "
                         f"not evidence that it was written before the "
                         f"coordinates it describes.",
                where=ctx.model_path)]
        out = [Finding(
            "numbers.atom_counts", WARNING,
            f"header states {int(stated)} protein atoms; the file contains {actual}",
            evidence=f"difference of {diff} atoms; counted once per atom name, "
                     f"excluding hydrogens and alternate conformations, with "
                     f"modified residues counted as protein. Counting every "
                     f"alternate conformation instead gives {actual_altloc}. "
                     f"Conventions vary, so treat a small difference as noise.",
            fix="The header was not regenerated after the coordinates changed. "
                "Every derived number in it is suspect for the same reason.",
            where=ctx.model_path)]
    else:
        out = []
    # The nucleic-acid comparison is made after a protein WARNING as well as
    # after a protein count within tolerance, so a header that misstates
    # both reports both. It is not made where the protein count agrees under
    # the other altloc convention: that branch returns its INFO finding
    # alone.
    return out + _nucleic_counts(ctx, counted["nucleic"])


def _nucleic_counts(ctx: Context, counted_nucleic: int) -> list[Finding]:
    """The same comparison for nucleic acid, when the header declares it.

    Reported separately rather than pooled, because a pooled count makes a
    correct protein-nucleic entry disagree with its own header.
    """
    stated = _f(next(iter(ctx.cif.column("_refine_hist",
                                         "pdbx_number_atoms_nucleic_acid")), None))
    if stated is None:
        return []
    diff = abs(counted_nucleic - stated)
    if diff > max(10, 0.02 * max(counted_nucleic, stated)):
        return [Finding(
            "numbers.atom_counts", WARNING,
            f"header states {int(stated)} nucleic-acid atoms; the file "
            f"contains {counted_nucleic}",
            evidence=f"difference of {diff} atoms; counted once per atom name, "
                     f"excluding hydrogens and alternate conformations. "
                     f"Conventions vary, so treat a small difference as noise.",
            fix="The header was not regenerated after the coordinates changed. "
                "Every derived number in it is suspect for the same reason.",
            where=ctx.model_path)]
    return []
