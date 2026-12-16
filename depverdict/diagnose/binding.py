# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One policy for deciding whether a validation report describes a model.

A report and a model arrive as two paths with no cryptographic relationship,
so every verdict derived from the report rests on the assumption that the two
belong together. The rule that tests that assumption is defined here, once,
so that the XML path, the PDF triage path and the model comparison apply the
same one: a flag naming a different residue type than the model carries at
that position is not given a verdict by any of them. Each caller chooses only
what to do about a refusal.

What agreement establishes. Residue names at flagged positions are a
rejection filter: a disagreement proves the report was made from a different
model at that position, and agreement is the weaker statement that nothing
here distinguishes the two. Two rounds of one refinement share every residue
name and carry different outliers. Exact pairing needs the submitted
coordinate and reflection digests recorded against the returned report's own.

Coverage. The names exist only at positions the report flags, so a report
that flags nothing offers nothing to compare, and the result is UNCHECKED
rather than agreement. Callers with more keys available, the deposited atom
total and the component types, add them to this result rather than replacing
it.

On an empty set of flagged positions: NO VERDICT. `status` is `UNCHECKED`
with the reason stated. It is not a pass, because nothing was compared, and
it is not a refusal, because an absence of flags is what a clean report looks
like.
"""
from __future__ import annotations

# The three verdicts, as constants, so that a consumer compares against
# these names rather than against a retyped string.
AGREES = "agrees"
DISAGREES = "disagrees"
UNCHECKED = "UNCHECKED"

WHAT_AGREEMENT_ESTABLISHES = (
    "these keys did not distinguish the report from this model. They are "
    "rejection filters, not an identification: two refinement rounds of one "
    "structure share residue names, atom total and component types while "
    "differing in every coordinate. Exact pairing needs the submitted "
    "coordinate and reflection digests recorded against the report's own.")


def key(chain, resnum, icode="") -> tuple:
    """The join key, in one place so two callers cannot normalise differently.

    An insertion code is stripped, and a residue number is compared as text,
    because a report prints `52A` and a model carries 52 with icode A.
    """
    return (str(chain), str(resnum).strip(), (icode or "").strip())


def model_residue_names(st) -> dict:
    """Residue name by key, for the first model of a structure."""
    return {key(ch.name, r.seqid.num, (r.seqid.icode or "").strip()):
            r.name.strip().upper()
            for ch in st[0] for r in ch}


def model_residue_name_sets(st) -> dict:
    """Every residue name at each key, for the first model of a structure.

    A position modeled with microheterogeneity carries two residues of
    different names under one key, and `model_residue_names` keeps one of
    them. A report lists each of the two, so a caller comparing every
    residue row a report carries passes these sets to `compare_resnames`,
    which counts a name as agreeing when it is any of the names modeled
    at that position.
    """
    out: dict = {}
    for ch in st[0]:
        for r in ch:
            out.setdefault(key(ch.name, r.seqid.num,
                               (r.seqid.icode or "").strip()),
                           set()).add(r.name.strip().upper())
    return {k: frozenset(v) for k, v in out.items()}


def compare_resnames(model_names: dict, positions) -> dict:
    """Compare the report's residue names against the model's.

    `positions` is an iterable of mappings carrying `chain`, `resnum` (or
    `seqid`) and optionally `icode` and `resname`. A position with no residue
    name contributes to neither agreement nor disagreement and is counted, so
    the coverage of this key is visible rather than assumed.

    `model_names` maps a key to one name (`model_residue_names`) or to the
    set of names modeled there (`model_residue_name_sets`); with a set, the
    report's name agrees when it is any of them.

    Returns the comparison, the per-position classification as two key sets,
    and `refusal`, which is the sentence a caller refusing the pairing should
    print, or None.
    """
    agree, disagree, absent = 0, [], []
    unnamed = 0
    contradicted_keys, absent_keys = set(), set()
    total = 0
    for pos in positions:
        total += 1
        k = key(pos.get("chain"),
                pos.get("resnum", pos.get("seqid")),
                pos.get("icode", ""))
        want = (pos.get("resname") or "").strip().upper()
        got = model_names.get(k)
        if got is None:
            absent.append(f"{k[0]}/{want or '?'}{k[1]}{k[2]}")
            absent_keys.add(k)
        elif not want:
            unnamed += 1
        elif (want in got if isinstance(got, (set, frozenset))
              else got == want):
            agree += 1
        else:
            has = ("/".join(sorted(got))
                   if isinstance(got, (set, frozenset)) else got)
            disagree.append(f"{k[0]}/{k[1]}{k[2]}: report says {want}, "
                            f"model has {has}")
            contradicted_keys.add(k)

    # The policy. A disagreement refutes the pairing at that position. Every
    # flagged position being absent refutes it outright: the report describes
    # something this file does not contain.
    all_absent = bool(total) and len(absent) == total
    refuses = bool(disagree) or all_absent

    if refuses:
        status = DISAGREES
    elif agree:
        status = AGREES
    else:
        status = UNCHECKED

    out = {
        "flagged_positions": total,
        "agrees": agree,
        "disagrees": len(disagree),
        "absent_from_model": len(absent),
        "positions_with_no_residue_name": unnamed,
        "examples": disagree[:5],
        "examples_absent": sorted(set(absent))[:6],
        "status": status,
        "contradicted_keys": contradicted_keys,
        "absent_keys": absent_keys,
        "what_agreement_establishes": WHAT_AGREEMENT_ESTABLISHES,
        "refusal": None,
    }
    if status == UNCHECKED:
        out["reason"] = (
            "the report flags no residue, so residue names compared "
            "nothing. A report with nothing to complain about carries no "
            "name for this key to use"
            if not total else
            f"none of the {total} flagged position(s) carries a residue name "
            f"the report and the model could both supply, so names compared "
            f"nothing")
    if refuses:
        out["refusal"] = (
            f"{len(disagree)} flagged position(s) name a different residue "
            f"and {len(absent)} are absent from the model, of {total} "
            f"flagged. " + ("; ".join(disagree[:3]) if disagree else "") + ".")
    return out


def quarantine_reason(pos, model_name: str | None) -> str:
    """Why no verdict is attached at a position the pairing refuses.

    The reason distinguishes two cases: the model does not carry that
    position at all, or it carries a different residue there.
    """
    where = (f"{pos.get('chain')}/{pos.get('resname') or '?'}"
             f"{pos.get('resnum', pos.get('seqid'))}"
             f"{pos.get('icode') or ''}")
    if model_name is None:
        return (f"the report raises this flag on {where}, which this model "
                f"does not carry, so nothing here describes it. Either the "
                f"report was produced from a different model or the residue "
                f"was removed after it. Nothing was measured and no outcome "
                f"is claimed.")
    return (f"the report raises this flag on {where}, where this model "
            f"carries {model_name}. The two disagree about what residue is "
            f"at this position, so any measurement made here would describe "
            f"{model_name} and not the residue the report is reporting on. "
            f"Nothing was measured and no outcome is claimed. Match the "
            f"report to the coordinates it was generated from.")
