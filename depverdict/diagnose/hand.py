# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which hand of an enantiomorphic pair the data support, and which file
disagrees with it.

The question. `data.cell_and_symmetry` compares the space group a coordinate
file declares against the one a reflection file declares, and reports a
disagreement as a BLOCKER. Where the two groups are an enantiomorphic pair,
this module determines which of the two files to correct.

The members of such a pair, P 4(1) 2(1) 2 and P 4(3) 2(1) 2 for instance,
share every rotation part of their symmetry operations. They therefore share
their Laue class, their systematic absences and their reciprocal-space
asymmetric unit, so indexing, scaling and merging cannot tell them apart and
the label a scaling program writes is provisional by construction. The
structure solution is what settles the hand. A depositor told only that two
files disagree has an even chance of correcting the wrong one, and correcting
the coordinates is the expensive mistake: it inverts the model.

Three witnesses, each of which can decline.

1. **The pair itself.** Whether the two declared groups are an enantiomorphic
   pair is derived from their symmetry operations rather than looked up in a
   list: the operations of one group are transformed by that group's own
   change-of-hand operator and the result is looked up in the space-group
   table. The derivation is then required to satisfy the properties that
   define such a pair, and refuses rather than reporting a pair it cannot
   confirm. This witness also reports whether every reflection in the file
   already lies in the asymmetric unit of both groups, which decides whether
   a correction is a relabel or a reindex, and which columns a bare relabel
   does not correct.

2. **The fit.** The same coordinates against the same observations at zero
   cycles under each hand. No coordinate parameter is fitted, so the only
   difference between the arms is which symmetry copies the calculated
   amplitudes are summed over. A wrong pairing of model and hand misplaces
   half the symmetry copies and the R factors rise.

3. **Chirality.** The fit alone cannot distinguish "the label is wrong" from
   "the coordinates are the enantiomer", because an enantiomorphic pair is by
   definition indifferent to the hand once the model is inverted too.
   Chirality is not indifferent: a protein of L-amino acids carried through
   the change-of-hand operator becomes D. The reference is the CCP4 monomer
   library, read through REFMAC's own chirality restraints, which declare the
   expected sign of the chiral volume at each centre. What this witness
   decides on is therefore a count: the fraction of centres whose volume
   deviates past the sigma cutoff the refinement log prints. A model may
   carry a few genuine chirality errors and every centre of an enantiomer
   disagrees, so the two populations are far apart. The rms deviation is
   reported beside it as the magnitude and is required to agree in
   direction; it is not the test, because on a sloppily refined model the
   correctly handed arm sits further from the restraint target than a well
   refined one does.

The inverted arm is part of the measurement. It carries the supplied
coordinates through the change-of-hand operator and runs them in the other
hand. Two things follow from it. The fit must come back equal to the
declared arm, which demonstrates the degeneracy on the structure in hand
instead of asserting it from the general property. And one of the
two arms must agree with the reference at nearly every chiral centre while
the other disagrees at most of them, which demonstrates that witness 3 can
fire at all. That test is symmetric, because which arm carries the protein
is what the witness reports: the supplied coordinates may be the inverted
ones, and then the transformed arm is the protein. Where the separation is
not observed, witness 3 is reported as undecided and no verdict rests on it.

A verdict names a file. It is usually the reflection file, because the model
was refined in the hand it was solved in, but that is a measurement here and
not an assumption: the arms are symmetric and the opposite verdict is
reachable.

Scope. The verdict is about which hand the supplied coordinates belong to
and which file's declaration disagrees with that. It does not establish that
the structure is correct: geometry, density, completeness and every other
axis are outside it. Where the two files already agree, the hand they agree
on is not tested against the crystal's: that is decided by the structure
solution, and a model of L-amino acids that fits these data at a sensible R
in that hand is the evidence for it.
"""
from __future__ import annotations

import hashlib
import pathlib
import tempfile

import gemmi

from ..safety import ReadOnlyGuard

#: A difference in R or R-free below this decides nothing. It is twenty
#: times the 0.001 REFMAC prints and a fifth of the one measured wrong-hand
#: gap (0.1078 in R-free, n = 1). Not calibrated on a distribution of
#: wrong-hand pairings.
FIT_GAP_MIN = 0.02
#: Fraction of a model's chiral centres whose volume deviates past the sigma
#: cutoff REFMAC prints in its own log. The reference declares the expected
#: sign at each centre, so this counts the centres that disagree with it. A
#: model may carry a few genuine chirality errors; every centre of an
#: enantiomer disagrees. Measured: 0.000 against 0.898 on a refined protein
#: and its transformed copy, and 0.000 against 1.000 on a second model. The
#: bars separate "a few" from "all of them". Not calibrated on a
#: distribution (n = 2 models).
CHIRAL_WRONG_FRACTION_OK = 0.05
CHIRAL_WRONG_FRACTION_INVERTED = 0.5
#: Two files hold the same observations when at least this fraction of each
#: file's reflections is shared and the amplitudes correlate at least this
#: well against the square root of the intensities.
TRANSFER_MIN_SHARED = 0.95
TRANSFER_MIN_R = 0.95
#: MTZ column types. A phase belongs to one hand and is not carried across by
#: relabelling the header; an anomalous pair is a statement about Friedel
#: mates, which is a question about indexing rather than about the label.
PHASE_TYPES = {"P": "phase angle", "A": "Hendrickson-Lattman coefficient"}
ANOMALOUS_TYPES = {"G": "F(+) or F(-)", "L": "sigma of F(+) or F(-)",
                   "K": "I(+) or I(-)", "M": "sigma of I(+) or I(-)",
                   "D": "anomalous difference"}
AMPLITUDE_TYPE, INTENSITY_TYPE = "F", "J"

MODEL_HAND, OTHER_HAND, UNDECIDED = "model_hand", "other_hand", "undecided"
AS_SUPPLIED_IS_PROTEIN = "as_supplied_carries_the_protein_chirality"
AS_SUPPLIED_IS_INVERTED = "as_supplied_is_an_inverted_model"

SAME, PAIR, UNRELATED, NO_PARTNER = "same", "enantiomorphic_pair", \
    "unrelated_groups", "no_enantiomorph"


# ----------------------------------------------------------------- witness 1

def enantiomorph(sg) -> dict:
    """The enantiomorph of a space group, derived from its own operations.

    The operations are transformed by the group's change-of-hand operator and
    the result is looked up in the space-group table. The lookup alone is not
    accepted: a pair is reported only when it satisfies the properties that
    define one, each asserted here from the operations rather than recalled.

    * the derivation is an involution, so the partner's partner is this group
    * the two groups share their rotation parts, which is what makes their
      Laue class, their systematic absences and their asymmetric unit the same
    * the Laue class agrees, computed independently of the rotation parts
    * the operator sets differ, or the two are one group
    * both are Sohncke groups, since a group containing an improper operation
      is its own enantiomorph

    The table's own enantiomorphic flag is reported and not required. It is
    a second reading of the same bundled table, and a derivation that refused
    whenever the flag disagreed could not report a disagreement between them.
    The definition decides; `tabulated_flag_agrees` says whether the field
    says the same thing.

    On a group with no enantiomorph: `has_partner` False with the reason,
    which is a fact about the group and not a verdict about any file.
    """
    out = {"group": sg.xhm(), "number": sg.number,
           "laue": sg.laue_str(), "sohncke": bool(sg.is_sohncke()),
           "tabulated_enantiomorphic_flag": bool(sg.is_enantiomorphic()),
           "how": ("the group's own operations transformed by its "
                   "change_of_hand_op and looked up in the space-group "
                   "table, not a list of pairs"),
           "change_of_hand_op": sg.change_of_hand_op().triplet()}
    try:
        ops = sg.operations()
        ops.change_basis_forward(sg.change_of_hand_op())
        found = gemmi.find_spacegroup_by_ops(ops)
    except Exception as exc:                                   # noqa: BLE001
        out["has_partner"] = False
        out["why"] = (f"the transformed operations could not be looked up: "
                      f"{type(exc).__name__}: {exc}")
        return out
    if found is None:
        out["has_partner"] = False
        out["why"] = ("no group in the table matches this group's operations "
                      "transformed by its change-of-hand operator")
        return out
    if found.number == sg.number:
        out["has_partner"] = False
        out["why"] = ("the change of hand returns this same group, so it is "
                      "its own enantiomorph and no pair exists")
        return out

    checks, failed = {}, []
    back = None
    try:
        b = found.operations()
        b.change_basis_forward(found.change_of_hand_op())
        back = gemmi.find_spacegroup_by_ops(b)
    except Exception:                                          # noqa: BLE001
        back = None
    checks["derivation_is_an_involution"] = bool(
        back is not None and back.number == sg.number)
    rot = [{tuple(tuple(r) for r in op.rot) for op in g.operations()}
           for g in (sg, found)]
    checks["rotation_parts_identical"] = rot[0] == rot[1]
    checks["laue_class_identical"] = sg.laue_str() == found.laue_str()
    pairs = [{(tuple(tuple(r) for r in op.rot), tuple(op.tran))
              for op in g.operations()} for g in (sg, found)]
    checks["operator_sets_differ"] = pairs[0] != pairs[1]
    checks["both_sohncke"] = bool(sg.is_sohncke() and found.is_sohncke())
    failed = [k for k, v in checks.items() if not v]
    out["checks"] = checks
    # Reported beside the checks and not among them, so that the two
    # readings of one table can disagree and the record shows it.
    out["tabulated_flag_agrees"] = bool(sg.is_enantiomorphic()
                                        and found.is_enantiomorphic())
    out["n_rotation_parts"] = len(rot[0])
    out["n_operations"] = [len(list(sg.operations())),
                           len(list(found.operations()))]
    if failed:
        out["has_partner"] = False
        out["why"] = (
            f"the lookup returned {found.xhm()} and the pair FAILS the "
            f"properties that define an enantiomorphic pair: "
            f"{', '.join(failed)}. A pair that cannot be confirmed from the "
            f"operations is not reported as one.")
        out["rejected_candidate"] = found.xhm()
        return out
    out["has_partner"] = True
    out["partner"] = found.xhm()
    out["partner_number"] = found.number
    out["partner_short_name"] = found.short_name()
    return out


def pair_table() -> dict:
    """Every enantiomorphic pair in the installed space-group table.

    Computed over the whole table, so the count carries its own denominator.
    A setting whose partner cannot be identified is listed as unresolved
    rather than dropped.

    On an empty table: `n_settings_examined` 0 and `complete` False, which
    is a statement about this installation and not a pass.
    """
    table = list(gemmi.spacegroup_table())
    pairs, unresolved, flagged, flag_disagrees = {}, [], 0, []
    for sg in table:
        if sg.is_enantiomorphic():
            flagged += 1
        rec = enantiomorph(sg)
        if rec.get("has_partner"):
            key = tuple(sorted((sg.number, rec["partner_number"])))
            pairs[key] = {"numbers": list(key),
                          "names": sorted([sg.short_name(),
                                           rec["partner_short_name"]])}
            if not rec.get("tabulated_flag_agrees"):
                flag_disagrees.append(
                    {"group": sg.xhm(), "partner": rec["partner"]})
        elif sg.is_enantiomorphic():
            unresolved.append({"group": sg.xhm(), "why": rec.get("why")})
    return {"gemmi_version": gemmi.__version__,
            "n_settings_examined": len(table),
            "n_settings_flagged_enantiomorphic": flagged,
            "n_pairs": len(pairs),
            "pairs": [pairs[k] for k in sorted(pairs)],
            "unresolved": unresolved,
            "derived_but_not_flagged": flag_disagrees,
            "complete": bool(table) and not unresolved,
            "what_this_is": (
                "the pairs derivable from the operations in the table this "
                "interpreter imported. A setting flagged enantiomorphic that "
                "cannot be resolved to a pair is listed as unresolved, "
                "because a silently shortened list would read as a complete "
                "one, and a derived pair whose members do not carry the "
                "table's own flag is listed too, because the definition "
                "decides and the flag is a second reading of the same "
                "table.")}


def relation(model_sg, data_sg) -> dict:
    """How two declared space groups stand to each other.

    Four answers, and they are not interchangeable: the same group, an
    enantiomorphic pair, two unrelated groups, or a group with no
    enantiomorph at all. Only the second is the question this module answers.

    On a missing or unreadable name: `relation` undecided, naming which side
    could not be read. Nothing is compared, so nothing is established.
    """
    out = {"model_group": model_sg.xhm() if model_sg else None,
           "data_group": data_sg.xhm() if data_sg else None}
    if model_sg is None or data_sg is None:
        out["relation"] = UNDECIDED
        out["why"] = (
            f"the space group could not be read from the "
            f"{'model' if model_sg is None else 'reflection file'}, so the "
            f"two declarations were not compared")
        return out
    out["model_enantiomorph"] = enantiomorph(model_sg)
    same = model_sg.xhm() == data_sg.xhm()
    # The partner is established before the two names are compared. A group
    # with no enantiomorph is outside this diagnosis whether or not the two
    # files agree, so such a case is not reported as a disagreement to
    # resolve.
    if not out["model_enantiomorph"].get("has_partner"):
        out["relation"] = NO_PARTNER
        out["why"] = (
            f"the model declares {model_sg.xhm()}, which has no "
            f"enantiomorph: {out['model_enantiomorph'].get('why')}. "
            + (f"The reflection file declares the same group, so there is "
               f"nothing here to resolve."
               if same else
               f"The reflection file declares {data_sg.xhm()}, so the two "
               f"declarations differ for some other reason."))
        return out
    if same:
        out["relation"] = SAME
        out["why"] = (f"both files declare {model_sg.xhm()}, whose "
                      f"enantiomorph is "
                      f"{out['model_enantiomorph']['partner']}, so there is "
                      f"no disagreement to resolve between these two")
        return out
    if out["model_enantiomorph"]["partner_number"] == data_sg.number \
            and out["model_enantiomorph"]["partner"] == data_sg.xhm():
        out["relation"] = PAIR
        out["why"] = (
            f"{model_sg.xhm()} and {data_sg.xhm()} are an enantiomorphic "
            f"pair, derived from the operations and confirmed against the "
            f"properties that define one. Indexing and scaling cannot "
            f"distinguish them.")
        return out
    out["relation"] = UNRELATED
    out["why"] = (
        f"the model declares {model_sg.xhm()}, whose enantiomorph is "
        f"{out['model_enantiomorph']['partner']}, and the reflection file "
        f"declares {data_sg.xhm()}. The two are neither the same group nor "
        f"an enantiomorphic pair, so this is a different question.")
    return out


def asu_status(mtz, groups) -> dict:
    """Whether every reflection already lies in the asymmetric unit of each
    group, and what a bare relabel leaves uncorrected.

    The two members of an enantiomorphic pair share their Laue class, so they
    share their reciprocal-space asymmetric unit and the answer is the same
    for both, which is why a label can be corrected without reindexing. It
    is reported per group rather than once, so a pair that did not have that
    property would be visible.

    A relabel does not touch the data, and two kinds of column are therefore
    not corrected by one: a phase, which belongs to the hand it was computed
    in, and an anomalous pair, whose assignment to h and -h is a question
    about indexing.

    On a file with no reflections: `decided` False. Nothing was checked, so
    "every reflection is in the asymmetric unit" is not reported as true.
    """
    labels = [(c.label, c.type) for c in mtz.columns]
    out = {"n_columns": len(labels),
           "columns": [f"{lab} ({typ})" for lab, typ in labels],
           "phase_columns": [f"{lab} ({PHASE_TYPES[typ]})"
                             for lab, typ in labels if typ in PHASE_TYPES],
           "anomalous_columns": [f"{lab} ({ANOMALOUS_TYPES[typ]})"
                                 for lab, typ in labels
                                 if typ in ANOMALOUS_TYPES],
           "amplitude_columns": [lab for lab, typ in labels
                                 if typ == AMPLITUDE_TYPE],
           "intensity_columns": [lab for lab, typ in labels
                                 if typ == INTENSITY_TYPE]}
    asus = [(g.xhm(), gemmi.ReciprocalAsu(g)) for g in groups]
    outside = {name: 0 for name, _ in asus}
    n = 0
    for h, k, l in mtz.make_miller_array():
        hkl = (int(h), int(k), int(l))
        n += 1
        for name, asu in asus:
            if not asu.is_in(hkl):
                outside[name] += 1
    out["n_reflections_checked"] = n
    out["n_outside_asu"] = outside
    if n == 0:
        out["decided"] = False
        out["correction_is"] = None
        out["why"] = ("NOT A PASS: the reflection file yielded no "
                      "reflections, so no index was checked and whether a "
                      "relabel suffices is unestablished")
        return out
    out["decided"] = True
    if all(v == 0 for v in outside.values()):
        out["correction_is"] = "a relabel"
        out["why"] = (
            f"all {n} reflections lie in the asymmetric unit of both "
            f"{' and '.join(name for name, _ in asus)}, which share a Laue "
            f"class, so the indices, the symmetry equivalences and the "
            f"systematic absences are the same under either group. "
            f"Correcting the header is the whole correction of the symmetry "
            f"record and no reindexing or re-merging is implied.")
    else:
        out["correction_is"] = "not established as a relabel"
        out["why"] = (
            "of " + str(n) + " reflections, "
            + "; ".join(f"{v} lie outside the asymmetric unit of {k}"
                        for k, v in outside.items())
            + ". This file is not a reduced unique list, so whether its "
              "indices need changing cannot be settled from the symmetry "
              "alone. Establish how it was merged before relabelling it.")
    unfixed = []
    if out["phase_columns"]:
        unfixed.append(
            f"{len(out['phase_columns'])} phase column(s) "
            f"({', '.join(out['phase_columns'])}) carry phases computed in "
            f"one hand. A header relabel does not transform them, and a map "
            f"made from them after a relabel is a map of the other hand.")
    if out["anomalous_columns"]:
        unfixed.append(
            f"{len(out['anomalous_columns'])} anomalous column(s) "
            f"({', '.join(out['anomalous_columns'])}) assign observations to "
            f"h and to -h. The degeneracy between the two hands holds for "
            f"non-anomalous amplitudes, so whether that assignment is right "
            f"is a question about the indexing and is not answered by the "
            f"label.")
    out["what_a_relabel_does_not_correct"] = unfixed
    return out


# ------------------------------------------------------- the files themselves

def _coord_digest(path) -> dict:
    """A per-atom fingerprint, so a relabel is distinguishable from a move.

    Covers the chain, the numbering, the residue and atom names, the element,
    the altloc, the position at full precision, the occupancy and the
    displacement parameter. A model carrying no atom raises rather than
    returning the digest of nothing.
    """
    st = gemmi.read_structure(str(path))
    h = hashlib.sha256()
    n = 0
    for ch in st[0]:
        for r in ch:
            for a in r:
                h.update(
                    f"{ch.name}|{r.seqid.num}|{r.name}|{a.name}|"
                    f"{a.element.name}|{a.altloc}|{a.pos.x:.6f}|"
                    f"{a.pos.y:.6f}|{a.pos.z:.6f}|{a.occ:.4f}|"
                    f"{a.b_iso:.4f}\n".encode())
                n += 1
    if n == 0:
        raise ValueError(f"{path} carries no atom, so there is nothing to "
                         f"fingerprint and no arm can be compared")
    return {"digest": h.hexdigest(), "n_atoms": n,
            "space_group": st.spacegroup_hm}


def _data_digest(mtz) -> dict:
    """A fingerprint of the reflections and their values, header excluded.

    Two arms differing only in a space-group record must return the same
    digest here, so that "the same observations" is verified rather than
    assumed.
    """
    arr = mtz.array
    h = hashlib.sha256()
    h.update(",".join(c.label for c in mtz.columns).encode())
    h.update(arr.tobytes())
    return {"digest": h.hexdigest(), "n_reflections": int(mtz.nreflections),
            "columns": [c.label for c in mtz.columns]}


def relabel(src, dest, hm: str) -> dict:
    """A copy of a reflection file carrying one different space group.

    The written file is read back and required to declare `hm` and to hold
    the same reflections and values as the source. A write that silently
    changed the data would make the two arms incomparable.
    """
    m = gemmi.read_mtz_file(str(src))
    before = _data_digest(m)
    was = m.spacegroup.xhm() if m.spacegroup else None
    m.spacegroup = gemmi.SpaceGroup(hm)
    m.write_to_file(str(dest))
    back = gemmi.read_mtz_file(str(dest))
    after = _data_digest(back)
    got = back.spacegroup.xhm() if back.spacegroup else None
    if got != hm:
        raise ValueError(f"the relabel did not take: {dest} declares {got!r} "
                         f"and {hm!r} was asked for")
    if after["digest"] != before["digest"]:
        raise ValueError(f"relabelling {src} changed its reflections or "
                         f"their values, so the arms would differ in more "
                         f"than the space-group record")
    return {"path": str(dest), "space_group": got, "was": was,
            "data": after}


def apply_hand_operator(model, dest, sg) -> dict:
    """A copy of a model carried through its space group's change-of-hand
    operator and relabelled to the enantiomorph.

    The operator comes from the group rather than from an assumption that the
    change of hand is an inversion through the origin: where it carries a
    translation, that translation is applied.

    Every atom's new fractional position is recomputed independently and
    compared against what was written, the atom count is required to survive,
    and the result is required to declare the partner group. A transformation
    that silently declined to transform would leave this arm measuring
    nothing.
    """
    rec = enantiomorph(sg)
    if not rec.get("has_partner"):
        raise ValueError(f"{sg.xhm()} has no enantiomorph, so there is no "
                         f"other hand to carry the model into: "
                         f"{rec.get('why')}")
    op = sg.change_of_hand_op()
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    cell = st.cell
    expected, n = [], 0
    for mdl in st:
        for ch in mdl:
            for res in ch:
                for at in res:
                    f = cell.fractionalize(at.pos)
                    x, y, z = op.apply_to_xyz([f.x, f.y, f.z])
                    at.pos = cell.orthogonalize(gemmi.Fractional(x, y, z))
                    expected.append((x, y, z))
                    n += 1
    if n == 0:
        raise ValueError(f"{model} carries no atom, so the change of hand "
                         f"had nothing to act on")
    st.spacegroup_hm = rec["partner"]
    st.setup_cell_images()
    st.make_mmcif_document().write_file(str(dest))

    back = gemmi.read_structure(str(dest))
    if back.spacegroup_hm != rec["partner"]:
        raise ValueError(f"{dest} declares {back.spacegroup_hm!r} and "
                         f"{rec['partner']!r} was asked for")
    got = [back.cell.fractionalize(a.pos)
           for ch in back[0] for r in ch for a in r]
    if len(got) != n:
        raise ValueError(f"the change of hand changed the atom count, "
                         f"{n} in and {len(got)} out")
    worst = max(max(abs(g.x - e[0]), abs(g.y - e[1]), abs(g.z - e[2]))
                for g, e in zip(got, expected))
    if worst > 1e-4:
        raise ValueError(f"the written positions disagree with the operator "
                         f"applied independently by {worst:.6f} in "
                         f"fractional coordinates, so the transformation is "
                         f"not the one reported")
    out = {"path": str(dest), "operator": op.triplet(),
           "space_group": back.spacegroup_hm, "n_atoms_moved": n,
           "worst_fractional_disagreement": round(worst, 8),
           "coordinates": _coord_digest(dest)}
    src = _coord_digest(model)
    if out["coordinates"]["digest"] == src["digest"]:
        raise ValueError(
            f"the change-of-hand operator {op.triplet()} left every "
            f"coordinate unchanged, so this arm is a copy of the other and "
            f"measures nothing")
    out["source_coordinates"] = src
    return out


def shared_observations(a, b) -> dict:
    """Whether two reflection files hold the same observations.

    Needed when the file whose label is in question carries no amplitudes, as
    a scaling output often does: the fit is then measured over another file
    and the transfer of that measurement has to be justified rather than
    assumed.

    Reported: the shared indices, those unique to each file, the cell, and
    the correlation of the amplitude against the square root of the intensity
    where both are present and the intensity is positive. Reflections skipped
    for a non-positive or absent value are counted, so the correlation
    carries its own denominator.

    On no shared reflection: `same_observations` False with the counts, never
    a pass.
    """
    ma, mb = gemmi.read_mtz_file(str(a)), gemmi.read_mtz_file(str(b))
    out = {"file_a": str(a), "file_b": str(b),
           "n_in_a": int(ma.nreflections), "n_in_b": int(mb.nreflections),
           "cell_a": [round(x, 3) for x in (ma.cell.a, ma.cell.b, ma.cell.c,
                                            ma.cell.alpha, ma.cell.beta,
                                            ma.cell.gamma)],
           "cell_b": [round(x, 3) for x in (mb.cell.a, mb.cell.b, mb.cell.c,
                                            mb.cell.alpha, mb.cell.beta,
                                            mb.cell.gamma)],
           "space_group_a": ma.spacegroup.xhm() if ma.spacegroup else None,
           "space_group_b": mb.spacegroup.xhm() if mb.spacegroup else None}

    def values(m, types):
        idx = {c.label: i for i, c in enumerate(m.columns)}
        col = next((c.label for c in m.columns if c.type in types), None)
        if col is None:
            return None, None
        h = [tuple(int(v) for v in row[:3]) for row in m.array]
        return col, dict(zip(h, (float(row[idx[col]])
                                 for row in m.array)))

    la, va = values(ma, {AMPLITUDE_TYPE, INTENSITY_TYPE})
    lb, vb = values(mb, {AMPLITUDE_TYPE, INTENSITY_TYPE})
    ta = next((c.type for c in ma.columns if c.label == la), None)
    tb = next((c.type for c in mb.columns if c.label == lb), None)
    out["column_a"], out["column_b"] = la, lb
    if va is None or vb is None:
        out["same_observations"] = False
        out["why"] = (f"no amplitude or intensity column in "
                      f"{'file_a' if va is None else 'file_b'}, so nothing "
                      f"was compared")
        return out
    shared = sorted(set(va) & set(vb))
    out["n_shared"] = len(shared)
    out["n_only_in_a"] = len(set(va) - set(vb))
    out["n_only_in_b"] = len(set(vb) - set(va))
    if not shared:
        out["same_observations"] = False
        out["why"] = ("the two files share no reflection index, so they are "
                      "not two views of one dataset")
        return out
    xs, ys, skipped = [], [], 0
    for hkl in shared:
        x, y = va[hkl], vb[hkl]
        if x != x or y != y or x <= 0 or y <= 0:
            skipped += 1
            continue
        xs.append(x ** 0.5 if ta == INTENSITY_TYPE else x)
        ys.append(y ** 0.5 if tb == INTENSITY_TYPE else y)
    out["n_used_for_correlation"] = len(xs)
    out["n_skipped_absent_or_nonpositive"] = skipped
    def as_what(typ):
        return ("the square root of an intensity" if typ == INTENSITY_TYPE
                else "an amplitude")

    out["compared_as"] = (f"{la} ({as_what(ta)}) against "
                          f"{lb} ({as_what(tb)})")
    if len(xs) < 2:
        out["same_observations"] = False
        out["why"] = (f"{len(xs)} of {len(shared)} shared reflections "
                      f"carried a usable positive value, so no correlation "
                      f"was computed")
        return out
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    out["pearson"] = (round(float(sxy / (sxx * syy) ** 0.5), 6)
                      if sxx > 0 and syy > 0 else None)
    frac = min(len(shared) / out["n_in_a"], len(shared) / out["n_in_b"])
    out["shared_fraction"] = round(frac, 4)
    out["bars"] = {"shared_fraction": TRANSFER_MIN_SHARED,
                   "pearson": TRANSFER_MIN_R}
    ok = (out["pearson"] is not None and out["pearson"] >= TRANSFER_MIN_R
          and frac >= TRANSFER_MIN_SHARED)
    out["same_observations"] = bool(ok)
    out["why"] = (
        f"{len(shared)} shared reflections, {out['n_only_in_a']} only in the "
        f"first file and {out['n_only_in_b']} only in the second, correlating "
        f"at {out['pearson']} over {len(xs)} of them with {skipped} skipped "
        f"as absent or non-positive. "
        + ("The two files hold the same observations, so a fit measured over "
           "one answers a question asked about the other."
           if ok else
           f"That is short of the bars ({TRANSFER_MIN_SHARED} shared, "
           f"{TRANSFER_MIN_R} correlation), so the measurement is NOT "
           f"transferable between these files."))
    return out


# ----------------------------------------------------------------- witness 2

def _refmac_saw(log_text: str) -> list:
    """The space group REFMAC reports reading from the reflection file.

    A relabelled copy is only an arm if the program used the new label, so
    this is read back out of the log rather than assumed from the write.
    """
    return [ln.strip() for ln in log_text.splitlines()
            if "Space group from mtz" in ln]


def _arm(model: str, data: str, run_dir: str, want_group: str,
         observation: str = "") -> dict:
    """One zero-cycle refinement, with what it read asserted.

    A log that does not name the intended space group voids the arm, because
    an arm that ran in the other hand would otherwise be reported as a
    measurement of this one.
    """
    from ..refine import refmac
    # `observation` is forwarded, because a file stating both amplitudes
    # and intensities is refused without it. The displacement-model
    # refusal is waived, because this is a zero-cycle measurement of one
    # hand against the other and nothing is refined. The diagnosis
    # therefore runs on a model carrying TLS groups or anisotropic
    # parameters, which is the ordinary output of a refinement suite.
    res = refmac.run(model, data, run_dir, ncyc=0,
                     observation=observation,
                     b_model_mismatch_is_accepted=True)
    log = pathlib.Path(res["log"]).read_text(errors="replace")
    saw = _refmac_saw(log)
    sg = gemmi.SpaceGroup(want_group)
    if not any(str(sg.number) in ln for ln in saw):
        raise ValueError(
            f"the refinement in {run_dir} does not report reading space "
            f"group {want_group} (number {sg.number}). What it reported: "
            f"{saw or 'nothing'}. The arm is void, not a measurement.")
    return {"model": model, "data": data, "space_group": want_group,
            "space_group_number": sg.number,
            "r": res.get("r_initial"), "rfree": res.get("rfree_initial"),
            "refmac_saw": saw, "log": res["log"],
            "columns": {k: v for k, v in res["columns"].items()
                        if not k.startswith("_")},
            "keywords": res["keywords"],
            "coordinates": _coord_digest(model),
            "data_fingerprint": _data_digest(gemmi.read_mtz_file(data))}


def fit(model: str, structure_factors: str, out_dir: str,
        model_group: str, other_group: str,
        include_inverted_arm: bool = True,
        observation: str = "") -> dict:
    """The same coordinates against the same observations under each hand.

    Three arms. The declared hand, the other hand, and the coordinates
    carried through the change-of-hand operator and run in the other hand.
    All three read one set of observations, which is asserted by comparing
    the reflection fingerprints rather than stated.

    At zero cycles no coordinate parameter is fitted, so the arms differ only
    in which symmetry copies the calculated amplitudes are summed over. The
    scale and bulk-solvent terms are fitted in every arm, which is why a
    difference below `FIT_GAP_MIN` decides nothing.

    Without a free-set column the comparison runs on R alone and the record
    states it. R-work is not an overfitted statistic at zero cycles, and it
    is still the fitted objective of the scaling.

    On a file with no amplitude column: `available` False, naming the columns
    present. A scaling output frequently carries intensities only, and that
    is a fact about the file rather than a result.
    """
    from ..refine import refmac
    out = {"model_group": model_group, "other_group": other_group,
           "include_inverted_arm": bool(include_inverted_arm)}
    try:
        out["refmac"] = refmac.find_refmac()
    except Exception as exc:                                   # noqa: BLE001
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = (f"no refinement program is available here, so neither "
                      f"hand was measured: {exc}")
        return out
    mtz = gemmi.read_mtz_file(str(structure_factors))
    amps = [c.label for c in mtz.columns if c.type == AMPLITUDE_TYPE]
    if not amps:
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = (
            f"{structure_factors} carries no amplitude column (type "
            f"{AMPLITUDE_TYPE}); its columns are "
            f"{', '.join(f'{c.label} ({c.type})' for c in mtz.columns)}. "
            f"The fit was NOT measured. Pass the amplitudes the refinement "
            f"used; where they are a different file, the observations the "
            f"two files share are reported separately so the transfer is "
            f"checked rather than assumed.")
        return out

    work = pathlib.Path(out_dir)
    (work / "inputs").mkdir(parents=True, exist_ok=True)
    (work / "runs").mkdir(parents=True, exist_ok=True)
    plan = [("model_hand", model_group, str(model)),
            ("other_hand", other_group, str(model))]
    prepared = {}
    for tag, group, coords in plan:
        d = work / "inputs" / tag
        d.mkdir(parents=True, exist_ok=True)
        prepared[tag] = (coords,
                         relabel(structure_factors, d / "data.mtz", group),
                         group)
    if include_inverted_arm:
        d = work / "inputs" / "inverted"
        d.mkdir(parents=True, exist_ok=True)
        moved = apply_hand_operator(model, d / "model_other_hand.cif",
                                    gemmi.SpaceGroup(model_group))
        out["inverted_model"] = moved
        prepared["inverted"] = (moved["path"],
                                relabel(structure_factors, d / "data.mtz",
                                        other_group),
                                other_group)

    arms, errors = {}, {}
    for tag, (coords, data, group) in prepared.items():
        try:
            arms[tag] = _arm(coords, data["path"],
                             str(work / "runs" / tag), group,
                             observation=observation)
        except Exception as exc:                               # noqa: BLE001
            errors[tag] = f"{type(exc).__name__}: {exc}"
    out["arms"] = arms
    out["arm_errors"] = errors
    out["artefacts"] = str(work)

    if "model_hand" not in arms or "other_hand" not in arms:
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = (f"one of the two hands did not produce a measurement, "
                      f"so no comparison exists: {errors}")
        return out

    digests = {t: a["data_fingerprint"]["digest"] for t, a in arms.items()}
    if len(set(digests.values())) != 1:
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = (f"the arms did not read one set of observations, so "
                      f"their R factors are not comparable: {digests}")
        return out
    out["observations_identical_across_arms"] = True
    out["coordinates_identical_in_the_two_hands"] = (
        arms["model_hand"]["coordinates"]["digest"]
        == arms["other_hand"]["coordinates"]["digest"])
    if not out["coordinates_identical_in_the_two_hands"]:
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = ("the two hands were run on different coordinates, so "
                      "the comparison measures the coordinates and not the "
                      "hand")
        return out

    a, b = arms["model_hand"], arms["other_hand"]
    stats, gaps = [], {}
    for key in ("r", "rfree"):
        if a.get(key) is not None and b.get(key) is not None:
            stats.append(key)
            gaps[key] = round(b[key] - a[key], 4)
    out["statistics_used"] = stats
    out["gaps_other_hand_minus_model_hand"] = gaps
    out["margin"] = FIT_GAP_MIN
    out["free_set_present"] = "rfree" in stats
    if not stats:
        out["available"] = False
        out["says"] = UNDECIDED
        out["why"] = ("neither arm's log carried an R factor, so nothing was "
                      "compared")
        return out
    out["available"] = True
    decided = [g for g in gaps.values() if abs(g) > FIT_GAP_MIN]
    if not decided:
        out["says"] = UNDECIDED
        out["why"] = (
            f"the two hands fit these data equally: "
            f"{', '.join(f'{k} {v:+.4f}' for k, v in gaps.items())}, inside "
            f"the {FIT_GAP_MIN} margin. Coordinates that have not been "
            f"refined in either hand read this way, and so do coordinates "
            f"whose symmetry copies are too far apart to interact.")
    elif len({g > 0 for g in decided}) != 1:
        out["says"] = UNDECIDED
        out["why"] = (
            f"the statistics point opposite ways: "
            f"{', '.join(f'{k} {v:+.4f}' for k, v in gaps.items())}. One of "
            f"them is not measuring the hand.")
    else:
        rose = decided[0] > 0
        out["says"] = MODEL_HAND if rose else OTHER_HAND
        out["why"] = (
            f"moving the label to {other_group} and changing nothing else "
            f"{'raises' if rose else 'lowers'} "
            f"{', '.join(f'{k} by {v:+.4f}' for k, v in gaps.items())} over "
            f"{a['data_fingerprint']['n_reflections']} reflections with "
            f"identical coordinates. The coordinates are placed for "
            f"{model_group if rose else other_group}.")
    if "inverted" in arms:
        inv = arms["inverted"]
        same = [k for k in stats
                if inv.get(k) is not None
                and abs(inv[k] - a[k]) <= FIT_GAP_MIN]
        out["inverted_arm"] = {
            "r": inv.get("r"), "rfree": inv.get("rfree"),
            "space_group": inv["space_group"],
            "statistics_matching_the_declared_arm": same,
            "degeneracy_demonstrated": len(same) == len(stats),
            "reading": (
                "the coordinates carried through the change-of-hand "
                "operator and run in the other hand fit these data as the "
                "supplied coordinates fit in their own, so the amplitudes "
                "support both pairings equally and the gap above is a wrong "
                "PAIRING of model and hand rather than an artefact of "
                "relabelling a file"
                if len(same) == len(stats) else
                f"the inverted arm does NOT reproduce the declared arm ("
                + "; ".join(f"{k} {inv.get(k)} against {a.get(k)}"
                            for k in stats)
                + f"). An enantiomorphic pair predicts near equality, so "
                f"something besides the hand differs between the arms and "
                f"the comparison above needs re-examining.")}
    else:
        out["inverted_arm"] = {
            "degeneracy_demonstrated": False,
            "reading": ("the inverted arm was not run, so the degeneracy "
                        "rests on the general property of an enantiomorphic "
                        "pair rather than on a measurement of this "
                        "structure, and witness 3 has no negative control")}
    return out


# ----------------------------------------------------------------- witness 3

def _outlier_rows(text: str, section_title: str) -> dict:
    """The per-item rows inside one of REFMAC's outlier tables.

    Rows are matched by the section they sit in and not by their shape: every
    such table prints rows of the form `mod.= ... id.= ... dev= ... sig.=`,
    so a shape-only match counts another table's rows as this one's.

    A section that is absent returns zero rows and says so. REFMAC prints the
    table only when it has something to put in it, so absence is a fact about
    this log.
    """
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "****" in ln and section_title in ln:
            start = i + 1
            break
    if start is None:
        return {"n": 0, "example": None, "section_present": False}
    rows = []
    for ln in lines[start:]:
        if "****" in ln:
            break
        if " mod.=" in ln and " dev=" in ln and " sig.=" in ln:
            rows.append(ln.strip())
    return {"n": len(rows), "example": rows[0] if rows else None,
            "section_present": True}


def chirality_from_log(log_path) -> dict:
    """The chiral-volume statistic, whose reference is the CCP4 monomer
    library, read out of a refinement log.

    The library declares the expected sign of the volume at every chiral
    centre, so a model built from L-amino acids sits near the restraint
    target and its enantiomer sits many sigma away. The statistic is an rms
    over every centre in the model, ligands included, so it does not on its
    own attribute a deviation to the protein; the outlier row count is
    reported beside it.

    The value read is the first of the two columns REFMAC prints, which is
    the statistic before refinement, so it describes the coordinates as they
    were supplied. The two columns are equal at zero cycles, which is what
    every arm here runs.

    On a missing log, or one carrying no such line: UNDECIDED with the
    reason. Nothing was compared, so nothing was established, and this is not
    a pass.
    """
    p = pathlib.Path(log_path)
    if not p.exists():
        return {"status": UNDECIDED, "why": f"no log at {p}"}
    text = p.read_text(errors="replace")
    rms = sigma = n = refmac_rounded = cutoff = None
    for line in text.splitlines():
        if "Chiral volume outliers" in line and "****" not in line:
            # The threshold that defines an outlier row, read from the log
            # rather than assumed. It is a cutoff on the deviation and not a
            # cap on the count, so the rows are a total and not a sample.
            try:
                cutoff = float(line.split()[-1])
            except (ValueError, IndexError):
                pass
        if "Chiral centres: refined atoms" in line:
            bits = line.split()
            try:
                n = int(bits[-3])
                refmac_rounded = float(bits[-2])
                sigma = float(bits[-1])
            except (ValueError, IndexError):
                pass
        elif "Rms ChirVolume" in line:
            try:
                rms = float(line.split()[-2])
            except (ValueError, IndexError):
                pass
    if rms is None or sigma is None:
        return {"status": UNDECIDED, "n_centres": n, "log": str(p),
                "why": (f"{p} carries no chiral-volume rms or no restraint "
                        f"sigma, so the chirality was not measured")}
    chir = _outlier_rows(text, "Chiral volume outliers")
    vdw = _outlier_rows(text, "VDW outliers")
    # Without a centre count there is no denominator, so the fraction is
    # reported as unknown rather than as zero.
    frac = (round(chir["n"] / n, 4) if n else None)
    return {"status": "MEASURED", "rms_chiral_volume": rms,
            "rms_as_rounded_by_refmac": refmac_rounded,
            "restraint_sigma": sigma, "n_centres": n,
            "sigma_from_target": round(rms / sigma, 2) if sigma else None,
            "n_chiral_volume_outlier_rows": chir["n"],
            "outlier_sigma_cutoff": cutoff,
            "wrong_sign_fraction": frac,
            "wrong_sign_fraction_is": (
                f"{chir['n']} of {n} chiral centres deviate past the "
                f"{cutoff} sigma cutoff this log prints for its own outlier "
                f"tables" if n else
                "unknown: the log carried no chiral-centre count, so the "
                "rows have no denominator"),
            "chiral_outlier_example": chir["example"],
            "n_vdw_outlier_rows": vdw["n"],
            "reference": ("CCP4 monomer library, through REFMAC's chirality "
                          "restraints"),
            "log": str(p)}


def chirality(fit_record: dict) -> dict:
    """Whether the supplied coordinates carry a protein's own chirality.

    Two readings and one control. The statistic is taken from the arms the
    fit produced, and the two hands run on the same coordinates must return
    the same value, since the chiral volume is a property of the coordinates
    and the restraints and not of the space group. The inverted arm is the
    negative control: it must move the statistic from near its target to many
    sigma away, and where it does not, this witness declines rather than
    reporting a reading its instrument has not been shown to produce.

    On a fit that did not run: UNDECIDED, naming what was missing.
    """
    arms = (fit_record or {}).get("arms") or {}
    out = {"bars": {"wrong_sign_fraction_at_the_reference":
                    CHIRAL_WRONG_FRACTION_OK,
                    "wrong_sign_fraction_inverted":
                    CHIRAL_WRONG_FRACTION_INVERTED},
           "discriminates_on": (
               "the fraction of chiral centres whose volume deviates past "
               "the sigma cutoff the refinement log prints, which is what "
               "the reference's declared sign at each centre bears on. The "
               "rms is reported as the magnitude and is required to agree "
               "in direction.")}
    if "model_hand" not in arms:
        out["status"] = UNDECIDED
        out["says"] = UNDECIDED
        out["why"] = ("no refinement log exists for the supplied "
                      "coordinates, so their chirality was not measured "
                      "against any reference")
        return out
    out["as_supplied"] = chirality_from_log(arms["model_hand"]["log"])
    if "other_hand" in arms:
        out["as_supplied_other_hand_arm"] = chirality_from_log(
            arms["other_hand"]["log"])
    out["inverted"] = (chirality_from_log(arms["inverted"]["log"])
                       if "inverted" in arms else
                       {"status": UNDECIDED,
                        "why": "the inverted arm was not run"})
    sup, inv = out["as_supplied"], out["inverted"]
    cross = out.get("as_supplied_other_hand_arm")
    if sup.get("status") != "MEASURED":
        out["status"] = UNDECIDED
        out["says"] = UNDECIDED
        out["why"] = (f"the supplied coordinates' chirality was not "
                      f"measured: {sup.get('why')}")
        return out
    if cross and cross.get("status") == "MEASURED" and abs(
            cross["rms_chiral_volume"] - sup["rms_chiral_volume"]) > 0.001:
        out["status"] = UNDECIDED
        out["says"] = UNDECIDED
        out["why"] = (
            f"the two hands report different chiral-volume rms for the same "
            f"coordinates, {sup['rms_chiral_volume']} and "
            f"{cross['rms_chiral_volume']}. The statistic is a property of "
            f"the coordinates and the restraints, so a difference means one "
            f"of the two logs is not describing this model.")
        return out
    if sup.get("wrong_sign_fraction") is None:
        out["status"] = UNDECIDED
        out["says"] = UNDECIDED
        out["why"] = (f"the supplied coordinates' chiral centres have no "
                      f"denominator: {sup.get('wrong_sign_fraction_is')}")
        return out
    out["status"] = "MEASURED"
    ratio = sup["sigma_from_target"]
    if inv.get("status") != "MEASURED":
        out["separation_demonstrated"] = False
        out["says"] = UNDECIDED
        out["why"] = (
            f"the supplied coordinates sit at {sup['rms_chiral_volume']} "
            f"cubic Angstrom rms, {ratio} times the {sup['restraint_sigma']} "
            f"restraint sigma over {sup['n_centres']} centres, with "
            f"{sup['n_chiral_volume_outlier_rows']} outlier row(s). No "
            f"inverted arm was measured, so this instrument has not been "
            f"shown to separate a protein from its enantiomer on this model "
            f"and no reading is offered: {inv.get('why')}")
        return out
    # The control is symmetric. Which of the two arms carries the protein is
    # what this witness reports, so the separation test does not presume it:
    # one arm must agree with the reference at nearly every centre and the
    # other disagree at most of them, in either direction. The direction then
    # decides the reading.
    other = inv["sigma_from_target"]
    sup_frac, inv_frac = sup["wrong_sign_fraction"], inv.get(
        "wrong_sign_fraction")
    if inv_frac is None:
        out["separation_demonstrated"] = False
        out["says"] = UNDECIDED
        out["why"] = (f"the transformed arm's chiral centres have no "
                      f"denominator: {inv.get('wrong_sign_fraction_is')}")
        return out
    out["separation_demonstrated"] = bool(
        min(sup_frac, inv_frac) <= CHIRAL_WRONG_FRACTION_OK
        and max(sup_frac, inv_frac) >= CHIRAL_WRONG_FRACTION_INVERTED)
    out["separation"] = {
        "as_supplied_wrong_sign_fraction": sup_frac,
        "transformed_wrong_sign_fraction": inv_frac,
        "as_supplied_sigma": ratio,
        "transformed_sigma": other,
        "as_supplied_rms": sup["rms_chiral_volume"],
        "transformed_rms": inv["rms_chiral_volume"],
        "as_supplied_outlier_rows": sup["n_chiral_volume_outlier_rows"],
        "transformed_outlier_rows": inv["n_chiral_volume_outlier_rows"],
        "bars": {"at_the_reference": CHIRAL_WRONG_FRACTION_OK,
                 "inverted": CHIRAL_WRONG_FRACTION_INVERTED}}
    # The two measures must agree in direction. The count of centres that
    # disagree with the reference decides; the rms is a second reading of the
    # same thing, and a contradiction between them means one is not measuring
    # chirality here.
    if (sup_frac - inv_frac) * (ratio - other) < 0:
        out["says"] = UNDECIDED
        out["why"] = (
            f"the two readings point opposite ways: the wrong-sign fraction "
            f"is {sup_frac} as supplied against {inv_frac} transformed, "
            f"while the rms is {sup['rms_chiral_volume']} against "
            f"{inv['rms_chiral_volume']}. One of them is not measuring "
            f"chirality on this model.")
    elif not out["separation_demonstrated"]:
        out["says"] = UNDECIDED
        out["why"] = (
            f"{sup['n_chiral_volume_outlier_rows']} of {sup['n_centres']} "
            f"centres disagree with the reference as supplied "
            f"(fraction {sup_frac}) and "
            f"{inv['n_chiral_volume_outlier_rows']} of {inv['n_centres']} "
            f"once transformed (fraction {inv_frac}). Separating a protein "
            f"from its enantiomer requires one arm at or below "
            f"{CHIRAL_WRONG_FRACTION_OK} and the other at or above "
            f"{CHIRAL_WRONG_FRACTION_INVERTED}, which these do not, so the "
            f"instrument has not been shown to separate them here and gives "
            f"no reading.")
    elif sup_frac <= CHIRAL_WRONG_FRACTION_OK:
        out["says"] = AS_SUPPLIED_IS_PROTEIN
        out["why"] = (
            f"the supplied coordinates sit at {sup['rms_chiral_volume']} "
            f"cubic Angstrom rms, {ratio} times the "
            f"{sup['restraint_sigma']} restraint sigma over "
            f"{sup['n_centres']} centres, with "
            f"{sup['n_chiral_volume_outlier_rows']} outlier row(s). Carried "
            f"through the change-of-hand operator the same coordinates sit "
            f"at {inv['rms_chiral_volume']}, "
            f"{inv['sigma_from_target']} sigma, with "
            f"{inv['n_chiral_volume_outlier_rows']} outlier row(s). The "
            f"reference declares the expected sign at each centre, so of the "
            f"two only the supplied model is built from L-amino acids.")
    else:
        out["says"] = AS_SUPPLIED_IS_INVERTED
        out["why"] = (
            f"the supplied coordinates sit at {sup['rms_chiral_volume']} "
            f"cubic Angstrom rms, {ratio} times the "
            f"{sup['restraint_sigma']} restraint sigma, with "
            f"{sup['n_chiral_volume_outlier_rows']} outlier row(s) over "
            f"{sup['n_centres']} centres, while the same coordinates carried "
            f"through the change-of-hand operator sit at "
            f"{inv['rms_chiral_volume']}, {other} sigma, with "
            f"{inv['n_chiral_volume_outlier_rows']} outlier row(s). The "
            f"protein's own chirality is in the transformed model and not in "
            f"the supplied one, so the coordinates themselves are inverted "
            f"and no change of label corrects them.")
    return out


# ------------------------------------------------------------ reference data

def reference_data() -> dict:
    """Where every external fact in this diagnosis comes from, and its age.

    Two reference datasets, and neither is consulted over a network:

    * the space-group table, which decides whether two groups are an
      enantiomorphic pair. It is a derivative of the International Tables
      distributed inside the gemmi wheel, so it is a snapshot of that
      package's release and is selected by whichever gemmi this interpreter
      imported. The pairs are derived from it on every call rather than held
      as a list here, so the answer tracks the installed copy. Each pair is
      then required to satisfy the properties that define one, and the
      derived set is compared against the table's own enantiomorphic flag,
      which is tabulated rather than computed. Both come from the same
      snapshot, so that comparison is a consistency check and not an external
      one.
    * the CCP4 monomer library, which declares the expected chiral volume at
      every centre and is what makes witness 3 a measurement against
      something outside both models. It is bundled with CCP4, carries no
      version string, and is dated here by its newest component file. A
      component released after that date reads as absent, which is evidence
      about this copy first.

    On a machine with neither: the record states it and the witnesses that
    depend on them decline. A missing input never reads as a pass.
    """
    out = {"space_group_table": pair_table()}
    out["space_group_table"].update({
        "authoritative_source": ("International Tables for Crystallography "
                                 "Volume A"),
        "what_is_installed": ("a derivative table bundled in the gemmi "
                              "distribution"),
        "selected_by": "the gemmi module this interpreter imported",
        "what_breaks_if_it_is_stale_or_wrong": (
            "a pair that the table does not support is not recognised, so "
            "this diagnosis reports the groups as unrelated and declines. "
            "The failure direction is a refusal to diagnose rather than a "
            "wrong verdict, because every pair is confirmed against the "
            "properties that define one before it is used.")}) 
    try:
        from ..ligand.ccd import find_monomer_library
        from ..setup_cmd import _monomer_library_detail
        lib = find_monomer_library()
        out["monomer_library"] = _monomer_library_detail(lib)
        out["monomer_library"]["found_by"] = (
            "depverdict.geometry.library.chosen: the library the refinement "
            "program reads, which is the one every restraint and check in "
            "this package uses")
        out["monomer_library"]["what_breaks_if_it_is_absent"] = (
            "witness 3 has no reference, so the chirality reading is "
            "UNDECIDED and the fit alone cannot distinguish a wrong label "
            "from an inverted model")
    except Exception as exc:                                   # noqa: BLE001
        out["monomer_library"] = {
            "path": None,
            "error": f"{type(exc).__name__}: {exc}",
            "note": "not located; the chirality witness cannot run"}
    try:
        from ..refine import refmac
        out["refinement_program"] = {"path": refmac.find_refmac()}
    except Exception as exc:                                   # noqa: BLE001
        out["refinement_program"] = {
            "path": None, "why": str(exc),
            "note": ("neither the fit nor the chirality witness can run "
                     "without it")}
    return out


# ----------------------------------------------------------------- the verdict

#: Verdicts. Each names a file or declines to.
CORRECT_REFLECTIONS = "CORRECT THE REFLECTION FILE'S SPACE GROUP"
CORRECT_MODEL_RECORD = "CORRECT THE COORDINATE FILE'S SPACE GROUP RECORD"
CORRECT_BOTH = "CORRECT THE SPACE GROUP IN BOTH FILES"
COORDINATES_INVERTED = "THE COORDINATES ARE AN INVERTED MODEL"
NO_DISAGREEMENT = "NO DISAGREEMENT BETWEEN THESE TWO FILES"
NOT_APPLICABLE = "NOT APPLICABLE"
UNDECIDED_VERDICT = "UNDECIDED"

LIMITS = (
    "This says which hand the SUPPLIED COORDINATES belong to and which "
    "file's declaration disagrees with that. It does not say the structure "
    "is correct, and it bears on no other axis of the deposition. The hand "
    "cannot be read from the data alone: that is the defining property of an "
    "enantiomorphic pair, and the inverted arm measures it rather than "
    "assuming it.")


def _evidence(fit_w: dict, chir_w: dict) -> str:
    """The figures the verdict rests on, in one sentence, from this run.

    Each clause is written only where its witness produced the numbers, so a
    witness that declined leaves a statement that it did rather than a gap.
    """
    bits = []
    arms = (fit_w or {}).get("arms") or {}
    a, b = arms.get("model_hand") or {}, arms.get("other_hand") or {}
    stats = (fit_w or {}).get("statistics_used") or []
    for key, name in (("rfree", "R-free"), ("r", "R")):
        if key in stats and a.get(key) is not None and b.get(key) is not None:
            bits.append(f"{name} {a[key]:.4f} under {a.get('space_group')} "
                        f"against {b[key]:.4f} under {b.get('space_group')}")
    inv = arms.get("inverted") or {}
    if inv.get("r") is not None:
        bits.append(f"the coordinates carried into "
                    f"{inv.get('space_group')} returning R {inv['r']:.4f}")
    if not bits:
        bits.append(f"the fit was not measured ({(fit_w or {}).get('why')})")
    sup = (chir_w or {}).get("as_supplied") or {}
    cinv = (chir_w or {}).get("inverted") or {}
    if sup.get("rms_chiral_volume") is not None \
            and cinv.get("rms_chiral_volume") is not None:
        bits.append(
            f"chiral-volume rms {sup['rms_chiral_volume']} against "
            f"{cinv['rms_chiral_volume']} once inverted, over "
            f"{sup.get('n_centres')} centres referenced to the CCP4 monomer "
            f"library")
    elif sup.get("rms_chiral_volume") is not None:
        bits.append(f"chiral-volume rms {sup['rms_chiral_volume']} with no "
                    f"inverted arm to compare it against")
    else:
        bits.append("chirality was not measured")
    return "Measured: " + "; ".join(bits) + "."


def _verdict(rel: dict, fit_w: dict, chir_w: dict, asu: dict,
             model_path: str, sf_path: str) -> dict:
    """The verdict, derived from the witnesses and from nothing else.

    Every branch states a different action and every branch is reachable:
    the relation can be any of its four values or undecided, the fit can
    favour either hand or decline, and chirality can read the coordinates as
    a protein, as an inverted model, or decline.
    """
    r = rel.get("relation")
    partner = (rel.get("model_enantiomorph") or {}).get("partner")
    fit_says = fit_w.get("says", UNDECIDED)
    chir_says = chir_w.get("says", UNDECIDED)
    out = {"file_to_change": None, "change_to": None}
    if r == UNDECIDED:
        return {**out, "verdict": UNDECIDED_VERDICT, "why": rel.get("why")}
    if r == NO_PARTNER:
        return {**out, "verdict": NOT_APPLICABLE, "why": rel.get("why")}
    if r == UNRELATED:
        return {**out, "verdict": NOT_APPLICABLE, "why": rel.get("why")}

    evidence = _evidence(fit_w, chir_w)
    if chir_says == AS_SUPPLIED_IS_INVERTED:
        written = (fit_w.get("inverted_model") or {}).get("path")
        return {**out, "verdict": COORDINATES_INVERTED,
                "file_to_change": model_path,
                "change_to": ("the coordinates themselves, carried through "
                              "the change-of-hand operator"),
                "why": (
                    f"chirality refuses the coordinates outright, so no "
                    f"change of label corrects them and the fit cannot "
                    f"choose a file: an inverted model fits these "
                    f"amplitudes as well as the right one, which is what "
                    f"the control arm measures. {evidence}"
                    + (f" The control arm wrote those transformed "
                       f"coordinates at {written}. They are an arm of this "
                       f"measurement: nothing has been refined against them "
                       f"and they are not a deposition file."
                       if written else ""))}
    if chir_says == UNDECIDED:
        if r == SAME:
            return {**out, "verdict": NOT_APPLICABLE,
                    "why": (
                        f"the two files agree on {rel['model_group']}, so "
                        f"there is no disagreement for this diagnosis to "
                        f"resolve, and neither the fit nor the chirality "
                        f"produced a reading. Nothing here says the agreed "
                        f"hand is the crystal's. {evidence}")}
        return {**out, "verdict": UNDECIDED_VERDICT,
                "why": (
                    f"the fit cannot distinguish a wrong label from an "
                    f"inverted model on its own, and chirality gave no "
                    f"reading. {evidence}")}
    if fit_says == UNDECIDED:
        return {**out, "verdict": UNDECIDED_VERDICT,
                "why": (f"chirality reads the coordinates as a protein and "
                        f"the fit does not choose a hand, so no file is "
                        f"named. {evidence}")}

    how = ((f" All {asu.get('n_reflections_checked')} reflections lie in the "
            f"asymmetric unit of both groups, so the correction is "
            f"{asu.get('correction_is')}.")
           if asu.get("decided") else
           " Whether the correction is a relabel was not established: "
           + str(asu.get("why")))
    unfixed = asu.get("what_a_relabel_does_not_correct") or []
    if unfixed:
        how += " " + " ".join(unfixed)

    if r == SAME:
        if fit_says == MODEL_HAND:
            return {**out, "verdict": NO_DISAGREEMENT,
                    "why": (f"both files declare {rel['model_group']}, the "
                            f"coordinates fit that hand and not its "
                            f"enantiomorph, and they carry a protein's own "
                            f"chirality. {evidence} Another file in the "
                            f"deposition may still declare "
                            f"{partner}; this run saw two.")}
        return {"verdict": CORRECT_BOTH, "file_to_change": None,
                "change_to": partner,
                "why": (f"both files declare {rel['model_group']} and the "
                        f"coordinates fit {partner} instead, while carrying "
                        f"a protein's own chirality. The coordinates are "
                        f"placed for the hand neither file declares. "
                        f"{evidence}{how}")}
    if fit_says == MODEL_HAND:
        return {"verdict": CORRECT_REFLECTIONS, "file_to_change": sf_path,
                "change_to": rel["model_group"],
                "why": (f"the coordinates fit {rel['model_group']}, which "
                        f"the model declares, and not {rel['data_group']}, "
                        f"which the reflection file declares, and they carry "
                        f"a protein's own chirality. The hand of an "
                        f"enantiomorphic pair is invisible to indexing and "
                        f"scaling, so a label written at that stage is "
                        f"provisional; the refinement was done in the hand "
                        f"the structure was solved in. {evidence}{how}")}
    return {"verdict": CORRECT_MODEL_RECORD, "file_to_change": model_path,
            "change_to": rel["data_group"],
            "why": (f"the coordinates fit {rel['data_group']}, which the "
                    f"reflection file declares, and not "
                    f"{rel['model_group']}, which the model's own record "
                    f"declares, while carrying a protein's own chirality. "
                    f"The record on the coordinate file disagrees with the "
                    f"coordinates in it. {evidence}{how}")}


def _as_mtz(path: pathlib.Path, work: pathlib.Path) -> dict:
    """A reflection file as an MTZ, converting an mmCIF once if needed.

    The archive distributes structure factors as mmCIF and refinement
    programs write MTZ, so both arrive. A file that is neither raises rather
    than being reported as carrying no amplitudes, which would read as a fact
    about the data.
    """
    try:
        gemmi.read_mtz_file(str(path))
        return {"path": str(path), "converted": False}
    except Exception as mtz_error:                             # noqa: BLE001
        # Converted as the refinement converts it, with the deposited test
        # set carried in the convention REFMAC reads.
        from ..refine.refmac import reflections_for_refinement
        mtz, fmt, errors, test_set = reflections_for_refinement(path)
        if mtz is None:
            raise ValueError(
                f"{path} is neither a readable MTZ nor a readable "
                f"structure-factor mmCIF, so no reflection was read. "
                f"As MTZ: {mtz_error}. " + " | ".join(errors))
        work.mkdir(parents=True, exist_ok=True)
        dest = work / "reflections_from_mmcif.mtz"
        mtz.write_to_file(str(dest))
        return {"path": str(dest), "converted": True, "source_format": fmt,
                "source": str(path), "test_set": test_set}


def diagnose(model: str, sf: str = "", out_dir: str = "",
             amplitudes: str = "", include_inverted_arm: bool = True) -> dict:
    """Which hand of an enantiomorphic pair these data support, and which
    file to change.

    `model` and `sf` are a coordinate file and a reflection file whose space
    groups disagree. `out_dir` holds the refinement arms and their inputs;
    with none, a temporary directory is used and the artefacts are discarded,
    which the record states. `amplitudes` is for the common case where the
    file carrying the disputed label holds intensities only, as a scaling
    output does: the fit is then measured over the amplitudes and the
    observations the two files share are reported, so the transfer is checked
    rather than assumed. `include_inverted_arm` False drops the control, and
    the record then states that the degeneracy rests on the general property
    rather than on a measurement and that witness 3 has no negative control.

    Nothing is written outside `out_dir`, nothing is uploaded, and the inputs
    are verified byte-identical after every refinement.

    On a model whose space group has no enantiomorph: NOT APPLICABLE, which
    is neither a pass nor a failure. On a missing reflection file, or with no
    refinement program or no monomer library: UNDECIDED, naming what did not
    run. UNDECIDED names no file to change.
    """
    guard = ReadOnlyGuard()
    mp = guard.register(model)
    sfp = guard.register(sf) if sf else None
    ap = guard.register(amplitudes) if amplitudes else None
    temp = None
    if out_dir:
        work = guard.assert_outside_inputs(out_dir)
    else:
        temp = tempfile.TemporaryDirectory(prefix="hand_diagnosis_")
        work = pathlib.Path(temp.name)
    work.mkdir(parents=True, exist_ok=True)

    st = gemmi.read_structure(str(mp))
    model_raw = st.spacegroup_hm or ""
    model_sg = (gemmi.find_spacegroup_by_name(model_raw)
                if model_raw else None)
    out = {"model": str(mp),
           "structure_factors": str(sfp) if sfp else None,
           "amplitudes": str(ap) if ap else None,
           "out_dir": str(work),
           "artefacts_kept": bool(out_dir),
           "model_declares": model_raw or None,
           "what_this_establishes": __doc__.strip(),
           "what_this_does_not_establish": LIMITS,
           "reference_data": reference_data()}
    try:
        if model_sg is None:
            out["pair_witness"] = {
                "relation": UNDECIDED,
                "why": (f"the model declares {model_raw!r}, which is not a "
                        f"name in the space-group table, so no pair could be "
                        f"derived")}
            out.update(_verdict(out["pair_witness"], {}, {}, {},
                                str(mp), str(sfp or "")))
            return out
        if sfp is None:
            e = enantiomorph(model_sg)
            out["pair_witness"] = {
                "relation": NO_PARTNER if not e.get("has_partner")
                else UNDECIDED,
                "model_group": model_sg.xhm(), "data_group": None,
                "model_enantiomorph": e,
                "why": (e.get("why") if not e.get("has_partner") else
                        f"{model_sg.xhm()} is one of an enantiomorphic pair "
                        f"with {e['partner']}, and no reflection file was "
                        f"supplied, so nothing was compared and neither the "
                        f"fit nor the chirality was measured. This is NOT a "
                        f"finding that the hand is right.")}
            out.update(_verdict(out["pair_witness"], {}, {}, {},
                                str(mp), ""))
            return out

        conv = _as_mtz(pathlib.Path(sfp), work / "inputs" / "converted")
        mtz = gemmi.read_mtz_file(conv["path"])
        out["reflection_file"] = conv
        data_sg = mtz.spacegroup if mtz.spacegroup else None
        out["data_declares"] = data_sg.xhm() if data_sg else None
        rel = relation(model_sg, data_sg)
        groups = [model_sg] + ([data_sg] if data_sg is not None
                               and data_sg.xhm() != model_sg.xhm() else [])
        e = rel.get("model_enantiomorph") or {}
        if e.get("has_partner") and len(groups) == 1:
            groups.append(gemmi.SpaceGroup(e["partner"]))
        rel["asu_and_columns"] = asu_status(mtz, groups)
        out["pair_witness"] = rel

        if not e.get("has_partner"):
            out.update(_verdict(rel, {}, {}, rel["asu_and_columns"],
                                str(mp), str(sfp)))
            return out

        fit_against, transfer = conv["path"], None
        if ap is not None:
            amp = _as_mtz(pathlib.Path(ap), work / "inputs" / "converted_amp")
            transfer = shared_observations(conv["path"], amp["path"])
            out["transfer_check"] = transfer
            if transfer.get("same_observations"):
                fit_against = amp["path"]
            else:
                out["fit_witness"] = {
                    "available": False, "says": UNDECIDED,
                    "why": (f"the amplitudes supplied are not the same "
                            f"observations as the file whose label is in "
                            f"question, so a fit measured over them would "
                            f"answer a different question: "
                            f"{transfer.get('why')}")}
                out["chirality_witness"] = chirality(out["fit_witness"])
                out.update(_verdict(rel, out["fit_witness"],
                                    out["chirality_witness"],
                                    rel["asu_and_columns"], str(mp),
                                    str(sfp)))
                return out

        out["fit_witness"] = fit(
            str(mp), fit_against, str(work), model_sg.xhm(), e["partner"],
            include_inverted_arm=include_inverted_arm)
        out["chirality_witness"] = chirality(out["fit_witness"])
        out.update(_verdict(rel, out["fit_witness"],
                            out["chirality_witness"],
                            rel["asu_and_columns"], str(mp), str(sfp)))
        out["inputs_unchanged"] = guard.verify_unchanged()
        return out
    finally:
        if temp is not None:
            temp.cleanup()
