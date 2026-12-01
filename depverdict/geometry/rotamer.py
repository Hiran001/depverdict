# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Deciding whether a flagged side-chain torsion should be moved, and where to.

A rotamer outlier in a structure carrying several copies of the molecule is
one of three cases, each calling for a different action:

  * an isolated error, where most copies agree on a conformation the
    evaluator accepts and the flagged copy sits in density that does not
    support it. The target of the correction is measured in the same crystal
    at the same resolution.
  * a systematic feature, where the copies agree on the conformation the
    evaluator rejects and the density supports it. Moving it would change
    well-ordered model to improve a percentile.
  * unresolved, where the density does not separate the conformations, or
    there is no consensus to move toward. The position is left as modelled
    and the reason is reported.

Systematic features occur in practice, so an abstention with its reason is
part of the result. `depverdict/diagnose/ncs.py` describes two from an 8-copy
structure: a strained angle present in every copy, where idealising it
breaks the rotamer, and a backbone conformation the copies agree on to under
a degree, where a peptide flip moves the outlier onto the neighbour and
worsens R-free. On the entry in `bench/rotamer_ncs_evidence.json`, the
position carrying a third of the report's rotamer flags is of this kind: six
of eight copies hold one conformation, agree to about two degrees in every
torsion, and reach a higher side-chain density than the two copies the
evaluator prefers. Correcting every rotamer flag would move the
best-supported copies in that structure.

The decision rule has three conditions, each a separate claim:

  1. A strict majority of the copies the evaluator scored agree, within
     `SAME_CONFORMER_DEG` in every torsion, on one conformation, and the
     evaluator accepts every copy in it. A majority is required because the
     claim is that most copies of this molecule take this conformation. A
     tie is not a majority and is left alone.
  2. That conformation's best side-chain density exceeds the flagged
     copy's. This is the direction of the correction, read from the map.
  3. The flagged copy is itself unsupported at `diagnose.density.WEAK`, the
     threshold this package uses for an atom the map does not place.
     Without this condition a well-ordered side chain could be moved
     because another copy scores better.

Each condition is motivated independently: reproducibility across copies,
the direction read from the data, and the package's existing threshold for
an atom the map does not place. No condition carries a value fitted to an
entry. The conditions derive from the grouping of one entry's flagged
positions, so that entry illustrates the rule and is not a test of it.

This module proposes. The written model is judged by `molprobity.rotalyze`,
which on the entry in `bench/molprobity_agreement.json` reproduces a
validation report's rotamer outlier set residue for residue, so acceptance
is measured against the criterion a depositor is judged on.
"""
from __future__ import annotations

import pathlib
import re

import gemmi

from . import rotamer_lib
from .. import ccp4
from ..diagnose import density as D

#: Two copies are in the same conformation when every torsion agrees within
#: this many degrees, the torsion precision a mid-resolution model supports.
#: A conformation in this module is a label assigned by this tolerance, as
#: `group_copies` defines it.
SAME_CONFORMER_DEG = 20.0

#: The smallest consensus worth copying, independent of the majority rule. A
#: single copy is not a consensus, whatever fraction of the copies it is.
MIN_CONSENSUS_COPIES = 2


#: A residue number as the evaluator prints it: digits, then an optional
#: insertion code. `52A` is residue 52 insertion code A, which is a
#: different residue from 52, and in the archive they occur together.
_SEQID = re.compile(r"^(-?\d+)([A-Za-z]?)$")

#: A chain name and a residue number written into one field. The evaluator
#: prints the header in fixed-width columns, so a four-digit number fills
#: its own and abuts the chain: `F1109` is chain F, residue 1109. The
#: chain is the leading run of letters, which is empty when the chain field
#: itself is blank, and the rest is the number with its optional insertion
#: code. A field this cannot split is recorded rather than guessed at.
_GLUED = re.compile(r"^([A-Za-z]*)(-?\d+[A-Za-z]?)$")


#: MolProbity reads no model from a multi-block mmCIF. REFMAC's output
#: carries the restraint dictionary alongside the coordinates, so a
#: `refmacat` model can have six or more data blocks, and
#: `molprobity.rotalyze` and `molprobity.clashscore` then exit 1 with
#: "0 model(s) found" while gemmi reads the same file correctly.
#:
#: A multi-block mmCIF is therefore reduced to its coordinate block in a
#: temporary file before the program sees it, and the chain count is
#: asserted unchanged. Reducing is preferred to reading the PDB that REFMAC
#: writes beside it, because a PDB cannot carry every model this package
#: handles, and so that the file measured is the file named.
def single_block_copy(model: str, scratch: str = "") -> tuple:
    """(path to use, note). The input itself when it needs no reduction."""
    import tempfile
    p = pathlib.Path(model)
    if p.suffix.lower() not in (".cif", ".mmcif"):
        return str(p), ""
    try:
        doc = gemmi.cif.read(str(p))
    except Exception:
        return str(p), ""
    if len(doc) <= 1:
        return str(p), ""
    coord = None
    for b in doc:
        if b.find_loop("_atom_site.group_PDB") or \
                b.find_loop("_atom_site.id"):
            coord = b
            break
    if coord is None:
        return str(p), ""
    before = len(gemmi.read_structure(str(p))[0])
    d = pathlib.Path(scratch or tempfile.mkdtemp(prefix="mp_single_"))
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{p.stem}_coords.cif"
    one = gemmi.cif.Document()
    one.add_copied_block(coord)
    one.write_file(str(out))
    after_st = gemmi.read_structure(str(out))
    assert len(after_st[0]) == before, (
        f"reducing {p} to its coordinate block changed the chain count "
        f"from {before} to {len(after_st[0])}")
    return str(out), (f"reduced from {len(doc)} data blocks to its "
                      f"coordinate block, because MolProbity reads no "
                      f"model from a multi-block mmCIF")

#: The evaluator prints the residue name field as `<altloc><resname>`, with
#: the alternate conformation prefixed and no separator. It scores amino
#: acids, whose names are three characters, so a longer field carries an
#: altloc in its first character. Read whole, the field would give `BGLU`
#: as a component name, which matches no modelled residue.
def split_comp(field: str) -> tuple[str, str]:
    """(altloc, component) from the evaluator's residue-name field."""
    f = field.strip().upper()
    if len(f) > 3:
        return f[0], f[1:]
    return "", f


def residue_key(chain: str, seqid_field: str, comp: str):
    """(chain, number, insertion code, altloc, component), or None.

    The insertion code and the alternate conformation are fields of their
    own rather than being stripped or merged into the component. Stripping
    the code makes `52` and `52A` one key; folding the altloc into the
    component makes `BGLU` a component that does not exist.
    """
    m = _SEQID.match(seqid_field.strip())
    if m is None:
        return None
    altloc, component = split_comp(comp)
    return (chain.strip(), int(m.group(1)), m.group(2).strip(),
            altloc, component)


class EvaluatorFailed(RuntimeError):
    """The rotamer evaluator could not be run, so nothing was measured.

    Raised rather than returning an empty outlier list, because an empty
    list from a program that did not run is a false statement that the model
    carries no outlier.
    """


def evaluate(model: str, outliers_only: bool = False,
             copy: dict | None = None) -> dict:
    """`molprobity.rotalyze` on this model, one row per scored residue.

    Returns `rows`, keyed by (chain, number, insertion code, altloc,
    component), with the CCP4 entry point used and the evaluator's version.
    Raises `EvaluatorFailed` when the program exits non-zero, when a row
    cannot be keyed to a residue, or when no row is parsed.

    The model is passed positionally. `model=PATH` is accepted by rotalyze
    and ignored by its sibling `molprobity.ramalyze`, which prints the path
    back in its parameter summary and then exits 1 with "0 model(s) found".
    The positional form works for both programs, and the return code is
    checked.

    `copy` is a MolProbity copy as `depverdict.validate.molprobity.select`
    returns it. With one, that copy's `molprobity.rotalyze` runs in its
    own suite's environment and the record names it under
    `molprobity_copy`. Without one, `molprobity.rotalyze` is run by name
    inside CCP4's environment and the record names no copy.
    """
    import shutil
    import tempfile
    # A copy reduced to one block is a full set of coordinates, so it is
    # made in a scratch directory removed when the program returns.
    scratch = tempfile.mkdtemp(prefix="mp_single_")
    try:
        use, note = single_block_copy(str(model), scratch=scratch)
        extra = ["outliers_only=True"] if outliers_only else []
        if copy is None:
            r, how = ccp4.run(["molprobity.rotalyze", use] + extra,
                              timeout=3600)
        else:
            from ..validate import molprobity as _mp
            r, how = _mp.run_program(copy, _mp.ROTALYZE_PROG,
                                     [use] + extra, timeout=3600)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if r.returncode != 0:
        raise EvaluatorFailed(
            f"molprobity.rotalyze exited {r.returncode} on {use}"
            f"{' (' + note + ')' if note else ''}. Nothing "
            f"was measured, and an empty outlier list here would be a false "
            f"statement that the model carries none. "
            f"{r.stderr.strip()[-300:]}")
    rows, unparsed = {}, []
    summary = None
    for line in r.stdout.splitlines():
        if line.startswith("SUMMARY"):
            # The program's own last line, kept: a reader that needs to
            # know the output was not cut short checks for it.
            summary = line.strip()
            continue
        if line.startswith("residue:") or ":" not in line:
            continue
        p = line.split(":")
        h = p[0].split()
        # Every row the program prints is either keyed or recorded as
        # unparsed, so the outlier set accounts for all of them.
        #
        # The residue header is written in fixed-width columns, so a
        # four-digit residue number fills its field and runs into the chain
        # name: `F1109  CYS` is chain F, residue 1109. On 4ONT that is 319
        # of 1040 rows, every residue numbered past 999. A blank chain gives
        # the same two-token shape and splits the same way, into an empty
        # chain and the number.
        if len(h) == 2:
            m2 = _GLUED.match(h[0])
            if m2 is None:
                unparsed.append(line.strip()[:80])
                continue
            h = [m2.group(1), m2.group(2), h[1]]
        elif len(h) != 3:
            unparsed.append(line.strip()[:80])
            continue
        key = residue_key(h[0], h[1], h[2])
        if key is None:
            # A row that cannot be keyed is recorded, so that the counts
            # cover every row the program printed.
            unparsed.append(line.strip()[:80])
            continue
        rows[key] = {
            "score_pct": float(p[2]),
            "chis": [float(x) if x.strip() else None for x in p[3:7]],
            "outlier": "OUTLIER" in line,
            "rotamer": p[8].strip() if len(p) > 8 else "",
        }
    if unparsed:
        raise EvaluatorFailed(
            f"{len(unparsed)} row(s) of molprobity.rotalyze output on "
            f"{model} could not be keyed to a residue, so the outlier set "
            f"would be incomplete and nothing is returned. First: "
            f"{unparsed[0]!r}")
    if not rows:
        raise EvaluatorFailed(
            f"molprobity.rotalyze exited 0 on {model} and no residue row "
            f"was parsed from its output, so nothing was measured. The "
            f"output began: {r.stdout[:200]!r}")
    if copy is None:
        return {"rows": rows, "summary": summary, "ccp4_entry": how,
                "version": evaluator_version()}
    from ..validate import molprobity as _mp
    return {"rows": rows, "summary": summary, "ccp4_entry": how,
            "version": evaluator_version(copy),
            "molprobity_copy": _mp.copy_record(copy)}


def evaluator_version(copy: dict | None = None) -> str | None:
    """The version the evaluator reports, or None.

    Recorded because a verdict from this program is comparable with a
    validation report's verdict only when both builds are named. With
    `copy`, the version is that copy's.
    """
    try:
        if copy is None:
            r, _ = ccp4.run(["molprobity.rotalyze", "--version"],
                            timeout=300)
        else:
            from ..validate import molprobity as _mp
            r, _ = _mp.run_program(copy, _mp.ROTALYZE_PROG, ["--version"],
                                   timeout=300)
    except Exception:                                       # noqa: BLE001
        return None
    for line in (r.stdout + r.stderr).splitlines():
        line = line.strip()
        if line and not line.startswith(("=", "Starting", "Sorry")):
            return line
    return None


def _circ_delta(x: float, y: float) -> float:
    d = abs(x - y) % 360.0
    return min(d, 360.0 - d)


#: Decimal places the within-group spread is reported to. Named because the
#: postcondition comparing a measured diameter against the reported spread
#: compares at the precision the figure is reported at: an exact comparison
#: would fail on the rounding alone.
SPREAD_DECIMALS = 1


def _circ_spread(angles) -> float:
    a = sorted(x % 360.0 for x in angles)
    if len(a) < 2:
        return 0.0
    # The wrap gap is not reduced modulo 360. For a set of identical angles
    # it is a full turn, which makes the largest empty arc 360 and the
    # spread 0. Reduced modulo 360 it would be 0, and the tightest possible
    # group would report a spread of 360.
    gaps = [a[i + 1] - a[i] for i in range(len(a) - 1)]
    gaps.append(a[0] + 360.0 - a[-1])
    return 360.0 - max(gaps)


def _min_sidechain_sigma(res, maps, altloc: str = "") -> float | None:
    """The weakest side-chain density of one conformer of this residue.

    The torsions of a copy are measured per conformer, so its density is
    read for the same conformer, named by `altloc`. Conditions 2 and 3 of
    the decision compare this value, and each copy of a multi-conformer
    residue is scored with its own conformer's density.

    Returns None when the named conformer is not present. That is a missing
    measurement: it is reported as `density_not_read`, and no other
    conformer's value is substituted.
    """
    s = D.sidechain_support(res, maps)
    confs = s["conformers"]
    key = (altloc or "").strip().upper()
    conf = confs.get(key)
    if conf is None and not key:
        # A blank altloc names the residue's only conformer where there is
        # exactly one. Where there are several, a blank altloc selects none
        # of them and the measurement is missing.
        conf = next(iter(confs.values()), None) if len(confs) == 1 else None
    if conf is None:
        return None
    vals = [a["map_2fofc_sigma"] for a in conf.get("atoms", [])]
    return min(vals) if vals else None


def chain_correspondence(st) -> dict:
    """Which chains hold the same molecule, so their copies may vote.

    A shared residue number is not correspondence. Keyed by number,
    insertion code and component alone, two chains of different entities
    that share a residue number and type would join one consensus, and a
    conformation would be transferred between unrelated local environments.

    Chains are grouped by sequence: the entity's declared sequence where
    the file carries one, otherwise the chain's modelled polymer sequence,
    otherwise the chain alone. Within a group the modelled sequence lengths
    and the entity assignments are compared. The entity assignment is the
    correspondence the archive uses and the one a validation report is
    keyed to. A difference in either is reported in the record rather than
    resolved, because the labelling a deposition supplies is itself under
    validation.

    Returns {chain name: group key} plus a record under the key `_record`
    describing how each group was decided, how many there are, each
    difference found, and any chain that carries no sequence.
    """
    groups: dict = {}
    record: dict = {"chains": {}, "disagreements": [],
                    "chains_without_a_sequence": []}
    # The group key is the sequence rather than the entity name. An entity
    # name is a label within one file: for a PDB-format file with no SEQRES
    # `setup_entities` creates one entity per chain, so keying on the name
    # there would put every chain in its own group and no position could
    # reach a consensus. A sequence is the same quantity in every file that
    # carries the molecule.
    #
    # The declared sequence is preferred over the modelled one. Copies
    # disordered to different extents model different residues and share a
    # SEQRES, so keying on what is modelled would split them for a reason
    # that concerns the crystal rather than the molecule.
    ent_of_subchain, full_of_entity = {}, {}
    for ent in getattr(st, "entities", []) or []:
        full_of_entity[ent.name] = gemmi.one_letter_code(ent.full_sequence)
        for sub in ent.subchains:
            ent_of_subchain[sub] = ent.name
    for ch in st[0]:
        try:
            pol = ch.get_polymer()
            modelled = (gemmi.one_letter_code(pol.extract_sequence())
                        if len(pol) else "")
        except Exception:                                   # noqa: BLE001
            modelled = ""
        subs = sorted({r.subchain for r in ch if r.subchain})
        ents = sorted({ent_of_subchain[s] for s in subs
                       if s in ent_of_subchain})
        declared = ""
        for e in ents:
            if full_of_entity.get(e):
                declared = full_of_entity[e]
                break
        if declared:
            key, how = f"seqres:{declared}", "declared sequence"
        elif modelled:
            key, how = f"modelled:{modelled}", "modelled sequence"
        else:
            key, how = f"chain:{ch.name}", "chain name, no sequence"
            record["chains_without_a_sequence"].append(ch.name)
        groups[ch.name] = key
        record["chains"][ch.name] = {
            "group_from": how, "entities": ents,
            "declared_sequence_length": len(declared),
            "modelled_sequence_length": len(modelled)}
    # The chains of each group, for the two cross-checks that follow.
    by_group: dict = {}
    for ch in st[0]:
        by_group.setdefault(groups[ch.name], []).append(ch.name)
    # Chains that share a sequence are expected to share an entity
    # assignment, and a difference is recorded. Their modelled lengths may
    # differ through disorder, which is recorded with that reading and is
    # not a conflict.
    for key, names in sorted(by_group.items()):
        ents = {tuple(record["chains"][n]["entities"]) for n in names}
        if len(ents) > 1:
            record["disagreements"].append(
                {"group": key, "chains": sorted(names),
                 "entity_assignments": sorted(str(e) for e in ents),
                 "what_it_means": (
                     "these chains carry the same declared sequence and "
                     "different entity labels. The sequence decides, and "
                     "the disagreement is named because a label the file "
                     "supplies is not a measurement")})
        lens = {record["chains"][n]["modelled_sequence_length"]
                for n in names}
        if len(lens) > 1:
            record["disagreements"].append(
                {"group": key, "chains": sorted(names),
                 "modelled_sequence_lengths": sorted(lens),
                 "what_it_means": (
                     "one declared sequence, different modelled extents, "
                     "which is ordinary disorder and is why the DECLARED "
                     "sequence is what groups them")})
    record["n_groups"] = len(by_group)
    record["groups"] = {k[:40]: sorted(v)
                        for k, v in sorted(by_group.items())}
    groups["_record"] = record
    return groups


def group_copies(copies: list, ndim: int) -> list:
    """Copies grouped into conformations by their torsions.

    The contract is a bounded diameter: every member of a group agrees
    with every other member within `SAME_CONFORMER_DEG` in every torsion.
    A copy joins a group only when it agrees with all of its members, and
    a postcondition asserts the resulting spread. A group therefore cannot
    widen through a chain of intermediate copies: torsions 0, 20 and 40
    give two groups, never one group spanning 40 degrees. A copy with an
    unmeasured torsion joins no group.

    The copies are visited in a canonical order, by chain and then altloc,
    so the grouping does not depend on the order the chains appear in the
    file, which is not a property of the crystal.

    A bimodal position reports two tight groups rather than one wide
    spread, because the spread of a bimodal set describes neither mode.
    """
    groups: list = []
    # Canonical order. `copies` arrives in the order the chains appear in
    # the coordinate file, and the grouping must not depend on it.
    for c in sorted(copies, key=lambda x: (str(x.get("chain", "")),
                                           str(x.get("altloc", "") or ""))):
        cs = c["chis"][:ndim]
        if any(x is None for x in cs):
            continue
        for g in groups:
            if all(all(_circ_delta(cs[i], m["chis"][i]) <= SAME_CONFORMER_DEG
                       for i in range(ndim)) for m in g):
                g.append(c)
                break
        else:
            groups.append([c])
    out = []
    for g in groups:
        sig = [m["sigma"] for m in g if m["sigma"] is not None]
        out.append({
            "chains": sorted(m["chain"] for m in g),
            "n": len(g),
            "outliers": sum(1 for m in g if m["outlier"]),
            "all_accepted": all(not m["outlier"] for m in g),
            "within_spread_deg": [
                round(_circ_spread([m["chis"][i] for m in g]),
                      SPREAD_DECIMALS)
                for i in range(ndim)],
            "best_sigma": max(sig) if sig else None,
            # The target is the torsions of one real member: the copy
            # closest to the group's circular mean, summed over the
            # torsions. One loosely modelled member then does not set the
            # target for the rest, and no average is taken across the
            # 0/360 wrap. The chain and altloc the target came from are
            # carried with it, so the copy the correction rests on can be
            # inspected.
            "target_chis": _representative(g, ndim)[0],
            "target_from_chain": _representative(g, ndim)[1],
            "target_from_altloc": _representative(g, ndim)[2],
            "score_pct": sorted(m["score_pct"] for m in g),
        })
    # Postcondition, for every group: the members agree pairwise within
    # SAME_CONFORMER_DEG in every torsion, which is the statement the
    # grouping makes of a group. Pairwise agreement within a tolerance well
    # under a third of a turn bounds the enclosing arc by the same
    # tolerance, so this follows from the join condition and is asserted
    # as well.
    for g, members in zip(out, groups):
        # The diameter is measured from the members rather than read from
        # `within_spread_deg`, so the assertion is independent of
        # `_circ_spread` and an understated spread cannot satisfy it.
        worst = max((_circ_delta(a["chis"][i], b["chis"][i])
                     for a in members for b in members
                     for i in range(ndim)), default=0.0)
        assert worst <= SAME_CONFORMER_DEG + 1e-6, (
            f"a conformation group spans {worst} degrees, past the "
            f"{SAME_CONFORMER_DEG} this grouping claims of every group. "
            f"The join condition and this assertion disagree, which is a "
            f"bug in depverdict rather than a property of the model.")
        # The reported spread is then checked against that measurement,
        # because the spread is the figure the record carries. The
        # comparison is made at the precision the spread is reported at:
        # `within_spread_deg` is rounded to one decimal, so a measured
        # 5.302 against a reported 5.3 is agreement. A spread understated
        # by more than the last digit still fails.
        reported = max(g["within_spread_deg"] or [0.0])
        assert reported >= round(worst, SPREAD_DECIMALS) - 1e-9, (
            f"the reported spread {g['within_spread_deg']} understates the "
            f"measured pairwise diameter {worst:.3f} degrees, which rounds "
            f"to {round(worst, SPREAD_DECIMALS)} at the precision the "
            f"spread is reported at. The figure reported is not the claim "
            f"checked. A bug in depverdict.")
    out.sort(key=lambda g: (-g["n"], -(g["best_sigma"] or -99)))
    return out


def _representative(group: list, ndim: int) -> list:
    """The member whose torsions are closest to the group's circular mean.

    Returns the torsions, chain and altloc of a real member rather than a
    computed average. Averaging torsions that straddle the 0/360 wrap
    produces a conformation no copy holds, and an average across a group
    can fall between two rotamers, which the evaluator rejects.
    """
    import math
    means = []
    for i in range(ndim):
        xs = [math.radians(m["chis"][i]) for m in group]
        means.append(math.degrees(math.atan2(
            sum(math.sin(x) for x in xs) / len(xs),
            sum(math.cos(x) for x in xs) / len(xs))) % 360.0)
    best, best_d = None, None
    for m in group:
        d = sum(_circ_delta(m["chis"][i], means[i]) for i in range(ndim))
        if best_d is None or d < best_d:
            best, best_d = m, d
    return ([round(x, 2) for x in best["chis"][:ndim]], best["chain"],
            best.get("altloc", ""))


def decide_copy(flagged: dict, consensus: dict, weak: float) -> dict:
    """Whether one flagged copy is corrected toward the consensus.

    Conditions 2 and 3 of the decision rule, as a function of two density
    values, so that they can be exercised without a coordinate file, a map
    or the evaluator.

    `flagged` is one copy, carrying `sigma` and `score_pct`. `consensus` is
    the accepted majority conformation, carrying `best_sigma`, `n`,
    `target_chis` and `target_from_chain`. `weak` is the sigma at or above
    which this package treats a side chain as placed by the map.

    Returns `case`, `why`, and `target_chis`, which is None unless the case
    is `proposed`. The conditions are tested in this order and the first
    that holds decides the case:

      density_not_read                     either value is missing, so
                                           nothing is compared
      flagged_copy_at_least_as_well_
        supported                          moving it would not follow the
                                           density
      flagged_copy_is_supported            it is well-ordered model and is
                                           not moved to improve a
                                           percentile
      proposed                             none of the above
    """
    c, cons = flagged, consensus
    if cons.get("best_sigma") is None or c.get("sigma") is None:
        return {"case": "density_not_read", "target_chis": None,
                "why": ("a side-chain density value is missing for the "
                        "flagged copy or for the consensus, so nothing is "
                        "compared")}
    if cons["best_sigma"] <= c["sigma"]:
        return {"case": "flagged_copy_at_least_as_well_supported",
                "target_chis": None,
                "why": (f"the flagged copy reaches {c['sigma']} sigma and "
                        f"the accepted consensus {cons['best_sigma']}, so "
                        f"moving it would not follow the density. This is "
                        f"the systematic case and it is left alone")}
    if c["sigma"] >= weak:
        return {"case": "flagged_copy_is_supported", "target_chis": None,
                "why": (f"the flagged copy reaches {c['sigma']} sigma, at "
                        f"or above the {weak} sigma this package treats as "
                        f"placed by the map, so it is well-ordered model "
                        f"and is not moved to improve a percentile")}
    return {"case": "proposed", "target_chis": cons["target_chis"],
            "why": (f"rotamer outlier at {c.get('score_pct')}% with the "
                    f"side chain reaching only {c['sigma']} sigma, while "
                    f"{cons.get('n')} of {cons.get('scored')} copies agree "
                    f"within {SAME_CONFORMER_DEG} degrees per torsion on a "
                    f"conformation the evaluator accepts, reaching "
                    f"{cons['best_sigma']} sigma. Target taken from chain "
                    f"{cons.get('target_from_chain')} of that consensus, "
                    f"as a real member rather than an average across it")}


def propose(model: str, maps: str, *, flags=None,
            weak: float = D.WEAK) -> dict:
    """Rotamer operations, and the reason for every position not proposed.

    `flags` restricts the positions considered to those a validation report
    raised, as (chain, seqid, comp) tuples, optionally with an insertion
    code and then an altloc before the component. Omitted, every position
    the evaluator calls an outlier is considered, which is a superset and
    is reported as such.

    Every flagged position appears in the result with a case and a reason,
    so the accounting shows what was left alone and why. The number of
    entries is reported beside the number of flags considered, with whether
    the two agree, so that a caller can require the case counts to describe
    every flag rather than a subset.
    """
    ev = evaluate(model)
    rows = ev["rows"]
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    dmaps = D.Maps(str(maps))
    # The map is checked to be of this crystal before anything is sampled.
    # A map of another crystal returns a value at every atom and no error,
    # so the guard raises on a mismatch, and the pairing it accepted is
    # recorded in the proposal.
    pairing = dmaps.assert_matches_model(st)

    considered = {k for k, v in rows.items() if v["outlier"]}
    if flags is not None:
        # A flag may be given with or without an insertion code. Written
        # without one it means the residue that has none, which is what an
        # empty code field says.
        want = set()
        for item in flags:
            c, n, m = item[0], item[1], item[-1]
            ic = item[2] if len(item) > 3 else ""
            al = item[3] if len(item) > 4 else ""
            want.add((str(c).strip(), int(n), str(ic).strip(),
                      str(al).strip().upper(), str(m).strip().upper()))
        skipped_not_flagged = sorted(considered - want)
        flagged_not_outlier = sorted(want - considered)
        considered &= want
    else:
        skipped_not_flagged, flagged_not_outlier = [], []

    # (correspondence group, number, insertion code, component) for every
    # flagged key. A position is examined when any of its copies is
    # flagged; the copies themselves come from every row the evaluator
    # scored. The group is part of the position, so two chains of different
    # entities sharing a residue number are two positions.
    corr = chain_correspondence(st)
    corr_record = corr.pop("_record")
    flagged_positions = {(corr.get(k[0], f"chain:{k[0]}"), k[1], k[2], k[4])
                         for k in considered}
    # Flagged positions whose number, insertion code and component occur in
    # more than one correspondence group, reported so that the effect of
    # keying on the group is visible for this input.
    _by_number: dict = {}
    for _k in considered:
        _by_number.setdefault((_k[1], _k[2], _k[4]), set()).add(
            corr.get(_k[0], f"chain:{_k[0]}"))
    corr_record["flagged_positions_spanning_more_than_one_group"] = sorted(
        f"{n}{i}/{c}" for (n, i, c), g in _by_number.items() if len(g) > 1)

    positions: dict = {}
    matched: set = set()
    unmatched_reason: dict = {}
    for ch in st[0]:
        for res in ch:
            comp = res.name.strip().upper()
            icode = (res.seqid.icode or "").strip()
            # A position is a correspondence group, a number, an insertion
            # code and a component. Grouping NCS copies by number alone
            # would put residue 52 and residue 52A of the same chain into
            # one consensus. The alternate conformation is not part of the
            # position: two conformers of one residue are two copies at one
            # position, each with its own verdict from the evaluator.
            key = (corr.get(ch.name, f"chain:{ch.name}"),
                   res.seqid.num, icode, comp)
            # Every row the evaluator scored for this residue, taken from
            # `rows` rather than from `considered`. `considered` holds only
            # the flagged keys, and a consensus is a statement about all
            # the copies: among the flagged ones alone no accepted
            # conformation is present and no majority can exist. Taking
            # every row also keeps a flag raised on conformer B when the
            # model's first conformer is blank.
            here = [k for k in rows
                    if k[0] == ch.name and k[1] == res.seqid.num
                    and k[2] == icode and k[4] == comp]
            if not here:
                continue
            # The test is on the position rather than the chain, so that
            # the unflagged copies of a flagged position are collected and
            # can form the majority.
            if key not in flagged_positions:
                continue
            for k in here:
                row = rows.get(k)
                if row is None:
                    continue
                altloc = k[3]
                cs = rotamer_lib.chis(res, altloc)
                if cs is None or cs[0] is None:
                    if k not in considered:
                        continue
                    unmatched_reason[k] = (
                        f"the evaluator scored this residue under "
                        f"altloc {altloc!r} and no torsion could be "
                        f"measured for that conformation in the model, so "
                        f"it is not compared with its copies")
                    continue
                if k in considered:
                    matched.add(k)
                positions.setdefault(key, []).append({
                    "chain": ch.name, "altloc": altloc, "chis": cs,
                    "score_pct": row["score_pct"],
                    "outlier": row["outlier"],
                    "sigma": _min_sidechain_sigma(res, dmaps, altloc),
                })

    # A flag that matched no modelled residue, or whose torsions could not
    # be measured, still receives an entry with a case and a reason, so
    # that the accounting covers every flag considered.
    fellthrough = sorted(considered - matched)

    ops, accounting = [], []
    # The correspondence group is the first element of the key and is kept
    # with the entry, so that the accounting shows which copies voted
    # together.
    for (group, seqid, icode, comp), copies in sorted(positions.items()):
        try:
            ndim = rotamer_lib.table(comp).ndim
        except rotamer_lib.RotamerTableMissing:
            ndim = len([c for c in copies[0]["chis"] if c is not None])
        groups = group_copies(copies, ndim)
        scored = len(copies)
        flagged = [c for c in copies if c["outlier"]]
        entry = {"seqid": seqid, "icode": icode, "comp": comp,
                 "correspondence_group": group,
                 "copies_scored": scored,
                 "flagged_chains": sorted(
                     c["chain"] + (f"/{c['altloc']}" if c.get("altloc")
                                   else "") for c in flagged),
                 "conformations": groups}

        majority = [g for g in groups
                    if g["all_accepted"]
                    and g["n"] * 2 > scored
                    and g["n"] >= MIN_CONSENSUS_COPIES]
        if not majority:
            acc = [g for g in groups if g["all_accepted"]]
            biggest = max((g["n"] for g in acc), default=0)
            why = (f"no conformation the evaluator accepts is held by a "
                   f"strict majority of the {scored} scored copies; the "
                   f"largest accepted one has {biggest}. There is no "
                   f"consensus to move toward and nothing is proposed")
            # One entry per flagged chain-residue rather than one per
            # position, because a validation report counts chain-residues
            # and the accounting is reconciled against that count.
            for c in flagged:
                accounting.append({**entry, "chain": c["chain"],
                                   "altloc": c.get("altloc", ""),
                                   "case": "no_accepted_majority",
                                   "proposed": [], "why": why})
            continue
        cons = majority[0]

        for c in flagged:
            sub = dict(entry)
            # The decision is `decide_copy`, a function of the two density
            # values, which `tests/test_decision_conditions.py` exercises
            # without a coordinate file, a map or the evaluator.
            d = decide_copy(c, {**cons, "scored": scored}, weak)
            if d["case"] != "proposed":
                accounting.append({**sub, "chain": c["chain"],
                                   "altloc": c.get("altloc", ""),
                                   "case": d["case"], "proposed": [],
                                   "why": d["why"]})
                continue
            op = {"op": "rotamer", "chain": c["chain"], "seqid": seqid,
                  "icode": icode, "altloc": c.get("altloc", ""),
                  "chis": d["target_chis"],
                  "because": d["why"]}
            ops.append(op)
            accounting.append({**sub, "chain": c["chain"],
                               "altloc": c.get("altloc", ""),
                               "case": "proposed", "proposed": [op],
                               "why": op["because"]})

    for k in fellthrough:
        accounting.append({
            "chain": k[0], "seqid": k[1], "icode": k[2], "altloc": k[3],
            "comp": k[4], "copies_scored": 0, "flagged_chains": [k[0]],
            "conformations": [], "case": "no_modelled_residue",
            "proposed": [],
            "why": unmatched_reason.get(k, (
                f"the evaluator reported this flag and no residue in the "
                f"model matches chain {k[0]}, number {k[1]}"
                f"{k[2]}, altloc {k[3]!r}, component {k[4]}. Nothing was "
                f"decided about it and nothing is proposed"))})

    return {
        "model": str(model), "maps": str(maps),
        "map_model_pairing": pairing,
        "evaluator": "molprobity.rotalyze", "ccp4_entry": ev["ccp4_entry"],
        "weak_sigma": weak,
        "same_conformer_deg": SAME_CONFORMER_DEG,
        "chains_in_model": len(st[0]),
        "outlier_chain_residues": len([k for k, v in rows.items()
                                       if v["outlier"]]),
        "considered_chain_residues": len(considered),
        "report_flags_the_evaluator_does_not_call_outliers":
            [list(x) for x in flagged_not_outlier],
        "evaluator_outliers_the_report_did_not_flag":
            [list(x) for x in skipped_not_flagged],
        "operations": ops,
        "accounting": accounting,
        # The chain correspondence the consensus rests on: which chains
        # voted together, and which flagged positions span more than one
        # group.
        "chain_correspondence": corr_record,
        "cases": {c: sum(1 for a in accounting if a["case"] == c)
                  for c in sorted({a["case"] for a in accounting})},
        # The denominator. Every flagged chain-residue considered is
        # expected to appear exactly once in the accounting, and these two
        # fields let a caller require it. The case counts above are totals
        # over the accounting, so they describe every flag only when the
        # two agree.
        "accounting_entries": len(accounting),
        "accounting_covers_every_considered_flag":
            len(accounting) == len(considered),
        # Accounting entries whose chain-residue is not among the flags
        # considered. With `flags` supplied, an evaluator outlier in
        # another copy at the same position is decided along with the
        # flagged one and is listed here, which accounts for a difference
        # between the two counts above.
        "accounting_entries_outside_the_target_set": sorted(
            {(a["chain"], a["seqid"], a.get("icode", ""),
              a.get("altloc", ""), a["comp"]) for a in accounting}
            - considered),
        "what_this_does_not_establish": (
            "that a proposed target is the correct conformation. The target "
            "is the conformation most copies of this molecule take and that "
            "the map supports better than the flagged one; whether the "
            "evaluator accepts the result is measured on the written model "
            "and is not decided here. The minimum side-chain 2mFo-DFc value "
            "is one number per copy, is not a real-space correlation, and "
            "does not separate a poorly ordered side chain from a misplaced "
            "one."),
    }
