# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Repair a file that states TLS groups and carries no anisotropic parameters.

The flag. `format.tls_needs_anisou` fires at BLOCKER when a coordinate file
states TLS groups and carries no anisotropic displacement parameters. wwPDB
Policies and Processing Procedures, Section A, March 2025, version 5.5,
local copy `refs/wwpdb/wwPDB-A-2025Mar-V5.5.txt`:

    For structures determined by X-ray crystallography, all atoms must have
    full B factors. If TLS was used during refinement, the residual B
    factors must be converted to full B factors. All atoms described by TLS
    records must have associated ANISOU records.

Two repairs, which are not interchangeable.

  * `remove_tls_records`. The deposited parameters are already total, so
    the records are redundant metadata and are removed. No atom is then
    described by a TLS record, so the ANISOU clause has no subject, and the
    B factors the file already carries are the full ones the first clause
    asks for.
  * `expand_tls_into_adp`. The deposited parameters are residual, so the
    TLS contribution is missing from them. It is written in, with ANISOU
    computed from the tensors. Removing the records from such a file would
    deposit an understated displacement and leave residual B factors,
    which the first clause of the policy refuses.

Each repair is a declaration about what the B factors hold, and it needs
evidence. Two sources supply it, and they are different kinds of claim.
The file's own refinement record is a statement by the program that wrote
it, read from `_ccp4_refine_tls.details` and
`_refine.pdbx_TLS_residual_ADP_flag`. `depverdict.diagnose.tls` is an
inference from the deposited numbers and the data. Where the file states
the answer it outranks the inference, and where it states nothing its
silence establishes nothing.

The rules for removal, each of which raises `TLSRepairRefused` and writes
nothing:

  * **a file stating that its values are residual is refused outright**,
    and no opt-in and no witness lifts it. Removing the records there
    drops a contribution the file says its B factors do not carry.
  * **a statement neither source recognises is refused**, not read as
    silence. The recognised values are a snapshot of two dated sources,
    so a string outside it is a statement that has not been read.
  * **a residual reading from any witness is a refusal**, whatever the
    verdict, for the same reason.
  * **otherwise, something must settle that the values are totals**: the
    file's own statement, or a diagnosis whose verdict is the one for
    totals, which its two witnesses reach by agreeing. Failing both,
    `accept_undecided=True` from the caller takes the decision
    explicitly, and the record states that the diagnosis did not settle
    it, which witness declined, and that the caller accepted it.
  * a file stating no TLS category: nothing is written, and the refusal
    says the file carries nothing to remove. That is a fact about the file.
    It is not a pass and not a verdict on its displacement parameters.
  * a file already carrying anisotropic parameters: the flag does not fire
    on it, so this operation declines rather than editing a file whose
    deposition condition is met.
  * a PDB-format model: TLS in PDB format is REMARK 3 text rather than a
    category, and this operation edits mmCIF categories.

`expand_tls_into_adp` states its own rules in its docstring.

One TLS group. With one group the data witness is uninformative by
construction: a single group spanning the model contributes close to a
uniform B offset, which the overall anisotropic scale factor absorbs, so R
is unchanged whatever the parameters mean. A one-group file therefore
returns UNDECIDED from that witness however good the data are. UNDECIDED
there is not a finding of balance, and `accept_undecided=True` on such a
file is a decision taken on the B-factor distribution alone.

How the removal is written. The lines the two categories occupy are
deleted, and the document is not re-serialised. Reading an mmCIF document
and writing it back out re-spaces every aligned loop, reflows a long text
field and drops every comment line, so a note recording where an
annotation came from does not survive the round trip. On one prepared
deposition file of 4251 lines, a round trip removing the same two
categories kept 0 of the file's 4 comment lines and wrote 55 lines that
are not lines of the input, re-serialising 8 further categories whose
parsed values were unchanged. The excision kept all 4 and wrote none, and
every other byte of the file is the byte that was there. The comparison is
of one file, and the property it shows is a property of the parser rather
than of the file.

What is asserted about a removal. No coordinate, occupancy, B factor,
anisotropic parameter, atom name, element, altloc, numbering, chain,
entity or atom count changes; the cell and space group are unchanged; the
anisotropic row count is unchanged; no mmCIF category besides the two TLS
categories is lost, gained or altered; every written line is a line of the
input, in the input's order, and as many lines went as the scan located.
The comparison runs over three independent representations, the file as
text, the file as a set of parsed categories and the file as a structure,
so that a fault in one is visible in another. A failed assertion removes
the staged file and raises.

Scope. Whether the parameters are in fact totals rests on the file's
statement or on the diagnosis, whose own limits are in its record. No
other part of the deposition is examined. A statement carried only in a
format this module does not read is not consulted: a `REMARK 3 U VALUES`
line in a PDB-format sibling of the model is not read, so a converted
mmCIF that lost it carries no statement here.
"""
from __future__ import annotations

import json
import math
import pathlib
from collections import Counter

import gemmi

from ..diagnose import tls as diagnose_tls
from ..diagnose.tls import RESIDUAL, TLS_CATEGORIES, TOTAL, UNDECIDED
from ..safety import (ReadOnlyGuard, UnsafeDestination, WouldModifyInput,
                      safe_destination)

#: The verdict strings `depverdict.diagnose.tls` returns for totals and for
#: residual values. They are imported rather than repeated as literals, so
#: the diagnosis and this repair agree about what settles the question.
DROP_VERDICT = diagnose_tls.VERDICT_DROP
TLSANL_VERDICT = diagnose_tls.VERDICT_EXPAND

#: What the refinement program itself stated: a declaration, by the
#: program that wrote the file, about what `_atom_site.B_iso_or_equiv`
#: holds. It answers the question more directly than a witness of the
#: diagnosis can.
#:
#: `_ccp4_refine_tls.details` is written by REFMAC5. The three values it
#: emits are literals of the REFMAC5 binary of a CCP4 9 installation,
#: which carries them together with the PDB-format forms
#: `REMARK   3  U VALUES      : RESIDUAL ONLY`, `WITH TLS ADDED` and
#: `REFINED INDIVIDUALLY`. `_refine.pdbx_TLS_residual_ADP_flag` is the
#: PDBx item for the same question, described in `mmcif_pdbx.dic` v5.362
#: as "A flag for TLS refinements identifying the type of atomic
#: displacement parameters stored in _atom_site.B_iso_or_equiv" and
#: enumerated there as "LIKELY RESIDUAL" and "UNVERIFIED".
#:
#: The list is a snapshot of two dated sources, so a string neither of
#: them carries is reported as UNRECOGNISED and refuses the repair rather
#: than being read as silence: an unread statement may be one that says
#: the values are residual.
PROGRAM_RECORD_TAGS = ("_ccp4_refine_tls.details",
                       "_refine.pdbx_TLS_residual_ADP_flag")
UNRECOGNISED = "unrecognised"
PROGRAM_RECORD_READINGS = {
    "u values: residual only": RESIDUAL,
    "likely residual": RESIDUAL,
    "u values: with tls added": TOTAL,
    # Recognised, and it settles nothing, which differs from both absent
    # and unrecognised. "refined individually" describes a refinement of
    # individual parameters and does not state whether what is stored
    # carries the TLS contribution, so on a file that also states TLS
    # groups the question stays open.
    "u values: refined individually": UNDECIDED,
    "unverified": UNDECIDED,
}

#: The policy sentence this operation rests on, as it appears in the local
#: copy. Quoted so that a control can assert the copy still carries it.
POLICY_SOURCE = "refs/wwpdb/wwPDB-A-2025Mar-V5.5.txt"
POLICY_SENTENCE = (
    "All atoms described by TLS records must have associated ANISOU records.")


class TLSRepairRefused(RuntimeError):
    """No repair is applied and nothing is written.

    Carries `record`, the machine-readable reason, so a caller chaining an
    action to this can branch on it without parsing a sentence. The
    refusal is raised rather than returned, so that a caller cannot
    continue past it on a zero status.
    """

    def __init__(self, record: dict):
        self.record = record
        super().__init__(record.get("why", "the repair was refused"))


def _tls_spans(text: str) -> tuple:
    """The line indices the TLS categories occupy, and what was found.

    The categories are located in the text so that their lines can be
    deleted, rather than the document being rewritten by a parser. Reading
    an mmCIF document and writing it back out re-spaces every aligned loop,
    reflows a long text field across lines and drops every comment line,
    so a depositor's note recording where an annotation came from would
    not survive. Deleting the lines the categories occupy leaves every
    other byte of the file as it was.

    Returns (indices to drop, {category: {"lines": n, "form": [...]}}).
    Row counts are not taken from here: a data row carrying a semicolon
    text field spans several lines, so lines do not count rows, and the
    parser reports them.

    On a file carrying neither category: an empty index list.
    `remove_tls_records` calls this only after the parser has reported TLS
    rows, so there an empty list is refused as a disagreement between the
    parser and the text scan.
    """
    lines = text.splitlines(keepends=True)
    drop: list = []
    found: dict = {}

    def note(cat: str, form: str, n: int) -> None:
        rec = found.setdefault(cat, {"lines": 0, "form": []})
        rec["lines"] += n
        rec["form"].append(form)

    def consume_text_field(k: int) -> int:
        """Past a semicolon-delimited value beginning at line k."""
        k += 1
        while k < len(lines) and not lines[k].startswith(";"):
            k += 1
        return k + 1

    i, in_text = 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            in_text = not in_text
            i += 1
            continue
        if in_text:
            i += 1
            continue
        s = line.strip()
        if s == "loop_":
            j = i + 1
            tags = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip())
                j += 1
            cats = {t.split(".", 1)[0] + "." for t in tags if "." in t}
            if len(cats) == 1 and next(iter(cats)) in TLS_CATEGORIES:
                cat = next(iter(cats))
                k = j
                while k < len(lines):
                    t = lines[k]
                    ts = t.strip()
                    if t.startswith(";"):
                        k = consume_text_field(k)
                        continue
                    if (not ts) or ts.startswith("#") or ts.startswith("_") \
                            or ts in ("loop_", "stop_") \
                            or ts.startswith("data_") \
                            or ts.startswith("save_"):
                        break
                    k += 1
                drop.extend(range(i, k))
                note(cat, "loop", k - i)
                i = k
                continue
            i = j
            continue
        if s.startswith("_") and "." in s:
            cat = s.split(".", 1)[0] + "."
            if cat in TLS_CATEGORIES:
                j = i + 1
                if j < len(lines) and lines[j].startswith(";"):
                    j = consume_text_field(j)
                drop.extend(range(i, j))
                note(cat, "item", j - i)
                i = j
                continue
        i += 1
    return drop, found


def _is_subsequence(kept: list, original: list) -> int:
    """How many of `kept` appear in `original`, in order, as whole lines.

    This is the check that no line was altered or added. It is computed
    from the two texts alone, without reference to the lines the scan
    listed for removal. A return value below `len(kept)` means a surviving
    line is not a line of the input.
    """
    it = iter(original)
    matched = 0
    for line in kept:
        for candidate in it:
            if candidate == line:
                matched += 1
                break
        else:
            break
    return matched


def _coordinate_block(doc):
    """The block carrying atoms, found rather than assumed to be the first."""
    carrying = [i for i, b in enumerate(doc)
                if len(b.find_mmcif_category("_atom_site."))]
    if len(carrying) != 1:
        raise ValueError(
            f"{len(carrying)} block(s) carry atom_site rows, so the "
            f"coordinate block is not unambiguous")
    return doc[carrying[0]]


def _atom_site_rows(path: pathlib.Path) -> tuple:
    """The `_atom_site` loop as text: its tags, and one tuple per row.

    This is the file as a reader of the text sees it. A value
    re-serialised at a different precision, or a row reordered, changes
    it while leaving every parsed number equal at the precision a
    comparison would use.
    """
    block = _coordinate_block(gemmi.cif.read(str(path)))
    cat = block.get_mmcif_category("_atom_site.")
    if not cat:
        return (), ()
    tags = tuple(cat.keys())
    n = len(cat[tags[0]])
    rows = tuple(tuple(str(cat[t][i]) for t in tags) for i in range(n))
    return tags, rows


def _fingerprint(path: pathlib.Path) -> list:
    """Per-atom identity and parameters, as a parser reads them.

    Positions are kept at full precision, so the comparison spends none
    of its tolerance on rounding.
    """
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = []
    for model in st:
        for ch in model:
            for res in ch:
                for a in res:
                    out.append((model.num, ch.name, res.seqid.num,
                                res.seqid.icode, res.name, res.subchain,
                                a.name, a.element.name, a.altloc,
                                a.pos.x, a.pos.y, a.pos.z,
                                a.occ, a.b_iso, a.charge,
                                a.aniso.u11, a.aniso.u22, a.aniso.u33,
                                a.aniso.u12, a.aniso.u13, a.aniso.u23))
    return out


def _cell_and_symmetry(path: pathlib.Path) -> tuple:
    st = gemmi.read_structure(str(path))
    c = st.cell
    return (round(c.a, 6), round(c.b, 6), round(c.c, 6),
            round(c.alpha, 6), round(c.beta, 6), round(c.gamma, 6),
            st.spacegroup_hm)


def _anisotropic_rows(path: pathlib.Path) -> int:
    """Rows in `_atom_site_anisotrop`, which a removal leaves unchanged."""
    block = _coordinate_block(gemmi.cif.read(str(path)))
    cat = block.get_mmcif_category("_atom_site_anisotrop.")
    if not cat:
        return 0
    return len(next(iter(cat.values())))


def _tls_rows(block) -> dict:
    """Row count per TLS category present in this block."""
    out = {}
    for cat in TLS_CATEGORIES:
        n = len(block.find_mmcif_category(cat))
        if n:
            out[cat] = n
    return out


def program_record(model: str) -> dict:
    """What the file itself says its displacement parameters hold.

    Reads the refinement program's statement and the archive's flag for the
    same question. Returns `says`, one of `total`, `residual`, `undecided`
    or `unrecognised`, with every tag consulted and the raw value of each,
    so a caller can see which tag spoke and what it said.

    On a file carrying neither tag: `says` is `undecided` and `stated` is
    empty. That is the absence of a statement, not a statement that the
    parameters are totals.

    Both tags are read as single values. A file expressing `_refine` as a
    loop, which a multi-step refinement may do, carries no single value for
    the flag, so it reads here as an absence rather than as a statement.
    A PDB-format `REMARK 3 U VALUES` line is not parsed and reads as an
    absence as well.

    A residual reading from either tag takes precedence over a total
    reading from the other, because the two cannot both be true and only
    one of the two errors loses a displacement contribution. An
    unrecognised value from either tag takes precedence over a total
    reading for the same reason.
    """
    block = _coordinate_block(gemmi.cif.read(str(model)))
    stated, readings = {}, []
    for tag in PROGRAM_RECORD_TAGS:
        raw = block.find_value(tag)
        if raw is None:
            continue
        value = gemmi.cif.as_string(raw).strip()
        if not value or value in ("?", "."):
            continue
        stated[tag] = value
        readings.append((tag, PROGRAM_RECORD_READINGS.get(
            " ".join(value.lower().split()), UNRECOGNISED)))
    says = UNDECIDED
    if any(r == RESIDUAL for _, r in readings):
        says = RESIDUAL
    elif any(r == UNRECOGNISED for _, r in readings):
        says = UNRECOGNISED
    elif any(r == TOTAL for _, r in readings):
        says = TOTAL
    return {"says": says, "stated": stated,
            "readings": {t: r for t, r in readings},
            "tags_consulted": list(PROGRAM_RECORD_TAGS),
            "what_this_is": (
                "the statement written by the program that refined this "
                "file, and the archive's flag for the same question. It is "
                "a declaration rather than an inference from the deposited "
                "numbers, so where it is present it outranks the "
                "distribution of the B factors. Its absence is an absence "
                "of a statement.")}


def _data_witness_reading(n_groups: int, data_witness: dict) -> str:
    """What the data witness established, which depends on the group count.

    Three readings are reachable. With fewer than two groups the witness
    is uninformative, and with two or more it either ran or did not.
    """
    if n_groups < 2:
        return (f"the data witness is UNINFORMATIVE on this file by "
                f"construction: {n_groups} TLS group contributes close to a "
                f"uniform B offset, which the overall anisotropic scale "
                f"factor absorbs, so its silence is not evidence of "
                f"balance. Any decision here rests on the B-factor "
                f"distribution alone.")
    if data_witness.get("available"):
        return (f"the data witness ran over {n_groups} groups and read "
                f"{data_witness.get('says')!r}, R moving by "
                f"{data_witness.get('delta_r')} against a margin of "
                f"{data_witness.get('margin')}.")
    return (f"the data witness did not run over {n_groups} groups: "
            f"{data_witness.get('why') or 'no reason was recorded'}")


def remove_tls_records(model: str, out_dir: str, *, sf: str = "",
                       diagnosis: dict | None = None,
                       accept_undecided: bool = False,
                       out_name: str = "",
                       guard: ReadOnlyGuard | None = None) -> dict:
    """Write a copy of `model` with the TLS records removed, and nothing else.

    Removing the records declares that the deposited B factors are totals,
    so the operation requires the evidence for that declaration and takes
    it from two places. The file's own refinement record,
    `_ccp4_refine_tls.details` and `_refine.pdbx_TLS_residual_ADP_flag`, is
    read first: a statement that the values are residual refuses the
    operation outright, a statement that matches no recognised value
    refuses it as unread, and a statement that they carry the TLS
    contribution settles it. `diagnosis` is a
    `depverdict.diagnose.tls.diagnose` result, computed here from `model` and
    `sf` where it is not supplied. With no `sf` the data witness declines
    and, unless the file states the answer, the verdict is UNDECIDED. A
    residual reading from any witness refuses the operation as well. Where
    neither source settles that the values are totals,
    `accept_undecided=True` takes the decision explicitly and the record
    says so. It lifts that refusal and no other.

    The file is written by deleting the lines the two categories occupy,
    not by re-serialising the document, so comment lines, alignment and
    text-field layout survive. The result is asserted to differ from the
    input in those categories alone: the atom count, every coordinate,
    occupancy, B factor, anisotropic parameter, atom name, element,
    altloc, numbering, chain and entity, the cell, the space group, the
    anisotropic row count, the presence and contents of every other mmCIF
    category, and the lines themselves are compared, over three
    representations: the file as text, as parsed categories and as a
    structure.

    Returns the record, which is also written to `out_dir`. Raises
    `TLSRepairRefused`, whose `record` says why, and writes nothing on any
    refusal, a file carrying no TLS category included.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    sfp = guard.register(sf) if sf else None

    def refuse(status: str, why: str, **extra) -> "TLSRepairRefused":
        rec = {"operation": "tls.remove_tls_records", "applied": False,
               "status": status, "model": str(mp), "why": why,
               "wrote": None, "inputs_unchanged": guard.verify_unchanged()}
        rec.update(extra)
        return TLSRepairRefused(rec)

    if not str(mp).lower().endswith((".cif", ".mmcif")):
        raise refuse(
            "NOT_MMCIF",
            f"{mp} is not PDBx/mmCIF. TLS in PDB format is REMARK 3 text "
            f"rather than a category, and this operation removes the "
            f"mmCIF categories {', '.join(TLS_CATEGORIES)}. Convert the "
            f"model first (gemmi convert in.pdb out.cif), check the "
            f"result, then run this on that.")

    doc = gemmi.cif.read(str(mp))
    block = _coordinate_block(doc)
    present = _tls_rows(block)
    if not present:
        raise refuse(
            "NOTHING_TO_REMOVE",
            f"{mp} states neither {TLS_CATEGORIES[0]} nor "
            f"{TLS_CATEGORIES[1]}, so there is nothing to remove. NOT A "
            f"PASS: no file was written, and this says nothing about "
            f"whether the displacement parameters in it are totals.",
            tls_rows=present)

    aniso_before = _anisotropic_rows(mp)
    if aniso_before:
        raise refuse(
            "ANISOU_PRESENT",
            f"{mp} already carries {aniso_before} anisotropic row(s), so "
            f"`format.tls_needs_anisou` does not fire on it and the "
            f"condition this operation addresses is already met. Removing "
            f"the records here would be an edit with no flag behind it. "
            f"What the records MEAN on such a file is still worth knowing "
            f"and `depverdict.diagnose.tls` reports it.",
            anisotropic_rows=aniso_before)

    # The file's own statement is read before any inference from its
    # numbers. A refinement program that recorded what it wrote has
    # answered the question the witnesses estimate, and a reading of
    # residual here ends the operation: dropping the records would lose a
    # contribution the file says is not in the B factors.
    stated = program_record(str(mp))
    if stated["says"] == RESIDUAL:
        raise refuse(
            "FILE_STATES_RESIDUAL",
            f"this file states that its displacement parameters are "
            f"RESIDUAL: {stated['stated']}. Removing the TLS records would "
            f"lose the contribution they describe and deposit an "
            f"understated displacement, and the file would still carry "
            f"residual B factors, which the policy refuses. The other "
            f"repair is needed, total B factors and ANISOU computed from "
            f"the tensors. accept_undecided does not lift this, and no "
            f"witness overrides it: this is a declaration by the program "
            f"that wrote the file, not an inference from its numbers.",
            program_record=stated)
    if stated["says"] == UNRECOGNISED:
        raise refuse(
            "PROGRAM_RECORD_UNRECOGNISED",
            f"this file carries a statement about its displacement "
            f"parameters that is not one of the values this module can "
            f"read: {stated['stated']}. It is not treated as silence, "
            f"because a statement nobody read is how a file that says it "
            f"holds residual values gets its records dropped. Establish "
            f"what it means, then run the repair the answer calls for.",
            program_record=stated)

    if diagnosis is None:
        diagnosis = diagnose_tls.diagnose(str(mp), str(sfp) if sfp else "")
    verdict = diagnosis.get("verdict", UNDECIDED)
    n_groups = int(diagnosis.get("n_tls_groups") or 0)
    b_witness = (diagnosis.get("b_factor_witness") or {}).get("says")
    data_witness = diagnosis.get("data_witness") or {}
    d_witness = data_witness.get("says")
    witness_readings = {"b_factor_witness": b_witness,
                        "data_witness": d_witness,
                        "data_witness_available": bool(
                            data_witness.get("available"))}

    # A residual reading from either witness ends the operation. The
    # verdict can be UNDECIDED because the witnesses contradict each
    # other, and `accept_undecided` is for a diagnosis that could not
    # decide, not for one that reads against this repair.
    residual = [k for k, v in (("b_factor_witness", b_witness),
                               ("data_witness", d_witness))
                if v == RESIDUAL]
    if verdict == TLSANL_VERDICT or residual:
        raise refuse(
            "DIAGNOSIS_SAYS_RESIDUAL",
            f"the diagnosis reads the deposited B factors as RESIDUAL "
            f"({', '.join(residual) or 'verdict ' + verdict}), so the TLS "
            f"contribution is missing from them and removing the records "
            f"would lose it: the deposited displacement would be "
            f"understated and the file would still carry residual B "
            f"factors, which the policy refuses. The other repair is "
            f"needed, ANISOU computed from the tensors. "
            f"accept_undecided does not lift this.",
            diagnosis_verdict=verdict, witnesses=witness_readings,
            n_tls_groups=n_groups)

    # What settled the question, if anything did. Two routes reach a
    # settled state and they are different claims: the file states that
    # the parameters are totals, or the diagnosis returns the verdict for
    # totals. The record names the route that applied.
    if stated["says"] == TOTAL:
        settled_by = "the file's own statement: " + "; ".join(
            f"{t} = {v!r}" for t, v in stated["stated"].items())
    elif verdict == DROP_VERDICT:
        settled_by = (f"the diagnosis, whose witnesses agreed: "
                      f"{verdict!r} over {n_groups} TLS group(s)")
    else:
        settled_by = ""
    settled = bool(settled_by)
    if not settled and not accept_undecided:
        raise refuse(
            "DIAGNOSIS_UNDECIDED",
            f"nothing settles that the deposited B factors are totals: the "
            f"file states no such thing and the diagnosis returned "
            f"{verdict!r} rather than {DROP_VERDICT!r}. "
            f"{_data_witness_reading(n_groups, data_witness)} Pass "
            f"accept_undecided=True to take the decision explicitly, which "
            f"is recorded as taken on an unsettled diagnosis; or supply "
            f"reflections with sf= so the data witness can speak, where "
            f"the file states more than one group.",
            diagnosis_verdict=verdict, witnesses=witness_readings,
            program_record=stated, n_tls_groups=n_groups)

    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = out_name or (mp.stem + "_tls_removed.cif")
    try:
        dest = safe_destination(out, name, guard)
        # The candidate is written under a staged name and moved to its
        # destination only after the assertions below pass, so a refused
        # file is never present at the destination. The staged name keeps
        # the extension so that it can be read back, and the leading dot
        # keeps it out of a glob.
        staged = safe_destination(out, ".candidate." + name, guard)
    except (UnsafeDestination, WouldModifyInput) as exc:
        raise refuse("UNSAFE_DESTINATION", str(exc)) from exc

    categories_before = set(block.get_mmcif_category_names())
    rows_in_records = dict(present)
    raw = mp.read_text()
    in_lines = raw.splitlines(keepends=True)
    drop, located = _tls_spans(raw)
    if not drop:
        raise refuse(
            "SPANS_NOT_LOCATED",
            f"the parser reports TLS rows in {sorted(rows_in_records)} and "
            f"the text scan located no line to remove, so the two "
            f"disagree about the file. Nothing was written. This is a "
            f"defect in depverdict rather than in the input.",
            tls_rows=rows_in_records)
    dropped = set(drop)
    kept_lines = [ln for i, ln in enumerate(in_lines) if i not in dropped]
    staged.write_text("".join(kept_lines))

    try:
        after_block = _coordinate_block(gemmi.cif.read(str(staged)))
        survived = sorted(c for c in TLS_CATEGORIES
                          if len(after_block.find_mmcif_category(c)))
        categories_after = set(after_block.get_mmcif_category_names())
        lost = sorted(categories_before - categories_after
                      - set(TLS_CATEGORIES))
        gained = sorted(categories_after - categories_before)

        tags_before, rows_before = _atom_site_rows(mp)
        tags_after, rows_after = _atom_site_rows(staged)
        fp_before, fp_after = _fingerprint(mp), _fingerprint(staged)
        aniso_after = _anisotropic_rows(staged)

        # The parsed comparison covers every category, not only the
        # atoms. A scan that deleted a line belonging to another category
        # would not show in a comparison that reads `_atom_site` alone.
        changed_categories = []
        for cat in sorted(categories_before & categories_after):
            if cat in TLS_CATEGORIES:
                continue
            if (block.get_mmcif_category(cat)
                    != after_block.get_mmcif_category(cat)):
                changed_categories.append(cat)

        problems = []
        if survived:
            problems.append(f"{survived} survived the removal")
        if lost:
            problems.append(f"mmCIF categories dropped besides the TLS "
                            f"pair: {lost}")
        if gained:
            problems.append(f"mmCIF categories appeared: {gained}")
        if changed_categories:
            problems.append(f"{len(changed_categories)} category(ies) "
                            f"changed besides the TLS pair: "
                            f"{changed_categories[:5]}")
        if tags_before != tags_after:
            problems.append("the _atom_site tag set or its order changed")
        if len(rows_before) != len(rows_after):
            problems.append(f"_atom_site row count changed: "
                            f"{len(rows_before)} -> {len(rows_after)}")
        elif rows_before != rows_after:
            differing = sum(1 for a, b in zip(rows_before, rows_after)
                            if a != b)
            problems.append(f"{differing} _atom_site row(s) changed as text")
        if len(fp_before) != len(fp_after):
            problems.append(f"atom count changed: {len(fp_before)} -> "
                            f"{len(fp_after)}")
        elif fp_before != fp_after:
            differing = sum(1 for a, b in zip(fp_before, fp_after) if a != b)
            problems.append(f"{differing} atom(s) differ in position, "
                            f"occupancy, B factor, anisotropic parameter, "
                            f"name, element, altloc, numbering, chain or "
                            f"entity")
        if aniso_before != aniso_after:
            problems.append(f"anisotropic row count changed: "
                            f"{aniso_before} -> {aniso_after}")
        cell_before, cell_after = (_cell_and_symmetry(mp),
                                   _cell_and_symmetry(staged))
        if cell_before != cell_after:
            problems.append(f"the cell or space group changed: "
                            f"{cell_before} -> {cell_after}")

        # The text comparison. Every surviving line is a line of the
        # input, in the input's order, and the number of lines removed is
        # the number the scan located. The first of these is computed
        # from the two texts alone, not from the scan's own list of
        # dropped lines.
        out_lines = staged.read_text().splitlines(keepends=True)
        matched = _is_subsequence(out_lines, in_lines)
        if matched != len(out_lines):
            problems.append(f"{len(out_lines) - matched} written line(s) "
                            f"are not lines of the input, so the file was "
                            f"rewritten rather than excised")
        if len(in_lines) - len(out_lines) != len(dropped):
            problems.append(f"{len(in_lines) - len(out_lines)} line(s) "
                            f"went where {len(dropped)} were located")

        if problems:
            raise refuse(
                "OUTPUT_REFUSED",
                "the written file differs from the input in more than the "
                "TLS records, so it was discarded: "
                + "; ".join(problems)
                + ". This is a defect in depverdict rather than in the input.",
                problems=problems)
    except TLSRepairRefused:
        staged.unlink(missing_ok=True)
        raise
    except Exception:
        staged.unlink(missing_ok=True)
        raise

    staged.replace(dest)

    record = {
        "operation": "tls.remove_tls_records",
        "applied": True,
        "status": "APPLIED",
        "model": str(mp),
        "model_sha256": ReadOnlyGuard.digest(mp),
        "reflections": str(sfp) if sfp else None,
        "wrote": str(dest),
        "output_sha256": ReadOnlyGuard.digest(dest),
        "categories_removed": {
            cat: {"rows_the_parser_read": rows_in_records.get(cat),
                  "lines_removed": located[cat]["lines"],
                  "form": located[cat]["form"]}
            for cat in sorted(located)},
        "lines_removed": len(dropped),
        "atoms": len(fp_after),
        "atom_site_rows": len(rows_after),
        "anisotropic_rows": aniso_after,
        "what_this_declares": (
            "that the deposited B factors are TOTAL, so the TLS parameters "
            "were redundant metadata. No atom in the written file is "
            "described by a TLS record, so the policy clause requiring "
            "ANISOU for such atoms has no subject. If the parameters are "
            "in fact RESIDUAL this file is WRONG and the other repair is "
            "needed: ANISOU computed from the tensors."),
        "policy": {"source": POLICY_SOURCE, "sentence": POLICY_SENTENCE},
        "settled_by": settled_by,
        "program_record": stated,
        "diagnosis": {
            "verdict": verdict,
            "settled_it": settled,
            "n_tls_groups": n_groups,
            "witnesses": witness_readings,
            "implied_b_max": (diagnosis.get("implied_contribution") or {}
                              ).get("max_b"),
            "reading": _data_witness_reading(n_groups, data_witness),
        },
        "accepted_undecided": bool(not settled and accept_undecided),
        "other_tls_statements_left_in_place": {
            tag: value for tag, value in stated["stated"].items()},
        "why_they_were_left": (
            "A statement about what the refinement wrote is not a TLS "
            "description, and where it reads `with tls added` it remains "
            "true of the written file. This operation removes the two "
            "PDBx TLS categories and nothing else. A file whose statement "
            "reads residual is refused above rather than written."
            if stated["stated"] else
            "The file carries no such statement, so none was left."),
        "asserted": {
            "atoms_compared": len(fp_after),
            "atom_site_rows_compared_as_text": len(rows_after),
            "lines_compared": len(in_lines),
            "mmcif_categories_compared": len(categories_before),
            "what": [
                "neither TLS category survives in the output",
                "no mmCIF category besides the TLS pair was lost, and none "
                "appeared",
                "the _atom_site tags and their order are unchanged",
                "every _atom_site row is byte-identical as text",
                "every other mmCIF category is identical as the parser "
                "reads it",
                "every written line is a line of the input, in the input's "
                "order, and the number of lines that went is the number "
                "the scan located",
                "every atom's position at full precision, occupancy, B "
                "factor, anisotropic parameters, name, element, altloc, "
                "numbering, chain and entity are unchanged",
                "the anisotropic row count is unchanged",
                "the cell and space group are unchanged",
            ],
            "arms": (
                "The comparison runs over two independent representations, "
                "the file as text and the file as a parser reads it. The "
                "text arm sees a value re-serialised at another precision "
                "or a row reordered; the parsed arm sees what a reader of "
                "the file gets. Neither can hide the other being broken."),
        },
        "what_this_does_not_establish": (
            "That the deposited parameters are totals. That is the "
            "diagnosis's claim and its limits are in its own record. "
            "Nothing here examines any other part of the deposition, and a "
            "file this operation wrote is not thereby depositable."),
        "inputs_unchanged": guard.verify_unchanged(),
    }
    if not settled:
        record["diagnosis"]["undecided_was_accepted_by_the_caller"] = (
            f"The diagnosis returned {verdict!r} and the caller passed "
            f"accept_undecided=True, so this file rests on that decision "
            f"and not on a settled diagnosis. "
            + _data_witness_reading(n_groups, data_witness))
    rec_path = safe_destination(out, pathlib.Path(name).stem + "_record.json",
                                guard)
    rec_path.write_text(json.dumps(record, indent=2) + "\n")
    record["record"] = str(rec_path)
    return record


# --------------------------------------------------------------------
# The second repair. `remove_tls_records` declares that the deposited
# values are totals. `expand_tls_into_adp` declares that they are
# residual and writes the missing contribution in. The two are not
# symmetric: expanding adds a quantity the file already describes and
# can be undone by subtracting it again, whereas removing discards the
# tensors. Where the evidence does not settle the question, the
# recoverable repair is the one to prefer.
# --------------------------------------------------------------------

D2R = math.pi / 180.0
EIGHT_PI2 = 8 * math.pi ** 2


def _u_tls(T, L, S, O, p):
    """The TLS contribution at a position, by the standard expression."""
    import numpy as np
    x, y, z = p - O
    A = np.array([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])
    AS = A @ S
    return T + A @ L @ A.T + AS + AS.T


def _tensors(block) -> list:
    """Every TLS group's origin and tensors: T in square Angstroms, L
    converted to square radians and S to radian Angstroms."""
    import numpy as np
    tab = block.find("_pdbx_refine_tls.", [
        "id", "origin_x", "origin_y", "origin_z",
        "T[1][1]", "T[2][2]", "T[3][3]", "T[1][2]", "T[1][3]", "T[2][3]",
        "L[1][1]", "L[2][2]", "L[3][3]", "L[1][2]", "L[1][3]", "L[2][3]",
        "S[1][1]", "S[2][2]", "S[3][3]", "S[1][2]", "S[1][3]", "S[2][3]",
        "S[2][1]", "S[3][1]", "S[3][2]"])
    out = []
    for row in tab:
        v = [float(row[i]) for i in range(1, 25)]
        out.append({
            "id": gemmi.cif.as_string(row[0]).strip(),
            "O": np.array(v[0:3]),
            "T": np.array([[v[3], v[6], v[7]], [v[6], v[4], v[8]],
                           [v[7], v[8], v[5]]]),
            # L is deposited in degrees squared and S in degrees times
            # Angstroms. The conversion factors are (pi/180)^2, about
            # 1/3283, for L and pi/180, about 1/57.3, for S.
            "L": np.array([[v[9], v[12], v[13]], [v[12], v[10], v[14]],
                           [v[13], v[14], v[11]]]) * D2R ** 2,
            "S": np.array([[v[15], v[18], v[19]], [v[21], v[16], v[20]],
                           [v[22], v[23], v[17]]]) * D2R})
    return out


def expand_tls_into_adp(model: str, out_dir: str, *,
                        diagnosis: dict | None = None,
                        accept_undecided: bool = False,
                        out_name: str = "",
                        guard: ReadOnlyGuard | None = None) -> dict:
    """Write the TLS contribution into the displacement parameters.

    This declares that the deposited B factors are residual, so it
    requires evidence for that declaration:

      * a file stating total is refused outright, and no opt-in lifts
        it: writing the contribution in would count it twice;
      * a statement that matches no recognised value is refused, not
        read as silence;
      * otherwise something must settle that the values are residual:
        the file's own statement, or a supplied `diagnosis` whose
        verdict says so. Failing both, `accept_undecided=True` takes
        the decision explicitly and the record names the caller as
        what settled it.

    `diagnosis` is used where the caller supplies one and is not
    computed here. Unlike the file's own statement, a supplied
    diagnosis that reads the values as totals does not block
    `accept_undecided=True`.

    Each parsed atom is joined to its `_atom_site` row by
    `_atom_site.id`, so a file whose rows are not in gemmi's
    model/chain/residue order (waters appended at the end of the loop,
    interleaved chains) is expanded onto the right atoms. A repeated id,
    or an id set that differs from the parsed atoms', is refused.

    It writes the `B_iso_or_equiv` column and an `_atom_site_anisotrop`
    loop, and sets each of `PROGRAM_RECORD_TAGS` the file already
    carries to `U values: with TLS added`. The CIF document is edited
    and written back by the CIF writer, which keeps every category and
    does not keep comment lines or column alignment. The model is not
    rebuilt from a structure, because that loses mmCIF categories a
    deposition carries: six on one deposition file, the refinement
    statistics `_refine_ls_restr` and `_refine_ls_shell` among them.

    Asserted on every run: the atom count is unchanged, and so are the
    coordinates, occupancy, atom name, element, altloc, charge, residue
    name, numbering and chain of every atom. Every atom in a group
    carries a written B factor equal, to the three decimals written, to
    the one computed for it, `B + 8 pi^2 tr(U_TLS)/3`, matched by atom
    identity. The number of atoms carrying anisotropic parameters
    equals the number in a group, and the anisotropic rows name exactly
    the atoms given a tensor. Every U is tested for positive
    definiteness before anything is written. The B factor of an atom
    outside every group is not written and is not compared. A failed
    assertion raises `RuntimeError` and leaves the written file in
    place.

    Not established: that the tensors are right. The operation expands
    what the file states.
    """
    import numpy as np

    guard = guard or ReadOnlyGuard()
    m = guard.register(model)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rec_stated = program_record(str(m))
    says = rec_stated["says"]
    if says == TOTAL:
        raise TLSRepairRefused({
            "why": (f"this file states that its displacement parameters "
                    f"are already TOTAL: {rec_stated['stated']}. Writing "
                    f"the contribution in would count it twice. The other "
                    f"repair is the one for this file, removing the "
                    f"records. accept_undecided does not lift this."),
            "program_record": rec_stated})
    if says == UNRECOGNISED:
        raise TLSRepairRefused({
            "why": (f"this file carries a statement about its "
                    f"displacement parameters that neither recognised "
                    f"source defines: {rec_stated['stated']}. A string "
                    f"nobody has read is a statement, not silence."),
            "program_record": rec_stated})
    settled_by = None
    if says == RESIDUAL:
        settled_by = "the file's own refinement record"
    elif diagnosis and diagnosis.get("verdict") == TLSANL_VERDICT:
        settled_by = "the diagnosis"
    elif accept_undecided:
        settled_by = "the caller, explicitly, over an unsettled diagnosis"
    else:
        raise TLSRepairRefused({
            "why": ("nothing settles that the deposited parameters are "
                    "residual: the file states nothing and no diagnosis "
                    "says so. Pass a diagnosis whose verdict is RUN "
                    "TLSANL, or accept_undecided=True to take the "
                    "decision explicitly. Note that this repair is the "
                    "recoverable one of the two: the contribution it "
                    "adds can be subtracted again, while removing the "
                    "tensors cannot be undone."),
            "program_record": rec_stated})

    doc = gemmi.cif.read(str(m))
    block = _coordinate_block(doc)
    groups = _tensors(block)
    if not groups:
        raise TLSRepairRefused({
            "why": "the file states no _pdbx_refine_tls record, so there "
                   "are no tensors to expand. That is a fact about the "
                   "file, not a verdict on its parameters."})
    member_col = block.find_values("_atom_site.pdbx_tls_group_id")
    if not member_col:
        raise TLSRepairRefused({
            "why": ("the file carries no _atom_site.pdbx_tls_group_id "
                    "column, so which atoms belong to which group cannot "
                    "be read and would have to be guessed from a residue "
                    "range. Refused rather than guessed.")})
    member = [gemmi.cif.as_string(x).strip() for x in member_col]
    by_id = {g["id"]: g for g in groups}

    st = gemmi.read_structure(str(m))
    st.setup_entities()
    flat = [a for mo in st for ch in mo for r in ch for a in r]
    if len(member) != len(flat):
        raise TLSRepairRefused({
            "why": (f"the group column has {len(member)} rows and the "
                    f"model {len(flat)} atoms, so they cannot be paired.")})

    # Each parsed atom is joined to its own row of the `_atom_site` loop
    # through `_atom_site.id`, which gemmi carries per atom as
    # `Atom.serial`. The row order and gemmi's model/chain/residue order
    # differ on any file whose rows are not grouped by chain: water
    # placement appends rows at the end of the loop while gemmi files
    # each water with its chain, and mmCIF permits interleaved chains.
    # A join by position would then read the group membership and write
    # the B factor and the anisotropic row of a different atom, which a
    # count cannot detect. The join refuses only where an id cannot name
    # exactly one row: a repeated id, or an id set that differs from the
    # set of parsed serials.
    ids = [gemmi.cif.as_string(x).strip()
           for x in block.find_values("_atom_site.id")]
    serials = [str(a.serial) for a in flat]
    row_of = {x: i for i, x in enumerate(ids)}
    rep_rows = sorted(x for x, n in Counter(ids).items() if n > 1)
    rep_atoms = sorted(x for x, n in Counter(serials).items() if n > 1)
    no_row = sorted(set(serials) - set(row_of))
    no_atom = sorted(set(row_of) - set(serials))
    if rep_rows or rep_atoms or no_row or no_atom:
        raise TLSRepairRefused({
            "why": ("an `_atom_site.id` is repeated, or the ids of the "
                    "loop and the parsed atoms are not the same set, so "
                    "the row each value belongs to cannot be identified. "
                    "Nothing was written."),
            "repeated_ids": rep_rows[:8],
            "repeated_parsed_serials": rep_atoms[:8],
            "parsed_atoms_with_no_row": no_row[:8],
            "rows_naming_no_parsed_atom": no_atom[:8],
            "rows": len(ids), "parsed_atoms": len(serials)})
    rows_not_in_parse_order = sum(1 for s, x in zip(serials, ids) if s != x)

    # An atom of a TLS group that already carries an anisotropic record
    # holds more than a residual B, whatever the file states. A refinement
    # program can label a zero-cycle output as residual while its B column
    # and anisotropic rows hold the total, and adding the contribution to
    # such a file counts it twice. The records themselves are read, and
    # the expansion is refused where any group atom has one. Membership is
    # read from the atom's own row.
    already = sum(1 for a in flat
                  if by_id.get(member[row_of[str(a.serial)]]) is not None
                  and a.aniso.nonzero())
    if already:
        raise TLSRepairRefused({
            "status": "GROUP_ATOMS_ALREADY_ANISOTROPIC",
            "why": (f"{already} atom(s) in a TLS group already carry an "
                    f"anisotropic record, so the file holds more than a "
                    f"residual B for them and the contribution is not "
                    f"added. The file's own statement was "
                    f"{rec_stated['stated']!r}."),
            "atoms_already_anisotropic": already,
            "program_record": rec_stated})

    before = _fingerprint(m)
    bcol = block.find_values("_atom_site.B_iso_or_equiv")

    rows, deltas, n_in, n_out, bad = [], [], 0, 0, []
    expected_b: dict = {}
    for a in flat:
        # The atom's own row: its membership, its B and its anisotropic
        # record are all read and written there.
        i = row_of[str(a.serial)]
        g = by_id.get(member[i])
        if g is None:
            n_out += 1
            continue
        n_in += 1
        p = np.array([a.pos.x, a.pos.y, a.pos.z])
        ut = _u_tls(g["T"], g["L"], g["S"], g["O"], p)
        tot = ut + np.eye(3) * (a.b_iso / EIGHT_PI2)
        w, _ = np.linalg.eigh(tot)
        if w.min() <= 0:
            bad.append((ids[i], round(float(w.min()), 6)))
            continue
        new_b = EIGHT_PI2 * float(np.trace(tot)) / 3.0
        deltas.append(new_b - a.b_iso)
        bcol[i] = f"{new_b:.3f}"
        # Keyed on identity, not on the row index, so the postcondition
        # below compares the value computed for an atom with the value
        # the file carries for that atom.
        expected_b[ids[i]] = new_b
        rows.append((i, [ids[i], a.element.name,
                         f"{tot[0, 0]:.4f}", f"{tot[1, 1]:.4f}",
                         f"{tot[2, 2]:.4f}", f"{tot[0, 1]:.4f}",
                         f"{tot[0, 2]:.4f}", f"{tot[1, 2]:.4f}"]))
    if bad:
        raise TLSRepairRefused({
            "why": (f"{len(bad)} atom(s) would receive a displacement "
                    f"tensor that is not positive definite, which is not "
                    f"a physical U. Nothing was written."),
            "atoms": bad[:8]})

    loop = block.init_mmcif_loop("_atom_site_anisotrop.", [
        "id", "type_symbol", "U[1][1]", "U[2][2]", "U[3][3]",
        "U[1][2]", "U[1][3]", "U[2][3]"])
    # Written in the order of the `_atom_site` loop, so the anisotropic
    # rows follow the atoms they name whatever order gemmi parsed them in.
    for _, r in sorted(rows, key=lambda t: t[0]):
        loop.add_row(r)
    # The statement written back is one of the values `program_record`
    # recognises, so the written file can be diagnosed again. The field
    # has an enumerated vocabulary, so the provenance of this edit goes
    # in the returned record and not in the field.
    written_statement = "U values: with TLS added"
    if (" ".join(written_statement.lower().split())
            not in PROGRAM_RECORD_READINGS):
        raise TLSRepairRefused({
            "why": f"{written_statement!r} is not a recognised "
                   f"statement, so writing it would produce a file this "
                   f"module could not read back."})
    for tag in PROGRAM_RECORD_TAGS:
        if block.find_value(tag) is not None:
            block.set_pair(tag, gemmi.cif.quote(written_statement))

    dest = safe_destination(out, out_name or (m.stem + "_total_adp.cif"),
                            guard=guard)
    doc.write_file(str(dest))

    after = _fingerprint(dest)
    if len(after) != len(before):
        raise RuntimeError("the atom count changed")
    # The fields this operation may change are the B factor and the six
    # anisotropic components, which are indices 13 and 15 to 20 of the
    # fingerprint. Every other field is compared and must be identical.
    FIXED = list(range(13)) + [14]
    if ([tuple(x[i] for i in FIXED) for x in before]
            != [tuple(x[i] for i in FIXED) for x in after]):
        raise RuntimeError(
            "a coordinate, occupancy, atom name, element, altloc or "
            "charge changed, and this operation writes only the "
            "displacement parameters")
    # Every written B factor is compared, by atom identity, with the
    # value this function computed for that atom. The comparison fails
    # if a value lands on the wrong atom, if a row is dropped, or if the
    # write loses precision.
    wdoc = gemmi.cif.read(str(dest))
    wblock = _coordinate_block(wdoc)
    written_b = {}
    for k, v in zip(wblock.find_values("_atom_site.id"),
                    wblock.find_values("_atom_site.B_iso_or_equiv")):
        written_b[gemmi.cif.as_string(k).strip()] = float(
            gemmi.cif.as_string(v))
    absent = sorted(set(expected_b) - set(written_b))
    if absent:
        raise RuntimeError(
            f"{len(absent)} atom(s) this operation wrote a B factor for "
            f"are absent from the written file, first {absent[:3]}")
    # The written value is the intended one to the precision it was
    # written at, which is three decimals.
    off = [(k, expected_b[k], written_b[k]) for k in expected_b
           if abs(written_b[k] - expected_b[k]) > 5e-4]
    if off:
        raise RuntimeError(
            f"{len(off)} atom(s) carry a B factor that is not the one "
            f"computed for them, which is what a misaligned join "
            f"produces. First three, as (atom id, intended, written): "
            f"{off[:3]}")

    # Every anisotropic row names an atom this operation computed a
    # tensor for, and every such atom has one: the set of ids is
    # compared, not only the count.
    an_ids = [gemmi.cif.as_string(x).strip()
              for x in wblock.find_values("_atom_site_anisotrop.id")]
    if len(an_ids) != len(set(an_ids)) or set(an_ids) != set(expected_b):
        raise RuntimeError(
            f"the anisotropic rows name {len(set(an_ids))} atom id(s) in "
            f"{len(an_ids)} row(s) against {len(expected_b)} atom(s) given "
            f"a tensor, so a row is repeated, missing or on another atom")
    back = gemmi.read_structure(str(dest))
    back.setup_entities()
    n_aniso = sum(1 for mo in back for ch in mo for r in ch for a in r
                  if a.aniso.nonzero())
    if n_aniso != n_in:
        raise RuntimeError(f"{n_aniso} atoms carry anisotropic parameters "
                           f"and {n_in} are in a group")
    unchanged = guard.verify_unchanged()
    return {
        "model": str(m), "output": str(dest),
        "inputs_unchanged": unchanged,
        "settled_by": settled_by,
        "program_record": rec_stated,
        "tls_groups": len(groups),
        "atoms_in_a_group": n_in,
        "b_factors_verified_by_identity": len(expected_b),
        "joined_by": "_atom_site.id",
        "rows_not_in_parse_order": rows_not_in_parse_order,
        "atoms_outside_every_group": n_out,
        "b_increase_median": round(float(np.median(deltas)), 3),
        "b_increase_min": round(float(np.min(deltas)), 3),
        "b_increase_max": round(float(np.max(deltas)), 3),
        "statement_written": written_statement,
        "what_this_declares": (
            "that the deposited B factors were residual, so the TLS "
            "contribution was missing from them and is now written in."),
        "what_this_does_not_establish": (
            "that the tensors are right. It expands what the file "
            "states."),
    }
