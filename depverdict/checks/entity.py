# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Entity and sequence annotation.

The most common non-geometry deposition problems: chains that are copies of one
molecule declared as several entities, and SEQRES listing only the residues that
were modelled rather than the construct that was in the crystal. The module
also holds the comparison against an external reference sequence and the atom
and chain connectivity checks.
"""
from __future__ import annotations
import collections
import gemmi

from .registry import (BLOCKER, Context, Finding, INFO, UNCHECKED, UPSTREAM, WARNING, check)
from ..geometry import measure as _measure

AA3to1 = {
 "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
 "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
 "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","SEC":"U","PYL":"O"}


def _identity(a: str, b: str) -> float:
    """Fraction identical over the aligned overlap, anchored at the start.

    Chains of one entity differ in which residues are ordered enough to
    model, so exact string equality does not group them. Identity is
    measured over the overlap instead.
    """
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / n


def _numbered_seqs(st) -> dict:
    """{chain: {residue number: one-letter code}} for the modelled residues.

    The residue number is the alignment. Two chains of one entity share the
    entity's numbering, so a residue missing from one of them leaves a hole
    rather than shifting everything after it. A chain with fewer than ten
    amino-acid residues is left out.
    """
    out = {}
    for ch in st[0]:
        d = {r.seqid.num: AA3to1[r.name] for r in ch if r.name in AA3to1}
        if len(d) >= 10:
            out[ch.name] = d
    return out


def _identity_numbered(a: dict, b: dict) -> tuple:
    """Identity over residue numbers present in both, and how many those are."""
    shared = a.keys() & b.keys()
    if not shared:
        return 0.0, 0
    same = sum(1 for k in shared if a[k] == b[k])
    return same / len(shared), len(shared)


def _group_by_identity(seqs: dict, threshold: float = 0.95,
                       min_len_ratio: float = 0.80,
                       numbered: dict | None = None) -> dict:
    """Cluster chains that are the same molecule. Returns {representative: [chains]}.

    Chains are compared by residue number when the numbering is available,
    so two copies that differ in how much of the N terminus is ordered stay
    in register. Without numbering, the observed-residue strings are
    compared position by position from the start. bench/false_positives.json
    records the behaviour of the residue-number comparison over the cohort.

    Length must still be comparable, so a short fragment that matches part of
    a long chain is not merged into it.
    """
    groups: dict[str, list] = {}
    reps: dict[str, str] = {}          # representative sequence -> chain name
    for ch, s in sorted(seqs.items(), key=lambda kv: -len(kv[1])):
        for rep in groups:
            ratio = min(len(rep), len(s)) / max(len(rep), len(s))
            if ratio < min_len_ratio:
                continue
            if numbered and ch in numbered and reps[rep] in numbered:
                ident, shared = _identity_numbered(numbered[reps[rep]],
                                                   numbered[ch])
                # A handful of shared positions can agree by chance, so
                # require a real overlap before calling it the same molecule.
                if shared < max(10, 0.5 * min(len(rep), len(s))):
                    continue
            else:
                ident = _identity(rep, s)
            if ident >= threshold:
                groups[rep].append(ch)
                break
        else:
            groups[s] = [ch]
            reps[s] = ch
    return groups


def _chain_seqs(st) -> dict:
    out = {}
    for ch in st[0]:
        s = "".join(AA3to1.get(r.name, "") for r in ch if r.name in AA3to1)
        if len(s) >= 10:
            out[ch.name] = s
    return out


@check("entity.chains_grouped", requires=("cif",))
def chains_grouped(ctx: Context) -> list[Finding]:
    if ctx.st is None or ctx.cif is None:
        return []

    # The entity grouping is judged only where the file declares a
    # sequence. A format conversion writes `_entity_poly` from the chains
    # it finds, one entity per chain, so eight copies of one sequence
    # become eight protein entities that no depositor stated. A verdict on
    # those would describe the converter's output rather than the model.
    #
    # A declared sequence is the separator, in either form: per residue in
    # `_entity_poly_seq`, or as a string in
    # `_entity_poly.pdbx_seq_one_letter_code` or its canonical variant. A
    # deposition-ready file carries one and a converted file carries
    # neither. `entity.seqres_present` reports the absence, and this check
    # reports that it did not run.
    _declared = bool(ctx.cif.table("_entity_poly_seq", ["entity_id"]))
    if not _declared:
        for _item in ("pdbx_seq_one_letter_code",
                      "pdbx_seq_one_letter_code_can"):
            for _v in (ctx.cif.column("_entity_poly", _item) or []):
                if str(_v).strip() not in ("", ".", "?"):
                    _declared = True
                    break
            if _declared:
                break
    if not _declared:
        return [Finding(
            "entity.chains_grouped", UNCHECKED,
            "the file declares no `_entity_poly_seq`, so its entity "
            "grouping was not declared by a depositor and there is "
            "nothing here to rule on",
            evidence="`_entity_poly` without `_entity_poly_seq` is what "
                     "a format conversion writes: one entity per chain, "
                     "derived from the coordinates rather than stated. "
                     "Judging it would report the converter's output as "
                     "a defect in the model, with a severity that rises "
                     "with the number of chains.",
            fix="`entity.seqres_present` carries the missing-sequence "
                "finding. Supply a model with its sequence declared and "
                "this check runs against what you stated.",
            where=ctx.model_path)]

    seqs = _chain_seqs(ctx.st)
    if not seqs:
        return []
    groups = _group_by_identity(seqs, numbered=_numbered_seqs(ctx.st))
    # Only protein entities are counted. `_entity.type == "polymer"` also
    # covers RNA and DNA, which contribute no amino-acid sequence, so a count
    # of every polymer entity cannot balance against the number of distinct
    # protein sequences in a nucleoprotein complex.
    poly_types = ctx.cif.table("_entity_poly",
                               ["entity_id", "type", "pdbx_strand_id"])
    # Only entities whose chains pass the filter the sequence grouping
    # applies are counted. `_chain_seqs` keeps a chain only when it carries
    # at least ten amino acids, so an entity made entirely of short peptides
    # contributes no group, and counting it would compare every declared
    # protein entity against a filtered set of groups.
    protein_ids, represented = set(), set()
    # The entity each chain is declared as, so that a finding names the
    # chains a merge would move rather than only the two counts.
    entity_of: dict[str, str] = {}
    for r in poly_types:
        if "polypeptide" not in (r.get("type") or "").lower():
            continue
        eid = r["entity_id"]
        protein_ids.add(eid)
        strands = [x.strip() for x in (r.get("pdbx_strand_id") or "").split(",")
                   if x.strip()]
        for x in strands:
            entity_of[x] = eid
        if any(x in seqs for x in strands):
            represented.add(eid)
    if protein_ids:
        # Without a strand mapping nothing can be excluded, so nothing is.
        n_protein_entities = len(represented) if represented else len(protein_ids)
        n_unrepresented = len(protein_ids) - len(represented)
    else:                                    # no _entity_poly: fall back
        n_protein_entities = len([r for r in ctx.cif.table("_entity", ["id", "type"])
                                  if r.get("type") == "polymer"])
        n_unrepresented = 0
    if n_protein_entities > len(groups):
        # Only a group whose chains are spread across more than one
        # declared entity proposes a merge. A group whose chains already
        # share an entity agrees with the annotation, so it is left out of
        # the discrepancy and cannot supply the exact-match evidence for a
        # merge of other chains.
        merging = [v for v in groups.values()
                   if len({entity_of.get(c) for c in v if c in entity_of}) > 1]
        if not merging:
            return [Finding(
                "entity.chains_grouped", INFO,
                f"{n_protein_entities} protein entities declared for "
                f"{len(groups)} sequence group(s), and no group spans more "
                f"than one declared entity",
                evidence="; ".join(
                    f"chains [{','.join(sorted(v))}] group together and are "
                    f"already declared as one entity"
                    for v in groups.values() if len(v) > 1)
                         or "no group holds more than one chain",
                fix="Nothing to merge was found. The counts differ because "
                    "the sequence grouping is approximate, not because two "
                    "declared entities hold the same molecule.",
                where=ctx.model_path)]
        # Severity by confidence, not by consequence. BLOCKER means "this will be
        # rejected", and a sequence comparison cannot establish that: entity
        # assignment is curated, and large assemblies legitimately contain
        # paralogues that are similar without being the same molecule. Only
        # chains whose sequences are identical support a confident claim, only
        # within a group that crosses an entity boundary, and only where the
        # file declares at most 8 protein entities.
        exact = any(len({seqs[c] for c in v}) == 1 for v in merging)
        sev = BLOCKER if (exact and n_protein_entities <= 8) else WARNING
        return [Finding(
            "entity.chains_grouped", sev,
            f"{len(merging)} sequence group(s) span more than one of the "
            f"{n_protein_entities} declared protein entities",
            evidence="; ".join(
                f"chains [{','.join(sorted(v))}] are the same molecule and "
                f"are declared as entities "
                f"[{','.join(sorted({entity_of[c] for c in v if c in entity_of}))}]"
                for v in merging)
                     + (f". {n_unrepresented} further protein entity(ies) "
                        f"are too short to compare and were not counted"
                        if n_unrepresented else ""),
            fix=("Identical chains are copies of ONE entity. Use a single "
                 "_entity row with every chain ID in "
                 "_entity_poly.pdbx_strand_id." if sev == BLOCKER else
                 "Chains here are similar but not identical, so this may be "
                 "correct: large assemblies contain paralogues that are "
                 "genuinely separate entities. Check by hand rather than "
                 "merging on this report alone."),
            where=ctx.model_path)]
    if len(groups) == 1 and len(seqs) > 1:
        return [Finding(
            "entity.chains_grouped", INFO,
            f"{len(seqs)} chains correctly declared as one entity",
            evidence=f"chains {','.join(sorted(seqs))}", where=ctx.model_path)]
    return []


@check("entity.seqres_present", requires=("cif",))
def seqres_present(ctx: Context) -> list[Finding]:
    """Report an undeclared construct sequence and ask for it.

    Without the declared sequence, nothing downstream can tell a disordered
    residue from one that was never in the construct. PDB-REDO skips all
    rebuilding when the sequence is missing or untrusted, while still
    reporting success.
    """
    if ctx.cif is None:
        return []
    if ctx.cif.column("_entity_poly_seq", "mon_id") or \
       ctx.cif.column("_entity_poly", "pdbx_seq_one_letter_code_can"):
        return []
    # A missing sequence is an input to supply rather than a defect in the
    # file. The depositor states the construct sequence through the
    # deposition interface, a coordinate file written by a refinement
    # program legitimately carries none, and the PDB format cannot carry
    # one. The absence is therefore reported at UNCHECKED with a request
    # for the sequence. The request states the consequence: without the
    # sequence, a disordered residue cannot be told from one that was never
    # in the construct, and PDB-REDO skips rebuilding.
    _origin = ("the supplied PDB, which cannot carry one"
               if getattr(ctx, "model_was_converted", False)
               else "the model as supplied")
    return [Finding(
        "entity.seqres_present", UNCHECKED,
        f"the construct sequence is not declared in {_origin}, so "
        f"nothing was checked here. PLEASE SUPPLY IT.",
        fix="Pass a FASTA with --reference-sequence, or supply an "
            "mmCIF from the refinement program that declares "
            "`_entity_poly_seq`. It cannot be derived: taking it from "
            "the modelled residues would compare the model against "
            "itself. Without it, a disordered residue cannot be told "
            "from one that was never in the construct, and PDB-REDO "
            "skips rebuilding without saying so prominently.",
        where=ctx.model_path)]


@check("entity.seqres_vs_modelled", requires=("cif",))
def seqres_vs_modelled(ctx: Context) -> list[Finding]:
    """Compare each entity's SEQRES against the chains of that entity.

    `_entity_poly` is a loop, so each row is compared with the chains its
    own `pdbx_strand_id` names. A row with no strand mapping is reported at
    INFO as not compared rather than matched to a chain by guess.

    SEQRES being the same length as the modelled chain is contradictory
    only when the chain has internal gaps, because a residue missing from
    the middle cannot also be present in a SEQRES of equal length. A
    construct modelled from end to end with no gaps legitimately has them
    equal, so equality alone is not warned on.

    This check warns on 3 of 200 released entries in bench/cohort.json. On
    the rest it reports the comparison itself at INFO, as a confirmation
    rather than something to act on.
    """
    if ctx.st is None or ctx.cif is None:
        return []
    seq_col = (ctx.cif.column("_entity_poly", "pdbx_seq_one_letter_code_can") or
               ctx.cif.column("_entity_poly", "pdbx_seq_one_letter_code"))
    if not seq_col:
        return []
    strands = ctx.cif.column("_entity_poly", "pdbx_strand_id")

    by_name = {ch.name: ch for ch in ctx.st[0]}
    out = []
    for i, raw in enumerate(seq_col):
        seqres = len("".join(raw.split()))
        if not seqres:
            continue
        names = []
        if i < len(strands):
            names = [x.strip() for x in strands[i].split(",") if x.strip()]
        # Without a strand mapping the entity cannot be matched to a chain,
        # so it is reported as not compared.
        if not names:
            out.append(Finding(
                "entity.seqres_vs_modelled", INFO,
                f"entity {i + 1}: SEQRES {seqres} residues, NOT COMPARED "
                f"because _entity_poly.pdbx_strand_id does not say which "
                f"chains belong to it",
                where=ctx.model_path))
            continue

        from ..geometry.link import C_N_BONDED_MAX

        best = None
        for nm in names:
            ch = by_name.get(nm)
            if ch is None:
                continue
            # The modelled count is taken over the polymer rather than over
            # the atom-record type. A modified position of the chain (MSE,
            # KCX, PTR, TPO) is written as HETATM and carries het_flag "H",
            # while SEQRES declares it like any other position, so a HETATM
            # residue that is an amino acid or a nucleotide is counted. Over
            # the 200 entries of bench/cohort.json this changes the reported
            # numbers on 27. The name test is applied together with the
            # polymer span rather than after it, because subchains are
            # assigned by heuristic where a file's entity annotation has
            # been rewritten, and the span alone can then exceed the chain.
            keep = [r for r in ch
                    if r.name not in _SOLVENT
                    and (r.het_flag != "H" or _looks_like_polymer(r))]
            pol = [r for r in ch.get_polymer() if r in keep] or keep
            if not pol:
                continue
            count = len(pol)
            span = max(r.seqid.num for r in pol) - min(r.seqid.num for r in pol) + 1
            # An interior gap is a broken link rather than a jump in author
            # numbering. Author numbering skips positions for alignment
            # reasons with the chain intact (2PAL chain A runs 4 to 6 across
            # a 1.330 A peptide bond), so a jump whose flanking residues are
            # joined within `C_N_BONDED_MAX` is not counted as missing
            # residues. Of the 350 measurable numbering jumps in
            # bench/cohort.json, 39 lie at or below 1.347 A and the shortest
            # genuine break is 2.343 A. A pair whose peptide link cannot be
            # measured keeps the author-numbering reading. That includes
            # nucleic acid pairs: no bar for the O3'-P link is defined in
            # this package.
            gaps = 0
            for r_a, r_b in zip(pol, pol[1:]):
                skipped = r_b.seqid.num - r_a.seqid.num - 1
                if skipped <= 0:
                    continue
                got = _link_separation(r_a, r_b, "C", "N")
                if got["state"] == MEASURED and got["dist"] <= C_N_BONDED_MAX:
                    continue
                gaps += skipped
            if best is None or count > best[0]:
                best = (count, gaps, span, nm)
        if best is None:
            continue
        count, gaps, span, nm = best

        if seqres == count and gaps > 0:
            out.append(Finding(
                "entity.seqres_vs_modelled", WARNING,
                f"entity {i + 1}: SEQRES ({seqres}) equals the number of "
                f"residues modelled in chain {nm}, but that chain has "
                f"{gaps} residue(s) missing from its interior",
                evidence=f"chain {nm} spans {span} numbered positions and "
                         f"models {count} of them. A residue absent from the "
                         f"middle of the chain must still appear in SEQRES, "
                         f"so the two cannot be equal. This is the signature "
                         f"of a SEQRES generated from the coordinates.",
                fix="SEQRES must describe the molecule that was in the "
                    "crystal, including uncleaved tags and residues too "
                    "disordered to model.",
                where=ctx.model_path))
        elif seqres < count:
            out.append(Finding(
                "entity.seqres_vs_modelled", WARNING,
                f"entity {i + 1}: SEQRES ({seqres}) is SHORTER than the "
                f"{count} residues modelled in chain {nm}",
                evidence="Residues were modelled that the declared sequence "
                         "does not contain.",
                fix="Reconcile the declared sequence with the coordinates.",
                where=ctx.model_path))
        else:
            out.append(Finding(
                "entity.seqres_vs_modelled", INFO,
                f"entity {i + 1}: SEQRES {seqres} residues, chain {nm} models "
                f"{count} ({seqres - count} unmodelled, {gaps} of them "
                f"interior)",
                where=ctx.model_path))
    return out


@check("entity.tag_declared", requires=("cif",))
def tag_declared(ctx: Context) -> list[Finding]:
    if ctx.cif is None:
        return []
    # Either spelling of the declared sequence is read, as in
    # `chains_grouped` and `seqres_vs_modelled`: a deposition file may
    # declare `pdbx_seq_one_letter_code` and carry no `_can` item. The
    # canonical form is preferred where both exist.
    col = (ctx.cif.column("_entity_poly", "pdbx_seq_one_letter_code_can") or
           ctx.cif.column("_entity_poly", "pdbx_seq_one_letter_code"))
    if not col:
        return []
    # Every row of the looped category is read, so a tag carried by the
    # second or a later polymer entity is found.
    TAGS = (("His6", "HHHHHH"), ("thrombin site LVPRGS", "LVPRGS"),
            ("TEV site ENLYFQ", "ENLYFQ"), ("Strep-tag WSHPQFEK", "WSHPQFEK"))
    hits, where = [], []
    for n, row in enumerate(col, start=1):
        s = "".join(row.split()).upper()
        found = [t for t, m in TAGS if m in s]
        if found:
            hits += [f for f in found if f not in hits]
            where.append(f"entity {n} begins {s[:28]}...")
    if not hits:
        return []
    return [Finding(
        "entity.tag_declared", INFO,
        f"SEQRES contains an uncleaved expression tag: {', '.join(hits)}",
        evidence=f"{len(where)} of {len(col)} polymer entity sequence(s): "
                 + "; ".join(where),
        fix="Correct if the tag genuinely was not cleaved. Confirm this matches "
            "the construct actually crystallised, and that the description says so.",
        where=ctx.model_path)]


# ------------------------------------- against an external reference

#: An alignment offset is accepted only if it beats the next-best by
#: this many matched positions. Below it, the alignment is reported as
#: UNDECIDED rather than used, because a conflict list computed from the
#: wrong offset is a list of every residue.
OFFSET_MARGIN = 20

#: Below this fraction matched at the chosen offset, the reference is
#: treated as a different protein rather than as a conflicting copy of
#: the same one, and no conflicts are reported.
MIN_IDENTITY = 0.80

#: Residue pairs that are not separable by X-ray density at ordinary
#: macromolecular resolution, because they differ by a small number of
#: electrons at the same positions. A conflict between two of these is
#: reported with that fact attached, because it changes what the
#: depositor should do: look at the density, not at the model.
#:
#: Each pair is unordered. The list is deliberately short and covers
#: only the cases where the two residues are isosteric or nearly so.
HARD_TO_SEPARATE = (
    frozenset(("ILE", "THR")),      # CG2 against OG1, two electrons
    frozenset(("VAL", "THR")),      # CG2 against OG1
    frozenset(("ASP", "ASN")),      # OD1/OD2 against OD1/ND2
    frozenset(("GLU", "GLN")),
    frozenset(("ILE", "VAL")),      # differ only by CD1's presence
    frozenset(("LEU", "ILE")),      # isomeric, same atom count
    frozenset(("THR", "SER")),      # differ only by CG2's presence
    frozenset(("ALA", "SER")),      # differ only by OG's presence
)


def _one_letter(name: str) -> str:
    info = gemmi.find_tabulated_residue(name)
    if info is None or not info.is_amino_acid():
        return ""
    return info.one_letter_code.upper()


#: One letter back to three, built by inverting the module's own table.
#: A conflict's reference residue needs its three-letter name, because
#: `HARD_TO_SEPARATE` is keyed on three-letter names, and
#: `gemmi.find_tabulated_residue` does not supply it: on a one-letter code
#: it returns None for most letters and, for a few, a component whose
#: name is that letter. The first occurrence wins: selenomethionine
#: follows methionine in `AA3to1`, so a plain dict comprehension would
#: map "M" to MSE and a conflict would be reported against a modified
#: residue the reference does not name.
_ONE_TO_THREE = {}
for _three, _one in AA3to1.items():
    _ONE_TO_THREE.setdefault(_one, _three)


def _three_letter(one: str) -> str:
    """Three-letter name for a one-letter code, or the code itself."""
    return _ONE_TO_THREE.get(one.upper(), one.upper())


def _read_fasta(text: str) -> tuple:
    """(header, sequence) from FASTA text, concatenating every record.

    A multi-record file is concatenated deliberately: a construct's
    reference is sometimes given as two chains in one file, and
    comparing against only the first would report the second as absent.
    The header reported is the first.
    """
    header, seq = "", []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if not header:
                header = line[1:].strip()
            continue
        seq.append("".join(c for c in line.upper() if c.isalpha()))
    return header, "".join(seq)


def _align(modelled: list, seq: str) -> dict:
    """The offset mapping model numbering onto the reference index.

    Every shift that keeps the whole modelled range inside the reference
    is scored. The best is returned with the runner-up and the margin
    between them, so that the caller can tell a decided offset from an
    ambiguous one.
    """
    if not modelled or not seq:
        return {"status": "NOT MEASURED",
                "reason": "nothing modelled, or an empty reference"}
    lo = modelled[0][0]
    hi = modelled[-1][0]
    scored = []
    for off in range(1 - hi, len(seq) - lo + 1):
        if not (1 <= lo + off and hi + off <= len(seq)):
            continue
        ok = sum(1 for num, _, aa in modelled if seq[num + off - 1] == aa)
        scored.append((ok, off))
    if not scored:
        return {"status": "NOT MEASURED",
                "reason": (f"no offset places the modelled range "
                           f"{lo} to {hi} inside a reference of "
                           f"{len(seq)} residues, so the two are not "
                           f"comparable")}
    scored.sort(reverse=True)
    best, off = scored[0]
    runner = scored[1] if len(scored) > 1 else (0, None)
    return {"status": "MEASURED", "offset": off, "matches": best,
            "of": len(modelled),
            "identity": round(best / len(modelled), 4),
            "runner_up_offset": runner[1], "runner_up_matches": runner[0],
            "margin": best - runner[0]}


@check("entity.reference_sequence", requires=("reference_sequence",))
def reference_sequence(ctx: Context) -> list[Finding]:
    """Does the deposition agree with an external reference sequence?

    `entity.seqres_vs_modelled` compares the deposition's `SEQRES` against
    its own modelled residues. Both are produced by the same model
    building, so they agree whether or not they are right. This check
    compares the modelled residues against a sequence from outside the
    file.

    Input: a reference sequence, supplied as FASTA text in
    `Context.reference_sequence`. Without one the check does not run and
    the registry reports the unmet requirement at UNCHECKED, so a run
    without a reference is not read as a run that found no conflict.

    Alignment: every offset that places the modelled range inside the
    reference is scored and the best is taken, provided it beats the
    runner-up by `OFFSET_MARGIN` matched positions. Below that the finding
    says UNDECIDED and reports no conflicts, because a conflict list
    computed from the wrong offset lists every residue. A chain with fewer
    than 20 modelled residues is reported at INFO as not compared, and a
    chain matching the reference below `MIN_IDENTITY` is treated as a
    different protein with no conflicts reported.

    Conflicts are reported at UPSTREAM and classified. A pair the density
    cannot separate at ordinary resolution, such as ILE against THR, sends
    the depositor to the map; a pair that differs by a tryptophan
    indicates a misthreaded chain. The two call for different actions, so
    they are reported separately.

    Not decided here: which of the two is right. The reference may be a
    different construct, carrying a tag, a truncation or a deliberate
    substitution, and the finding says so. The measurement that decides is
    the density at the conflicting position, from
    `depverdict.diagnose.density` on the deciding atom.
    """
    if ctx.st is None:
        return []
    # An absent reference is reported by the registry, not here.
    # `requires=("reference_sequence",)` makes it emit the UNCHECKED line
    # with the declared reason, for a blank reference as for none, and that
    # line is what reaches `checks_that_could_not_run_named`.

    header, seq = _read_fasta(ctx.reference_sequence)
    src = ctx.reference_sequence_source or header or "an unnamed reference"
    if not seq:
        return [Finding(
            "entity.reference_sequence", INFO,
            "the reference sequence was NOT compared: no residues could "
            "be read from it",
            measured=False,
            evidence=f"source: {src}. The text carried "
                     f"{len(ctx.reference_sequence)} character(s) and no "
                     f"sequence line.",
            fix="supply the reference as FASTA, with its sequence on the "
                "lines after the header")]

    out = []
    for ch in ctx.st[0]:
        modelled = []
        for r in ch:
            aa = _one_letter(r.name)
            if aa:
                modelled.append((r.seqid.num, r.name, aa))
        if len(modelled) < 20:
            # A chain too short to place is reported at INFO with `measured`
            # False, as in the branches below, so that it is not read as
            # compared. With fewer than 20 modelled residues the offset
            # search cannot reach the margin the UNDECIDED branch requires.
            out.append(Finding(
                "entity.reference_sequence", INFO,
                f"chain {ch.name} was NOT compared against the reference: "
                f"{len(modelled)} modelled residue(s), fewer than the 20 an "
                f"offset search can place",
                measured=False, where=f"chain {ch.name}",
                evidence=f"source: {src}, {len(seq)} residues"))
            continue
        al = _align(modelled, seq)
        where = f"chain {ch.name}"
        if al["status"] != "MEASURED":
            out.append(Finding(
                "entity.reference_sequence", INFO,
                f"{where} was NOT compared against the reference: "
                f"{al['reason']}",
                measured=False, where=where,
                evidence=f"source: {src}, {len(seq)} residues"))
            continue
        if al["identity"] < MIN_IDENTITY:
            out.append(Finding(
                "entity.reference_sequence", INFO,
                f"{where} matches the reference at only "
                f"{100 * al['identity']:.1f} per cent, so it is treated "
                f"as a DIFFERENT protein and no conflicts are reported",
                where=where,
                evidence=(f"source: {src}. {al['matches']} of {al['of']} "
                          f"positions at the best offset "
                          f"{al['offset']:+d}. Below "
                          f"{100 * MIN_IDENTITY:.0f} per cent a "
                          f"position-by-position conflict list describes "
                          f"the alignment rather than the model."),
                basis="best of every offset placing the chain in the "
                      "reference"))
            continue
        if al["margin"] < OFFSET_MARGIN:
            out.append(Finding(
                "entity.reference_sequence", INFO,
                f"{where}'s alignment to the reference is UNDECIDED, so "
                f"no conflicts are reported",
                measured=False, where=where,
                evidence=(f"source: {src}. The best offset "
                          f"{al['offset']:+d} matched {al['matches']} of "
                          f"{al['of']} and the next best "
                          f"{al['runner_up_offset']} matched "
                          f"{al['runner_up_matches']}, a margin of "
                          f"{al['margin']} against the "
                          f"{OFFSET_MARGIN} required. A conflict list "
                          f"computed from the wrong offset lists every "
                          f"residue."),
                fix="supply a reference for this chain specifically, or "
                    "state the numbering offset"))
            continue

        off = al["offset"]
        conflicts = [{"number": num, "modelled": name,
                      "reference": seq[num + off - 1],
                      "reference_index": num + off}
                     for num, name, aa in modelled
                     if seq[num + off - 1] != aa]
        if not conflicts:
            out.append(Finding(
                "entity.reference_sequence", INFO,
                f"{where} agrees with the reference at every one of "
                f"{al['of']} modelled positions",
                where=where,
                evidence=(f"source: {src}. Offset {off:+d}, chosen over "
                          f"the next best by {al['margin']} matched "
                          f"position(s)."),
                basis="position-by-position against the reference"))
            continue

        hard, plain = [], []
        for c in conflicts:
            ref_name = _three_letter(c["reference"])
            pair = frozenset((c["modelled"], ref_name))
            c["reference_name"] = ref_name
            if pair in HARD_TO_SEPARATE:
                c["density_can_separate"] = False
                hard.append(c)
            else:
                c["density_can_separate"] = True
                plain.append(c)

        listed = "; ".join(
            f"{c['number']} {c['modelled']} against "
            f"{c.get('reference_name', c['reference'])}"
            for c in conflicts[:10])
        more = ("" if len(conflicts) <= 10
                else f"; and {len(conflicts) - 10} more")
        out.append(Finding(
            "entity.reference_sequence", UPSTREAM,
            f"{where} conflicts with the reference sequence at "
            f"{len(conflicts)} of {al['of']} modelled position(s)",
            where=where,
            evidence=(
                f"source: {src}. Offset {off:+d}, chosen over the next "
                f"best by {al['margin']} matched position(s), "
                f"{al['matches']} of {al['of']} agreeing. Conflicts: "
                f"{listed}{more}. "
                + (f"{len(hard)} of them are between residues X-ray "
                   f"density does not separate at ordinary resolution, "
                   f"so the model and the reference are equally "
                   f"consistent with the map and the conflict cannot be "
                   f"settled by looking at the model. "
                   if hard else "")
                + (f"{len(plain)} differ by enough atoms that the "
                   f"density should distinguish them. "
                   if plain else "")
                + "WHAT THIS DOES NOT ESTABLISH: which is right. The "
                  "reference may be a different construct, carrying a "
                  "tag, a truncation or a deliberate substitution."),
            fix=(
                "for each conflict, measure the density at the atom the "
                "two residues do NOT share: that atom's 2mFo-DFc "
                "support, and whether unexplained mFo-DFc density sits "
                "where the reference's extra atom would go, against a "
                "control of undisputed residues of the same type in the "
                "same map. Then either correct the model or declare the "
                "difference in the deposition, because the archive "
                "compares the deposited sequence against the database "
                "and will report every one of these."),
            basis="position-by-position against the reference at a "
                  "single searched offset"))
    return out


# ---------------------------------------------------------------------------
# Atom connectivity: a heavy atom modelled with nothing bonded to it
# ---------------------------------------------------------------------------
#
# Scope. An absence of atoms the Chemical Component Dictionary defines is
# ordinary: a polymer residue truncated to its last ordered atom is what
# this package recommends where the outer atoms are not supported by the
# density, and over 200 released entries a rule that counted absent
# dictionary atoms would name 88 of them. The count for non-polymer
# components is reported by `ligand.atom_names`, at INFO, and is not
# repeated here.
#
# A truncation cannot produce an interior hole. Removing an outward branch
# leaves the modelled atoms connected to each other through the
# dictionary's own bond graph. An atom whose every dictionary neighbour is
# absent is bonded to nothing, which is not a possible molecule. That is
# the only state reported.

#: Residue names treated as solvent and not compared against the dictionary.
_SOLVENT = {"HOH", "DOD", "WAT"}

#: The classification of one residue in one alternative conformation.
COMPLETE = "COMPLETE"
#: Every absent piece hangs off the modelled set across exactly one bond:
#: a truncation. Not reported.
OUTWARD = "OUTWARD"
#: An absent piece touches the modelled set across two or more bonds: a
#: ring opened or a bridge cut. Not reported, because it can be a
#: deliberate modelling choice: 8F5G C/90 PHE keeps CG and omits the ring.
MULTI_ATTACH = "MULTI_ATTACH"
#: The modelled atoms fall into more than one piece. Reported.
PRESENT_DISCONNECTED = "PRESENT_DISCONNECTED"
#: A whole connected piece of the dictionary is absent. Not reported: an
#: unmodelled fragment is an absence, not a disconnection.
FRAGMENT_ABSENT = "FRAGMENT_ABSENT"

#: Worst first, which is the order the label is chosen in.
_LABEL_ORDER = (PRESENT_DISCONNECTED, MULTI_ATTACH, FRAGMENT_ABSENT, OUTWARD)


class ComponentNotInDictionary(KeyError):
    """The dictionary copy in use defines no entry for this code.

    An error for the rule rather than a skip. It describes the copy
    consulted: a component released after the copy was built is
    indistinguishable from one that was never defined. Such residues are
    counted and named beside the count checked.
    """


#: The alternative-conformation label with gemmi's NUL marker normalised.
#: The one definition is imported rather than copied, so that two copies
#: of the normalisation cannot diverge. gemmi returns NUL for an atom
#: carrying no altloc and NUL is truthy in Python, so `if atom.altloc` is
#: true for every atom of a structure that has no alternative
#: conformations at all.
_altloc = _measure.altloc_of


def conformations(res) -> list:
    """The alternative conformations to classify this residue in.

    One pass per altloc, because an atom carrying an altloc belongs to that
    conformation alone. Classifying the union would compare one conformer
    against atoms another conformer supplies and under-report absence.
    A residue with no altloc anywhere is one conformation named "".
    """
    alt = sorted({_altloc(a) for a in res} - {""})
    return alt or [""]


def present_heavy(res, altloc: str = "") -> set:
    """Heavy atom names modelled in one conformation of one residue.

    An atom with no altloc belongs to every conformation; an atom carrying
    one belongs to its own. Hydrogen and deuterium are excluded: most
    models at moderate resolution carry none and their absence is not a
    defect.
    """
    out = set()
    for a in res:
        al = _altloc(a)
        if al and altloc and al != altloc:
            continue
        if a.element.name.upper() in ("H", "D"):
            continue
        out.add(a.name.strip())
    return out


def dictionary_fragment(comp) -> tuple:
    """(D, adj): the heavy atoms a linked instance has, and their bonds.

    D excludes atoms flagged `pdbx_leaving_atom_flag Y`, which the
    component loses on being linked: OXT on a peptide residue, OP3 on a
    nucleotide, O1 on a sugar. Their absence from a model is expected, and
    including them would report OXT absent from every non-terminal residue
    of every structure.

    The classification does not depend on the dictionary applying the flag
    uniformly: of 13 standard nucleotide codes, 12 flag OP3 as leaving and
    2'-deoxyinosine does not. An absent OP3 leaves the modelled set
    connected whichever way the flag reads, so the classification is the
    same.

    Atoms are matched by name. A match by element or by type can select a
    different atom of the same element.
    """
    D = {a.name.strip() for a in comp.atoms
         if a.element.upper() not in ("H", "D") and not a.leaving}
    adj: dict = {n: set() for n in D}
    for b in comp.bonds:
        x, y = b.a.strip(), b.b.strip()
        if x in D and y in D:
            adj[x].add(y)
            adj[y].add(x)
    return D, adj


def _pieces(nodes: set, adj: dict) -> list:
    """Connected pieces of the subgraph induced on `nodes`."""
    seen, out = set(), []
    for n in sorted(nodes):
        if n in seen:
            continue
        stack, piece = [n], set()
        while stack:
            v = stack.pop()
            if v in piece:
                continue
            piece.add(v)
            for w in adj.get(v, ()):
                if w in nodes and w not in piece:
                    stack.append(w)
        seen |= piece
        out.append(piece)
    return out


def classify_absence(comp, present: set) -> dict:
    """The shape of one residue-conformation's absence against its dictionary.

    `present` is a set of modelled heavy atom names, as `present_heavy`
    returns it. The comparison is made per dictionary piece: of 51,389
    components, 7 have a heavy-atom graph that is disconnected as defined
    and 28 more become disconnected once leaving atoms are dropped, so a
    rule demanding a single connected piece would report a complete model
    of any of those 35.

    The closure arithmetic is asserted. An absent piece that touches a
    non-empty modelled set across zero bonds raises ValueError: a connected
    dictionary piece makes that state impossible, so it indicates an error
    in this function and not a property of the model.
    """
    D, adj = dictionary_fragment(comp)
    P = present & D
    A = D - P
    assert len(P) + len(A) == len(D), (comp.code, len(P), len(A), len(D))
    assert not (P & A), comp.code
    dict_pieces = _pieces(D, adj)
    assert sum(len(p) for p in dict_pieces) == len(D), comp.code

    labels, holes = [], []
    for Dk in dict_pieces:
        Pk, Ak = P & Dk, A & Dk
        assert len(Pk) + len(Ak) == len(Dk), comp.code
        if not Ak:
            continue
        if not Pk:
            labels.append(FRAGMENT_ABSENT)
            continue
        present_pieces = _pieces(Pk, adj)
        if len(present_pieces) > 1:
            labels.append(PRESENT_DISCONNECTED)
            # The unsupported atoms are recorded so that the finding can
            # name them. The largest piece is taken as the body and every
            # smaller piece as unsupported.
            ordered = sorted(present_pieces, key=lambda s: (-len(s),
                                                            sorted(s)))
            for piece in ordered[1:]:
                holes.append(sorted(piece))
            continue
        for C in _pieces(Ak, adj):
            touch = {(x, y) for x in C for y in adj.get(x, ()) if y in Pk}
            if not touch:
                raise ValueError(
                    f"{comp.code}: the absent piece {sorted(C)} touches a "
                    f"non-empty modelled set across no bond, which a "
                    f"connected dictionary piece makes impossible")
            labels.append(OUTWARD if len(touch) == 1 else MULTI_ATTACH)

    label = next((lab for lab in _LABEL_ORDER if lab in labels), COMPLETE)
    return {"label": label, "labels": sorted(set(labels)),
            "n_defined": len(D), "n_present": len(P), "n_absent": len(A),
            "absent": sorted(A), "unsupported_atoms": holes,
            "dictionary_pieces": len(dict_pieces),
            "names_not_in_dictionary": sorted(present - D)}


def reduced_coordinate_chains(ctx: Context) -> dict:
    """auth chain name -> the coordinate-model type the file declares for it.

    `_pdbx_coordinate_model` is how a deposition declares that a chain is a
    backbone trace rather than a full model. Its `asym_id` is a label asym
    id, while a gemmi chain is named by its auth asym id, so the two are
    mapped through `_atom_site` rather than compared as strings. On 1NKW a
    string comparison resolves 23 of the 29 declared ids and the mapping
    resolves all 29.

    `unmatched` names any declared asym id that no atom carries. That is a
    fact about the file, so it is kept in the result rather than dropped.
    """
    out = {"by_auth_chain": {}, "declared": 0, "unmatched": []}
    if ctx.cif is None:
        return out
    rows = ctx.cif.table("_pdbx_coordinate_model", ["asym_id", "type"])
    if not rows:
        return out
    label = ctx.cif.column("_atom_site", "label_asym_id")
    auth = ctx.cif.column("_atom_site", "auth_asym_id")
    l2a: dict = {}
    if label and auth and len(label) == len(auth):
        for lab, au in zip(label, auth):
            l2a.setdefault(lab, au)
    out["declared"] = len(rows)
    for r in rows:
        lab = (r.get("asym_id") or "").strip()
        typ = (r.get("type") or "").strip()
        if lab in l2a:
            out["by_auth_chain"].setdefault(l2a[lab], typ)
        else:
            out["unmatched"].append(lab)
    return out


# The dictionary is a declared requirement, so the registry reports its
# absence in the same words, and with the same remedy, as every other unmet
# requirement.
@check("entity.atom_connectivity", requires=("cif", "ccd"))
def atom_connectivity(ctx: Context) -> list[Finding]:
    """Is every modelled heavy atom bonded to something.

    The comparison is this model's atom names against the Chemical
    Component Dictionary's own bond graph for the component, per residue
    and per alternative conformation. A finding says that a heavy atom is
    modelled with no bonded path, through the atoms modelled in its own
    conformation, to the rest of its dictionary fragment.

    This is not a completeness check and it reports no count of absent
    atoms: an unmodelled side-chain tail, an unmodelled fragment, and a
    ring truncated at its first atom are all ordinary and produce no
    finding. The archive enumerates absent atoms in
    `_pdbx_unobs_or_zero_occ_atoms` and flags none of them, and its
    validation report carries no completeness metric, so this reports at
    WARNING and never at BLOCKER.

    Not detected: a single absent ring atom. A ring has two paths, so the
    remainder stays connected.

    ON NOTHING: SILENT. There are four empty states and none of them is a
    disconnection: a model with no residues, so nothing was compared; a
    residue with no modelled heavy atom, which is a wholly absent
    fragment; a component the dictionary copy does not define, so no atom
    list exists to compare against; and a component defining one heavy
    atom or no bonds, where connectivity carries no information.

    Coverage is reported separately. The count of residues whose component
    could not be resolved in the dictionary is reported beside the count
    checked, at UNCHECKED, because a code absent from the copy in use may
    still be defined by the archive.
    """
    if ctx.st is None:
        return [Finding(
            "entity.atom_connectivity", UNCHECKED,
            "did not run: the coordinate model could not be read, so no "
            "atom was compared against the dictionary",
            measured=False,
            evidence="No conclusion about the model's connectivity should "
                     "be drawn from the absence of a finding here.",
            fix="See the format checks for why the model did not parse.",
            where=ctx.model_path)]
    from ..ligand import ccd as _ccdmod
    try:
        ccd = _ccdmod.shared()
    except _ccdmod.CCDNotFound as e:
        return [Finding(
            "entity.atom_connectivity", UNCHECKED,
            "did not run: no local Chemical Component Dictionary, so no "
            "atom was compared against the connectivity of its component",
            measured=False,
            evidence=f"{e} No conclusion about the model's connectivity "
                     f"should be drawn from the absence of a finding here.",
            fix="CCP4 ships the dictionary as "
                "$CCP4/share/libcifpp/components.cif. Source CCP4, set "
                "$DEPVERDICT_CCD to a components.cif, or run "
                f"{_ccdmod.fetch_command()}.",
            where=ctx.model_path)]

    reduced = reduced_coordinate_chains(ctx)
    n_conf = 0
    unresolved: dict = {}
    hits, in_reduced = [], 0
    for ch in ctx.st[0]:
        declared = reduced["by_auth_chain"].get(ch.name, "")
        for res in ch:
            code = res.name.strip().upper()
            if code in _SOLVENT:
                continue
            comp = ccd.get(code)
            for alt in conformations(res):
                if comp is None:
                    # A component absent from the dictionary copy is
                    # counted as unmeasured and named, so the coverage
                    # figure states what was not compared.
                    unresolved[code] = unresolved.get(code, 0) + 1
                    continue
                n_conf += 1
                got = classify_absence(comp, present_heavy(res, alt))
                if got["label"] != PRESENT_DISCONNECTED:
                    continue
                if declared:
                    # The file itself declares this chain as a reduced
                    # coordinate model, so every absence in it is already
                    # declared and no atom in it is unexplained.
                    in_reduced += 1
                    continue
                hits.append({
                    "where": f"{ch.name}/{res.seqid.num}"
                             f"{(res.seqid.icode or '').strip()}"
                             f"{(':' + alt) if alt else ''}",
                    "comp": code,
                    "unsupported": [n for piece in got["unsupported_atoms"]
                                    for n in piece],
                    "absent": got["absent"]})

    out: list[Finding] = []
    coverage = (f"{n_conf} residue-conformation(s) compared against "
                f"dictionary connectivity")
    if unresolved:
        n = sum(unresolved.values())
        out.append(Finding(
            "entity.atom_connectivity", UNCHECKED,
            f"{n} residue-conformation(s) could not be compared: "
            f"{len(unresolved)} component code(s) are not in the "
            f"dictionary copy in use",
            measured=False,
            evidence=f"{', '.join(f'{k} x{v}' for k, v in sorted(unresolved.items()))}. "
                     f"The copy consulted is {ccd.path}, and a component "
                     f"released after it was built is indistinguishable "
                     f"here from one that was never defined. {coverage}, "
                     f"and these were not.",
            fix=(f"Update the dictionary copy "
                 f"({_ccdmod.fetch_command(refresh=True)}) and run again. "
                 f"Until then the connectivity of these residues is "
                 f"unknown rather than correct."),
            where=ctx.model_path))
    if hits:
        shown = hits[:8]
        out.append(Finding(
            "entity.atom_connectivity", WARNING,
            f"{len(hits)} residue-conformation(s) model a heavy atom with "
            f"nothing bonded to it",
            measured=True,
            basis="modelled atom names against the component's own bond "
                  "graph in the Chemical Component Dictionary",
            evidence="; ".join(
                f"{h['where']} {h['comp']}: "
                f"{'+'.join(h['unsupported'])} bonded to nothing "
                f"(absent: {', '.join(h['absent'])})" for h in shown)
            + (f"; and {len(hits) - len(shown)} more" if len(hits) > len(shown)
               else "")
            + f". {coverage}"
            + (f", {in_reduced} not reported because the file declares "
               f"their chain as a reduced coordinate model" if in_reduced
               else "")
            + ". A truncation removes an outward branch and leaves the "
              "modelled atoms connected, so it is not reported; this is "
              "an interior atom with no modelled neighbour.",
            fix="Either model the absent atom that would hold it, or "
                "remove the atom it fails to support. The archive "
                "publishes no criterion for this and its validation "
                "report carries no completeness metric, so the bar here "
                "is that an atom bonded to nothing is not a possible "
                "molecule rather than that OneDep will refuse the file.",
            where=ctx.model_path))
    return out


# ---------------------------------------------------------------------------
# Chain connectivity: the sequence says these two residues are bonded
# ---------------------------------------------------------------------------
#
# This differs from a chain-break report. Every structure has disordered
# regions, and the residues flanking one are not consecutive in the declared
# sequence: the unmodelled residues are still positions in it. Adjacency
# therefore comes from the file's own ordinal into its declared sequence and
# never from author numbering. Taking adjacency from the order residues
# happen to sit in a coordinate chain reports 310 pairs across 71 of 200
# correct released entries; taking it from consecutive author numbering
# misses 219 real peptide bonds in the same cohort and reports one ligand
# numbered inside a polymer's author chain at 23.75 Angstrom.
#
# A finding asserts an internal contradiction in the file: the declared
# sequence says these two residues are bonded and the coordinates say they
# are not. It asserts nothing about bond quality, which the archive's own
# `bond-outlier` with `link="yes"` covers, and nothing about a numbering
# gap.

#: The two atoms that form the inter-residue bond of each polymer kind the
#: archive declares in `_entity_poly.type`, by name, as (atom of the
#: earlier position, atom of the later one). A type absent from this table
#: is reported as unmeasurable rather than measured against the wrong
#: atoms.
LINK_ATOMS = {
    "polypeptide(l)": ("C", "N"),
    "polypeptide(d)": ("C", "N"),
    "peptide nucleic acid": ("C", "N"),
    "cyclic-pseudo-peptide": ("C", "N"),
    "polydeoxyribonucleotide": ("O3'", "P"),
    "polyribonucleotide": ("O3'", "P"),
    "polydeoxyribonucleotide/polyribonucleotide hybrid": ("O3'", "P"),
}

#: Polymer kinds with no inter-residue bond this check can name. A branched
#: polysaccharide's linkage is declared per instance in `_struct_conn`, not
#: by a fixed pair of atom names.
LINK_ATOMS_UNDEFINED = {"polysaccharide(d)", "polysaccharide(l)", "other"}

#: Which link atom pairs carry a bar. The peptide constant is derived from
#: this package's own cohort and lives in `depverdict.geometry.link`; it is
#: imported rather than restated so the two cannot disagree. No bar is
#: defined for the nucleic O3'-P bond in this package, so that arm is
#: measured and reported and not classified.
CLASSIFIED_LINKS = {("C", "N")}

MEASURED = "measured"
NO_LINK_ATOM_TABLE = "no_link_atoms_for_this_polymer_type"
LINK_ATOM_ABSENT = "link_atom_not_modelled"
NO_ALTLOC_PAIR = "no_compatible_altloc_pair"
NOT_CLASSIFIED = "measured_but_no_bar_exists_for_this_link"


def _atom_site_map(ctx: Context, key: str, value: str) -> dict:
    """First value of `value` seen for each distinct `key`, from _atom_site."""
    k = ctx.cif.column("_atom_site", key)
    v = ctx.cif.column("_atom_site", value)
    out: dict = {}
    if k and v and len(k) == len(v):
        for a, b in zip(k, v):
            out.setdefault(a.strip(), b.strip())
    return out


def _entity_poly_types(ctx: Context) -> dict:
    """entity_id -> the polymer kind the file declares, lowercased."""
    return {r["entity_id"].strip(): r["type"].strip().lower()
            for r in ctx.cif.table("_entity_poly", ["entity_id", "type"])
            if r.get("entity_id")}


def _entity_poly_seq_lengths(ctx: Context) -> dict:
    """entity_id -> how many positions its declared sequence has."""
    out: dict = {}
    for e in ctx.cif.column("_entity_poly_seq", "entity_id"):
        e = e.strip()
        out[e] = out.get(e, 0) + 1
    return out


def _pairs_by_ordinal(residues: list) -> list:
    """Pairs of residues whose ordinals differ by exactly one.

    `residues` is a list of (ordinal, residue). Adjacency is the ordinal
    and nothing else: this function reads no author number, no insertion
    code and no position in the coordinate chain, which
    `tests/test_chain_connectivity.py` asserts from the source. One ordinal
    may hold several residues (microheterogeneity), so every combination
    is returned and the caller keeps the closest.
    """
    by_ord: dict = {}
    for ordinal, res in residues:
        by_ord.setdefault(ordinal, []).append(res)
    out = []
    for ordinal in sorted(by_ord):
        if (ordinal + 1) not in by_ord:
            continue
        out.append((ordinal, by_ord[ordinal], by_ord[ordinal + 1]))
    return out


def _named(res, name: str) -> list:
    """Every atom of `res` carrying exactly this name, with its altloc.

    By name, never by element: `N` is the backbone amide and `NZ`, `ND1`
    and `NE2` are side-chain nitrogens, and an element match takes
    whichever comes first.
    """
    return [(_altloc(a), a) for a in res if a.name.strip() == name]


def _compatible(a1: str, a2: str) -> bool:
    """Can these two altlocs belong to one conformer of the pair?"""
    return a1 == "" or a2 == "" or a1 == a2


def _link_separation(r1, r2, n1: str, n2: str) -> dict:
    """Separation of the two named link atoms, over compatible altlocs.

    The returned state says which of three cases applies: measured, a link
    atom is not modelled, or no pair of altlocs can belong to one
    conformer. An atom that is not found is reported as such, not skipped.
    """
    A, B = _named(r1, n1), _named(r2, n2)
    if not A or not B:
        absent = ([n1] if not A else []) + ([n2] if not B else [])
        return {"state": LINK_ATOM_ABSENT, "absent": absent, "dist": None}
    pairs = [(x, y, a.pos.dist(b.pos))
             for x, a in A for y, b in B if _compatible(x, y)]
    if not pairs:
        every = sorted((a.pos.dist(b.pos), x, y)
                       for x, a in A for y, b in B)
        return {"state": NO_ALTLOC_PAIR, "dist": None,
                "closest_incompatible": round(every[0][0], 4),
                "altlocs": [sorted({x for x, _ in A}),
                            sorted({y for y, _ in B})]}
    pairs.sort(key=lambda t: t[2])
    return {"state": MEASURED, "dist": pairs[0][2],
            "altloc_pair": [pairs[0][0], pairs[0][1]],
            "n_compatible_pairs": len(pairs)}


def _looks_like_polymer(res) -> bool:
    """Is this residue an amino acid or a nucleotide, by gemmi's own table.

    `measure_polymer_links` uses it to choose between the two empty inputs:
    a file that declares no polymer entity and contains none is SILENT, and
    one that contains polymer residues and declares none is UNCHECKED.
    `seqres_vs_modelled` uses it to count a modified residue written as
    HETATM as part of its chain.
    """
    info = gemmi.find_tabulated_residue(res.name)
    return bool(info and (info.is_amino_acid() or info.is_nucleic_acid()))


def _res_label(res) -> str:
    return (f"{res.name}{res.seqid.num}"
            f"{(res.seqid.icode or '').strip()}")


def measure_polymer_links(ctx: Context) -> dict:
    """Every declared-consecutive polymer pair, measured at its link atoms.

    The record this returns is what `chain_connectivity` renders and what
    `bench/measure_criteria_checks_cohort.py` tabulates, so the check and
    the cohort figure come from one computation.

    Adjacency is read from `_atom_site.label_seq_id`, which is the file's
    own ordinal into `_entity_poly_seq`. `_pdbx_poly_seq_scheme` carries
    the same information and is present in 200 of 200 released entries and
    0 of 6 real refinement outputs, so it is not relied on: a check built
    on it could not run on a depositor's file.
    """
    rec = {"verdict": "UNCHECKED", "why": "", "pairs": 0,
           "states": {}, "findings": [], "peptide_measured": 0,
           "peptide_min": None, "peptide_max": None,
           "nucleic_measured": 0, "closure_violations": [],
           "polymer_residues": 0, "residues_without_ordinal": 0,
           "entity_types": [], "bar_A": None}
    if ctx.st is None or ctx.cif is None:
        rec["why"] = ("the coordinate model or its mmCIF categories could "
                      "not be read")
        return rec
    from ..geometry.link import C_N_BONDED_MAX, C_N_BONDED_MIN
    rec["bar_A"] = [C_N_BONDED_MIN, C_N_BONDED_MAX]

    types = _entity_poly_types(ctx)
    asym_to_entity = _atom_site_map(ctx, "label_asym_id", "label_entity_id")
    seq_len = _entity_poly_seq_lengths(ctx)
    rec["entity_types"] = sorted(set(types.values()))

    # The number of polymer residues is taken from gemmi's tabulated
    # residue table, so the decision between the two empty inputs below
    # does not rest on a name list maintained in this module.
    rec["polymer_like_residues"] = sum(
        1 for ch in ctx.st[0] for r in ch if _looks_like_polymer(r))

    # The two empty inputs are different states.
    if not types:
        if not rec["polymer_like_residues"]:
            # SILENT. A small-molecule-only deposition asserts no bond
            # between polymer positions, so there is nothing to compare.
            rec.update(verdict="NO_POLYMER_DECLARED", why=(
                "`_entity_poly` is absent and no modelled residue is an "
                "amino acid or a nucleotide, so the file asserts no bond "
                "between polymer positions"))
            return rec
        # NOT A PASS. The residues are present and the declaration that
        # says which of them are consecutive is absent, which describes
        # the file rather than its coordinates. REFMAC writes
        # `_entity_poly_seq` without `_entity_poly`, so this is the
        # ordinary state of a refinement output.
        rec.update(verdict="UNCHECKED", why=(
            f"`_entity_poly` is absent, so the file does not declare "
            f"which chains are polymers or of what kind, while "
            f"{rec['polymer_like_residues']} modelled residue(s) are an "
            f"amino acid or a nucleotide"))
        return rec

    # Residues that belong to a declared polymer entity, by label asym id.
    by_asym: dict = {}
    for ch in ctx.st[0]:
        for res in ch:
            asym = (res.subchain or "").strip()
            ent = asym_to_entity.get(asym, "")
            if ent not in types:
                continue
            rec["polymer_residues"] += 1
            if res.label_seq is None:
                rec["residues_without_ordinal"] += 1
                continue
            by_asym.setdefault(asym, []).append(
                (int(res.label_seq), (res, ch.name)))
    if not rec["polymer_residues"]:
        rec.update(verdict="NO_POLYMER_MODELLED", why=(
            f"the file declares {len(types)} polymer entity(ies) and no "
            f"modelled residue belongs to one"))
        return rec
    if not by_asym:
        rec.update(verdict="UNCHECKED", why=(
            f"no polymer residue carries `_atom_site.label_seq_id`, so no "
            f"residue can be placed in the declared sequence "
            f"({rec['polymer_residues']} polymer residues read)"))
        return rec

    # Closure constraint: every ordinal must lie inside the declared
    # sequence of its own entity. A violation means the file's own
    # declarations disagree, so the comparison has no basis and the verdict
    # is UNCHECKED rather than a finding against the coordinates.
    for asym, rs in sorted(by_asym.items()):
        ent = asym_to_entity.get(asym, "")
        n = seq_len.get(ent, 0)
        if not n:
            rec["closure_violations"].append(
                {"asym": asym, "entity": ent,
                 "why": "the entity has no `_entity_poly_seq` rows"})
            continue
        lo, hi = min(o for o, _ in rs), max(o for o, _ in rs)
        if hi > n or lo < 1:
            rec["closure_violations"].append(
                {"asym": asym, "entity": ent,
                 "why": f"ordinals run {lo} to {hi} against {n} declared "
                        f"positions"})
    if rec["closure_violations"]:
        rec.update(verdict="UNCHECKED", why=(
            "the file's own ordinals and its declared sequence lengths "
            "disagree, so what it asserts to be consecutive cannot be "
            "established"))
        return rec

    states: dict = {}
    dists = []
    for asym, rs in sorted(by_asym.items()):
        etype = types.get(asym_to_entity.get(asym, ""), "")
        n1, n2 = LINK_ATOMS.get(etype, (None, None))
        for ordinal, first, second in _pairs_by_ordinal(rs):
            rec["pairs"] += 1
            if n1 is None:
                states[NO_LINK_ATOM_TABLE] = \
                    states.get(NO_LINK_ATOM_TABLE, 0) + 1
                continue
            best = None
            for r1, chain_name in first:
                for r2, _c2 in second:
                    got = _link_separation(r1, r2, n1, n2)
                    if got["state"] != MEASURED:
                        if best is None:
                            best = dict(got, r1=r1, r2=r2,
                                        chain=chain_name)
                        continue
                    if best is None or best.get("dist") is None \
                            or got["dist"] < best["dist"]:
                        best = dict(got, r1=r1, r2=r2,
                                    chain=chain_name)
            if best is None or best["state"] != MEASURED:
                st = best["state"] if best else LINK_ATOM_ABSENT
                states[st] = states.get(st, 0) + 1
                continue
            if (n1, n2) not in CLASSIFIED_LINKS:
                states[NOT_CLASSIFIED] = states.get(NOT_CLASSIFIED, 0) + 1
                rec["nucleic_measured"] += 1
                continue
            states[MEASURED] = states.get(MEASURED, 0) + 1
            dists.append(best["dist"])
            if best["dist"] > C_N_BONDED_MAX or best["dist"] < C_N_BONDED_MIN:
                rec["findings"].append({
                    "asym": asym, "ordinal": ordinal,
                    "chain": best["chain"],
                    "first": _res_label(best["r1"]),
                    "second": _res_label(best["r2"]),
                    "atoms": [n1, n2],
                    "dist": round(best["dist"], 4),
                    "altloc_pair": best.get("altloc_pair"),
                    "author_numbering_delta":
                        best["r2"].seqid.num - best["r1"].seqid.num})
    rec.update(verdict="MEASURED", states=states,
               peptide_measured=len(dists),
               peptide_min=round(min(dists), 4) if dists else None,
               peptide_max=round(max(dists), 4) if dists else None)
    return rec


@check("entity.chain_connectivity", requires=("cif",))
def chain_connectivity(ctx: Context) -> list[Finding]:
    """Do the residues the sequence declares consecutive carry their bond.

    For every pair of residues the file itself places at consecutive
    positions of one polymer entity, with both positions modelled and
    nothing unmodelled between them, the two named atoms that form that
    polymer's inter-residue bond must be present and at a covalent
    separation.

    The bar is empirical and specific to this package. The archive
    publishes none: section 5.8 of the X-ray validation report help is two
    lines, "Polymer linkage issues / Any chain breaks are identified in
    this section", and the report schema declares no element for a chain
    break. `C_N_BONDED_MAX` sits in a gap in the cohort's own
    distribution, which runs 1.0414 to 1.6252 Angstrom with no observation
    between 1.6252 and 1.8006, so any value inside that band gives the
    same answer on all 132,407 measured pairs.

    ON NOTHING, two declarations, because there are two different empty
    inputs.

    SILENT where the file declares no polymer entity and no modelled
    residue is an amino acid or a nucleotide. A small-molecule-only
    deposition asserts no bond between polymer positions, so there is
    nothing to compare.

    NOT A PASS, as UNCHECKED with the counts, where polymer residues exist
    and sequence adjacency cannot be established: no `_entity_poly`, no
    `label_seq_id`, or the file's own ordinals and declared sequence
    lengths disagree. Nothing was compared, so nothing was established.
    This is the ordinary state of a refinement output.
    """
    rec = measure_polymer_links(ctx)
    name = "entity.chain_connectivity"
    v = rec["verdict"]

    if v == "NO_POLYMER_DECLARED" or v == "NO_POLYMER_MODELLED":
        # SILENT. A small-molecule-only deposition asserts no bond between
        # polymer positions, so there is nothing to compare.
        return []
    if v != "MEASURED":
        return [Finding(
            name, UNCHECKED,
            f"did not run: {rec['why']}",
            measured=False,
            evidence=(f"{rec['polymer_residues']} polymer residue(s) read, "
                      f"{rec['residues_without_ordinal']} of them without "
                      f"an ordinal into the declared sequence. "
                      + (f"{len(rec['closure_violations'])} closure "
                         f"violation(s): "
                         + "; ".join(f"{c['asym']}: {c['why']}"
                                     for c in rec["closure_violations"][:4])
                         + ". " if rec["closure_violations"] else "")
                      + "Nothing was compared, so no conclusion about the "
                        "polymer's linkage follows from the absence of a "
                        "finding here."),
            fix=("A PDB-format model carries no `label_seq_id`. Write the "
                 "model as PDBx/mmCIF from the refinement program, which "
                 "supplies both it and `_entity_poly`."),
            where=ctx.model_path)]

    st = rec["states"]
    coverage = (f"{rec['pairs']} declared-consecutive pair(s), "
                f"{st.get(MEASURED, 0)} measured against the bar")
    # A pair measured with no bar is counted separately from a pair that
    # could not be measured, so the finding states how many of each.
    unmeasured = {k: n for k, n in st.items()
                  if k not in (MEASURED, NOT_CLASSIFIED)}
    unclassified = st.get(NOT_CLASSIFIED, 0)
    unapplied = dict(unmeasured)
    if unclassified:
        unapplied[NOT_CLASSIFIED] = unclassified
    out: list[Finding] = []

    if rec["findings"]:
        shown = rec["findings"][:6]
        lo, hi = rec["bar_A"]
        out.append(Finding(
            name, BLOCKER,
            f"{len(rec['findings'])} pair(s) the declared sequence places "
            f"next to each other are not bonded in the coordinates",
            measured=True,
            basis=f"separation of the named link atoms against "
                  f"{lo} to {hi} Angstrom",
            evidence="; ".join(
                f"{f['chain']} {f['first']} to {f['second']} "
                f"({'-'.join(f['atoms'])}) at {f['dist']} A, ordinals "
                f"{f['ordinal']} and {f['ordinal'] + 1}" for f in shown)
            + (f"; and {len(rec['findings']) - len(shown)} more"
               if len(rec["findings"]) > len(shown) else "")
            + f". {coverage}. Adjacency is the file's own ordinal into "
              f"`_entity_poly_seq`, so a pair flanking an unmodelled "
              f"region is not asked about. The archive publishes no "
              f"criterion for this and the bar is this package's own, "
              f"derived from 200 released entries.",
            fix="The file contradicts itself: its declared sequence says "
                "these residues are bonded and its coordinates say they "
                "are not. Either the sequence declaration is wrong, which "
                "is usually a position left in `_entity_poly_seq` that "
                "was never modelled, or the coordinates are. Fix the one "
                "that is wrong before deposition; OneDep derives the "
                "linkage from the same two declarations.",
            where=ctx.model_path))

    if unapplied:
        out.append(Finding(
            name, UNCHECKED,
            f"{sum(unapplied.values())} declared-consecutive pair(s) carry "
            f"no verdict: {sum(unmeasured.values())} could not be measured"
            + (f" and {unclassified} were measured with no bar for that "
               f"link" if unclassified else ""),
            measured=False,
            evidence="; ".join(f"{k}: {n}" for k, n in sorted(unapplied.items()))
            + f". {coverage}. A pair whose link atom is not modelled is a "
              f"reduced-atom model of that residue, which the archive's "
              f"own report counts in its `Trace` column rather than "
              f"flagging"
            + (f". The {rec['nucleic_measured']} nucleic O3'-P pair(s) "
               f"were measured and are NOT classified, because no bar for "
               f"that bond is derived in this package and none is "
               f"invented here" if rec["nucleic_measured"] else "")
            + ".",
            fix="Nothing to fix where the residues are deliberately "
                "modelled as a backbone trace. The count is reported so "
                "the result is bounded both ways rather than the "
                "optimistic end being reported as the answer.",
            where=ctx.model_path))
    return out
