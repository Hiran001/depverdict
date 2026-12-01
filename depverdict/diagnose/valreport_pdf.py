# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Read the per-residue outlier lists from a wwPDB validation report PDF.

A PDF reader exists beside the XML one because OneDep returns both, and the
PDF is the document a depositor reads and keeps. A workflow that consumes
only the XML asks for the file that is less often retained.

The declared counts are the control on a fragile format. The report states
the size of each list before printing it: "All (18) residues with a
non-rotameric sidechain are listed below". Every list is parsed and compared
against the number the document itself gives, and a disagreement refuses the
file rather than returning a short list, because a partial list cannot be
told from a complete one once it is returned.

On a missing tool: NOT A PASS. Text extraction needs `pdftotext`. Where it is
absent the reader raises, rather than returning an empty set of outliers
that would read as a clean report.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

# Each entry: (regex finding the declaration and its count, row pattern,
# field names). The declaration's count is the control for the rows.
#
# Except for the planarity row, whose final field is a group name, the
# patterns are not anchored at the line end. A preliminary report carries a
# diagonal "Preliminary Full wwPDB X-ray Structure Validation Report"
# watermark, and text extraction scatters its characters into the table rows
# as short tokens: an RSRZ row can read "1 D 12 ALA 2.5     cr". An anchored
# pattern would reject that row, and the declared-count control would then
# refuse the file. The fields are matched where they stand and whatever
# follows them is ignored.
DECLARED = {
    "ramachandran": (
        r"All \((\d+)\) Ramachandran outliers are listed below",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\b",
        ("mol", "chain", "resnum", "resname")),
    "rotamer": (
        r"All \((\d+)\) residues with a non-rotameric sidechain are listed",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\b",
        ("mol", "chain", "resnum", "resname")),
    # Standard geometry is listed per residue, in the same declared-count
    # form as the rest: a report carrying these prints "All (7) bond length
    # outliers are listed below" and then one row per outlier. Each row names
    # the atoms and the Z, so that the report, rather than a dictionary,
    # selects the targets a correction addresses. These are the classes the
    # correction operations of this package act on.
    "bond": (
        r"All \((\d+)\) bond length outliers are listed below",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\s+"
        r"(\S+-\S+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
        ("mol", "chain", "resnum", "resname", "atoms", "z", "observed",
         "ideal")),
    "angle": (
        r"All \((\d+)\) bond angle outliers are listed below",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\s+"
        r"(\S+-\S+-\S+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
        r"(-?\d+\.\d+)",
        ("mol", "chain", "resnum", "resname", "atoms", "z", "observed",
         "ideal")),
    "planarity": (
        r"All \((\d+)\) planarity outliers are listed below",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\s+"
        r"(\S+)\s*$",
        ("mol", "chain", "resnum", "resname", "group")),
    "rsrz": (
        r"All \((\d+)\) RSRZ outliers are listed below",
        r"^\s*(\d+)\s+(\S+)\s+(-?\d+[A-Za-z]?)\s+([A-Z][A-Z0-9]{1,4})\s+"
        r"(-?\d+\.\d+)",
        ("mol", "chain", "resnum", "resname", "rsrz")),
}

# A close contact names two atoms rather than one residue. Its two numbers
# can wrap to the following line, so the row is matched against the line
# joined with the one after it.
CONTACT_DECL = (r"All \((\d+)\) close contacts within the same asymmetric "
                r"unit are listed below")
#: A residue number, with an optional insertion-code letter and an optional
#: alternate conformation indicator in square brackets, which a report
#: writes as `217[A]`, so that a row involving an alternate conformer is
#: matched.
RESNUM = r"-?\d+[A-Za-z]?(?:\[[A-Za-z0-9]\])?"
CONTACT_ROW = (rf"(\d+):(\S+?):({RESNUM}):([A-Z][A-Z0-9]{{1,4}}):(\S+)\s+"
               rf"(\d+):(\S+?):({RESNUM}):([A-Z][A-Z0-9]{{1,4}}):(\S+)"
               r"(?:\s+\S{1,3})?\s+(\d+\.\d+)\s+(\d+\.\d+)")


class ReportUnreadable(RuntimeError):
    """The report could not be read, or could not be read completely."""


def to_text(pdf: str) -> str:
    exe = shutil.which("pdftotext")
    if exe is None:
        raise ReportUnreadable(
            "pdftotext is not on PATH, so the validation report could not be "
            "read and NO outlier was extracted. This is not a finding that "
            "the report lists none. Install poppler-utils, or supply the "
            "validation report XML instead.")
    r = subprocess.run([exe, "-layout", str(pdf), "-"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise ReportUnreadable(
            f"pdftotext could not extract text from {pdf} (exit "
            f"{r.returncode}). No outlier was extracted.")
    return r.stdout


#: Any line that opens one of the report's listings. A table is bounded by
#: the next one of these, because several tables share a row shape: the
#: Ramachandran and rotamer listings are both "Mol Chain Res Type". The
#: bound keeps a short list from taking rows of the table after it and
#: reaching its declared count with another list's data, which the
#: declared-count control alone would not detect.
ANY_DECLARATION = re.compile(r"All \(\d+\) .{0,80}listed below")


def declares(lines: list, i: int) -> bool:
    """Whether a declaration starts at line `i`, wrapped or not.

    Text extraction can break a declaration across a line: `All (5) such`
    at the end of one line and `sidechains are listed below:` on the next.
    A pattern applied line by line does not match that, and the scan for
    one section's rows would then run on into the following table.

    The join is to the next line only, as for a row continuation. A
    declaration spanning three lines is not matched.
    """
    if i >= len(lines):
        return False
    if ANY_DECLARATION.search(lines[i]):
        return True
    if i + 1 < len(lines):
        if ANY_DECLARATION.search(lines[i + 1]):
            return False
        joined = lines[i].rstrip() + " " + lines[i + 1].lstrip()
        return bool(ANY_DECLARATION.search(joined))
    return False


def _rows_after(lines: list, start: int, pattern: str, fields: tuple,
                want: int) -> list:
    """Rows matching `pattern` in the section that follows line `start`.

    Returns `(rows, extra, dupes)`: at most `want` distinct rows, the number
    of rows past `want` that repeat none of those, and the number of rows
    that repeat one of them.

    The report interleaves a diagonal watermark, which text extraction drops
    into the table as short lines, and breaks a long list across pages with
    a running header. Neither matches a row pattern, so both are skipped.
    The section ends at the next declaration rather than at a blank line or
    a heading, both of which occur inside a list.
    """
    out, rx = [], re.compile(pattern)
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if declares(lines, j):
            end = j
            break
    rest = lines[start + 1:end]
    # Rows past the declared count are counted. The scan runs to the end
    # of the section rather than stopping at `want`, and the surplus is
    # returned beside the rows, so that a list carrying more rows than it
    # declares is reported as LONG and does not read as agreeing.
    extra = 0
    dupes = 0
    for n, line in enumerate(rest):
        # A line is joined with the next one only as a continuation. A row
        # whose trailing numbers wrapped matches nothing on its own, and
        # without the join it would fail the declared-count control for a
        # layout accident. The join is made only when neither line matches
        # alone: where the next line is a complete row it is read on its
        # own pass, and joining to it would read that row twice.
        nxt = rest[n + 1] if n + 1 < len(rest) else ""
        m = rx.search(line)
        if m is None and not rx.search(nxt):
            m = rx.search(line + " " + nxt)
        if m:
            row = dict(zip(fields, m.groups()))
            if row in out:
                # A duplicate is counted. A repeated row belongs to
                # neither the rows nor the surplus, so its count is
                # returned separately and a class that reads SHORT
                # because of one carries the reason.
                dupes += 1
                continue
            if len(out) >= want:
                extra += 1
                continue
            out.append(row)
    return out, extra, dupes


#: A planarity row can name more than one group, and the declared count of
#: the report counts groups rather than rows. A row reading
#: `G 80 GLU Mainchain,Peptide` is two outliers, so a report can declare 12
#: and print 11 rows holding 12 groups; counting rows would refuse it as a
#: short read. Each group becomes its own flag, which is also what the
#: triage needs: two distinct planarity problems at one residue are two
#: flags.
def _expand_groups(name: str, rows: list) -> tuple[list, int]:
    if name != "planarity":
        return rows, 0
    out, split = [], 0
    for r in rows:
        groups = [g.strip() for g in str(r.get("group", "")).split(",")
                  if g.strip()]
        if len(groups) <= 1:
            out.append(r)
            continue
        split += 1
        for g in groups:
            copy = dict(r)
            copy["group"] = g
            copy["group_listed_with"] = r["group"]
            out.append(copy)
    return out, split


def _find_declaration(lines: list, decl: str):
    """(index, count) for a declaration, or None if it is not there.

    The index is the line the declaration ends on, so that the row scan,
    which begins on the following line, starts after the whole of a
    wrapped declaration.

    A declaration wrapped across a line break is found by a second pass
    over each pair of adjacent lines, joined, so that its class is not
    recorded as having no declaration and its list left without a count
    control. That pass runs only when no single line carries the
    declaration, so an unwrapped report takes the first path.

    One finder serves every list, the close contacts included, whose
    declaration is the longest of the seven and the likeliest to wrap.
    """
    for i, line in enumerate(lines):
        m = re.search(decl, line)
        if m:
            return i, int(m.group(1))
    for i in range(len(lines) - 1):
        joined = " ".join((lines[i] + " " + lines[i + 1]).split())
        m = re.search(decl, joined)
        if m:
            return i + 1, int(m.group(1))
    return None


def outliers(pdf: str, *, allow_unreconciled: bool = False) -> dict:
    """Every per-residue outlier list the report prints, with its control.

    Raises `ReportUnreadable` when a list does not reconcile against the
    count the report declares for it. With `allow_unreconciled` the lists
    are returned and the unreconciled classes are named in the result.
    """
    text = to_text(pdf)
    lines = text.splitlines()
    found, accounting = {}, {}

    for name, (decl, row, fields) in DECLARED.items():
        hit = _find_declaration(lines, decl)
        if hit is None:
            # Absent is not zero. A report with no outliers of a kind says
            # so in its summary, so a declaration that is not found is
            # recorded as such and may be one this reader did not locate.
            accounting[name] = {"declared": None, "parsed": 0,
                                "state": "no declaration found"}
            continue
        i, want = hit
        rows, extra, dupes = _rows_after(lines, i, row, fields, want)
        rows, split = _expand_groups(name, rows)
        state = ("ok" if len(rows) == want and not extra
                 else "SHORT" if len(rows) < want else "LONG")
        accounting[name] = {"declared": want, "parsed": len(rows),
                            "rows_past_the_declared_count": extra,
                            "duplicate_rows": dupes,
                            "state": state}
        if split:
            accounting[name]["rows_naming_more_than_one_group"] = split
        found[name] = rows

    # The same finder as the lists above, so that a wrapped close-contact
    # declaration is found by the joined pass.
    hit = _find_declaration(lines, CONTACT_DECL)
    if hit is None:
        accounting["clash"] = {"declared": None, "parsed": 0,
                               "state": "no declaration found"}
    else:
        i, want = hit
        rows, extra, dupes = _rows_after(
            lines, i, CONTACT_ROW,
            ("mol1", "chain1", "resnum1", "resname1", "atom1",
             "mol2", "chain2", "resnum2", "resname2", "atom2",
             "distance", "overlap"), want)
        accounting["clash"] = {
            "declared": want, "parsed": len(rows),
            "rows_past_the_declared_count": extra,
            "duplicate_rows": dupes,
            "state": ("ok" if len(rows) == want and not extra
                      else "SHORT" if len(rows) < want else "LONG")}
        found["clash"] = rows

    # A read is unreconciled in either direction. SHORT understates the
    # list, and LONG would truncate it to the declared count. Both refuse,
    # as does a list holding a duplicate row.
    unreconciled = []
    for k, v in accounting.items():
        if v["state"] == "SHORT":
            unreconciled.append(
                f"{k}: the report declares {v['declared']} and this reader "
                f"found {v['parsed']}, so the list would be SHORT")
        elif v["state"] == "LONG":
            _extra = v.get("rows_past_the_declared_count", 0)
            unreconciled.append(
                f"{k}: the report declares {v['declared']} and this reader "
                f"found {v['parsed'] + _extra}, which is {_extra} past the "
                f"declared count, so the list would be TRUNCATED to the "
                f"declaration and {_extra} position(s) would go unreported")
        elif v.get("duplicate_rows"):
            unreconciled.append(
                f"{k}: the report declares {v['declared']} and this reader "
                f"found {v['parsed']} including "
                f"{v['duplicate_rows']} duplicate row(s), so the number of "
                f"DISTINCT positions is not the declared count")
    if unreconciled and not allow_unreconciled:
        raise ReportUnreadable(
            "the validation report did not reconcile against its own "
            "declared counts, so the outlier lists below would be a "
            "SUBSET presented as the whole: "
            + "; ".join(unreconciled)
            + ". Nothing was returned. A list read as complete when it is "
              "not understates what a depositor must address, and a "
              "coverage statement computed over it is a statement about "
              "the reader rather than about the report. THE REMEDY IS THE "
              "XML: the same wwPDB service that produced this PDF offers "
              "the report as XML, which carries the rows as data and needs "
              "no text extraction. Text extraction can break one row "
              "across several lines with watermark fragments between them, "
              "and reassembling that would risk reporting a contact "
              "between atoms that are not close. Pass the XML instead. To "
              "read this PDF anyway, with the unreconciled classes marked "
              "as partial, call with allow_unreconciled=True and treat "
              "those classes as incomplete.")

    # Every declaration in the text, and which of them no handler claims.
    # The handled ones are located by their own patterns above. A line of
    # the declaration shape that none of those matched is report content
    # this reader did not read, and it is named with its count rather than
    # left out of the tally.
    handled_lines = set()
    for decl in [v[0] for v in DECLARED.values()] + [CONTACT_DECL]:
        h = _find_declaration(lines, decl)
        if h:
            handled_lines.add(h[0])
    declared_sections, unhandled = [], []
    for i, line in enumerate(lines):
        if not declares(lines, i):
            continue
        # The text of a wrapped declaration is both lines, so the count and
        # the quoted text come from the joined form.
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        whole = (line if ANY_DECLARATION.search(line)
                 else line.rstrip() + " " + nxt.lstrip())
        n_m = re.search(r"All \((\d+)\)", whole)
        entry = {"line": i, "text": " ".join(whole.split())[:120],
                 "declared": int(n_m.group(1)) if n_m else None,
                 "wrapped": not bool(ANY_DECLARATION.search(line)),
                 "handled": i in handled_lines}
        declared_sections.append(entry)
        if not entry["handled"]:
            unhandled.append(entry)

    return {"report": str(pathlib.Path(pdf)),
            "accounting": accounting,
            # A declared partial read. Empty unless the caller opted in,
            # so that a consumer does not take a partial list for a whole
            # one: the classes named here were not reconciled against the
            # report's own counts and are incomplete.
            "unreconciled_classes": (
                [u.split(":", 1)[0] for u in unreconciled]
                if allow_unreconciled else []),
            "read_is_partial": bool(allow_unreconciled and unreconciled),
            "what_partial_means": (
                "the classes in `unreconciled_classes` did not match the "
                "count the report states for them, so their lists are a "
                "SUBSET and no coverage statement may be computed over "
                "them. Every other class reconciled exactly."
                if allow_unreconciled and unreconciled else
                "every class reconciled against the count the report "
                "states for it"),
            "declared_sections": declared_sections,
            "sections_without_a_handler": unhandled,
            "n_declared_sections": len(declared_sections),
            "n_sections_without_a_handler": len(unhandled),
            "flags_declared_in_sections_without_a_handler": sum(
                e["declared"] or 0 for e in unhandled),
            "section_coverage": (
                "every line of the declaration shape in the extracted text, "
                "and whether a handler in this reader claimed it. A section "
                "with no handler is report content that was NOT read: its "
                "declared count is reported here and is not part of any "
                "tally over the classes below. An empty list means the "
                "extractor returned no declaration of this shape, which is "
                "not the same as a report with nothing to declare."),
            "outliers": found,
            "is_preliminary": "Preliminary Full wwPDB" in text,
            "scope": (
                "the per-residue outlier lists this report prints, each "
                "checked against the count the report states for it. A "
                "class the report does not declare is reported as 'no "
                "declaration found' rather than as zero, because a report "
                "with none of a kind and a reader that looked in the wrong "
                "place are different states.")}


# ---------------------------------------------------------------------------
# Ligand-geometry coverage
#
# A ligand with no entry in the wwPDB Chemical Component Dictionary is
# excluded from Mogul analysis, and section 5.6 then prints "There are no
# bond length outliers" scoped to the components it did analyse, with nothing
# in that sentence saying so. On a measured pair of reports the nearest
# statement of the exclusion sits 329 and 334 lines away, in a different
# section of an 1167-line and a 1129-line document, and the same coordinates
# with an archive code assigned return 38 to 50 per cent of the ligand's
# bonds as outliers.
#
# The XML attribute `mogul_bonds_rmsz` is not used as the key. Over the
# 200-entry cohort it is absent on 3777 non-polymer rows in 93 of 200
# entries, because it is absent for nucleic-acid residues (G, A, C, U, DT)
# and for monatomic ions (MG, CA, ZN) as well as for components with no
# definition, so a check keyed on it would return mostly false rows. The PDF
# carries the two tables the answer needs: the Ligands table lists every
# modelled copy and the Mogul table lists the copies that were analysed. The
# `Atoms` column of the Ligands table, `22/?` or `22/22`, is recorded and
# does not decide.
#
# Coverage is modelled minus analysed, per copy, named. The prose sentence
# "Of N ligands modelled ... leaving K for Mogul analysis" is absent when
# nothing was excluded, so its absence is evidence of nothing and it is used
# only as a cross-check.

# Mol Type Chain Res Atoms RSCC RSR B-factors Q<0.9
LIGAND_TABLE_ROW = re.compile(
    r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(-?\d+\w?)\s+(\d+)/(\d+|\?)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+([\d,]+)\s+(\d+)\b")
# Mol Type Chain Res Link  counts RMSZ n[(pct)]  counts RMSZ n[(pct)]
MOGUL_TABLE_ROW = re.compile(
    r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(-?\d+\w?)\s+(\S+)\s+"
    r"(\d+,\d+,\d+)\s+(\d+\.\d+)\s+(\d+)(?:\s*\((\d+)%\))?\s+"
    r"(\d+,\d+,\d+)\s+(\d+\.\d+)\s+(\d+)(?:\s*\((\d+)%\))?")
#: The report excludes a ligand for two different reasons and states each
#: in its own sentence. "could not be matched to an existing wwPDB Chemical
#: Component Dictionary definition" is one form and "are monoatomic" is the
#: other. Both are matched, so that the cross-check has a sentence to
#: compare on an entry carrying a metal or a halide, whose ions the tables
#: list as absent from the Mogul set.
COVERAGE_SENTENCE = re.compile(
    r"Of\s+(\d+)\s+ligands?\s+modelled\s+in\s+this\s+entry,\s+(\d+)\s+"
    r"(?:could\s+not\s+be\s+matched|are\s+mono?atomic|is\s+mono?atomic)"
    r".*?leaving\s+(\d+)\s+for\s+Mogul\s+analysis",
    re.S | re.I)
NO_LIGANDS_SENTENCE = re.compile(
    r"There\s+are\s+no\s+ligands\s+in\s+this\s+entry", re.I)
NOT_VALIDATED_HERE = re.compile(
    r"not\s+validated\s+in\s+this\s+section:\s*([A-Z0-9]{1,5}(?:\s*,\s*"
    r"[A-Z0-9]{1,5})*)", re.I)



#: A row head with no counts, as text extraction leaves it when the watermark
#: lands mid-row: the leading fields and then nothing numeric.
_ROW_HEAD = re.compile(r"^\s*\d+\s+\S+\s+\S+\s+-?\d+\w?\s+\S+\s*$")
#: The tail: two counts-triples with their RMSZ and outlier counts.
_ROW_TAIL = re.compile(r"^\s*\d+,\d+,\d+\s+\d+\.\d+\s+\d+"
                       r"(?:\s*\(\d+%\))?\s+\d+,\d+,\d+\s+\d+\.\d+"
                       r"\s+\d+(?:\s*\(\d+%\))?\s*$")
#: A watermark fragment: one short token, letters only, on its own line.
_FRAGMENT = re.compile(r"^\s*[A-Za-z]{1,3}\s*$")

#: How far a tail may sit from its head. The watermark contributes one or two
#: fragment lines; three would mean the two lines are not one row.
_JOIN_REACH = 2


def _join_split_rows(lines: list) -> list:
    """Rejoin a Mogul row the watermark cut, leaving every other line as it is.

    Returns a new list. A head whose tail is not found within `_JOIN_REACH`
    fragment lines is emitted unchanged. It then matches no table row, so
    its copy is absent from the analysed set and is counted with the
    unanalysed copies.
    """
    out, i, n = [], 0, len(lines)
    while i < n:
        l = lines[i]
        if _ROW_HEAD.match(l):
            j, hops = i + 1, 0
            while j < n and hops <= _JOIN_REACH:
                if _ROW_TAIL.match(lines[j]):
                    out.append(l.rstrip() + "  " + lines[j].strip())
                    i = j + 1
                    break
                if not _FRAGMENT.match(lines[j]) and lines[j].strip():
                    break
                if lines[j].strip():
                    hops += 1
                j += 1
            else:
                out.append(l)
                i += 1
                continue
            if i == j + 1:
                continue
            out.append(l)
            i += 1
            continue
        out.append(l)
        i += 1
    return out

def _copy_key(r: dict) -> tuple:
    return (r["comp"], r["chain"], r["res"])


def ligand_geometry_coverage(pdf: str) -> dict:
    """Which modelled ligand copies the report's geometry verdict covers.

    Returns `modelled`, `analysed` and `unanalysed`, each a list of copies,
    plus an `accounting` block in the same shape the rest of this module
    uses, so a caller can tell a measured empty set from a section this
    reader failed to find.

    On a report with no Ligands table: NO VERDICT. `state` is
    `no ligands table found` and `unanalysed` is empty, which is not full
    coverage. `state` distinguishes the two.
    """
    return ligand_geometry_coverage_from_text(to_text(pdf))


def ligand_geometry_coverage_from_text(text: str) -> dict:
    """The parsing half, over already-extracted text.

    Separate from the extraction so that a suite can build its inputs as
    text: a report whose ligand has no dictionary definition, and one in
    which every copy was analysed.
    """
    lines = text.splitlines()

    # A row cut in two by the watermark is still a row. Text extraction
    # puts the fragments of the diagonal watermark on their own lines, so a
    # Mogul row can arrive as the head `2 SO4 I 12 -`, then `cr`, then
    # `4,4,4 0.34 0 6,6,6 0.08 0`. Matched one line at a time, that row
    # would not be read and its copy would count as not analysed.
    #
    # Rows are joined across at most two intervening single-token lines,
    # which is what the watermark produces. The limit is by design: a join
    # across an arbitrary distance could attach the counts of one copy to
    # the name of another. A head with no tail within that reach is left
    # unjoined and its copy is counted with the unanalysed ones.
    lines = _join_split_rows(lines)

    modelled, analysed = [], []
    for l in lines:
        m = LIGAND_TABLE_ROW.match(l)
        if m:
            modelled.append({
                "mol": int(m[1]), "comp": m[2], "chain": m[3], "res": m[4],
                "atoms_modelled": int(m[5]),
                "atoms_in_dictionary": None if m[6] == "?" else int(m[6]),
                # This is not "has a dictionary definition". Glycerol reads
                # `6/?` on a standalone report and is in that report's
                # Mogul table, and PO4 and SO4 behave the same, so the `?`
                # tracks the report type rather than the component. The
                # verdict is computed from Mogul-table membership and
                # never from this field.
                "dictionary_atom_count_printed": m[6] != "?",
                "rscc": float(m[7]), "rsr": float(m[8]),
                "b_factors": m[9], "atoms_occupancy_below_0_9": int(m[10])})
            continue
        m = MOGUL_TABLE_ROW.match(l)
        if m:
            analysed.append({
                "mol": int(m[1]), "comp": m[2], "chain": m[3], "res": m[4],
                "link": m[5],
                "bond_counts": m[6], "bond_rmsz": float(m[7]),
                "bond_outliers": int(m[8]),
                "bond_outlier_percent": int(m[9]) if m[9] else None,
                "angle_counts": m[10], "angle_rmsz": float(m[11]),
                "angle_outliers": int(m[12]),
                "angle_outlier_percent": int(m[13]) if m[13] else None})

    # De-duplicated on the copy, not on the line. A table that spans a
    # page break reprints its header and text extraction can repeat a row;
    # two lines naming one copy are one copy.
    seen, uniq = set(), []
    for r in modelled:
        if _copy_key(r) not in seen:
            seen.add(_copy_key(r))
            uniq.append(r)
    repeated = len(modelled) - len(uniq)
    modelled = uniq

    akeys = {_copy_key(r) for r in analysed}
    unanalysed = [r for r in modelled if _copy_key(r) not in akeys]

    s = COVERAGE_SENTENCE.search(text)
    sentence = None
    if s:
        n, unm, left = int(s[1]), int(s[2]), int(s[3])
        sentence = {"ligands_modelled": n, "could_not_be_matched": unm,
                    "left_for_mogul": left,
                    "arithmetic_closes": unm + left == n}

    nv = NOT_VALIDATED_HERE.search(text)
    excluded_from_standard = ([x.strip() for x in nv[1].split(",") if x.strip()]
                              if nv else [])

    # A monatomic copy has nothing for Mogul to analyse, so its absence
    # from the Mogul table withholds nothing and is not incomplete coverage.
    # A metal or a halide is common, and an entry carrying one is not
    # reported as uncovered on that account.
    #
    # `atoms_modelled == 1` is the test, taken from the Ligands table. It is
    # the report's own criterion: the report writes "are monoatomic" in the
    # sentence that counts what was left for Mogul.
    monatomic = [r for r in unanalysed if r["atoms_modelled"] == 1]
    withheld = [r for r in unanalysed if r["atoms_modelled"] > 1]

    # A report that states it has no ligands is a different state from one
    # whose Ligands table this reader did not find. The sentence "There are
    # no ligands in this entry." gives `report states no ligands`, and
    # `no ligands table found` is kept for a text carrying neither the
    # sentence nor a table row.
    states_no_ligands = bool(NO_LIGANDS_SENTENCE.search(text))

    if states_no_ligands and not modelled:
        state = "report states no ligands"
    elif not modelled:
        state = "no ligands table found"
    elif withheld:
        state = "INCOMPLETE COVERAGE"
    elif monatomic:
        state = "ok, and every unanalysed copy is monatomic"
    else:
        state = "ok"

    acc = {"state": state,
           "unanalysed_monatomic": len(monatomic),
           "unanalysed_withheld": len(withheld),
           "modelled_copies": len(modelled),
           "analysed_copies": len(akeys & seen),
           "unanalysed_copies": len(unanalysed),
           "repeated_rows_collapsed": repeated,
           "coverage_sentence_present": sentence is not None}
    if sentence:
        acc["sentence_agrees_with_the_tables"] = (
            sentence["left_for_mogul"] == len(akeys & seen))
        acc["sentence_arithmetic_closes"] = sentence["arithmetic_closes"]
    else:
        # An absent sentence is not evidence. The sentence appears only
        # when something was excluded, so a report with full coverage has
        # none, and its absence is not read as completeness.
        acc["why_no_sentence_is_not_evidence"] = (
            "the sentence appears only when a component was excluded, so "
            "its absence is expected on a fully covered report and cannot "
            "distinguish that from a section this reader did not find")

    return {"modelled": modelled, "analysed": analysed,
            "unanalysed": unanalysed,
            # Split, because the two mean different things to a caller: a
            # monatomic copy has no bond or angle to analyse and nothing is
            # being withheld, while a multi-atom copy with no Mogul row is
            # geometry the verdict does not cover.
            "unanalysed_monatomic": monatomic,
            "unanalysed_withheld": withheld,
            "coverage_sentence": sentence,
            "excluded_from_standard_geometry_section": excluded_from_standard,
            "accounting": acc}
