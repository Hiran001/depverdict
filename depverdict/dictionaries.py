# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The depositor's own restraint dictionaries, inspected and merged.

A depositor's dictionary is the authority for a component the Chemical
Component Dictionary (CCD) does not define: it is what the refinement
program was given and what the geometry was restrained to. Without it, a
component code absent from the CCD stops REFMAC with "New ligand has been
encountered", and `ligand.restraints` has no CCD definition from which
AceDRG could build restraints.

A supplied dictionary settles one question and not another, and the two
stay apart in everything this module returns:

  * It settles the geometry. The refinement can run, the restraints are
    the ones the model was built against, and a bond or angle measured
    against it is measured against the right target.
  * It does not settle the identity. A dictionary named for a code lets a
    refinement proceed and says nothing about whether that code is the
    right one for the archive: the atom names of a component can match
    more than one archive entry, and a stereocentre cannot be computed
    where one of its substituents is unmodelled.
"""
from __future__ import annotations

import pathlib

#: What a merged dictionary must preserve.
#:
#: REFMAC takes one `LIBIN`, so several dictionaries have to become one
#: file. A concatenation is not a merge: two files may define the same
#: component, and the result would carry two blocks of one name, which a
#: reader may resolve either way or refuse.
#:
#: The postcondition is therefore a set comparison, not a byte count: the
#: components, modifications and links the output defines must equal, as
#: three sets, what the inputs define, and every definition must read
#: back with the content it had. One name defined differently by two
#: inputs is a conflict, which is reported rather than resolved, because
#: which of two definitions is right is a judgement about the chemistry
#: and belongs to the depositor. One name defined identically by two
#: inputs is not a conflict, and the definition is written once.
CONFLICT = "defined by more than one supplied dictionary"

#: The three namespaces a monomer-library file defines. AceDRG writes this
#: layout and REFMAC reads it: `data_comp_list` lists the components in a
#: `_chem_comp` loop and `data_comp_XXX` holds each one; a covalent
#: dictionary adds `data_mod_list` with `data_mod_*` blocks and
#: `data_link_list` with `data_link_*` blocks. Each entry is (kind, the
#: index block, the category that lists the members there, the prefix of
#: a member's own block). The index blocks are merged by row union; a
#: member's block is copied once.
KINDS = (("component", "comp_list", "_chem_comp.", "comp_"),
         ("modification", "mod_list", "_chem_mod.", "mod_"),
         ("link", "link_list", "_chem_link.", "link_"))


def _canonical(blk) -> tuple:
    """A block's parsed content: every pair and loop, values unquoted.

    Two definitions are compared on this, not on bytes, so that spacing,
    quoting style and comments do not make two identical definitions
    differ.
    """
    import gemmi
    out = []
    for item in blk:
        if item.pair is not None:
            out.append((item.pair[0].lower(),
                        gemmi.cif.as_string(item.pair[1])))
        elif item.loop is not None:
            out.append((tuple(t.lower() for t in item.loop.tags),
                        tuple(gemmi.cif.as_string(v)
                              for v in item.loop.values)))
    return tuple(out)


def _parse(path) -> dict:
    """What one dictionary file defines, by kind, with each definition.

    Returns `{"rows": {kind: {id: (tags, raw values, canonical row)}},
    "blocks": {kind: {id: block}}, "other": {id: block}, "header": n,
    "doc": document}`. `other` holds blocks that follow no monomer-library
    name, as the Chemical Component Dictionary writes them (`data_GOL`
    with `_chem_comp.id GOL`): each is a component, named by its
    `_chem_comp.id` where present and by its block name otherwise.
    `header` counts the library header blocks (`global_`), which carry
    the library's name and version and define nothing.

    Raises where an index block carries anything besides its own list, or
    lists a member with no id, because neither can be placed in a merged
    index without losing or inventing content.
    """
    import gemmi
    doc = gemmi.cif.read(str(path))
    rows = {k[0]: {} for k in KINDS}
    blocks = {k[0]: {} for k in KINDS}
    other: dict = {}
    header = 0
    for blk in doc:
        name = blk.name or ""
        low = name.lower()
        if not name:
            header += 1
            continue
        placed = False
        for kind, list_name, cat, prefix in KINDS:
            if low == list_name:
                placed = True
                tab = blk.find_mmcif_category(cat)
                tags = [t.lower() for t in tab.tags]
                stray = [t for item in blk
                         for t in (list(item.loop.tags) if item.loop
                                   else [item.pair[0]] if item.pair else [])
                         if not t.lower().startswith(cat)]
                if stray:
                    raise ValueError(
                        f"{path}: block data_{name} carries "
                        f"{', '.join(stray[:4])} besides its {cat[:-1]} "
                        f"list, which a merged index would not carry")
                if cat + "id" not in tags:
                    if tags:
                        raise ValueError(
                            f"{path}: block data_{name} lists no "
                            f"{cat}id, so its members cannot be named")
                    continue
                at = tags.index(cat + "id")
                for row in tab:
                    raw = [row[j] for j in range(len(tags))]
                    rid = gemmi.cif.as_string(raw[at]).strip()
                    if not rid:
                        raise ValueError(
                            f"{path}: block data_{name} lists a member "
                            f"with an empty id")
                    canon = tuple(zip(tags, (gemmi.cif.as_string(v)
                                             for v in raw)))
                    rows[kind][rid.upper()] = (tags, raw, canon)
                break
            if low.startswith(prefix):
                placed = True
                blocks[kind][name[len(prefix):].upper()] = blk
                break
        if placed:
            continue
        ids = [r.str(0).strip().upper()
               for r in blk.find("_chem_comp.", ["id"])]
        for cid in (ids or [name.upper()]):
            if cid:
                other[cid] = blk
    return {"rows": rows, "blocks": blocks, "other": other,
            "header": header, "doc": doc}


def _defined(parsed: dict) -> dict:
    """{kind: {id: definition}} for one parsed file, where a definition is
    the canonical index row and the canonical block, so that two files
    defining one name can be compared."""
    out = {k[0]: {} for k in KINDS}
    for kind, *_rest in KINDS:
        ids = set(parsed["rows"][kind]) | set(parsed["blocks"][kind])
        if kind == "component":
            ids |= set(parsed["other"])
        for i in ids:
            row = parsed["rows"][kind].get(i)
            blk = parsed["blocks"][kind].get(i)
            if blk is None and kind == "component":
                blk = parsed["other"].get(i)
            out[kind][i] = (row[2] if row else None,
                            _canonical(blk) if blk is not None else None)
    return out


def components_in(path) -> list:
    """Component codes a dictionary defines, from its own blocks.

    A component is a row of the `data_comp_list` index, a `data_comp_XXX`
    block, or a block named otherwise that carries `_chem_comp.id` (every
    row of it) or, failing that, is named for its component. The
    modification and link blocks of a covalent dictionary are their own
    namespaces and are not components (`defined_in`).
    """
    return defined_in(path)["component"]


def defined_in(path) -> dict:
    """{kind: sorted ids} for the components, modifications and links one
    dictionary file defines."""
    d = _defined(_parse(path))
    return {kind: sorted(ids) for kind, ids in d.items()}


def inspect(paths) -> dict:
    """What the supplied dictionaries define, and what conflicts.

    Reports and does not merge. A caller that needs to know what is
    available calls this; `merge` is for a caller about to run a
    program that needs one file. A name two files define identically is
    listed under `identical_in_several` and is not a conflict.
    """
    paths = [str(p) for p in (paths or []) if str(p).strip()]
    per, unreadable = {}, {}
    for p in paths:
        if not pathlib.Path(p).is_file():
            unreadable[p] = "no such file"
            continue
        try:
            per[p] = _defined(_parse(p))
        except Exception as exc:                              # noqa: BLE001
            # Recorded as unreadable, not skipped. A dictionary that
            # cannot be parsed may define the component a refinement
            # needs, and reporting it as defining nothing would present
            # a broken input as an absence.
            unreadable[p] = f"{type(exc).__name__}: {exc}"

    by_kind = {k[0]: {} for k in KINDS}
    for p, d in per.items():
        for kind, ids in d.items():
            for i, definition in ids.items():
                by_kind[kind].setdefault(i, []).append((p, definition))
    conflicts, identical = {}, {}
    for kind, ids in by_kind.items():
        for i, got in ids.items():
            if len(got) < 2:
                continue
            files = [p for p, _ in got]
            if len({definition for _, definition in got}) > 1:
                conflicts[f"{kind} {i}"] = files
            else:
                identical[f"{kind} {i}"] = files
    defined_by = {i: [p for p, _ in got]
                  for i, got in by_kind["component"].items()}

    return {
        "supplied": paths,
        "read": sorted(per),
        "unreadable": unreadable,
        "defines": sorted(by_kind["component"]),
        "modifications": sorted(by_kind["modification"]),
        "links": sorted(by_kind["link"]),
        "defined_by": defined_by,
        "conflicts": conflicts,
        "identical_in_several": identical,
        "conflicts_mean": (
            None if not conflicts else
            f"{len(conflicts)} name(s) are {CONFLICT}, with different "
            f"content. Which definition is right is a judgement about "
            f"the chemistry and is not made here: supply one definition "
            f"of each, or say which file wins"),
        "what_this_does_not_say": (
            "that any of these is the RIGHT dictionary for this model, "
            "nor that the component codes are the right codes for the "
            "archive. A dictionary settles the GEOMETRY a refinement "
            "restrains to. It does not settle what the molecule IS"),
    }


def merge(paths, out_path) -> dict:
    """One file for a program that takes one `LIBIN`, with its check.

    The index blocks (`comp_list`, `mod_list`, `link_list`) become one
    block each whose rows are the union of the inputs' rows; every
    `comp_*`, `mod_*` and `link_*` block, and every component block named
    otherwise, is copied once. The library header (`global_`) is not
    carried: it names a library and defines nothing.

    Raises on a conflict rather than choosing: which of two definitions
    of one name applies is for the depositor to decide, and a choice made
    here would restrain a refinement to a geometry nobody selected. Also
    raises where a supplied dictionary cannot be read, where none is
    supplied, and where the written file does not define, with the same
    content, the components, modifications and links the inputs define.
    """
    import gemmi

    report = inspect(paths)
    if report["unreadable"]:
        raise RuntimeError(
            "these supplied dictionaries could not be read, and one of "
            "them may define the component the refinement needs: "
            + "; ".join(f"{k}: {v}"
                        for k, v in report["unreadable"].items()))
    if report["conflicts"]:
        raise RuntimeError(
            "refusing to merge: " + str(report["conflicts_mean"])
            + ". The conflicting names are "
            + ", ".join(sorted(report["conflicts"])))
    if not report["read"]:
        raise RuntimeError(
            "no readable dictionary was supplied, so there is nothing "
            "to merge. This is not the same as a model needing none")

    parsed = [_parse(p) for p in report["read"]]
    merged = gemmi.cif.Document()
    headers = sum(x["header"] for x in parsed)
    for kind, list_name, cat, _prefix in KINDS:
        tags: list = []
        rows: dict = {}
        for x in parsed:
            for rid, (t, raw, _canon) in x["rows"][kind].items():
                for tag in t:
                    if tag not in tags:
                        tags.append(tag)
                rows.setdefault(rid, dict(zip(t, raw)))
        if rows:
            blk = merged.add_new_block(list_name)
            loop = blk.init_loop(cat, [t[len(cat):] for t in tags])
            for rid in rows:
                loop.add_row([rows[rid].get(t, "?") for t in tags])
        copied: set = set()
        for x in parsed:
            for bid, b in x["blocks"][kind].items():
                if bid not in copied:
                    copied.add(bid)
                    merged.add_copied_block(b)
            if kind == "component":
                for bid, b in x["other"].items():
                    if bid not in copied and b.name not in {
                            m.name for m in merged}:
                        copied.add(bid)
                        merged.add_copied_block(b)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_file(str(out))

    # The postcondition. The written file is read back and must define,
    # as three sets, the components, modifications and links the inputs
    # define, each with the content it had, so that a definition dropped
    # or altered by the merge is detected.
    back = _defined(_parse(out))
    want = {k[0]: {} for k in KINDS}
    for x in parsed:
        for kind, ids in _defined(x).items():
            want[kind].update(ids)
    problems = []
    for kind, ids in want.items():
        got = back[kind]
        missing = sorted(set(ids) - set(got))
        extra = sorted(set(got) - set(ids))
        changed = sorted(i for i in set(ids) & set(got)
                         if ids[i] != got[i])
        for label, names in (("missing", missing), ("unexpected", extra),
                             ("altered", changed)):
            if names:
                problems.append(f"{kind}s {label}: {', '.join(names)}")
    if problems:
        raise RuntimeError(
            f"the merged dictionary does not define what the inputs "
            f"did. {'; '.join(problems)}. The file is written and must "
            f"not be used: {out}")

    return {
        "output": str(out),
        "from": report["read"],
        "defines": sorted(back["component"]),
        "modifications": sorted(back["modification"]),
        "links": sorted(back["link"]),
        "n_components": len(back["component"]),
        "written_once": sorted(report["identical_in_several"]),
        "not_carried": (
            f"{headers} library header block(s) (`global_`), which name "
            f"a library and define nothing" if headers else None),
        "verified": (
            f"every one of the {len(want['component'])} component(s), "
            f"{len(want['modification'])} modification(s) and "
            f"{len(want['link'])} link(s) the inputs define is defined "
            f"exactly once in the output with the content it had, "
            f"compared as three SETS rather than by file size"),
        "what_this_does_not_say": report["what_this_does_not_say"],
    }


def one_libin(value) -> str:
    """A `--libin` value as the one file every consumer takes.

    A value naming one file is returned unchanged. A value naming
    several, separated by commas, is merged (`merge`) into a file in a new
    scratch directory, and that path is returned. A conflict between two
    definitions of one component raises, so no choice between them is
    made here.
    """
    v = str(value or "").strip()
    if not v or "," not in v:
        return v
    import tempfile
    paths = [x.strip() for x in v.split(",") if x.strip()]
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_libin_")) \
        / "merged_libin.cif"
    merge(paths, str(out))
    return str(out)
