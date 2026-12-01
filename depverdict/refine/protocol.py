# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a refinement program was told to do.

A coordinate file does not state its own refinement protocol.
`diagnose.tls` reads a deposited model as UNDECIDED between residual and
total displacement parameters when the file states neither, and
re-refining such a model is unsafe: supplying the TLS groups could
double-count the TLS contribution rather than restore it.

The program's own command script states the protocol. For example:

    #B-factor model selection
    refi bref ISOT
    tlsd waters exclude

`refi bref ISOT` beside a `tlsd` directive is TLS with isotropic residual
B, so the deposited B column is residual. A script also states the
restraint weight, the solvent probe radii and the B-factor restraint
weight, and each can
differ from this package's defaults: for example `weight MATRIX 0.01`
against `weight AUTO`, `vdwprobe 1.0 ionprobe 0.7 rshrink 0.7` against
`1.3 / 1.0 / 1.0`, and `temp 0.50` against a B restraint weight of 1.0.
In one measured
case a ten-cycle run under the defaults raised R-work by 0.0203 and
R-free by 0.0277 on a model refined with those settings.

The script is therefore an input worth asking for. It is optional: a
missing script leaves the protocol unknown, and that is what is reported.

Every field is either stated in the script or absent, and an absent
field is reported as absent and is not filled from a default. A file in
which no field is recognised is reported as such with its first lines,
so that a reader can tell an unrecognised format from a script that
states nothing.
"""
from __future__ import annotations

import pathlib
import re

#: The keyword that selects the displacement model.
_BREF = re.compile(r"^\s*refi\b.*?\bbref\s+(\w+)", re.I | re.M)
#: A TLS directive. REFMAC spells it `tlsd`; a script may also name a
#: TLS input file.
_TLSD = re.compile(r"^\s*tlsd\b(.*)$", re.I | re.M)
_TLSIN = re.compile(r"^\s*tlsin\b\s+(\S+)", re.I | re.M)
#: The restraint weight, either `AUTO` or a matrix value.
_WEIGHT = re.compile(r"^\s*weight\s+(.*)$", re.I | re.M)
#: Bulk solvent probe radii.
_SOLV = re.compile(r"^\s*solvent\s+vdwprobe\s+([\d.]+)\s+ionprobe\s+"
                   r"([\d.]+)\s+rshrink\s+([\d.]+)", re.I | re.M)
#: The weight on the B-factor restraints. REFMAC's `TEMPerature` keyword is
#: `BFAC` under another name (`TEMPerature | BFAC <wbskal> ...`); damping is
#: the separate keyword `DAMP`.
_TEMP = re.compile(r"^\s*temp\s+([\d.]+)", re.I | re.M)
#: Riding hydrogens.
_HYD = re.compile(r"^\s*make\b.*?\bhydrogen\s+(\w+)", re.I | re.M)
#: Cycles.
_NCYC = re.compile(r"^\s*ncyc\s+(\d+)", re.I | re.M)
#: The program and version a script announces about itself.
_FROM = re.compile(r"^\s*#\s*(.*?(?:refmac|pdb[-_ ]?redo|phenix|buster)"
                   r".*)$", re.I | re.M)


def read(path: str) -> dict:
    """Every protocol field a REFMAC command script or log states.

    `stated` holds only the fields present in the file and `absent` names
    the rest. A caller deciding whether a re-refinement can reproduce
    this protocol needs both, because an absent field read as a default
    would hide a mismatch.
    """
    out: dict = {"path": str(path), "readable": False, "stated": {},
                 "absent": [], "notes": []}
    p = pathlib.Path(path)
    if not p.is_file():
        out["notes"].append("no such file, so no protocol was read")
        return out
    try:
        text = p.read_text(errors="replace")
    except OSError as exc:
        out["notes"].append(f"could not be read: {exc}")
        return out
    if not text.strip():
        out["notes"].append("the file is empty, so it states no protocol")
        return out
    out["readable"] = True

    st = out["stated"]
    m = _FROM.search(text)
    if m:
        st["written_by"] = m.group(1).strip().lstrip("# ").strip()
    m = _BREF.search(text)
    if m:
        st["b_factor_model"] = m.group(1).upper()
    tls_lines = [x.strip() for x in _TLSD.findall(text)]
    if _TLSD.search(text):
        st["tls"] = True
        st["tls_directives"] = tls_lines
    m = _TLSIN.search(text)
    if m:
        st["tls"] = True
        st["tlsin"] = m.group(1)
    m = _WEIGHT.search(text)
    if m:
        st["weight"] = m.group(1).strip()
    m = _SOLV.search(text)
    if m:
        st["solvent_probes"] = {"vdwprobe": float(m.group(1)),
                                "ionprobe": float(m.group(2)),
                                "rshrink": float(m.group(3))}
    m = _TEMP.search(text)
    if m:
        st["b_restraint_weight"] = float(m.group(1))
    m = _HYD.search(text)
    if m:
        st["hydrogens"] = m.group(1).upper()
    m = _NCYC.search(text)
    if m:
        st["ncyc"] = int(m.group(1))

    for field in ("b_factor_model", "tls", "weight", "solvent_probes",
                  "b_restraint_weight", "hydrogens", "ncyc"):
        if field not in st:
            out["absent"].append(field)

    if not st:
        out["notes"].append(
            "the file was read and states no protocol field this "
            "recognises. First lines: "
            + " | ".join(text.splitlines()[:3]))
    return out


def adp_are_residual(protocol: dict) -> dict:
    """Whether the deposited displacement parameters are residual.

    A coordinate file does not state this, and it decides whether
    supplying the TLS groups restores a contribution or double-counts
    it.

    `refi bref ISOT` beside a TLS directive means residual. The
    isotropic B refined per atom is the residual after the TLS
    contribution, which is the ordinary REFMAC arrangement and what
    PDB-REDO writes.

    `ANIS` with no TLS means total, because there is no separate
    contribution to be residual to. `ISOT` with no TLS means total as
    well: one isotropic B per atom is the whole model.

    Any other combination is undecided, as is a protocol that states no
    B model. Nothing is assumed in either case.
    """
    st = (protocol or {}).get("stated") or {}
    bref = st.get("b_factor_model")
    tls = bool(st.get("tls"))
    if bref is None:
        return {"decided": False, "residual": None,
                "why": ("the protocol states no B-factor model, so "
                        "whether the deposited parameters are residual "
                        "or total is not established here")}
    if bref.startswith("ISOT") and tls:
        return {"decided": True, "residual": True,
                "why": (f"the protocol states `refi bref {bref}` beside a "
                        f"TLS directive, so the isotropic B refined per "
                        f"atom is the RESIDUAL after the TLS "
                        f"contribution and the groups restore rather "
                        f"than double-count")}
    if bref.startswith("ANIS") and not tls:
        return {"decided": True, "residual": False,
                "why": (f"the protocol states `refi bref {bref}` with no "
                        f"TLS directive, so the anisotropic parameters "
                        f"are TOTAL: there is no separate contribution "
                        f"for them to be residual to")}
    if bref.startswith("ISOT") and not tls:
        return {"decided": True, "residual": False,
                "why": (f"the protocol states `refi bref {bref}` with no "
                        f"TLS directive, so one isotropic B per atom IS "
                        f"the whole model and nothing was partitioned")}
    return {"decided": False, "residual": None,
            "why": (f"the protocol states `refi bref {bref}`"
                    + (" beside a TLS directive" if tls else
                       " with no TLS directive")
                    + ", which this does not read as either residual or "
                      "total. Nothing is assumed")}


def differs_from(protocol: dict, keywords: list) -> dict:
    """Where a set of refinement keywords departs from the protocol.

    Every difference is reported and not only the first, because
    several settings can differ at once and each is a separate cause. A
    field the protocol states and the keywords do not is reported with
    `these_keywords` as None. The cycle count is excepted from that, and
    `written_by`, `tls_directives` and `tlsin` are never compared. A
    field only the keywords state is not compared.
    """
    st = (protocol or {}).get("stated") or {}
    text = "\n".join(keywords or [])
    mine = read_keywords(text)
    out = {"differences": [], "comparable": bool(st)}
    if not st:
        out["why"] = ("no protocol was stated, so nothing is compared "
                      "and no difference is claimed")
        return out
    for field in sorted(set(st) & set(mine)):
        if field in ("written_by", "tls_directives", "tlsin"):
            continue
        if st[field] != mine[field]:
            out["differences"].append(
                {"field": field, "the_protocol": st[field],
                 "these_keywords": mine[field]})
    for field in sorted(set(st) - set(mine)):
        if field in ("written_by", "tls_directives", "tlsin", "ncyc"):
            continue
        out["differences"].append(
            {"field": field, "the_protocol": st[field],
             "these_keywords": None})
    return out


def read_keywords(text: str) -> dict:
    """The same fields, read from a keyword list rather than a file.

    The patterns are the ones `read` uses, so the protocol and the
    keywords it is compared against are read the same way.
    """
    fake = {"path": "<keywords>", "readable": True, "stated": {},
            "absent": [], "notes": []}
    st = fake["stated"]
    m = _BREF.search(text)
    if m:
        st["b_factor_model"] = m.group(1).upper()
    if _TLSD.search(text) or _TLSIN.search(text):
        st["tls"] = True
    m = _WEIGHT.search(text)
    if m:
        st["weight"] = m.group(1).strip()
    m = _SOLV.search(text)
    if m:
        st["solvent_probes"] = {"vdwprobe": float(m.group(1)),
                                "ionprobe": float(m.group(2)),
                                "rshrink": float(m.group(3))}
    m = _TEMP.search(text)
    if m:
        st["b_restraint_weight"] = float(m.group(1))
    m = _HYD.search(text)
    if m:
        st["hydrogens"] = m.group(1).upper()
    m = _NCYC.search(text)
    if m:
        st["ncyc"] = int(m.group(1))
    return st


#: The command families of a REFMAC script that state the refinement
#: protocol: hydrogens, the B-factor model, scaling, bulk solvent, the
#: weights, damping, NCS, TLS options and the cycle count. Input and
#: output assignments, column labels and the end marker describe files
#: rather than the protocol and are left out, listed in the result.
PROTOCOL_FAMILIES = ("make", "refi", "scal", "solv", "weig", "temp", "bfac",
                     "damp", "tlsd", "ncsr", "ridg", "vdwr", "ncyc", "sphe",
                     "exte")

#: How deep `@file` includes are followed, so a file that includes itself
#: cannot loop.
INCLUDE_DEPTH = 4


def refinement_keywords(path: str) -> dict:
    """The protocol lines of a depositor's REFMAC script, as keywords.

    Returns `{"keywords", "left_out", "added", "script"}`. A `make` line
    that does not say whether hydrogens are written gains `hout NO`,
    which changes the output file only. Where the script states no cycle
    count the package's default count is added, so that a refinement the
    loop proposes runs as many cycles as it would without the script.
    Raises ValueError where the script states no protocol line at all,
    because refining under an empty protocol would be refining under
    REFMAC's own defaults while the record said the depositor's.
    """
    from .refmac import DEFAULT_KEYWORDS
    keywords, left_out, added, included = [], [], [], []

    def lines_of(script: pathlib.Path, depth: int):
        for raw in script.read_text(errors="replace").splitlines():
            line = re.split(r"[#!]", raw, maxsplit=1)[0].strip()
            if not line.startswith("@"):
                yield line
                continue
            # An include names a file relative to the script that names
            # it, as REFMAC reads it from the directory it was run in.
            target = (script.parent / line[1:].strip()).resolve()
            if depth >= INCLUDE_DEPTH:
                left_out.append(f"{line} (include deeper than "
                                f"{INCLUDE_DEPTH}, not followed)")
            elif not target.is_file():
                left_out.append(f"{line} (include not found at {target}; "
                                f"its lines were not applied)")
            else:
                included.append(str(target))
                yield from lines_of(target, depth + 1)

    for line in lines_of(pathlib.Path(path), 0):
        if not line:
            continue
        head = line.split()[0].lower()
        if head[:4] in PROTOCOL_FAMILIES:
            if head.startswith("make") and "hout" not in line.lower():
                line = line + " hout NO"
                added.append("hout NO on the make line")
            keywords.append(line)
        else:
            left_out.append(line)
    if not keywords:
        raise ValueError(f"{path} states no refinement protocol line "
                         f"({', '.join(PROTOCOL_FAMILIES)})")
    if not any(k.lower().startswith("ncyc") for k in keywords):
        n = [k for k in DEFAULT_KEYWORDS if k.lower().startswith("ncyc")]
        keywords += n
        added += n
    return {"keywords": keywords, "left_out": left_out, "added": added,
            "included": included, "script": str(path)}
