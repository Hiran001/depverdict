# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A local count of polymer standard-geometry outliers, listed by the rules
the wwPDB validation report lists them by.

The report scores bonds and angles of the standard residues against Engh
and Huber 2001 with the conformation-dependent library (CDL) for the
backbone, and lists a row at |Z| above 5. It lists a side-chain plane by
the unweighted rms of its heavy atoms, a peptide plane by omega, and a
main-chain plane by the carbonyl improper. This module reproduces those
rows on a model, so a refinement can be judged on the quantity the report
counts before anything is sent to the archive.

Two parts. `_standard_geometry_worker.py`, run under CCP4's own Python,
builds the restraints with cctbx (geostd and the CDL, as `mmtbx.mp_geo`
does) and writes every bond, angle and plane score. `listed` then applies
the report's listing rules with gemmi. The rules are descriptions of how
the report lists rows, read off the reports, and not the pipeline's own
source:

  bond, angle       |Z| > `Z_LISTED` at a standard residue (a modified
                    residue is Mogul-checked by the report and not listed
                    here); an angle centred on the N of a peptide link is
                    listed twice on the earlier residue, as the report
                    lists it; CA(i)-C(i)-N(i+1) is not listed with its own
                    value; a link row across a chain break is not listed
  side-chain plane  unweighted least-squares plane rms of its heavy atoms
                    above `PLANE_RMS_A`
  peptide plane     omega more than `OMEGA_FROM_PLANAR_DEG` from both 180
                    and 0, listed on the earlier residue
  main-chain plane  improper C(i)-CA(i)-N(i+1)-O(i) beyond
                    `MAINCHAIN_IMPROPER_DEG`
  alternates        a row on atoms with no alternate location, in a
                    residue that has alternates, is listed once per
                    conformer

Agreement with the reports, measured on 125 public entries whose reports
were not used to set the rules: every report bond row (213 of 213), 389 of
391 angle rows and 46 of 54 plane rows are found, and the local count
lists about 8 per cent more rows than the report. The change between two
models is reproduced better than the level, so the count is used as a
DIFFERENCE between two models measured by one instrument. Chirality is
not counted, because the report's geometry section carries none.

NUCLEIC ACID IS NOT GATED. The rows are listed at the 20 standard amino
acids only. At the standard nucleotides (`NUCLEOTIDES`) the restraint
targets this count is built on differ from the ones the report lists
rows against: on four public entries carrying DNA or RNA every row
on which this count and the report's rules disagreed was a nucleotide
row, while the amino-acid rows agreed on all four. A nucleotide row is
therefore neither counted nor compared, and `count` reports how many
nucleotide residues the model carries under `not_gated`, so a reader can
see what the count does not cover.

ON NOTHING. A model the worker cannot process, an absent CCP4 Python, and
output that cannot be read each return `counted: False` with `why_not`.
That is not a count of zero and is never read as one.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import subprocess
import tempfile

import gemmi

from .. import ccp4

WORKER = pathlib.Path(__file__).with_name("_standard_geometry_worker.py")

#: The report lists a bond or angle at |Z| above this.
Z_LISTED = 5.0
#: The worker writes every bond and angle above this, so a row just under
#: the listing bar is visible in the record.
Z_WRITTEN = 4.0
#: A side-chain plane is listed where the unweighted rms of its heavy
#: atoms exceeds this, in Angstrom.
PLANE_RMS_A = 0.075
#: A peptide plane is listed where omega is more than this from both 180
#: and 0 degrees.
OMEGA_FROM_PLANAR_DEG = 30.0
#: A main-chain plane is listed where the carbonyl improper exceeds this.
MAINCHAIN_IMPROPER_DEG = 10.0

#: Residue types whose bond, angle and plane rows this count lists: the
#: 20 standard amino acids, which the report validates against Engh and
#: Huber. A modified residue is validated by Mogul and is not counted here.
STANDARD = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR "
    "TRP TYR VAL".split())

#: The standard nucleotides, which the report validates against Parkinson
#: and which this count does NOT gate (see the module's docstring). Their
#: rows are not listed, and `count` reports how many of these residues a
#: model carries.
NUCLEOTIDES = frozenset("A C G U DA DC DG DT".split())

#: What `count` says about the nucleotides it does not gate.
NOT_GATED_MEANS = (
    "residues of the standard nucleotides (%s) are outside this count: "
    "their bond, angle and plane rows are neither listed nor compared, "
    "because the restraint targets the count is built on differ from the "
    "ones the wwPDB report lists them against. A change in nucleic-acid "
    "geometry is therefore not seen by a criterion built on this count"
    % " ".join(sorted(NUCLEOTIDES)))

KINDS = ("bond", "angle", "planarity")

MEANS = (
    "polymer standard-geometry outliers listed by the wwPDB report's "
    "rules, counted locally: bonds and angles at standard residues with "
    "|Z| > %.0f against Engh and Huber 2001 with the conformation-"
    "dependent library (cctbx geostd under CCP4's Python), side-chain "
    "planes whose heavy-atom rms exceeds %.3f A, peptide planes with omega "
    "more than %.0f degrees from planar and main-chain planes with a "
    "carbonyl improper beyond %.0f degrees, once per conformer, at the 20 "
    "standard amino acids only (nucleic acid is not gated). Not the "
    "report: it lists about 8 per cent more rows than the report on held-"
    "out entries, so it is used as a difference between two models "
    "measured by one instrument"
    % (Z_LISTED, PLANE_RMS_A, OMEGA_FROM_PLANAR_DEG, MAINCHAIN_IMPROPER_DEG))


def ccp4_python() -> str | None:
    """CCP4's own Python, which carries cctbx; None where it is absent."""
    root = ccp4.root()
    if root is None:
        return None
    for name in ("ccp4-python", "ccp4-python.bat"):
        p = root / "bin" / name
        if p.is_file():
            return str(p)
    return None


def scores(model: str, *, work_dir: str | None = None,
           timeout: int = 1800) -> dict:
    """Run the worker on `model` and return what it wrote.

    Returns `{"ran": True, "scores": {...}}` or `{"ran": False, "why":
    ...}`. Never raises for a model the worker cannot process.
    """
    exe = ccp4_python()
    if exe is None:
        return {"ran": False, "why": (
            "CCP4's Python (ccp4-python), which carries the cctbx "
            "restraint library this count is built on, was not found, so "
            "standard geometry was not counted")}
    owned = None
    if work_dir is None:
        owned = tempfile.TemporaryDirectory(prefix="depverdict-geometry-")
        work_dir = owned.name
    try:
        pathlib.Path(work_dir).mkdir(parents=True, exist_ok=True)
        out = pathlib.Path(work_dir) / (
            "standard_geometry_"
            + hashlib.sha256(str(pathlib.Path(model).resolve()).encode())
            .hexdigest()[:12] + ".json")
        if out.exists():
            out.unlink()
        try:
            proc, _how = ccp4.run(
                [exe, str(WORKER), str(pathlib.Path(model).resolve()),
                 "--out", str(out), "--zcut", str(Z_WRITTEN)],
                timeout=timeout, cwd=str(work_dir))
        except subprocess.TimeoutExpired:
            return {"ran": False, "why": (
                f"the standard-geometry worker did not finish in "
                f"{timeout} s, so standard geometry was not counted")}
        except Exception as exc:                              # noqa: BLE001
            return {"ran": False, "why": (
                f"the standard-geometry worker could not be started "
                f"({type(exc).__name__}: {exc}), so standard geometry was "
                f"not counted")}
        if proc.returncode != 0 or not out.is_file():
            said = ((proc.stdout or "") + (proc.stderr or "")).strip()
            return {"ran": False, "why": (
                f"the standard-geometry worker exited {proc.returncode} "
                f"and wrote no scores, so standard geometry was not "
                f"counted. It said: " + " | ".join(said.splitlines()[-3:]))}
        try:
            got = json.loads(out.read_text())
        except (OSError, ValueError) as exc:
            return {"ran": False, "why": (
                f"the worker's scores could not be read ({type(exc).__name__}"
                f": {exc}), so standard geometry was not counted")}
        for k in ("bonds", "angles", "planes"):
            if not isinstance(got.get(k), list):
                return {"ran": False, "why": (
                    f"the worker's output carries no {k!r} list, so "
                    f"standard geometry was not counted")}
        return {"ran": True, "scores": got}
    finally:
        if owned is not None:
            owned.cleanup()


def _norm_atoms(kind: str, atoms: list) -> str:
    atoms = [a for a in atoms if a]
    if kind == "angle" and len(atoms) == 3:
        e = sorted([atoms[0], atoms[2]])
        return "|".join([e[0], atoms[1], e[1]])
    if kind == "bond":
        return "|".join(sorted(atoms))
    return "|".join(atoms)


def _residue_alts(st) -> dict:
    out = {}
    for ch in st[0]:
        for r in ch:
            alts = sorted({a.altloc for a in r if a.altloc != "\0"})
            out[(ch.name, str(r.seqid.num), r.seqid.icode.strip())] = alts
    return out


def listed(scores_: dict, model: str) -> list:
    """The rows the report's rules list, from the worker's scores and the
    model's coordinates, each `[kind, chain, resnum, icode, altloc,
    ident]`, once per conformer where the report lists it so."""
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    alts = _residue_alts(st)
    keys: list = []

    def emit(kind, chain, resnum, icode, alt, ident):
        rk = (chain, str(resnum), icode)
        if alt:
            keys.append((kind, chain, str(resnum), icode, alt, ident))
        elif alts.get(rk):
            for a in alts[rk]:
                keys.append((kind, chain, str(resnum), icode, a, ident))
        else:
            keys.append((kind, chain, str(resnum), icode, "", ident))

    def link_residue(r):
        for a, rs in zip(r["atoms"], r["resseqs"]):
            if a in ("C", "O3'"):
                return rs
        return r["resseqs"][0]

    def standard(r):
        return all(x in STANDARD for x in r["resnames"])

    def broken(r):
        return len(set(r["resseqs"])) > 1 and r["model"] > 2.0

    breaks = set()
    for r in scores_["bonds"]:
        if broken(r):
            breaks.add((r["chain"], tuple(r["resseqs"])))
            continue
        if abs(r["z"]) > Z_LISTED and standard(r):
            rn = (link_residue(r) if len(set(r["resseqs"])) > 1
                  else r["resnum"])
            ic = r["icode"] if rn == r["resnum"] else ""
            emit("bond", r["chain"], rn, ic, r["alt"],
                 _norm_atoms("bond", r["atoms"]))
    for r in scores_["angles"]:
        if not (abs(r["z"]) > Z_LISTED and standard(r)):
            continue
        across = len(set(r["resseqs"])) > 1
        if across and any(b[0] == r["chain"]
                          and set(b[1]) <= set(r["resseqs"])
                          for b in breaks):
            continue
        if across:
            if r["atoms"][1] == "C" and "CA" in (r["atoms"][0],
                                                 r["atoms"][2]):
                continue
            rn = link_residue(r)
            ic = r["icode"] if rn == r["resnum"] else ""
            emit("angle", r["chain"], rn, ic, r["alt"],
                 _norm_atoms("angle", r["atoms"]))
            if r["atoms"][1] == "N":
                emit("angle", r["chain"], rn, ic, r["alt"], "CA|C|N")
        else:
            emit("angle", r["chain"], r["resnum"], r["icode"], r["alt"],
                 _norm_atoms("angle", r["atoms"]))
    backbone = {"N", "CA", "C", "O", "OXT"}
    for p in scores_["planes"]:
        if len(p["residues"]) != 1 or set(p["atoms"]) <= backbone:
            continue
        # A plane at a residue that is not a standard amino acid, a
        # nucleotide base among them, is not listed (`NUCLEOTIDES`).
        if p.get("resnames") and not all(x in STANDARD
                                         for x in p["resnames"]):
            continue
        if p["rms_unweighted"] > PLANE_RMS_A:
            c, n, i = p["residues"][0]
            emit("planarity", c, n, i, p["alt"], "sidechain")
    for ch in st[0]:
        res = [r for r in ch if r.entity_type == gemmi.EntityType.Polymer
               and r.get_ca() is not None]
        for k, r in enumerate(res):
            ralts = sorted({a.altloc for a in r if a.altloc != "\0"}) \
                or ["\0"]
            for alt in ralts:
                def at(rr, name, alt=alt):
                    x = None
                    for a in rr:
                        if a.name == name and (a.altloc == "\0"
                                               or a.altloc == alt
                                               or alt == "\0"):
                            if x is None or a.altloc == alt:
                                x = a
                    return x
                altc = "" if alt == "\0" else alt
                if k > 0:
                    p = res[k - 1]
                    ca0, c0, n1, ca1 = (at(p, "CA"), at(p, "C"),
                                        at(r, "N"), at(r, "CA"))
                    if all((ca0, c0, n1, ca1)) \
                            and c0.pos.dist(n1.pos) < 2.0:
                        w = math.degrees(gemmi.calculate_dihedral(
                            ca0.pos, c0.pos, n1.pos, ca1.pos))
                        if OMEGA_FROM_PLANAR_DEG < abs(w) \
                                < 180.0 - OMEGA_FROM_PLANAR_DEG:
                            keys.append(("planarity", ch.name,
                                         str(p.seqid.num),
                                         p.seqid.icode.strip(), altc,
                                         "peptide"))
                if k + 1 < len(res):
                    q = res[k + 1]
                    c, ca, o, n2 = (at(r, "C"), at(r, "CA"), at(r, "O"),
                                    at(q, "N"))
                    if all((c, ca, o, n2)) and c.pos.dist(n2.pos) < 2.0:
                        imp = math.degrees(gemmi.calculate_dihedral(
                            c.pos, ca.pos, n2.pos, o.pos))
                        if abs(imp) > MAINCHAIN_IMPROPER_DEG:
                            keys.append(("planarity", ch.name,
                                         str(r.seqid.num),
                                         r.seqid.icode.strip(), altc,
                                         "mainchain"))
    return keys


def count(model: str, *, work_dir: str | None = None,
          timeout: int = 1800) -> dict:
    """The local standard-geometry outlier count of `model`.

    Returns `counted: True` with `n`, `by_kind` and `rows` (each row as
    `kind chain/resnum icode alt ident`), or `counted: False` with
    `why_not`.
    """
    got = scores(model, work_dir=work_dir, timeout=timeout)
    base = {"what_this_is": MEANS, "model": str(model),
            "not_gated": not_gated(model)}
    if not got["ran"]:
        return {**base, "counted": False, "why_not": got["why"]}
    try:
        keys = listed(got["scores"], model)
    except Exception as exc:                                  # noqa: BLE001
        return {**base, "counted": False, "why_not": (
            f"the listing rules could not be applied "
            f"({type(exc).__name__}: {exc})")}
    by_kind = {k: sum(1 for x in keys if x[0] == k) for k in KINDS}
    return {**base, "counted": True, "n": len(keys), "by_kind": by_kind,
            "rows": sorted(" ".join(str(v) for v in k) for k in keys)}


def not_gated(model: str) -> dict:
    """How many polymer residues of `model` are standard nucleotides,
    which this count does not gate. `counted: False` with `why_not` where
    the model cannot be read; that is not a count of zero."""
    try:
        st = gemmi.read_structure(str(model))
        st.setup_entities()
    except Exception as exc:                                  # noqa: BLE001
        return {"counted": False, "why_not": (
            f"the model could not be read ({type(exc).__name__}: {exc})"),
            "what_this_means": NOT_GATED_MEANS}
    n = sum(1 for ch in st[0] for r in ch
            if r.name in NUCLEOTIDES
            and r.entity_type == gemmi.EntityType.Polymer)
    return {"counted": True, "nucleic_acid_residues": n,
            "what_this_means": NOT_GATED_MEANS}


def compare(before: dict | None, after: dict | None) -> dict:
    """The change in the count between two models.

    `compared` is False where either side was not counted, with
    `why_not`. Otherwise `before`, `after`, `difference` (after less
    before), `rose`, and the rows `new` on the result and `gone` from it,
    which are reported and do not decide.
    """
    out = {"what_this_is": MEANS,
           "not_gated": next((c.get("not_gated") for c in (after, before)
                              if isinstance(c, dict)
                              and c.get("not_gated") is not None), None)}
    missing = [w for w, c in (("the cycle's input", before),
                              ("the cycle's result", after))
               if not (isinstance(c, dict) and c.get("counted"))]
    if missing:
        out.update({"compared": False, "why_not": "; ".join(
            f"{w}: " + str((c or {}).get("why_not")
                           or "no count was made")
            for w, c in (("the cycle's input", before),
                         ("the cycle's result", after))
            if not (isinstance(c, dict) and c.get("counted")))})
        return out
    b, a = set(before["rows"]), set(after["rows"])
    out.update({"compared": True, "before": before["n"], "after": after["n"],
                "difference": after["n"] - before["n"],
                "rose": after["n"] > before["n"],
                "by_kind_before": before["by_kind"],
                "by_kind_after": after["by_kind"],
                "new": sorted(a - b), "gone": sorted(b - a)})
    return out
