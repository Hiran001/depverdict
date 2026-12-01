# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Parse a wwPDB validation report.

The report is the standard a deposition is measured against, so it is the input
this layer works from: it says what is flagged, and the density says what to do
about it.

The report is read as a local file, which the user obtains from the wwPDB
validation server or a OneDep session. This module has no network code;
obtaining a report is the separate, consent-gated `depverdict.fetch_report`.

Per residue the report carries both halves of the question:

  flags     rama, rota, clashes, bond and angle outliers
  density   rsrz, rscc, rsr, EDIAm, and owab (occupancy-weighted average B)

which is why the report alone is enough to ask whether a geometry flag sits in
density or not.
"""
from __future__ import annotations
import gzip, pathlib
import xml.etree.ElementTree as ET


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class ValidationReport:
    def __init__(self, path: str):
        self.path = str(path)
        raw = pathlib.Path(path).read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        self.root = ET.fromstring(raw)
        e = self.root.find("Entry")
        self.entry = dict(e.attrib) if e is not None else {}

    # ------------------------------------------------------------- summary
    def summary(self) -> dict:
        e = self.entry
        return {
            "pdb_id": e.get("pdbid", ""),
            "resolution": _f(e.get("PDB-resolution")),
            "r_work": _f(e.get("PDB-Rwork")), "r_free": _f(e.get("PDB-Rfree")),
            "clashscore": _f(e.get("clashscore")),
            "percent_rama_outliers": _f(e.get("percent-rama-outliers")),
            "percent_rota_outliers": _f(e.get("percent-rota-outliers")),
            "percent_rsrz_outliers": _f(e.get("percent-RSRZ-outliers")),
            "percentiles": {k.replace("absolute-percentile-", ""): _f(v)
                            for k, v in e.items() if k.startswith("absolute-percentile-")},
            "note": "Percentiles compare this entry with the archive. They say "
                    "how it ranks, not whether any individual residue is wrong.",
        }

    # ------------------------------------------------------------- residues
    def residues(self) -> list[dict]:
        out = []
        for m in self.root.findall(".//ModelledSubgroup"):
            a = m.attrib
            clashes = m.findall("clash")
            out.append({
                "chain": a.get("chain", ""), "resnum": _f(a.get("resnum")),
                "resname": a.get("resname", ""),
                "altcode": (a.get("altcode") or "").strip(),
                "model": a.get("model", ""),
                # The insertion code is part of the identity. Two residues
                # differing only by it share a chain and a number, so a
                # join on those two alone would attach one residue's
                # evidence to the other. An antibody numbering scheme
                # produces runs of them.
                "icode": (a.get("icode") or "").strip(),
                # density fit, as wwPDB computed it
                "rsrz": _f(a.get("rsrz")), "rscc": _f(a.get("rscc")),
                "rsr": _f(a.get("rsr")), "ediam": _f(a.get("EDIAm")),
                "owab": _f(a.get("owab")),
                # geometry flags
                "rama": a.get("rama", ""), "rota": a.get("rota", ""),
                "n_clashes": len(clashes),
                "worst_clash": max((abs(_f(c.get("clashmag")) or 0) for c in clashes),
                                   default=0.0),
                # The contact identifiers, kept so that the pairs can be
                # reconstructed. Each clash appears once under each
                # partner with a shared `cid`; without it only a
                # per-residue count remains. The PDF's contact table is
                # the only other source of the pairs, and text extraction
                # can break one of its rows across several lines, so the
                # XML is the more reliable of the two.
                "clash_ids": [c.get("cid") for c in clashes
                              if c.get("cid")],
                "clash_atoms": [c.get("atom") for c in clashes],
                "bonds_rmsz": _f(a.get("mogul_bonds_rmsz")),
                "angles_rmsz": _f(a.get("mogul_angles_rmsz")),
            })
        return out

    def geometry_outliers(self) -> dict:
        """Bond, angle, plane, torsion and ring outliers, with the residue
        each sits in.

        The XML is the source of record for these. They are children of
        `ModelledSubgroup`, so the residue context comes from the parent
        and nothing has to be joined on a printed table. The PDF prints the
        same rows, and text extraction can break one across several lines.

        Each element states the report's own expected value and sigma, as
        `mean` and `stdev`. A disagreement with a restraint library is
        therefore measured rather than inferred: the report's sigma is
        read, not back-calculated from its Z.

        On a report declaring none of a class: an empty list for it. That
        is a fact about the report and not a statement that the model has
        none, because a class a report does not assess is not a class it
        found clean.
        """
        out: dict = {"bond": [], "angle": [], "plane": [],
                     "torsion": [], "ring": []}
        # Two element families, one from each of two instruments, are
        # returned under shared class names.
        # `bond-outlier` and `angle-outlier` are standard geometry, which
        # the archive validates against Engh-Huber at |Z| > 5. The `mog-*`
        # family is Mogul, which it validates at |Z| > 2. They are put in
        # the same class because the report counts them in one list and the
        # PDF reader returns them in one class. Every row carries `source`,
        # so that a consumer applies the bar of the right instrument: the
        # same bond can be an outlier under one reference and not under the
        # other.
        tag = {"bond-outlier": ("bond", "standard_geometry"),
               "angle-outlier": ("angle", "standard_geometry"),
               "plane-outlier": ("plane", "standard_geometry"),
               "mog-bond-outlier": ("bond", "mogul"),
               "mog-angle-outlier": ("angle", "mogul"),
               "mog-torsion-outlier": ("torsion", "mogul"),
               "mog-ring-outlier": ("ring", "mogul")}
        for m in self.root.findall(".//ModelledSubgroup"):
            a = m.attrib
            where = {"chain": a.get("chain", ""),
                     "resnum": _f(a.get("resnum")),
                     "resname": a.get("resname", ""),
                     "icode": (a.get("icode") or "").strip(),
                     "altcode": (a.get("altcode") or "").strip()}
            for el, (cls, source) in tag.items():
                for o in m.findall(el):
                    oa = o.attrib
                    # The two families name every field differently.
                    # Standard geometry writes atom0..atom3, `obs` and `z`;
                    # Mogul writes a comma-separated `atoms`, `obsval` and
                    # `Zscore`. Each family is read with its own names: a
                    # row read with the other's names would hold only None
                    # values and still count as a flag.
                    if source == "mogul":
                        raw = oa.get("atoms")
                        if raw is None:
                            raise ValueError(
                                f"{el} carries no `atoms` attribute in "
                                f"{self.path}: the schema is not what this "
                                "reader was written against")
                        atoms = [x.strip() for x in raw.split(",") if x.strip()]
                        observed = _f(oa.get("obsval"))
                        # A Mogul torsion outlier carries no Z. It is
                        # flagged by how sparse the local distribution is,
                        # reported as `local_density`, so `z` is None for
                        # it: the instrument produces no such quantity.
                        z = _f(oa.get("Zscore"))
                    else:
                        atoms = [oa[k] for k in ("atom0", "atom1", "atom2",
                                                 "atom3") if k in oa]
                        observed = _f(oa.get("obs"))
                        z = _f(oa.get("z"))
                    out[cls].append({
                        **where, "atoms": atoms,
                        "observed": observed,
                        "z": z,
                        # The report's own expected value and sigma, as
                        # it states them. Those of a restraint library
                        # differ, and neither bounds the other.
                        "report_mean": _f(oa.get("mean")),
                        "report_stdev": _f(oa.get("stdev")),
                        "source": source,
                        # Mogul-only context, absent for standard geometry
                        # rather than zero: how many fragments the
                        # distribution was built from, and how far the
                        # nearest one sits.
                        "numobs": _f(oa.get("numobs")),
                        "mindiff": _f(oa.get("mindiff")),
                        "local_density": _f(oa.get("local_density")),
                    })
                    if cls == "plane":
                        # The report states which plane it measured: a
                        # side chain's own plane with its RMS deviation,
                        # or the peptide plane with its omega angle.
                        out[cls][-1].update({
                            "plane_type": oa.get("type"),
                            "plane_rmsd": _f(oa.get("planeRMSD")),
                            "omega": _f(oa.get("omega"))})
        return {**out,
                "n_bond": len(out["bond"]), "n_angle": len(out["angle"]),
                "n_plane": len(out["plane"]),
                "n_torsion": len(out["torsion"]), "n_ring": len(out["ring"]),
                "n_mogul": sum(1 for v in out.values() for r in v
                               if r["source"] == "mogul"),
                "n_standard_geometry": sum(1 for v in out.values() for r in v
                                           if r["source"] == "standard_geometry"),
                "what_this_is": (
                    "the bond, angle and plane outliers this report "
                    "declares, each with the residue it sits in and with "
                    "the report's OWN expected value and standard "
                    "deviation. An empty list means the report declares "
                    "none of that class, which is not a statement that the "
                    "model has none.")}

    def chiral_outliers(self) -> list:
        """The chirality outliers the report declares, one row per centre,
        each with the residue it sits in, the `atom` and the report's
        `problem` (WRONG HAND, PLANAR). An empty list means the report
        declares none, which is not a statement that the model has none.
        """
        out = []
        for m in self.root.findall(".//ModelledSubgroup"):
            a = m.attrib
            for o in m.findall("chiral-outlier"):
                out.append({"chain": a.get("chain", ""),
                            "resnum": _f(a.get("resnum")),
                            "resname": a.get("resname", ""),
                            "icode": (a.get("icode") or "").strip(),
                            "altcode": (a.get("altcode") or "").strip(),
                            "atom": o.get("atom", ""),
                            "atoms": [o.get("atom", "")],
                            "problem": o.get("problem", "")})
        return out

    def clash_pairs(self) -> dict:
        """Close contacts as pairs, rebuilt from the shared contact id.

        A clash is one fact about two residues, and the XML records it
        under each of them with a common `cid`. A count per residue
        therefore double-counts the contact and cannot say which two atoms
        are involved, which is what a depositor acts on and what a
        comparison between two reports has to match.

        Returns `{"pairs": [...], "n_pairs": n, "unpaired": [...],
        "n_unpaired": m}`. A pair carries both residues, both atoms, the
        distance and the overlap magnitude.

        An unpaired contact is reported, not dropped. A `cid` appearing
        once means one partner is outside the modelled subgroups this
        parser reads, most often a symmetry mate, and that is a fact about
        the contact rather than a parse failure. A `cid` appearing more
        than twice is recorded the same way, because it would mean the
        assumption behind this reconstruction does not hold.
        """
        by_cid: dict = {}
        for m in self.root.findall(".//ModelledSubgroup"):
            a = m.attrib
            who = {"chain": a.get("chain", ""),
                   "resnum": _f(a.get("resnum")),
                   "resname": a.get("resname", ""),
                   "icode": (a.get("icode") or "").strip(),
                   "altcode": (a.get("altcode") or "").strip()}
            for c in m.findall("clash"):
                cid = c.get("cid")
                if not cid:
                    continue
                by_cid.setdefault(cid, []).append(
                    {**who, "atom": c.get("atom", ""),
                     "dist": _f(c.get("dist")),
                     "clashmag": _f(c.get("clashmag"))})
        pairs, odd = [], []
        for cid, members in sorted(by_cid.items(), key=lambda kv: int(kv[0])):
            if len(members) == 2:
                x, y = members
                pairs.append({"cid": cid, "atom_1": x, "atom_2": y,
                              "dist": x["dist"], "clashmag": x["clashmag"]})
            else:
                odd.append({"cid": cid, "n_members": len(members),
                            "members": members})
        return {"pairs": pairs, "n_pairs": len(pairs),
                "unpaired": odd, "n_unpaired": len(odd),
                "what_this_is": (
                    "close contacts as pairs, rebuilt by matching the "
                    "shared contact id the XML records under each partner. "
                    "A contact whose id appears once has a partner outside "
                    "the modelled subgroups read here, most often a "
                    "symmetry mate; one appearing more than twice would "
                    "break the assumption this reconstruction rests on. "
                    "Both are listed in `unpaired` rather than dropped.")}

    @staticmethod
    def key_of(row) -> tuple:
        """The identity a report row and a model residue are joined on.

        One function, used on both sides of the join, so that the report
        side and the model side cannot build different keys. The
        alternate-location indicator is not in the key, by design: a
        report carries one row per conformer and a model holds them in one
        residue, so a key that included it would not join. Conformers are
        reconciled by the caller, which records that a position carried
        more than one.
        """
        chain = row["chain"] if isinstance(row, dict) else row[0]
        num = row["resnum"] if isinstance(row, dict) else row[1]
        ic = (row.get("icode") or "" if isinstance(row, dict)
              else (row[2] if len(row) > 2 else ""))
        return (str(chain), int(num), str(ic or "").strip())

    def rows(self, **kw) -> dict:
        """Every per-residue row, with every attribute the report carries.

        `residues()` above returns a fixed subset of fields. This delegates
        to `valreport_rows.rows`, which returns the whole attribute set the
        report declares, each measurement with its own status, in the form
        a per-residue consumer such as `refine.waters.triage` takes
        unchanged. The two are separate calls, and nothing `residues()`
        returns is affected.

        Imported inside the call because that module imports this one.
        """
        from . import valreport_rows
        return valreport_rows.rows(self, **kw)

    def programs(self) -> list[dict]:
        """The report's `program` elements: each step's name, version and
        the attributes it supplies.

        Delegates to `valreport_rows._programs`, so the per-residue reader
        and this one read the element the same way. Imported inside the
        call because that module imports this one.
        """
        from . import valreport_rows
        return valreport_rows._programs(self.root)

    def flagged(self) -> list[dict]:
        """Residues the report flags.

        A flag is a Ramachandran outlier, a rotamer outlier, an RSRZ above
        2.0, or at least one clash.
        """
        out = []
        for r in self.residues():
            reasons = []
            if r["rama"] == "OUTLIER":
                reasons.append("ramachandran")
            if r["rota"] == "OUTLIER":
                reasons.append("rotamer")
            if r["rsrz"] is not None and r["rsrz"] > 2.0:
                reasons.append("rsrz")
            if r["n_clashes"]:
                reasons.append("clash")
            if reasons:
                out.append({**r, "flags": reasons})
        return out
