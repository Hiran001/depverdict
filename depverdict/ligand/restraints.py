# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Will the refinement keep this ligand, and what to do when it will not.

This module answers the question behind "keep my existing ligands". A ligand
disappears from a refined model, or arrives with invented geometry, most
often because the refinement program had no restraint dictionary for the
component.

Two libraries answer two different questions:

  the CCD             defines the component for the archive. Checked in
                      `depverdict.checks.ligand`.
  the monomer library defines it for REFMAC. Checked here. A component can be
                      valid CCD chemistry and absent from the monomer library.
                      That is the case in which it goes missing.

AceDRG generates the missing dictionary from the CCD definition or from a
SMILES. It is driven here under the contract every writing operation in the
package follows: output goes into a directory the caller names, never beside
an input, and the result is checked rather than assumed. A generated
dictionary whose atom names do not match the model's is worse than none,
because refinement then either renames atoms or refuses, and the failure is
attributed to the model.
"""
from __future__ import annotations

import json
import pathlib
import shutil

from .ccd import CCDNotFound, shared, PLACEHOLDER_CODES
from .. import ccp4 as _ccp4
from ..safety import ReadOnlyGuard


class AceDRGNotFound(RuntimeError):
    #: AceDRG serves only the routes that generate a dictionary
    #: (`depverdict.refusal`).
    scope = "ROUTE"
    pass


class AceDRGFailed(RuntimeError):
    pass



class AceDRGDefect(AceDRGFailed):
    """AceDRG failed through a defect in AceDRG, not through a bad input.

    A subclass of `AceDRGFailed`, so a caller that catches the parent
    handles this as well. It adds a type a caller may distinguish and a
    `defect` attribute carrying the evidence, so that the advice given to
    a depositor can say where the fault lies. The outcome is the same: the
    generation failed.
    """

    def __init__(self, message: str, defect: dict | None = None):
        super().__init__(message)
        self.defect = defect or {}

def ccp4_root() -> pathlib.Path | None:
    """The CCP4 installation root, as `depverdict.ccp4.root` finds it."""
    return _ccp4.root()


def find_acedrg() -> str:
    w = shutil.which("acedrg")
    if w:
        return w
    root = ccp4_root()
    if root and (root / "bin" / "acedrg").exists():
        return str(root / "bin" / "acedrg")
    raise AceDRGNotFound(
        "acedrg not found. It ships with CCP4. Source the CCP4 setup script, "
        "for example: source /opt/xtal/ccp4-9/bin/ccp4.setup-sh")


def coverage(codes) -> dict:
    """Which components REFMAC already knows, and which need a dictionary.

    `codes` is an iterable of component codes, or a gemmi Structure.
    """
    if hasattr(codes, "__getitem__") and not isinstance(codes, (list, tuple, set)):
        from .inventory import inventory
        codes = {i.code for i in inventory(codes)}
    codes = sorted({(c or "").strip().upper() for c in codes if c})
    try:
        ccd = shared()
    except CCDNotFound as e:
        return {"available": False, "why": str(e), "components": {}}
    out = {"available": True,
           "monomer_library": str(ccd.monomer_library) if ccd.monomer_library
                              else None,
           "components": {}}
    for c in codes:
        comp = ccd.get(c)
        in_lib = ccd.in_monomer_library(c)
        out["components"][c] = {
            "in_ccd": comp is not None,
            "in_monomer_library": in_lib,
            "monomer_path": (str(ccd.monomer_path(c))
                             if ccd.monomer_path(c) else None),
            "needs_restraints": bool(in_lib is False),
            "placeholder": c in PLACEHOLDER_CODES,
        }
    need = [c for c, v in out["components"].items() if v["needs_restraints"]]
    out["needs_restraints"] = need
    out["note"] = (
        "A component absent from the monomer library will be refined "
        "unrestrained or dropped, depending on the program and its keywords. "
        "That is the usual way a ligand goes missing from a refined model, and "
        "it is why depverdict.refine.refmac compares the ligand inventory before "
        "and after every run."
        if need else
        "Every component has a dictionary REFMAC can read."
        if out["monomer_library"] else
        "No monomer library was found, so coverage is UNKNOWN rather than "
        "complete.")
    return out


#: What AceDRG prints when RDKit finds no starting conformer for a
#: component. It then exits non-zero and writes no dictionary. The failure
#: is of the search for a shape and says nothing about the chemistry.
NO_STARTING_CONFORMER = "RDKit failed in generating initial conformers"

#: The two coordinate sets a CCD entry can carry.
_CCD_COORDINATES = (
    ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal",
     "pdbx_model_Cartn_z_ideal"),
    ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z"))


def _ccd_carries_coordinates(path) -> bool:
    """Whether a CCD component file gives a number for x, y and z of every
    heavy atom, in either of the coordinate sets an entry can carry."""
    import math
    import gemmi
    for b in gemmi.cif.read(str(path)):
        for xyz in _CCD_COORDINATES:
            rows = [r for r in b.find("_chem_comp_atom.",
                                      ["type_symbol", *xyz])
                    if gemmi.cif.as_string(r[0]).strip().upper()
                    not in ("H", "D")]
            if rows and all(math.isfinite(gemmi.cif.as_number(r[i]))
                            for r in rows for i in (1, 2, 3)):
                return True
    return False


def generate(out_dir: str, code: str = "", smiles: str = "",
             name: str = "", guard: ReadOnlyGuard | None = None,
             timeout: int = 1800) -> dict:
    """Make a restraint dictionary with AceDRG, into `out_dir`.

    Exactly one source: a CCD `code`, or a `smiles`. The SMILES route is for
    a compound with no CCD entry. It produces atom names of AceDRG's choosing,
    which will not match an existing model, so the result carries a `warning`
    and the atom-renaming step in `depverdict.ligand.edit` reconciles them.

    Postconditions. `AceDRGFailed` is raised when AceDRG exits non-zero or
    writes no dictionary (as `AceDRGDefect` where its internal log carries
    the signature of a known AceDRG defect) and when the dictionary written
    defines no heavy atom. The dictionary is parsed and its block names are
    returned in `blocks`. When the CCD was the source, the heavy-atom names
    are compared with the CCD's and a difference is reported in
    `atom_names_match_ccd` and `warning`.

    Starting shape. AceDRG searches for its own starting conformer. Where a
    run from a CCD `code` stops because none was found
    (`NO_STARTING_CONFORMER`) and the CCD entry carries coordinates, AceDRG
    is run once more from those coordinates (`-p`). `starting_conformer`
    names which was used, and the first run's log is kept beside the second
    (`first_attempt_log`). No other failure is retried, and a component
    whose first run succeeds is generated exactly as before.
    """
    exe = find_acedrg()
    guard = guard or ReadOnlyGuard()
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = (code or "").strip().upper()
    if bool(code) == bool(smiles):
        raise ValueError("give exactly one of code= or smiles=")

    # The monomer name becomes part of four file names, so it is validated
    # as a file-name component rather than accepted as free text. A
    # component code is alphanumeric by the archive's own rule. Letters,
    # digits and underscores are accepted, and any other character would
    # reach the filesystem through a path built from the name.
    def _component_name(value: str, what: str) -> str:
        if not value or not value.replace("_", "").isalnum():
            raise ValueError(
                f"{what} must be alphanumeric, and {value!r} is not. "
                f"It becomes the name of the files this writes.")
        return value

    expected_atoms: set = set()
    if code:
        ccd = shared()
        comp = ccd.get(code)
        if comp is None:
            raise AceDRGFailed(
                f"{code} is not in the CCD at {ccd.path}, so there is no "
                f"definition to build restraints from. Supply smiles= instead, "
                f"and request a new component through OneDep.")
        _component_name(code, "a component code")
        src = out / f"{code}_ccd.cif"
        src.write_text(ccd.block_text(code) or "")
        expected_atoms = comp.heavy_atom_names
        args = [exe, "-c", str(src), "-r", code, "-o", str(out / code)]
        mon = code
    else:
        mon = _component_name((name or "LIG").strip().upper()[:5],
                              "a monomer name")
        src = out / f"{mon}.smi"
        src.write_text(smiles.strip() + "\n")
        args = [exe, "-i", str(src), "-r", mon, "-o", str(out / mon)]

    # Run through the shared CCP4 runner in depverdict/ccp4.py, which sources
    # CCP4's own setup script. AceDRG reads CBIN among the variables that
    # script sets, so supplying one or two by hand is not sufficient.
    proc, how = _ccp4.run(args, timeout=timeout, cwd=str(out),
                          extra_env={"CCP4_SCR": str(out)})
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (out / f"acedrg_{mon}.log").write_text(log)

    produced = out / f"{mon}.cif"
    start, first_log, retry_note = "acedrg's own search", None, ""
    if (code and not produced.is_file() and NO_STARTING_CONFORMER in log):
        if _ccd_carries_coordinates(src):
            first_log = out / f"acedrg_{mon}_first_attempt.log"
            first_log.write_text(log)
            # The classifier reads AceDRG's internal log from `<mon>_TMP`, so
            # what the first run left there is moved out of its reach.
            tmp = out / f"{mon}_TMP"
            if tmp.is_dir():
                import shutil
                old = out / f"{mon}_first_attempt"
                shutil.rmtree(old, ignore_errors=True)
                tmp.rename(old)
            start = "the CCD entry's coordinates"
            proc, how = _ccp4.run(args + ["-p"], timeout=timeout,
                                  cwd=str(out),
                                  extra_env={"CCP4_SCR": str(out)})
            log = (proc.stdout or "") + "\n" + (proc.stderr or "")
            (out / f"acedrg_{mon}.log").write_text(log)
            retry_note = (
                f" AceDRG found no starting conformer on its own ({first_log})"
                f" and was run again from the CCD entry's coordinates; this "
                f"is the second run.")
        else:
            retry_note = (
                " AceDRG found no starting conformer, and the CCD entry does "
                "not carry coordinates for every heavy atom to start from.")
    if proc.returncode != 0 or not produced.is_file():
        base = (
            f"acedrg exited {proc.returncode} and {produced} was not written "
            f"(run {how}; CCP4 at {_ccp4.root()}).{retry_note} "
            f"Log: {out / f'acedrg_{mon}.log'}. Last lines:\n"
            + "\n".join(log.strip().splitlines()[-12:]))
        # The failure is attributed. The message above covers both an
        # impossible input and a defect in AceDRG, and only the first is
        # a reason to rebuild the ligand. AceDRG's internal log
        # distinguishes them. It is not the log captured above: AceDRG
        # writes the detail to its own _TMP directory. In the known
        # defect the exit code is 0, so the condition that reaches this
        # branch is `not produced.is_file()`.
        from depverdict.ligand import acedrg_defects
        verdict = acedrg_defects.classify(out, mon)
        if verdict["verdict"] == "DEFECT":
            raise AceDRGDefect(
                base
                + "\n\nTHIS IS A DEFECT IN ACEDRG, NOT A PROBLEM WITH THE "
                  "LIGAND.\n"
                + f"  what: {verdict['what_it_is']}\n"
                + f"  whose: {verdict['whose_fault']}\n"
                + f"  next: {verdict['what_to_do']}\n"
                + f"  reproduces with: {verdict['reproduces_with']}\n"
                + "  evidence from acedrg's own log:\n    "
                + "\n    ".join(verdict["evidence"][:3]),
                defect=verdict)
        raise AceDRGFailed(base)

    # ---- postconditions ------------------------------------------------
    import gemmi
    doc = gemmi.cif.read(str(produced))
    blocks = [b.name for b in doc]
    got_atoms: set = set()
    for b in doc:
        for row in b.find("_chem_comp_atom.", ["atom_id", "type_symbol"]):
            if gemmi.cif.as_string(row[1]).strip().upper() != "H":
                got_atoms.add(gemmi.cif.as_string(row[0]).strip())
    if not got_atoms:
        raise AceDRGFailed(
            f"{produced} has no _chem_comp_atom rows: acedrg reported success "
            f"and produced a dictionary that defines nothing. A transformation "
            f"that can silently decline to transform needs a check that it did.")
    result = {
        "acedrg": exe,
        "ran_via": how,
        "component": mon,
        "dictionary": str(produced),
        "log": str(out / f"acedrg_{mon}.log"),
        "starting_conformer": start,
        "first_attempt_log": str(first_log) if first_log else None,
        "blocks": blocks,
        "n_heavy_atoms_defined": len(got_atoms),
        "atom_names": sorted(got_atoms),
        "inputs_unchanged": guard.verify_unchanged(),
        "refmac_usage": f"refmac5 ... LIBIN {produced}",
    }

    # A dictionary that was written is checked for the same AceDRG defect,
    # which has two outcomes. One stops the run and is reported by the
    # failure branch above. The other lets the run finish and stores a
    # torsion restraint for atoms other than the ones AceDRG selected. On
    # one measured molecule that restraint is 179.2 degrees from the
    # geometry in the same file. The run shows no other sign of it, so
    # this is the only place it is reported.
    #
    # It is a warning on the result rather than an exception: the
    # dictionary exists and may be the only one obtainable, so the decision
    # to use it stays with the caller.
    from depverdict.ligand import acedrg_defects
    suspect = acedrg_defects.classify(out, mon)
    result["acedrg_defect"] = suspect["verdict"]
    if suspect["verdict"] == "DEFECT":
        # The message has its own key. `warning` is set by the branches
        # below for the SMILES atom-name caveat and for an atom-set
        # mismatch, and the last writer wins, so a shared key would lose
        # this message. One key per concern is the module's convention.
        #
        # The wording is limited to what the log establishes: the condition
        # that triggers the defect occurred during this run. Whether this
        # build acts on it is not established, because a build carrying the
        # upstream fix prints the same lines. The message therefore does
        # not say the dictionary was written by an affected AceDRG.
        result["acedrg_defect_warning"] = (
            "During this run AceDRG looked up a torsion in a container it "
            "had removed an entry from, which is the condition under which "
            "a known defect in its torsion handling stores a different "
            "torsion about the same bond from the one it selected. The run "
            "did not fail and nothing in the dictionary is marked. "
            f"{suspect['what_it_is']} "
            f"Evidence from acedrg's own log: "
            f"{'; '.join(suspect['evidence'][:2])}. "
            f"{suspect['how_to_tell_if_this_build_is_affected']} "
            "A connectivity check will not settle it either: the wrongly "
            "stored row is another genuine torsion about the same bond, so "
            "it is a valid bonded path. Measured on six molecules that "
            "complete under both an affected and a fixed build, all six "
            "store different torsions and a bonded-path check passes on "
            "all twelve dictionaries. Check the torsion list against the "
            "coordinates in the same file before refining against it.")
        result["acedrg_defect_detail"] = suspect

    if expected_atoms:
        missing = sorted(expected_atoms - got_atoms)
        extra = sorted(got_atoms - expected_atoms)
        result["atom_names_match_ccd"] = not missing and not extra
        result["atom_names_missing_vs_ccd"] = missing
        result["atom_names_extra_vs_ccd"] = extra
        if missing or extra:
            result["warning"] = (
                "The generated dictionary's atom names do not match the CCD "
                "entry. Refining a model that uses CCD names against this "
                "dictionary will fail or silently rename atoms. Reconcile the "
                "names before refining.")
    else:
        result["atom_names_match_ccd"] = None
        result["warning"] = (
            "Built from a SMILES, so the atom names are AceDRG's and will not "
            "match an existing model. Use ligand_identity to derive the "
            "mapping from connectivity, then fix_ligands with rename_atoms.")
    return result


#: The directory, inside a decision loop's run directory, that holds the
#: dictionaries `generate_missing` writes, one subdirectory per component,
#: and the merged file the run's routes are given.
GENERATED_DIR = "generated_dictionaries"

#: The merged dictionary's file name inside `GENERATED_DIR`.
MERGED_NAME = "run_dictionary.cif"

#: The record each cached component directory carries, compared before a
#: cached dictionary is reused.
GENERATION_RECORD = "generation.json"


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _acedrg_version(cwd: str) -> dict:
    """AceDRG's own version lines, read with its scratch directory inside
    `cwd`: the program writes `AcedrgOut_TMP` into its working directory."""
    import re as _re
    exe = find_acedrg()
    out = {"program": exe}
    try:
        proc, _how = _ccp4.run([exe, "--version"], timeout=300, cwd=cwd)
        text = (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:                                 # noqa: BLE001
        out["could_not_read"] = f"{type(exc).__name__}: {exc}"[:300]
        return out
    for key, pat in (("version", r"ACEDRG version:\s*(\S+)"),
                     ("database", r"ACEDRG database:\s*(\S+)"),
                     ("rdkit", r"RDKit version:\s*(\S+)")):
        m = _re.search(pat, text)
        out[key] = m.group(1) if m else None
    return out


#: AceDRG defect-classifier verdicts under which a written dictionary is not
#: used: DEFECT, the condition of the known torsion defect occurred during
#: the run; NO_LOG, the classifier could not read AceDRG's log, so that
#: condition is not excluded.
ACEDRG_VERDICTS_NOT_USED = ("DEFECT", "NO_LOG")


def _dictionary_contents(path) -> dict:
    """Atom names (heavy and all), and the number of bond rows, over every
    block of a dictionary file."""
    import gemmi
    heavy, every, n_bonds = set(), set(), 0
    for b in gemmi.cif.read(str(path)):
        for row in b.find("_chem_comp_atom.", ["atom_id", "type_symbol"]):
            name = gemmi.cif.as_string(row[0]).strip()
            every.add(name)
            if gemmi.cif.as_string(row[1]).strip().upper() not in ("H", "D"):
                heavy.add(name)
        n_bonds += len(b.find("_chem_comp_bond.", ["atom_id_1"]))
    return {"heavy": heavy, "every": every, "n_bonds": n_bonds}


#: The `_chem_comp.group` a dictionary generated for an amino acid in a
#: polymer chain is given. AceDRG writes NON-POLYMER for every component;
#: under that group REFMAC joins the residue to its neighbours with a
#: generic link (C-N 1.420 A, "This link may be suboptimal") instead of the
#: peptide link (1.329 A) the monomer library's own amino acids take, so a
#: refinement would stretch both peptide bonds. The library gives its
#: modified amino acids, L and D alike, the group `peptide`.
POLYMER_PEPTIDE_GROUP = "peptide"


def polymer_group(code: str, ccd_type: str | None, model_names: dict) -> tuple:
    """(group or None, why) for a component a model carries in a polymer
    chain: `POLYMER_PEPTIDE_GROUP` where its CCD type is a peptide-linking
    type, or where every copy in the model carries N, CA and C; None
    otherwise (a nucleotide, a saccharide), which leaves AceDRG's group."""
    t = (ccd_type or "").upper()
    if "PEPTIDE LINKING" in t:
        return POLYMER_PEPTIDE_GROUP, f"the CCD types {code} {ccd_type!r}"
    copies = list((model_names or {}).get(code, {}).values())
    if copies and all({"N", "CA", "C"} <= set(c) for c in copies):
        return POLYMER_PEPTIDE_GROUP, (
            f"the CCD types {code} {ccd_type!r}, and every copy the model "
            f"places in a polymer chain carries N, CA and C")
    return None, (f"the CCD types {code} {ccd_type!r} and the model's copies "
                  f"do not all carry N, CA and C, so AceDRG's group is kept")


def set_dictionary_group(path: str, code: str, group: str) -> str:
    """Set `_chem_comp.group` of `code`'s comp_list row in the dictionary at
    `path`, in place, and return the group it held. Raises where the row is
    not found, so a group is never silently left unset."""
    import gemmi
    doc = gemmi.cif.read(str(path))
    blk = doc.find_block("comp_list")
    if blk is None:
        raise AceDRGFailed(f"{path} has no comp_list block, so the group of "
                           f"{code} cannot be set")
    tab = blk.find("_chem_comp.", ["id", "group"])
    rows = [r for r in tab if gemmi.cif.as_string(r[0]).strip().upper()
            == code.upper()]
    if len(rows) != 1:
        raise AceDRGFailed(f"{path} lists {code} in {len(rows)} comp_list "
                           f"row(s), so its group cannot be set")
    old = gemmi.cif.as_string(rows[0][1])
    rows[0][1] = group
    doc.write_file(str(path))
    return old


def _model_heavy_names(model: str, codes) -> dict:
    """{code: {"<chain>/<seqid>": set(heavy-atom names)}} for every copy of
    each code in the model's first model."""
    import gemmi
    want = {str(c).upper() for c in codes}
    st = gemmi.read_structure(str(model))
    out: dict = {c: {} for c in want}
    for ch in st[0]:
        for res in ch:
            c = res.name.strip().upper()
            if c in want:
                out[c][f"{ch.name}/{res.seqid.num}{res.seqid.icode.strip()}"] = {
                    a.name for a in res if a.element.name not in ("H", "D")}
    return out


def dictionary_not_usable(entry: dict, code: str,
                          model_names: dict | None) -> str | None:
    """Why a dictionary generated for `code` is not used, or None where it
    is: AceDRG's classifier reads DEFECT or NO_LOG; the dictionary defines
    more than one atom and no bond; or a copy of `code` in the model carries
    a heavy-atom name the dictionary does not define."""
    verdict = entry.get("acedrg_defect")
    if verdict in ACEDRG_VERDICTS_NOT_USED:
        return (f"AceDRG's own log classifier reads {verdict} for {code} "
                + ("(the condition of its known torsion defect occurred "
                   "during this run)" if verdict == "DEFECT" else
                   "(its log could not be read, so the known torsion "
                   "defect is not excluded)")
                + ", so the dictionary is not used")
    try:
        got = _dictionary_contents(entry["dictionary"])
    except Exception as exc:                                 # noqa: BLE001
        return (f"AceDRG's dictionary for {code} could not be read: "
                f"{type(exc).__name__}: {exc}")[:600]
    if got["n_bonds"] == 0 and len(got["every"]) > 1:
        return (f"AceDRG's dictionary for {code} defines "
                f"{len(got['every'])} atoms and no bond, so it would "
                f"restrain nothing between them; not used")
    extra = {where: sorted(names - got["heavy"])
             for where, names in ((model_names or {}).get(code) or {}).items()
             if names - got["heavy"]}
    if extra:
        return (f"the model's {code} carries heavy atom(s) AceDRG's "
                f"dictionary for {code} does not define ("
                + "; ".join(f"{w}: {', '.join(n)}"
                            for w, n in sorted(extra.items()))
                + "), so a refinement would refuse or rename them; not used")
    return None


def _modified_date(block_text: str | None) -> str | None:
    for line in (block_text or "").splitlines():
        if line.startswith("_chem_comp.pdbx_modified_date"):
            parts = line.split()
            return parts[1].strip("\"'") if len(parts) > 1 else None
    return None


def components_needing_restraints(model: str,
                                  libin: str | None = None) -> dict:
    """The components of `model` that a refinement has no dictionary for:
    absent from the CCP4 monomer library and not defined by `libin`.

    Every non-polymer component is considered, and every component of a
    polymer chain as well: a modified residue the library lacks stops the
    refinement exactly as a ligand does ("New ligand has been
    encountered"). Polymer components the library holds, which is every
    standard residue, are not listed. Water is not a component here. A
    component whose presence in the monomer library cannot be decided (no
    library found) is listed under `undecided` and is not counted as
    needing one, because generating a dictionary the library may already
    hold would replace its restraints.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    codes = sorted({res.name.strip().upper() for ch in st[0] for res in ch
                    if res.entity_type == gemmi.EntityType.NonPolymer
                    and res.name.strip().upper() not in ("HOH", "DOD",
                                                         "WAT")})
    polymer_codes = sorted({res.name.strip().upper() for ch in st[0]
                            for res in ch
                            if res.entity_type == gemmi.EntityType.Polymer}
                           - set(codes))
    defined: list = []
    if libin:
        from .. import dictionaries as _dicts
        try:
            defined = _dicts.components_in(str(libin))
        except Exception:                                    # noqa: BLE001
            defined = []
    cov = coverage(codes + polymer_codes)
    comps = cov.get("components") or {}
    need = [c for c in codes + polymer_codes if c not in defined
            and (comps.get(c) or {}).get("in_monomer_library") is False]
    undecided = [c for c in codes + polymer_codes if c not in defined
                 and (comps.get(c) or {}).get("in_monomer_library") is None]
    return {"non_polymer_components": codes,
            "polymer_components": polymer_codes,
            "polymer_components_needing_a_dictionary": sorted(
                set(need) & set(polymer_codes)),
            "defined_by_the_runs_dictionary": sorted(set(codes)
                                                     & set(defined)),
            "monomer_library": cov.get("monomer_library"),
            "coverage_available": cov.get("available"),
            "coverage_why_not": cov.get("why"),
            "needs_a_dictionary": need,
            "undecided": undecided}


def generate_missing(model: str, out_dir: str, libin: str | None = None,
                     timeout: int = 1800) -> dict:
    """Dictionaries for the components a refinement of `model` has none
    for, generated from the CCD and merged with `libin`.

    For each code in `components_needing_restraints(model, libin)`,
    `generate(code=...)` writes into `out_dir/<code>`; a directory that
    already holds a dictionary generated for that code from the same CCD
    copy (`GENERATION_RECORD`) is reused rather than regenerated. Where
    any was generated, `libin` and the generated files are merged
    (`dictionaries.merge`) into `out_dir/MERGED_NAME`, and `libin` in the
    returned record is that file; otherwise it is the `libin` given.

    Each generated dictionary is recorded with its source (the CCD), the
    CCD copy it was built from (path, digest, component count, newest
    revision) and that component's own revision date, AceDRG's version,
    and the dictionary's digest. A dictionary is DERIVED INPUT: it is as
    current as the CCD copy and the AceDRG build named beside it.

    Never raises. Where AceDRG cannot run for a component (not installed,
    the code absent from the CCD copy, AceDRG failing, or atom names that
    differ from the CCD's), or where the dictionary it writes is not usable
    (`dictionary_not_usable`: AceDRG's own classifier reads DEFECT or
    NO_LOG, no bond between its atoms, or a heavy atom of the model's copy
    that it does not define), the component is listed under
    `could_not_run` with the reason and gets no dictionary, so a
    refinement declines it as it would have without this step. Where the
    merge fails, nothing generated is used and the reason is recorded.
    """
    rec = {
        "what_this_is": (
            "restraint dictionaries generated by AceDRG from the CCD for "
            "the components the CCP4 monomer library lacks (ligands and "
            "modified residues), merged with the run's own dictionary into the file every "
            "refinement in this run is given"),
        "derived_input": (
            "each dictionary is derived from the CCD copy and the AceDRG "
            "build named here, and is as current as they are"),
        "out_dir": str(out_dir), "libin_given": (str(libin) if libin
                                                 else None),
        "libin": str(libin) if libin else None,
        "generated": {}, "could_not_run": {}, "merged": None}
    try:
        need = components_needing_restraints(model, libin)
    except Exception as exc:                                 # noqa: BLE001
        rec["could_not_run"]["*"] = (
            f"the components needing a dictionary could not be listed: "
            f"{type(exc).__name__}: {exc}"[:600])
        return rec
    rec["components"] = need
    codes = need["needs_a_dictionary"]
    polymer_codes = set(need.get("polymer_components") or [])
    if codes:
        try:
            model_names = _model_heavy_names(model, codes)
        except Exception as exc:                             # noqa: BLE001
            for c in codes:
                rec["could_not_run"][c] = (
                    f"the model's atom names for {c} could not be read, so "
                    f"a generated dictionary could not be compared with "
                    f"them: {type(exc).__name__}: {exc}")[:600]
            return rec
    if not codes:
        rec["why_nothing_generated"] = (
            "every component has a dictionary the refinement "
            "can read" if need.get("coverage_available")
            else "the monomer library or the CCD could not be consulted: "
                 + str(need.get("coverage_why_not") or ""))
        return rec
    # Before any component: the CCD copy, its identity, AceDRG's location.
    # A failure here is every needed component's could-not-run.
    try:
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ccd = shared()
        bd = ccd.build_date()
        ccd_rec = {"path": str(ccd.path), "sha256": _sha256(ccd.path),
                   "components": len(ccd), "newest_revision": bd.get("date"),
                   "revision_source": bd.get("source"),
                   "currency": bd.get("text")}
        rec["ccd"] = ccd_rec
        find_acedrg()
        rec["acedrg"] = _acedrg_version(str(out))
    except Exception as exc:                                 # noqa: BLE001
        why = ("no CCD copy" if isinstance(exc, CCDNotFound) else
               "AceDRG is not available" if isinstance(exc, AceDRGNotFound)
               else "the CCD copy or AceDRG could not be read")
        for c in codes:
            rec["could_not_run"][c] = (
                f"{why}: {type(exc).__name__}: {exc}"[:600])
        return rec

    def _one(code: str):
        """(entry, None) for a dictionary made or reused for `code`, or
        (None, the reason) where none could be."""
        cdir = out / code
        marker = cdir / GENERATION_RECORD
        entry = None
        try:
            prev = json.loads(marker.read_text()) if marker.is_file() \
                else None
        except (OSError, ValueError):
            prev = None
        _group, _group_why = (polymer_group(
            code, getattr(ccd.get(code), "type", None), model_names)
            if code in polymer_codes else (None, None))
        if (isinstance(prev, dict) and prev.get("code") == code
                and prev.get("polymer_group") == _group
                and prev.get("ccd_sha256") == ccd_rec["sha256"]
                and pathlib.Path(str(prev.get("dictionary"))).is_file()
                and _sha256(prev["dictionary"])
                == prev.get("dictionary_sha256")):
            entry = dict(prev, reused_from_cache=True)
            refused = dictionary_not_usable(entry, code, model_names)
            if refused:
                return None, refused
        else:
            try:
                g = generate(str(cdir), code=code, timeout=timeout)
            except Exception as exc:                         # noqa: BLE001
                # Any failure, not only the generator's own: a timeout, a
                # CCP4 that cannot be entered, an output that does not
                # parse. Each is this component's could-not-run.
                return None, (f"AceDRG could not make a dictionary for "
                              f"{code}: {type(exc).__name__}: {exc}")[:1200]
            _group_was = None
            if _group:
                # A polymer residue: the group decides how the refinement
                # joins it to its neighbours (`POLYMER_PEPTIDE_GROUP`).
                _group_was = set_dictionary_group(g["dictionary"], code,
                                                  _group)
            if g.get("atom_names_match_ccd") is False:
                return None, (
                    f"AceDRG's dictionary for {code} names atoms the CCD "
                    f"entry does not (missing {g.get('atom_names_missing_vs_ccd')}"
                    f", extra {g.get('atom_names_extra_vs_ccd')}), so a "
                    f"model carrying the CCD's names would be renamed or "
                    f"refused against it; not used")
            entry = {
                "code": code, "source": "the CCD, through AceDRG",
                "ccd_path": ccd_rec["path"],
                "ccd_sha256": ccd_rec["sha256"],
                "ccd_newest_revision": ccd_rec["newest_revision"],
                "component_modified_date": _modified_date(
                    ccd.block_text(code)),
                "acedrg_version": rec["acedrg"].get("version"),
                "acedrg_database": rec["acedrg"].get("database"),
                "dictionary": g["dictionary"],
                "dictionary_sha256": _sha256(g["dictionary"]),
                "log": g.get("log"),
                "starting_conformer": g.get("starting_conformer"),
                "first_attempt_log": g.get("first_attempt_log"),
                "n_heavy_atoms_defined": g.get("n_heavy_atoms_defined"),
                "atom_names_match_ccd": g.get("atom_names_match_ccd"),
                "acedrg_defect": g.get("acedrg_defect"),
                "acedrg_defect_warning": g.get("acedrg_defect_warning"),
                "polymer_group": _group,
                "polymer_group_why": _group_why,
                "group_acedrg_wrote": _group_was}
            # Tested before it is cached or used: a dictionary that fails
            # is this component's could-not-run and is never cached.
            refused = dictionary_not_usable(entry, code, model_names)
            if refused:
                return None, refused
            try:
                marker.write_text(json.dumps(entry, indent=1) + "\n")
            except OSError:
                pass
            entry["reused_from_cache"] = False
        return entry, None

    for code in codes:
        try:
            entry, why = _one(code)
        except Exception as exc:                             # noqa: BLE001
            entry, why = None, (f"the dictionary for {code} could not be "
                                f"made or recorded: {type(exc).__name__}: "
                                f"{exc}")[:1200]
        if entry is None:
            rec["could_not_run"][code] = why
        else:
            rec["generated"][code] = entry
    if not rec["generated"]:
        return rec
    from .. import dictionaries as _dicts
    paths = ([str(libin)] if libin else []) + [
        e["dictionary"] for e in rec["generated"].values()]
    try:
        merged = _dicts.merge(paths, str(out / MERGED_NAME))
    except Exception as exc:                                 # noqa: BLE001
        rec["merged"] = {"failed": f"{type(exc).__name__}: {exc}"[:1200]}
        for c in list(rec["generated"]):
            rec["could_not_run"][c] = (
                f"a dictionary was generated for {c} and could not be "
                f"merged with the run's own, so it is not used: "
                f"{rec['merged']['failed']}")
        rec["generated_but_not_used"] = rec.pop("generated")
        rec["generated"] = {}
        return rec
    rec["merged"] = {"output": merged["output"], "from": merged["from"],
                     "defines": merged["defines"],
                     "sha256": _sha256(merged["output"])}
    rec["libin"] = merged["output"]
    return rec


def available() -> dict:
    """For --doctor: can this machine make a missing dictionary."""
    out = {"acedrg": None, "ccp4_root": None, "monomer_library": None}
    try:
        out["acedrg"] = find_acedrg()
    except AceDRGNotFound:
        pass
    r = ccp4_root()
    out["ccp4_root"] = str(r) if r else None
    try:
        out["monomer_library"] = (str(shared().monomer_library)
                                  if shared().monomer_library else None)
    except CCDNotFound:
        pass
    out["can_generate_restraints"] = bool(out["acedrg"])
    return out
