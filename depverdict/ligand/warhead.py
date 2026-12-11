# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does this ligand carry a group that could form a covalent bond?

A difference peak at bonding distance from a catalytic nucleophile has two
different readings. If the ligand carries an electrophile, the complex may
be covalent and modelled as non-covalent, which means a missing
`struct_conn` and a different refinement. If it carries none, the same peak
is a modelling error at that site and nothing should be bonded. The
question is answered from the ligand's connectivity rather than from the
density, so the answer is independent of the peak it is used to interpret.

Reading a negative result. A ligand that matches none of the patterns is
not established to be non-covalent: the pattern set below is finite and
hand-written and does not cover all reactive chemistry. The result
therefore names the patterns that were applied and their count, so that a
caller sees what was searched.

On an empty input: a component with no bond between heavy atoms raises
`WarheadScanUnavailable` with the reason, and is never reported as free of
warheads.
"""
from __future__ import annotations

import gemmi

try:
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _HAVE_RDKIT = True
except ImportError:  # pragma: no cover - environment without rdkit
    _HAVE_RDKIT = False


class WarheadScanUnavailable(RuntimeError):
    """Raised rather than returning "no warhead" when the scan cannot run."""
    #: The warhead scan serves only its own route (`depverdict.refusal`).
    scope = "ROUTE"


#: Electrophilic groups that react with an active-site nucleophile, each
#: with the nucleophile it is known to target and a short statement of the
#: chemistry. The groups relevant to beta-lactamase inhibitors are listed
#: first.
#:
#: The SMARTS are narrow by design. A broad pattern that matches any
#: carbonyl would report every amide as a warhead, and a scan that fires on
#: every ligand separates nothing.
WARHEADS = (
    # The pattern constrains ring size, not ring count. The r4 primitive
    # requires a four-membered ring and says nothing about fusion. A
    # penicillin, cephalosporin or carbapenem carries its beta-lactam
    # fused to a second ring, so those atoms are in two rings, and a
    # ring-count primitive such as [C;R1] would match a monocyclic
    # beta-lactam and no fused one.
    ("beta_lactam", "[#6;r4](=O)[#7;r4][#6;r4][#6;r4]",
     "serine", "a four-membered beta-lactam: the ring strain makes the "
     "carbonyl acylate a serine nucleophile. The canonical warhead for "
     "every penicillin, cephalosporin and carbapenem"),
    ("diazabicyclooctane", "O=C1N2CCC[C;R2]2CN1",
     "serine", "a DBO, as in avibactam: carbamoylates a serine and can "
     "recyclise, so the adduct is reversible"),
    ("boronic_acid_or_ester", "[#5]([#8])[#8]",
     "serine", "boron accepts the serine oxygen to form a tetrahedral "
     "boronate, a transition-state analogue"),
    ("phosphonate_ester", "[#15](=O)([#8])[#8]",
     "serine", "phosphonylates a serine, as in the organophosphate "
     "inhibitors of serine hydrolases"),
    ("sulfonyl_fluoride", "S(=O)(=O)F",
     "serine, tyrosine, lysine", "sulfonylates a nucleophile; fluoride "
     "is the leaving group"),
    ("aldehyde", "[CX3H1](=O)[#6]",
     "serine, cysteine", "forms a reversible hemiacetal or "
     "thiohemiacetal"),
    ("activated_ketone_trifluoromethyl", "C(=O)C(F)(F)F",
     "serine", "the electron-withdrawing group makes the ketone carbon "
     "electrophilic enough to be attacked reversibly"),
    ("nitrile", "[NX1]#[CX2]",
     "cysteine", "forms a reversible thioimidate with a cysteine thiol"),
    ("epoxide", "C1OC1",
     "cysteine, aspartate", "ring-opens on attack by a nucleophile"),
    ("aziridine", "C1NC1",
     "cysteine", "ring-opens on attack"),
    ("michael_acceptor_vinyl_carbonyl", "C=CC(=O)",
     "cysteine", "conjugate addition at the beta carbon"),
    ("michael_acceptor_vinyl_sulfone", "C=CS(=O)(=O)",
     "cysteine", "conjugate addition, a stronger acceptor than the "
     "carbonyl version"),
    ("alpha_halo_carbonyl", "C(=O)[CH2][F,Cl,Br,I]",
     "cysteine, histidine", "alkylates by displacement of the halide"),
    ("chloroacetamide", "C(=O)N[CH2]Cl",
     "cysteine", "alkylates a thiol; the common covalent-fragment "
     "warhead"),
    ("isocyanate_or_isothiocyanate", "[NX2]=[CX2]=[O,S]",
     "lysine, cysteine", "carbamoylates or thiocarbamoylates"),
    ("acyl_phosphate", "C(=O)O[#15]",
     "serine", "acylates a serine, phosphate leaving"),
    ("activated_aryl_ester", "C(=O)Oc1ccccc1",
     "serine", "the aryl oxide is a leaving group, so the carbonyl "
     "acylates"),
    ("cyanamide", "N[CX2]#[NX1]",
     "cysteine", "reversible thioimidate formation"),
    ("beta_lactone", "[#6;r4](=O)[#8;r4][#6;r4][#6;r4]",
     "serine", "strained lactone, acylates on ring opening"),
    ("disulfide", "[#16X2][#16X2]",
     "cysteine", "thiol-disulfide exchange"),
)

_ORDER = {"SINGLE": Chem.BondType.SINGLE if _HAVE_RDKIT else None,
          "DOUBLE": Chem.BondType.DOUBLE if _HAVE_RDKIT else None,
          "TRIPLE": Chem.BondType.TRIPLE if _HAVE_RDKIT else None,
          "AROMATIC": Chem.BondType.AROMATIC if _HAVE_RDKIT else None}
# The CCD's spelling of the same four orders.
_ORDER.update({"SING": _ORDER["SINGLE"], "DOUB": _ORDER["DOUBLE"],
               "TRIP": _ORDER["TRIPLE"], "AROM": _ORDER["AROMATIC"]})


def _value(raw: str) -> str:
    """One CIF value with its quoting removed and its content kept.

    An atom name that ends in a prime is written quoted, as `"C5'"`, and
    `gemmi.cif.as_string` removes the enclosing quotes and keeps the
    prime. Stripping quote characters from both ends would also remove
    the prime and turn `C5'` into `C5`, another atom of the same
    component in every nucleotide, sugar and cephalosporin. The two null
    markers are returned as written, so that an unknown bond order is
    still refused rather than read as an empty value.
    """
    if raw in ("?", "."):
        return raw
    return gemmi.cif.as_string(raw)


def _loop(block, prefix: str, tags: list):
    """A loop's rows as dicts, with the whole flat value list read once.

    `Loop.values` is a constructing property: each access rebuilds the
    list, so it is materialised once here. Values are read with
    `_value`, so a quoted atom name keeps its prime.
    """
    for item in block:
        if item.loop is None:
            continue
        names = list(item.loop.tags)
        if not any(t.startswith(prefix) for t in names):
            continue
        want = {}
        for t in tags:
            full = prefix + t
            if full in names:
                want[t] = names.index(full)
        if not want:
            continue
        width = item.loop.width()
        vals = list(item.loop.values)
        out = []
        for row in range(item.loop.length()):
            out.append({k: _value(vals[row * width + i])
                        for k, i in want.items()})
        return out
    return []


def mol_from_dictionary(path: str, comp: str = "") -> tuple:
    """An RDKit molecule built from a restraint dictionary's connectivity.

    Returns `(mol, name_by_index, comp_id, note)`, where `note` is empty
    unless sanitisation failed. Raises rather than returning a partial
    molecule: a scan over a molecule missing bonds would report a warhead
    absent for the wrong reason.
    """
    if not _HAVE_RDKIT:
        raise WarheadScanUnavailable(
            "rdkit is not importable, so no SMARTS scan can run. This is "
            "NOT a result that the ligand carries no warhead")
    doc = gemmi.cif.read(path)
    chosen = None
    for block in doc:
        if block.name == "comp_list":
            continue
        if comp and block.name not in (f"comp_{comp}", comp):
            continue
        atoms = _loop(block, "_chem_comp_atom.",
                      ["atom_id", "type_symbol", "charge"])
        bonds = _loop(block, "_chem_comp_bond.",
                      ["atom_id_1", "atom_id_2", "value_order",
                       "pdbx_aromatic_flag", "type", "aromatic"])
        if atoms and bonds:
            chosen = (block.name, atoms, bonds)
            break
    if chosen is None:
        raise WarheadScanUnavailable(
            f"{path} carries no component block with both an atom loop and "
            f"a bond loop" + (f" for {comp}" if comp else "") +
            ". Nothing was scanned, which is not a statement about the "
            "ligand")

    block_name, atoms, bonds = chosen
    comp_id = (block_name[len("comp_"):]
               if block_name.startswith("comp_") else block_name)
    rw = Chem.RWMol()
    idx, names = {}, {}
    for a in atoms:
        el = (a.get("type_symbol") or "").strip().capitalize()
        if el == "H":
            continue
        at = Chem.Atom(el)
        try:
            at.SetFormalCharge(int(float(a.get("charge") or 0)))
        except ValueError:
            pass
        if a["atom_id"] in idx:
            raise WarheadScanUnavailable(
                f"{path}: two atoms carry the name {a['atom_id']!r}, so a "
                f"bond naming it cannot be placed. Nothing is scanned, "
                f"which is not a statement about the ligand")
        i = rw.AddAtom(at)
        idx[a["atom_id"]] = i
        names[i] = a["atom_id"]

    n_bonds = 0
    for b in bonds:
        a1, a2 = b.get("atom_id_1"), b.get("atom_id_2")
        if a1 not in idx or a2 not in idx:
            continue          # a bond to hydrogen, which is not modelled here
        # Two spellings of one quantity: the component dictionary writes
        # `value_order` and `pdbx_aromatic_flag`, and the monomer library,
        # the format AceDRG emits, writes `type` and `aromatic`.
        aromatic = (b.get("pdbx_aromatic_flag") or b.get("aromatic")
                    or "n").lower().startswith("y")
        order = (b.get("value_order") or b.get("type")
                 or "SINGLE").upper()
        bt = _ORDER["AROMATIC"] if aromatic else _ORDER.get(order)
        if bt is None:
            raise WarheadScanUnavailable(
                f"{path}: bond {a1}-{a2} states order {order!r}, which this "
                f"reader does not know. The molecule would be built with a "
                f"wrong bond, so nothing is scanned")
        rw.AddBond(idx[a1], idx[a2], bt)
        n_bonds += 1

    if not n_bonds:
        raise WarheadScanUnavailable(
            f"{path}: no bond between heavy atoms was read, so there is no "
            f"molecule to scan")
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        # A sanitisation failure is returned as a note, together with the
        # unsanitised molecule, rather than raised: most of the patterns
        # do not depend on ring perception. The patterns with a ring
        # primitive (`r4`, `R2`) need ring information, and RDKit raises on
        # them for a molecule whose valence check failed.
        return mol, names, comp_id, f"sanitisation failed: {exc}"
    return mol, names, comp_id, ""


def scan(path: str, comp: str = "") -> dict:
    """Which electrophilic groups, if any, this component carries."""
    mol, names, comp_id, sanitise_note = mol_from_dictionary(path, comp)

    hits = []
    applied = 0
    for name, smarts, nucleophile, why in WARHEADS:
        q = Chem.MolFromSmarts(smarts)
        if q is None:
            raise WarheadScanUnavailable(
                f"the SMARTS for {name} does not compile, so the pattern "
                f"set is not what this module was written against")
        applied += 1
        for m in mol.GetSubstructMatches(q):
            hits.append({"warhead": name, "smarts": smarts,
                         "reacts_with": nucleophile, "chemistry": why,
                         "atoms": [names[i] for i in m]})

    return {
        "component": comp_id,
        "dictionary": path,
        "heavy_atoms": mol.GetNumAtoms(),
        "patterns_applied": applied,
        "warheads": hits,
        "n_warheads": len(hits),
        "sanitisation": sanitise_note or "clean",
        "verdict": ("carries_a_known_warhead" if hits
                    else "no_pattern_in_this_set_matched"),
        "what_a_negative_means":
            f"none of the {applied} pattern(s) in this set matched. That is "
            f"a statement about the pattern set, NOT a finding that the "
            f"ligand is non-covalent: the set is finite and hand-written. "
            f"Where a covalent complex is suspected on other evidence, the "
            f"chemistry has to be read rather than pattern-matched.",
        "what_this_does_not_check":
            "whether a warhead that IS present has reacted, which is a "
            "question for the model and the density; whether the geometry "
            "permits attack; and any electrophile outside the pattern set "
            "above, which is listed by name so a reader can see what was "
            "searched.",
        "patterns": [w[0] for w in WARHEADS],
    }
