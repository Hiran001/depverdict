# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Chemical component codes and the words that describe them in prose.

Provenance checking compares what is modelled against what the experiment
records. A structure lists ligands by three-letter PDB code; a crystallisation
condition is written in words. "CLR" never appears in a methods section, but
"cholesterol" does, so prose is searched for the words this table gives for a
code and not for the code itself. Conditions that list "8-10% Cholesterol" and
"5-7% 1,4-Butanediol" then count as stated sources for CLR and BU1.

Codes absent from this table are reported as not verifiable rather than as
missing, because an unknown code is not evidence that its source is absent.
The table is held in the package, so the lookup needs no network access.
"""
from __future__ import annotations

# code -> words that would appear in a crystallisation or purification description
NAMES: dict[str, list[str]] = {
    # ions and salts
    "SO4": ["sulfate", "sulphate", "ammonium sulfate", "lithium sulfate", "na2so4"],
    "PO4": ["phosphate", "kh2po4", "na2hpo4", "sodium phosphate"],
    "CL": ["chloride", "nacl", "kcl", "cacl2", "mgcl2", "sodium chloride"],
    "NA": ["sodium", "nacl", "na+"], "K": ["potassium", "kcl", "k+"],
    "MG": ["magnesium", "mgcl2", "mgso4"], "CA": ["calcium", "cacl2"],
    "ZN": ["zinc", "zncl2", "znso4", "zinc acetate"],
    "MN": ["manganese", "mncl2"], "FE": ["iron", "fecl"], "FE2": ["iron", "ferrous"],
    "CU": ["copper", "cuso4"], "NI": ["nickel", "nicl2", "ni-nta", "nickel"],
    "CD": ["cadmium"], "CO": ["cobalt"], "HG": ["mercury"], "IOD": ["iodide", "nai", "ki"],
    "BR": ["bromide", "nabr", "kbr"], "F": ["fluoride"],
    "NO3": ["nitrate"], "ACT": ["acetate", "sodium acetate"], "FMT": ["formate", "formic"],
    "CIT": ["citrate", "citric"], "FLC": ["citrate", "citric"], "TLA": ["tartrate", "tartaric"],
    "MLI": ["malonate", "malonic"], "SCN": ["thiocyanate"], "AZI": ["azide"],
    # cryo and precipitants
    "GOL": ["glycerol"], "EDO": ["ethylene glycol", "ethyleneglycol"],
    "PEG": ["peg", "polyethylene glycol"], "PG4": ["peg", "polyethylene glycol", "tetraethylene"],
    "P6G": ["peg", "polyethylene glycol", "hexaethylene"],
    "1PE": ["peg", "polyethylene glycol", "pentaethylene"],
    "2PE": ["peg", "polyethylene glycol"], "PGE": ["peg", "triethylene glycol"],
    "MPD": ["mpd", "methylpentanediol", "2-methyl-2,4-pentanediol"],
    "BU1": ["butanediol", "1,4-butanediol"], "BU2": ["butanediol", "1,3-butanediol"],
    "BU3": ["butanediol", "2,3-butanediol"], "PDO": ["propanediol", "1,3-propanediol"],
    "IPA": ["isopropanol", "2-propanol"], "EOH": ["ethanol"], "MOH": ["methanol"],
    "DMS": ["dmso", "dimethyl sulfoxide"], "ACN": ["acetonitrile"], "ACM": ["acetamide"],
    "URE": ["urea"], "GAI": ["guanidine", "guanidinium"],
    # buffers
    "EPE": ["hepes"], "MES": ["mes"], "TRS": ["tris", "tris-hcl"],
    "BTB": ["bis-tris", "bistris"], "B3P": ["bis-tris propane"],
    "IMD": ["imidazole"], "CAC": ["cacodylate"], "PIN": ["pipes"],
    "MPO": ["mops"], "TAR": ["tartrate"], "ADA": ["ada buffer"],
    # lipids, detergents, membrane-protein reagents
    "CLR": ["cholesterol"], "CHD": ["cholic", "cholate"], "CPS": ["chapso"],
    "OLC": ["monoolein", "oleoyl", "lipidic"], "OLA": ["oleic"],
    "PLM": ["palmitic", "palmitate"], "MYR": ["myristic"], "STE": ["stearic"],
    "LDA": ["lauryl", "ldao", "dodecylamine"], "LMT": ["ddm", "dodecyl maltoside", "maltoside"],
    "BOG": ["octyl glucoside", "og "], "C8E": ["octyl", "polyoxyethylene"],
    "DDQ": ["decylmaltoside"], "PEE": ["phosphatidyl"], "PC1": ["phosphatidylcholine"],
    "D10": ["decane"], "UND": ["undecane"], "HEX": ["hexane"],
    # sugars and glycans
    "NAG": ["n-acetylglucosamine", "glcnac", "glycan", "glycosylat"],
    "BMA": ["mannose", "glycan", "glycosylat"], "MAN": ["mannose", "glycan", "glycosylat"],
    "GAL": ["galactose", "glycan"], "GLC": ["glucose", "glycan"],
    "FUC": ["fucose", "glycan"], "SIA": ["sialic", "neuraminic", "glycan"],
    "XYS": ["xylose"], "SUC": ["sucrose"], "TRE": ["trehalose"],
    # cofactors and nucleotides
    "ATP": ["atp", "adenosine triphosphate"], "ADP": ["adp"], "AMP": ["amp"],
    "GTP": ["gtp"], "GDP": ["gdp"], "GNP": ["gmppnp", "gppnhp", "non-hydrolysable gtp"],
    "ANP": ["amppnp", "ampnp"], "NAD": ["nad"], "NAP": ["nadp"],
    "FAD": ["fad"], "FMN": ["fmn"], "COA": ["coenzyme a", "coa"],
    "SAM": ["sam", "s-adenosylmethionine"], "SAH": ["sah", "adenosylhomocysteine"],
    "PLP": ["plp", "pyridoxal"], "HEM": ["heme", "haem", "hemin"],
    "SF4": ["iron-sulfur", "4fe-4s"], "FES": ["iron-sulfur", "2fe-2s"],
    "GSH": ["glutathione"], "BTN": ["biotin"],
}

# Components that essentially never need a stated source.
UBIQUITOUS = {"HOH", "DOD", "MSE"}


def describe(code: str) -> list[str] | None:
    """Words to search for, or None when the code is unknown to this table."""
    c = (code or "").strip().upper()
    if c in UBIQUITOUS:
        return []
    return NAMES.get(c)
