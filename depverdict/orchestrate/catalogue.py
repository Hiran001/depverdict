# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The operation catalogue: what this package can do to a structure, and what
each operation would be asserting if it did it.

`orchestration_brief` says how to drive the toolset in general and is static.
This module is the half that is specific to the structure in front of the
caller: every operation the package can perform, the claim each one makes, the
evidence that claim needs, the predicates that say whether it is worth running
on this state, and what it cannot do however it is called.

The intended reader is a language model choosing one operation from the
catalogue. That decides the shape: every field is a short declarative
statement, the preconditions are machine-checkable predicates rather than
prose, and the limits travel in the same record as the capability, because the
record is what the caller reads.

The central field is `asserts`. A bond or angle correction asserts that a
measured value should sit closer to a library ideal; a rigid one moves an
atom a fraction of an Angstrom, and at a standard amino acid the zone around
it is refined against the map, and neither says anything about where the
group belongs. A
rotamer or torsion change asserts that the atoms belong somewhere else, so the
site receiving them has to support it. The acceptance condition therefore
follows the claim. Measured on one worked entry, a single absolute rule over
both claims refuses 74 of 98 bond-length corrections because a side chain
there is disordered, a fact about the data and not about the bond. The
condition split by claim applies 75 of 98 and leaves every conformational
refusal standing. `depverdict.geometry.evidence` names the two claims
`RESTRAINT` and `CONFORMATION`, the writer branches on them, and this
catalogue reads that branch out of the source rather than restating it.

Derived and hand-written fields. A hand-maintained catalogue diverges from
the code when either moves, so everything that can be read out of the modules
is read out of them: signatures, docstring summaries, the exceptions each
entry point raises, the claim each `fix` operation makes, and whether a call
writes coordinates at all. Every record carries a `provenance` map saying,
field by field, whether the value was derived and how, or written by hand. The
hand-written fields are the ones no signature can carry: what the operation
asserts in one sentence, what it cannot do, and whether it has been judged by
an instrument that had no part in selecting it.

Where the state comes from. `depverdict.orchestrate.state.state_brief` measures
one structure. `from_state_brief` here flattens that record onto the keys the
predicates read and drops every quantity it reports as NOT MEASURED, so an
operation cannot become available because a measurement failed. `machine_state`
adds what this machine can run. That is not a property of the structure, and
it can equally make an operation unavailable.

Scope. This module does not choose and does not rank. It reports what is
available, what is refused and what cannot be decided from the state it was
given, and the caller decides. A precondition over a key the state does not
carry is UNDECIDED, never available: nothing was compared, so nothing was
established.
"""
from __future__ import annotations

import ast
import functools
import importlib
import inspect
import json
import pathlib
import time

# --------------------------------------------------------------------------
# The packages this catalogue covers.
#
# The completeness control walks exactly these. A coordinate-writing function
# anywhere else is outside this module's coverage, and `coverage()` reports
# that in its own output.
# --------------------------------------------------------------------------
PACKAGES = ("geometry", "refine", "ligand", "model")

_DEPVERDICT = pathlib.Path(__file__).resolve().parent.parent

#: Availability verdicts. There are three, because a predicate over a key the
#: state does not carry has not been evaluated and is reported as undecided
#: rather than as available.
AVAILABLE = "available"
REJECTED = "rejected"
UNDECIDED = "undecided"

#: Provenance of a catalogue field.
DERIVED = "derived"
HAND_WRITTEN = "hand_written"

#: What an operation claims. The first two mirror `RESTRAINT` and
#: `CONFORMATION` in `depverdict.geometry.evidence`, so a reader of this module
#: does not have to open that one. `tests/test_orchestrate_catalogue.py`
#: compares the two pairs, so a rename there fails that test.
CLAIM_RESTRAINT = "restraint"
CLAIM_CONFORMATION = "conformation"
CLAIM_DELETION = "deletion"
CLAIM_REFINEMENT = "refinement"
CLAIM_ANNOTATION = "annotation"
#: The model is made to agree with the component it already declares.
#: The same string as `refine.cycle.CLAIM_DECLARED_COMPOSITION`, which
#: judges it (criteria version 10, against the paired twin).
CLAIM_DECLARED_COMPOSITION = "declared_composition"
CLAIM_NONE = "none"

#: Independent-test status. The first three values are the vocabulary of
#: `depverdict.diagnose.status`; the last two are added here.
VALIDATED = "validated"
UNVALIDATED = "unvalidated"
REFUTED = "refuted-as-predictor"
PARTIALLY_REPAIRED = "refuted-then-repaired"
NOT_ATTRIBUTABLE = "runs-but-not-attributable"


# ==========================================================================
# The state contract
#
# The keys this catalogue's predicates read. A state record is a plain nested
# dict; a producer may carry more and this module ignores the surplus. A key
# that is absent, or present as None, makes every predicate over it UNDECIDED.
#
# The keys are a contract rather than an import of `state.py`, so that a key
# that moves there is reported here as unmeasured instead of raising.
# ==========================================================================
STATE_KEYS: dict[str, str] = {
    "model.path": "the coordinate file the operations would act on",
    "model.format": "'mmcif' or 'pdb'. Every row-edit operation here needs "
                    "mmCIF, because writing a model out through a parser "
                    "loses the header, which for a deposition is the part "
                    "that matters",
    "model.atom_count": "atoms in the first model, which is what the per-atom "
                        "costs below scale on",
    "reflections.available": "an amplitude or intensity file exists for this "
                             "crystal, so a refinement or a map calculation "
                             "is possible",
    "reflections.path": "that file",
    "density.unmodelled_positive_density.n_lobes":
        "positive mFo-DFc lobes sampled AWAY from every modelled atom, over "
        "every symmetry copy. A lobe marking where an atom belongs is by "
        "construction not at an atom already modelled, so a count taken at "
        "atom centres cannot see one. Zero is a real answer and means there "
        "is nothing to place",
    "global_fit.resolution":
        "the high-resolution limit the model declares, in Angstrom. It "
        "bounds what an operation can resolve: ordered solvent is not "
        "resolved as individual sites much beyond 2.8",
    "maps.coefficients":
        "BOTH 2mFo-DFc and mFo-DFc are present. The first scores occupancy "
        "at a site and the second finds the peak, so an operation needing "
        "to find a feature and then score it needs both and a file with one "
        "is a refusal",
    "maps.available": "a map-coefficient file exists (FWT/PHWT and "
                      "DELFWT/PHDELWT)",
    "maps.path": "that file",
    "maps.matches_model": "the map's cell and space group match the model's. "
                          "A map of another crystal is a refusal, not a "
                          "verdict",
    "maps.recalculated_from_current_model": "the coefficients were computed "
                                            "from the coordinates as they now "
                                            "stand. A stale Fc carries the "
                                            "conformation it was computed "
                                            "from, so a search maximising "
                                            "2mFo-DFc against it is partly "
                                            "chasing its own starting model",
    "report.available": "a wwPDB validation report (XML) is on disk",
    "report.path": "that file",
    "flags.bond_outliers": "bond-length outliers at |Z| >= 5 against the "
                           "monomer library",
    "flags.angle_outliers": "bond-angle outliers at |Z| >= 5 against the "
                            "monomer library",
    "flags.plane_outliers": "planarity outliers",
    "flags.link_angle_outliers": "flagged angles whose atoms span a peptide "
                                 "bond, so no per-monomer restraint set "
                                 "defines them",
    "flags.rsrz_outliers": "real-space R-value Z outliers in the report",
    "flags.clashing_pairs": "clashing atom pairs",
    "flags.rotamer_outliers": "side chains in no library rotamer",
    "flags.ramachandran_outliers": "backbone conformations outside the "
                                   "favoured and allowed regions",
    "flags.water_flags": "waters the report or the local triage questions",
    "ligand.candidates_separable":
        "whether the evidence separates the component candidates "
        "that survive composition, ring state and topology. False "
        "where two differ only in stereochemistry, which this "
        "package does not assign from geometry.",
    "ligand.dictionary_pair": "whether a candidate restraint dictionary and "
                              "the dictionary the model was refined against "
                              "describe the same molecule, decided by graph "
                              "isomorphism on element and degree over the "
                              "heavy atoms. `same_molecule` when a mapping "
                              "exists, and there is no partial answer: a "
                              "dictionary that maps for some atoms and not "
                              "others would rename a subset and leave the "
                              "rest naming atoms the reference does not "
                              "define",
    "ligands.undeclared": "components present in the coordinates and absent "
                          "from _chem_comp",
    "ligands.restraints_missing": "components the monomer library does not "
                                  "define",
    "annotation.carry_needed": "a refinement has produced a model that no "
                               "longer carries the deposition annotations "
                               "that were added to its predecessor",
    "toolchain.refmac": "REFMAC5 is on this machine",
    "toolchain.mini_rsr": "coot-mini-rsr is on this machine",
    "toolchain.molprobity": "MolProbity (clashscore, rotalyze) is reachable",
    "toolchain.monomer_library": "the CCP4 monomer library is readable",
    # The keys below say which dictionary is in use, not only that there is
    # one. A library Z is a comparison against one restraint dictionary, and
    # two CCP4 releases give different Z for one model and one report, so a
    # state that says only `true` cannot be reconciled with a state from
    # another machine. Each key is absent where the library carries no such
    # field, so a predicate over it is UNDECIDED.
    "toolchain.monomer_library_path": "the directory that library was read "
                                      "from",
    "toolchain.monomer_library_source": "how it was found: `$CLIBD_MON` "
                                        "from the environment, `discovered` "
                                        "from an installation, or `read by "
                                        "the refinement program` where only "
                                        "REFMAC's own environment names it. "
                                        "The library chosen is the one the "
                                        "refinement program reads",
    "toolchain.monomer_library_components": "how many components it "
                                            "defines",
    "toolchain.monomer_library_version": "its own version string, from "
                                         "list/mon_lib_list.cif",
    "toolchain.monomer_library_update": "the update date that file carries. "
                                        "A bundled dictionary is a snapshot "
                                        "of its bundler's release cycle",
    "toolchain.monomer_library_version_absent_because": "why there is no "
                                                        "version string, "
                                                        "where there is "
                                                        "none",
    "refinement.r_free": "the current R-free",
    "refinement.r_free_interval": "what this free set can resolve. A "
                                  "difference inside it is UNDECIDED, not an "
                                  "improvement",
    "refinement.depositor_protocol_available": "the depositor's own "
                                               "refinement inputs are on "
                                               "disk. Without them a "
                                               "re-refinement is a different "
                                               "protocol and no R-free change "
                                               "can be attributed to a "
                                               "correction",
}

#: Keys read per candidate residue rather than per structure. The same rules
#: apply: absent is UNDECIDED.
TARGET_STATE_KEYS: dict[str, str] = {
    "residue.chain": "chain name",
    "residue.seqid": "residue number",
    "residue.comp": "component code",
    "residue.has_sidechain_torsion": "the component has at least one "
                                     "rotatable side-chain torsion. A glycine "
                                     "or an alanine has none and no torsion "
                                     "search can do anything there",
    "residue.in_disordered_segment": "the residue sits in a run of residues "
                                     "whose main chain is as weak as its side "
                                     "chain, at a B factor well above the "
                                     "chain median. The density is weak "
                                     "because the region is mobile, so a "
                                     "refit moves atoms without the data "
                                     "deciding where they go",
    "residue.mainchain_weakest_sigma": "the weakest main-chain atom's "
                                       "2mFo-DFc "
                                       "value in sigma of this map",
    "residue.sidechain_weakest_sigma": "the weakest side-chain atom's value",
    "residue.sidechain_profile_monotonic": "the per-atom density profile "
                                           "falls "
                                           "outward. Where it does not, "
                                           "'truncate to the last ordered "
                                           "atom' has no answer",
    "residue.rsrz": "the report's real-space R-value Z for this residue",
    "residue.is_rotamer_outlier": "the side chain is in no library rotamer",
    "residue.ring_closes_on_mainchain": "the side chain is a ring closing "
                                        "back "
                                        "on the main chain, as PRO is. "
                                        "Nothing can be removed from the end "
                                        "of it",
    "residue.altloc_ambiguous": "the residue carries alternate conformations "
                                "and the caller named none",
    "residue.b_factor_ratio_to_chain_median": "this residue's median B over "
                                              "the chain's",
}


# ==========================================================================
# Predicates
#
# A precondition is a predicate over one state key. It is data, not a lambda,
# so it can be printed, serialised and handed to a caller that has to decide
# whether to go and measure the key.
# ==========================================================================
_OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "in": lambda a, b: a in b,
    "is_true": lambda a, b: bool(a) is True,
    "is_false": lambda a, b: bool(a) is False,
}


class Predicate:
    """One checkable condition over one state key.

    `check` returns `met`, `unmet` or `undecided`. UNDECIDED is the answer
    whenever the key is absent or None, because nothing was compared. It
    means the state record is incomplete, not that the condition holds.
    """

    __slots__ = ("path", "op", "value", "why")

    def __init__(self, path: str, op: str, value=None, why: str = ""):
        if op not in _OPS:
            raise ValueError(f"{op!r} is not one of {sorted(_OPS)}")
        if path not in STATE_KEYS and path not in TARGET_STATE_KEYS:
            raise ValueError(
                f"{path!r} is not a documented state key. Add it to "
                f"STATE_KEYS or TARGET_STATE_KEYS with what it means, so a "
                f"caller knows what to go and measure.")
        self.path = path
        self.op = op
        self.value = value
        self.why = why

    def lookup(self, state: dict):
        node = state
        for part in self.path.split("."):
            if not isinstance(node, dict) or part not in node:
                return (False, None)
            node = node[part]
        return (True, node)

    def check(self, state: dict) -> dict:
        present, got = self.lookup(state or {})
        if not present or got is None:
            return {"verdict": UNDECIDED, "predicate": self.as_dict(),
                    "observed": None,
                    "because": f"the state carries no {self.path!r}, so this "
                               f"condition was not evaluated"}
        try:
            ok = _OPS[self.op](got, self.value)
        except TypeError as exc:
            return {"verdict": UNDECIDED, "predicate": self.as_dict(),
                    "observed": got,
                    "because": f"{self.path}={got!r} could not be compared: "
                               f"{exc}"}
        return {"verdict": "met" if ok else "unmet",
                "predicate": self.as_dict(), "observed": got,
                "because": self.why}

    def as_dict(self) -> dict:
        d = {"state_key": self.path, "operator": self.op, "why": self.why}
        if self.op not in ("is_true", "is_false"):
            d["value"] = self.value
        return d

    def __repr__(self) -> str:
        return f"Predicate({self.path} {self.op} {self.value!r})"


# ==========================================================================
# The source walk
#
# Everything below reads the modules rather than a list kept beside them.
# ==========================================================================

@functools.lru_cache(maxsize=None)
def _source_files() -> tuple:
    out = []
    for pkg in PACKAGES:
        for path in sorted((_DEPVERDICT / pkg).glob("*.py")):
            out.append((f"{pkg}.{path.stem}", path))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _tree(path: str):
    return ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))


def _top_level_functions(tree) -> dict:
    return {n.name: n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _attr_chain(node) -> list:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def _module_of_import(node, this_module: str) -> str | None:
    """Resolve an ImportFrom's module to one of the covered packages."""
    pkg = this_module.split(".")[0]
    if node.level == 1:               # from . import x  /  from .x import y
        return node.module and f"{pkg}.{node.module}" or pkg
    if node.level == 2:               # from ..refine import refmac
        return node.module            # 'refine', 'diagnose', ...
    # An absolute import of this package is the same edge as a relative one.
    # `from depverdict.ligand import acedrg_defects` names a covered module
    # under a prefix the walk's own module names do not carry, so the prefix
    # is removed and the edge stays in the call graph the completeness
    # control walks. A writer reachable only through such an import is then
    # reported like any other.
    if node.module and node.module.startswith("depverdict."):
        return node.module[len("depverdict."):]
    return node.module


@functools.lru_cache(maxsize=None)
def _aliases(module: str, path: str) -> tuple:
    """(module aliases, function aliases) visible anywhere in the file.

    Function-local imports count. `apply_fits` imports `_write_positions_into_
    document` from `fix` inside its own body, and a scan that only read the
    file header would miss the edge.
    """
    mods, funcs = {}, {}
    known = {m for m, _ in _source_files()}
    pkg = module.split(".")[0]
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ImportFrom):
            base = _module_of_import(node, module)
            if base is None:
                continue
            for a in node.names:
                name = a.asname or a.name
                if node.level == 1 and node.module is None:
                    # `from . import fix` binds a sibling module.
                    cand = f"{pkg}.{a.name}"
                    if cand in known:
                        mods[name] = cand
                elif base in known:
                    # `from .fix import apply` binds a function of that
                    # module. It is recorded as a function alias, because a
                    # module alias would leave every call through it
                    # unresolved and shrink the call graph the completeness
                    # control walks.
                    funcs[name] = f"{base}.{a.name}"
                else:
                    # `from ..refine import refmac` binds a module of another
                    # covered package.
                    cand = f"{base}.{a.name}"
                    if cand in known:
                        mods[name] = cand
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("depverdict."):
                    tail = a.name[len("depverdict."):]
                    if tail in known:
                        mods[a.asname or tail.split(".")[-1]] = tail
    return (tuple(sorted(mods.items())), tuple(sorted(funcs.items())))


# -- coordinate writes, in process ----------------------------------------

def _coordinate_write_kind(call: ast.Call) -> str | None:
    """The form of coordinate write this call is, or None.

    A `write_text` call is classified by the value written and not by the
    method name. These modules also write JSON records, REFMAC keyword
    scripts and logs through `write_text`, and only a call whose argument is
    a document rendered with `as_string()` is a coordinate write, so a
    function that only keeps a record is not reported as a coordinate writer.
    """
    if not isinstance(call.func, ast.Attribute):
        return None
    attr = call.func.attr
    if attr in ("write_pdb", "write_minimal_pdb"):
        return f"gemmi.Structure.{attr}()"
    if attr == "write_file":
        return "gemmi.cif.Document.write_file()"
    if attr == "write_text":
        for inner in ast.walk(call):
            if (isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "as_string"):
                return "Path.write_text(<document>.as_string())"
    return None


# -- coordinate writes, through an external process ------------------------

#: Which external binary writes coordinates. Hand-written, because nothing in
#: the source says what a binary does. Every binary reached through
#: `ccp4.run` is classified here or reported as unclassified by
#: `external_processes()`. An unclassified binary means this table is
#: incomplete; it is not evidence that the binary writes nothing.
BINARY_WRITES_COORDINATES = {
    "refmac5": True,
    "refmacat": True,
    "coot-mini-rsr": True,
    "molprobity.rotalyze": False,
    "molprobity.clashscore": False,
    "molprobity.reduce": False,
    "acedrg": False,
    "density-fitness": False,
    "gemmi": False,
    # Writes reflections (amplitudes from intensities), never coordinates.
    "ctruncate": False,
    # Asked where its site-packages is, to locate geostd; writes nothing.
    "ccp4-python": False,
}

#: Locator functions whose return value is one of those binaries, so an argv
#: built from `exe = find_refmac()` resolves without the literal.
LOCATOR_BINARY = {
    "find_refmac": "refmac5",
    "find_refmacat": "refmacat",
    "find_mini_rsr": "coot-mini-rsr",
    "find_acedrg": "acedrg",
    "find_ccp4_python": "ccp4-python",
}


def _resolve_argv_head(fn, call: ast.Call) -> tuple:
    """(binary, how) for a `ccp4.run(argv, ...)` call inside `fn`."""
    if not call.args:
        return (None, "no argv")
    argv = call.args[0]
    if isinstance(argv, ast.BinOp):
        argv = argv.left
    if isinstance(argv, ast.List) and argv.elts:
        head = argv.elts[0]
    elif isinstance(argv, ast.Name):
        head = None
        for node in ast.walk(fn):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == argv.id
                            for t in node.targets)):
                v = node.value
                if isinstance(v, ast.BinOp):
                    v = v.left
                if isinstance(v, ast.List) and v.elts:
                    head = v.elts[0]
        if head is None:
            return (None, f"argv {argv.id!r} could not be resolved")
    else:
        return (None, "argv is not a list literal or a local name")

    if isinstance(head, ast.Constant) and isinstance(head.value, str):
        return (head.value, "argv[0] is a string literal")
    if isinstance(head, ast.Name):
        for node in ast.walk(fn):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == head.id
                            for t in node.targets)):
                v = node.value
                if isinstance(v, ast.BoolOp):          # exe = exe or find_x()
                    v = v.values[-1]
                if (isinstance(v, ast.Call)
                        and isinstance(v.func, ast.Name)
                        and v.func.id in LOCATOR_BINARY):
                    return (LOCATOR_BINARY[v.func.id],
                            f"argv[0] = {v.func.id}()")
        return (None, f"argv[0] is {head.id!r}, not traced to a locator")
    return (None, "argv[0] is neither a literal nor a name")


def external_processes() -> list:
    """Every external process these three packages launch, with its binary.

    Coverage: calls to `ccp4.run`, the single process entry point in these
    packages. A binary launched any other way is not found. A binary that is
    resolved but absent from `BINARY_WRITES_COORDINATES` is reported as
    unclassified.
    """
    out = []
    for module, path in _source_files():
        tree = _tree(str(path))
        for fn in _top_level_functions(tree).values():
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                chain = _attr_chain(node.func)
                if len(chain) < 2 or chain[-1] != "run":
                    continue
                if chain[-2] not in ("ccp4", "_ccp4"):
                    continue
                binary, how = _resolve_argv_head(fn, node)
                known = binary in BINARY_WRITES_COORDINATES
                out.append({
                    "function": f"{module}.{fn.name}",
                    "line": node.lineno,
                    "binary": binary,
                    "resolved_by": how,
                    "classified": known,
                    "writes_coordinates": (BINARY_WRITES_COORDINATES[binary]
                                           if known else None),
                })
    return out


# -- the call graph, within the covered packages ---------------------------

def _resolve_call(module: str, path: str, tree, call: ast.Call) -> str | None:
    mods, funcs = _aliases(module, path)
    mods, funcs = dict(mods), dict(funcs)
    local = _top_level_functions(tree)
    if isinstance(call.func, ast.Name):
        name = call.func.id
        if name in funcs:
            return funcs[name]
        if name in local:
            return f"{module}.{name}"
        return None
    chain = _attr_chain(call.func)
    if len(chain) == 2 and chain[0] in mods:
        return f"{mods[chain[0]]}.{chain[1]}"
    return None


@functools.lru_cache(maxsize=None)
def call_graph() -> dict:
    """`qualified function -> set of qualified functions it calls`."""
    graph = {}
    for module, path in _source_files():
        tree = _tree(str(path))
        for name, fn in _top_level_functions(tree).items():
            calls = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    target = _resolve_call(module, str(path), tree, node)
                    if target:
                        calls.add(target)
            graph[f"{module}.{name}"] = calls
    return {k: frozenset(v) for k, v in graph.items()}


@functools.lru_cache(maxsize=None)
def coordinate_writers() -> dict:
    """Every function in the covered packages that writes coordinates.

    Direct writes first, then the transitive closure over the call graph, so a
    function that writes nothing itself but drives one that does is in the set.
    Each entry records why it is in the set, as `evidence` for a direct write
    and `via` for a transitive one, so the detection can be checked.
    """
    direct = {}
    for module, path in _source_files():
        tree = _tree(str(path))
        for name, fn in _top_level_functions(tree).items():
            why = []
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    kind = _coordinate_write_kind(node)
                    if kind:
                        why.append({"line": node.lineno, "how": kind})
            if why:
                direct[f"{module}.{name}"] = {
                    "writes": "in_process", "evidence": why, "via": []}

    for proc in external_processes():
        if proc["writes_coordinates"]:
            rec = direct.setdefault(proc["function"], {
                "writes": "external_process", "evidence": [], "via": []})
            rec["evidence"].append(
                {"line": proc["line"],
                 "how": f"{proc['binary']} ({proc['resolved_by']})"})
            if rec["writes"] == "in_process":
                rec["writes"] = "in_process_and_external_process"

    graph = call_graph()
    writers = dict(direct)
    changed = True
    while changed:
        changed = False
        for caller, callees in graph.items():
            if caller in writers:
                continue
            hit = sorted(c for c in callees if c in writers)
            if hit:
                writers[caller] = {"writes": "transitively",
                                   "evidence": [], "via": hit}
                changed = True

    # The scratch declaration in `coverage` reads `via` as the whole set of
    # routes, so it is recomputed here against the final writer set. Taken at
    # insertion it would hold only the routes known in that pass, which
    # depends on the order the walk meets the functions, and a caller that
    # reaches both a declared scratch writer and a real writer could then
    # carry the scratch route alone.
    for caller, rec in writers.items():
        if rec["writes"] == "transitively":
            rec["via"] = sorted(c for c in graph.get(caller, ())
                                if c in writers)
    return writers


# -- what a `fix` operation claims, read out of the writer's own branch ----

@functools.lru_cache(maxsize=None)
def fix_operation_claims() -> dict:
    """`op name -> restraint | conformation`, derived from `fix.py`.

    `_check` takes `target` as its fifth positional argument and `fix.py`
    branches on it: an operation that passes a target is correcting a measured
    restraint to its ideal, and one that passes None is changing a
    conformation. Reading that branch here means the catalogue cannot disagree
    with the writer about what an operation claims.
    """
    path = _DEPVERDICT / "geometry" / "fix.py"
    tree = _tree(str(path))
    claims = {}
    for name, fn in _top_level_functions(tree).items():
        if not name.startswith("op_"):
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "_check"
                    and len(node.args) >= 5):
                target = node.args[4]
                if isinstance(target, ast.Constant) and target.value is None:
                    claims[name[3:]] = CLAIM_CONFORMATION
                elif isinstance(target, ast.Tuple):
                    claims[name[3:]] = CLAIM_RESTRAINT
    return claims


# -- signatures, docstrings, exceptions ------------------------------------

def _function(module: str, name: str):
    mod = importlib.import_module(f"depverdict.{module}")
    fn = getattr(mod, name, None)
    if fn is None:
        raise AttributeError(f"depverdict.{module} has no {name!r}")
    return fn


def signature_of(module: str, name: str) -> dict:
    fn = _function(module, name)
    sig = inspect.signature(fn)
    required, optional = [], {}
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            optional[("*" if p.kind == p.VAR_POSITIONAL else "**") + p.name] \
                = "(passed through)"
            continue
        if p.default is inspect._empty:
            required.append(p.name)
        else:
            optional[p.name] = p.default if _jsonable(p.default) else repr(
                p.default)
    return {"signature": f"{name}{sig}", "required": required,
            "optional": optional}


def _jsonable(v) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def summary_of(module: str, name: str) -> str:
    doc = inspect.getdoc(_function(module, name)) or ""
    return doc.split("\n\n")[0].strip() if doc else ""


def raises_of(module: str, name: str) -> list:
    """Exception class names raised directly in the function body."""
    path = _DEPVERDICT / pathlib.Path(module.replace(".", "/") + ".py")
    fn = _top_level_functions(_tree(str(path))).get(name)
    if fn is None:
        return []
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            chain = _attr_chain(exc) if isinstance(exc, ast.Attribute) else (
                [exc.id] if isinstance(exc, ast.Name) else [])
            if chain:
                names.add(".".join(chain))
    return sorted(names)


def constants_of(module: str, names) -> dict:
    mod = importlib.import_module(f"depverdict.{module}")
    out = {}
    for n in names:
        if hasattr(mod, n):
            v = getattr(mod, n)
            out[n] = v if _jsonable(v) else repr(v)
    return out


# ==========================================================================
# The operations
#
# `asserts`, `cannot`, `evidence_without_it`, the evidence argument, the
# preconditions and the validation status are hand-written, because no
# signature carries them. The call signature, the exceptions raised, the
# constants, the docstring summary and whether a call writes coordinates are
# read out of the modules when the catalogue is built. Each record's
# `provenance` map says which is which.
# ==========================================================================

class Operation:
    __slots__ = ("id", "title", "kind", "module", "function", "asserts",
                 "claim", "evidence_required", "evidence_argument",
                 "evidence_opt_out", "evidence_without_it", "preconditions",
                 "target_preconditions", "cannot", "constants", "cost_key",
                 "cost_note", "validation", "validation_note",
                 "validation_by_route",
                 "sub_operation", "notes", "reads", "disturbs")

    def __init__(self, id, title, kind, module, function, asserts,
                 claim=CLAIM_NONE, evidence_required=False,
                 evidence_argument="", evidence_opt_out="",
                 evidence_without_it="", preconditions=(),
                 target_preconditions=(), cannot=(), constants=(),
                 cost_key="", cost_note="", validation=UNVALIDATED,
                 validation_note="", sub_operation="", notes="",
                 reads=(), disturbs=(), validation_by_route=None):
        self.id, self.title, self.kind = id, title, kind
        self.module, self.function = module, function
        self.asserts, self.claim = asserts, claim
        self.evidence_required = evidence_required
        self.evidence_argument = evidence_argument
        self.evidence_opt_out = evidence_opt_out
        self.evidence_without_it = evidence_without_it
        self.preconditions = tuple(preconditions)
        self.target_preconditions = tuple(target_preconditions)
        self.cannot = tuple(cannot)
        self.constants = tuple(constants)
        self.cost_key, self.cost_note = cost_key, cost_note
        # `reads` is what this operation consults and `disturbs` is what
        # it can degrade. Both are paths into the state record, the same
        # names the judging quantities use, so that a caller can
        # re-measure the quantities an operation can change.
        #
        # An operation that clears one standard while degrading another
        # is the ordinary case: correcting an angle moves atoms, and
        # moving atoms can introduce a clash. Declaring it lets a fix be
        # followed, in the same pass, by the measurement that would show
        # its cost.
        #
        # An empty `disturbs` means undeclared, not "disturbs nothing".
        # `depverdict.endtoend` counts an operation in that state with the
        # ones that disturb the global fit.
        self.reads = tuple(reads)
        self.disturbs = tuple(disturbs)
        self.validation, self.validation_note = validation, validation_note
        # Where one catalogue row covers two routes that were judged
        # differently, the status of each, keyed by the route the
        # operation's record names (`correction_route`). `validation` is
        # then the status of the route the row was first judged on.
        self.validation_by_route = dict(validation_by_route or {})
        self.sub_operation, self.notes = sub_operation, notes


#: The operation kinds, which decide what a caller does with the record.
WRITES = "writes_coordinates"
MEASURES = "measures"
PROPOSES = "proposes"
GATES = "gates"

OPERATIONS = (

    # ---------------------------------------------------------------- fix --
    Operation(
        id="geometry.angle",
        # The density path declared here, `density.per_residue_fit.verdicts`,
        # is a node the state record carries. `policy._at` raises
        # `PathAbsent` for a path the record does not carry. The record's
        # density paths are
        # `density.per_residue_fit.{verdicts,worst_residues,non_polymer}`
        # and `density.unmodelled_positive_density.{lobes,n_lobes,
        # strongest_sigma}`.
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'density.per_residue_fit.verdicts'), title="Correct a flagged bond angle",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="angle",
        asserts="this measured bond angle should sit closer to the monomer "
                "library's ideal value, and moving it there does not make "
                "anything else worse: the rigid route refuses such a move "
                "itself, and at a standard amino acid the cycle's judge "
                "keeps the zone refinement only where the targeted angle's "
                "|Z| against the library is lower, no restraint of the zone "
                "or peptide-link restraint is pushed past COLLATERAL_Z, at "
                "most 2 contacts at the moved atoms are new or deeper by "
                "more than 0.1 A, and the clashscore and the rotamer "
                "outliers are no worse; a call no judge follows refuses the "
                "zone itself.",
        claim=CLAIM_RESTRAINT,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing` is raised and nothing "
                            "is written. Passing `geometry_only=True` runs "
                            "against the restraint library alone and the "
                            "record says `density_assessed: false`, which "
                            "nothing downstream may read as the data "
                            "supporting the result.",
        preconditions=(
            Predicate("model.format", "==", "mmcif",
                      "the edit is a row edit inside the file that was read, "
                      "so the deposition header survives"),
            Predicate("flags.angle_outliers", ">", 0,
                      "there is no angle to correct otherwise"),
            Predicate("toolchain.monomer_library", "is_true",
                      why="without the library there is no ideal to move "
                          "toward and no sigma to judge the result by"),
        ),
        cannot=(
            "change a bond LENGTH at a ligand or a modified residue, where "
            "the correction is a rotation that preserves every bond it "
            "moves; use geometry.bond. At a standard amino acid inside a "
            "polymer the correction refines the zone around the angle "
            "against the map, and bonds inside the zone move under the "
            "library's restraints.",
            "reach an angle whose three atoms span the peptide bond. The "
            "rotation walks one component's bond graph and the fragment to "
            "move lies in the other residue, so the target resolves here and "
            "is applied by `refine.local`, not by this route. Measured end "
            "to end on a real structure: 14 report rows, 14 operations, 0 "
            "applied.",
            "clear a real-space (RSRZ) outlier. The target is one restraint "
            "value and RSRZ is a whole-residue density score; a zone "
            "refinement changes the zone's fit, which is reported and is "
            "not what it targets.",
            "survive the next refinement, as far as is measured. Every one "
            "of 5 rigid corrections tested returned toward the flagged "
            "value, by 67 to 120 per cent of the correction, because the "
            "move is toward the library ideal and the X-ray term pulls it "
            "back. The zone refinement has not been tested through a "
            "refinement.",
            "refuse a correction at a standard amino acid on the density. "
            "There the 2mFo-DFc and mFo-DFc at every moved atom are "
            "recorded and never decide. On a driver cycle the zone "
            "refinement is applied wherever the engine ran and returned "
            "the zone atom for atom, and the cycle's judge keeps it only "
            "where every targeted restraint's |Z| against the library is "
            "lower on the result, no restraint of the zone and no "
            "peptide-link restraint of the zone and its two junctions "
            "goes from inside COLLATERAL_Z to past it (a restraint that "
            "could not be compared leaves the cycle not judged), at most 2 "
            "contacts at the moved atoms, symmetry mates included, are new "
            "or deeper by more than 0.1 A, and the clashscore and the "
            "rotamer outliers are no worse. On a call no judge follows "
            "(fix_geometry and --fix-geometry) the operation itself "
            "refuses a zone whose target does not reach TARGET_Z, which "
            "pushes a restraint or peptide-link restraint past "
            "COLLATERAL_Z, or which worsens a contact past the clash bar, "
            "symmetry mates included, and writes it back as it was read.",
            "refine a zone in which any atom takes part in a declared "
            "covalent, disulfide, metal or unknown-type link "
            "(struct_conn), whatever the partner and whether or not the "
            "partner is given to the refinement, because the engine is "
            "given no restraint for the link. That operation is reported "
            "as not run, with the link named. A peptide bond the file "
            "declares as a covalent link, as some files do to a modified "
            "residue, refuses in the same way.",
        ),
        constants=("REPORT_OUTLIER_Z", "TARGET_Z", "COLLATERAL_Z",
                   "CLASH_TOLERANCE"),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=VALIDATED,
        validation_note="Judged twice by the wwPDB validation service, which "
                        "had no part in selecting the operations: 7 of 7 "
                        "applied operations cleared their target with 0 "
                        "introduced on one structure, then 6 of 6 with 0 "
                        "introduced on the other. That is 12 operations over "
                        "2 structures and it is not a rate. Those were rigid "
                        "rotations. The zone refinement that corrects an "
                        "angle at a standard amino acid against a map has "
                        "not been judged by the service, and "
                        "`validation_by_route` marks it unvalidated.",
        validation_by_route={"rigid": VALIDATED,
                             "zone_real_space_refinement": UNVALIDATED},
    ),
    Operation(
        id="refine.external.solve",
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar', 'density.n_poor', 'global_fit.recalculated.r_free'),
        title="Correct flagged angles by refining under the report's own "
              "targets",
        kind=WRITES, module="refine.external", function="solve",
        asserts="these angles should sit at the values the validation "
                "report itself states for them, and a refinement "
                "restrained to those values is what should put them "
                "there.",
        claim=CLAIM_RESTRAINT,
        evidence_required=False,
        evidence_without_it=(
            "NO PER-ATOM DENSITY CHECK IS MADE AT THE MOVED ATOMS, and "
            "that is deliberate rather than an omission: this operation "
            "does not place an atom at a chosen position, it refines "
            "against the reflections under an added restraint, so the "
            "data is what moves every atom and a per-atom verdict on a "
            "position nothing chose would answer a question nobody "
            "asked. What it rests on instead is stated and measured on "
            "every run: a control arm identical but for the restraint, "
            "so the correction cannot be credited to a mechanism it did "
            "not need; a gate on clashscore, rotamer outliers and the "
            "library's bond, angle and plane counts, applied to both "
            "arms, where an unmeasured quantity FAILS rather than "
            "passes; and a per-angle verdict computed on the report's "
            "own mean and sigma. It does NOT establish that any "
            "individual atom is better placed, and a model it produces "
            "is judged by a returned report, not here."),
        preconditions=(
            Predicate("flags.angle_outliers", ">", 0,
                      "the targets restrained are the angles a report "
                      "flagged, so with none there is nothing to "
                      "restrain"),
            # This operation refines, so it needs the reflections and
            # REFMAC. Both are declared, so that on a machine with
            # neither the catalogue rejects the operation instead of the
            # failure arriving from a subprocess.
            Predicate("reflections.available", "is_true", None,
                      "it refines against the data, so a run without "
                      "reflections has nothing to refine against"),
            Predicate("toolchain.refmac", "is_true", None,
                      "the restraint is a REFMAC keyword and the "
                      "refinement is REFMAC's, so without it on PATH "
                      "this operation cannot be attempted"),
        ),
        notes="Needs a validation report, which supplies the target and "
              "sigma restrained: the number is the archive's own, which "
              "is the point, since the result cannot then be read as "
              "refining toward a standard this package chose. Needs "
              "reflections carrying AMPLITUDES; a file of intensities is "
              "named and refused rather than converted, because the "
              "conversion is a data-reduction step with its own choices.",
        cannot=(
            "restrain an angle whose three atoms span a peptide bond. The "
            "keyword written names one residue for all three atoms, so a "
            "link angle would be restrained at the wrong pair and REFMAC "
            "would accept it in silence. Such rows are skipped and "
            "counted.",
            "restrain a row that states no mean and sigma. The number "
            "restrained is the report's, and substituting the library's "
            "would be a different claim.",
            "establish that the next report will agree. The per-angle "
            "verdict is computed from the archive's own two published "
            "figures and the angle the run produced, and a depositor's "
            "own re-refinement moves the atoms again.",
            "show that chirality was unharmed. The geometry measure its "
            "gate reads reports bond, angle and plane outliers and "
            "evaluates no chiral volume.",
        ),
        constants=("REPORT_OUTLIER_Z",),
        cost_key="",
        cost_note="NOT TIMED. Two REFMAC refinements of the free set plus "
                  "two MolProbity passes, so it is minutes rather than "
                  "seconds, and no timing row covers it.",
        validation=UNVALIDATED,
        validation_note="No validation report has yet judged a model this "
                        "route produced. On the one structure it has run "
                        "against, REFMAC's own count confirmed all 8 "
                        "restraints were imposed and the restrained arm "
                        "cleared 5 of 14 against the control's 3, which "
                        "says the restraint does work and not that the "
                        "result is good: the gate refused both arms "
                        "because bond outliers rose from 1 to 7.",
    ),
    Operation(
        id="geometry.bond",
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'density.n_poor'), title="Correct a flagged bond length",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="bond",
        asserts="this measured bond length should sit closer to the monomer "
                "library's ideal value.",
        claim=CLAIM_RESTRAINT,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing`; nothing is written.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit, see above"),
            Predicate("flags.bond_outliers", ">", 0,
                      "there is no bond to correct otherwise"),
            Predicate("toolchain.monomer_library", "is_true",
                      why="the ideal and its sigma come from the library"),
        ),
        cannot=(
            "change an angle or a torsion at a ligand or a modified "
            "residue, where the fragment is translated along the bond. At "
            "a standard amino acid inside a polymer the correction refines "
            "the zone around the bond against the map, and angles and "
            "torsions inside the zone move under the library's restraints. "
            "What decides there is as for geometry.angle: on a driver "
            "cycle the judge, on the targeted bond's |Z|, the restraints "
            "and peptide links pushed past COLLATERAL_Z, the contacts at "
            "the moved atoms that worsened, the clashscore and the "
            "rotamer outliers; on a call no judge follows, the operation's "
            "own conditions. A zone with a declared covalent, disulfide, "
            "metal or unknown-type link at any of its residues is not "
            "refined.",
            "decide that a long bond is a modelling error rather than a real "
            "feature. A metal coordination or a covalent modification can "
            "read as an outlier against a library entry that does not "
            "describe it.",
        ),
        constants=("REPORT_OUTLIER_Z", "TARGET_Z"),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=VALIDATED,
        validation_note="Same route and same acceptance path as "
                        "geometry.angle. The 12 independently judged "
                        "operations were rigid angle rotations; the bond arm "
                        "shares the code and has not itself been judged "
                        "separately, and neither has the zone refinement "
                        "that corrects a bond at a standard amino acid, "
                        "which `validation_by_route` marks unvalidated.",
        validation_by_route={"rigid": VALIDATED,
                             "zone_real_space_refinement": UNVALIDATED},
    ),
    Operation(
        id="geometry.tau",
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'density.n_poor'), title="Open or close the backbone N-CA-C angle",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="tau",
        asserts="the backbone at this residue belongs at a different tau "
                "angle, which moves main-chain atoms and the residues either "
                "side of it see the result.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing`; nothing is written.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
            Predicate("toolchain.monomer_library", "is_true",
                      why="the ideal tau and its sigma come from the library"),
        ),
        cannot=(
            "act without consequences for the peptide plane. The check "
            "measures the plane before and after and declines a move that "
            "breaks it.",
            "be treated as a restraint correction. It moves the main chain, "
            "so the recipient site has to support it in absolute terms.",
        ),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this sub-operation. It "
                        "shares the acceptance path that was validated for "
                        "angles, under the stricter conformation claim.",
    ),
    Operation(
        id="geometry.plane",
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore',), title="Correct a protein side chain's planarity",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="plane",
        asserts="a protein side chain's planar group is planar. It moves "
                "the group's atoms along the plane normal and asserts "
                "nothing about where the group sits.",
        claim=CLAIM_RESTRAINT,
        evidence_required=False, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="Density is not a condition: planarity on the "
                            "protein is standard geometry and is corrected. "
                            "The operation is called with geometry_only, "
                            "the record carries density_assessed false, and "
                            "the run record names every residue corrected "
                            "this way.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
            Predicate("toolchain.monomer_library", "is_true",
                      why="the planes and their sigmas are the library's"),
        ),
        cannot=(
            "correct the peptide plane, which spans two residues; such a "
            "row is left for a person.",
            "correct a ligand's plane, which keeps the conformer route.",
            "move the main chain: N, CA, C and O are held.",
        ),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this sub-operation.",
    ),
    Operation(
        id="geometry.idealise",
        reads=('standard_geometry.n_above_bar',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'density.n_poor'), title="Idealise a residue's geometry",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="idealise",
        asserts="this residue's internal geometry belongs at the library's "
                "ideal conformation, which is a claim about where several "
                "atoms are and not about one measured value.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing`; nothing is written.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
            Predicate("toolchain.monomer_library", "is_true",
                      why="the ideal conformation is the library's"),
        ),
        cannot=(
            "preserve a deliberate strained conformation. Idealising removes "
            "the evidence that it was strained.",
            "be undone selectively. It moves the whole residue.",
        ),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this sub-operation.",
    ),
    Operation(
        id="model.drop_zero_occupancy",
        reads=(),
        # Measured on the released cohort. Of the 200 cohort entries, 14
        # carry an atom at occupancy 0, and 13 of those could be
        # measured through this operation. Removing those atoms raised
        # the clashscore past `molprobity.TOLERANCE` in 5 of 13, by up
        # to +3.66 on 7VRE (10.04 -> 13.70), and the rotamer outlier
        # percentage in 5 of 13, by up to +1.38 on 1FOC (21.35 ->
        # 22.73). Both are rates, clashes per 1000 atoms and outliers
        # per evaluable side chain, so a heavy-atom deletion moves each
        # denominator even where the contact list is byte-identical.
        disturbs=('independent_quality.clashscore',
                  'independent_quality.rotamer_outlier_percent'),
        title="Remove atoms at occupancy zero",
        kind=WRITES, module="model.drop_zero_occupancy", function="apply",
        asserts="an atom at occupancy 0 contributes nothing to the "
                "calculated structure factors, so it is a coordinate "
                "with no experimental support.",
        # A deletion that needs no evidence argument. An edit that moves
        # atoms asserts something about where they belong and changes
        # Fcalc; this one does neither. Contribution is scaled by
        # occupancy, so an atom at 0 contributes exactly zero and
        # removing it leaves every calculated amplitude identical.
        # Measured on one entry at zero cycles: R and R-free were
        # identical before and after removing every such atom.
        #
        # The Fcalc argument covers R-free and nothing else, so
        # `global_fit.recalculated.r_free` is not in `disturbs`. The two
        # MolProbity quantities are not computed from the structure
        # factors, so an unchanged Fcalc says nothing about them; both
        # are declared above with the measurement.
        claim=CLAIM_DELETION,
        evidence_required=False, evidence_argument="",
        evidence_without_it="not applicable: the operation rests on "
                            "the occupancy already in the file, which "
                            "is not evidence that has to be supplied.",
        preconditions=(),
        cannot=("remove a hydrogen at occupancy 1: those DO contribute "
                "to Fcalc, so removing them would move R away from the "
                "refined value and the deposited number would no "
                "longer belong to the deposited model",
                "decide whether an atom SHOULD have been at occupancy "
                "0: it acts on what the file says, and a wrongly "
                "zeroed atom is removed rather than restored",
                "repair an alternative-conformation group whose "
                "occupancies do not sum to 1: that is reported and not "
                "acted on, because the right total is a refinement "
                "decision"),
    ),
    Operation(
        id="geometry.declash",
        reads=('independent_quality.clashscore', 'density.n_poor'),
        disturbs=('independent_quality.clashscore',
                  'independent_quality.rotamer_outlier_percent',
                  'density.n_poor', 'standard_geometry.n_above_bar'),
        title="Relieve a close contact the data licenses a move for",
        kind=WRITES, module="geometry.declash", function="resolve",
        asserts="this contact's weakly supported side belongs somewhere "
                "else, and the map says where.",
        # A conformational claim, so the recipient site must support it.
        # It is not a restraint claim: nothing here asserts that a
        # measured value should sit nearer an ideal, and the difference
        # decides which density condition applies.
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="nothing is written and the state is NOT "
                            "MEASURED. A contact cannot be judged "
                            "without the map that would license the "
                            "move.",
        preconditions=(
            Predicate("maps.available", "==", True,
                      "the decision is a density decision, so without a "
                      "map there is no decision to make"),
            # The map must also be this model's. A map from another
            # model would judge these coordinates against density they
            # did not produce, and a deposition package can arrive
            # carrying no map that matches its own model.
            Predicate("maps.matches_model", "==", True,
                      "a map from a different model judges these "
                      "coordinates against density they did not "
                      "produce"),
        ),
        cannot=("move a backbone atom: a side-chain refit does not "
                "reach one, and refitting the side chain instead would "
                "change an atom that is not the problem",
                "act on a contact whose separation is below the map's "
                "resolution: the two atoms merge into one feature and "
                "the map cannot say which should move",
                "act on a contact describing disorder: a high-B atom in "
                "weak density is the data, not a misplaced atom, and "
                "moving it models order that was not observed",
                "act on a contact naming an atom the model does not "
                "carry, which is every riding hydrogen in a deposited "
                "file"),
        cost_key="molprobity",
        cost_note="two MolProbity runs plus one real-space refit per "
                  "residue",
        validation=UNVALIDATED,
        validation_note="On one structure, 24 contacts "
                        "gave 4 actionable, 2 reachable and 0 with "
                        "density support strong enough to license a "
                        "move, so the write path has not yet been "
                        "exercised on a real case.",
        notes="Judged by MolProbity's clashscore and rotamer per cent, "
              "which the refit does not optimise and cannot see, and by "
              "whether the targeted contacts actually shrank. The "
              "density the refit selected by is deliberately not part "
              "of the verdict."),
    Operation(
        id="geometry.flip",
        reads=('independent_quality.clashscore',), disturbs=('independent_quality.clashscore', 'density.n_poor'), title="Flip an ASN, GLN or HIS terminal group",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="flip",
        asserts="the two atoms at the end of this side chain are the wrong "
                "way round, because the density cannot tell N from O and the "
                "hydrogen-bonding pattern can.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing`; nothing is written.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
        ),
        cannot=(
            "be decided by the density. A 180 degree flip of an amide is very "
            "nearly isoelectronic at this resolution, which is why the "
            "operation exists at all. The evidence is the contact pattern.",
            "apply to any residue but the pairs in `fix.FLIP_PAIRS`.",
        ),
        constants=("FLIP_PAIRS",),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this sub-operation.",
    ),
    Operation(
        id="geometry.rotamer",
        reads=('independent_quality.rotamer_outlier_percent', 'density.n_poor'), disturbs=('independent_quality.clashscore', 'density.n_poor', 'standard_geometry.n_above_bar'), title="Substitute a library rotamer",
        kind=WRITES, module="geometry.fix", function="apply",
        sub_operation="rotamer",
        asserts="this side chain belongs in a different library rotamer, so "
                "the atoms beyond CB belong somewhere else and the site "
                "receiving them must support it.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="sf",
        evidence_opt_out="geometry_only",
        evidence_without_it="`evidence.EvidenceMissing`; nothing is written.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
            Predicate("flags.rotamer_outliers", ">", 0,
                      "a rotamer substitution with no rotamer outlier is a "
                      "change of conformation with nothing asking for it"),
        ),
        target_preconditions=(
            Predicate("residue.has_sidechain_torsion", "is_true",
                      why="a residue with no rotatable side-chain torsion has "
                          "no rotamer to substitute"),
        ),
        cannot=(
            "reach a conformation that is not in the library. Where the "
            "density wants something between rotamers, use "
            "real_space.torsion_refit, which is continuous.",
            "be judged by the density alone. Density chose nothing here, but "
            "a conformation change that improves density can still add "
            "clashes and rotamer outliers; the write is gated on MolProbity "
            "for that reason.",
        ),
        constants=("CHI_REACHED_DEG",),
        cost_key="geometry.apply",
        cost_note="TOTAL for the n operations in the timing row, not per "
                  "operation. The timed run measured each one against the "
                  "density, the collateral restraints, the peptide plane and "
                  "the clashes, and declined all of them, so the figure is "
                  "the full decision cost with no write on the end.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this sub-operation.",
    ),

    # ------------------------------------------------------------ solvent --
    Operation(
        id="solvent.prune",
        reads=('independent_quality.clashscore',),
        # The clashscore is not declared here, on the ground that a
        # deletion cannot create a steric overlap. What is declared is
        # every quantity computed from the model's scattering: taking a
        # water out removes its contribution, so the fit changes
        # everywhere and the site it occupied becomes unmodelled
        # difference density.
        disturbs=('global_fit.recalculated.r_free',
                  'global_fit.recalculated.r_work',
                  'density.n_poor'),
        title="Delete an ordered water the data does not support",
        kind=WRITES, module="refine.run", function="review_waters",
        asserts="nothing should be modelled at this site. Under the "
                "default rule, on EITHER of two grounds: the water "
                "clashes with a neighbour and its own density does not "
                "support it, or the difference map actively refutes it "
                "at below -3 sigma whatever its contacts. Under "
                "removal_rule='report_flagged', which the decision loop "
                "uses, the water carries a report-flagged ground (a "
                "serious clash, a clash with RSCC below 0.80, or mFo-DFc "
                "below -3 sigma) and the loop keeps the deletion only "
                "where the map recomputed without it shows its site "
                "empty.",
        claim=CLAIM_DELETION,
        evidence_required=False, evidence_argument="maps",
        evidence_opt_out="",
        evidence_without_it="Without `maps` neither the weak-density "
                            "nor the refuting-density reason can be "
                            "established from the model, so the only "
                            "removal ground left is a report-supplied "
                            "clash combined with report-supplied weak "
                            "density. With neither a map nor a report "
                            "the triage deletes nothing and says so, "
                            "which is a measured emptiness and not a "
                            "clean structure.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
        ),
        cannot=(
            "judge an ion. The triage is gated on a water name, "
            "`WATER_NAMES = {HOH, DOD, WAT}`, so a badly placed zinc or "
            "chloride receives no verdict here. A crystallization "
            "additive (sulfate, glycerol and the other "
            "codes of `refine.additives.ADDITIVES`) is deleted only under "
            "removal_rule='report_flagged' with remove_additives, where "
            "the validation report flags it and the file declares a "
            "subject of investigation that is not that additive. An ion "
            "is removed only where the caller names it in "
            "`ions_to_remove`, and whether it may go is settled by the "
            "structural-ion rule in `orchestrate.phases`, not by this "
            "route.",
            "delete on WEAK density alone. A well refined structure "
            "has weak waters however good it is, so a poor RSCC, a "
            "high RSRZ or a bottom-decile EDIAm yields REVIEW. "
            "REFUTING density is different and does remove on its own: "
            "mFo-DFc below -3 sigma is the map denying that there is "
            "an atom there.",
            "remove on a clash without a validation report. A clash "
            "alone yields REVIEW, and the weak-density reasons that "
            "turn it into a removal are the report's real-space "
            "metrics, so a run with no report removes on the map arm "
            "alone. The orchestration driver passes the report to this "
            "operation where the run has one.",
            "delete a REVIEW water unless `remove_review` is passed, "
            "which is off by default because a REVIEW verdict means "
            "the evidence did not decide.",
            "distinguish a water that CAUSED a clash from one that "
            "merely sits in it. The module says so: a serious clash "
            "with adequate density is reported as a clash 'whether or "
            "not the water was the problem'.",
            "protect a coordinated metal. An ion named in "
            "`ions_to_remove` is removed without a check here; the "
            "protection is the structural-ion rule in "
            "`orchestrate.phases`, which decides on the depositor's "
            "`structural_ions` list and on whether the difference "
            "density refutes the ion.",
        ),
        constants=("WATER_NAMES",),
        cost_key="",
        cost_note="UNMEASURED on this route. The triage is a "
                  "symmetry-aware neighbour search over every ordered "
                  "water plus two map samples each, so it scales with "
                  "the solvent count and not with the targets.",
        validation=UNVALIDATED,
        validation_note="No independent judgement of this route. The "
                        "verdict rules are read from the module and the "
                        "deletion has not been scored against a wwPDB "
                        "report before and after.",
    ),

    # -------------------------------------------------------- real space --
    Operation(
        id="real_space.torsion_refit",
        reads=('density.n_poor',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar'),
        title="Refit a side chain by a continuous torsion search",
        kind=WRITES, module="geometry.real_space", function="apply_fits",
        asserts="this side chain belongs at a different set of torsion "
                "angles, chosen continuously rather than from a library, "
                "because the density is better there.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="maps",
        evidence_opt_out="",
        evidence_without_it="There is no opt-out: `maps` is a required "
                            "argument. A map of another crystal is refused by "
                            "cell and space group before anything is sampled.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row edit"),
            Predicate("maps.available", "is_true",
                      why="the search is scored on 2mFo-DFc"),
            Predicate("maps.matches_model", "is_true",
                      why="a decision taken against one model and applied to "
                          "another is a decision about a file nobody looked "
                          "at"),
            Predicate("toolchain.molprobity", "is_true",
                      why="the write is gated on clashscore and rotalyze, "
                          "which chose no target for this operation and do "
                          "decide whether its result is kept. Without them "
                          "the gate reports COULD_NOT_RUN, which is not a "
                          "pass"),
        ),
        target_preconditions=(
            Predicate("residue.has_sidechain_torsion", "is_true",
                      why="there is nothing to search otherwise"),
            Predicate("residue.in_disordered_segment", "is_false",
                      why="where the main chain is as weak as the side chain "
                          "and the B factors run well above the chain median, "
                          "the density is weak because the region is mobile. "
                          "A refit then moves atoms without the data deciding "
                          "where they go, and driving those flags down is "
                          "cosmetic"),
        ),
        cannot=(
            "change a bond length or a bond angle. It turns torsions; every "
            "bond and angle it moves is preserved.",
            "clear a real-space outlier whose cause is main-chain disorder. "
            "On a worked structure 21 of the 30 worst residues by RSRZ had "
            "BOTH halves weak, and 6 of 36 scored glycines carried RSRZ above "
            "2, which no side-chain operation can touch.",
            "guarantee a conformation it accepts is clash-free. Of the "
            "clashing pairs one judged run introduced, the acceptance "
            "condition as it now stands refuses some and would still admit "
            "most.",
            "keep a side chain in a rotamer well. The module says so itself: "
            "nothing in the search consults a rotamer evaluator, so a "
            "continuous search is free to stop between wells, and one judged "
            "run produced new rotamer outliers. The only rotamer check on "
            "this route is the MolProbity gate at the write, which is "
            "whole-model and refuses the WRITE rather than the operation.",
            "be scored on what the report scores. The report scores "
            "whole-residue real-space R; this search maximises one "
            "side-chain atom's 2mFo-DFc value.",
        ),
        constants=("WINDOW_DEG", "STEP_DEG", "CONVERGED", "MAX_SWEEPS",
                   "MIN_GAIN_SIGMA"),
        cost_key="real_space.apply_fits",
        cost_note="TOTAL for the n targeted residues, not per residue, and it "
                  "includes the MolProbity gate, which is two measurements of "
                  "about 4.5 s on this structure. Budget roughly 2 s per "
                  "residue plus 9 s fixed.",
        validation=PARTIALLY_REPAIRED,
        validation_note="The one independent judgement of this route is "
                        "negative, and it predates the current acceptance "
                        "condition. Judged by the wwPDB report, one run of "
                        "refits cleared none of the outliers it was aimed "
                        "at and added clashing pairs and rotamer outliers, "
                        "every one of them inside a residue it had moved. "
                        "Under the current condition the worst cases are "
                        "refused, and of those clashing pairs some are "
                        "refused and most are still admitted. TREAT A "
                        "RESULT FROM THIS ROUTE AS A PROPOSAL, and have an "
                        "instrument with no part in the selection judge it.",
    ),
    Operation(
        id="real_space.report",
        title="Report what a torsion refit would do, without writing",
        kind=PROPOSES, module="geometry.real_space", function="refine_residue",
        asserts="nothing. It measures the gain a refit would produce and "
                "restores the coordinates it moved.",
        claim=CLAIM_NONE,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true",
                      why="the search is scored on the map"),
        ),
        target_preconditions=(
            Predicate("residue.has_sidechain_torsion", "is_true",
                      why="nothing to search otherwise"),
        ),
        cannot=(
            "tell you whether the refit is a good idea. It reports the "
            "density gain, which is the quantity the search optimises, and "
            "the damage a refit does shows up in quantities it does not "
            "read.",
        ),
        cost_key="real_space.refine_residue",
        validation=VALIDATED,
        validation_note="Validated as a MEASUREMENT by a recovery control: a "
                        "residue displaced by a known amount is recovered. "
                        "That is a statement about the search, not about "
                        "whether applying it helps.",
    ),
    Operation(
        id="density_fit.modes",
        title="Score a side chain's library rotamers against the density",
        kind=PROPOSES, module="geometry.density_fit", function="fit_residue",
        asserts="nothing. It ranks discrete candidate conformations by the "
                "weakest side-chain atom's density and restores the residue.",
        claim=CLAIM_NONE,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true", why="it scores on the map"),
        ),
        target_preconditions=(
            Predicate("residue.has_sidechain_torsion", "is_true",
                      why="there are no modes to score otherwise"),
        ),
        cannot=(
            "find a conformation between library rotamers. It is discrete by "
            "construction; the continuous search beat it by 16 degrees on a "
            "worked case.",
        ),
        constants=("TOP_MODES", "MIN_GAIN_SIGMA"),
        cost_key="density_fit.fit_residue",
        validation=VALIDATED,
        validation_note="Validated as a MEASUREMENT by the same recovery "
                        "control shape.",
    ),

    # ------------------------------------------------------------ mini-rsr --
    Operation(
        id="coot_rsr.all_atom_refit",
        reads=('density.n_poor',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar'),
        title="All-atom real-space refinement of a residue (coot-mini-rsr)",
        kind=WRITES, module="geometry.coot_rsr", function="refine_flagged",
        asserts="every atom of this residue belongs somewhere slightly else, "
                "found by a restrained all-atom real-space refinement rather "
                "than by turning torsions.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true", why="it refines on a map"),
            Predicate("maps.matches_model", "is_true",
                      why="a map of another crystal is a refusal"),
            Predicate("toolchain.mini_rsr", "is_true",
                      why="`MiniRsrUnavailable` is raised without the binary"),
            Predicate("toolchain.molprobity", "is_true",
                      why="the write is gated on MolProbity"),
        ),
        target_preconditions=(
            Predicate("residue.in_disordered_segment", "is_false",
                      why="same reason as the torsion refit: weak density "
                          "from "
                          "mobility does not locate atoms"),
        ),
        cannot=(
            "run on a model it cannot reduce to a polymer PDB. It stages a "
            "polymer-only PDB for the refinement.",
            "be reported as validated. It has accepted 0 operations on "
            "either structure it has been run on, so no output of this route "
            "has ever been judged, and no figure for it is currently "
            "supported by a measurement.",
        ),
        constants=("WEIGHT", "MIN_GAIN_SIGMA", "MAX_ATOM_LOSS_SIGMA",
                   "MAX_SHIFT_A"),
        cost_key="coot_rsr.refine_flagged",
        cost_note="TOTAL for the n targeted residues, in the reporting form. "
                  "Each residue is a separate coot-mini-rsr process.",
        validation=UNVALIDATED,
        validation_note="Never independently tested. No operation of this "
                        "route has ever been accepted, so there is nothing a "
                        "validation report could have judged.",
    ),

    Operation(
        id="coot_rsr.ligand_refit",
        reads=('density.n_poor',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar'),
        title="Real-space refit of every copy of one component (coot-mini-rsr)",
        kind=WRITES, module="geometry.coot_rsr", function="refit_ligand",
        asserts="each copy of this component belongs somewhere slightly "
                "else, found by a restrained all-atom real-space refinement "
                "against its own dictionary.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true", why="it refines on a map"),
            Predicate("maps.matches_model", "is_true",
                      why="a map of another crystal is a refusal"),
            Predicate("toolchain.mini_rsr", "is_true",
                      why="`MiniRsrUnavailable` is raised without the binary"),
        ),
        cannot=(
            "run without a restraint dictionary for the component. `dictin` "
            "is required, because a component the monomer library does not "
            "define has no restraints to refine under.",
            "accept on density. A real-space refit optimises map fit, so "
            "map fit is reported as the OBJECTIVE and never as the judge. "
            "The three acceptance arms are per-atom density loss, bond Z, "
            "and the MolProbity clashscore.",
            "decide at all when the caller supplies neither clashscore. "
            "The verdict is UNDECIDED rather than accepted, because the "
            "clashscore arm is the only one the refit does not optimise "
            "against.",
            "detect OVER-restraint. The geometry arm refuses a bond that "
            "CROSSES `GEOMETRY_BAR_Z`, so it has a ceiling and no floor: a "
            "refit that drove a ligand's bond RMSZ from 1.23 to 0.32 passed "
            "all three arms. A result tighter than the dictionary's own "
            "spread is a model following restraints rather than density, "
            "and nothing here reports it.",
        ),
        constants=("WEIGHT", "MAX_ATOM_LOSS_SIGMA", "GEOMETRY_BAR_Z",
                   "MAX_CLASHSCORE_RISE"),
        cost_key="coot_rsr.refit_ligand",
        cost_note="TOTAL for every copy of the component. Each copy is a "
                  "separate coot-mini-rsr process.",
        validation=UNVALIDATED,
        validation_note="Never independently tested. It has been run on one "
                        "structure, and no accepted output of this route "
                        "has been judged by a validation report.",
    ),

    # ------------------------------------------------------------ deletion --
    Operation(
        id="sidechain.truncate",
        # The two MolProbity quantities are declared from a measurement.
        # A deletion cannot create a contact, and it still moves both,
        # because each is a rate over a count the deletion changes.
        # Truncating every LYS, ARG, GLU, GLN and MET of a released
        # entry to CB, one run each, 29 of 30 measurable, raised the
        # clashscore past `molprobity.TOLERANCE` in 16 of 29 and the
        # rotamer outlier percentage in 29 of 29. On LYS A/4 the
        # package's own `molprobity.verdict_for_write` returns REFUSE:
        # clashscore 4.03 -> 4.05 and rotamer outliers
        # 1.70 -> 1.71 per cent, with the printed contact list unchanged
        # either side.
        reads=('density.n_poor',),
        disturbs=('density.n_poor', 'global_fit.recalculated.r_free',
                  'independent_quality.clashscore',
                  'independent_quality.rotamer_outlier_percent'),
        title="Remove the side-chain atoms beyond a named atom",
        kind=WRITES, module="geometry.sidechain", function="truncate",
        asserts="the atoms beyond this one were NOT OBSERVED. That is a claim "
                "about the experiment, it is not reversible by the next "
                "refinement, and it competes with zero occupancy and with "
                "modelling at full length at a high B factor.",
        claim=CLAIM_DELETION,
        evidence_required=True, evidence_argument="maps",
        evidence_opt_out="without_density_because",
        evidence_without_it="`EvidenceNotDeclared` is raised. Passing "
                            "`without_density_because='...'` records what the "
                            "claim rests on instead, in the file's own "
                            "record.",
        preconditions=(
            Predicate("model.format", "==", "mmcif", "row delete"),
        ),
        target_preconditions=(
            Predicate("residue.ring_closes_on_mainchain", "is_false",
                      why="`RingClosesOnMainChain`, raised on the bond graph "
                          "before any density is read. PRO is the case that "
                          "occurs"),
            Predicate("residue.altloc_ambiguous", "is_false",
                      why="`AltlocAmbiguous`: a residue with alternate "
                          "conformations and none named"),
            Predicate("residue.sidechain_profile_monotonic", "is_true",
                      why="'truncate to the last ordered atom' has no answer "
                          "where the per-atom profile does not decay. On a "
                          "worked residue the outermost atom was the "
                          "STRONGEST, while the minimum used to select it "
                          "was below zero"),
        ),
        cannot=(
            "choose the cut point. The residue and the last atom to keep are "
            "both the caller's, because the map does not decide between "
            "truncating, zeroing the occupancy and modelling at full length.",
            "change SEQRES. The polymer still contains the residue and the "
            "model describes part of it.",
            "leave a fragment bonded to nothing that stays; "
            "`FragmentWouldBreak` refuses that.",
        ),
        constants=("MONOTONIC_TOLERANCE", "POCKET_RADIUS"),
        cost_key="document.row_edit_write",
        cost_note="Timed as the shared read, row-edit and write cost of this "
                  "file format. The deletion itself is a handful of rows; the "
                  "per-atom density profile that informs it is "
                  "sidechain.evidence and is timed separately.",
        validation=UNVALIDATED,
        validation_note="The refusals are controlled. The screen that finds "
                        "candidates reads the per-atom PROFILE and not the "
                        "side-chain minimum, because a profile that does not "
                        "decay outward has no last ordered atom: on a worked "
                        "residue one outermost atom was the strongest in "
                        "the side chain and the other read below zero, so "
                        "the minimum and the profile point opposite ways.",
    ),
    Operation(
        id="sidechain.evidence",
        title="The per-atom density evidence for one side chain",
        kind=MEASURES, module="geometry.sidechain",
        function="residue_evidence",
        asserts="nothing. It reports the per-atom profile, whether it decays "
                "outward, what sits in the pocket, and what the evidence does "
                "and does not decide.",
        claim=CLAIM_NONE,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true", why="it samples the map"),
        ),
        cannot=(
            "recommend truncation. It can report that the evidence does not "
            "decide, and that is a real verdict rather than a failure.",
        ),
        cost_key="sidechain.residue_evidence",
        validation=UNVALIDATED,
    ),

    # ----------------------------------------------------------- refinement --
    Operation(
        id="refine.refmac",
        reads=('global_fit.recalculated.r_free',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar', 'density.n_poor', 'global_fit.recalculated.r_free'), title="Reciprocal-space refinement (REFMAC5)",
        kind=WRITES, module="refine.refmac", function="run",
        asserts="the model as a whole fits the data better after refinement, "
                "judged by R and R-free. Every atom may move.",
        claim=CLAIM_REFINEMENT,
        evidence_required=True, evidence_argument="mtz",
        evidence_without_it="`mtz` is a required argument; the reflections "
                            "ARE the evidence.",
        preconditions=(
            Predicate("toolchain.refmac", "is_true",
                      why="`RefmacNotFound` otherwise"),
            Predicate("reflections.available", "is_true",
                      why="there is nothing to refine against"),
        ),
        cannot=(
            "preserve a coordinate correction made against the restraint "
            "library. Every one of 5 corrections tested returned toward the "
            "flagged value after refinement, one of them past its original.",
            "attribute an R-free change to a preceding correction unless the "
            "depositor's own protocol is being reproduced. A re-refinement "
            "that reaches a different R-free is a different protocol.",
            "be judged on R-free alone. A cycle that added 15 clashing pairs "
            "and 4 rotamer outliers moved R-free by +0.0004, which is inside "
            "what the free set resolves.",
        ),
        constants=("DEFAULT_KEYWORDS", "RFREE_NOISE"),
        cost_key="refine.refmac_ncyc0",
        cost_note="At ncyc 0 this is a map calculation and is the floor. "
                  "See refine.refmac_ncyc10 in the same table for a real "
                  "refinement; the cost scales with the cycle count.",
        validation=NOT_ATTRIBUTABLE,
        validation_note="It runs and it answers the resolution question by "
                        "paired refinement. Re-refinement of a worked "
                        "structure reached an R-free 0.0045 above the "
                        "depositor's, so the protocol is not the "
                        "depositor's and no R-free change can be assigned to "
                        "a correction.",
    ),
    Operation(
        id="refine.local",
        reads=('global_fit.recalculated.r_free', 'density.n_poor'), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar', 'density.n_poor', 'global_fit.recalculated.r_free'),
        title="Refine named residues against the data, everything else held",
        kind=WRITES, module="refine.local", function="refine_locally",
        asserts="these residues belong at a conformation the DATA prefers, "
                "found by refining them with the restraints that define the "
                "quantities in question, while everything else is held so "
                "that what changed is what was freed.",
        claim=CLAIM_REFINEMENT,
        evidence_required=True, evidence_argument="sf",
        evidence_without_it="`sf` is a required argument. The reflections "
                            "ARE the evidence, and the restraint set is the "
                            "monomer library's.",
        preconditions=(
            Predicate("toolchain.refmac", "is_true",
                      why="it drives REFMAC"),
            Predicate("reflections.available", "is_true",
                      why="there is nothing to refine against"),
        ),
        cannot=(
            "establish that a correction is right. It establishes that a "
            "correction happened, that it stayed local, and what it cost on "
            "the quantities it does not optimise. Whether the archive then "
            "clears the flag is the validation service's to say.",
            "be run unrestrained and stay attributable. Ten unrestrained "
            "cycles on one structure moved all three of its flagged link "
            "angles toward their ideal AND made every independent quantity "
            "worse: clashscore up by 1.15, side-chain outliers up by 1.02 "
            "percentage points, R-free up by 0.0019, and the overfitting "
            "gap up by 0.0106.",
            "report its anchoring as effective without the control run. "
            "`baseline=False` skips the unrestrained arm, and the record "
            "then says the anchoring is UNVERIFIED rather than effective: "
            "held and free residues move by different amounts whether or "
            "not anything is restrained, so only the CHANGE in that ratio "
            "is evidence that the restraints bit.",
            "omit a target the model does not carry. A missing "
            "residue is reported, because a dropped target makes the free "
            "set smaller than the caller asked for without saying so.",
        ),
        cost_key="refine.refmac_ncyc10",
        cost_note="TWO REFMAC runs by default, the restrained one and its "
                  "unrestrained control, so about twice the `seconds` here. "
                  "`baseline=False` halves it and costs the anchoring "
                  "claim.",
        validation=UNVALIDATED,
        validation_note="No instrument outside this package has judged its "
                        "output. Its own control is the unrestrained "
                        "baseline arm, which is what makes the locality "
                        "claim checkable rather than asserted.",
    ),
    Operation(
        id="refine.paired",
        reads=('global_fit.recalculated.r_free',), disturbs=('independent_quality.clashscore', 'independent_quality.rotamer_outlier_percent', 'standard_geometry.n_above_bar', 'density.n_poor', 'global_fit.recalculated.r_free'),
        title="Paired refinement, to test a resolution cut",
        kind=WRITES, module="refine.paired", function="run",
        asserts="the data support refining to the finer limit, or they do "
                "not, judged by refining one model at two limits and scoring "
                "both against the common reflections.",
        claim=CLAIM_REFINEMENT,
        evidence_required=True, evidence_argument="mtz",
        evidence_without_it="`mtz` is a required argument.",
        preconditions=(
            Predicate("toolchain.refmac", "is_true", why="it drives REFMAC"),
            Predicate("reflections.available", "is_true",
                      why="nothing to refine against otherwise"),
        ),
        cannot=(
            "separate two limits the free set cannot resolve. On a worked "
            "structure an 801-reflection free set could not separate the "
            "difference from zero, and the honest answer is that the limits "
            "are not separated.",
            "decide whether to reprocess the data. That is a decision about "
            "the images and it is the depositor's.",
        ),
        constants=("RFREE_BAR", "REPRODUCES_WITHIN", "RESAMPLES"),
        cost_key="refine.refmac_ncyc10",
        cost_note="This is the cost of ONE refinement. Paired refinement runs "
                  "two of them plus two scoring passes, so budget about four "
                  "times the `seconds` here.",
        validation=UNVALIDATED,
        validation_note="It ran on a real structure and answered the "
                        "resolution question there, reporting the interval "
                        "the free set resolves alongside the difference, "
                        "which is what makes the answer readable. NO "
                        "INSTRUMENT OUTSIDE THIS PACKAGE HAS JUDGED ITS "
                        "OUTPUT: the comparison is against its own free set, "
                        "so 'it answered the question' is not the same claim "
                        "as 'the answer was checked'.",
    ),
    Operation(
        id="refine.waters",
        reads=('density.n_poor', 'global_fit.recalculated.r_free'), disturbs=('global_fit.recalculated.r_free', 'density.n_poor', 'independent_quality.clashscore'), title="Review and prune questionable waters",
        kind=WRITES, module="refine.run", function="review_waters",
        asserts="these modelled waters were not observed, or are better "
                "explained as something else.",
        claim=CLAIM_DELETION,
        evidence_required=False, evidence_argument="maps",
        evidence_without_it="It runs without maps and triages on the "
                            "validation report and on B factors alone, which "
                            "is a weaker basis and the record says so. "
                            "`remove_review=False` keeps every water the "
                            "triage only questioned.",
        preconditions=(
            Predicate("flags.water_flags", ">", 0,
                      "there is nothing to review otherwise"),
        ),
        cannot=(
            "decide that a peak is an ion rather than a water. It reports the "
            "evidence; the identification is chemistry the depositor knows.",
        ),
        constants=("CLASH_SERIOUS", "RSCC_POOR", "B_RATIO_HIGH"),
        cost_key="refine.review_waters",
        cost_note="MEASURED ON A MODEL WITH NO WATERS, so n is 0 and the "
                  "figure is the floor: the triage itself was not exercised. "
                  "It is not a cost for a structure with hundreds of waters.",
        validation=UNVALIDATED,
    ),
    Operation(
        id="refine.carry",
        reads=(), disturbs=(),
        title="Carry deposition annotations into a refined model",
        kind=WRITES, module="refine.carry", function="carry",
        asserts="nothing about the science. It asserts that the refined "
                "coordinates and the annotated file describe the same "
                "structure, and refuses when they do not.",
        claim=CLAIM_ANNOTATION,
        evidence_required=False,
        evidence_without_it="No density is involved. The comparison is of "
                            "composition between the two files.",
        preconditions=(
            Predicate("annotation.carry_needed", "is_true",
                      why="there is nothing to carry otherwise"),
            Predicate("model.format", "==", "mmcif",
                      why="the annotations are mmCIF categories"),
        ),
        cannot=(
            "move an atom. It copies annotation categories.",
            "proceed when the composition differs; `CarryRefused` names the "
            "difference.",
            "inherit a category the refinement is the authority on and "
            "supplied no value for, unless INHERIT_WHEN_SILENT declares that "
            "reading sound. It refuses and names the category, and "
            "`drop_when_refinement_silent` is the declared route to drop the "
            "annotated file's copy instead.",
        ),
        constants=("FROM_REFINEMENT", "DROP", "INHERIT_WHEN_SILENT"),
        cost_key="refine.carry",
        validation=UNVALIDATED,
    ),

    # --------------------------------------------------------------- ligand --
    Operation(
        id="ligand.identify",
        title="identify a modelled component and correct its code and "
              "atom names",
        # The component code and the atom names are what every
        # restraint lookup keys on, so changing them changes which
        # dictionary a later refinement applies. Nothing moves: the
        # coordinates are byte-identical before and after, measured at
        # 8155 and 3964 atoms on two models. It is declared as
        # disturbing the geometry quantities because a different
        # restraint dictionary is a different standard to be judged
        # against.
        reads=('standard_geometry.n_above_bar',),
        disturbs=('standard_geometry.n_above_bar',),
        kind=WRITES, module="ligand.identify", function="advise",
        asserts="that the modelled atoms are those of a named component, "
                "and nothing about whether their geometry is correct. The "
                "composition decides the compound, the measured ring state "
                "the form, the bond topology the component, and a graph "
                "isomorphism maps the atom names. Where two candidates "
                "differ only in stereochemistry NEITHER is applied and "
                "both are reported.",
        claim=CLAIM_ANNOTATION,
        evidence_required=False, evidence_argument="",
        evidence_without_it="No map is consulted. This identifies the "
                            "component from the coordinates' own "
                            "connectivity; whether the ligand is supported "
                            "by density is `ligand_density`, a separate "
                            "call that is not wired into this one.",
        preconditions=(
            Predicate("toolchain.monomer_library_components", ">", 0,
                      why="without a component dictionary there is "
                          "nothing to identify against, and an absence "
                          "would be read as the component not existing"),
            Predicate("ligand.candidates_separable", "==", True,
                      why="where two candidates survive composition, ring "
                          "state and topology and differ only in "
                          "stereochemistry, NEITHER is applied and both "
                          "are reported. A chiral assignment from "
                          "geometry at these resolutions is one heuristic "
                          "deciding what a structure states it contains. "
                          "A partial atom mapping is refused for the same "
                          "reason: a file carrying some of the "
                          "component's names and some of the depositor's "
                          "is neither, and a code set without the names "
                          "leaves REFMAC reporting a library name clash."),
        ),
        cannot=(
            "decide between components that differ only in "
            "stereochemistry. Composition, ring state and topology are "
            "all blind to chirality, and this package does not assign it "
            "from geometry: at the resolutions it meets, a chiral call "
            "from a single heuristic would decide what a structure "
            "states it contains. Both candidates are reported and "
            "NEITHER is applied.",
            "say whether the modelled geometry is correct. It identifies "
            "which component the atoms are OF. Whether the ligand is "
            "supported by its density is `ligand_density`, which is a "
            "separate call and is not wired into this one.",
            "apply a partial atom mapping. A file carrying some of the "
            "component's atom names and some of the depositor's is "
            "neither, so an incomplete mapping is refused outright.",
            "correct a component whose connectivity matches nothing in "
            "the dictionaries. That is not a naming error and a rename "
            "cannot reconcile it.",
        ),
        cost_key="ligand.edit",
        validation=UNVALIDATED,
    ),

    Operation(
        id="ligand.edit",
        reads=('standard_geometry.n_above_bar',), disturbs=('standard_geometry.n_above_bar', 'independent_quality.clashscore', 'density.n_poor'), title="Edit ligand rows in _atom_site",
        kind=WRITES, module="ligand.edit", function="apply",
        asserts="depends entirely on the operation: a code change asserts the "
                "compound is a different compound, an occupancy change "
                "asserts how much of it is there, a removal asserts it was "
                "not observed. Read the operation, not the call.",
        claim=CLAIM_ANNOTATION,
        evidence_required=False, evidence_argument="",
        evidence_without_it="No map is consulted. `ligand_density` is the "
                            "separate call that measures whether a modelled "
                            "ligand is supported, and it is not wired into "
                            "this one.",
        preconditions=(
            Predicate("model.format", "==", "mmcif",
                      why="`EditError`: edits are row edits to _atom_site so "
                          "that nothing else in the file can change"),
        ),
        cannot=(
            "be half applied. The first operation that cannot be applied "
            "raises and no model is written, with one qualification: a "
            "conformer generated from a SMILES has already been generated and "
            "that dictionary survives the refusal, recorded in "
            "GENERATED_BUT_NOT_APPLIED.json.",
            "tell you that a component code is wrong. `ligand_identity` and "
            "`check_ligands` do that.",
        ),
        cost_key="document.row_edit_write",
        cost_note="Timed as the shared read / row-edit / write cost. An "
                  "operation that generates a conformer from a SMILES runs "
                  "AceDRG first, which is minutes and is not included here.",
        validation=UNVALIDATED,
    ),

    Operation(
        id="ligand.retarget",
        reads=('standard_geometry.n_above_bar',), disturbs=('standard_geometry.n_above_bar',),
        title="Rename a candidate dictionary's atoms to the model's own",
        kind=WRITES, module="ligand.retarget", function="retarget",
        asserts="that the two files describe the same molecule and that the "
                "candidate's atoms correspond to the model's one for one. It "
                "asserts nothing about whether the candidate's targets are "
                "better: that is `reference.compare_candidate`'s question "
                "and this is the step after it.",
        claim=CLAIM_NONE,
        evidence_required=False, evidence_argument="",
        evidence_without_it="No map and no model are read. This writes a "
                            "restraint dictionary, not coordinates, and "
                            "nothing here measures fit.",
        preconditions=(
            Predicate("ligand.dictionary_pair", "==", "same_molecule",
                      why="`CannotRetarget`: the atoms are mapped by graph "
                          "isomorphism on element and degree over heavy "
                          "atoms, and a candidate for a different molecule "
                          "refuses rather than returning a partial map"),
        ),
        cannot=(
            "make a dictionary correct. It makes a dictionary READABLE by a "
            "refinement that matches restraints to atoms by name, which is "
            "a different property.",
            "be driven by the orchestration loop, which supplies one "
            "`model` and one `out_dir` while this operation takes two "
            "named dictionaries and an `out_path`. It IS reached from "
            "both transports: `--retarget-dictionary CANDIDATE "
            "REFERENCE` at the command line, and `retarget_dictionary` "
            "on the server.",
        ),
        cost_key="document.row_edit_write",
        cost_note="Two dictionary files read and one written. No refinement "
                  "and no external program.",
        validation=UNVALIDATED,
        notes="A row naming an atom with no counterpart is dropped and the "
              "count reported per loop, which is right when the reference "
              "carries no hydrogens. `strict=True` refuses instead.",
    ),

    # ---------------------------------------------------------- measurement --
    Operation(
        id="measure.geometry",
        title="Measure every bond, angle and plane against the library",
        kind=MEASURES, module="geometry.measure", function="measure",
        asserts="nothing. It reports Z values against the monomer library and "
                "counts what exceeds the threshold.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("toolchain.monomer_library", "is_true",
                      why="there is no ideal to compare against otherwise"),
        ),
        cannot=(
            "tell you what the wwPDB report will say. This is a local Z "
            "against the CCP4 monomer library and the report uses its own "
            "expected values; the two disagree in both directions.",
            "measure an angle that spans the peptide bond. No per-monomer "
            "restraint set defines one; `geometry.link.link_angles` does.",
        ),
        constants=("Z_OUTLIER", "PLANE_OUTLIER"),
        cost_key="measure.measure",
        validation=VALIDATED,
        validation_note="It is the selector whose 12 operations the wwPDB "
                        "service then judged, which is the one place in this "
                        "package where a local measurement and an independent "
                        "instrument have been compared.",
    ),
    Operation(
        id="geometry.propose",
        title="Turn validation-report rows into candidate operations",
        kind=PROPOSES, module="geometry.fix", function="propose",
        asserts="nothing. It proposes; `apply` accepts or declines each one "
                "on its own evidence.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("report.available", "is_true",
                      why="`targets_from_report` reads the report XML"),
        ),
        cannot=(
            "tell you what the route will DO. A proposal is a report row "
            "turned into a request; whether it is applied is decided by "
            "`apply` against the density, the collateral restraints, the "
            "peptide plane and the clashes. The only thing that answers "
            "'what is in the next package' is running the route end to end "
            "against the current code, which is seconds.",
            "be checked by calling a capability directly. A route reached "
            "from a demonstration and a route reached from the production "
            "path are two different tests, and only the second says what the "
            "product does.",
        ),
        cost_key="geometry.propose",
        validation=UNVALIDATED,
    ),
    Operation(
        id="link.resolve",
        title="Resolve a flagged angle that spans the peptide bond",
        kind=MEASURES, module="geometry.link",
        function="resolve_flagged_angle",
        asserts="which peptide LINK defines this angle, and what the library "
                "says its ideal and sigma are.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("toolchain.monomer_library", "is_true",
                      why="the LINK records are the library's"),
        ),
        cannot=(
            "move the angle, and neither can the geometry route. The "
            "rotation that route performs walks one component's bond graph "
            "and the fragment to move lies in the other residue, so a run of "
            "14 such rows produced 14 operations and 0 applied. The "
            "operation that moves an inter-residue angle is "
            "`refine.local`, which refines the two residues against the "
            "data under the library's own peptide-link restraint and holds "
            "everything else. This call resolves the TARGET for it.",
            "choose between two framings of an atom-name triple without the "
            "observed value. It refuses rather than guessing.",
        ),
        constants=("C_N_BONDED_MAX", "OBSERVED_MATCH_DEG"),
        cost_key="link.resolve",
        validation=UNVALIDATED,
    ),
    Operation(
        id="rotamer.propose",
        title="Propose a rotamer from the NCS copies that agree",
        kind=PROPOSES, module="geometry.rotamer", function="propose",
        asserts="nothing. It reports which NCS copies agree on a conformation "
                "and how well the flagged copy's density supports its own.",
        claim=CLAIM_NONE,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="`maps` is a required argument.",
        preconditions=(
            Predicate("maps.available", "is_true", why="it samples the map"),
            Predicate("toolchain.molprobity", "is_true",
                      why="rotalyze provides the flagged set"),
        ),
        cannot=(
            "be used as a reason to leave something alone or to change it. "
            "The underlying NCS classification was tested against 96 held-out "
            "entries and had no discriminating power: 0.925 of 'systematic' "
            "positions left unchanged against 0.921 of 'isolated'. Use it as "
            "a pointer to where to LOOK.",
            "transfer a conformation on the grounds that another copy is "
            "better supported. Better support elsewhere is a reason to "
            "consider a candidate and is not evidence about the site "
            "receiving it.",
        ),
        constants=("SAME_CONFORMER_DEG", "MIN_CONSENSUS_COPIES"),
        cost_key="rotamer.propose",
        validation=REFUTED,
        validation_note="The NCS-consensus classification this rests on is "
                        "recorded as refuted-as-predictor in "
                        "`depverdict.diagnose.status`.",
    ),
    Operation(
        id="validate.molprobity",
        title="Measure clashscore and rotamer outliers",
        kind=MEASURES, module="validate.molprobity", function="measure",
        asserts="nothing. It reports two numbers from an instrument outside "
                "this package.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("toolchain.molprobity", "is_true",
                      why="without it nothing is measured, which is not a "
                          "pass"),
        ),
        cannot=(
            "see real-space fit, geometry Z, or anything about the data. It "
            "is a model-only measure.",
        ),
        cost_key="validate.molprobity",
        validation=VALIDATED,
        validation_note="REPRODUCES THE ARCHIVE'S VERDICT on both worked "
                        "structures, to 0.11 and 0.00 of a clashscore unit. "
                        "That agreement, on n = 2, is why it is usable as a "
                        "gate. It is not the archive's service, and the "
                        "archive's `clashing pairs` is a different count "
                        "from `clashscore`.",
    ),

    # --------------------------------------------------------------- gates --
    Operation(
        id="gate.molprobity_write",
        title="Refuse a write that raised clashscore or rotamer outliers",
        kind=GATES, module="validate.molprobity", function="verdict_for_write",
        asserts="the model about to be written is no worse than the model it "
                "came from, on two quantities the operation that produced it "
                "did not optimise.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("toolchain.molprobity", "is_true",
                      why="`require=True` turns an absent toolchain into a "
                          "raise; without it the verdict is COULD_NOT_RUN, "
                          "which is NOT a pass"),
        ),
        cannot=(
            "see real-space fit or R-free. A write it passes can still have "
            "made the density fit worse.",
            "run after the fact. It compares a staged file against its "
            "source, and the staged file is promoted only if neither quantity "
            "rose.",
        ),
        cost_key="validate.molprobity",
        cost_note="TWICE the `seconds` here: the gate measures the staged "
                  "model and the model it came from.",
        validation=VALIDATED,
        validation_note="It refuses the one run independently known to be "
                        "bad, on the two quantities that run did not "
                        "optimise.",
    ),
    Operation(
        id="gate.cycle_judge",
        title="Accept or reject a whole cycle",
        kind=GATES, module="refine.cycle", function="judge",
        asserts="nothing the refit optimises got worse. ACCEPTANCE IS NOT "
                "'THE MODEL IMPROVED'; the module says so in the field it "
                "returns.",
        claim=CLAIM_NONE,
        preconditions=(
            Predicate("toolchain.molprobity", "is_true",
                      why="two of the three criteria are MolProbity's"),
        ),
        cannot=(
            "be read as a judgement on R-free alone. A cycle that added 15 "
            "clashing pairs and 4 rotamer outliers moved R-free by +0.0004, "
            "which an R-free-only loop would have accepted.",
            "stand in for a validation report. The three criteria are local "
            "proxies for it.",
            "be changed mid-run. `register` refuses to continue a run whose "
            "criteria have since changed.",
        ),
        constants=("CRITERIA", "MAX_CYCLES"),
        cost_key="cycle.measure",
        validation=UNVALIDATED,
        validation_note="The judge is controlled on a replay of the one run "
                        "independently known to be bad, which it rejects, and "
                        "on an improvement, which it accepts. THE LOOP HAS "
                        "EXECUTED ZERO CYCLES on a structure.",
    ),
    Operation(
        id="refine.place_waters",
        reads=('density.n_poor', 'global_fit.recalculated.r_free'), disturbs=('global_fit.recalculated.r_free', 'density.n_poor', 'independent_quality.clashscore'),
        title="Place ordered solvent at unmodelled difference density",
        kind=WRITES, module="refine.place_waters", function="place",
        asserts="this unmodelled positive difference peak is an ordered "
                "water: a donor or acceptor sits within hydrogen-bonding "
                "range, nothing sits closer than a clash distance, and the "
                "peak and volume are consistent with one atom.",
        claim=CLAIM_CONFORMATION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="the lobes cannot be found at all, and the "
                            "operation has nothing to place. Map currency is "
                            "measured and a map that is not current for the "
                            "model is refused.",
        preconditions=(
            Predicate("density.unmodelled_positive_density.n_lobes", ">", 0,
                      "there is no candidate site otherwise"),
            Predicate("maps.coefficients", "is_true",
                      "both 2mFo-DFc and mFo-DFc are needed: the first to "
                      "score occupancy, the second to find the peak"),
            Predicate("global_fit.resolution", "<=", 2.8,
                      "below this ordered solvent is not resolved as "
                      "individual sites"),
        ),
        cannot=(
            "tell a water from an ion. Every placement is labelled a water "
            "BY ASSUMPTION and the record says so.",
            "be justified by R-free. Adding waters adds parameters, and "
            "R-free can then move in either direction whether or not a "
            "water is real, so the operation's own acceptance never "
            "consults it. In the decision loop the "
            "cycle's judge applies the bar on R-free against the run's "
            "input to every operation, this one included, which can refuse "
            "a placement and never justifies one. The loop places only "
            "into a model under-watered for its resolution, under "
            "`UNDER_WATERED_RULE`, whose last test is that every placed "
            "water keeps its density in the map recomputed from the model "
            "carrying it.",
            "place a water into density that belongs to a side chain "
            "WITHOUT the classifier: such a water does not clash, so no "
            "clash check and no validation report would catch it. The "
            "side_chain_density class exists for that case and refuses it.",
        ),
        constants=("PEAK_SIGMA_MIN", "MAP_2FOFC_MIN", "H_BOND_MAX_A",
                   "MIN_ANY_ATOM_A", "LOBE_RADIUS_MAX_A",
                   "LOW_RESOLUTION_LIMIT_A", "DISPUTED_RESIDUES",
                   "UNDER_WATERED_FRACTION", "STRICT_MIN_ANY_ATOM_A",
                   "STRICT_H_BOND_MAX_A", "REMOVED_SITE_CLEARANCE_A",
                   "NEXT_MAP_ROUNDS_MAX", "NEXT_MAP_REFUTING_SIGMA"),
        cost_key="",
        validation=VALIDATED,
        validation_note="Positive control: 12 of 12 known waters replaced "
                        "after deletion, median 0.31 A, max 0.56 A. On one "
                        "structure 57 were placed and the wwPDB report "
                        "returned clashscore unchanged at 3.3300, rscc "
                        "median 0.949, and no water in any contact.",
    ),
    Operation(
        id="ligand.rebuild_hand",
        reads=('global_fit.recalculated.r_free',),
        disturbs=('global_fit.recalculated.r_free',
                  'independent_quality.clashscore',
                  'independent_quality.rotamer_outlier_percent',
                  'density.n_poor'),
        title="Rebuild a ligand's centres modelled at the opposite hand to "
              "its declared component",
        kind=WRITES, module="ligand.hand", function="rebuild_hand",
        asserts="the component at this site is the one its code declares, "
                "so every centre its definition declares carries the "
                "definition's hand. Nothing about where the density puts "
                "the group: the atoms an inversion moves, and the pendant "
                "groups beside them, are placed from the definition onto "
                "the atoms that stay, or the whole component is placed on "
                "a ring system that carries no inverted centre with a "
                "linked atom's bond kept within 0.25 A of the link's "
                "ideal; the map chooses only among placements that all "
                "carry the declared hand and keep a declared link's bond "
                "to its partner atom (its length, and each placed "
                "neighbour's distance to the partner atom), and the "
                "component and the residues in contact with it are "
                "refined with the coordinates of the rest held. The "
                "refinement refines coordinates only: every atom's "
                "isotropic residual B and occupancy and the TLS tensors are "
                "held; in a TLS model a moved atom's written B follows the "
                "group to its new position. The same refinement without "
                "the correction, the paired twin, is what the judge compares "
                "it with (criteria version 10), the clash contacts at the "
                "atoms the correction moved counted on both.",
        claim=CLAIM_DECLARED_COMPOSITION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="no placement is chosen and nothing is "
                            "written: the torsions of the moved atoms are "
                            "chosen on the map. The map does not decide "
                            "the hand and is not read by the judge.",
        preconditions=(
            Predicate("model.format", "==", "mmcif",
                      "the rebuilt atoms are written as row edits of "
                      "_atom_site, so the deposition header survives"),
            Predicate("reflections.available", "is_true", None,
                      "the rebuilt model is refined against the data"),
            Predicate("maps.available", "is_true", None,
                      "the torsions of the moved atoms are chosen on the "
                      "map"),
            Predicate("toolchain.refmac", "is_true", None,
                      "the refinement is REFMAC's; a covalently linked "
                      "component also needs refmacat and AceDRG"),
        ),
        cannot=(
            "decide that the declared component is the compound in the "
            "crystal. That is the depositor's statement, by code or by "
            "name. Where the modelled stereoisomer is itself a "
            "component of the dictionary and no identity was stated, "
            "the policy puts the choice to the depositor instead of "
            "proposing this.",
            "invert a centre whose inversion would move a covalently "
            "linked atom, or one that is itself the linked atom. It "
            "refuses with the centre named.",
            "rebuild a centre that is planar in the model, which "
            "carries no hand. That is a question for refinement and "
            "its restraints.",
            "read the hand from the density. At most resolutions the "
            "map does not separate the two hands at one centre. The "
            "density reported is the refined omit reading at the original "
            "and rebuilt positions, and the map each placement was chosen "
            "on carries a translated control per placement so its power "
            "is visible.",
            "act on alternate conformations of the component.",
            "check the angle at a link's partner atom while placing: the "
            "placement filter holds the link's bond length and the placed "
            "atoms' distances to the partner atom, and the refinement "
            "restrains the link's angles afterwards.",
            "refine B factors or TLS. Once a run has kept a hand "
            "correction and none is left to propose, the loop proposes "
            "refine.refmac once more, B factors and TLS included, judged "
            "as a refinement; where that cycle is rolled back or not "
            "proposed, or a correction is kept after it, the rebuilt atoms "
            "keep the B factors the model gave them.",
        ),
        constants=("N_CONFORMERS", "SEED", "ANCHOR_RMSD_BAR_A",
                   "ANCHOR_SHELL", "TORSION_STEP_DEG",
                   "TORSION_FINE_DEG", "CONTACT_BAR_A",
                   "POLAR_CONTACT_BAR_A", "BOUNDARY_BOND_TOLERANCE_A",
                   "CONTROL_SHIFT_A", "LINK_IDEAL_TOLERANCE_A"),
        cost_key="",
        cost_note="NOT TIMED as a row. One rebuild is an embedding of the "
                  "component's conformers, a torsion search over every "
                  "conformer within the anchor bar in each search space, "
                  "scored on an omit map, and three local refinements of "
                  "coordinates: the rebuild, its paired baseline and the "
                  "refined omit; with the judge's MolProbity copy passed, "
                  "as the decision loop passes it, two clashscore "
                  "measurements for the baseline, and in the loop the "
                  "judge's measurement of the paired twin (a zero-cycle "
                  "recalculation and its MolProbity measurements, as for "
                  "the corrected model); a covalently linked "
                  "component adds AceDRG's link description, about 90 s "
                  "the first time and cached after.",
        validation=UNVALIDATED,
        validation_note="No validation report has judged a model this "
                        "operation produced. Its controls rebuild fixtures "
                        "built from the dictionary's ideal coordinates.",
    ),
    Operation(
        id="protein.fix_ca_hand",
        reads=('global_fit.recalculated.r_free',),
        disturbs=('global_fit.recalculated.r_free',
                  'independent_quality.clashscore',
                  'independent_quality.rotamer_outlier_percent',
                  'density.n_poor'),
        title="Correct a standard residue's C-alpha modelled with the D "
              "hand",
        kind=WRITES, module="geometry.ca_hand", function="fix_ca_hand",
        asserts="this residue is the standard L amino acid its code "
                "declares, so its CA carries the L hand. HA and the side "
                "chain are reflected through the plane of N, CA and C, or "
                "the side chain is built from the library at a rotamer, "
                "the map chooses among candidates that all carry the L "
                "hand, and the residue and the residues in contact with "
                "it are refined with the coordinates of the rest held. The "
                "refinement refines coordinates only: every atom's "
                "isotropic residual B and occupancy and the TLS tensors are "
                "held; in a TLS model a moved atom's written B follows the "
                "group to its new position. The same refinement without "
                "the correction, the paired twin, is what the judge compares "
                "it with (criteria version 10), the clash contacts at the "
                "atoms the correction moved counted on both.",
        claim=CLAIM_DECLARED_COMPOSITION,
        evidence_required=True, evidence_argument="maps",
        evidence_without_it="no candidate is chosen and nothing is "
                            "written. The map does not decide the hand and "
                            "is not read by the judge.",
        preconditions=(
            Predicate("model.format", "==", "mmcif",
                      "the corrected atoms are written as row edits of "
                      "_atom_site"),
            Predicate("reflections.available", "is_true", None,
                      "the corrected model is refined against the data"),
            Predicate("maps.available", "is_true", None,
                      "the side chain is chosen on the map"),
            Predicate("toolchain.monomer_library", "is_true", None,
                      "the library declares the hand at CA and supplies "
                      "the ideal side chain"),
            Predicate("toolchain.refmac", "is_true", None,
                      "the refinement is REFMAC's"),
        ),
        target_preconditions=(
            Predicate("residue.comp", "in",
                      sorted(["ALA", "ARG", "ASN", "ASP", "CYS", "GLN",
                              "GLU", "HIS", "ILE", "LEU", "LYS", "MET",
                              "PHE", "PRO", "SER", "THR", "TRP", "TYR",
                              "VAL"]),
                      "a standard L residue; a residue declared D is "
                      "never corrected toward L"),
        ),
        cannot=(
            "correct a residue declared D (DSN, DAL and the other D "
            "codes). Its code declares the D hand.",
            "move the main chain. A wrong-handed CA can be the signature "
            "of a misplaced main chain, which this does not rebuild; the "
            "density reading is reported for a person to judge.",
            "read the hand from the density. The residue's code decides "
            "it; the map chooses only among side chains that all carry "
            "it.",
            "act on alternate conformations, or on a residue addressed "
            "by an insertion code.",
            "refine B factors or TLS. Once a run has kept a hand "
            "correction and none is left to propose, the loop proposes "
            "refine.refmac once more, B factors and TLS included, judged "
            "as a refinement; where that cycle is rolled back or not "
            "proposed, or a correction is kept after it, the corrected "
            "atoms keep the B factors the model gave them.",
        ),
        constants=("STANDARD_L", "TOP_MODES", "CONTROL_SHIFT_A"),
        cost_key="",
        cost_note="NOT TIMED as a row. One correction is an omit map, a "
                  "handful of side-chain candidates scored on it, and "
                  "three local refinements of coordinates: the correction, "
                  "its paired baseline and the refined omit; with the "
                  "judge's MolProbity copy passed, as the decision loop "
                  "passes it, two clashscore measurements for the "
                  "baseline, and in the loop the judge's measurement of "
                  "the paired twin (a zero-cycle recalculation and its "
                  "MolProbity measurements, as for the corrected "
                  "model).",
        validation=UNVALIDATED,
        validation_note="No validation report has judged a model this "
                        "operation produced. Its controls correct fixtures "
                        "built from the monomer library's ideal "
                        "coordinates.",
    ),
    Operation(
        id="gate.anchor_verify",
        title="Refuse a run that silently anchored nothing",
        kind=GATES, module="refine.anchor", function="verify",
        asserts="the held residues moved measurably less than the free ones, "
                "so the restraints bit.",
        claim=CLAIM_NONE,
        cannot=(
            "tell whether the right residues were held. It measures that "
            "SOMETHING was held.",
        ),
        constants=("MIN_RATIO",),
        cost_key="",
        validation=VALIDATED,
        validation_note="It detects the four of the five candidate keyword "
                        "forms that impose 0 restraints while exiting 0.",
    ),
)


# ==========================================================================
# Measured costs
#
# Generated by `measure_costs()` in this file. Regenerate with:
#
#   python3 -m depverdict.orchestrate.catalogue --measure \
#       --model <mmcif> --maps <mtz with FWT/PHWT> --sf <mtz> \
#       --out <dir> --json <where to write>
#
# and paste the result here. Every entry carries what it ran over, so a cost
# can be read as a rate rather than as a constant.
# ==========================================================================
MEASURED_COSTS: dict = {
        "measured_on": {
            "model_sha256_12": "be9a4cb612d7",
            "atom_count": 4400,
            "maps_sha256_12": "e46889f70705",
            "reflections_sha256_12": "e46889f70705",
            "inputs_named_how": "by digest. The files are unpublished coordinates held outside this repository; the digest identifies them to anyone who holds them."
        },
        "measured_at": "2026-11-11T13:56:18",
        "generator": "depverdict.orchestrate.catalogue.measure_costs",
        "machine": {
            "platform": "Linux-7.0.0-28-generic-x86_64-with-glibc2.39",
            "python": "3.13.11"
        },
        "costs": {
            "measure.measure": {
                "seconds": 0.128,
                "n": 4400,
                "n_counts": "atoms"
            },
            "library.restraints": {
                "seconds": 0.0,
                "n": 20,
                "n_counts": "distinct components"
            },
            "maps.load": {
                "seconds": 0.094,
                "n": 1,
                "n_counts": "map files"
            },
            "validate.molprobity": {
                "seconds": 4.612,
                "n": 4400,
                "n_counts": "atoms"
            },
            "real_space.refine_residue": {
                "seconds": 1.414,
                "n": 10,
                "n_counts": "residues, and the figure is PER RESIDUE"
            },
            "density_fit.fit_residue": {
                "seconds": 0.647,
                "n": 10,
                "n_counts": "residues, and the figure is PER RESIDUE"
            },
            "sidechain.residue_evidence": {
                "seconds": 0.003,
                "n": 10,
                "n_counts": "residues, and the figure is PER RESIDUE"
            },
            "document.row_edit_write": {
                "seconds": 0.006,
                "n": 4400,
                "n_counts": "atoms"
            },
            "geometry.propose": {
                "seconds": 0.011,
                "n": 1,
                "n_counts": "report files"
            },
            "geometry.apply": {
                "seconds": 0.211,
                "n": 4,
                "n_counts": "proposed operations",
                "note": "AllDeclined: no operation was applied, so no model was written. 4 were declined: the experimental density does not support moving these atoms: every moved atom is still in ordered density, but C has f"
            },
            "real_space.apply_fits": {
                "seconds": 23.929,
                "n": 10,
                "n_counts": "targeted residues"
            },
            "coot_rsr.refine_flagged": {
                "seconds": 3.773,
                "n": 10,
                "n_counts": "targeted residues"
            },
            "cycle.measure": {
                "seconds": 2.986,
                "n": 4400,
                "n_counts": "atoms"
            },
            "refine.review_waters": {
                "seconds": 0.122,
                "n": 0,
                "n_counts": "modelled waters"
            },
            "refine.carry": {
                "seconds": 0.04,
                "n": 4400,
                "n_counts": "atoms"
            },
            "rotamer.propose": {
                "seconds": 2.165,
                "n": 4400,
                "n_counts": "atoms"
            },
            "link.resolve": {
                "seconds": 0.111,
                "n": 40,
                "n_counts": "adjacent residue pairs"
            },
            "refine.refmac_ncyc0": {
                "seconds": 12.48,
                "n": 4400,
                "n_counts": "atoms, at ncyc 0"
            },
            "refine.refmac_ncyc10": {
                "seconds": 29.283,
                "n": 4400,
                "n_counts": "atoms, at ncyc 10"
            }
        }
    }


def measure_costs(model: str, maps: str, sf: str, out_dir: str,
                  *, report: str = "", max_seqid: int | None = None,
                  include_refmac: bool = True,
                  observation: str = "") -> dict:
    """Time each operation on one structure and return the cost table.

    This is the generator of `MEASURED_COSTS`. Each entry records the seconds
    and what it ran over (`n` and what `n` counts), and the table records the
    structure and atom count it ran on, so that a cost can be read against
    its denominator.

    `max_seqid` caps the residues any per-residue timing may touch, for a
    structure where part of the sequence is unsettled and must not be
    touched. The per-residue timings, the proposed operations and the link
    angles skip every residue above it. The whole-model measurements still
    read the full model.
    """
    import gemmi

    from ..diagnose import density as D
    from ..geometry import (density_fit, fix, library, measure as gmeasure,
                            real_space, sidechain)
    from ..validate import molprobity

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    st = gemmi.read_structure(model)
    st.setup_entities()
    st.setup_cell_images()
    atoms = sum(len(r) for ch in st[0] for r in ch)

    costs: dict = {}

    def timed(key: str, n, counts: str, fn):
        t0 = time.perf_counter()
        try:
            fn()
            note = ""
        except Exception as exc:                       # noqa: BLE001
            note = f"{type(exc).__name__}: {exc}"[:200]
        dt = time.perf_counter() - t0
        costs[key] = {"seconds": round(dt, 3), "n": n, "n_counts": counts,
                      "note": note}

    timed("measure.measure", atoms, "atoms", lambda: gmeasure.measure(st))
    timed("library.restraints",
          len({r.name for ch in st[0] for r in ch}), "distinct components",
          lambda: library.restraints({r.name for ch in st[0] for r in ch}))
    # The load is timed and the object is never sampled, so it declares
    # that instead of comparing a frame.
    timed("maps.load", 1, "map files",
          lambda: D.Maps(maps).declare_no_model_frame(
              "timing the load only; this object is never sampled"))
    timed("validate.molprobity", atoms, "atoms",
          lambda: molprobity.measure(model))

    maps_obj = D.Maps(maps)
    maps_obj.assert_matches_model(st)
    L = library.restraints({r.name for ch in st[0] for r in ch})

    # Per-residue timings, over residues that carry a side chain and that sit
    # at or below `max_seqid` where one was given.
    picks = []
    for ch in st[0]:
        for res in ch:
            if max_seqid is not None and res.seqid.num > max_seqid:
                continue
            comp = L.get(res.name.strip().upper())
            if comp is None:
                continue
            if len([a for a in res if a.element.name != "H"]) <= 5:
                continue
            picks.append((ch.name, res, comp.rt))
            if len(picks) >= 10:
                break
        if len(picks) >= 10:
            break

    def _per_residue(key, fn):
        t0 = time.perf_counter()
        ok = 0
        err = ""
        for chain_name, res, rt in picks:
            try:
                fn(chain_name, res, rt)
                ok += 1
            except Exception as exc:                   # noqa: BLE001
                err = err or f"{type(exc).__name__}: {exc}"[:200]
        dt = time.perf_counter() - t0
        costs[key] = {"seconds": round(dt / max(ok, 1), 3), "n": ok,
                      "n_counts": "residues, and the figure is PER RESIDUE",
                      "note": err}

    _per_residue("real_space.refine_residue", lambda c, r, rt:
                 real_space.refine_residue(st, r, rt, maps_obj,
                                           chain_name=c, seqid=r.seqid.num))
    _per_residue("density_fit.fit_residue", lambda c, r, rt:
                 density_fit.fit_residue(st, r, rt, maps_obj,
                                         chain_name=c, seqid=r.seqid.num))
    _per_residue("sidechain.residue_evidence", lambda c, r, rt:
                 sidechain.evidence(st, r, rt, maps_obj, chain_name=c))

    # The file cost shared by every row-edit writer here, measured as a round
    # trip: read the mmCIF document, read the structure, write the document
    # back. A writer with no timing of its own is bounded below by this.
    def _round_trip():
        d = gemmi.cif.read(model)
        gemmi.read_structure(model).setup_entities()
        (out / "cost_roundtrip").mkdir(parents=True, exist_ok=True)
        d.write_file(str(out / "cost_roundtrip" / "roundtrip.cif"))
    timed("document.row_edit_write", atoms, "atoms", _round_trip)

    proposed = []
    if report:
        def _propose():
            targets, _ = fix.targets_from_report(report, st)
            proposed.extend(fix.propose(targets))
        timed("geometry.propose", 1, "report files", _propose)

    # The covalent route, end to end, on the operations the report asks for
    # at or below `max_seqid`. The cost is measured by running the route on
    # the current code.
    ops_here = [o for o in proposed
                if max_seqid is None or int(o.get("seqid", 0)) <= max_seqid]
    if ops_here:
        timed("geometry.apply", len(ops_here), "proposed operations",
              lambda: fix.apply(model, ops_here, str(out / "cost_fix"),
                                sf=sf))

    targets = {(c, r.seqid.num) for c, r, _ in picks}
    if targets:
        timed("real_space.apply_fits", len(targets), "targeted residues",
              lambda: real_space.apply_fits(
                  model, maps, str(out / "cost_rsr"), targets=targets,
                  molprobity_gate=True))
        from ..geometry import coot_rsr
        timed("coot_rsr.refine_flagged", len(targets), "targeted residues",
              lambda: coot_rsr.refine_flagged(
                  model, maps, str(out / "cost_coot"), targets=targets,
                  apply=False))

    from ..refine import cycle as _cycle
    timed("cycle.measure", atoms, "atoms", lambda: _cycle.measure(model))

    from ..refine import carry as _carry, run as _rrun
    timed("refine.review_waters",
          sum(1 for ch in st[0] for r in ch if r.name in ("HOH", "DOD")),
          "modelled waters",
          lambda: _rrun.review_waters(model, maps=maps,
                                      out_dir=str(out / "cost_waters")))
    # Carried onto itself, the cheapest valid case: the two files describe
    # the same structure, so the composition comparison runs in full and
    # nothing is refused. The cost is the comparison and the write.
    timed("refine.carry", atoms, "atoms",
          lambda: _carry.carry(model, model, str(out / "cost_carry")))

    from ..geometry import rotamer as _rot
    timed("rotamer.propose", atoms, "atoms",
          lambda: _rot.propose(model, maps))

    from ..geometry import link as _link
    def _links():
        ch = st[0][0]
        for i in range(min(40, len(ch) - 1)):
            if max_seqid is not None and ch[i + 1].seqid.num > max_seqid:
                continue
            _link.link_angles(ch, i, i + 1)
    timed("link.resolve", 40, "adjacent residue pairs", _links)

    if include_refmac:
        from ..refine import refmac
        timed("refine.refmac_ncyc0", atoms, "atoms, at ncyc 0",
              lambda: refmac.run(model, sf, str(out / "cost_refmac_ncyc0"),
                                 ncyc=0, require_ligands_preserved=False,
                                 observation=observation,
                                 # A timing of a zero-cycle calculation
                                 # is a measurement and refines nothing.
                                 b_model_mismatch_is_accepted=True))
        timed("refine.refmac_ncyc10", atoms, "atoms, at ncyc 10",
              lambda: refmac.run(model, sf, str(out / "cost_refmac_ncyc10"),
                                 ncyc=10, require_ligands_preserved=False,
                                 observation=observation))

    # The inputs are identified by digest and not by path, because they may
    # be unpublished coordinates and a path names both an account and a
    # structure. A digest identifies the file exactly to anyone holding it
    # and names nothing to anyone who does not.
    import hashlib

    def _digest(path) -> str:
        try:
            return hashlib.sha256(
                pathlib.Path(path).read_bytes()).hexdigest()[:12]
        except OSError:
            return ""

    return {
        "measured_on": {
            "model_sha256_12": _digest(model),
            "atom_count": atoms,
            "maps_sha256_12": _digest(maps),
            "reflections_sha256_12": _digest(sf),
            "inputs_named_how": (
                "by digest. The files are unpublished coordinates held "
                "outside this repository; the digest identifies them to "
                "anyone who holds them."),
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "depverdict.orchestrate.catalogue.measure_costs",
        "machine": {"platform": __import__("platform").platform(),
                    "python": __import__("platform").python_version()},
        "costs": costs,
    }


def _cost_for(key: str) -> dict:
    """The measured cost for `key`, or an explicit statement that there is
    none. An unmeasured cost is reported as unmeasured, never as zero and
    never as a guess."""
    if not key:
        return {"measured": False,
                "because": "this call is arithmetic on values already in "
                           "hand and was not timed separately"}
    table = (MEASURED_COSTS or {}).get("costs") or {}
    if key not in table:
        return {"measured": False,
                "because": f"no timing for {key!r} in MEASURED_COSTS. Re-run "
                           f"measure_costs() to produce one."}
    rec = dict(table[key])
    rec["measured"] = True
    # The structure and the date are stated once, under `costs_measured_on`
    # at the top of the catalogue, and `on` names where to find them.
    rec["on"] = "see catalogue()['costs_measured_on']"
    return rec


# ==========================================================================
# Assembly
# ==========================================================================

def _claim_of(op: Operation) -> dict:
    """The claim, cross-checked against the writer's own branch where the
    writer has one."""
    derived = fix_operation_claims()
    if op.module == "geometry.fix" and op.sub_operation:
        got = derived.get(op.sub_operation)
        return {"claim": got or op.claim,
                "provenance": (f"{DERIVED}: fix.py `_check(..., target, ...)` "
                               f"branch for op_{op.sub_operation}")
                if got else f"{HAND_WRITTEN}: no branch found",
                "agrees_with_hand_written": got == op.claim if got else None}
    return {"claim": op.claim,
            "provenance": f"{HAND_WRITTEN}: this operation is not one of the "
                          f"`fix` sub-operations, so no branch defines it"}


def record_for(op: Operation) -> dict:
    """The full catalogue record for one operation."""
    sig = signature_of(op.module, op.function)
    writers = coordinate_writers()
    qual = f"{op.module}.{op.function}"
    writes = writers.get(qual)
    claim = _claim_of(op)
    return {
        "id": op.id,
        "title": op.title,
        "kind": op.kind,
        "asserts": op.asserts,
        "claim": claim["claim"],
        "claim_means": _CLAIM_MEANS.get(claim["claim"], ""),
        "evidence": {
            "required": op.evidence_required,
            "argument": op.evidence_argument or None,
            "opt_out": op.evidence_opt_out or None,
            "without_it": op.evidence_without_it,
            "refuses_with": [e for e in raises_of(op.module, op.function)
                             if "Evidence" in e or "Declared" in e],
        },
        "preconditions": [p.as_dict() for p in op.preconditions],
        "target_preconditions": [p.as_dict()
                                 for p in op.target_preconditions],
        "cannot": list(op.cannot),
        "call": {
            "module": f"depverdict.{op.module}",
            "function": op.function,
            "sub_operation": op.sub_operation or None,
            **sig,
            "raises": raises_of(op.module, op.function),
            "constants": constants_of(op.module, op.constants),
        },
        "writes_coordinates": bool(writes),
        "writes_how": (writes or {}).get("writes"),
        "cost": {**_cost_for(op.cost_key),
                 **({"note": op.cost_note} if op.cost_note else {})},
        "independently_tested": op.validation,
        "independently_tested_note": op.validation_note,
        "independently_tested_by_route": (dict(op.validation_by_route)
                                          or None),
        "summary_from_docstring": summary_of(op.module, op.function),
        "provenance": {
            "asserts": HAND_WRITTEN,
            "claim": claim["provenance"],
            "cannot": HAND_WRITTEN,
            "preconditions": f"{HAND_WRITTEN}, as predicates over the "
                             f"documented state keys",
            "evidence.argument": HAND_WRITTEN,
            "evidence.refuses_with": f"{DERIVED}: `raise` statements in the "
                                     f"function body",
            "call": f"{DERIVED}: inspect.signature and the module's own "
                    f"constants",
            "writes_coordinates": f"{DERIVED}: source walk over "
                                  f"{', '.join(PACKAGES)}",
            "summary_from_docstring": f"{DERIVED}: first paragraph of the "
                                      f"docstring",
            "cost": (f"{DERIVED}: measure_costs() on a real structure"
                     if _cost_for(op.cost_key).get("measured")
                     else "not measured"),
            "independently_tested": f"{HAND_WRITTEN}, from the project record",
        },
    }


_CLAIM_MEANS = {
    CLAIM_RESTRAINT: "a measured value should sit closer to its library "
                     "ideal. A rigid move is a fraction of an Angstrom and "
                     "says nothing about where the group belongs, so the "
                     "density condition is that the support must not get "
                     "WORSE. A bond or angle at a standard amino acid is "
                     "corrected by refining the zone around it against the "
                     "map; there the density is recorded and is not a "
                     "condition, and the cycle's judge decides whether the "
                     "result is kept.",
    CLAIM_CONFORMATION: "the atoms belong somewhere else. The RECIPIENT site "
                        "must support them in absolute terms; better support "
                        "in another copy is not evidence about this site.",
    CLAIM_DELETION: "these atoms were not observed. Not reversible by the "
                    "next refinement, and it competes with zero occupancy and "
                    "with modelling at full length at a high B factor.",
    CLAIM_REFINEMENT: "the model as a whole fits the data better. Every atom "
                      "may move, so nothing afterwards is attributable to one "
                      "preceding change unless something was held.",
    CLAIM_ANNOTATION: "a statement about the FILE rather than about where the "
                      "atoms are.",
    CLAIM_DECLARED_COMPOSITION: (
        "the model now agrees with the component it declares: the "
        "stereochemistry of the named compound at a ligand, or the hand "
        "at the C-alpha of a residue. The chemistry decides. Kept when "
        "the corrected model agrees with that component and, against "
        "its paired twin (the same refinement without the correction), "
        "R-free is not worse beyond the pair's interval, the clashscore "
        "is not higher by more than 1.0 and the clash contacts at the "
        "atoms the correction moved number at most 2 more, the twin "
        "meeting the R-free and clashscore bars against the cycle's "
        "input; density is measured and reported and never the reason "
        "to keep. The operation's record names the sites under "
        "`corrects_toward` and the atoms it moved under `moved_atoms`."),
    CLAIM_NONE: "nothing. It measures or proposes.",
}


@functools.lru_cache(maxsize=1)
def catalogue() -> dict:
    """The whole catalogue, as plain JSON-serialisable data."""
    ops = {op.id: record_for(op) for op in OPERATIONS}
    return {
        "what_this_is": (
            "Every operation this package can perform on a structure, what "
            "each one ASSERTS, the evidence that claim needs, the predicates "
            "that say whether it is worth running on this structure, and what "
            "it cannot do. Choose one; do not infer what a route would do "
            "from a record of what it once did."),
        "how_to_read_a_record": {
            "asserts": "the claim the operation makes if you run it. Two "
                       "operations that both move atoms can be making "
                       "entirely different claims.",
            "claim": "restraint, conformation, deletion, refinement, "
                     "annotation or declared_composition. The acceptance "
                     "rule follows from this and not from the fact that "
                     "atoms moved.",
            "preconditions": "checkable predicates over the state record. A "
                             "predicate over a key the state does not carry "
                             "is UNDECIDED, which is not availability.",
            "cannot": "read this before proposing anything. The entries name "
                      "jobs the operation structurally cannot do.",
            "independently_tested": "whether an instrument with no part in "
                                    "selecting the operation has ever judged "
                                    "its output. The status is one of "
                                    "validated, unvalidated, "
                                    "refuted-as-predictor, "
                                    "refuted-then-repaired and "
                                    "runs-but-not-attributable, and "
                                    "`independently_tested_note` says what "
                                    "the judgement was where there has been "
                                    "one. Where one record covers routes "
                                    "judged differently, "
                                    "`independently_tested_by_route` gives "
                                    "the status per route.",
        },
        "how_to_build_the_state_this_reads": {
            "producer": "depverdict.orchestrate.state.state_brief(model, "
                        "reflections=..., maps=..., report=...)",
            "adapter": "depverdict.orchestrate.catalogue.from_state_brief"
                       "(brief) flattens that record onto the keys below and "
                       "DROPS every quantity it reports as NOT MEASURED, so "
                       "a predicate over one answers UNDECIDED rather than "
                       "comparing against nothing.",
            "per_residue": "catalogue.target_from_state_brief(brief, chain, "
                           "seqid) for the per-residue keys, which the "
                           "operations with target_preconditions need.",
            "machine": "catalogue.machine_state() reports what this machine "
                       "can run. An operation is unavailable for want of a "
                       "binary just as surely as for want of a flag to fix.",
            "then": "catalogue.surface(state, target) groups every operation "
                    "as available, rejected or undecided.",
        },
        "claim_vocabulary": dict(_CLAIM_MEANS),
        "state_keys": dict(STATE_KEYS),
        "target_state_keys": dict(TARGET_STATE_KEYS),
        "costs_measured_on": {
            **((MEASURED_COSTS or {}).get("measured_on") or {}),
            "measured_at": (MEASURED_COSTS or {}).get("measured_at"),
            "generator": (MEASURED_COSTS or {}).get("generator"),
            "machine": (MEASURED_COSTS or {}).get("machine"),
            "read_this_with_every_cost": (
                "every `seconds` below was measured on this structure, on "
                "one machine, once. It is an order of magnitude for "
                "choosing between operations and it is not a benchmark."),
        },
        "operations": ops,
        "coverage": coverage(),
    }


def operation(op_id: str) -> dict:
    return catalogue()["operations"][op_id]


def index() -> dict:
    """One line per operation, for a caller deciding which record to open.

    It carries the claim and the cost, because those are what a choice turns
    on, and the independent-test status, so that an operation no instrument
    has judged is distinguishable from one that has been.
    """
    rows = []
    for op_id, rec in catalogue()["operations"].items():
        cost = rec["cost"]
        rows.append({
            "id": op_id,
            "kind": rec["kind"],
            "asserts": rec["asserts"],
            "claim": rec["claim"],
            "writes_coordinates": rec["writes_coordinates"],
            "seconds": cost.get("seconds") if cost.get("measured") else None,
            "seconds_over": (f"{cost.get('n')} {cost.get('n_counts')}"
                             if cost.get("measured") else None),
            "independently_tested": rec["independently_tested"],
            "n_cannot": len(rec["cannot"]),
        })
    return {"read_the_full_record_before_calling_one": (
        "`operation(id)` carries what it cannot do, the evidence it needs "
        "and the preconditions. This index is for choosing which to open."),
        "operations": rows}


def availability(op_id: str, state: dict, target: dict | None = None) -> dict:
    """Is this operation worth running on this state?

    Three verdicts. REJECTED where a precondition is unmet, UNDECIDED where
    one could not be evaluated and none is unmet, AVAILABLE only where every
    precondition was evaluated and met.
    """
    op = next((o for o in OPERATIONS if o.id == op_id), None)
    if op is None:
        raise KeyError(op_id)
    checks = [p.check(state or {}) for p in op.preconditions]
    if target is not None:
        checks += [p.check(target) for p in op.target_preconditions]
    unmet = [c for c in checks if c["verdict"] == "unmet"]
    undecided = [c for c in checks if c["verdict"] == UNDECIDED]
    if unmet:
        verdict = REJECTED
    elif undecided:
        verdict = UNDECIDED
    else:
        verdict = AVAILABLE
    return {
        "id": op_id, "verdict": verdict,
        "unmet": unmet, "undecided": undecided,
        "met": [c for c in checks if c["verdict"] == "met"],
        "target_preconditions_evaluated": target is not None,
        "note": ("no target residue was supplied, so this operation's "
                 "per-residue preconditions were NOT evaluated and this "
                 "verdict is about the structure only"
                 if target is None and op.target_preconditions else ""),
    }


def surface(state: dict, target: dict | None = None) -> dict:
    """The decision surface: every operation, grouped by verdict."""
    rows = [availability(o.id, state, target) for o in OPERATIONS]
    groups: dict = {AVAILABLE: [], REJECTED: [], UNDECIDED: []}
    for r in rows:
        groups[r["verdict"]].append(r)
    return {
        "available": groups[AVAILABLE],
        "rejected": groups[REJECTED],
        "undecided": groups[UNDECIDED],
        "counts": {k: len(v) for k, v in groups.items()},
        "reading_it": (
            "UNDECIDED is not a soft yes. It means a precondition could not "
            "be evaluated because the state record does not carry the key, so "
            "nothing was established. Measure the key or treat the operation "
            "as unavailable."),
    }


# ==========================================================================
# Reading a state brief
#
# `state.state_brief()` is the producer. Its record is nested and every leaf
# carries its own status, so it is not directly comparable: a predicate
# applied to `{"status": "NOT MEASURED", "value": None}` would compare the
# wrapper and not a measurement.
#
# This adapter flattens it onto the documented keys and drops every leaf whose
# status is not MEASURED, so an unmeasured quantity becomes an absent key and
# the predicate over it is UNDECIDED by construction.
# ==========================================================================

def _value(node):
    """The measured value of a state-brief leaf, or `_ABSENT`."""
    if isinstance(node, dict) and "status" in node:
        return node["value"] if node.get("status") == "MEASURED" else _ABSENT
    return node if node is not None else _ABSENT


class _Absent:
    def __repr__(self):
        return "<absent>"


_ABSENT = _Absent()


def _put(into: dict, path: str, value) -> None:
    if value is _ABSENT or value is None:
        return
    node = into
    parts = path.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def machine_state() -> dict:
    """What this machine can run, measured by asking the locators.

    This is not part of the structure's state and is not in the state brief,
    because that record describes one model. An operation is unavailable for
    want of a binary just as surely as for want of a flag to fix, so the two
    have to arrive together.
    """
    out: dict = {}
    try:
        from ..refine.refmac import find_refmac
        find_refmac()
        _put(out, "toolchain.refmac", True)
    except Exception:                                   # noqa: BLE001
        _put(out, "toolchain.refmac", False)
    try:
        from ..geometry.coot_rsr import find_mini_rsr
        find_mini_rsr()
        _put(out, "toolchain.mini_rsr", True)
    except Exception:                                   # noqa: BLE001
        _put(out, "toolchain.mini_rsr", False)
    try:
        from ..validate import molprobity
        _put(out, "toolchain.molprobity",
             bool(molprobity.available().get("can_measure")))
    except Exception:                                   # noqa: BLE001
        _put(out, "toolchain.molprobity", False)
    try:
        from ..geometry import library
        lib = library.chosen()
        _put(out, "toolchain.monomer_library", bool(lib["path"]))
        # The dictionary is named beside the boolean. `library.chosen()`
        # carries the path, the source, the component count, the version
        # and the update date, and all of them are passed on so that the
        # state says which dictionary a library Z was measured against.
        # `_put` drops a None, so a field the library does not carry stays
        # absent and a predicate over it is UNDECIDED.
        if lib.get("path"):
            _put(out, "toolchain.monomer_library_path", lib.get("path"))
            _put(out, "toolchain.monomer_library_source", lib.get("source"))
            _put(out, "toolchain.monomer_library_components",
                 lib.get("components"))
            _put(out, "toolchain.monomer_library_version",
                 lib.get("version"))
            _put(out, "toolchain.monomer_library_update", lib.get("update"))
            _put(out, "toolchain.monomer_library_version_absent_because",
                 lib.get("version_absent_because"))
    except Exception:                                   # noqa: BLE001
        _put(out, "toolchain.monomer_library", False)
    return out


def from_state_brief(brief: dict, *, machine: bool = True) -> dict:
    """Flatten a `state.state_brief()` record onto the catalogue's keys.

    A quantity the brief reports as NOT MEASURED is left out rather than
    carried through as a zero or a None, so every predicate over it answers
    UNDECIDED and an operation cannot become available because a measurement
    failed.
    """
    out: dict = dict(machine_state()) if machine else {}
    if not isinstance(brief, dict):
        return out

    model = brief.get("model") or {}
    path = model.get("path")
    _put(out, "model.path", path)
    if path:
        _put(out, "model.format",
             "mmcif" if str(path).lower().endswith((".cif", ".mmcif"))
             else "pdb")
    _put(out, "model.atom_count", model.get("n_atoms"))

    inputs = brief.get("inputs") or {}
    _put(out, "reflections.path", inputs.get("reflections"))
    _put(out, "reflections.available", bool(inputs.get("reflections")))
    _put(out, "report.path", inputs.get("report"))
    _put(out, "report.available", bool(inputs.get("report")))

    # `maps_used` is MEASURED only when the coefficients loaded and matched
    # this model's cell and space group, so one leaf answers both keys.
    maps_used = brief.get("maps_used")
    used = _value(maps_used)
    _put(out, "maps.available", used is not _ABSENT)
    _put(out, "maps.matches_model", used is not _ABSENT)
    if used is not _ABSENT:
        _put(out, "maps.path", used)
        note = (maps_used or {}).get("note") or ""
        # The brief says so when it had to compute the coefficients itself.
        # That is the one case where they are known to be current.
        _put(out, "maps.recalculated_from_current_model",
             "computed from these" in note)

    flags = brief.get("validation_flags") or {}
    for key, cls in (("flags.angle_outliers", "angle"),
                     ("flags.bond_outliers", "bond"),
                     ("flags.plane_outliers", "plane"),
                     ("flags.rsrz_outliers", "rsrz"),
                     ("flags.rotamer_outliers", "rotamer"),
                     ("flags.ramachandran_outliers", "ramachandran")):
        _put(out, key, _value(flags.get(cls)))
    # The clash key is a pair count, not a residue count. The brief's `value`
    # for this class counts residues carrying a close contact and `n_pairs`
    # counts the contacts, so `n_pairs` is the one taken.
    clash = flags.get("clash") or {}
    if clash.get("status") == "MEASURED":
        _put(out, "flags.clashing_pairs", clash.get("n_pairs"))

    gf = ((brief.get("global_fit") or {}).get("recalculated") or {})
    _put(out, "refinement.r_free", _value(gf.get("r_free")))

    # `STATE_KEYS` declares `density.unmodelled_positive_density.n_lobes`,
    # `global_fit.resolution` and `maps.coefficients`, and they are emitted
    # here so that a predicate over them can be evaluated.
    # `refine.place_waters` reads all three. A quantity the brief reports
    # NOT MEASURED is still dropped, as above.
    hdr = ((brief.get("global_fit") or {}).get("header") or {})
    _put(out, "global_fit.resolution", _value(hdr.get("resolution_A")))
    upd = (((brief.get("density") or {})
            .get("unmodelled_positive_density")) or {})
    _put(out, "density.unmodelled_positive_density.n_lobes",
         _value(upd.get("n_lobes")))
    # `maps.coefficients` means both maps, a stronger statement than
    # `maps.available`. `maps.available` is set from the coefficients
    # loading and matching; this key also requires that the difference map
    # is usable, and the brief records when it was refused. A refused
    # difference map leaves the key absent rather than False: the quantity
    # was not established, so an operation needing both answers UNDECIDED
    # and is not rejected.
    if used is not _ABSENT and not (maps_used or {}).get(
            "difference_map_refused"):
        _put(out, "maps.coefficients", True)

    # The same three keys are set a second time below, from the same
    # fields of the brief, so the values are unchanged.
    hdr = ((brief.get("global_fit") or {}).get("header") or {})
    _put(out, "global_fit.resolution", _value(hdr.get("resolution_A")))
    upd = (((brief.get("density") or {})
            .get("unmodelled_positive_density")) or {})
    _put(out, "density.unmodelled_positive_density.n_lobes",
         _value(upd.get("n_lobes")))
    # As above, a refused difference map leaves `maps.coefficients` absent.
    if used is not _ABSENT and not (maps_used or {}).get(
            "difference_map_refused"):
        _put(out, "maps.coefficients", True)

    waters = ((brief.get("what_is_modelled") or {}).get("waters"))
    _put(out, "flags.water_flags", _value(waters))
    return out


def target_from_state_brief(brief: dict, chain: str, seqid: int) -> dict:
    """The per-residue state for one candidate, from the same brief.

    Anything the brief did not measure for this residue is left out, so the
    per-residue preconditions answer UNDECIDED rather than inventing a value.
    `in_disordered_segment` is the exception that can be measured as false:
    the segment scan runs over the whole model, so a residue in no segment is
    a measured negative.
    """
    out: dict = {}
    _put(out, "residue.chain", chain)
    _put(out, "residue.seqid", seqid)

    dr = (brief or {}).get("disordered_regions") or {}
    dnf = dr.get("do_not_fit")
    if isinstance(dnf, dict) and dnf.get("status") == "MEASURED":
        inside = False
        for seg in dnf.get("value") or []:
            try:
                ch, span = str(seg).split("/", 1)
                lo, hi = (int(x) for x in span.split("-", 1))
            except ValueError:
                continue
            if ch == chain and lo <= int(seqid) <= hi:
                inside = True
        _put(out, "residue.in_disordered_segment", inside)

    prf = ((brief or {}).get("density") or {}).get("per_residue_fit") or {}
    worst = prf.get("worst_residues")
    if isinstance(worst, dict) and worst.get("status") == "MEASURED":
        for row in worst.get("value") or []:
            if row.get("where") == f"{chain}/{seqid}":
                _put(out, "residue.comp", row.get("resname"))
                _put(out, "residue.mainchain_weakest_sigma",
                     row.get("mainchain_min_sigma"))
                _put(out, "residue.sidechain_weakest_sigma",
                     row.get("sidechain_min_sigma"))
    return out


# ==========================================================================
# Coverage
# ==========================================================================

def catalogued_functions() -> set:
    return {f"{op.module}.{op.function}" for op in OPERATIONS}


#: Writers that write only a derived scratch copy, declared one by one with
#: the reason. The source walk counts every caller of such a writer as a
#: writer too, and a public caller outside every catalogued operation fits
#: none of the three other ways a writer is accounted for (catalogued, an
#: internal step of a catalogued operation, or private and unreachable), so
#: without the declaration it is reported as missing from the catalogue.
#:
#: The detector exists so that every write an orchestrator could choose is
#: visible to it. A function that writes a reduced copy of a model so that
#: an external measuring tool can read it is not such a write: the
#: depositor's model is untouched, no verdict rests on the copy beyond the
#: measurement, and offered as an operation it would be a no-op.
#:
#: Each entry is reported by `coverage()` under `scratch_only`, with its
#: reason.
SCRATCH_ONLY = {
    "geometry.rotamer.single_block_copy":
        "writes a single-block copy of the model to a scratch path "
        "because MolProbity reads no model from a multi-block mmCIF and "
        "reports '0 model(s) found' rather than failing. The copy is "
        "read by the measuring tool and the depositor's model is not "
        "touched.",
    "ligand.restraints.set_dictionary_group":
        "rewrites the `_chem_comp.group` of a restraint dictionary AceDRG "
        "has just generated into the run's own directory, so that a "
        "modified amino acid is joined to its chain by the peptide link. "
        "It writes a dictionary, not coordinates, and no input is "
        "touched.",
}


#: Coordinate writers the decision loop runs itself, between operations.
#: They are not operations a chooser can select, so they have no catalogue
#: row. Each is named here with what it writes and where the loop calls it,
#: and `coverage` reports them under `loop_steps`.
LOOP_STEPS = {
    "refine.carry.merge_values":
        "writes the model a refinement hands to the next operation: the "
        "refined coordinates, occupancies and B factors in the rows of the "
        "model the refinement started from, as one data block. Called by "
        "`orchestrate.driver.one_block_model` after an operation returns a "
        "model of more than one data block, or a single-block model without "
        "the `_exptl.method` the model it was refined from states.",
}


#: Coordinate writers the end-to-end chain runs itself, before the decision
#: loop. They are not operations a chooser can select, so they have no
#: catalogue row. Each is named here with what it writes and where the
#: chain calls it, and `coverage` reports them under `chain_steps`.
CHAIN_STEPS = {
    "ligand.identify.identify_and_recode":
        "writes a copy of the input model in which a component whose "
        "coordinates are one current dictionary stereoisomer exactly "
        "carries that code and its atom names, through `ligand.edit.apply`; "
        "nothing is moved. Called by `endtoend.chain`, through "
        "`_identify_before_the_baseline`, before the first validation "
        "report is requested.",
}


def coverage() -> dict:
    """What this catalogue covers, and what it does not.

    The source walk covers what it can parse, not the whole repository, so
    the result lists what the detector finds and what it cannot find
    alongside the writers it accounted for.
    """
    writers = coordinate_writers()
    catalogued = catalogued_functions()
    graph = call_graph()

    reachable = set()
    frontier = list(catalogued)
    while frontier:
        f = frontier.pop()
        for callee in graph.get(f, ()):
            if callee not in reachable:
                reachable.add(callee)
                frontier.append(callee)

    # A function that only reaches a scratch writer is not a writer. The
    # walk propagates "writes" transitively, so a caller whose only route to
    # a write is through a declared scratch writer inherits the declaration;
    # otherwise the callers of a measurement path that writes a scratch copy
    # would be reported as uncatalogued writers.
    #
    # The set is computed as a greatest fixpoint. `via` is the complete set
    # of routes, so a caller may be met before the callee that carries its
    # only route, a recursive helper carries itself, and a mutually recursive
    # pair carry each other. Every transitive writer starts in the set and is
    # removed only when one of its routes reaches something that is neither
    # declared scratch nor still in the set. The answer is then the same
    # whatever order the walk takes, and a cycle is settled.
    scratch_reached = {name: list(how.get("via") or ())
                       for name, how in writers.items()
                       if name not in SCRATCH_ONLY and (how.get("via") or ())}
    changed = True
    while changed:
        changed = False
        for name in list(scratch_reached):
            if not all(v in SCRATCH_ONLY or v in scratch_reached
                       for v in scratch_reached[name]):
                del scratch_reached[name]
                changed = True

    missing, accounted, scratch = {}, {}, {}
    for name, how in sorted(writers.items()):
        if name in SCRATCH_ONLY:
            scratch[name] = SCRATCH_ONLY[name]
            accounted[name] = "declared as writing only a scratch copy"
            continue
        if name in scratch_reached:
            scratch[name] = ("reaches a declared scratch writer and "
                             "nothing else that writes: "
                             + ", ".join(scratch_reached[name]))
            accounted[name] = ("reaches only a declared scratch writer")
            continue
        if name in LOOP_STEPS:
            accounted[name] = "a step of the decision loop, declared"
            continue
        if name in CHAIN_STEPS:
            accounted[name] = "a step of the end-to-end chain, declared"
            continue
        if name in catalogued:
            accounted[name] = "catalogued as an operation"
        elif name in reachable:
            accounted[name] = ("an internal step of a catalogued operation, "
                               "reached through the call graph")
        elif name.rsplit(".", 1)[-1].startswith("_"):
            accounted[name] = ("private, and not reachable from any "
                               "catalogued operation")
        else:
            missing[name] = how

    external = external_processes()
    unclassified = [e for e in external if not e["classified"]]

    return {
        "packages_walked": list(PACKAGES),
        "coordinate_writing_functions": len(writers),
        "accounted_for": accounted,
        "scratch_only": scratch,
        "loop_steps": dict(LOOP_STEPS),
        "chain_steps": dict(CHAIN_STEPS),
        "missing_from_catalogue": missing,
        "external_processes_found": len(external),
        "external_processes_unclassified": unclassified,
        "what_the_detector_finds": [
            "in-process writes: gemmi Structure.write_pdb / "
            "write_minimal_pdb, gemmi cif Document.write_file, and "
            "Path.write_text of a document rendered with as_string()",
            "external writes: a binary launched through depverdict.ccp4.run "
            "and named in BINARY_WRITES_COORDINATES as writing coordinates",
            "transitive: any function calling one of the above, resolved "
            "through imports within the walked packages",
        ],
        "what_the_detector_cannot_find": [
            "a coordinate write outside " + ", ".join(PACKAGES),
            "a write through a helper this detector does not recognise, for "
            "example a new wrapper whose name is not one of the methods above",
            "a binary launched other than through depverdict.ccp4.run",
            "a call resolved only at run time, for example through getattr "
            "or a dispatch table keyed on a string",
        ],
        "dispatch_tables_not_followed": _dispatch_note(),
    }


def _dispatch_note() -> dict:
    """`fix._DISPATCH` maps operation names to functions at run time, which no
    static call-graph walk follows. The sub-operations it dispatches to are
    catalogued individually, and any that is not is listed under
    `not_catalogued`."""
    try:
        from ..geometry import fix
        names = sorted(getattr(fix, "_DISPATCH", {}))
    except Exception:                                   # noqa: BLE001
        names = []
    listed = {op.sub_operation for op in OPERATIONS if op.sub_operation}
    return {
        "table": "depverdict.geometry.fix._DISPATCH",
        "dispatches": names,
        "catalogued_individually": sorted(listed),
        "not_catalogued": sorted(set(names) - listed),
    }


# ==========================================================================
# Command line
# ==========================================================================

def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="depverdict.orchestrate.catalogue",
        description="The operation catalogue, and the generator for its "
                    "measured costs.")
    ap.add_argument("--measure", action="store_true",
                    help="time the operations on a structure")
    ap.add_argument("--model"), ap.add_argument("--maps")
    ap.add_argument("--sf"), ap.add_argument("--out")
    ap.add_argument("--report", default="")
    ap.add_argument("--max-seqid", type=int, default=None)
    ap.add_argument("--no-refmac", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--coverage", action="store_true")
    a = ap.parse_args(argv)

    if a.coverage:
        print(json.dumps(coverage(), indent=1))
        return 0
    if a.measure:
        if not (a.model and a.maps and a.sf and a.out):
            ap.error("--measure needs --model --maps --sf --out")
        rec = measure_costs(a.model, a.maps, a.sf, a.out, report=a.report,
                            max_seqid=a.max_seqid,
                            include_refmac=not a.no_refmac)
        text = json.dumps(rec, indent=1)
        if a.json:
            pathlib.Path(a.json).write_text(text + "\n")
        print(text)
        return 0
    print(json.dumps(catalogue(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
