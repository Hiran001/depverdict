# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A modelled component identified from the name a depositor gives it.

A depositor often knows a ligand by its name and not by its Chemical
Component Dictionary code. The name narrows the dictionary to the
components it names, and the modelled atoms decide among them. Nothing
here reads a network: the candidates are the RELEASED components the local
dictionary copy names so (`ccd.CCD.codes_for_name`), and every record
names that copy and its date.

A candidate is kept when the modelled heavy-atom skeleton occurs in it
(`graph.compare_by_graph`). The atoms a kept candidate defines and the
model lacks are of three kinds: leaving atoms bonded to an atom the model
links covalently in `_struct_conn`, leaving atoms with no such link, and
every other atom. A link counts only where its two atoms are within the
package's declared-link bar (`orchestrate.state.declared_links`: the
covalent radii sum plus `DECLARED_LINK_SLACK_A`); a link record naming
atoms further apart is reported and is not read as a bond. The form
follows from the absent atoms:

  complete                    none is absent, and the skeleton is the
                              same;
  complete_but_for_the_link   only leaving atoms at a link are absent,
                              which is how a linked component is written;
  partial                     any other atom is absent.

Candidates rank by form, then by whether their nitrogen bond counts agree
with the measured ring state (`identify.modelled_ring_is_open`), then by
the number of absent atoms that are not leaving atoms, then by the number
of absent leaving atoms with no link, then by the number at a link. Fewer
rank higher, so the evidence of a link still separates two candidates
when an atom elsewhere is not modelled. There are four outcomes, each
returned with its evidence:

  one_fits        one candidate holds the best rank, and no other is
                  separated from it only by absent leaving atoms the model
                  declares no link to explain. Where its form is complete
                  or complete_but_for_the_link it is the recode target:
                  the atoms are renamed onto it by the graph correspondence
                  and the code is set, through `ligand.edit.apply`, which
                  keeps `_chem_comp` and the link records consistent and
                  refuses an edit after which a link names atoms at a
                  different distance. A partial best is not written:
                  whether its absent atoms are disordered or the compound
                  is a different one is put to the depositor, naming them.
                  The hand at every declared centre is reported against
                  it, a centre that cannot be judged included, with the
                  reason;
  several_fit     more than one holds the best rank, for example two
                  epimers, or the best is separated from another only by
                  absent leaving atoms with no link. Nothing is written.
                  Each candidate's agreement with the model at every
                  centre is listed, and the reading states what that
                  agreement does and does not separate;
  none_fits       no candidate contains the modelled skeleton. Nothing is
                  written, and the nearest candidates by skeleton are
                  listed;
  name_not_found  the copy names no released component so. The record
                  states the copy and its date, because a component
                  released after that date is absent from it whatever it
                  is called.

`not_compared` is returned where the instance could not be read: no
residue at that chain and number, alternate conformations, or no local
dictionary.

A hand that differs from the component is reported and not corrected
here, naming the centres, and it becomes a question for the depositor. In
the end-to-end chain such a component is recoded under `HAND_OWED_RULE`
where the hand at declared centres is all that differs, and the decision
loop's `ligand.rebuild_hand` rebuilds those centres toward the component. Where
every declared centre agrees and the InChIKey of the coordinates on the
component's own graph is not the one the dictionary states, the model is
a different stereoisomer at an element that is not a declared centre (a
double bond, for example), and that is put to the depositor as well. The
coordinates say what was modelled; whether the model or the name is wrong
is the depositor's to say.

The copy is a dictionary at a date. Every record carries its currency
(`copy_currency`): its component count against every other copy on this
machine and its age by content against `ccd._CCD_STALE_DAYS`. A recode
rests on the absence of a better candidate from the copy, so it is not
written from a copy that a fuller copy installed on this machine
outnumbers, or where the other copies could not be compared (`blocks`).
A copy older than the bar, or of unestablished age, is recorded as a
warning and does not stop the recode; the record says which, and how to
refresh it.

A name that matches more than `NAME_CANDIDATE_CAP` released components is
refused as too broad, before any candidate is compared, with every
component it names listed, those it matches as a whole name first.

A declaration in `_chem_comp` stands for every instance of a code. A
recode that would leave another instance under the old code, so that the
new code is declared in no `_chem_comp` row, is not written: the editor
does not write declarations, and the depositor is asked whether the other
instances are the same compound.

Scope. The comparison is over heavy atoms, elements and connectivity
inferred from distances, with configuration read at the centres the
dictionary declares. Bond order, protonation and tautomer are not observed
by the experiment and are not compared. A name is not evidence about the
coordinates, and a recode states which dictionary component the modelled
atoms already are: it moves nothing and fits nothing.
"""
from __future__ import annotations

import collections
import pathlib
import re

ONE_FITS = "one_fits"
SEVERAL_FIT = "several_fit"
NONE_FITS = "none_fits"
NAME_NOT_FOUND = "name_not_found"
NAME_TOO_BROAD = "name_too_broad"
NOT_COMPARED = "not_compared"

#: A name matching more released components than this is refused as too
#: broad, before any is compared with the model.
NAME_CANDIDATE_CAP = 25

#: The forms a candidate containing the modelled skeleton can take, best
#: first, and what each says about the coordinates.
FORMS = {
    "complete": "is the modelled heavy-atom skeleton with every one of its "
                "own heavy atoms modelled",
    "complete_but_for_the_link": "is the modelled skeleton with only "
                                 "leaving atoms absent, each bonded to an "
                                 "atom the model links covalently",
    "partial": "contains the modelled skeleton and has heavy atoms of its "
               "own that the model does not carry",
}
_RANK = {f: i for i, f in enumerate(FORMS)}

#: How many candidates a `none_fits` record lists as nearest. The number
#: compared is stated beside the list, so the list is not read as the
#: whole set.
NEAREST_LISTED = 5

#: What a recode before the baseline rests on, for the end-to-end chain.
EXACT_RULE = (
    "a name is applied before the baseline only where it resolves to "
    "exactly one released component, every heavy atom of that component "
    "is modelled, no declared centre is inverted or planar in the model, "
    "and the InChIKey computed from the coordinates on the component's "
    "own graph is the key the dictionary states for it")

#: The second rule of the end-to-end chain, beside `EXACT_RULE`, where
#: the engine corrects a hand (`ligand.hand.rebuild_hand`): the recode is
#: written where the only thing keeping the model from being the named
#: component exactly is the hand at declared centres. The centres are
#: recorded as owed to the loop, which rebuilds them toward the component.
HAND_OWED_RULE = (
    "a name is also applied before the baseline where it resolves to "
    "exactly one released component, every heavy atom of that component "
    "is modelled, and the model differs from it only by an inverted hand "
    "at declared centres, none planar and none unjudged: the code and the "
    "names are written, and the inverted centres are owed to the loop's "
    "hand correction")

#: How a name is compared with the dictionary's fields
#: (`ccd.CCD.codes_for_name`), stated in the record of a name the copy
#: does not hold so that an absence is read against the rule.
MATCH_RULE = (
    "a name matches a field of _chem_comp.name, _chem_comp.pdbx_synonyms "
    "or _pdbx_chem_comp_synonyms.name when, with whitespace runs collapsed "
    "and the letters A to Z compared without case, it equals the field or "
    "one of its ';'-separated synonyms, or occurs in it bounded by the "
    "field's ends or by a character that is not a letter or a digit. Every "
    "other character, punctuation and non-ASCII letters among them, is "
    "compared exactly")

#: Letters spelled out when a name the copy does not hold is tried again
#: for a suggestion. The dictionary writes its names in ASCII.
_SPELLED = {"\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma",
            "\u03b4": "delta", "\u03b5": "epsilon", "\u03ba": "kappa",
            "\u03bb": "lambda", "\u03bc": "mu", "\u03c9": "omega"}

_WHERE = re.compile(r"^\s*([A-Za-z0-9]+)/(-?\d+)\s*$")

#: The server's form given as one command-line item: a comma followed by
#: a further `CHAIN/SEQID=`.
_SECOND_ITEM = re.compile(r",\s*[A-Za-z0-9]+/-?\d+\s*=")


def where_key(value) -> str:
    """`CHAIN/SEQID` as the model numbers it, from a user's spelling.

    "A/0301" and " A/301 " both give "A/301", so two statements about one
    component are recognised as such. Raises ValueError for a value that
    is not CHAIN/SEQID.
    """
    m = _WHERE.match(str(value))
    if not m:
        raise ValueError(f"{value!r} is not CHAIN/SEQID")
    return f"{m.group(1)}/{int(m.group(2))}"


def assignments(value) -> dict:
    """`{"CHAIN/SEQID": NAME}` from the command line's or the server's form.

    The command line passes a list with one `CHAIN/SEQID=NAME` per flag.
    The server passes one string, in which a comma begins a new assignment
    only where it is followed by `CHAIN/SEQID=`: a chemical name carries
    commas of its own, as in "(2R,4S)-2-...", so the string is not split
    on every comma. Whitespace runs inside a name are collapsed.

    Raises ValueError, naming the item, for a malformed item and for a
    component named twice.
    """
    if value is None:
        return {}
    if isinstance(value, str):
        items = re.split(r",(?=\s*[A-Za-z0-9]+/-?\d+\s*=)", value)
    else:
        items = list(value)
        for item in items:
            if _SECOND_ITEM.search(str(item)):
                raise ValueError(
                    f"{item!r} names more than one component; give one "
                    f"CHAIN/SEQID=NAME per item")
    out: dict = {}
    for item in items:
        if not str(item).strip():
            continue
        where, sep, name = str(item).partition("=")
        m = _WHERE.match(where)
        if not sep or not m or not name.strip():
            raise ValueError(
                f"a ligand name is given as CHAIN/SEQID=NAME, for example "
                f"A/301=caffeine; given {item!r}")
        key = f"{m.group(1)}/{int(m.group(2))}"
        if key in out:
            raise ValueError(f"{key} is named twice ({out[key]!r} and "
                             f"{name.strip()!r}); give one name")
        out[key] = " ".join(name.split())
    return out


# --------------------------------------------------------------------------
# reading the instance
# --------------------------------------------------------------------------

def _links(st, chain: str, seqid: int) -> list:
    """The covalent `_struct_conn` links naming this residue, measured.

    `bonded` applies the package's declared-link bar
    (`orchestrate.state.declared_links`): the two atoms are within the sum
    of their covalent radii plus `DECLARED_LINK_SLACK_A`, at the nearest
    image the record allows. A record naming an absent atom is not bonded.
    """
    import gemmi
    from ..orchestrate import state as _state
    out = []
    for con in st.connections:
        if con.type != gemmi.ConnectionType.Covale:
            continue
        for here, there in ((con.partner1, con.partner2),
                            (con.partner2, con.partner1)):
            if here.chain_name != chain or here.res_id.seqid.num != seqid:
                continue
            a = st[0].find_cra(here).atom
            b = st[0].find_cra(there).atom
            sym = con.asu == gemmi.Asu.Different
            near = bar = None
            if a is not None and b is not None:
                try:
                    near = st.cell.find_nearest_image(
                        a.pos, b.pos, con.asu).dist()
                except Exception:                             # noqa: BLE001
                    near = a.pos.dist(b.pos)
                bar = (a.element.covalent_r + b.element.covalent_r
                       + _state.DECLARED_LINK_SLACK_A)
            out.append({
                "id": con.name, "atom": here.atom_name,
                "partner": (f"{there.chain_name}/{there.res_id.seqid.num} "
                            f"{there.res_id.name} {there.atom_name}"),
                "by_symmetry": sym,
                "distance": (round(a.pos.dist(b.pos), 3)
                             if a is not None and b is not None and not sym
                             else None),
                "bond_distance": None if near is None else round(near, 3),
                "bond_bar": None if bar is None else round(bar, 3),
                "bonded": near is not None and near <= bar})
    return out


def _ring(model, chain, seqid, code, model_g) -> dict:
    """The measured ring state, and whether it reads this instance.

    `identify.modelled_ring_is_open` counts bonds at atoms whose NAMES
    begin with N. The reading is used only where those are exactly the
    instance's nitrogen atoms by element, since a name is free text and
    the instance being identified may carry names that are not its own.
    """
    from . import identify as _ident
    nitrogens = sorted(n for n, e in zip(model_g.names, model_g.elements)
                       if e == "N")
    if not nitrogens:
        return {"applicable": False,
                "why": "the instance has no nitrogen, so the ring test "
                       "has nothing to read"}
    got = _ident.modelled_ring_is_open(model, chain, seqid, code)
    if not got.get("measured"):
        return {"applicable": False, "why": got.get("why")}
    counted = sorted(got.get("bonds_at_nitrogen") or {})
    if counted != nitrogens:
        return {"applicable": False, "measurement": got,
                "why": (f"the ring test reads atoms whose names begin with "
                        f"N ({', '.join(counted) or 'none'}), and the "
                        f"instance's nitrogen atoms are "
                        f"{', '.join(nitrogens)}, so its reading is not "
                        f"about this instance's nitrogens")}
    return {"applicable": True, "closed": bool(got["closed"]),
            "nitrogens": nitrogens, "measurement": got}


def _environments(g, rounds: int = 2) -> collections.Counter:
    """Each atom's element and its bonded neighbourhood, `rounds` bonds out."""
    adj = g.adjacency()
    lab = list(g.elements)
    for _ in range(rounds):
        lab = [lab[i] + "(" + ",".join(sorted(lab[j] for j in adj[i])) + ")"
               for i in range(g.n)]
    return collections.Counter(lab)


def _hand(model_g, mapping: dict, comp) -> dict:
    """The model's hand at every centre `comp` declares, on `comp`'s names.

    `mapping` takes the model's atom names onto the component's. The
    verdict per centre is `graph.chirality_rows`, the instrument the
    package's stereochemistry readings use.
    """
    from . import graph as gr
    names = [mapping[n] for n in model_g.names]
    g = gr.graph_from_positions(names, list(model_g.elements),
                                list(model_g.coords), source="model")
    rows, coverage = gr.chirality_rows(g, comp, comp.ideal_coords())

    def at(v):
        return sorted(r["atom"] for r in rows if r["verdict"] == v)
    not_judged = {r["atom"]: r["verdict"] for r in rows
                  if r["verdict"] not in (gr.AGREES, gr.INVERTED,
                                          gr.PLANAR_IN_MODEL)}
    # A declared centre the instrument returns no row for is named with
    # its reason, so that "every centre" in a report is every centre the
    # dictionary declares and not every centre that could be measured.
    reasons, general = {}, []
    for key in (coverage.get("unmeasured") or {}):
        nm, sep, why = key.partition(": ")
        if sep:
            reasons.setdefault(nm, why)
        else:
            general.append(key)
    judged = {r["atom"] for r in rows}
    for nm in sorted(a.name for a in comp.atoms if a.stereo in ("R", "S")):
        if nm in judged:
            continue
        if nm not in names:
            not_judged[nm] = "NOT MODELLED"
        else:
            not_judged[nm] = "UNMEASURED: " + (
                reasons.get(nm) or "; ".join(general)
                or "the chirality instrument returned no reading for it")
    return {
        "compared_with": comp.code,
        "agree_at": at(gr.AGREES),
        "differ_at": at(gr.INVERTED),
        "planar_at": at(gr.PLANAR_IN_MODEL),
        "not_judged": not_judged,
        "centres": [{"atom": r["atom"], "verdict": r["verdict"],
                     "dictionary_declares": r["ccd_stereo"],
                     "chiral_volume_model_A3": r["chiral_volume_model_A3"],
                     "chiral_volume_dictionary_A3": r["chiral_volume_ccd_A3"],
                     "why": r["why"]} for r in rows],
        "coverage": coverage,
        "basis": ("signed chiral volume over three named neighbours at each "
                  "centre the dictionary declares R or S, model against the "
                  "dictionary's own conformer (ligand.graph.chirality_rows)")}


def _evaluate(model_g, comp, links: list, ring: dict) -> dict:
    """One candidate against the modelled instance."""
    from . import graph as gr
    row = {"code": comp.code, "name": " ".join(comp.name.split()),
           "formula": comp.formula,
           "heavy_atoms": comp.n_heavy,
           "element_counts": comp.element_counts()}
    ref = gr.graph_from_component(comp)
    have = ref.element_counts()
    short = {e: n - have.get(e, 0)
             for e, n in model_g.element_counts().items()
             if have.get(e, 0) < n}
    if short:
        row.update(contains=False, why=(
            "its composition cannot hold the modelled atoms: it has "
            + ", ".join(f"{k} fewer {e}" for e, k in sorted(short.items()))))
        return row
    cmp = gr.compare_by_graph(model_g, ref)
    if not cmp["skeleton_matches"]:
        row.update(contains=False, why=(
            "the modelled heavy-atom skeleton does not occur in it as an "
            "induced subgraph"))
        return row
    maps = gr.match(model_g, ref, limit=gr.MATCH_LIMIT)
    leaving = {a.name for a in comp.atoms if a.leaving}
    radj = ref.adjacency()
    linked = {lk["atom"] for lk in links if lk.get("bonded")}

    def absent_of(m: dict) -> dict:
        hit = set(m.values())
        at_link = {m[i] for i, nm in enumerate(model_g.names) if nm in linked}
        kinds = {"leaving_at_a_link": [], "leaving_with_no_link": [],
                 "other": []}
        for j in range(ref.n):
            if j in hit:
                continue
            if ref.names[j] not in leaving:
                kinds["other"].append(ref.names[j])
            elif radj[j] & at_link:
                kinds["leaving_at_a_link"].append(ref.names[j])
            else:
                kinds["leaving_with_no_link"].append(ref.names[j])
        return {k: sorted(v) for k, v in kinds.items()}

    def form_from(ab: dict, unlinked: bool = True) -> str:
        if ab["other"] or (unlinked and ab["leaving_with_no_link"]):
            return "partial"
        return ("complete_but_for_the_link" if ab["leaving_at_a_link"]
                else "complete")

    def key(ab: dict, unlinked: bool = True) -> tuple:
        return (_RANK[form_from(ab, unlinked)], len(ab["other"]),
                len(ab["leaving_with_no_link"]) if unlinked else 0,
                len(ab["leaving_at_a_link"]))

    scored = [(key(absent_of(m)), m) for m in maps]
    best = min(k for k, _m in scored)
    kept = [m for k, m in scored if k == best]
    amb = gr.ambiguity_of(kept, ref)

    def agreement(m):
        return sum(1 for i, j in m.items()
                   if model_g.names[i] == ref.names[j])
    chosen = max(kept, key=agreement)
    absent = absent_of(chosen)
    form = form_from(absent)
    mapping = {model_g.names[i]: ref.names[j] for i, j in chosen.items()}
    determined = (bool(amb["symmetry_only"]) and not amb["orbits_truncated"]
                  and len(maps) < gr.MATCH_LIMIT)
    row.update({
        "contains": True,
        "form": form,
        "form_means": FORMS[form],
        "not_modelled": sorted(ref.names[j] for j in range(ref.n)
                               if j not in set(chosen.values())),
        "absent": absent,
        "mapping": mapping,
        "atoms_to_rename": sum(1 for k, v in mapping.items() if k != v),
        "correspondence_determined": determined,
        "correspondence": (
            "every mapping of the modelled skeleton onto this component "
            "in this form differs from the others only among atoms its "
            "own connectivity cannot tell apart"
            if determined else
            "the mappings of the modelled skeleton onto this component "
            "differ in ways its symmetry does not explain, or the search "
            "reached its limit, so which atom is which is undetermined"),
        "n_mappings": len(maps),
    })
    if ring.get("applicable"):
        closed_here = any(len(radj[chosen[i]]) >= 3
                          for i, e in enumerate(model_g.elements) if e == "N")
        row["ring"] = {"closed_in_this_component": closed_here,
                       "agrees": closed_here == ring["closed"]}
    else:
        row["ring"] = {"agrees": None, "why": ring.get("why")}
    row["links_at"] = sorted({mapping[a] for a in linked if a in mapping})
    row["hand"] = _hand(model_g, mapping, comp)
    ring_bad = 0 if row["ring"]["agrees"] in (True, None) else 1
    k, k_lenient = key(absent), key(absent, unlinked=False)
    row["rank"] = [k[0], ring_bad, k[1], k[2], k[3]]
    # The rank this candidate would hold if an absent leaving atom with no
    # link were not counted: where it then ties the best, only such atoms
    # separate the two, and the model does not say why they are absent.
    row["rank_without_unlinked_leaving"] = [k_lenient[0], ring_bad,
                                            k_lenient[1], k_lenient[2],
                                            k_lenient[3]]
    return row


#: What each place of a rank compares, for the sentence saying why a
#: candidate ranks below the best.
_RANK_PLACES = (
    "its form",
    "whether its nitrogen bond counts agree with the measured ring state",
    "how many of its atoms that are not leaving atoms are not modelled",
    "how many of its leaving atoms with no link are not modelled",
    "how many of its leaving atoms at a link are not modelled")


def _below_because(row: dict, best: tuple) -> str:
    """Why `row` ranks below `best`, from the first place they differ."""
    mine = tuple(row["rank"])
    i = next(i for i in range(len(best)) if mine[i] != best[i])
    if i == 0:
        return (f"its form is {row['form']}, against "
                f"{list(FORMS)[best[0]]} for the best")
    if i == 1:
        return ("its nitrogen bond counts disagree with the measured ring "
                "state, and the best's agree")
    return (f"{_RANK_PLACES[i]}: {mine[i]}, against {best[i]} for the "
            f"best")


def _exact(row: dict, model_g) -> tuple:
    """`(True/False/None, why)`: is the model exactly this stereoisomer?"""
    from . import stereo as _stereo
    hand = row["hand"]
    if row["form"] != "complete":
        return False, (f"{', '.join(row['not_modelled'])} of "
                       f"{row['code']} are not modelled, and a stereoisomer "
                       f"is matched only over every atom")
    if hand["differ_at"] or hand["planar_at"]:
        return False, (
            "the model's hand differs from "
            f"{row['code']} at {', '.join(hand['differ_at']) or 'no centre'}"
            f" and is planar at {', '.join(hand['planar_at']) or 'no centre'}")
    pos = {row["mapping"][n]: xyz
           for n, xyz in zip(model_g.names, model_g.coords)}
    try:
        km = _stereo.inchikey_from_positions(row["code"], pos)
    except ImportError as exc:
        return None, (f"the InChIKey needs RDKit, which is absent, so "
                      f"whether the model is exactly {row['code']} is not "
                      f"established: {exc}")
    kd = _stereo.ccd_inchikey(row["code"])
    if not km or not kd:
        return None, (f"no InChIKey could be compared (from the "
                      f"coordinates {km}, stated by the dictionary {kd})")
    if km != kd:
        return False, (f"the InChIKey of the coordinates on {row['code']}'s "
                       f"graph is {km} and the dictionary states {kd}")
    return True, (f"every centre agrees and the InChIKey of the "
                  f"coordinates on {row['code']}'s graph is the one the "
                  f"dictionary states, {kd}")


def copy_currency(c) -> dict:
    """Whether the dictionary copy in use can carry a decision by absence.

    The two measurements `ccd.available` makes for --doctor: the component
    count of every other copy on this machine (`ccd.ccd_candidates`), and
    the copy's age by its newest component revision against
    `ccd._CCD_STALE_DAYS`. An age read from anything but the content is
    unestablished, not young. `warnings` is empty where neither applies.
    `blocks` holds the warnings that stop a recode: a fuller copy
    installed and unused, or other copies that could not be compared. An
    age past the bar, or unestablished, is a warning and not a block.
    """
    import os
    from . import ccd as ccdmod
    n = len(c)
    here = os.path.realpath(str(c.path))
    fuller, why_not = [], None
    try:
        cands = ccdmod.ccd_candidates()
    except Exception as exc:                                  # noqa: BLE001
        cands, why_not = [], f"{type(exc).__name__}: {exc}"
    for x in cands:
        if (os.path.realpath(str(x["path"])) != here
                and (x.get("components") or 0) > n):
            fuller.append({"path": str(x["path"]),
                           "components": x["components"],
                           "newest_revision": x.get("newest_revision")})
    fuller.sort(key=lambda x: -x["components"])
    bd = c.build_date()
    days = (bd.get("days_old")
            if bd.get("source") == "newest_component_revision" else None)
    bar = ccdmod._CCD_STALE_DAYS
    warnings = []
    if fuller:
        warnings.append(
            f"another copy on this machine, {fuller[0]['path']}, defines "
            f"{fuller[0]['components']} components against {n} in the copy "
            f"in use; set $DEPVERDICT_CCD to it and re-run")
    if why_not:
        warnings.append(f"the other copies on this machine could not be "
                        f"compared: {why_not}")
    blocks = list(warnings)
    if days is None:
        warnings.append(
            f"the age of the copy in use is unestablished "
            f"({bd.get('text') or 'no revision date was read'}); refresh it "
            f"with {ccdmod.fetch_command(refresh=True)} and re-run")
    elif days > bar:
        warnings.append(
            f"the copy in use holds nothing revised after {bd.get('date')}, "
            f"{days} days ago, past this package's {bar}-day bar; refresh it "
            f"with {ccdmod.fetch_command(refresh=True)} and re-run")
    return {"components": n, "newest_revision": bd.get("date"),
            "days_old": days, "stale_after_days": bar,
            "fuller_copies": fuller, "warnings": warnings,
            "blocks": blocks}


def _variants(name: str) -> list:
    """Spellings of `name` tried when the copy does not hold it: Greek
    letters spelled out, then punctuation read as a space, then dropped."""
    from . import ccd as ccdmod
    spelled = "".join(_SPELLED.get(ch, ch) for ch in str(name))
    out, mine = [], ccdmod._name_key(name)
    for v in (spelled, re.sub(r"[^0-9A-Za-z]+", " ", spelled),
              re.sub(r"[^0-9A-Za-z ]+", "", spelled)):
        v = " ".join(v.split())
        if v and ccdmod._name_key(v) != mine and v not in out:
            out.append(v)
    return out


def _modelled_stereoisomer(model_g, rows: list) -> dict:
    """The dictionary codes whose stated InChIKey is the coordinates'.

    Read on the graph of the first candidate in `rows` whose every heavy
    atom is modelled, since a key over part of a molecule is not the
    molecule's key. Needs RDKit.
    """
    from . import stereo as _stereo
    full = [r for r in rows if r.get("form") == "complete"]
    if not full:
        return {"codes": None, "why": "no candidate here has every heavy "
                                      "atom modelled"}
    r = full[0]
    pos = {r["mapping"][n]: xyz for n, xyz in zip(model_g.names,
                                                   model_g.coords)}
    try:
        key = _stereo.inchikey_from_positions(r["code"], pos)
        if not key:
            return {"codes": None, "why": "no InChIKey could be computed"}
        codes = sorted(c for c, k in _stereo.inchikey_index().get(
            key[:14], []) if k == key)
    except ImportError as exc:
        return {"codes": None, "why": f"the InChIKey needs RDKit: {exc}"}
    except Exception as exc:                                  # noqa: BLE001
        return {"codes": None, "why": f"{type(exc).__name__}: {exc}"}
    return {"codes": codes, "inchikey": key, "read_on": r["code"]}


def _several_reading(tied: list, rivals: list, model_g) -> tuple:
    """`(reading, short, ask, stereoisomer)` for a several_fit, derived
    from the hand.

    A sentence states that nothing separates the candidates only where the
    measured hand agrees with every one of them at every centre it could
    judge.
    """
    codes = [r["code"] for r in tied]
    full = [r["code"] for r in tied
            if not r["hand"]["differ_at"] and not r["hand"]["planar_at"]]

    def off(r):
        h = r["hand"]
        bits = []
        if h["differ_at"]:
            bits.append(f"differs at {', '.join(h['differ_at'])}")
        if h["planar_at"]:
            bits.append(f"is planar at {', '.join(h['planar_at'])}")
        return f"{r['code']} ({'; '.join(bits)})"
    away = [off(r) for r in tied if r["code"] not in full]
    iso = None
    if len(full) == len(tied):
        hand = ("the modelled hand agrees with each of them at every centre "
                "it could judge, so nothing measured here separates them")
        short = "the modelled hand does not separate them"
    elif len(full) == 1:
        hand = (f"the modelled hand agrees at every centre it could judge "
                f"with {full[0]} only, and not with "
                + ", ".join(away))
        short = f"the modelled hand agrees with {full[0]} only"
    elif full:
        hand = (f"the modelled hand agrees at every centre it could judge "
                f"with {', '.join(full)}, which it does not separate, and "
                f"not with " + ", ".join(away))
        short = (f"the modelled hand agrees with {', '.join(full)} and "
                 f"does not separate them")
    else:
        iso = _modelled_stereoisomer(model_g, tied)
        hand = ("the modelled hand agrees with none of them: "
                + ", ".join(away) + ". None of them is the modelled "
                "stereoisomer")
        if iso.get("codes"):
            hand += (f"; the InChIKey of the coordinates is the one this "
                     f"copy states for {', '.join(iso['codes'])}")
        elif iso.get("codes") == []:
            hand += ("; no component in this copy carries the InChIKey of "
                     "the coordinates")
        else:
            hand += (f"; which component the coordinates are was not "
                     f"established: {iso.get('why')}")
        short = ("the modelled hand agrees with none of them"
                 + (f", and the coordinates are {', '.join(iso['codes'])} "
                    f"in this copy" if iso.get("codes") else ""))
    if rivals:
        best = tied[0]
        sep = (f"{best['code']} {FORMS[best['form']]}, and "
               + "; ".join(
                   f"{r['code']} is that skeleton with "
                   f"{', '.join(r['absent']['leaving_with_no_link'])} "
                   f"absent, leaving atom(s) bonded to an atom the model "
                   f"declares no covalent link at"
                   for r in rivals)
               + ", so whether they left in a reaction or are not modelled "
                 "is not measured here")
        ask = (f"is the compound {best['code']} as modelled, or "
               + " or ".join(
                   f"{r['code']} with "
                   f"{', '.join(r['absent']['leaving_with_no_link'])} not "
                   f"modelled" for r in rivals) + "?")
    else:
        sep = (f"each {FORMS[tied[0]['form']]}, and their form does not "
               f"separate them")
        ask = "which is the compound?"
    reading = (f"{len(tied)} candidates hold the modelled atoms: "
               f"{', '.join(codes)}. {sep[0].upper() + sep[1:]}. Over the "
               f"centres each declares, {hand}. Nothing was written.")
    return reading, short, ask, iso


# --------------------------------------------------------------------------
# one name, one instance
# --------------------------------------------------------------------------

def resolve(model, chain: str, seqid: int, name: str) -> dict:
    """Which component the name and the modelled atoms together say this is.

    Reads only. Returns the outcome, the evidence for it and, for
    `one_fits`, the operations that would recode the instance.
    """
    import gemmi
    from . import ccd as ccdmod
    from . import graph as gr
    from . import identify as _ident
    seqid = int(seqid)
    out = {"where": f"{chain}/{seqid}", "name": name,
           "outcome": NOT_COMPARED}
    try:
        c = ccdmod.shared()
    except ccdmod.CCDNotFound as exc:
        out["why"] = (f"no local Chemical Component Dictionary was found, "
                      f"so no component was searched for this name: {exc}")
        return out
    bd = c.build_date()
    out["dictionary"] = {"path": str(c.path), "components": len(c),
                         "newest_revision": bd.get("date"),
                         "date_source": bd.get("source"),
                         "date": bd, "currency": copy_currency(c)}
    copy = f"{c.path}, newest component revision {bd.get('date') or 'unread'}"
    st = gemmi.read_structure(str(model))
    found = [r for ch in st[0] if ch.name == chain for r in ch
             if r.seqid.num == seqid]
    if len(found) != 1:
        out["why"] = (f"the model has {len(found)} residue(s) at "
                      f"{chain}/{seqid}, and one is needed, so nothing was "
                      f"compared")
        return out
    res = found[0]
    out["code_in_the_model"] = res.name
    out["other_instances_of_the_code"] = sorted(
        f"{ch.name}/{r.seqid.num}" for ch in st[0] for r in ch
        if r.name == res.name and r is not res)
    if any(a.has_altloc() for a in res):
        out["why"] = ("the instance carries alternate conformations, whose "
                      "atoms would be read as one molecule, so nothing was "
                      "compared")
        return out
    model_g = gr.graph_from_residue(res)
    if not model_g.n:
        out["why"] = "the instance carries no heavy atom"
        return out
    hydrogens = sum(1 for a in res if a.element.name.upper() in ("H", "D"))
    links = _links(st, chain, seqid)
    ring = _ring(model, chain, seqid, res.name, model_g)
    out.update({"modelled": {"heavy_atoms": model_g.n,
                             "element_counts": model_g.element_counts(),
                             "hydrogens": hydrogens},
                "links": links, "ring": ring})
    try:
        named = c.codes_for_name(name)
    except ValueError as exc:
        out["why"] = str(exc)
        return out
    rel = _ident.CURRENT_RELEASE_STATUS
    released = [n for n in named if n["release_status"] == rel]
    def _replaced(code):
        comp = c.get(code)
        got = (getattr(comp, "replaced_by", "") or "").strip().upper()
        return got if got not in ("", "?", ".") else None
    out["named_but_not_released"] = [
        {"code": n["code"], "release_status": n["release_status"] or "unstated",
         "name": n["name"], "replaced_by": _replaced(n["code"])}
        for n in named if n["release_status"] != rel]
    out["candidates_named"] = len(released)
    if len(released) > NAME_CANDIDATE_CAP:
        whole = [n for n in released
                 if any(m.get("match") == "whole" for m in n["matched"])]
        listed = whole + [n for n in released if n not in whole]
        out.update({
            "outcome": NAME_TOO_BROAD,
            "listed": [{"code": n["code"], "name": n["name"],
                        "matched_as_a_whole_name": n in whole}
                       for n in listed],
            "why": (f"{name!r} names {len(released)} released components "
                    f"in this copy ({copy}), more than "
                    f"{NAME_CANDIDATE_CAP}, so none was compared with the "
                    f"model: give a more specific name or the dictionary "
                    f"code. Those it matches as a whole name come first: "
                    + (", ".join(n["code"] for n in whole[:10])
                       if whole else "none")),
            "for_the_depositor": (
                f"{out['where']} was named {name!r}, which names "
                f"{len(released)} released components: which one is it? "
                f"Give a more specific name or the dictionary code.")})
        return out
    if not released:
        out["outcome"] = NAME_NOT_FOUND
        held = out["named_but_not_released"]
        suggestions = []
        for v in _variants(name):
            try:
                k = sum(1 for h in c.codes_for_name(v)
                        if h["release_status"] == rel)
            except ValueError:
                continue
            if k:
                suggestions.append({"name": v, "released_components": k})
        out["suggestions"] = suggestions
        out["match_rule"] = MATCH_RULE
        out["reading"] = (
            f"{name!r} names no released component in this dictionary copy "
            f"({copy})."
            + (f" {len(held)} component(s) it names so are not released "
               f"and are not candidates: "
               + ", ".join(f"{h['code']} ({h['release_status']}"
                           + (f", replaced by {h['replaced_by']}"
                              if h["replaced_by"] else "") + ")"
                           for h in held) + "."
               if held else "")
            + f" The comparison: {MATCH_RULE}."
            + (" Spelled " + "; ".join(
                f"{s['name']!r}, it names {s['released_components']} "
                f"released component(s)" for s in suggestions)
               + ". These are suggestions for the depositor and were not "
                 "compared with the model."
               if suggestions else "")
            + f" A component released after "
              f"{bd.get('date') or 'the copy was built'} is absent from this "
              f"copy whatever it is called, so this is a statement about "
              f"the copy, not about the compound.")
        out["for_the_depositor"] = (
            f"{out['where']} was named {name!r}, which this dictionary copy "
            f"({copy}) does not hold as a released component: which CCD "
            f"code is the compound?"
            + (" Spelled " + " or ".join(repr(s["name"])
                                         for s in suggestions)
               + ", the name reaches released components."
               if suggestions else "")
            + (" Set aside here and replaced: "
               + ", ".join(f"{h['code']} by {h['replaced_by']}"
                           for h in held if h["replaced_by"]) + "."
               if any(h["replaced_by"] for h in held) else ""))
        return out

    rows = []
    for n in released:
        comp = c.get(n["code"])
        if comp is None:
            rows.append({"code": n["code"], "contains": False,
                         "why": "the copy's index names it and its entry "
                                "could not be read"})
            continue
        row = _evaluate(model_g, comp, links, ring)
        row["matched"] = n["matched"]
        rows.append(row)
    out["candidates"] = rows
    fit = [r for r in rows if r.get("contains")]
    if not fit:
        mine = _environments(model_g)
        near = []
        for r in rows:
            comp = c.get(r["code"])
            if comp is None:
                continue
            theirs = _environments(gr.graph_from_component(comp))
            mc, rc = model_g.element_counts(), comp.element_counts()
            near.append({
                "code": r["code"], "name": r.get("name"),
                "formula": r.get("formula"),
                "heavy_atoms": r.get("heavy_atoms"),
                "shared_atom_environments": sum((mine & theirs).values()),
                "of_modelled": model_g.n,
                "composition_difference": sum(
                    abs(mc.get(e, 0) - rc.get(e, 0)) for e in set(mc) | set(rc)),
                "why_not": r.get("why")})
        near.sort(key=lambda x: (-x["shared_atom_environments"],
                                 x["composition_difference"], x["code"]))
        out["outcome"] = NONE_FITS
        out["nearest"] = near[:NEAREST_LISTED]
        out["nearest_measure"] = (
            f"atoms whose element and bonded neighbourhood to two bonds "
            f"occur in the candidate, then the summed difference in heavy-"
            f"atom counts per element; {len(near)} candidate(s) measured, "
            f"{min(len(near), NEAREST_LISTED)} listed")
        out["reading"] = (
            f"the modelled atoms are not any component this dictionary copy "
            f"({copy}) names {name!r}: none of the {len(rows)} released "
            f"component(s) it names contains the modelled heavy-atom "
            f"skeleton."
            + (" Nearest by skeleton: "
               + "; ".join(f"{x['code']} shares {x['shared_atom_environments']}"
                           f" of {x['of_modelled']} atom environments"
                           for x in out["nearest"]) + "."
               if out["nearest"] else ""))
        out["for_the_depositor"] = (
            f"{out['where']} was named {name!r}, and no released component "
            f"this dictionary copy names so contains the modelled atoms: "
            f"is the name or the model to change?")
        return out

    best = min(tuple(r["rank"]) for r in fit)
    top = [r for r in fit if tuple(r["rank"]) == best]
    # A candidate that ranks below the best only because leaving atoms of
    # its own are absent, with no covalent link in the model to explain
    # their absence, is held with the best: the coordinates do not say
    # whether those atoms left in a reaction or are not modelled.
    rivals = ([r for r in fit if r is not top[0]
               and tuple(r["rank_without_unlinked_leaving"]) <= best]
              if len(top) == 1 else [])
    for r in fit:
        if r in rivals:
            r["held_with_the_best_because"] = (
                f"only {', '.join(r['absent']['leaving_with_no_link'])}, "
                f"leaving atom(s) with no covalent link in the model, "
                f"separate it from {top[0]['code']}")
        elif tuple(r["rank"]) != best:
            r["ranked_below_because"] = _below_because(r, best)
    out["fitting"] = [r["code"] for r in fit]
    if len(top) > 1 or rivals:
        tied = top + rivals
        out["outcome"] = SEVERAL_FIT
        out["tied"] = [{"code": r["code"], "name": r["name"],
                        "formula": r["formula"],
                        "heavy_atoms": r["heavy_atoms"], "form": r["form"],
                        "absent": r["absent"],
                        "hand": {k: r["hand"][k] for k in
                                 ("agree_at", "differ_at", "planar_at",
                                  "not_judged")}} for r in tied]
        reading, short, ask, iso = _several_reading(tied, rivals, model_g)
        if iso is not None:
            out["modelled_stereoisomer"] = iso
        out["reading"] = (
            f"Of the {len(rows)} released components this dictionary copy "
            f"({copy}) names {name!r}: " + reading)
        out["for_the_depositor"] = (
            f"{out['where']} was named {name!r}, and the modelled atoms are "
            f"the skeleton of {', '.join(r['code'] for r in tied)}; "
            f"{short}: {ask}")
        return out

    pick = top[0]
    out["outcome"] = ONE_FITS
    out["code"] = pick["code"]
    out["chosen"] = pick
    out["hand"] = pick["hand"]
    exact, why_exact = _exact(pick, model_g)
    pick["exact"], pick["exact_why"] = exact, why_exact
    others = [r for r in fit if r is not pick]
    ab = pick["absent"]
    out["reading"] = (
        f"{pick['code']} ({pick['name']}) is the only one of the "
        f"{len(rows)} released component(s) this dictionary copy "
        f"({copy}) names {name!r} that {FORMS[pick['form']]}"
        + (f" ({', '.join(ab['leaving_at_a_link'])} absent at the link)"
           if ab["leaving_at_a_link"] and pick["form"] != "partial" else "")
        + (f" (not modelled: "
           + ", ".join(x for x in (
               ", ".join(ab["other"]),
               ", ".join(f"{a}, a leaving atom with no link"
                         for a in ab["leaving_with_no_link"]),
               ", ".join(f"{a}, a leaving atom at the link"
                         for a in ab["leaving_at_a_link"])) if x) + ")"
           if pick["form"] == "partial" else "")
        + (f"; {len(others)} other(s) contain the modelled skeleton and "
           f"rank below it: {', '.join(r['code'] for r in others)}"
           if others else "")
        + ".")
    hand = pick["hand"]
    asks = []
    if hand["differ_at"] or hand["planar_at"]:
        asks.append(
            f"{out['where']} was named {name!r}, which is {pick['code']} "
            f"here, and the model's hand differs from {pick['code']} at "
            f"{', '.join(hand['differ_at']) or 'no centre'}"
            + (f" and is planar at {', '.join(hand['planar_at'])}"
               if hand["planar_at"] else "")
            + f": is the compound {pick['code']}, so that those centres "
              f"need rebuilding, or a different stereoisomer?")
    elif exact is False and pick["form"] == "complete":
        asks.append(
            f"{out['where']} was named {name!r}, which is {pick['code']} "
            f"here, and the model agrees with {pick['code']} at every "
            f"declared centre while {why_exact}: the coordinates are a "
            f"different stereoisomer at an element that is not a declared "
            f"centre, a double bond for example. Is the compound "
            f"{pick['code']}?")
    if pick["form"] == "partial":
        missing = ab["other"] + ab["leaving_with_no_link"]
        asks.append(
            f"{out['where']} was named {name!r}, and the modelled atoms are "
            f"{pick['code']} with {', '.join(missing)} not modelled: "
            f"{'is it' if len(missing) == 1 else 'are they'} disordered, so "
            f"that the component is {pick['code']}, or is the compound a "
            f"different one? Nothing was written; the "
            f"operations that would recode it are in this record "
            f"(recode.operations) for --fix-ligands once that is settled.")
    cur = out["dictionary"]["currency"]
    if cur["blocks"]:
        asks.append(
            f"{pick['code']} is the best of the candidates this dictionary "
            f"copy holds, and the copy cannot exclude a better one: "
            + "; ".join(cur["blocks"]) + ". Nothing was written.")
    if asks:
        out["for_the_depositor"] = " ".join(asks)
    renaming = {k: v for k, v in pick["mapping"].items() if k != v}
    ops = []
    if renaming:
        ops.append({"op": "rename_atoms", "chain": chain, "seqid": seqid,
                    "code": res.name, "mapping": renaming})
    if pick["code"] != res.name:
        ops.append({"op": "set_code", "chain": chain, "seqid": seqid,
                    "code": res.name, "to": pick["code"]})
    plan = {"from": res.name, "to": pick["code"], "operations": ops,
            "writable": True, "written": False}
    if not ops:
        plan.update(writable=False, why=(
            f"the instance already carries {pick['code']} and its "
            f"dictionary atom names, so there is nothing to recode"))
    elif pick["form"] == "partial":
        _gone = ab["other"] + ab["leaving_with_no_link"]
        plan.update(writable=False, why=(
            f"{', '.join(_gone)} of {pick['code']} "
            f"{'is' if len(_gone) == 1 else 'are'} not modelled, and "
            f"whether {'it is' if len(_gone) == 1 else 'they are'} "
            f"disordered or the compound is a different one is the "
            f"depositor's to say"))
    elif cur["blocks"]:
        plan.update(writable=False, why=(
            "the dictionary copy cannot exclude a better candidate: "
            + "; ".join(cur["blocks"])))
    elif not pick["correspondence_determined"]:
        plan.update(writable=False, why=pick["correspondence"])
    elif hydrogens:
        plan.update(writable=False, why=(
            f"the instance carries {hydrogens} hydrogen atom(s), whose names "
            f"a heavy-atom correspondence does not map; remove them or "
            f"rename them, and recode"))
    out["recode"] = plan
    return out


# --------------------------------------------------------------------------
# every named instance, and the write
# --------------------------------------------------------------------------

def _declared(path) -> set:
    """The codes `_chem_comp.id` declares in an mmCIF file."""
    import gemmi
    blk = gemmi.cif.read(str(path)).sole_block()
    return {gemmi.cif.as_string(v).strip().upper()
            for v in blk.find_values("_chem_comp.id")}


def _instance_after(path, where: str):
    import gemmi
    chain, _, seq = where.partition("/")
    st = gemmi.read_structure(str(path))
    found = [r for ch in st[0] if ch.name == chain for r in ch
             if r.seqid.num == int(seq)]
    return st, (found[0] if len(found) == 1 else None)


def _postconditions(before, after, row) -> tuple:
    """`(problems, hand)`: the written instance read back from `after`."""
    from . import ccd as ccdmod
    from . import edit as _edit
    from . import graph as gr
    plan, where = row["recode"], row["where"]
    mapping = row["chosen"]["mapping"]
    problems = []
    st0, r0 = _instance_after(before, where)
    st1, r1 = _instance_after(after, where)
    if r1 is None:
        return [f"{where} is not one residue in the written file"], None
    if r1.name != plan["to"]:
        problems.append(f"{where} carries {r1.name}, not {plan['to']}")
    if (plan["from"] in _declared(before)
            and plan["to"] not in _declared(after)):
        problems.append(f"{plan['to']} is declared in no _chem_comp row of "
                        f"the written file, where the input declared "
                        f"{plan['from']}")
    pos0 = {a.name: a.pos for a in r0 if a.element.name.upper() != "H"}
    pos1 = {a.name: a.pos for a in r1 if a.element.name.upper() != "H"}
    if sorted(pos1) != sorted(mapping.values()):
        problems.append(f"the written atom names {sorted(pos1)} are not the "
                        f"names the correspondence gives")
    moved = [m for m, t in mapping.items()
             if t in pos1 and pos0[m].dist(pos1[t]) > 1e-3]
    if moved:
        problems.append(f"{len(moved)} atom(s) moved: {', '.join(moved)}")
    comp = ccdmod.shared().get(plan["to"])
    g1 = gr.graph_from_residue(r1)
    cmp = gr.compare_by_graph(g1, gr.graph_from_component(comp))
    if not cmp["skeleton_matches"] or cmp.get("renaming"):
        problems.append("the written instance is not named as its graph "
                        "correspondence with the component names it")
    before_links = {(lk["id"], lk["partner"]): lk for lk in row["links"]}
    chain, _, seq = where.partition("/")
    after_links = {(lk["id"], lk["partner"]): lk
                   for lk in _links(st1, chain, int(seq))}
    measured = []
    for key, b in before_links.items():
        a = after_links.get(key)
        if a is None:
            problems.append(f"link {key[0]} no longer names {where}")
            continue
        if a["atom"] != mapping.get(b["atom"], b["atom"]):
            problems.append(f"link {key[0]} names {a['atom']} where the "
                            f"rename gave {b['atom']} the name "
                            f"{mapping.get(b['atom'])}")
        if b["distance"] is not None and (
                a["distance"] is None
                or abs(a["distance"] - b["distance"])
                > _edit.LINK_DISTANCE_TOLERANCE):
            problems.append(f"link {key[0]} was {b['distance']} A and is "
                            f"{a['distance']} A")
        measured.append({"id": key[0], "partner": key[1],
                         "atom_before": b["atom"], "atom_after": a["atom"],
                         "distance_before": b["distance"],
                         "distance_after": a["distance"]})
    hand = _hand(g1, {n: n for n in g1.names}, comp)
    pre = {c["atom"]: c["verdict"] for c in row["hand"]["centres"]}
    post = {c["atom"]: c["verdict"] for c in hand["centres"]}
    if pre != post:
        problems.append(f"the hand read from the written file {post} is not "
                        f"the hand read before the write {pre}")
    hand["links"] = measured
    return problems, hand


def _hold_partial_namings(due: list, path) -> list:
    """`due` less the recodes that would leave a code declared nowhere.

    A declaration stands for every instance of a code. Recoding some of
    the instances of a code the file declares keeps that declaration for
    the rest and leaves the new code declared in no `_chem_comp` row,
    which the editor reports and does not repair. Such a recode is held:
    its row records why and carries the question for the depositor.
    """
    import gemmi
    declared = _declared(path)
    st = gemmi.read_structure(str(path))
    due_at = {r["where"] for r in due}
    kept = []
    for r in due:
        frm = r["recode"]["from"]
        rest = sorted(f"{ch.name}/{x.seqid.num}" for ch in st[0]
                      for x in ch if x.name == frm
                      and f"{ch.name}/{x.seqid.num}" not in due_at)
        if frm.strip().upper() not in declared or not rest:
            kept.append(r)
            continue
        r["recode"]["held"] = True
        one = len(rest) == 1
        r["recode"]["not_written_because"] = (
            f"{', '.join(rest)} also {'carries' if one else 'carry'} {frm} "
            f"and {'is' if one else 'are'} not recoded with "
            f"{r['where']}, so {frm} stays declared for "
            f"{'it' if one else 'them'} and "
            f"{r['recode']['to']} would be declared in no _chem_comp row; "
            f"the editor does not write a declaration")
        ask = (f"{r['where']} was named {r['name']!r}, which is "
               f"{r['recode']['to']} here, and {', '.join(rest)} "
               f"{'carries' if one else 'carry'} the same code {frm}: if "
               f"{'it is' if one else 'they are'} the same compound, name "
               f"{'it' if one else 'them'} as well; if not, a _chem_comp "
               f"row for {r['recode']['to']} "
               f"is needed before {r['where']} is recoded.")
        r["for_the_depositor"] = (
            (r["for_the_depositor"] + " " if r.get("for_the_depositor")
             else "") + ask)
    return kept


def _only_the_hand(row: dict) -> bool:
    """Whether the hand at declared centres is all that keeps the model
    from being `row`'s component exactly (`HAND_OWED_RULE`)."""
    hand = row.get("hand") or {}
    return bool(row.get("form") == "complete" and hand.get("differ_at")
                and not hand.get("planar_at")
                and not hand.get("not_judged"))


def run(model, names: dict, out_dir=None, *, exact_only: bool = False,
        withhold: str = "", hand_owed: bool = False) -> dict:
    """Resolve every named instance and write the recodes that are due.

    `names` maps `CHAIN/SEQID` to a name. Every instance is resolved
    (`resolve`). The `one_fits` instances whose recode is writable are
    recoded together in one call to `ligand.edit.apply`, all or nothing,
    into `out_dir`, and each is read back from the written file: the code,
    the atom names, the unchanged coordinates, every covalent link naming
    the renamed atom at its old distance, and the hand at every centre.
    The supplied file is never modified.

    `exact_only` writes a recode only under `EXACT_RULE`, which is the
    end-to-end chain's standard for a write before its first report.
    `hand_owed` adds `HAND_OWED_RULE` to it: a recode whose only failure
    of the exact rule is an inverted hand at declared centres is written,
    and those centres are recorded under `recode.hand_owed` for the loop
    to rebuild. With `out_dir` None, or with `withhold` stating a reason,
    nothing is written and each due recode records why.

    A recode is held, and put to the depositor, where another instance
    carries the same code, is not recoded with it, and the input declares
    that code in `_chem_comp`: the declaration would stay for the other
    instance and the new code would be declared nowhere.

    A PDB-format model is converted into `out_dir/as_mmcif` and the
    recode written into `out_dir/recoded`, since the editor edits mmCIF
    rows and refuses an output directory that holds its input. A
    conversion that fails is recorded on each due row.

    Returns the rows, `recoded`, `written` (the new file or None),
    `out_dir` as given, and `working_model`, which is the written file
    where there is one and the input otherwise.

    ON NOTHING: an empty `names` returns no rows and the input as the
    working model; that says no name was given, not that one was checked.
    """
    rows = []
    for where, name in (names or {}).items():
        chain, _, seq = str(where).partition("/")
        try:
            rows.append(resolve(model, chain, int(seq), name))
        except Exception as exc:                              # noqa: BLE001
            rows.append({"where": where, "name": name,
                         "outcome": NOT_COMPARED,
                         "why": (f"resolution raised, so nothing was "
                                 f"compared: {type(exc).__name__}: {exc}")})
    out = {"ran": True, "model": str(model), "working_model": str(model),
           "out_dir": str(out_dir) if out_dir else None,
           "written": None, "edit_record": None, "components": rows,
           "recoded": [], "exact_only": exact_only,
           "hand_owed_rule_applied": bool(exact_only and hand_owed),
           "rule": (EXACT_RULE + "; and " + HAND_OWED_RULE
                    if exact_only and hand_owed else
                    EXACT_RULE) if exact_only else (
               "a name is applied where it resolves to exactly one released "
               "component; a hand that differs is reported and not "
               "corrected"),
           "what_this_does_not_establish": (
               "which hand is right, or that the component fits the "
               "density. A recode states which dictionary component the "
               "modelled atoms already are; it moves nothing and fits "
               "nothing")}
    due = []
    for r in rows:
        plan = r.get("recode")
        if r["outcome"] != ONE_FITS or not plan or not plan["writable"]:
            continue
        if exact_only and r["chosen"].get("exact") is not True:
            if hand_owed and _only_the_hand(r["chosen"]):
                plan["hand_owed"] = list(r["chosen"]["hand"]["differ_at"])
                plan["written_under"] = HAND_OWED_RULE
                due.append(r)
                continue
            plan["not_written_because"] = (
                f"the model is not established to be exactly "
                f"{plan['to']}: {r['chosen'].get('exact_why')}")
            r.setdefault("for_the_depositor", (
                f"{r['where']} was named {r['name']!r}, which is "
                f"{plan['to']} here, and it was not recoded before the "
                f"first report: {plan['not_written_because']}"))
            continue
        due.append(r)
    if not due:
        return out
    from .. import convert as _conv
    is_pdb = _conv.is_pdb_format(model)
    if not is_pdb:
        due = _hold_partial_namings(due, str(model))
        if not due:
            return out
    why_not = withhold or ("" if out_dir else
                           "no output directory was given, so nothing was "
                           "written")
    if why_not:
        for r in due:
            r["recode"]["not_written_because"] = why_not
        return out
    src = str(model)
    edit_dir = pathlib.Path(out_dir)
    if is_pdb:
        try:
            conv = _conv.to_mmcif(model, out_dir=str(edit_dir / "as_mmcif"))
        except Exception as exc:                              # noqa: BLE001
            conv = {"converted": False,
                    "reason": f"{type(exc).__name__}: {exc}"}
        if not conv.get("converted"):
            for r in due:
                r["recode"]["refused"] = True
                r["recode"]["not_written_because"] = (
                    f"the model is PDB format and the editor edits mmCIF "
                    f"rows; the conversion did not complete: "
                    f"{conv.get('reason')}")
            return out
        src = conv["path"]
        out["converted_first"] = conv.get("note")
        edit_dir = edit_dir / "recoded"
    if is_pdb:
        due = _hold_partial_namings(due, src)
        if not due:
            return out
    from . import edit as _edit
    ops = [op for r in due for op in r["recode"]["operations"]]
    try:
        rec = _edit.apply(src, ops, str(edit_dir))
    except Exception as exc:                                  # noqa: BLE001
        for r in due:
            r["recode"]["refused"] = True
            r["recode"]["not_written_because"] = (
                f"the ligand editor refused the edit, so nothing was "
                f"written: {type(exc).__name__}: {exc}")
        return out
    failed = {}
    for r in due:
        problems, hand = _postconditions(src, rec["output"], r)
        r["recode"]["read_back"] = hand
        if problems:
            failed[r["where"]] = problems
        else:
            r["hand"] = hand
    if failed:
        out["written_and_failed_its_postconditions"] = rec["output"]
        for r in due:
            r["recode"]["refused"] = True
            r["recode"]["not_written_because"] = (
                f"the file was written to {rec['output']} and failed its "
                f"read-back, so the input is used: "
                + "; ".join(f"{w}: {', '.join(p)}"
                            for w, p in failed.items()))
        return out
    out["written"] = out["working_model"] = rec["output"]
    out["edit_record"] = rec.get("record")
    for r in due:
        r["recode"]["written"] = True
        out["recoded"].append({"where": r["where"], "name": r["name"],
                               "from": r["recode"]["from"],
                               "to": r["recode"]["to"]})
        if r["recode"].get("hand_owed"):
            out["recoded"][-1]["hand_owed"] = list(r["recode"]["hand_owed"])
    return out


def identify_with_names(model, out_dir=None, *, codes: dict | None = None,
                        names: dict | None = None,
                        read_elsewhere: dict | None = None) -> dict:
    """`identify.advise` with components named, as `--identify` and
    `identify_components` run it when given names.

    `names` maps `CHAIN/SEQID` to a name and `codes` to a CCD code, as
    `--ligand-identity` gives it. A component may be named one way only.

    The named instances are resolved and recoded first (`run`), into
    `out_dir/named`. Every other component is then identified by
    `identify.advise` on the working model, writing into
    `out_dir/identified` where a recode was written and into `out_dir`
    otherwise, because the editor refuses an output directory that holds
    an input. A component recoded by name is passed to `advise` as named
    by that code, so its hand is compared with it and nothing is
    searched; a named component that was not recoded is not identified
    by `advise` either, because a name the depositor gave is not
    overridden by a search. The result is `advise`'s, with the name
    record under `by_name`.
    """
    from . import identify as _ident

    def _key(k):
        try:
            return where_key(k)
        except ValueError:
            return str(k).strip()
    codes = {_key(k): str(v).strip() for k, v in (codes or {}).items()}
    names = {_key(k): v for k, v in (names or {}).items()}
    both = sorted(set(codes) & set(names))
    if both:
        raise ValueError(f"{', '.join(both)} is named both by code and by "
                         f"name; give one")
    byname = run(model, names,
                 out_dir=(pathlib.Path(out_dir) / "named" if out_dir
                          else None))
    supplied = dict(codes)
    for r in byname["recoded"]:
        supplied[r["where"]] = r["to"]
    elsewhere = dict(read_elsewhere or {})
    elsewhere.update({r["where"]: (f"named {r['name']!r}; read by name, "
                                   f"outcome {r['outcome']}")
                      for r in byname["components"]
                      if r["where"] not in supplied})
    apply_to = None
    if out_dir:
        apply_to = str(pathlib.Path(out_dir) / "identified"
                       if byname["written"] else out_dir)
    got = _ident.advise(byname["working_model"], apply_to=apply_to,
                        supplied=supplied or None,
                        read_elsewhere=elsewhere or None)
    got["by_name"] = byname
    return got


def status(result: dict | None) -> int:
    """0 where every name was applied, 1 otherwise.

    A name is applied where it resolved to one component (`one_fits`) and
    its recode was written, or there was nothing to recode. With no output
    directory nothing is written, and a recode that could be written
    counts as applied, since the call was a reading. A recode that cannot
    be written (a partial match, a dictionary copy that cannot exclude a
    better candidate, hydrogens, an undetermined correspondence, another
    instance of the code it would leave undeclared), or that the editor
    or the read-back refused, is 1. A hand that differs on a recoded
    component is reported and is 0, as `--identify` treats hands. No names
    at all is 0: nothing was asked.
    """
    if not result:
        return 0
    given = bool(result.get("out_dir"))
    for r in result.get("components") or []:
        if r.get("outcome") != ONE_FITS:
            return 1
        plan = r.get("recode") or {}
        if plan.get("refused"):
            return 1
        if not plan.get("operations") or plan.get("written"):
            continue
        if given or not plan.get("writable") or plan.get("held"):
            return 1
    return 0


def describe(result: dict | None) -> list:
    """The record as lines for a person, one block per named instance."""
    if not result:
        return []
    lines = []

    def unjudged(h):
        nj = h.get("not_judged") or {}
        return ("; not judged at " + ", ".join(
            f"{k} ({v})" for k, v in sorted(nj.items())) if nj else "")
    shown = set()
    for r in result.get("components") or []:
        lines.append(f"{r['where']} named {r['name']!r}: {r['outcome']}")
        cur = ((r.get("dictionary") or {}).get("currency") or {})
        for w in cur.get("warnings") or []:
            if w not in shown:
                shown.add(w)
                lines.append(f"    dictionary copy: {w}")
        lines.append(f"    {r.get('reading') or r.get('why')}")
        for lk in r.get("links") or []:
            if not lk.get("bonded"):
                lines.append(
                    f"    link {lk['id']} names {lk['atom']} and "
                    f"{lk['partner']} {lk.get('bond_distance')} A apart, "
                    f"past the bonding bar of {lk.get('bond_bar')} A, so it "
                    f"is not read as a bond here")
        for s in r.get("suggestions") or []:
            lines.append(f"    suggestion: {s['name']!r} names "
                         f"{s['released_components']} released "
                         f"component(s)")
        for c in (r.get("tied") or []):
            h = c["hand"]
            lines.append(
                f"    {c['code']} ({c['formula']}, {c['heavy_atoms']} heavy "
                f"atoms): agrees at {', '.join(h['agree_at']) or 'none'}; "
                f"differs at {', '.join(h['differ_at']) or 'none'}"
                + (f"; planar at {', '.join(h['planar_at'])}"
                   if h.get("planar_at") else "") + unjudged(h))
        for x in (r.get("nearest") or []):
            lines.append(
                f"    nearest {x['code']} ({x['formula']}): shares "
                f"{x['shared_atom_environments']} of {x['of_modelled']} "
                f"atom environments")
        if r.get("outcome") == ONE_FITS:
            h = r.get("hand") or {}
            ab = (r.get("chosen") or {}).get("absent") or {}
            if ab.get("other") or ab.get("leaving_with_no_link"):
                lines.append(
                    f"    not modelled: "
                    + ", ".join(ab.get("other") or [])
                    + ("; leaving atom(s) with no link: "
                       + ", ".join(ab["leaving_with_no_link"])
                       if ab.get("leaving_with_no_link") else ""))
            lines.append(
                f"    hand against {r['code']}: agrees at "
                f"{', '.join(h.get('agree_at') or []) or 'none'}; differs "
                f"at {', '.join(h.get('differ_at') or []) or 'none'}; "
                f"planar at {', '.join(h.get('planar_at') or []) or 'none'}"
                + unjudged(h))
            plan = r.get("recode") or {}
            if plan.get("written"):
                lines.append(f"    recoded {plan['from']} -> {plan['to']}")
                for lk in (h.get("links") or []):
                    lines.append(
                        f"    link {lk['id']} to {lk['partner']}: "
                        f"{lk['atom_before']} -> {lk['atom_after']}, "
                        f"{lk['distance_before']} A before and "
                        f"{lk['distance_after']} A after")
            else:
                lines.append(f"    not recoded: "
                             f"{plan.get('not_written_because') or plan.get('why')}")
        if r.get("for_the_depositor"):
            lines.append(f"    FOR THE DEPOSITOR: {r['for_the_depositor']}")
    if result.get("converted_first"):
        lines.append(f"note: {result['converted_first']}")
    if result.get("written"):
        lines.append(f"wrote {result['written']}")
    return lines
