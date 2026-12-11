# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The reference chemistry, read locally. No network, ever.

Two different libraries answer two different questions, and this module keeps
them apart.

**The wwPDB Chemical Component Dictionary** (`components.cif`) is what OneDep
validates a deposition against. It defines the atom names, the elements, the
formal charges, the bond table with orders and aromaticity, the formula, and the
deposited SMILES and InChI. If a modelled atom name is not in the CCD entry for
its component, the deposition is wrong whatever a refinement program accepted.

**The CCP4 monomer library** is what REFMAC reads. Its coverage answers a
different question: whether refinement will know this ligand, or will stop
or drop it. A component can be valid CCD chemistry and absent from the
monomer library, and that is the case in which a ligand goes missing from a
refined model.

Both are therefore located and reported, and neither is substituted for the
other.

The CCD is a single file of a few hundred megabytes holding tens of
thousands of components, 51,389 in the copy this machine uses and 49,897
in the snapshot CCP4 bundles, which is too large to parse in full for one
lookup. It is indexed once by byte offset in a single pass (about 1.5 s),
the index is cached, and a component is then fetched and parsed in about
a millisecond. The index is keyed on the source file's size and
modification time, so a replaced CCD is reindexed rather than read
through a stale index.
"""
from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass, field, asdict

import gemmi

# Codes that stand for a component whose identity is not known. Depositing one
# as an identified component is wrong, and OneDep treats the unknown-ligand
# codes as needing resolution before release.
PLACEHOLDER_CODES = {"UNL", "UNK", "UNX", "LIG", "DRG", "INH", "MOL", "SUB"}

# Of those, the three that are released CCD components whose purpose is to hold
# density whose identity is not being claimed. OneDep accepts them. Modelling
# under one is not an assertion about what the compound is, so the edit layer's
# "that code already belongs to a different compound" guard exempts them, and
# a recommendation to model under UNL is then not refused by that guard.
# Defined here, in the layer both the checks and the edit layer import, so the
# two hold one list.
DEPOSITABLE_UNKNOWN = {"UNL", "UNK", "UNX"}

# Candidate locations, enumerated in this order. `find_ccd` takes $DEPVERDICT_CCD
# when it is set and otherwise the candidate defining the most components, so
# the order does not decide the choice. The absolute paths are conventional
# install locations and differ by platform, so each group is marked. A
# candidate that does not exist costs one stat call.
_CCD_COMMON = (
    "{DEPVERDICT_CCD}",
    "{CCP4}/share/libcifpp/components.cif",
)
_CCD_POSIX = (
    "/opt/xtal/ccp4-9/share/libcifpp/components.cif",
    "/usr/share/libcifpp/components.cif",
    "/usr/local/share/libcifpp/components.cif",
)
_CCD_DARWIN = (
    "/Applications/ccp4-9/share/libcifpp/components.cif",
    "/Applications/CCP4-9/share/libcifpp/components.cif",
)
_CCD_WINDOWS = (
    "C:/CCP4-9/share/libcifpp/components.cif",
    "C:/Program Files/CCP4-9/share/libcifpp/components.cif",
)
# The default location of a copy fetched by the packaged fetch script
# (`fetch_command`), listed last.
# It is chosen over the installation's own copy when it defines more components.
_CCD_CACHE = ("{HOME}/.cache/depverdict/components.cif",)


#: The dictionary fetch script, shipped with the package as data
#: (`pyproject.toml` package-data), so an installed package carries it as a
#: checkout does. Nothing in the package runs it.
FETCH_SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "data" \
    / "get_ccd.sh"


def fetch_command(refresh: bool = False) -> str:
    """The command that fetches the wwPDB dictionary on this installation.

    It names the fetch script this installation carries (`FETCH_SCRIPT`),
    the installed package's own copy in an installed package and the
    checkout's in a checkout, so the command a message gives can be run
    where the message is read. The script needs bash and curl or wget;
    `scripts/get_ccd.py` in the source distribution does the same where
    they are absent. `refresh` replaces an existing copy.
    """
    import shlex
    return ("bash " + shlex.quote(str(FETCH_SCRIPT))
            + (" --refresh" if refresh else ""))


def _by_platform(common, posix, darwin, windows, last=()):
    import sys
    out = list(common)
    if sys.platform == "darwin":
        out += list(darwin) + list(posix)
    elif sys.platform.startswith("win"):
        out += list(windows)
    else:
        out += list(posix)
    return tuple(out) + tuple(last)


_CCD_CANDIDATES = _by_platform(_CCD_COMMON, _CCD_POSIX, _CCD_DARWIN,
                               _CCD_WINDOWS, _CCD_CACHE)


def library_file(root, code: str) -> pathlib.Path | None:
    """The CCP4 monomer library's file for `code` under `root`, or None.

    The library holds a component as `<first letter>/<CODE>.cif`, and one
    whose code is a reserved device name on Windows (AUX, COM, CON, LPT and
    PRN among the released components) as `<first letter>/<CODE>_<CODE>.cif`,
    so both are tried.
    """
    c = (code or "").strip().upper()
    if not c or root is None:
        return None
    d = pathlib.Path(root) / c[0].lower()
    for name in (f"{c}.cif", f"{c}_{c}.cif"):
        p = d / name
        if p.is_file():
            return p
    return None


class CCDNotFound(RuntimeError):
    """No local Chemical Component Dictionary. Raised, never worked around."""
    #: The Chemical Component Dictionary serves only the ligand routes
    #: (`depverdict.refusal`).
    scope = "ROUTE"


def _expand(template: str) -> pathlib.Path | None:
    out = template
    for key in ("DEPVERDICT_CCD", "CCP4", "CLIBD_MON", "HOME"):
        token = "{" + key + "}"
        if token in out:
            val = os.environ.get(key, "")
            if not val:
                return None
            out = out.replace(token, val)
    return pathlib.Path(out)


def _scan_dictionary(p: pathlib.Path) -> dict:
    """How many components this file defines, and the newest revision in it.

    One pass costs about a second over 500 MB, and the answer is then cached,
    so the cost is paid once per dictionary file rather than per run.

    The date is read from the content, not from the filesystem. A dictionary
    carries no build date of its own, but every component carries
    `_chem_comp.pdbx_modified_date`, and the newest of those is a lower bound
    on when the file was assembled: a copy containing nothing revised after a
    given date cannot have been built before it. The modification time is not
    used for this, because copying or unpacking a file resets it, so a stale
    dictionary can present as new. A bundled snapshot read as the archive's
    current dictionary would report a valid component released since as a
    code that does not exist.

    The bound is one-directional and the caller must treat it as such: it
    establishes that the copy is no older than the date, and it does not
    establish that the copy is complete. An absence is evidence about this
    file before it is evidence about the archive.
    """
    st = p.stat()
    # The cache key includes the path, and the cached record carries the
    # path back. Keyed on size and mtime alone, two different dictionaries
    # of equal size written in the same second would share one entry, and
    # each would be reported with the other's newest revision date, so
    # that a currency gate would answer for a file it did not read. The
    # stored path is verified on read, which rules out an answer taken
    # from a different file.
    #
    # Not covered: the same path, size and mtime with different content,
    # which a copy that preserves timestamps can produce. That case is
    # not detected here.
    import hashlib
    pkey = hashlib.sha256(str(pathlib.Path(p).resolve()).encode()).hexdigest()[:16]
    cp = (_cache_dir()
          / f"ccd_scan_{st.st_size}_{int(st.st_mtime)}_{pkey}.json")
    if cp.is_file():
        try:
            d = json.loads(cp.read_text())
            if (int(d.get("components", 0)) > 0 and "newest_revision" in d
                    and d.get("path") == str(pathlib.Path(p).resolve())):
                return d
        except Exception:
            pass
    n, newest = 0, ""
    with open(p, "rb") as fh:
        for line in fh:
            if line.startswith(b"data_"):
                n += 1
            elif line.startswith(b"_chem_comp.pdbx_modified_date"):
                parts = line.split()
                if len(parts) >= 2:
                    v = parts[1].decode("ascii", "replace").strip('"\'')
                    # A lexicographic comparison is correct for ISO dates and
                    # wrong for anything else, so only ISO dates are kept.
                    if len(v) == 10 and v[4] == "-" and v[7] == "-" \
                            and v.replace("-", "").isdigit() and v > newest:
                        newest = v
    # Stored resolved, because the read compares resolved: a relative path
    # would otherwise never hit the cache it just wrote.
    d = {"components": n, "newest_revision": newest,
         "path": str(pathlib.Path(p).resolve())}
    try:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(d))
    except OSError:
        pass
    return d


def _component_count(p: pathlib.Path) -> int:
    """How many components this file defines. See `_scan_dictionary`."""
    return _scan_dictionary(p)["components"]


# How far a copy's own age may run before the currency warning fires. The
# archive releases components weekly, so every local copy begins losing
# coverage the day it is built and the only quantity measurable offline is its
# age. The scale of the loss is measurable from the dictionaries themselves: a
# copy whose newest revision is 2026-04-03 defines 49,897 components and one
# whose newest revision is 2026-10-02 defines 51,389, which is 1,492
# components across 182 days, about eight a day. A month-old copy is therefore
# missing of order a few hundred components, each of which reads as a code
# that does not exist. One release cycle would be the strictest bar and would
# fire on every copy including one downloaded the same week, so the bar is set
# where the answer is still actionable.
_CCD_STALE_DAYS = 30


def _days_since(iso: str) -> int | None:
    """Days from an ISO date to today, or None when there is no date.

    None is not zero. An age that could not be computed is reported as
    uncomputed, because a missing age reported as zero reads as a copy built
    today.
    """
    if not iso:
        return None
    try:
        import datetime
        return (datetime.date.today() - datetime.date.fromisoformat(iso)).days
    except ValueError:
        return None


#: The archive releases components weekly, so a copy older than this cannot
#: settle whether a code is new or absent. Not a measurement: it is the
#: release cadence, and the direction it protects is a false BLOCKER against
#: a component released after the copy was built.
STALE_AFTER_DAYS = 7


def age_days(path: str | pathlib.Path) -> tuple[int | None, str]:
    """Days since this copy's content date, and the reason for that answer.

    Returns `(None, reason)` when the age cannot be established. A caller
    gating on currency must treat that as unmeasured and not as fresh:
    `build_date` falls back to the filesystem time when no component carries
    a revision date, and that fallback overstates currency, by 36 days as
    measured on one CCP4 installation. A gate that trusted it would pass a
    stale copy as current.

    The age is a bound in one direction only. A copy whose newest revision
    is recent is no older than that date; it is not necessarily complete to
    it, because a component released that week may be absent from a copy
    taken days earlier.
    """
    import datetime
    try:
        bd = build_date(path)
    except Exception as exc:                                # noqa: BLE001
        return None, f"the dictionary's date could not be read: {exc}"
    if not bd.get("date"):
        return None, "the dictionary carries no readable revision date"
    if bd.get("is_fallback"):
        return None, (f"the only date available is the filesystem time "
                      f"({bd['date']}), which overstates currency and "
                      f"establishes no age")
    try:
        d = datetime.date.fromisoformat(bd["date"])
    except ValueError:
        return None, f"the recorded date {bd['date']!r} is not an ISO date"
    return (datetime.date.today() - d).days, f"newest component revision {bd['date']}"


def build_date(p: str | pathlib.Path) -> dict:
    """When a dictionary copy was assembled, with the source of the date labelled.

    `components.cif` carries no build date of its own. What it carries is a
    revision date per component, `_chem_comp.pdbx_modified_date`, and the
    newest of those is a one-directional bound: a copy containing nothing
    revised after a date cannot have been assembled before it. That bound is
    the answer whenever any component in the file carries such a date.

    The filesystem modification time is a fallback and nothing else. It is
    flagged in `is_fallback`, named in `source`, and labelled inside `text`,
    so a caller that quotes only the text still quotes the label. Copying,
    unpacking or installing a file resets that time, so it runs later than the
    content and a stale dictionary presents as new: the copy at
    `$CCP4/share/libcifpp/components.cif` of a CCP4-9 installation holds
    nothing revised after 2026-04-03 and carries a modification time of
    2026-05-09, a 36-day overstatement in the direction that makes a stale
    copy look current.

    A fallback date establishes no currency at all, which is why `source` is
    reported rather than only the date: callers that gate on currency must
    treat `is_fallback` as an unmeasured age and not as a pass.

    Neither date establishes completeness. A component released after the date
    is absent from the copy and indistinguishable offline from a code that
    does not exist, so an absence is evidence about this copy before it is
    evidence about the archive. `text` carries that limit wherever it is
    quoted.

    Keys: `path`, `date` (ISO, or empty), `source`
    (`newest_component_revision` / `file_mtime` / `unavailable`),
    `is_fallback`, `days_old` (or None), `text`.
    """
    p = pathlib.Path(p)
    try:
        rev = _scan_dictionary(p).get("newest_revision") or ""
    except OSError:
        rev = ""
    if rev:
        date, source, fallback = rev, "newest_component_revision", False
    else:
        try:
            import datetime
            date = datetime.date.fromtimestamp(p.stat().st_mtime).isoformat()
            source, fallback = "file_mtime", True
        except OSError:
            date, source, fallback = "", "unavailable", True
    if source == "newest_component_revision":
        text = (f"no older than {date}, the newest component revision in this "
                f"copy. That bounds the copy's age and does not establish "
                f"that it is complete: a component released after {date} is "
                f"absent here and reads exactly like a code that does not "
                f"exist.")
    elif source == "file_mtime":
        text = (f"UNESTABLISHED. No component revision date could be read "
                f"from this copy, so the date below is the FILESYSTEM "
                f"MODIFICATION TIME, {date}, which is not a build date: "
                f"copying or unpacking a file resets it, so it runs later "
                f"than the content the copy holds.")
    else:
        text = ("UNESTABLISHED. Neither a component revision date nor a "
                "filesystem time could be read for this copy, so its "
                "currency is unknown and an absence from it carries no "
                "information about the archive.")
    return {"path": str(p), "date": date, "source": source,
            "is_fallback": fallback, "days_old": _days_since(date),
            "text": text}


def ccd_candidates() -> list:
    """Every dictionary on this machine, with its size and component count."""
    out, seen = [], set()
    for t in _CCD_CANDIDATES:
        p = _expand(t)
        if not (p and p.is_file() and p.stat().st_size > 1_000_000):
            continue
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        st = p.stat()
        scan = _scan_dictionary(p)
        out.append({"path": p, "explicit": t.startswith("{DEPVERDICT_CCD}"),
                    "bytes": st.st_size, "mtime": int(st.st_mtime),
                    "components": scan["components"],
                    "newest_revision": scan["newest_revision"]})
    return out


def ccd_override_problem() -> str | None:
    """Why an explicitly set `$DEPVERDICT_CCD` cannot be used, or None.

    `ccd_candidates()` drops a candidate that is missing or at most 1 MB, so
    an unusable explicit override leaves the explicit list empty and is
    indistinguishable there from no override at all. This function tells
    the two apart, so that a caller that named a dictionary is not given a
    different one without being told. An override is usually set because
    the other copies are stale.

    Returns None when no override is set, and None when the override is
    usable. The string is the reason, phrased for a depositor.
    """
    raw = os.environ.get("DEPVERDICT_CCD", "").strip()
    if not raw:
        return None
    p = pathlib.Path(raw).expanduser()
    if not p.exists():
        return (f"$DEPVERDICT_CCD is set to {raw}, which does not exist")
    if not p.is_file():
        return (f"$DEPVERDICT_CCD is set to {raw}, which is not a file")
    size = p.stat().st_size
    if size <= 1_000_000:
        return (f"$DEPVERDICT_CCD is set to {raw}, which is {size} bytes. A "
                f"components.cif defining the archive's components is tens "
                f"of megabytes, so this is not one, and using any other "
                f"dictionary would answer a question nobody asked")
    return None


def find_ccd() -> pathlib.Path | None:
    """The most complete dictionary available, not the first one found.

    Selection by path order is unsafe. On a CCP4 machine the first candidate
    is `$CCP4/share/libcifpp/components.cif`, which is libcifpp's bundled
    snapshot rather than the archive's current dictionary. One such snapshot
    defines 49,897 components against the wwPDB file's 51,389: **1,492
    components are in the archive and absent from the snapshot, and none the
    other way**, so that snapshot is strictly stale.

    `ligand.component_known` reports a code it cannot find, as a BLOCKER when
    the copy is at most `STALE_AFTER_DAYS` old and as a WARNING otherwise.
    From that snapshot a structure containing any of those 1,492 would be
    told that its valid, released component is not in the dictionary. 0AQ, a
    released platinum complex, is one such code.

    The dictionary only grows, as the none-the-other-way measurement supports,
    so component count is a sound proxy for currency, and a better one than the
    modification time, which a file copy resets. `$DEPVERDICT_CCD` wins when set.
    """
    # An unusable explicit override is distinct from no override. The
    # candidate list drops a missing or tiny file, so without this check a
    # caller that named a dictionary would receive the fullest other one
    # with nothing in the return value to say so. Returning None takes the
    # could-not-run path, where `ccd_override_problem()` supplies the
    # reason.
    if ccd_override_problem() is not None:
        return None
    cands = ccd_candidates()
    if not cands:
        return None
    explicit = [c for c in cands if c["explicit"]]
    if explicit:
        return explicit[0]["path"]
    return max(cands, key=lambda c: c["components"])["path"]


def find_monomer_library() -> pathlib.Path | None:
    """The monomer library, as `geometry.library.chosen` selects it.

    One locator serves the whole package, and its rule is the library the
    refinement program reads, so a component's restraint coverage is
    reported against the library REFMAC will restrain it to. None where no
    library is available.
    """
    from ..geometry import library as _library
    try:
        return pathlib.Path(_library.chosen()["path"])
    except _library.LibraryUnavailable:
        return None


def canonical_formula(raw: str) -> str:
    """A formula string from any source, as a sorted heavy-atom key.

    The two spellings this code meets are parsed separately, because together
    they are ambiguous and apart they are not:

    * the CCD writes elements separated by whitespace, "C34 H32 Fe N4 O4", and
      sometimes entirely in capitals, "FE3 NI S4". Each token is one element,
      so the symbol can be matched case-insensitively with no ambiguity.
    * RDKit writes them run together in proper case, "C34H32FeN4O4-2", where a
      lower-case second letter is part of a two-letter symbol and an upper-case
      one starts a new element.

    Mixing the rules makes "CO" undecidable: cobalt in the CCD's capitals,
    carbon plus oxygen from RDKit. Either rule applied alone misreads one of
    the two sources. Uppercasing throughout reads every "CO" as cobalt;
    treating any lower-case second letter as a new element reads "FE3 NI S4"
    as fluorine, iodine and nitrogen, dropping the iron and the nickel from
    the key without reporting it.

    Hydrogen and deuterium are dropped and a trailing charge is ignored,
    because neither protonation nor charge is observed by an ordinary X-ray
    experiment. A token that cannot be read as an element is recorded in
    `UNPARSED_FORMULA_TOKENS`, never skipped silently.
    """
    import re
    txt = (raw or "").strip().strip("'\"").replace("\n", " ")
    txt = re.sub(r"[+-]\d*$", "", txt.strip())          # trailing charge
    counts: dict = {}
    unknown: list = []

    def add(sym: str, num: str) -> bool:
        el = sym.upper()
        if el in _FORMULA_PLACEHOLDERS:
            return True                  # expected, and carries no element
        if el not in _ELEMENTS:
            return False
        if el not in ("H", "D"):
            counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        return True

    if re.search(r"\s", txt):
        # CCD form: one element per whitespace-separated token.
        for tok in txt.split():
            m = re.fullmatch(r"([A-Za-z]{1,2})(\d*)", tok)
            if not m or not add(m.group(1), m.group(2)):
                unknown.append(tok)
    else:
        # RDKit form: run together, case carries the element boundary.
        pos = 0
        while pos < len(txt):
            m = re.match(r"([A-Z][a-z]?)(\d*)", txt[pos:])
            if not m:
                unknown.append(txt[pos])
                pos += 1
                continue
            if not add(m.group(1), m.group(2)):
                unknown.append(m.group(1))
            pos += m.end()
    if unknown:
        UNPARSED_FORMULA_TOKENS.append({"formula": raw, "tokens": unknown})
    return "".join(f"{el}{counts[el]}" for el in sorted(counts))


# Every formula token this process could not read as an element. The test
# suite inspects it, because a skipped token gives a wrong key in the formula
# index.
UNPARSED_FORMULA_TOKENS: list = []


# Element symbols, so a stray letter in a formula field is not read as an
# element. Without this, "Fe" inside a word, or a quote character, silently
# becomes part of the key and the lookup misses.
_ELEMENTS = {
    "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE", "NA", "MG", "AL",
    "SI", "P", "S", "CL", "AR", "K", "CA", "SC", "TI", "V", "CR", "MN", "FE",
    "CO", "NI", "CU", "ZN", "GA", "GE", "AS", "SE", "BR", "KR", "RB", "SR",
    "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
    "SB", "TE", "I", "XE", "CS", "BA", "LA", "CE", "PR", "ND", "PM", "SM",
    "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "HF", "TA", "W",
    "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB", "BI", "PO", "AT", "RN",
    "FR", "RA", "AC", "TH", "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF",
    "ES", "FM", "MD", "NO", "LR", "D",
}

# Not elements, and not errors either. "X" is the CCD's generic placeholder
# atom, used in the definition of a component that links to something
# unspecified, and "?" is its unknown value. Measured over all 49,897
# components, these account for every formula token that is not an element
# symbol in the table above. Listing them keeps UNPARSED_FORMULA_TOKENS to
# the tokens that are not expected, so that the record is short enough to
# be read.
_FORMULA_PLACEHOLDERS = {"X", "?", "."}


def _cache_dir() -> pathlib.Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(pathlib.Path.home() / ".cache")
    return pathlib.Path(base) / "depverdict"


@dataclass
class RefAtom:
    name: str
    element: str
    charge: float = 0.0
    leaving: bool = False
    aromatic: bool = False
    stereo: str = ""          # 'R', 'S' or '' from the CCD, which is the
                              # chemistry, not an observation of this crystal
    # The CCD's own conformer. Ideal coordinates are computed from the chemistry
    # (by a program, from the connectivity); model coordinates come from a
    # representative deposited structure. Neither is an observation of the
    # crystal in hand, and both are labelled so they cannot be mistaken for one.
    x: float | None = None
    y: float | None = None
    z: float | None = None
    coord_source: str = ""    # 'ideal' or 'representative_model'


@dataclass
class RefBond:
    a: str
    b: str
    order: str = "SING"       # SING / DOUB / TRIP / AROM, from the CCD
    aromatic: bool = False


@dataclass
class Component:
    """One CCD entry, as data. Nothing here is derived from any model."""
    code: str
    name: str = ""
    type: str = ""
    formula: str = ""
    formal_charge: float = 0.0
    release_status: str = ""
    replaced_by: str = ""
    atoms: list = field(default_factory=list)      # list[RefAtom]
    bonds: list = field(default_factory=list)      # list[RefBond]
    descriptors: dict = field(default_factory=dict)   # 'SMILES_CANONICAL' etc
    in_monomer_library: bool | None = None

    # ---- convenience, all of it name-based because names are what deposition
    # ---- validates. Matching by element or by position can pair the wrong
    # ---- atoms without raising any error.
    @property
    def heavy_atom_names(self) -> set:
        return {a.name for a in self.atoms if a.element != "H"}

    @property
    def all_atom_names(self) -> set:
        return {a.name for a in self.atoms}

    @property
    def n_heavy(self) -> int:
        return len(self.heavy_atom_names)

    def element_of(self, atom_name: str) -> str | None:
        for a in self.atoms:
            if a.name == atom_name:
                return a.element
        return None

    def element_counts(self, heavy_only: bool = True) -> dict:
        out: dict = {}
        for a in self.atoms:
            if heavy_only and a.element == "H":
                continue
            out[a.element] = out.get(a.element, 0) + 1
        return out

    def ideal_coords(self, heavy_only: bool = True) -> dict:
        """atom name -> (x, y, z) from the CCD's own conformer.

        Used for the chirality comparison and as a starting conformer when a
        user asks for a component to be placed. It is not a model of the ligand
        in this crystal, and anything built from it must be refined before it
        means anything.
        """
        out = {}
        for a in self.atoms:
            if heavy_only and a.element == "H":
                continue
            if a.x is not None and a.y is not None and a.z is not None:
                out[a.name] = (a.x, a.y, a.z)
        return out

    def coord_source(self) -> str:
        for a in self.atoms:
            if a.coord_source:
                return a.coord_source
        return ""

    def smiles(self) -> str:
        """One SMILES, preferring a canonical one. Empty when none is deposited."""
        for key in ("SMILES_CANONICAL", "SMILES"):
            for prog in ("OpenEye OEToolkits", "CACTVS", "ACDLabs", ""):
                v = self.descriptors.get((key, prog))
                if v:
                    return v
        for (k, _p), v in self.descriptors.items():
            if k.startswith("SMILES"):
                return v
        return ""

    def inchi(self) -> str:
        for (k, _p), v in self.descriptors.items():
            if k == "InChI":
                return v
        return ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["descriptors"] = {f"{k}|{p}": v for (k, p), v in self.descriptors.items()}
        d["smiles"] = self.smiles()
        d["inchi"] = self.inchi()
        return d


class CCD:
    """Indexed access to one components.cif."""

    def __init__(self, path: str | pathlib.Path | None = None,
                 use_cache: bool = True):
        p = pathlib.Path(path) if path else find_ccd()
        if p is None or not p.is_file():
            why = ccd_override_problem()
            if why:
                raise CCDNotFound(
                    f"{why}. No other dictionary was used, because an "
                    f"explicit choice is a choice: correct $DEPVERDICT_CCD or "
                    f"unset it to let this package pick the fullest copy on "
                    f"the machine.")
            raise CCDNotFound(
                "no local Chemical Component Dictionary found. Set $DEPVERDICT_CCD "
                "to a components.cif, or source CCP4 so that $CCP4 is set "
                "(CCP4 ships it as $CCP4/share/libcifpp/components.cif). "
                "Nothing is downloaded by this package.")
        self.path = p
        self.monomer_library = find_monomer_library()
        self._index: dict[str, list[int]] = {}
        self._cache: dict[str, Component] = {}
        self._load_index(use_cache)

    # ---- index -----------------------------------------------------------
    def _cache_path(self) -> pathlib.Path:
        st = self.path.stat()
        key = f"{st.st_size}_{int(st.st_mtime)}"
        return _cache_dir() / f"ccd_index_{key}.json"

    def _load_index(self, use_cache: bool) -> None:
        cp = self._cache_path()
        if use_cache and cp.is_file():
            try:
                self._index = json.loads(cp.read_text())
                if self._index:
                    return
            except Exception:
                self._index = {}
        self._index = self._build_index()
        if use_cache:
            try:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(self._index))
            except OSError:
                pass            # a read-only HOME is not a reason to fail

    def _build_index(self) -> dict:
        """One pass, recording each block's byte offset and length.

        Length is taken from the next block's offset in file order, which is why
        the pass records order rather than sorting codes: the file is not sorted
        in a way that can be relied on, and slicing to the wrong end would
        truncate the last category of a component silently.
        """
        starts: list[tuple[int, str]] = []
        pos = 0
        with open(self.path, "rb") as fh:
            for line in fh:
                if line.startswith(b"data_"):
                    starts.append((pos, line[5:].strip().decode("ascii", "replace")))
                pos += len(line)
        total = pos
        idx: dict[str, list[int]] = {}
        for i, (off, code) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else total
            idx[code.upper()] = [off, end - off]
        return idx

    def __contains__(self, code: str) -> bool:
        return (code or "").strip().upper() in self._index

    def __len__(self) -> int:
        return len(self._index)

    def codes(self) -> list[str]:
        return sorted(self._index)

    def build_date(self) -> dict:
        """The currency of the copy this instance reads. See `build_date`.

        The date belongs beside every verdict that rests on this dictionary,
        because "not in the Chemical Component Dictionary" is only as current
        as the file consulted. The returned `text` is written to be quoted as
        it stands: it names the source of the date and the limit on what the
        date establishes, so a caller cannot quote the number without them.
        """
        return build_date(self.path)

    # ---- lookup ----------------------------------------------------------
    def block_text(self, code: str) -> str | None:
        c = (code or "").strip().upper()
        ent = self._index.get(c)
        if ent is None:
            return None
        off, length = ent
        with open(self.path, "rb") as fh:
            fh.seek(off)
            return fh.read(length).decode("utf-8", "replace")

    def get(self, code: str) -> Component | None:
        """One component, parsed. None when the code is not in this CCD.

        None means the code is not in this dictionary. That is a finding in
        itself, and callers report it rather than treating it as "no
        constraints to check".
        """
        c = (code or "").strip().upper()
        if c in self._cache:
            return self._cache[c]
        txt = self.block_text(c)
        if txt is None:
            return None
        comp = self._parse_block(txt, c)
        comp.in_monomer_library = self.in_monomer_library(c)
        self._cache[c] = comp
        return comp

    def _parse_block(self, txt: str, code: str) -> Component:
        block = gemmi.cif.read_string(txt).sole_block()
        s = lambda v: ("" if v is None else gemmi.cif.as_string(v).strip())

        def num(v, default=0.0):
            try:
                return float(s(v))
            except (TypeError, ValueError):
                return default

        comp = Component(
            code=code,
            name=s(block.find_value("_chem_comp.name")),
            type=s(block.find_value("_chem_comp.type")),
            formula=s(block.find_value("_chem_comp.formula")),
            formal_charge=num(block.find_value("_chem_comp.pdbx_formal_charge")),
            release_status=s(block.find_value("_chem_comp.pdbx_release_status")),
            replaced_by=s(block.find_value("_chem_comp.pdbx_replaced_by")),
        )
        if comp.replaced_by in ("?", "."):
            comp.replaced_by = ""

        for row in block.find("_chem_comp_atom.",
                              ["atom_id", "type_symbol", "?charge",
                               "?pdbx_leaving_atom_flag", "?pdbx_aromatic_flag",
                               "?pdbx_stereo_config",
                               "?pdbx_model_Cartn_x_ideal",
                               "?pdbx_model_Cartn_y_ideal",
                               "?pdbx_model_Cartn_z_ideal",
                               "?model_Cartn_x", "?model_Cartn_y",
                               "?model_Cartn_z"]):
            def cell(i, default=""):
                try:
                    return s(row[i]) if row.has(i) else default
                except Exception:
                    return default

            def coord(i):
                v = cell(i)
                if v in ("", "?", "."):
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            xi, yi, zi = coord(6), coord(7), coord(8)
            src = "ideal"
            if xi is None or yi is None or zi is None:
                xi, yi, zi = coord(9), coord(10), coord(11)
                src = "representative_model" if xi is not None else ""
            comp.atoms.append(RefAtom(
                name=cell(0), element=cell(1).upper().strip(),
                charge=float(cell(2, "0") or 0) if cell(2, "0") not in ("?", ".", "") else 0.0,
                leaving=cell(3).upper() == "Y",
                aromatic=cell(4).upper() == "Y",
                stereo=cell(5) if cell(5) not in ("?", ".", "N") else "",
                x=xi, y=yi, z=zi, coord_source=src,
            ))

        for row in block.find("_chem_comp_bond.",
                              ["atom_id_1", "atom_id_2", "?value_order",
                               "?pdbx_aromatic_flag"]):
            def cell(i, default=""):
                try:
                    return s(row[i]) if row.has(i) else default
                except Exception:
                    return default
            comp.bonds.append(RefBond(
                a=cell(0), b=cell(1), order=(cell(2) or "SING").upper(),
                aromatic=cell(3).upper() == "Y"))

        for row in block.find("_pdbx_chem_comp_descriptor.",
                              ["type", "?program", "descriptor"]):
            try:
                t = s(row[0])
                prog = s(row[1]) if row.has(1) else ""
                val = s(row[2])
            except Exception:
                continue
            if val:
                comp.descriptors[(t, prog)] = val
        return comp

    # ---- the monomer library is a different question ---------------------
    def monomer_path(self, code: str) -> pathlib.Path | None:
        """Where REFMAC would find this component's restraints, if it can."""
        if self.monomer_library is None:
            return None
        return library_file(self.monomer_library, code)

    def in_monomer_library(self, code: str) -> bool | None:
        """True, False, or None when there is no monomer library to ask.

        None is not False. Reporting "not in the library" when no library was
        found would send a user to generate restraints they already have.
        """
        if self.monomer_library is None:
            return None
        return self.monomer_path(code) is not None


    # ---- SMILES to code, which is the user-facing question ---------------
    def inchikey_index(self, use_cache: bool = True) -> dict:
        """InChIKey -> [codes], built in one pass and cached.

        This is what turns "here is the SMILES of my compound" into "that is CCD
        code STI". The alternative, comparing canonical SMILES strings, fails
        because the CCD carries several programs' SMILES for one component and
        none of them need agree with whatever the user's software wrote. An
        InChIKey is a normalisation both sides can compute.

        The first 14 characters are the skeleton: connectivity without stereo,
        isotope or protonation. That is deliberately the granularity this
        package compares at, because the experiment does not observe the rest.
        """
        if getattr(self, "_ik", None):
            return self._ik
        st = self.path.stat()
        cp = _cache_dir() / f"ccd_inchikey_{st.st_size}_{int(st.st_mtime)}.json"
        if use_cache and cp.is_file():
            try:
                self._ik = json.loads(cp.read_text())
                if self._ik:
                    return self._ik
            except Exception:
                pass
        idx: dict = {}
        code = ""
        with open(self.path, "rb") as fh:
            for line in fh:
                if line.startswith(b"data_"):
                    code = line[5:].strip().decode("ascii", "replace").upper()
                elif b"InChIKey" in line:
                    parts = line.split()
                    if parts and len(parts[-1]) >= 27 and b"-" in parts[-1]:
                        key = parts[-1].decode("ascii", "replace").strip('"\'')
                        idx.setdefault(key, []).append(code)
        self._ik = idx
        if use_cache:
            try:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(idx))
            except OSError:
                pass
        return idx

    def formula_index(self, use_cache: bool = True) -> dict:
        """Canonical heavy-atom formula -> [codes].

        The fallback for the SMILES resolver, and it exists because InChI is
        not universal. RDKit returns an empty InChIKey for HEM, the iron
        porphyrin: InChI's handling of organometallics is a known weak point,
        and a resolver that only knew InChI would fail on every
        metal-containing component, which in this field is a large and
        important class.

        Hydrogens are excluded from the key on purpose. Protonation is not
        observed by an ordinary X-ray experiment, so two components differing
        only in their hydrogen count are not distinguishable by the data, and
        requiring the H count to agree would reject the right answer.

        A formula match is weaker evidence than an InChIKey match and is
        labelled as such wherever it is used: many different molecules share a
        formula.
        """
        if getattr(self, "_fi", None):
            return self._fi
        st = self.path.stat()
        cp = _cache_dir() / f"ccd_formula_{st.st_size}_{int(st.st_mtime)}.json"
        if use_cache and cp.is_file():
            try:
                self._fi = json.loads(cp.read_text())
                if self._fi:
                    return self._fi
            except Exception:
                pass
        idx: dict = {}
        code = ""
        with open(self.path, "rb") as fh:
            for line in fh:
                if line.startswith(b"data_"):
                    code = line[5:].strip().decode("ascii", "replace").upper()
                elif line.startswith(b"_chem_comp.formula ") and code:
                    raw = line.split(b" ", 1)[1].decode("utf-8", "replace")
                    key = canonical_formula(raw)
                    if key:
                        idx.setdefault(key, []).append(code)
        self._fi = idx
        if use_cache:
            try:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(idx))
            except OSError:
                pass
        return idx

    def codes_for_formula(self, formula: str) -> list:
        key = canonical_formula(formula)
        return sorted(set(self.formula_index().get(key, [])))

    def codes_for_smiles(self, smiles: str) -> dict:
        """Which CCD components have this compound's skeleton.

        Needs RDKit, because an InChIKey has to be computed from the SMILES.
        Returns the exact matches and the skeleton matches separately: a
        skeleton match with a different stereo or protonation block is the same
        molecular graph, which is the strongest claim this package makes.
        """
        try:
            from rdkit import Chem
            from rdkit import RDLogger
            RDLogger.DisableLog("rdApp.*")
        except ImportError as e:
            raise ImportError(
                "resolving a SMILES to a CCD code needs RDKit (optional): "
                "pip install 'depverdict[ligand]'") from e
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse the SMILES: {smiles!r}")
        key = Chem.MolToInchiKey(mol)
        if not key:
            # InChI is not universal. Organometallics defeat it: RDKit returns
            # an empty key for HEM. The heavy-atom formula is used instead and
            # the result labels it as weaker evidence.
            from rdkit.Chem import rdMolDescriptors
            formula = rdMolDescriptors.CalcMolFormula(mol)
            codes = self.codes_for_formula(formula)
            return {
                "inchikey": "",
                "method": "formula",
                "formula": formula,
                "exact_matches": [],
                "skeleton_matches": codes,
                "note": ("No InChIKey could be computed for this SMILES, which "
                         "happens for metal-containing components. These codes "
                         "share its heavy-atom formula, which is WEAKER "
                         "evidence than an InChIKey match: many different "
                         "molecules share a formula. Confirm by comparing the "
                         "connectivity (ligand_identity reports the skeleton "
                         "match against each candidate)."),
            }
        idx = self.inchikey_index()
        exact = sorted(set(idx.get(key, [])))
        skel = key.split("-")[0]
        skeleton = sorted({c for k, codes in idx.items()
                           if k.startswith(skel) for c in codes})
        return {
            "inchikey": key,
            "method": "inchikey",
            "skeleton": skel,
            "exact_matches": exact,
            "skeleton_matches": [c for c in skeleton if c not in exact],
            "note": ("A skeleton match is the same heavy-atom connectivity with "
                     "a different stereo, isotope or protonation layer. The "
                     "experiment does not observe protonation, so a skeleton "
                     "match is usually the honest answer."),
        }

    # ---- a name to codes, which is how a depositor often knows a ligand --
    def _codes_mentioning(self, term: bytes) -> list:
        """Codes whose block contains `term`, with A to Z folded to lower case.

        A filter and not a test: a block that mentions the term anywhere,
        in a name, a synonym, a descriptor or an audit row, is returned, and
        `codes_for_name` reads each one. The file is read in fixed-size
        chunks that overlap by one byte less than the term, so a term
        spanning a chunk boundary is found, and memory stays bounded on a
        dictionary of several hundred megabytes.
        """
        import bisect
        term = (term or b"").lower()
        if not term:
            return self.codes()
        starts = sorted((off, code) for code, (off, _n) in self._index.items())
        offs = [s[0] for s in starts]
        hits: set = set()
        keep = len(term) - 1
        with open(self.path, "rb") as fh:
            base, tail = 0, b""
            while True:
                buf = fh.read(1 << 26)
                if not buf:
                    break
                data = (tail + buf).lower()
                origin = base - len(tail)
                i = data.find(term)
                while i != -1:
                    k = bisect.bisect_right(offs, origin + i) - 1
                    if k >= 0:
                        hits.add(starts[k][1])
                    i = data.find(term, i + 1)
                tail = buf[-keep:] if keep else b""
                base += len(buf)
        return sorted(hits)

    def codes_for_name(self, name: str) -> list:
        """Every component this copy names `name`, released or not.

        Three fields are read: `_chem_comp.name`, `_chem_comp.pdbx_synonyms`
        and every `_pdbx_chem_comp_synonyms.name`. A field matches when,
        with runs of whitespace collapsed to one space and the letters A to
        Z compared without case, `name` equals the field or one of its
        `;`-separated synonyms (`whole`), or occurs in it bounded on both
        sides by the field's ends or by a character that is not a letter or
        a digit (`term`). The term form is what reaches a synonym such as
        "GLUCOSE (open chain)" from "glucose". Other characters are
        compared exactly.

        Each entry carries the code, the component's name, its release
        status and every field that matched with how it matched. The
        release status is reported and not filtered on here, so a caller
        can say which components were named and set aside.

        The candidate blocks come from `_codes_mentioning` on the longest
        whitespace-free token of the name. Every token of a matching field
        appears verbatim in the file, so the filter loses no match; the
        match itself is decided by reading the three fields with gemmi.

        An empty list means this copy names no component so. It says
        nothing about the archive: a component released after this copy
        was built is absent from it.
        """
        key = _name_key(name)
        if not key:
            raise ValueError("an empty name names no component")
        term = max(key.split(" "), key=len).encode("utf-8")
        out = []
        for code in self._codes_mentioning(term):
            txt = self.block_text(code)
            if not txt:
                continue
            try:
                block = gemmi.cif.read_string(txt).sole_block()
            except Exception:                                 # noqa: BLE001
                continue
            fields = []
            for tag in ("_chem_comp.name", "_chem_comp.pdbx_synonyms"):
                v = block.find_value(tag)
                if v is not None:
                    fields.append((tag, gemmi.cif.as_string(v)))
            for v in block.find_values("_pdbx_chem_comp_synonyms.name"):
                fields.append(("_pdbx_chem_comp_synonyms.name",
                               gemmi.cif.as_string(v)))
            matched = []
            for tag, text in fields:
                if text.strip() in ("", "?", "."):
                    continue
                how = _name_match(key, text,
                                  split=tag == "_chem_comp.pdbx_synonyms")
                if how:
                    matched.append({"field": tag, "text": " ".join(
                        text.split()), "match": how})
            if not matched:
                continue
            nm = block.find_value("_chem_comp.name")
            st = block.find_value("_chem_comp.pdbx_release_status")
            out.append({
                "code": code,
                "name": " ".join(gemmi.cif.as_string(nm).split())
                        if nm is not None else "",
                "release_status": (gemmi.cif.as_string(st).strip().upper()
                                   if st is not None else ""),
                "matched": matched})
        return out


#: The letters folded for a name comparison: A to Z and nothing else, so
#: that the byte filter in `CCD._codes_mentioning`, which folds the same
#: letters, cannot miss a name the comparison accepts.
_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                      "abcdefghijklmnopqrstuvwxyz")


def _name_key(text) -> str:
    """A name as compared: whitespace runs collapsed, A to Z folded."""
    return " ".join(str(text or "").split()).translate(_FOLD)


def _name_match(key: str, text: str, split: bool = False) -> str:
    """`whole`, `term` or empty: how the name `key` matches one field."""
    value = _name_key(text)
    if not value:
        return ""
    parts = [p.strip() for p in value.split(";")] if split else [value]
    if key in parts or key == value:
        return "whole"
    i = value.find(key)
    while i != -1:
        before = value[i - 1] if i > 0 else ""
        after = value[i + len(key)] if i + len(key) < len(value) else ""
        if not before.isalnum() and not after.isalnum():
            return "term"
        i = value.find(key, i + 1)
    return ""


_SHARED: CCD | None = None


def shared(path: str | None = None) -> CCD:
    """One indexed CCD per process. The index costs 1.5 s to build once."""
    global _SHARED
    if _SHARED is None or path is not None:
        _SHARED = CCD(path)
    return _SHARED


def _monomer_library_rule() -> str | None:
    """The rule `geometry.library.chosen` applied, or None."""
    from ..geometry import library as _library
    try:
        return _library.chosen().get("rule")
    except _library.LibraryUnavailable:
        return None


def available() -> dict:
    """What reference chemistry this machine has. For --doctor."""
    ccd = find_ccd()
    mon = find_monomer_library()
    cands = ccd_candidates()
    out = {
        "ccd_path": str(ccd) if ccd else None,
        "ccd_components": None,
        "ccd_newest_revision": next(
            (c["newest_revision"] for c in cands if c["path"] == ccd), None),
        "ccd_candidates": [
            {"path": str(c["path"]), "components": c["components"],
             "newest_revision": c["newest_revision"],
             "modified": c["mtime"], "chosen": c["path"] == ccd}
            for c in cands],
        "monomer_library": str(mon) if mon else None,
        "monomer_library_selected_as": _monomer_library_rule(),
        "rdkit": False,
    }
    try:
        import rdkit                                       # noqa: F401
        out["rdkit"] = True
    except Exception:
        pass
    if ccd:
        try:
            out["ccd_components"] = len(shared())
        except Exception:
            pass
    out["ccd_build_date"] = build_date(ccd) if ccd else None

    # The choice is verified rather than assumed from the rule that made it.
    #
    # There are two independent reasons to warn, and the second does not
    # depend on the first. A comparison between local copies is the stronger
    # evidence, being a measured deficit, but it applies only to a machine
    # holding more than one dictionary: with a single candidate the chosen
    # copy is the fullest, so the comparison is satisfied by construction and
    # says nothing. One dictionary is the ordinary configuration, so the
    # comparison alone would leave the commonest machine with no guard
    # against a false "not in the CCD" BLOCKER. A copy's own age is
    # measurable from that one file, which is what the age test uses.
    msgs = []
    if cands and out["ccd_components"]:
        best = max(c["components"] for c in cands)
        if out["ccd_components"] < best:
            msgs.append(
                f"the dictionary in use defines {out['ccd_components']} "
                f"components and another copy on this machine defines {best}. "
                f"A component released since the one in use was built will be "
                f"reported as absent from the CCD, which is a BLOCKER. Set "
                f"$DEPVERDICT_CCD to the fuller copy.")
    bd = out["ccd_build_date"]
    if bd is not None:
        if bd["source"] == "newest_component_revision" \
                and bd["days_old"] is not None:
            if bd["days_old"] > _CCD_STALE_DAYS:
                msgs.append(
                    f"the dictionary in use is at least {bd['days_old']} days "
                    f"old by its own content: it defines "
                    f"{out['ccd_components']} components and holds nothing "
                    f"revised after {bd['date']}. The archive releases "
                    f"components weekly, so a code released after "
                    f"{bd['date']} is absent from this copy and is reported "
                    f"as a BLOCKER, \"not in the Chemical Component "
                    f"Dictionary\". That date bounds this copy's age; it is "
                    f"not proof that any particular code does or does not "
                    f"exist in the archive. Refresh the copy with "
                    f"{fetch_command(refresh=True)} and re-run before "
                    f"treating such a finding as a blocker.")
        else:
            # An age that could not be read is not a young age. The filesystem
            # time is reset by copying, so it cannot distinguish a fresh
            # download from a decade-old snapshot unpacked this morning.
            msgs.append(
                f"the age of the dictionary in use is UNESTABLISHED, so "
                f"whether it is current is unmeasured rather than confirmed: "
                f"{bd['text']} A code absent from this copy is reported as a "
                f"BLOCKER, \"not in the Chemical Component Dictionary\", and "
                f"that verdict cannot be read without the date it rests on. "
                f"Refresh the copy with {fetch_command(refresh=True)}.")
    if msgs:
        out["ccd_staleness_warning"] = " ".join(msgs)
    out["ccd_selection_warning"] = selection_warning(ccd) if ccd else None
    out["ccd_fetch_command"] = fetch_command()
    return out


def selection_warning(path=None) -> str | None:
    """Why the dictionary in use needs attention when this package chose
    it, or None.

    `find_ccd` takes the fullest copy on the machine when none is named in
    $DEPVERDICT_CCD. On a new installation with CCP4 that is CCP4's bundled
    snapshot, whose age is its release's, and every check then reads it
    without being told. This returns a warning, naming the copy, its age by
    content and `fetch_command()`, where the copy was chosen by that search
    and holds nothing revised in the last `_CCD_STALE_DAYS` days, or carries
    no revision date. `path` is the copy in use, `find_ccd()` by default.

    ON NOTHING: a copy named in $DEPVERDICT_CCD (the user chose it; its age is
    still reported by `available` and by the checks that read it), a copy
    revised within the bar, and no copy at all return None.
    """
    if os.environ.get("DEPVERDICT_CCD", "").strip():
        return None
    p = pathlib.Path(path) if path else find_ccd()
    if p is None:
        return None
    bd = build_date(p)
    if bd["source"] == "newest_component_revision" \
            and bd["days_old"] is not None:
        if bd["days_old"] <= _CCD_STALE_DAYS:
            return None
        age = (f"at least {bd['days_old']} days old by its own content "
               f"(nothing in it was revised after {bd['date']})")
    else:
        age = "of an age its content does not establish"
    return (f"the Chemical Component Dictionary in use, {p}, was chosen by "
            f"this package's search because no copy was named, and it is "
            f"{age}. A component released since is absent from it and is "
            f"reported as not in the dictionary. Fetch the current copy "
            f"with: {fetch_command()} (about 113 MB of public reference data "
            f"from the wwPDB; nothing of yours is sent), or name a current "
            f"copy in $DEPVERDICT_CCD.")
