# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Assembling a package to hand to a depositor, with the checks on the path.

`build` calls `check_before_delivery` before it writes anything, so the
checks cannot be skipped, and a failed check refuses the package rather
than warning.

A package is refused on:

  - an input that is wrong for a deposition, or a required input that is
    missing, as `depverdict.inputs.inspect` reports them;
  - any BLOCKER from the deposition checks that the caller has not
    accepted with a reason. These include the format family: a coordinate
    file carrying a split `_chem_comp`, which the deposition system
    refuses on upload, is reported by `format.duplicate_category` with
    the category and the block named;
  - any standard-geometry outlier at or past the archive's own bar, which
    `diagnose.archive_geometry` measures locally in about a minute where
    Phenix is available, and any row of that measurement that could not
    be parsed;
  - an input whose digest changed while it was being read;
  - a declared intended component that is in neither the deposited model
    nor this one.

Scope. Nothing is corrected, and whether the model is scientifically
right is not decided. A pass establishes that the deposition checks raise
no unaccepted blocker, that the standard geometry, where it was assessed,
is within the archive's own bar, and that what was checked is recorded in
the manifest beside the files. Not assessed: a component removed from an
occupied site, which `diagnose.omit_site` assesses separately.

A check that could not run is not a pass and is listed under
`not_assessed`. Where the geometry could not be assessed,
`require_geometry` decides whether that refuses the package. It defaults
to refusing, so that the coverage of a package can be read from its
manifest.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import zipfile

from . import phenix
from .checks.registry import BLOCKER
from .diagnose import archive_geometry


class DeliveryRefused(Exception):
    """Raised where a package fails a check. `manifest` carries the
    refusals and everything else that was recorded."""

    def __init__(self, message: str, manifest: dict):
        super().__init__(message)
        self.manifest = manifest


def _digest(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def check_before_delivery(model: str, *, structure_factors: str = "",
                          restraint_dictionary: str = "",
                          notes: list | None = None,
                          require_geometry: bool = True,
                          accept_blockers: dict | None = None,
                          deposited_model: str = "",
                          intended_component: str = "",
                          maps_path: str = "",
                          unmerged: str = "",
                          refinement_script: str = "",
                          maps_model: str = "",
                          declined_inputs: tuple = (),
                          timeout: int = 1800) -> dict:
    """Everything that must hold before a package is built. Raises if not.

    Returns the manifest on success: the record of what was checked and
    what it found. `build` writes it into the package, so the coverage
    travels with the files.

    `accept_blockers` is `{key: reason}`, where a key is a check name
    or `check@<site>`. A bare name accepts every finding that check
    raised; the qualified form accepts only those whose location
    contains the site text, so two flagged residues under one check can
    be decided separately. An acceptance matching nothing is refused.

    Acceptance is for a finding the depositor resolves outside the
    coordinate file. The clearest case is `entity.seqres_present`: the
    sequence is entered in the deposition session and is absent from the
    deposited coordinate file too, so refusing on it would refuse every
    file of this kind.

    An accepted blocker is recorded in the manifest with its reason, under
    `accepted_blockers`, and the manifest travels inside the package. A
    reason is required: an entry with an empty reason raises `ValueError`,
    so that every acceptance in a manifest can be reviewed.
    """
    accept = dict(accept_blockers or {})
    for name, why in accept.items():
        if not str(why).strip():
            raise ValueError(
                f"accept_blockers[{name!r}] has no reason. An exception "
                f"without a stated reason cannot be reviewed, so it is "
                f"refused rather than recorded.")
    # A key may name a site. `check@<site>` accepts only the findings
    # whose `where` contains that text, and a bare `check` accepts every
    # finding it raised. A depositor retaining one flagged site and
    # correcting another can therefore accept one of the two, and the
    # manifest records which.
    _accept_sites: dict = {}
    for _k in list(accept):
        _chk, _sep, _site = _k.partition("@")
        _accept_sites.setdefault(_chk.strip(), []).append(
            (_site.strip() if _sep else None, accept[_k], _k))
    model_p = pathlib.Path(model)
    if not model_p.is_file():
        raise FileNotFoundError(model)

    manifest: dict = {
        "model": str(model_p),
        "model_sha256_16": _digest(model_p),
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "refusals": [],
        "not_assessed": [],
    }

    # ---- the inputs, before any check runs ----------------------------
    #
    # The supplied files are inspected first, because a check run on the
    # wrong file answers a different question. A defect in an input is a
    # refusal, and so is a missing input that a deposition requires.
    #
    # A missing input that can be declined is listed under
    # `not_assessed`, and one the caller has declined is recorded there
    # as waived.
    from . import inputs as _inputs
    _in = _inputs.inspect(
        str(model_p), purpose="deposit",
        structure_factors=structure_factors or "",
        maps=maps_path or "", unmerged=unmerged or "",
        refinement_script=refinement_script or "",
        maps_model=maps_model or "",
        declined=tuple(declined_inputs or ()))
    manifest["inputs"] = _in
    for _p in _in.get("problems", []):
        manifest["refusals"].append(
            f"input: {_p['what']}. {_p.get('ask', '')}")
    for _m in _in.get("missing", []):
        if _m.get("declinable"):
            manifest["not_assessed"].append(
                f"input: {_m['what']} was not supplied. {_m['ask']} "
                f"Decline it explicitly if you will supply it yourself.")
        else:
            manifest["refusals"].append(
                f"input: {_m['what']} is required to deposit. "
                f"{_m['ask']}")
    for _w in _in.get("waived", []):
        manifest["not_assessed"].append(
            f"input: {_w['what']} was asked for and WAIVED by the "
            f"caller, who will supply it themselves. Nothing here "
            f"checked it.")

    # ---- changes outside the declared work ----------------------------
    #
    # The comparison is against the deposited model, not against the
    # previous iteration: a comparison with the last iteration cannot
    # see a change made before it.
    if deposited_model:
        from .refine import unintended as _un
        try:
            _u = _un.compare(deposited_model, str(model_p),
                             intended=intended_component or None)
            manifest["unintended_change"] = _u
            manifest["unintended_change_summary"] = _un.summarise(_u)
            if _u.get("intended_component_absent"):
                manifest["refusals"].append(
                    f"the declared component "
                    f"{intended_component!r} is in neither the deposited "
                    f"model nor this one, so nothing was separated and "
                    f"the change counts describe the whole model")
        except Exception as _e:                               # noqa: BLE001
            # NOT A PASS. A comparison that could not run establishes
            # nothing, so it is listed under `not_assessed`.
            manifest["not_assessed"].append(
                f"unintended change: the comparison against "
                f"{deposited_model} could not run ({_e})")
    else:
        manifest["not_assessed"].append(
            "unintended change: no deposited model was supplied, so what "
            "this package altered outside its declared work was NOT "
            "checked. Pass --deposited-model to compare against the "
            "archive's own coordinates.")

    # ---- 1. the deposition checks, which include the format family -----
    from .run import run as _run
    dep = _run(str(model_p), structure_factors or "", notes or [],
               restraint_dictionaries=(
                   [restraint_dictionary] if restraint_dictionary
                   else None))
    blockers = [f for f in dep["findings"] if f["severity"] == BLOCKER]
    manifest["deposition_checks"] = {
        "counts": dep["counts"],
        "inputs_intact": dep["inputs_intact"],
        "blockers": [{"check": f["check"], "summary": f["summary"]}
                     for f in blockers],
    }
    if not dep["inputs_intact"]:
        manifest["refusals"].append(
            "an input's digest changed while it was being read, so what was "
            "checked is not what would be delivered")
    manifest["accepted_blockers"] = []
    _used = set()
    for f in blockers:
        _rows = _accept_sites.get(f["check"], [])
        _where = str(f.get("where") or "")
        _hit = None
        for _site, _why, _key in _rows:
            if _site is None or _site in _where:
                _hit = (_site, _why, _key)
                break
        if _hit is not None:
            _site, _why, _key = _hit
            _used.add(_key)
            manifest["accepted_blockers"].append({
                "check": f["check"], "summary": f["summary"],
                "site": _where or None,
                "accepted_for": ("this site only" if _site
                                 else "every finding this check raised"),
                "accepted_because": _why})
            continue
        manifest["refusals"].append(f"{f['check']}: {f['summary']}")

    # An acceptance that applies to none of the blockers raises, so a
    # mistyped site is reported to the caller as such, rather than as a
    # refusal on the finding the acceptance was meant for.
    _unused = sorted(set(accept) - _used)
    if _unused:
        raise ValueError(
            "these acceptances matched no blocking finding, so each "
            "records a decision about something that was not raised: "
            + ", ".join(repr(u) for u in _unused)
            + ". Check the site text against the finding's location, or "
              "drop the acceptance.")

    # ---- 2. standard geometry against the archive's own targets --------
    env = phenix.describe()
    manifest["phenix"] = {"usable": env.get("usable"),
                          "version": env.get("version"),
                          "root": env.get("root")}
    if env.get("usable"):
        geo = archive_geometry.assess(
            str(model_p), restraint_dictionary, timeout=timeout)
        # `assess()` returns `above_bar` as the list of rows and
        # `near_bar` as the sigma bar (4.0, the module's NEAR_BAR). The
        # manifest carries the two bars under the producer's names,
        # `bar` and `near_bar`, and the two row counts as `n_above_bar`
        # and `n_near_bar`, the names `depverdict.orchestrate.state` uses,
        # so that a count and a bar never share a key.
        manifest["archive_geometry"] = {
            "state": geo.get("state"),
            "bar": geo.get("bar"),
            "near_bar": geo.get("near_bar"),
            "n_above_bar": len(geo.get("above_bar", [])),
            "n_near_bar": len(geo.get("near_bar_rows", [])),
            "clashscore": geo.get("clashscore"),
            "rotamer_outliers": geo.get("rotamer_outliers"),
            "molprobity_score": geo.get("molprobity_score"),
            "rows_unparsed": geo.get("rows_unparsed"),
            "why": geo.get("why"),
        }
        # An unparsed row gives the state `not_assessed`, which the
        # branch below handles. It is also recorded as a refusal of its
        # own, whatever `require_geometry` says, so that the manifest
        # states the reason.
        if geo.get("rows_unparsed"):
            manifest["refusals"].append(
                f"{geo['rows_unparsed']} row(s) of the geometry "
                f"instrument's output could not be parsed, so an outlier "
                f"may have been missed")
        if geo.get("state") == "outliers":
            for row in geo["above_bar"]:
                manifest["refusals"].append(
                    f"standard geometry: {row['chain']}/{row['resname']}"
                    f"{row['resnum']} {'-'.join(row['atoms'])} at "
                    f"{row['sigmas']:.1f} sigma, past the archive's bar of "
                    f"{archive_geometry.ARCHIVE_BAR}")
        elif geo.get("state") != "clean":
            manifest["not_assessed"].append(
                f"standard geometry: {geo.get('why')}")
            if require_geometry:
                manifest["refusals"].append(
                    "standard geometry could not be assessed, and a check "
                    "that did not run is not a pass. Pass "
                    "`require_geometry=False` to deliver anyway, and the "
                    "manifest will record that the coverage is absent")
    else:
        manifest["not_assessed"].append(f"standard geometry: {env.get('why')}")
        if require_geometry:
            manifest["refusals"].append(
                "Phenix was not located, so the archive's own geometry "
                "targets could not be applied. CCP4's "
                "molprobity.mp_validate_bonds is NOT a substitute")

    manifest["what_this_does_not_establish"] = [
        "that the model is scientifically right: no check here decides that",
        "that the wwPDB will agree, which only its own run settles",
        "anything about a component removal, which "
        "`depverdict.diagnose.omit_site` must be called on separately with "
        "the map of a model that no longer contains it",
    ]

    if manifest["refusals"]:
        raise DeliveryRefused(
            f"{len(manifest['refusals'])} refusal(s): "
            + "; ".join(manifest["refusals"][:4]), manifest)
    return manifest


def build(model: str, out_zip: str, *, structure_factors: str = "",
          restraint_dictionary: str = "", what_changed: str = "",
          notes: list | None = None, require_geometry: bool = True,
          accept_blockers: dict | None = None,
          extra_files: dict | None = None,
          require_conformance: bool = False) -> dict:
    """Check, then assemble. The check always runs, before anything is
    written.

    `what_changed` is the prose a depositor reads. It is written into the
    package beside the manifest, so the claims and the measurements that
    back them travel together.
    """
    manifest = check_before_delivery(
        model, structure_factors=structure_factors,
        restraint_dictionary=restraint_dictionary, notes=notes,
        require_geometry=require_geometry,
        accept_blockers=accept_blockers)

    out = pathlib.Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    # One member name, one source. Members are keyed on basename, so two
    # files with one name in different directories would collide, and a
    # restraint dictionary carrying the model's file name would take the
    # model's place in the package. A collision is refused rather than
    # resolved, because which file the caller meant to send cannot be
    # determined here.
    members: dict = {}

    def _member(name: str, src) -> None:
        src = pathlib.Path(src)
        held = members.get(name)
        if held is not None and str(held) != str(src):
            raise ValueError(
                f"two files would be packaged as {name!r}: {held} and "
                f"{src}. A package carries one file per name, so rename "
                f"one before building and the package will state which "
                f"file is which.")
        members[name] = src

    _member(pathlib.Path(model).name, model)
    if structure_factors:
        _member(pathlib.Path(structure_factors).name, structure_factors)
    if restraint_dictionary:
        _member(pathlib.Path(restraint_dictionary).name,
                restraint_dictionary)
    # The notes the check read travel with the package, so the record
    # and the ZIP describe one set of files.
    for n in (notes or []):
        if pathlib.Path(n).is_file():
            _member(pathlib.Path(n).name, n)
    for name, src in (extra_files or {}).items():
        _member(name, src)

    # Whether the model conforms to the dictionary it will be read with
    # is asked of the authority, `cif-validate` against
    # `mmcif_pdbx.dic`, rather than answered from this package's reading
    # of the format. A reading held here can be stricter than the
    # dictionary, and the dictionary is what the receiving system
    # applies.
    #
    # The answer is reported and not enforced unless the caller asks.
    # `could_not_run` is the usual answer on a machine without the
    # validator, and refusing there would make a package unbuildable for
    # a reason unrelated to the file. With `require_conformance=True`
    # the package is refused on a non-conformant file and on
    # `could_not_run` alike, because an unchecked file is not a
    # conformant one.
    try:
        from . import conformance as _conf
        if require_conformance:
            _conf.must_conform(model)
            manifest["conformance"] = {"conforms": True,
                                       "required_by_caller": True}
        else:
            manifest["conformance"] = dict(_conf.check(model))
            manifest["conformance"]["required_by_caller"] = False
    except RuntimeError:
        raise
    except Exception as exc:                                  # noqa: BLE001
        # NOT A PASS. With no conformance answer, `conforms` is None and
        # the reason is recorded.
        manifest["conformance"] = {
            "conforms": None,
            "could_not_run": str(exc),
            "required_by_caller": bool(require_conformance),
            "what_this_does_not_say": (
                "that the file conforms. Nothing was asked")}

    manifest["files"] = {}
    for name, src in members.items():
        if not src.is_file():
            raise FileNotFoundError(src)
        manifest["files"][name] = {"sha256_16": _digest(src),
                                   "bytes": src.stat().st_size,
                                   "from": str(src)}

    # The packaged model is asserted to be the checked model. The digest
    # of what was checked is in the manifest and the digest of every
    # member is computed above; comparing the two catches a name
    # collision and a model rewritten between the check and the build.
    _model_member = pathlib.Path(model).name
    if (manifest["files"][_model_member]["sha256_16"]
            != manifest["model_sha256_16"]):
        raise ValueError(
            f"the file packaged as {_model_member!r} is not the model "
            f"that was checked: "
            f"{manifest['files'][_model_member]['sha256_16']} against "
            f"{manifest['model_sha256_16']}. Nothing was written.")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in members.items():
            z.write(src, name)
        if what_changed:
            z.writestr("WHAT_CHANGED.txt", what_changed)
        z.writestr("CHECKED_BEFORE_SENDING.json",
                   json.dumps(manifest, indent=2, default=str) + "\n")
    manifest["package"] = str(out)
    manifest["package_sha256_16"] = _digest(out)
    return manifest
