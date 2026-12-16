# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Obtain a wwPDB validation report for a model that is not yet deposited.

Every other reader in this package takes a report as a local file. This
module obtains one, which means **sending the model, and optionally the
structure factors and a map, to the wwPDB validation server**. That is a
network transfer of coordinates that have not been released.

The transfer is refused unless the caller declares it. The consent
argument has no default that proceeds: a call that does not set it raises
`UploadRefused` and nothing leaves the machine. The refusal carries the
exact flag that permits the transfer, so the message states what the
caller is being asked to agree to.

What the server is sent:

- the model, always, because the report is about the model
- the structure factors, only when supplied, because a report without
  them carries no real-space or data-related metrics
- a map, only when supplied
- nothing else: no file this package holds for any other reason, and no
  caller-chosen name.

File names. The name is part of the request, so it is replaced. The
uploader splits the basename off the path it is given and puts it in the
multipart body, beside an MD5 checksum of the contents, and a model file
named after the construct would carry that name to the service. Each
input is therefore copied to a fixed basename inside the per-request work
directory and the copy is what the program is given. What accompanies the
contents is `model.cif`, `sf.cif` or `maps.<format>` and the checksum, and
nothing a caller chose. The directory above them does not travel. The
cost is one local copy of each input, kept in the work directory inside
the output directory.

A caller who cannot accept the transfer still has the whole offline
package: supply a report obtained by hand through the standalone service
and every downstream reader behaves identically. The report this module
returns is the same artefact.

Rate: the underlying program polls the server while it waits, and its
own source warns about load. `ping_frequency` is left at the program's
default rather than lowered.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import time
import xml.etree.ElementTree as ET

from . import phenix

#: The argument a caller sets to permit the transfer. Named so that it
#: cannot be set by accident and so that it reads, at the call site, as
#: what it authorises.
CONSENT_ARG = "i_am_sending_this_to_wwpdb"

#: The program that performs the transfer. Its own description is
#: "Send model and (optionally) data to wwPDB server and retrieve
#: validation report", and it takes mmCIF only for both model and data.
PROGRAM = "phenix.get_pdb_validation_report"


#: The basename each role is uploaded under. `what_would_be_sent` and
#: `fetch` both read this, so the preview a caller consents to names the
#: same thing the request carries.
UPLOAD_BASENAME = {"model": "model.cif", "structure_factors": "sf.cif"}

#: Format suffixes a map file keeps, as a closed list. The suffix is a
#: format marker rather than a name, and drawing it from a list rather
#: than from the input means an unusual suffix cannot carry text of the
#: caller's choosing into the request.
MAP_SUFFIXES = (".mtz", ".ccp4", ".map", ".mrc", ".cif")

#: What a neutral basename looks like, for a control to assert against.
NEUTRAL_BASENAME = re.compile(r"^(?:model\.cif|sf\.cif|maps(?:"
                              + "|".join(re.escape(x) for x in MAP_SUFFIXES)
                              + r"))$")


def upload_basename(role: str, path: str) -> str:
    """The fixed basename `role` is uploaded under.

    A map keeps a format suffix from `MAP_SUFFIXES` so the program can
    still tell an MTZ from a CCP4 map; anything else becomes `.map`.
    """
    if role == "maps":
        suffix = pathlib.Path(path).suffix.lower()
        return "maps" + (suffix if suffix in MAP_SUFFIXES else ".map")
    return UPLOAD_BASENAME[role]


class FetchError(RuntimeError):
    """Base for every refusal and failure in this module."""


class UploadRefused(FetchError):
    """The caller did not declare the transfer, so nothing was sent.

    This is the default outcome. It is a refusal rather than a warning
    because a warning printed beside an upload does not restrain the
    upload.
    """


class FetchUnavailable(FetchError):
    """The transfer was declared and could not be attempted.

    Raised where the program is absent, where no Phenix installation
    can be located, or where the server did not answer. **This is not a
    clean result**: nothing was established about the model, and a
    caller must report `not_assessed` rather than treating the absence
    of a report as the absence of findings.
    """


class InputNotAccepted(FetchError):
    """An input exists but the service will not take it in this form.

    Both the model and the structure factors must be mmCIF. A PDB-format
    model is refused here rather than at the server, so the refusal
    names the file and the reason instead of arriving as a remote error.
    """


def _is_mmcif(path: pathlib.Path) -> bool:
    """Decide the format from the content, not from the extension.

    A file named `.cif` that holds PDB-format ATOM records would be
    accepted by an extension test and refused by the server, so the
    first data-bearing line decides.
    """
    try:
        with path.open("r", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("data_") or s.startswith("loop_") \
                        or s.startswith("_"):
                    return True
                if re.match(r"^(ATOM|HETATM|HEADER|CRYST1|REMARK|TITLE)", s):
                    return False
                return False
    except OSError as exc:
        raise InputNotAccepted(f"{path}: could not be read: {exc}") from exc
    return False


def prepare_inputs(model, structure_factors=None, out_dir=None) -> dict:
    """Convert a PDB model and an MTZ so the service will accept them.

    The service takes mmCIF only, for both. Without the data it still
    issues a report, and that report carries no data-related metrics,
    so `DCC_R` and `DCC_Rfree` come back empty. Those are the two
    measures this package holds out of the target selection to carry
    a comparison, the other four being steered by the first report,
    so a comparison fetched without the data has no metric that can
    show benefit.

    Returns the paths to send and a note per conversion. The caller is
    expected to report the notes: a report obtained on a converted
    model is a report about a file the depositor does not hold.
    """
    from . import convert as _c
    out = {"model": str(model), "structure_factors":
           str(structure_factors) if structure_factors else None,
           "notes": []}
    m = _c.to_mmcif(model, out_dir=out_dir)
    if m.get("converted"):
        out["model"] = m["path"]
        out["notes"].append(m["note"])
    if structure_factors:
        sf = _c.reflections_to_mmcif(structure_factors, out_dir=out_dir)
        if sf.get("converted"):
            out["structure_factors"] = sf["path"]
            out["notes"].append(sf["note"])
    return out


def _check_inputs(model: pathlib.Path,
                  structure_factors: pathlib.Path | None,
                  maps: pathlib.Path | None) -> None:
    if not model.is_file():
        raise InputNotAccepted(f"{model}: no such file")
    if not _is_mmcif(model):
        raise InputNotAccepted(
            f"{model}: the validation service takes mmCIF only, and this "
            f"file's first data-bearing line is not mmCIF. Convert it "
            f"first; a PDB-format model is refused by the service.")
    if structure_factors is not None:
        if not structure_factors.is_file():
            raise InputNotAccepted(f"{structure_factors}: no such file")
        if not _is_mmcif(structure_factors):
            raise InputNotAccepted(
                f"{structure_factors}: structure factors must be mmCIF "
                f"for this service. An MTZ is not accepted; convert it "
                f"or omit it, in which case the report will carry no "
                f"data-related metrics.")
    if maps is not None and not maps.is_file():
        raise InputNotAccepted(f"{maps}: no such file")


def what_would_be_sent(model: str,
                       structure_factors: str = "",
                       maps: str = "") -> dict:
    """Name every file that a fetch would transfer, without transferring.

    Callable without consent: it shows a caller what they are being
    asked to permit before they permit it. Nothing here opens a
    connection.
    """
    out = {"model": str(pathlib.Path(model).resolve()),
           "structure_factors": None, "maps": None,
           "destination": "the wwPDB validation service, via "
                          f"{PROGRAM}",
           "consent_argument": CONSENT_ARG}
    if structure_factors:
        out["structure_factors"] = str(
            pathlib.Path(structure_factors).resolve())
    if maps:
        out["maps"] = str(pathlib.Path(maps).resolve())
    sent = [v for k, v in out.items()
            if k in ("model", "structure_factors", "maps") and v]
    out["file_count"] = len(sent)
    # The paths above are local and are what the caller recognises. What
    # the request carries is the basename beside each one. Both are
    # shown: the local path alone would suggest that the local name
    # travels, and the neutral name alone would not say which file it
    # stands for.
    out["transmitted_as"] = {
        k: upload_basename(k, out[k])
        for k in ("model", "structure_factors", "maps") if out[k]}
    out["note"] = (
        "these are unreleased coordinates unless the entry is already "
        "public. No other file this package holds is sent. Each input is "
        "copied to the fixed basename under `transmitted_as` inside the "
        "per-request work directory, and that copy is what the uploader "
        "opens, so no directory and no caller-chosen file name leaves "
        "the machine. What accompanies the contents is that fixed "
        "basename and an MD5 checksum of the contents, both of which the "
        "uploader puts in the request. Before the request is made, the "
        "content of each text copy is read for the home directory and "
        "for the directory of each input, and the request is refused if "
        "either is found.")
    return out


def available() -> dict:
    """Whether a fetch could be attempted at all. Absence is named."""
    direct = shutil.which(PROGRAM)
    if direct:
        return {"usable": True, "how": "direct", "program": direct}
    r = phenix.root()
    if r is None:
        return {"usable": False, "how": None,
                "why": ("no Phenix installation was located, so "
                        f"{PROGRAM} cannot be run. A report obtained by "
                        "hand through the standalone service is read by "
                        "every other reader in this package and is the "
                        "same artefact.")}
    cand = r / "bin" / PROGRAM
    if cand.exists():
        return {"usable": True, "how": "subshell", "program": str(cand)}
    return {"usable": False, "how": None,
            "why": (f"a Phenix installation was located at {r} but "
                    f"{PROGRAM} is not in its bin directory, so this "
                    f"build does not ship the fetcher.")}


def _find_output(out_dir: pathlib.Path, after: float) -> tuple:
    """The XML this run produced, and the PDF beside it if there is one.

    `after` is the wall-clock time the request started. A file older
    than that was written by something else and is not returned. In a
    reused directory that already holds an XML, a subprocess that
    failed and wrote nothing would otherwise yield the earlier run's
    report as this run's result.

    Returning nothing is not a pass: the caller raises
    `FetchUnavailable` rather than treating an old file as a verdict
    about the model it just sent.
    """
    # A tolerance, because a filesystem's clock is coarser than
    # `time.time()`. FAT and some Windows configurations stamp to two
    # seconds, so a file written moments after the request started can
    # carry an mtime fractionally before it, and a strict `>=` would
    # then report that nothing was produced.
    #
    # The tolerance does not weaken the guard, which refuses a report
    # left by an earlier run: an earlier run is separated by the time a
    # request takes rather than by two seconds.
    GRANULARITY = 2.0

    def _mine(paths):
        out = [q for q in paths
               if q.stat().st_mtime >= after - GRANULARITY]
        return sorted(out, key=lambda q: q.stat().st_mtime)[-1:] or []

    xmls = _mine(out_dir.glob("*.xml"))
    pdfs = _mine(out_dir.glob("*.pdf"))
    return (xmls[0] if xmls else None, pdfs[0] if pdfs else None)


def local_names_in(staged: dict, sources: dict) -> list:
    """Lines of a staged upload copy whose content carries a local path.

    Staging gives each copy a fixed basename, which covers the file's
    name. This reads the content, where a program that records its
    source may have written a path: a refinement or conversion program
    commonly names its input file in a comment or a software record.

    The names looked for are the user's home directory and the directory
    of each input. Each hit is returned as the role of the copy, the line
    number and the name found, up to 20 hits.

    Scope: text copies with the suffix `.cif`. A path outside the home
    directory and the input directories, a bare project or construct
    name with no directory, and a binary copy (an MTZ or a map) are not
    examined.

    ON NOTHING: with nothing staged the result is an empty list. The
    caller reaches this only after staging, so an empty list there means
    the staged text copies were read and none carried such a name.
    """
    import os
    needles = set()
    home = os.path.expanduser("~")
    if home and len(home) > 3:
        needles.add(home)
    for src in (sources or {}).values():
        if src is not None:
            directory = str(pathlib.Path(src).resolve().parent)
            if len(directory) > 3:
                needles.add(directory)
    found = []
    for role, path in (staged or {}).items():
        p = pathlib.Path(path)
        if p.suffix.lower() != ".cif":
            continue
        with p.open("r", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                hit = next((x for x in sorted(needles) if x in line), None)
                if hit:
                    found.append({"role": role, "line": n, "carries": hit})
                    if len(found) >= 20:
                        return found
    return found


def fetch(model: str,
          out_dir: str,
          structure_factors: str = "",
          maps: str = "",
          timeout: int = 900,
          **kwargs) -> dict:
    """Send the model to the wwPDB validation service and return its report.

    The transfer happens only when `i_am_sending_this_to_wwpdb=True` is
    passed. Anything else, including omitting it, raises `UploadRefused`
    before any file is opened for transfer.

    Returns a dict carrying the XML path, the PDF path where one was
    produced, what was sent, and the provenance of the run. Raises
    `FetchUnavailable` where the transfer was permitted and could not be
    carried out, which is not a clean report.
    """
    # Consent is the literal `True` and nothing else. `bool("no")`,
    # `bool("false")` and `bool("0")` are all True, so a truthiness
    # test would read the string "false" from a configuration file as
    # permission to transfer unpublished coordinates.
    consent = kwargs.pop(CONSENT_ARG, False) is True
    if kwargs:
        raise TypeError(f"unexpected argument(s): {sorted(kwargs)}")

    plan = what_would_be_sent(model, structure_factors, maps)

    if not consent:
        raise UploadRefused(
            f"fetching a validation report sends {plan['file_count']} "
            f"file(s) to the wwPDB validation service, and they are "
            f"unreleased coordinates unless this entry is already "
            f"public. Nothing has been sent. To permit it, pass "
            f"{CONSENT_ARG}=True (CLI: --{CONSENT_ARG.replace('_', '-')}). "
            f"To see exactly what would go, call what_would_be_sent(), "
            f"which opens no connection. To avoid the transfer entirely, "
            f"obtain a report through the standalone service by hand and "
            f"supply it as a file: every reader in this package takes it "
            f"and the artefact is identical.")

    # The inputs are checked before the fetcher is looked for. A
    # PDB-format model is refused whether or not Phenix is installed,
    # so a format error is reported as a format error on a machine
    # without Phenix as well.
    m = pathlib.Path(model).resolve()
    sf = pathlib.Path(structure_factors).resolve() if structure_factors \
        else None
    mp = pathlib.Path(maps).resolve() if maps else None
    _check_inputs(m, sf, mp)

    avail = available()
    if not avail["usable"]:
        raise FetchUnavailable(avail["why"])

    # A fresh directory per request, created only after every refusal
    # has had its chance. A refused call therefore writes nothing, and
    # the directory holds no XML from an earlier run.
    od = pathlib.Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    import tempfile
    work = pathlib.Path(tempfile.mkdtemp(prefix="report_", dir=str(od)))
    started = time.time()

    # The program is given copies under fixed names, never the inputs.
    # The uploader puts the basename of whatever it is handed into the
    # request, so the copy keeps a construct name from travelling to a
    # third-party service, as this module's preview states. Copying
    # rather than linking or moving leaves the input untouched.
    staged = {}
    for role, src in (("model", m), ("structure_factors", sf),
                      ("maps", mp)):
        if src is None:
            continue
        dst = work / upload_basename(role, str(src))
        try:
            shutil.copy2(src, dst)
        except OSError as exc:
            raise FetchUnavailable(
                f"{src} could not be copied to {dst} ({exc}), so the "
                f"request could not be made under a neutral name and "
                f"nothing was sent. Nothing is established about this "
                f"model.") from exc
        staged[role] = dst

    # The content of each staged copy is read before the request is
    # assembled. Renaming a file does not remove a path written inside it.
    leaks = local_names_in(staged, {"model": m, "structure_factors": sf,
                                    "maps": mp})
    if leaks:
        raise InputNotAccepted(
            "nothing was sent. A file about to be uploaded carries a "
            "local path in its content: "
            + "; ".join(f"{x['role']} line {x['line']} carries "
                        f"{x['carries']!r}" for x in leaks[:5])
            + ". Remove those lines, or convert the file again, and "
            "repeat the request.")

    argv = [PROGRAM, str(staged["model"])]
    if "structure_factors" in staged:
        argv.append(str(staged["structure_factors"]))
    if "maps" in staged:
        argv.append(str(staged["maps"]))
    argv += [f"timeout={int(timeout)}", "output_xml=True"]

    try:
        res = phenix.run(argv, timeout=timeout + 120,
                         cwd=str(work))
    except Exception as exc:                       # noqa: BLE001
        raise FetchUnavailable(
            f"{PROGRAM} could not be run: {exc}. Nothing is established "
            f"about this model.") from exc
    if res is None:
        raise FetchUnavailable(
            f"no Phenix installation could be located to run {PROGRAM}. "
            f"Nothing is established about this model.")
    proc, how = res

    # A non-zero exit is a failure, whatever files are present, so the
    # exit status is tested before any XML is looked for.
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-500:] + (proc.stderr or "")[-500:]
        raise FetchUnavailable(
            f"{PROGRAM} exited {proc.returncode}, so no report was "
            f"obtained and nothing is established about this model. "
            f"Output tail:\n{tail}")

    xml, pdf = _find_output(work, started)
    if xml is None:
        tail = (proc.stdout or "")[-700:] + (proc.stderr or "")[-700:]
        raise FetchUnavailable(
            f"{PROGRAM} exited {proc.returncode} and wrote no XML report "
            f"to {work}, so nothing is established about this model. The "
            f"service may have rejected the files or not answered within "
            f"{timeout} s. Output tail:\n{tail}")

    try:
        ET.parse(xml)
    except ET.ParseError as exc:
        raise FetchUnavailable(
            f"{xml} was written but does not parse as XML ({exc}), so it "
            f"cannot be read as a report.") from exc

    return {"report_xml": str(xml),
            "report_pdf": str(pdf) if pdf else None,
            "sent": plan,
            # The basenames the request carried, read from the staged
            # copies rather than from the plan, so the record states
            # what was sent rather than what was planned.
            "uploaded_as": {k: v.name for k, v in staged.items()},
            "program": avail["program"],
            "how": how,
            "returncode": proc.returncode,
            "phenix_version": phenix.version(),
            "consent": True,
            "note": ("the report is the service's own artefact and is "
                     "read by read_validation_report, triage_report, "
                     "diagnose_flags and restrain_from_report without "
                     "modification")}
