#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a measurement ran on, recorded with the measurement.

A benchmark record that names no versions cannot be repeated on purpose: a
reader has no way to install the code it ran against, and a later run that
disagrees cannot be told apart from a change in a dependency. The same holds
for the inputs. A record that names its entries does not say which bytes
were read, and a re-fetched file is not necessarily the file that was
measured.

A stamp therefore carries: the command, the interpreter, the versions of
the libraries and programs reachable at run time, the digest of each source
file the measurement depends on, and the digest of every input file it
read. Paths are recorded relative to the project.

A stamp is the label on a measurement and is not itself one.

    from provenance import stamp
    result["provenance"] = stamp(sources=[...], inputs=[...])
"""
from __future__ import annotations

import hashlib
import pathlib
import platform
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def digest(p) -> str | None:
    p = pathlib.Path(p)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def snapshot(sources) -> dict:
    """Digests of the source files as they are when this is called.

    A stamp written at the end of a long run reads the source from disk at
    that moment, so an edit made while the run was in flight would be
    recorded as the code that produced the result. A caller therefore takes
    this snapshot when the run begins and passes it to `stamp` as
    `source_digests`.
    """
    return {str(pathlib.Path(q).relative_to(ROOT)
                if pathlib.Path(q).is_absolute()
                and str(q).startswith(str(ROOT)) else q): digest(q)
            for q in sources}


def relative(path) -> str:
    """A path as the project sees it, never as this machine does.

    An absolute path in a tracked artefact names its author's home
    directory, which is a personal identifier and resolves nowhere else.
    Inside the project it becomes a project-relative path. Outside it, only
    the last two components are kept (`bin/python3`), which identify an
    interpreter or a tool without naming where it lives.
    """
    q = pathlib.Path(path)
    for cand in (q, q.resolve()):
        try:
            return str(cand.relative_to(ROOT))
        except ValueError:
            continue
    # Outside the project. A home directory is a personal identifier, so
    # only the last two components, which identify the tool, are kept.
    parts = q.resolve().parts
    return str(pathlib.Path(*parts[-2:])) if len(parts) > 1 else q.name


def stamp(sources=(), inputs=(), extra=None, source_digests=None) -> dict:
    """The environment and the files, as data.

    `sources` and `inputs` are paths. A path that does not exist is recorded
    with a digest of None rather than dropped, because a missing input is a
    fact about the run, and it is listed under `inputs_missing` or
    `sources_missing`. `source_digests` is a snapshot taken at the start of
    the run (see `snapshot`); without one the sources are digested when the
    stamp is written, and `source_digests_taken` says which was done.
    `extra` is merged into the stamp.
    """
    sys.path.insert(0, str(ROOT))
    from depverdict import setup_cmd
    env = setup_cmd.doctor_data()
    chem = env.get("reference_chemistry") or {}
    out = {
        "command": " ".join(relative(a) if "/" in a or "\\" in a else a
                            for a in sys.argv),
        "cwd": relative(pathlib.Path.cwd()),
        "interpreter": relative(sys.executable),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": env.get("dependency_versions"),
        "program_versions": env.get("program_versions"),
        # The CCP4 location is a site path and not a home path, and it
        # identifies which installation was used. Kept as given.
        "ccp4_bin": env.get("ccp4_bin"),
        # The dictionary's location is often under a home directory. What
        # identifies it for a reader is its component count and its newest
        # revision, so those are recorded and the path is made relative.
        "reference_chemistry": {
            (k if k != "ccd_path" else "ccd"):
            (relative(chem[k]) if k in ("ccd_path", "monomer_library")
             and isinstance(chem.get(k), str) else chem.get(k))
            # Four keys are copied. `ccd_build_date` is not among them: it
            # is a dict that carries a `path` of its own.
            for k in ("ccd_path", "ccd_components", "ccd_newest_revision",
                      "monomer_library")
            if k in chem},
        # The caller's snapshot is used where one was passed, because a
        # digest read at the end would record an edit made during the run
        # as the code that produced the result.
        "source_digests": (source_digests if source_digests is not None
                           else snapshot(sources)),
        "source_digests_taken": ("at the start of the run"
                                 if source_digests is not None
                                 else "when the stamp was written"),
        "input_digests": {pathlib.Path(p).name: digest(p) for p in inputs},
        "what_this_is": (
            "the label on a measurement, not a measurement. A digest of None "
            "means the file was absent when the stamp was taken."),
    }
    out["inputs_missing"] = sorted(k for k, v in out["input_digests"].items()
                                   if v is None)
    out["sources_missing"] = sorted(k for k, v in out["source_digests"].items()
                                    if v is None)
    if extra:
        out.update(extra)
    return out


def main() -> int:
    import json
    s = stamp(sources=[ROOT / "depverdict" / "ligand" / "density.py"])
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
