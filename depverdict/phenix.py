# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Finding and running Phenix, which carries the archive's geometry standard.

This is separate from `depverdict.ccp4` because the two installations ship
different checks under one name. The wwPDB validation report declares
`molprobity 4-5-2 with Phenix2.2` for its `bond-outlier` and
`angle-outlier` rows. CCP4 ships a `molprobity.mp_validate_bonds` whose
targets come from the CCP4 monomer library instead, and on a model the
archive flags at `7.5` sigma it reports no outlier at all at its own `4`
sigma cutoff. The CCP4 program is a different check, not a weaker version
of the archive's, and a caller that reaches for whichever `molprobity.*`
is first on PATH gets whichever of the two the shell finds.

So this module finds the Phenix one specifically, and a verdict that
needs it says so rather than falling back.

Phenix provides two things the CCP4 path does not:

  - restraint targets that match the archive's. Phenix's ideal for
    `THR CA-CB-OG1` is `109.600`, which is what the report validates
    against; the CCP4 monomer library says `105.245`.
  - `cdl=True`, the conformation-dependent library, which gives the
    backbone targets that vary with backbone conformation. The archive
    uses them: one report carries `GLN C-CA-CB` at both `110.630` and
    `110.080` for two instances of the same angle. No fixed library value
    can match that and REFMAC has no option for it.
"""
from __future__ import annotations

import os
import pathlib
import shutil

from . import process_tree

#: Programs that only exist in a Phenix installation, used to locate one.
PHENIX_ONLY = ("phenix.refine", "phenix.version", "phenix.model_statistics")

#: The setup script, by the names Phenix has used.
SETUP_NAMES = ("phenix_env.sh", "phenix_env")

#: Where a Phenix install is looked for when nothing on PATH names it.
CANDIDATE_GLOBS = ("/opt/xtal/phenix-*", "/opt/phenix-*", "/usr/local/phenix-*",
                   str(pathlib.Path.home() / "phenix-*"))


class PhenixNotFound(RuntimeError):
    """Raised where a verdict requires Phenix and none was located."""
    #: Phenix serves only the routes that call it (`depverdict.refusal`).
    scope = "ROUTE"


def root() -> pathlib.Path | None:
    """The Phenix installation, found without assuming where it is."""
    env = os.environ.get("PHENIX")
    if env and pathlib.Path(env).is_dir():
        return pathlib.Path(env)
    for prog in PHENIX_ONLY:
        w = shutil.which(prog)
        if w:
            # .../phenix_bin/phenix.refine -> the installation root
            return pathlib.Path(w).resolve().parent.parent
    import glob
    for pattern in CANDIDATE_GLOBS:
        for c in sorted(glob.glob(pattern), reverse=True):
            q = pathlib.Path(c)
            if any((q / n).is_file() for n in SETUP_NAMES):
                return q
    return None


def setup_script() -> pathlib.Path | None:
    r = root()
    if r is None:
        return None
    for n in SETUP_NAMES:
        p = r / n
        if p.is_file():
            return p
    return None


def already_sourced() -> bool:
    """Is Phenix on PATH right now?

    Checked by locating a Phenix-only program rather than by reading an
    environment variable, because `PHENIX` can be exported by hand while
    the binaries are still absent from PATH.
    """
    return shutil.which("phenix.version") is not None


def version() -> str | None:
    """Phenix's own version string, or None where it cannot be asked."""
    r = run(["phenix.version"], timeout=120)
    if r is None or r[0].returncode != 0:
        return None
    for line in (r[0].stdout or "").splitlines():
        if line.strip().startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def run(argv: list, timeout: int = 3600, cwd: str | None = None) -> tuple | None:
    """Run a Phenix program. Returns (CompletedProcess, how) or None.

    `how` is "subshell" when the setup script had to be sourced and
    "direct" when Phenix was already on PATH, so a failure can be
    attributed rather than guessed at. None is returned where no
    installation was located, which is NOT A PASS: the caller must raise
    or report `not_assessed`, never carry on as though the check ran.

    At `timeout`, capped by `$DEPVERDICT_PROGRAM_TIME_LIMIT` where that is
    set, the program and every process it started are ended
    (`depverdict.process_tree`), not only the shell that entered Phenix,
    and `subprocess.TimeoutExpired` is raised.
    """
    if already_sourced():
        return (process_tree.run(argv,
                                 timeout=process_tree.time_limit(timeout),
                                 cwd=cwd), "direct")
    s = setup_script()
    if s is None:
        return None
    # `set +u` around the sourcing: these setup scripts reference unset
    # variables, and a shell that treats that as an error exits before
    # the program runs, which looks like the program failing.
    quoted = " ".join(_shq(a) for a in argv)
    script = f"set +u\n. {_shq(str(s))}\nset -u\n{quoted}\n"
    return (process_tree.run(["bash", "-c", script],
                             timeout=process_tree.time_limit(timeout),
                             cwd=cwd), "subshell")


def _shq(s: str) -> str:
    import shlex
    return shlex.quote(s)


def describe() -> dict:
    """What is available, for a doctor line. Reports absence as absence."""
    r = root()
    out = {"root": str(r) if r else None,
           "setup_script": str(setup_script() or "") or None,
           "already_sourced": already_sourced()}
    if r is None:
        out["usable"] = False
        out["why"] = ("no Phenix installation was located, so the archive's "
                      "own standard-geometry targets cannot be applied here. "
                      "CCP4's molprobity.mp_validate_bonds is NOT a "
                      "substitute: it reads the refinement library's targets "
                      "and reports no outlier on models the archive flags "
                      "above 7 sigma.")
        return out
    v = version()
    out["version"] = v
    out["usable"] = v is not None
    if v is None:
        out["why"] = (f"an installation was found at {r} but phenix.version "
                      f"could not be run, so nothing is established about "
                      f"what it would report")
    return out
