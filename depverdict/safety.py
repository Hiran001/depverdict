# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Read-only enforcement.

This tool is pointed at irreplaceable data: a diffraction experiment cannot be
repeated, and a deposition package can represent months of work. The package
therefore never writes inside an input's directory tree, and that is enforced
here rather than left to each check.

Any check that emits a file writes to an explicit output directory the caller
chose. `assert_outside_inputs` refuses that directory if it is an input's
directory, sits beneath one, or contains one, and `safe_destination` resolves
each file name inside it.
"""
from __future__ import annotations
import hashlib, pathlib


class WouldModifyInput(RuntimeError):
    """Raised when an operation would write within an input's directory."""


class UnreadableInput(OSError):
    """Raised when an input exists but cannot be read.

    A subclass of OSError, so a caller that already handles FileNotFoundError
    by catching OSError handles this as well. It gives a file that exists and
    cannot be opened a message about its permissions, in place of a bare
    PermissionError traceback from inside `digest`.
    """


class UnsafeDestination(ValueError):
    """A writer was asked for a destination it must not write."""


class InputCorrupted(RuntimeError):
    """A registered input changed while an operation was running.

    Terminal, not a diagnostic. An operation that detects the change raises
    this and returns no result, so that a shell or an agent cannot continue
    from a successful status after a file it registered has changed. The
    integrity record travels on the exception as `record`.
    """

    def __init__(self, record: dict, where: str = ""):
        self.record = record
        changed = record.get("changed", [])
        names = ", ".join(f"{c.get('path')} ({c.get('problem')})"
                          for c in changed[:3])
        super().__init__(
            f"{len(changed)} registered input(s) changed while "
            f"{where or 'the operation'} was running: {names}"
            + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
            + ". The outputs are not usable, because an input they were "
              "computed from is not the file that was registered.")


#: The longest output file name written, in bytes. NAME_MAX is 255 on the
#: common filesystems, and a staged file adds `.candidate.` in front.
MAX_NAME_BYTES = 200


def bounded_name(name: str) -> str:
    """`name`, or where it is longer than `MAX_NAME_BYTES`, its first 80
    and last 60 characters joined by the first 12 hex digits of its
    sha256. Deterministic, distinct for distinct names, and it keeps a
    leading `.candidate.` and the trailing extension."""
    if len(name.encode("utf-8")) <= MAX_NAME_BYTES:
        return name
    tag = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"{name[:80]}_{tag}_{name[-60:]}"


def safe_destination(out_dir, name, guard=None, aliases=True):
    """The one place a writer turns (directory, name) into a path.

    An approved directory says nothing about `directory / name`. An absolute
    name replaces the directory outright, because that is what pathlib's
    join does, and a name containing a separator or `..` climbs out of it.
    Either way a writer whose output directory was approved would write
    somewhere else, possibly over an input.

    Every writer therefore resolves its destination here and nowhere else.
    The rules, each raising `UnsafeDestination` and writing nothing:

      * `name` is a file name. Not absolute, and carrying no separator.
      * the resolved destination sits directly inside the resolved output
        directory, which rejects `..` and a symlinked subdirectory alike.
      * the destination is not a registered input. The two are compared
        after resolving both, which covers a symlink, and with `aliases`
        an existing destination is also compared by `samefile`, which
        covers a hardlink.

    A name longer than `MAX_NAME_BYTES` is shortened by `bounded_name`, so
    a name grown by one suffix per kept cycle stays writable.

    Returns the resolved destination.
    """
    import os
    out = pathlib.Path(out_dir)
    name = str(name)
    if pathlib.PurePath(name).is_absolute() or os.sep in name or (
            os.altsep and os.altsep in name):
        raise UnsafeDestination(
            f"the output name must be a file name, and {name!r} carries a "
            f"path. Nothing was written. Give the directory separately and "
            f"a bare name here.")
    # Shortened only after the name is known to carry no path, so a
    # separator cannot be dropped from the middle of a long name.
    name = bounded_name(name)
    dest = (out / name).resolve()
    root = out.resolve()
    if root != dest.parent:
        raise UnsafeDestination(
            f"{name!r} resolves to {dest}, which is not inside the output "
            f"directory {root}. Nothing was written.")
    registered = list(getattr(guard, "_inputs", []) or []) if guard else []
    for reg in registered:
        rp = pathlib.Path(reg)
        if rp.resolve() == dest:
            raise UnsafeDestination(
                f"{name!r} resolves to {dest}, which is a registered "
                f"input. Nothing was written.")
        # The same file under another name. A hardlink and a bind mount
        # both give an input a second path that resolves differently, and
        # `samefile` compares the inode rather than the string.
        if aliases and dest.exists():
            try:
                if rp.exists() and dest.samefile(rp):
                    raise UnsafeDestination(
                        f"{name!r} resolves to {dest}, which is the same "
                        f"file as the registered input {rp}. Nothing was "
                        f"written.")
            except OSError:
                pass
    return dest


class ReadOnlyGuard:
    """Tracks input paths and their digests, and refuses writes beneath them."""

    def __init__(self) -> None:
        self._inputs: list[pathlib.Path] = []
        self._digests: dict[str, str] = {}

    def register(self, path: str | pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        self._inputs.append(p)
        if p.is_file():
            # Readability is checked here, where the file is first touched,
            # because every entry point registers its inputs before doing
            # anything else. Without the check an unreadable input would
            # surface from inside `digest` as a bare PermissionError
            # traceback, on a model, a reflection file or any notes file the
            # process cannot read.
            try:
                self._digests[str(p)] = self.digest(p)
            except OSError as e:
                raise UnreadableInput(
                    f"{p} exists but cannot be read ({e.strerror}). Nothing "
                    f"was done. Check the file's permissions; depverdict reads "
                    f"every input it is given and digests it so it can prove "
                    f"afterwards that it did not change anything.") from e
        return p

    @staticmethod
    def digest(p: pathlib.Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while (b := fh.read(1 << 20)):
                h.update(b)
        return h.hexdigest()

    def assert_outside_inputs(self, out_dir: str | pathlib.Path) -> pathlib.Path:
        o = pathlib.Path(out_dir).expanduser().resolve()
        for i in self._inputs:
            base = i.parent if i.is_file() else i
            if o == base or base in o.parents or o in base.parents:
                # Where the input is a file sitting in the chosen output
                # directory, the message names the file, so that the caller
                # knows which file to move. The general message below would
                # give the same path as both the output directory and the
                # input tree.
                if o == base and i.is_file():
                    raise WouldModifyInput(
                        f"{i} is an input to this run and it sits in the "
                        f"output directory {o}, so writing there could "
                        f"overwrite it. Move it elsewhere, or choose a "
                        f"different output directory.")
                raise WouldModifyInput(
                    f"output directory {o} is inside the input tree {base}, "
                    f"which holds the input {i}; choose a directory outside "
                    f"it")
        return o

    def verify_unchanged(self) -> dict:
        """Re-digest every registered input file. The contract is that this
        always passes; if it does not, something wrote where it must not."""
        changed = []
        for s, before in self._digests.items():
            p = pathlib.Path(s)
            if not p.exists():
                changed.append({"path": s, "problem": "missing"})
            elif self.digest(p) != before:
                changed.append({"path": s, "problem": "modified"})
        return {"checked": len(self._digests), "changed": changed,
                "intact": not changed}
