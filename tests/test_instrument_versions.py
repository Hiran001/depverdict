#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An instrument's version reaches the record, and it is the right version.

Every geometry verdict rests on a restraint library's ideal values and
standard deviations, and every refinement figure on a particular REFMAC.
A record naming only a path cannot distinguish two CCP4 releases or two
machines, and reference data is an input with a version rather than a
constant.

`_program_version` reports the program's own version and not its
suite's. refmac5 prints both ("CCP4 software suite: library version 9.0"
is the suite's line), and a search for `version N` anywhere in the output
matches the suite, which would make `--doctor` report `refmac5: 9.0`
where the program is `5.8.0431`. A wrong version in a record is worse
than an absent one, because an absence is visible.

Without CCP4 the arms that need it are NOT A PASS: they report that
nothing was compared rather than a version they did not read. The
parsing arms need nothing and always run.

Run: ./.venv/bin/python -I -m pytest tests/test_instrument_versions.py -q
"""
from __future__ import annotations

import pathlib

import pytest

from depverdict import setup_cmd
from depverdict.geometry import library


# ------------------------------------------- the pattern, with no CCP4

def _stub(tmp_path, name, text):
    """An executable on disk that prints `text`, so the probe runs it.

    `_program_version` returns None for a path that is neither on PATH nor
    on disk. A probe driven by monkeypatching `subprocess.run` with a
    nonexistent path would therefore make no call, and its negative arm
    would pass without reaching the pattern. A stub on disk reaches the
    pattern, and `test_the_probe_actually_runs_the_program` asserts that
    it does.
    """
    p = tmp_path / name
    p.write_text("#!/bin/sh\ncat <<'EOF'\n" + text + "\nEOF\n")
    p.chmod(0o755)
    # Whether the stub is executable is tested rather than assumed. A
    # `#!/bin/sh` script with an executable bit is runnable on POSIX. On
    # Windows the bit is not kept and the probe cannot run the stub,
    # which is a property of the platform and not of the pattern, so the
    # controls skip there with a reason rather than fail.
    #
    # Scope: the version probe is exercised on POSIX only. Windows
    # requires a `.bat` stub, which this file does not provide.
    if not (p.is_file() and p.stat().st_mode & 0o111):
        pytest.skip(
            "NOT A PASS: a shell stub cannot be made executable on this "
            "platform, so the probe cannot be made to run one and these "
            "controls establish nothing here")
    return p


def _version_from(tmp_path, text, name="refmac5"):
    exe = _stub(tmp_path, name, text)
    got = setup_cmd._program_version(exe)
    # The stub is asserted to be executable, because a None from a stub
    # that was not run is indistinguishable from a None that means
    # "states no version".
    assert exe.is_file() and exe.stat().st_mode & 0o111, (
        "the stub is not executable, so the probe could not have run it")
    return got


def test_the_probe_actually_runs_the_program(tmp_path):
    """The control on the controls below. If this fails, no arm below
    has reached the pattern, whatever it reports."""
    got = _version_from(tmp_path, "mytool version 1.2.3", name="mytool")
    assert got == "1.2.3", (
        f"the stub was not executed or its output was not parsed: {got!r}")


def test_the_suite_version_is_not_reported_as_the_programs(tmp_path):
    """The negative control. Output that states only a suite version does
    not yield that number as the program's version."""
    got = _version_from(
        tmp_path,
        "CCP4 software suite: library version 9.0\n"
        "Please reference: Winn et al.")
    assert got != "9.0", (
        "the suite's version was returned as the program's")


def test_the_programs_own_version_is_preferred_over_its_suites(tmp_path):
    """refmac5's banner as the program prints it. The program names
    itself `Refmac` there, not `refmac5`, so the scoped pattern is built
    from the executable's stem with its trailing digits optional."""
    banner = (" ### CCP4 9.0.015: Refmac          version 5.8.0431 : "
              "04/08/25##\n"
              " CCP4 software suite: library version 9.0")
    assert _version_from(tmp_path, banner) == "5.8.0431"


def test_the_order_of_the_two_lines_does_not_decide(tmp_path):
    reversed_order = (" CCP4 software suite: library version 9.0\n"
                      " ### CCP4 9.0.015: Refmac version 5.8.0431 ##")
    assert _version_from(tmp_path, reversed_order) == "5.8.0431"


def test_a_program_stating_no_version_yields_None(tmp_path):
    assert _version_from(tmp_path, "usage: refmac5 [options]") is None


def test_the_real_refmac_reports_its_own_version():
    """The end-to-end arm, on the installed binary. Without CCP4 this is
    NOT A PASS: nothing was compared."""
    from depverdict import ccp4

    try:
        root = ccp4.root()
    except Exception:
        root = None
    exe = pathlib.Path(root) / "bin" / "refmac5" if root else None
    if exe is None or not exe.is_file():
        pytest.skip(
            "NOT A PASS: refmac5 is not installed here, so what the real "
            "banner yields is NOT established")
    got = setup_cmd._program_version(exe)
    assert got and got != "9.0", (
        f"the real refmac5 reports {got!r}; 9.0 is the CCP4 suite's "
        f"version, not the program's")
    assert got.startswith("5."), got
    print(f"  refmac5 reports {got}")


# ----------------------------------------- the library's own version

def test_a_directory_with_no_list_file_states_no_version(tmp_path):
    """The reason is stated as well, so a consumer can tell a library
    that states no version from one that was not examined. An absent
    version is a fact about the library, and the suite's version is not
    reported in its place.
    """
    got = library._stated_version(tmp_path)
    assert got["version"] is None
    assert got["update"] is None
    assert got["version_absent_because"], (
        "an absent version with no reason is indistinguishable from an "
        "unchecked one")
    assert "not present" in got["version_absent_because"]


def test_a_list_file_stating_a_version_is_read(tmp_path):
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "mon_lib_list.cif").write_text(
        "data_comp_list\n_lib.name mon_lib\n_lib.version 5.60\n"
        "_lib.update 16/02/22\n")
    got = library._stated_version(tmp_path)
    assert got["version"] == "5.60"
    assert got["update"] == "16/02/22"
    assert got["version_absent_because"] is None
    assert got["list_mtime"]


def test_a_list_file_stating_no_version_is_distinguished(tmp_path):
    """A list file that is present and states no version is a third
    state, distinct from the other two."""
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "mon_lib_list.cif").write_text(
        "data_comp_list\n_lib.name mon_lib\n")
    got = library._stated_version(tmp_path)
    assert got["version"] is None
    assert "states no _lib.version" in got["version_absent_because"]


# --------------------------------------- and it reaches the record

def test_the_chosen_library_carries_its_version():
    """The field a record quotes. Without CCP4 this is NOT A PASS."""
    try:
        c = library.chosen()
    except library.LibraryUnavailable:
        pytest.skip(
            "NOT A PASS: no monomer library is installed here, so that "
            "the version reaches the record is NOT established")
    for k in ("version", "update", "list_file", "list_mtime"):
        assert k in c, (
            f"`chosen()` does not carry {k}, so a record naming this "
            f"library names it only by path")
    assert c["version"] or c["version_absent_because"], (
        "the library states no version and gives no reason, which is the "
        "one combination a reader cannot interpret")
    print(f"  library {c['path']} version {c['version']} "
          f"update {c['update']} components {c['components']}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))


# ------------------------------------------------- CC*, from the source

def test_cc_star_matches_the_sources_own_figures():
    """`CC* = sqrt(2 CC_half / (1 + CC_half))`, equation 3 of Karplus &
    Diederichs 2012 (PMC3457925).

    Checked against values the paper states: its highest-resolution bin
    has CC-half `0.09`, and the reference comparison it calls CC_true
    drops only to `0.31` in that bin. CC*(0.09) = 0.406 lies above that
    0.31 and CC-half lies below it, so the two bracket CC_true the way
    the paper's Figure 4A shows. CC-half alone understates the signal.
    """
    from depverdict.checks.data import cc_star

    # CC* = sqrt(2 CC_half / (1 + CC_half)), Karplus & Diederichs 2012.
    # The expected values carry the square root. The expression without
    # it gives 2 x 0.09 / 1.09 = 0.165138 and 2 x 0.3 / 1.3 = 0.461538,
    # whose roots are 0.406371 and 0.679366.
    #
    # CC* is an upper limit for CC_work and CC_free. Against a CC_true
    # of 0.31 in that bin, 0.406 lies above it as an upper bound, and
    # the value without the root, 0.165, lies below it.
    assert cc_star(0.09) == pytest.approx(0.406371, abs=1e-5)
    assert cc_star(0.3) == pytest.approx(0.679366, abs=1e-5)
    # The square root is what makes the quantity an upper bound.
    # Without it the quantity still exceeds CC_half everywhere in
    # (0, 1), so the monotonicity arms below pass under either form.
    # The two values above and this comparison with 0.31 are the arms
    # that distinguish the two.
    assert cc_star(0.09) > 0.31
    # Monotonic, and 1.0 maps to 1.0.
    assert cc_star(1.0) == pytest.approx(1.0)
    assert cc_star(0.0) == pytest.approx(0.0)
    assert cc_star(0.5) > cc_star(0.4) > cc_star(0.3)
    # CC* exceeds CC-half everywhere in (0, 1).
    for x in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9):
        assert cc_star(x) > x, x


def test_cc_star_is_undefined_rather_than_clipped_below_minus_one():
    """A clipped value would read as a measurement."""
    from depverdict.checks.data import cc_star

    assert cc_star(None) is None
    assert cc_star(-1.0) is None
    assert cc_star(-2.0) is None
    # A small negative CC-half is a real measurement and is reported.
    # The sign is carried and the magnitude is the root, so this is
    # -sqrt(2 x 0.1 / 0.9) = -0.471405 and not the pre-root -0.222222.
    assert cc_star(-0.1) == pytest.approx(-0.471405, abs=1e-5)


def test_the_shell_table_reports_CC_star_beside_CC_half():
    """The figure a reader sees. Without it, a shell below the
    convention gives no indication that the source's own statistic reads
    it differently."""
    from depverdict.checks import data as dmod

    shells = [{"d_high": 2.00, "cc_half": 0.75},
              {"d_high": 1.84, "cc_half": 0.44},
              {"d_high": 1.76, "cc_half": 0.24}]
    out = dmod._from_cc_half(shells)
    assert out, "no finding was returned, so nothing was checked"
    text = (out[0].evidence or "") + (out[0].summary or "")
    assert "CC*" in text, text[:400]
    # CC*(0.24) = sqrt(2 x 0.24 / 1.24) = 0.622171. The figure 0.3871
    # is 2 x 0.24 / 1.24, the value before the square root.
    assert "0.622" in text or "0.62" in text, (
        f"CC*(0.24) = 0.6222 is not in the table: {text[:400]}")
