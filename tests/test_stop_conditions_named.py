# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every surface that lists the stop conditions lists all of them.

`cycle.CRITERIA["stop_when"]` is the registry. A surface naming a
subset tells a reader the loop cannot stop for the omitted reason, so
each surface is compared with the registry:

  - the command line's help is prose and cannot derive its list, so the
    names in it are compared with the registry on every run;
  - the figure generator, `paper/make_figure1.py`, is required to read
    the registry rather than carry a literal count;
  - a document that states "one of N registered stop" conditions is
    required to give the registry's count.

`paper/` is not part of the repository. Where it is absent the figure
arm reports NOT RUN, and the document arm examines `README.md` and
`CAPABILITIES.md` only.

ON NOTHING: if the registry is empty this arm fails rather than
passing vacuously, because a loop with no registered stop condition
cannot report why it stopped.

Not established: that each condition can fire, or that its registered
meaning is right. The test establishes that no surface examined states
a shorter list than the registry holds.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict.refine.cycle import CRITERIA                # noqa: E402


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _registry() -> set:
    reg = set(CRITERIA.get("stop_when", {}))
    assert reg, (
        "the stop-condition registry is empty, so the loop cannot report "
        "why it stopped and nothing downstream can be checked")
    return reg


def test_the_command_line_help_names_every_one() -> None:
    reg = _registry()
    src = (ROOT / "depverdict" / "cli.py").read_text()
    i = src.find("registered stop condition")
    assert i > 0, (
        "the help does not contain the phrase this arm locates the "
        "stop conditions by")
    seg = " ".join(src[max(0, i - 800):i + 900].split())
    missing = sorted(n for n in reg if n not in seg)
    assert not missing, (
        f"the command line's help names {len(reg) - len(missing)} of "
        f"{len(reg)} registered stop conditions. A reader counting them "
        f"would believe the loop cannot stop for: {', '.join(missing)}")
    print(f"  ok   the help names all {len(reg)} registered conditions")


def test_the_figure_derives_its_count() -> None:
    """The figure generator reads the registry and carries no literal count."""
    gen = (ROOT / "paper" / "make_figure1.py")
    # `paper/` is not in the repository and is outside the coverage
    # scan's input set, so it is absent from a clone and from the
    # sandbox. NOT A PASS and not a failure: the generator was not
    # examined and the arm says so.
    if not gen.is_file():
        from cannot_run import not_run
        not_run("the figure generator is not present in this checkout",
                NotRunHere)
        return
    src = gen.read_text()
    assert "CRITERIA" in src and "N_STOPS" in src, (
        "the figure generator does not read the registry, so its count "
        "is a literal that can drift")
    import re
    bad = re.findall(r"(?:one of )(eight|seven|nine|\d+)(?: registered)",
                     src)
    assert not bad, (
        f"the generator carries a literal stop count: {bad}")
    print("  ok   the figure derives its count from the registry")


def test_no_document_states_a_different_count() -> None:
    """A count stated in a document agrees with the registry.

    A document that does not contain the phrase states no count. It is
    counted as examined and nothing in it is compared.
    """
    import re
    reg = _registry()
    words = {7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}
    wrong = {w for n, w in words.items() if n != len(reg)}
    bad, looked = [], 0
    # These documents live outside the coverage scan's input set and
    # are absent from its sandbox. An arm that fails there fails on an
    # unmutated copy and voids the measurement, so an absent document
    # is counted as unexamined and reported rather than failed.
    for d in sorted((ROOT / "paper").glob("*.md")) + \
            [ROOT / "README.md", ROOT / "GUIDE.md", ROOT / "CAPABILITIES.md"]:
        if not d.is_file():
            continue
        looked += 1
        # The whole file is searched with whitespace collapsed, because
        # a caption wraps and a line-by-line search does not see a
        # phrase split across two lines. Blockquote and list markers
        # would sit inside a wrapped phrase once the lines are joined,
        # so that "one of 9 registered > stop" would not match. They
        # are stripped from each line before joining.
        _lines = [re.sub(r"^\s*(?:>|[-*+]|\d+\.)\s?", "", ln)
                  for ln in d.read_text(errors="replace").splitlines()]
        flat = " ".join(" ".join(_lines).split())
        for m in re.finditer(r"one of (\w+) registered stop", flat):
            got = m.group(1)
            if got in wrong or (got.isdigit() and int(got) != len(reg)):
                ctx = flat[max(0, m.start() - 40):m.end() + 20]
                bad.append(f"{d.name} says {got}: ...{ctx}...")
    assert not bad, (
        f"the registry holds {len(reg)} and these state another count: "
        + "; ".join(bad))
    if looked == 0:
        from cannot_run import not_run
        not_run("none of the documents is present here, so no count was "
                "compared. This is a fact about this checkout, not a "
                "pass.", NotRunHere)
        return
    print(f"  ok   no document of {looked} states a count other than "
          f"{len(reg)}")


ARMS = (
    test_the_command_line_help_names_every_one,
    test_the_figure_derives_its_count,
    test_no_document_states_a_different_count,
)


if __name__ == "__main__":
    # An arm that could not run is reported NOT RUN and does not make a
    # direct run fail; a failed arm exits 1, which is how the coverage
    # scan reads a suite that detected a mutation.
    from cannot_run import run_script_arms
    raise SystemExit(run_script_arms(
        ARMS, NotRunHere,
        "every surface that lists the stop conditions lists all of them"))
