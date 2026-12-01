# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A Methods section describing two structures is not a contradiction.

`consistency.numbers_across_files` reports a contradiction only when
the header's value is nowhere stated in the text. A note that states
the header's own value for the present structure, and another value for
a second structure, agrees with the model, and the other value is
reported at INFO.

A warning on a correct note is a false positive, which this rule
avoids. The arms also include the negative case: a note stating only a
changed value must still warn, so that the rule recognises a second
structure without exempting the comparison.

The test is definitional. The behaviour follows from whether the
header's value appears in the text, not from any phrase. No arm relies
on a cue such as "reference complex" or "previously published" being
recognised, because a cue list does not cover the next phrasing.

ON NOTHING: every arm builds its own note, so NOT APPLICABLE does not
arise.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The interpreter running this arm, rather than a path inside the
# tree. The coverage scan copies the input directories into a sandbox
# and `.venv` is not one of them, so a venv path inside the tree does
# not exist there.
PY = sys.executable
MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"

WARN = "differs between the model and the accompanying text"
INFO = "may belong to a different structure"

#: The header's own R-free in the synthetic fixture, and a value that
#: is not it. Read from the fixture rather than typed, below.
OTHER = "0.319"


def _header_rfree() -> str:
    import re
    txt = MODEL.read_text(errors="replace")
    m = re.search(r"_refine\.ls_R_factor_R_free\s+([0-9.]+)", txt)
    assert m, "the fixture carries no R-free, so these arms test nothing"
    return m.group(1)


def _run(note_text: str, as_json: bool = False) -> str:
    """The run's output. INFO findings are not printed at the default
    verbosity, so an arm asserting one must read the JSON."""
    with tempfile.TemporaryDirectory() as td:
        n = pathlib.Path(td) / "methods.md"
        n.write_text(note_text + "\n")
        argv = [PY, "-I", "-m", "depverdict", str(MODEL), "--notes", str(n)]
        if as_json:
            argv.append("--json")
        r = subprocess.run(argv, capture_output=True, text=True,
                           timeout=900, cwd=str(ROOT))
        return (r.stdout or "") + (r.stderr or "")


def test_a_matching_note_is_silent() -> None:
    mine = _header_rfree()
    out = _run(f"The structure was refined to an R-free of {mine}.")
    assert WARN not in out, "a note agreeing with the header warned"
    assert INFO not in out, "a note stating one agreeing value reported a "\
                            "second structure"
    print(f"  ok   a note stating only {mine} is silent")


def test_a_changed_value_alone_still_warns() -> None:
    """Negative control: a note carrying only a value that differs from
    the header must still warn, which shows that a second structure is
    recognised without the comparison being exempted."""
    out = _run(f"The structure was refined to an R-free of {OTHER}.")
    assert WARN in out, (
        "a note stating ONLY a value that differs from the header does "
        "not warn, so the comparison is exempted rather than bounded")
    print(f"  ok   a note stating only {OTHER} still WARNS")


def test_multi_structure_phrasings_do_not_warn() -> None:
    """Three phrasings, none of which depends on a cue list."""
    mine = _header_rfree()
    cases = {
        "reference complex first":
            f"The reference complex was refined to an R-free of {OTHER}. "
            f"The present structure was refined to an R-free of {mine}.",
        "numbered entries":
            f"Entry 1: R-free {OTHER}. Entry 2 (this work): R-free {mine}.",
        "comparison sentence":
            f"Compared with the apo form at R-free {OTHER}, this complex "
            f"refined to R-free {mine}.",
    }
    bad = []
    for name, note in cases.items():
        out = _run(note)
        if WARN in out:
            bad.append(name)
    assert not bad, (
        "these multi-structure phrasings are still reported as "
        "contradictions: " + ", ".join(bad))
    print(f"  ok   {len(cases)} multi-structure phrasings do not warn")


def test_an_unlabelled_second_value_is_beyond_the_extractor() -> None:
    """A limit of extraction: a second value without its own label.

    "R-free was 0.319 for the published complex and 0.234 for the
    structure reported here" carries the label once. The extractor
    associates values with a nearby label, so it finds 0.319 and not
    0.234, and the sentence reads to it as a single value disagreeing
    with the header. That is a limit of extraction and not of the
    comparison: repeating the label, or splitting into two sentences,
    is recognised and reported at INFO.

    The arm asserts the limit, so that an improvement to extraction
    fails here and the case can then move to the phrasings arm.
    """
    mine = _header_rfree()
    one_label = _run(f"R-free was {OTHER} for the published complex and "
                     f"{mine} for the structure reported here.")
    assert WARN in one_label, (
        "the single-label phrasing no longer warns. If extraction has "
        "improved, move this case to the phrasings arm and say so")

    two_labels = _run(f"R-free {OTHER} (published complex). "
                      f"R-free {mine} (this work).")
    assert WARN not in two_labels, (
        "repeating the label must let the comparison see both values")
    print("  ok   an unlabelled second value is beyond extraction, and "
          "repeating the label is recognised")


def test_the_other_value_is_still_reported() -> None:
    """The second value is still reported, at INFO.

    Reporting nothing would hide a real disagreement where the text
    contradicts itself.
    """
    mine = _header_rfree()
    out = _run(f"The reference complex was refined to an R-free of "
               f"{OTHER}. The present structure was refined to an "
               f"R-free of {mine}.", as_json=True)
    assert INFO in out, (
        "the second value is not reported at all, so a genuine "
        "disagreement between two structures in one note would be "
        "invisible")
    assert OTHER in out, "the other value is not quoted"
    print(f"  ok   {OTHER} is still reported, at INFO, with its sentence")


def test_the_sentence_is_cited() -> None:
    """The sentence that states each value is quoted in the finding, so
    a reader can tell which structure a value belongs to."""
    mine = _header_rfree()
    out = _run(f"The reference complex was refined to an R-free of "
               f"{OTHER}. The present structure was refined to an "
               f"R-free of {mine}.", as_json=True)
    assert "reference complex" in out, (
        "the sentence that stated the other value is not quoted, so a "
        "reader cannot tell which structure it belongs to")
    print("  ok   the sentence behind each value is quoted")


if __name__ == "__main__":
    test_a_matching_note_is_silent()
    test_a_changed_value_alone_still_warns()
    test_multi_structure_phrasings_do_not_warn()
    test_an_unlabelled_second_value_is_beyond_the_extractor()
    test_the_other_value_is_still_reported()
    test_the_sentence_is_cited()
    print("a multi-structure note is reported as one, and a genuine "
          "disagreement still warns")
