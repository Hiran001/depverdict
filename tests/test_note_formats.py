#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A document this cannot read is refused, not transliterated.

Decoding accompanying text with errors replaced would turn any binary file
into a string of replacement characters. A Word document would then satisfy
the requirement to have text while contributing nothing a check could
compare, and a `.docx` whose text contradicts the header would give a clean
result. A document in a format this package does not read is therefore
refused, named with its format, and left out of the documents used.

The format is read from the bytes, not from the extension: a `.docx` renamed
to `.md` is the same zip.

Both directions are tested. Plain text and Markdown must still be read, and
a file carrying accented characters must not be refused for carrying them.

Run: ./.venv/bin/python -I tests/test_note_formats.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from depverdict.run import run as dcrun                          # noqa: E402

FIXTURE = HERE / "synthetic" / "synthetic.cif"
results = []

CONFLICT = ("The structure was refined at 2.30 A resolution to R-work "
            "0.2210 and R-free 0.3100.\n")


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def fake_docx(path: pathlib.Path, text: str) -> pathlib.Path:
    """A real zip carrying a document part, which is what a .docx is."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml",
                   f"<w:document><w:body><w:p><w:r><w:t>{text}</w:t>"
                   f"</w:r></w:p></w:body></w:document>")
    return path


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_fmt_"))
    try:
        d = root / "in"
        d.mkdir()
        model = d / "m.cif"
        shutil.copy2(FIXTURE, model)

        docx = fake_docx(d / "methods.docx", CONFLICT)
        r = dcrun(str(model), "", [str(docx)])
        unread = r.get("notes_unreadable", [])
        check("a zip-based document is refused", len(unread) == 1,
              f"{len(unread)} refused, notes used {r.get('notes')}")
        check("and the refusal names the format and the remedy",
              bool(unread) and "zip-based" in unread[0]["error"]
              and "plain text" in unread[0]["error"],
              unread[0]["error"][:60] if unread else "")
        check("and it is not listed among the documents used",
              str(docx) not in [str(x) for x in (r.get("notes") or [])],
              str(r.get("notes")))

        # The extension does not decide: the same zip named .md is refused.
        renamed = fake_docx(d / "methods_again.md", CONFLICT)
        r2 = dcrun(str(model), "", [str(renamed)])
        check("a zip named .md is refused too",
              len(r2.get("notes_unreadable", [])) == 1,
              str(r2.get("notes_unreadable")))

        # A PDF, by its own signature.
        pdf = d / "methods.pdf"
        pdf.write_bytes(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n")
        r3 = dcrun(str(model), "", [str(pdf)])
        check("a PDF is refused",
              any("PDF" in u["error"]
                  for u in r3.get("notes_unreadable", [])),
              str(r3.get("notes_unreadable")))

        # The other direction: plain text is read, and so is accented text.
        plain = d / "methods.md"
        plain.write_text(CONFLICT)
        r4 = dcrun(str(model), "", [str(plain)])
        check("plain text is still read",
              not r4.get("notes_unreadable")
              and str(plain) in [str(x) for x in (r4.get("notes") or [])],
              f"unread {r4.get('notes_unreadable')}")
        check("and it still produces the conflict it should",
              r4["counts"].get("WARNING", 0) > 0,
              f"{r4['counts']}")

        accented = d / "accents.md"
        accented.write_text("Crystals were grown at 291 K by Müller and "
                            "López.\n" + CONFLICT, encoding="utf8")
        r5 = dcrun(str(model), "", [str(accented)])
        check("accented text is not refused",
              not r5.get("notes_unreadable"),
              str(r5.get("notes_unreadable")))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: extraction from any of the refused "
          "formats, which this package does not attempt. It checks that an "
          "unreadable format is named rather than read as mojibake.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
