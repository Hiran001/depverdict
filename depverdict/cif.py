# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Typed access to mmCIF categories.

A category may appear as `_cat.item value` on one line or inside a `loop_`
with headers and rows separated, and a regular expression written for one
form returns the wrong text for the other. Everything here goes through
gemmi's CIF parser, which handles both forms.
"""
from __future__ import annotations
import gemmi


class Cif:
    #: A coordinate file need not be a single block. Refinement programs
    #: append the restraint dictionary they used, so REFMAC writes the
    #: structure alongside `comp_list` and a `comp_*` block per component.
    #:
    #: The coordinate block is the one with `_atom_site`. The names of the
    #: others are kept in `other_blocks`, so a reader can see what was set
    #: aside. A file of several blocks in which none, or more than one,
    #: carries `_atom_site` raises ValueError naming the blocks.
    def __init__(self, path: str):
        self.path = path
        self.doc = gemmi.cif.read(path)
        blocks = list(self.doc)
        if len(blocks) == 1:
            self.block = blocks[0]
            self.other_blocks = []
            return
        with_atoms = [b for b in blocks if b.find_loop("_atom_site.id")
                      or b.find_value("_atom_site.id") is not None]
        if len(with_atoms) == 1:
            self.block = with_atoms[0]
        elif not with_atoms:
            raise ValueError(
                f"{path} holds {len(blocks)} data block(s) and none carries "
                f"_atom_site, so none of them is a coordinate block: "
                + ", ".join(b.name for b in blocks))
        else:
            raise ValueError(
                f"{path} holds {len(with_atoms)} data blocks carrying "
                f"_atom_site, so which one is the model is ambiguous: "
                + ", ".join(b.name for b in with_atoms))
        self.other_blocks = [b.name for b in blocks if b is not self.block]

    def value(self, item: str) -> str | None:
        """A single item, e.g. '_entry.id'. None when absent."""
        v = self.block.find_value(item)
        if v is None:
            return None
        return gemmi.cif.as_string(v).strip()

    def column(self, category: str, item: str) -> list[str]:
        """One column of a category, whether looped or not."""
        tag = f"{category}.{item}" if not item.startswith(".") else category + item
        col = self.block.find_values(tag)
        return [gemmi.cif.as_string(x).strip() for x in col] if col else []

    def table(self, category: str, items: list[str]) -> list[dict]:
        """Rows of a category as dicts. Missing items come back as ''.

        An absent tag does not empty the category. gemmi's
        `Block.find(prefix, items)` requires every requested tag to be
        present and returns no rows when one is missing. Where the
        category exists and that strict read is empty, the tags the file
        carries are used as the row source and every absent item is
        filled with `''`.

        A tag that is present and null in the file reads as `''` too.
        `present_items` is exposed separately for a caller that must
        distinguish the two.
        """
        # gemmi's own optional-tag syntax is honoured first. A caller may
        # prefix an item with `?`, which gemmi treats as optional, so the
        # items are passed to `find` as given. Matching them against the
        # category keys before this read would drop every item written
        # with a `?`.
        tab = self.block.find(category + ".", items)
        out = []
        for row in tab:
            d = {}
            for i, it in enumerate(items):
                try:
                    d[it] = gemmi.cif.as_string(row[i]).strip()
                except Exception:                             # noqa: BLE001
                    d[it] = ""
            out.append(d)
        if out:
            return out

        # `find` returns no rows when a tag carrying no `?` is missing.
        # Where the category exists and the strict read came back empty,
        # the present tags anchor the rows and every absent item is
        # filled with `''`.
        if not self.has_category(category):
            return []
        present = self.present_items(category, items)
        if not present:
            return []
        tab = self.block.find(category + ".", present)
        for row in tab:
            d = {it: "" for it in items}
            for i, it in enumerate(present):
                try:
                    d[it] = gemmi.cif.as_string(row[i]).strip()
                except Exception:                             # noqa: BLE001
                    d[it] = ""
            out.append(d)
        return out

    def present_items(self, category: str, items: list[str]) -> list[str]:
        """Which of `items` the file carries, in the given order.

        `table` fills an absent item with `''`, and a tag that is present
        and holds a CIF null also reads as `''`. A caller deciding whether
        a quantity was reported, rather than reading its value, uses this
        to distinguish "the file does not have this column" from "the
        column is there and says nothing".
        """
        cat = category if category.endswith(".") else category + "."
        try:
            have = self.block.get_mmcif_category(cat) or {}
        except Exception:                                     # noqa: BLE001
            have = {}
        names = set(have.keys())
        out = []
        for it in items:
            # A leading `?` is gemmi's optional marker and a leading `.`
            # is this reader's own. Neither is part of the tag name, so
            # both are stripped before matching against the category
            # keys.
            key = it.lstrip("?").lstrip(".")
            if key in names or it in names:
                out.append(it)
        return out

    def has_category(self, category: str) -> bool:
        return bool(self.block.get_mmcif_category_names()
                    and any(c.rstrip(".") == category.rstrip(".")
                            for c in self.block.get_mmcif_category_names()))

    def categories(self) -> list[str]:
        return [c.rstrip(".") for c in self.block.get_mmcif_category_names()]
