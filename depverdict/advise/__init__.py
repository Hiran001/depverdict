# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Decisions that belong to the depositor, presented rather than taken.

The rest of this package answers a question with a verdict. A check
returns BLOCKER, WARNING or INFO, and an operation is applied or
refused. That suits a question of fact: a component code is in the
dictionary or it is not, and a clashscore rose or it did not.

A resolution limit is not a question of fact, and neither are several
other questions a deposition raises. The data carries information past
the point where a convention would cut it, while a tighter limit is
easier to defend to a reviewer and discards observations. Both readings
are defensible and the trade is the depositor's to make. A verdict would
substitute the package's judgment for that of the person who signs the
deposition, and silence would leave them to find the question unaided.

The third kind of output is therefore a choice: the question in one
sentence, the evidence that raised it, each option with its measured
cost, what a reviewer may say about each, what bears on the decision and
was not measured, and a recommendation labelled as one.

A choice has three properties, enforced when the record is built or by
`verify()`.

It has at least two options. A single option is a verdict.

Each cost of an option is a measurement or is declared absent. A cost
built by `cost()` is a `state`-shaped node, so a cost that was not
measured carries its reason and cannot be read as zero, and the
comparison between options rests on what was measured.

Figures in the rendered prose come from the record. The reasoning, the
evidence and the reviewer's objection are free text, so `verify()`
parses the figures out of the rendered text and reports every signed or
decimal figure that no measurement in the record supplies. Unsigned
whole numbers are exempt, because prose uses them for counts and labels.

Scope: a choice is not a verdict. Nothing here returns BLOCKER, and no
option is placed above another except by the recommendation the record
states and justifies. A question whose answer is a fact belongs in a
check.
"""
# The module is `present` and the function it exports is `choice`. The
# two names differ so that `from depverdict.advise import choice` returns
# the function and `depverdict.advise.present` stays importable as the
# module that defines the record.
from .present import (Choice, CHOICE_VERSION, NotAChoice, choice, cost,
                      fact, option, render, verify)

__all__ = ["Choice", "CHOICE_VERSION", "NotAChoice", "choice", "cost",
           "fact", "option", "render", "verify"]
