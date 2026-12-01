# Running a deposition package as a case

Each package is processed the same way and recorded before anyone looks at
the outcome. Two commands.

## 1. Process the package

```
./.venv/bin/python -I bench/run_case.py /path/to/package --name 2026_11_example
```

The package directory is read only. The driver digests every file before the
run and again afterwards, and the case is void if any digest moved.

It reports which file it used as the model, the reflection data and the
accompanying text, and **names every file it did not use**. A methods draft
supplied as a `.docx` is listed there, because a format the driver does not
read is named and left unread rather than decoded into replacement characters.

**A coordinate or reflection file's role comes from the categories it
declares, read by a parser.** An mmCIF is a model if it declares
`_atom_site.` and reflection data if it declares `_refln.` or
`_diffrn_refln.`; a PDB-format file is a model if it carries ATOM or HETATM
records. The filename decides nothing, and neither does a comment: a
reflection file whose header mentions `_atom_site.` in prose, or whose first
category sits behind a long legal notice, is still read as reflection data.
The record carries the digest of the model and of the reflection file that
reached the checker, so two packages holding the same measurements behind
different headers are identifiable as such.

**A file supplied and not resolved is not a file that is absent.** When a
coordinate or reflection file declares neither category, or declares both, or
cannot be parsed, it is listed under `inputs_supplied_but_unresolved` with
what it looked like, and `inputs_used.structure_factors_state` reads
`undetermined` rather than `absent`. Those are different facts about a
package: one carries no measurements, the other was given something this
driver could not classify.

**If two files could fill one role, the driver refuses and processes
nothing.** A package holding `model.cif` and `model_final.cif` would
otherwise be measured against whichever sorted first, and the case would rest
on filename order. Name the one the case rests on:

```
./.venv/bin/python -I bench/run_case.py /path/to/package --name 2026_11_example \
    --model model_final.cif --sf model_final-sf.cif
```

The choice is then on the record as a decision somebody made, in a
`selection` stage that names the file and how the role was arrived at. A
named file is honoured on **its own contents**, so `--sf` can override the
driver's own classification, and is refused when the file cannot hold that
role:
`--sf` on a coordinates-only file stops the case as
`named_file_is_not_that_role`.

## Re-running, and what the record keeps

**The record only ever grows.** Every run appends to the record the case was
enrolled with, so the enrolment time, the stage that recorded any earlier
stop and the reason for it all survive the run that resolves the case. A case
stopped as `ambiguous_selection` and then resolved with `--model` ends up
`processed` with the stop still on its stage history.

So **re-run under the same `--name` to continue an unprocessed case**. That
is the route the ambiguity stop asks for, and nothing is lost by taking it.

```
./.venv/bin/python -I bench/run_case.py /path/to/package --name 2026_11_example \
    --model model_final.cif
```

**A processed case is refused.** Its result may already have been read, and
its `adjudication` block may hold a reviewer's judgement, which is the one
part of the record no program can regenerate. A record that carries no
`state` field counts as processed on its verdict, by the same rule
the summariser applies. To re-run one deliberately, **move the record aside
rather than deleting it**: deleting it destroys the enrolment, the stage
history and any adjudication, which is the evidence the series is assembled
from.

```
mv bench/cases/2026_11_example.json bench/cases_superseded/
```

**One name holds one package.** The case id is derived from the package path
and the name, so a second package given a name another package already holds
is refused and nothing is enrolled for it. Give it a name of its own.
Continuing it would merge two packages into one record and the first would
then be in no record at all.

**Moving a package directory changes its case id**, so an unprocessed case
cannot be resumed after its package moves. Run it from the original path, or
move the record aside and enrol the moved directory as a case of its own.
The refusal prints both ids and both package paths, so which of the two it
is can be read off the message.

## 2. Adjudicate it

Open `bench/cases/<name>.json` and fill in the `adjudication` block.

**Review the package before reading the findings**, and write down what you
found first. That ledger is what makes a miss countable: a series that counts
only emitted findings cannot tell a tool that reports correctly from one that
reports nothing.

```json
"review_complete": true,
"reference_defects": [
  {"what": "the ligand code is the wrong tautomer",
   "where": "model.cif, HETATM block, residue 301",
   "in_scope": true,
   "reported_by_depverdict": false}
],
"per_finding": [
  {"finding_id": "003:consistency.ligand_provenance",
   "judgement": "real",
   "reason": "the sulfate came from the crystallisation condition. The
              coordinate file's purification attribution was stale."}
]
```

`judgement` is `real`, `false_alarm` or `undecided`.

**`finding_id` must be copied from the finding it judges.** The summariser
refuses to report any rate if a judgement names a finding that was never
emitted, or names one twice, because every count below such a judgement is
unsafe.

**Set `review_complete` even when the package produced no finding.** A clean
run that a reviewer confirmed is clean is the only evidence there is that
silence was right, and a case is counted as adjudicated on this field rather
than on having a non-empty judgement list.

**`in_scope`** says whether the defect is one this program is built to find.
An out-of-scope defect is recorded and excluded from the sensitivity
denominator, so the figure is not diluted by problems nothing here claims to
detect.

**Until `review_complete` is set, the case contributes a finding count and
says nothing about whether any finding is correct**, and the summary below
will say so.

## 3. Read the series

```
./.venv/bin/python -I bench/summarise_cases.py
```

Denominators, kept apart:

- **cases processed**, every package run at all, including the void ones
- **cases void**, where a package changed during its own run. Counted in the
  flow and excluded from every accuracy denominator, because the result does
  not describe the files it was measured on
- **cases adjudicated**, those with a completed review
- **findings adjudicated**, individual judgements

The false-alarm fraction is reported **over decided alerts**, with a bound
over every judged finding whose width is the number the reviewer could not
settle. Putting undecided findings in the denominator would lower the
fraction the more was left unsettled, which favours the tool for a reason
unrelated to it.

Sensitivity is reported over the **in-scope reference defects**, and only
where a ledger exists. With no ledger the summary says so rather than
printing nothing, because a tool reporting nothing would otherwise score the
same as one reporting everything.

Neither figure is a false-positive rate. That needs a denominator of
independently labelled non-defects, which this series does not have.

## Scope of the series

It answers how often the cross-file comparison finds something across
independently prepared packages, and, once adjudicated, how often what it
finds is judged real.

It is not a prevalence: the packages are those one laboratory prepared, not
a sample of any population. It is not an independent evaluation, because the
same group prepares the packages and writes the checker. Both limits
accompany any figure taken from it.

Every package prepared for deposition during the series enters it, in the
order it becomes ready. Enrolment does not depend on the result: a package
is neither dropped nor added because of what the check reported. One that
cannot be processed is recorded with the reason and still counts in the
first denominator.

## The records stay local

`bench/cases/` and `bench/case_series.json` are gitignored. A case holds the
findings on a real deposition package, which is unpublished until its
structure is released.
