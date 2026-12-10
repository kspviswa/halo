# SPEC — PILOT: build the pipeline and 200 rows, measure cost

**STATUS: PLANNED. NOT ARMED.**
Nothing runs until Viswa records written approval in the Progress Tracker at the bottom.

**Scope: `competition/privacy-rewrite/datasets/` only.** The parent repo
(`competition/privacy-rewrite/`) exists to train and evaluate the model; it is not yours to
modify.

**This is job 203, the pilot.** Job 202 is the full run and is separate. There is no pause and
no resume in this workflow, so this job must end on its own with a cost report — it does not
continue into the full run.

---

## 1. The task

Take dataset1 and dataset2, produce **200 rows** of dataset3, and report what 110,000 rows
would cost.

Building the pipeline is part of this job. The full run (job 202) reuses whatever you build
here, so build it as the real thing, not a throwaway script.

## 2. The inputs

### dataset1 — clean prose

`mauro-nievoff/MultiCaRe_Dataset` on Hugging Face. CC BY 4.0. 75,000+ open-access,
de-identified clinical case reports from PubMed Central. Files: `PMC1.zip` … `PMC9.zip` plus
`abstracts.parquet` and 130,000 images.

Use the text only. Ignore the images — this is a language task.

The prose is already anonymous. A report says "a 45-year-old woman was admitted with chest
pain", never a name or a postal code.

### dataset2 — labelled fake PII

`nvidia/Nemotron-PII` on Hugging Face. CC BY 4.0. Not gated. 100,000 English documents, US
locale, 825,456 span annotations, 296,000 distinct span values across 54 labels.

Columns: `uid`, `domain`, `document_type`, `text`, `spans`.

`spans` is a list of `{start, end, text, label}`. **In the parquet it arrives as a Python-repr
string, not a list — parse with `ast.literal_eval`.** Verified 2026-12-08.

## 3. The output

```
data/dataset3/pilot/train.jsonl     200 rows
data/dataset3/pilot/manifest.json
```

Each row:

| field | meaning |
|---|---|
| `uid` | stable row id |
| `source_doc` | id of the case report the prose came from |
| `split` | `train` or `val` |
| `input` | a passage from dataset1 with values from dataset2 woven into it |
| `target` | that same passage, untouched |
| `insertions` | list of `{value, label, offset}` recording what went where |

`target` is the source passage, byte-identical.

`manifest.json` records: HF commit SHAs, the value→row mapping, per-row insertion offsets,
rejection counts by reason, measured tokens in and out, and **measured cost in USD**.

## 4. Rules that must not be broken

1. **Split by document, not by passage.** Assign whole case reports to `train` or `val` before
   splitting into passages. No report may contribute to both. Even at 200 rows.
2. **Deterministic.** No `random`. Running the job twice produces byte-identical output.
3. **The target is the source.** Never let a model write the target. If a row's target is not
   byte-identical to the passage it came from, the row is invalid.
4. **Insertions only.** The model's output must differ from the original passage by insertions
   alone — no deletions, no substitutions, no paraphrase. Check with `difflib.SequenceMatcher`
   over word tokens and reject any opcode that is `delete` or `replace`. This proves the prose
   survived. It does **not** prove the result reads well, and nothing in the code should claim
   that it does.
5. **No rule-based rewriter standing in for the model.** Tried and rejected: it scores well on
   templated text, which is the distribution the model has nothing to learn from, and its
   output is not the fluent prose the student should imitate.
6. **No GitHub remote, no fork, no Hugging Face dataset repo.**

## 5. The model call

`deepseek/deepseek-v4.1-flash-1017` through OpenRouter at the batch tier, temperature 0.

## 6. Hard cost ceiling — $2

**This job must not spend more than $2.** 200 rows at batch tier should cost cents. If a
configuration would exceed $2, stop and report rather than running it.

There is no approval gate inside this job — the ceiling is the gate. Job 202 does not run until
Viswa has read this job's cost report.

## 7. Tests

`tests/` — all offline, no network, model calls stubbed.

- The insertion check accepts a pure insertion and rejects a paraphrase.
- The insertion check rejects a row where a chosen value is missing from the output.
- Splitting never places two passages from one report on opposite sides of the split.
- Writing round-trips: write, read back, identical.
- The build is reproducible: run twice, compare bytes.

Run with `.venv/bin/python -m unittest discover -s tests -t .`

## 8. Definition of Done

- Pipeline built and importable; the full run can call it without rewriting it.
- 200 rows written to `data/dataset3/pilot/train.jsonl`.
- No report straddles the split, verified by test.
- The insertion check rejects paraphrases, verified by test.
- Tests green.
- Cost report written to `jobs/results/203.md`.

## 9. Handoff report must contain

- **Measured** tokens in and out per row, and the **measured** cost of the 200 rows.
- The projected cost for 110,000 rows, and the arithmetic behind it.
- Rejection rate and the top three rejection reasons.
- Twenty rows, input → target, verbatim.
- The 200 rows read by eye, with the badly-reading ones named.
- An explicit statement that the code checks insertions only and cannot judge naturalness.
- The HF commit SHAs used.

---

## Progress Tracker

### Run 1 — 2026-12-08 — PLANNED

- [x] **APPROVED by Viswa in writing** — 2026-12-08 03:51 UTC, "you can proceed now"
- [ ] Pipeline built (download, passages, matching, injection, checks, writer)
- [ ] Tests green
- [ ] 200 rows produced, cost measured
- [ ] Handoff report to `jobs/results/203.md`

### Acceptance criteria validated

None yet.
