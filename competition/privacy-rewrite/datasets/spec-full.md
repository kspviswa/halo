# SPEC — FULL RUN: build dataset3, as many rows as the budget allows

**STATUS: PLANNED. NOT ARMED.**
Nothing runs until Viswa records written approval in the Progress Tracker at the bottom.

**Scope: `competition/privacy-rewrite/datasets/` only.** The parent repo
(`competition/privacy-rewrite/`) exists to train and evaluate the model; it is not yours to
modify.

**This is job 202, the full run.** The pipeline was built and measured by job 203 (pilot, closed,
report at `jobs/results/203.md`; the backend's verification is recorded on the job
(`jobctl status 203 --verification`)). There is no pause and no
resume, so this job runs to completion in one go and must leave a valid dataset behind whatever
happens.

---

## 1. What changed since the pilot, and why

The pilot produced 200 rows for $0.076. Two defects came out of it, and both are now rules.

**Defect one — the value pool contains non-values.** Nemotron-PII's span text includes form
headings, instructions and file paths: `**6. Current U.S. Address (City or Town)**` as a `city`,
`/backup/identity` as a `street_address`, `(typing)` as an `email`. 88 of 200 pilot rows carried
at least one. A row that says the patient was admitted to a form heading teaches the model to
strip text that was never personal.

**Defect two — labels are sometimes wrong.** `gender` holding `189-60-8267`, `email` holding
`1955-07-15`. The corpus mislabels; we must not propagate it.

**Defect three — contradictions.** One pilot row inserted `age` 100 into a passage that already
said "57-year-old".

## 2. Rules that must not be broken

1. **Filter the value pool before anything else.** A value is eligible only if it passes the
   shape check for its label and contains none of the form syntax below. Apply it in
   `prw/values.py`, record the resulting per-label counts in the manifest, and report the
   before/after totals.

   Reject a value if it contains any of: `**`, `__`, an HTML tag, a `{` or `[` template
   bracket, a leading `/`, `://`, a newline, more than 80 characters, the phrases `to be
   filled`, `to be specified`, `please provide`, `requestor`, `type here`, `emergency contact`,
   or if it is wholly parenthetical, or if it is a bare coordinate pair.

   Then a per-label shape check:
   - `email` — one `@`, a dot in the domain
   - `age` — 1–3 digits, 0–120
   - `gender` — one of male/female/m/f/man/woman/non-binary/other
   - `ssn` — `NNN-NN-NNNN` or 9 digits
   - `*phone*`, `*fax*` — 7–15 digits total
   - `postcode`, `zip_code` — Canadian `A1A 1A1` or US `NNNNN(-NNNN)`
   - `date`, `date_of_birth`, `date_time` — contains a 4-digit year or a numeric month/day
   - `first_name`, `last_name` — letters, apostrophe, hyphen, space only
   - `city`, `state`, `county`, `country` — letters, apostrophe, hyphen, space only

   Measured on 2026-12-08: 295,563 distinct values before the filter, 267,103 after (90.4%).
   The big casualties are `url` (21,297 → 9), `coordinate` (5,222 → 1,431) and `gender`
   (19 → 5). Your numbers may differ slightly; report what you measure.

2. **Do not insert a label that contradicts the passage.** If the passage already states an age,
   do not insert `age`. Same for `gender`, `city`, `state`, `country`, `date` where the passage
   already gives one. The pilot shipped "The patient's recorded age was 100" into a passage about
   a 57-year-old. Detect the existing fact before choosing the label.

3. **Split by document, not by passage.** Assign whole case reports to `train` or `val` before
   splitting into passages. No report may contribute to both.

4. **Deterministic.** No `random`. Re-running produces byte-identical output. The response cache
   in `data/cache/` makes a re-run free; keep it.

5. **The target is the source.** Never let a model write the target. If a row's target is not
   byte-identical to the passage it came from, the row is invalid.

6. **Insertions only.** Check with `difflib.SequenceMatcher` over word tokens; reject any opcode
   that is `delete` or `replace`. This proves the prose survived. It does **not** prove the
   result reads well, and nothing in the code should claim that it does.

7. **No repetition until the pool is spent.** Values are dealt in a fixed order. A value may be
   reused only after every eligible value has been used once. With 267,103 values and roughly
   three per row, the run will not exhaust the pool — so in practice every row gets a fresh
   value, which is what the pilot could not do at 200 rows.

8. **No GitHub remote, no fork, no Hugging Face dataset repo.** Do not push.

9. **No rule-based rewriter standing in for the model.**

## 3. The inputs

### dataset1 — clean prose

`mauro-nievoff/MultiCaRe_Dataset`. CC BY 4.0. 75,000+ open-access, de-identified clinical case
reports from PubMed Central. Text only; ignore the 130,000 images.

### dataset2 — labelled fake PII

`nvidia/Nemotron-PII`. CC BY 4.0. `spans` arrives as a Python-repr string — parse with
`ast.literal_eval`. Filter it per rule 1.

## 4. The output

```
data/dataset3/
  train.jsonl      ~90% of the rows produced
  val.jsonl        ~10% of the rows produced
  manifest.json
```

Row fields: `uid`, `source_doc`, `split`, `input`, `target`, `insertions`.

`target` is the source passage, byte-identical.

`manifest.json` records: HF commit SHAs, the filtered per-label value counts and the before/after
totals, the value→row mapping, per-row insertion offsets, rejection counts by reason, measured
tokens, measured cost, the row count actually produced, and the reason the run stopped.

## 5. Budget — the key is the ceiling

The OpenRouter key carries a hard **$10** limit. It is the ceiling; there is no separate cost
guard in this job and none is to be added.

Measured at 2026-12-08 04:20 UTC: **$9.79 remaining**, $0.21 spent.

Measured cost per attempt in the pilot: **$0.0003485** (456 prompt tokens, 700 completion
tokens; completion is 87% of the cost).

That buys roughly **28,000 attempts**, or about **25,000–26,000 accepted rows**.

**Proceed on that basis.** Do not stop early to preserve budget, and do not attempt to buy more.
Produce as many rows as the budget allows.

**Required budget behaviour:**

1. Read the remaining balance from `GET https://openrouter.ai/api/v1/auth/key` at the start.
   Record it in the manifest.
2. Re-check it before each batch of work. Stop cleanly when the remaining balance falls below
   **$0.50**.
3. On stopping, write the dataset from the rows completed so far — a smaller valid dataset, not
   a truncated file. `manifest.json` records the row count and that the run stopped on budget.
4. Never leave a half-written JSONL. Write to a temporary file and rename.

Do not use the batch endpoint. It returns 402 because the account balance is $0.00; the pilot's
fallback to sync is correct and stays.

## 6. The model call

`deepseek/deepseek-v4.1-flash-1017` through OpenRouter, sync endpoint, temperature 0. The
credential is OpenCode's OpenRouter auth on this box — do not ask for a key.

## 7. Tests

`tests/` — offline, no network, model calls stubbed. Keep the pilot's tests green and add:

- The filter rejects a form heading, a file path, a bare coordinate, and a `gender` value that is
  a number.
- The filter accepts a well-formed email, a Canadian postcode and a two-word city name.
- A label already present in the passage is not offered for insertion.
- The budget stop writes a valid JSONL and a manifest recording the partial count.
- Every distinct eligible value is used at most once while the pool lasts.

Run with `.venv/bin/python -m unittest discover -s tests -t .`

## 8. Definition of Done

- The filtered pool is built and its counts are in the manifest.
- Dataset written: `train.jsonl`, `val.jsonl`, `manifest.json`, valid and complete.
- No report straddles the train/val boundary, verified by test.
- The insertion check rejects paraphrases, verified by test.
- No row carries a form-syntax value or a contradicting label — verified by a scan over the
  output, and reported.
- 200 rows sampled and read by eye; the bad ones named in the handoff.
- Tests green.
- Handoff report at `jobs/results/202.md`.

## 9. Handoff report must contain

- Rows produced, and the reason the run stopped (budget, corpus exhausted, or complete).
- Actual total cost and the remaining key balance at the end.
- Filter before/after counts per label, top five casualties.
- Rejection rate by reason, top three.
- A scan confirming zero form-syntax values and zero contradicting labels in the output.
- Twenty rows, input → target, verbatim.
- The 200-row eyeball check, badly-reading rows named.
- An explicit statement that the code checks insertions only and cannot judge naturalness.
- The HF commit SHAs used.

---

## Progress Tracker

### Run 1 — 2026-12-08 — PLANNED

- [x] **APPROVED by Viswa in writing** — 2026-12-08 04:24 UTC, "yes approved for the rule and
      yes do whatever is possible within 10$"
- [ ] Value filter implemented, counts measured
- [ ] Contradiction check implemented
- [ ] Tests green
- [ ] Full run under the $10 key limit
- [ ] Verification: no split straddle, no form values, no contradictions, tests green
- [ ] 200-row eyeball check
- [ ] Handoff report to `jobs/results/202.md`

### Acceptance criteria validated

None yet.
