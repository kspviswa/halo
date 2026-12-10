# SPEC — FREE-MODEL EXTENSION: push dataset3 toward 100,000 rows at zero cost

**STATUS: PLANNED. NOT ARMED.**
Nothing runs until Viswa records written approval in the Progress Tracker at the bottom.

**Scope: `competition/privacy-rewrite/datasets/` only.** The parent repo is not yours to modify.

**This is job 204.** Job 203 built the pilot (200 rows). Job 202 built 24,601 rows for $8.86 on a
paid OpenRouter model. This job continues the same construction using **free OpenCode Zen models**,
and runs until the free quota dies. There is no dollar budget. The ceiling is the free tier.

---

## 1. What already exists, and what you must reuse

```
data/dataset3/train.jsonl   22,172 rows
data/dataset3/val.jsonl      2,429 rows
data/dataset3/manifest.json
```
24,601 rows from 3,280 distinct case reports. 73,803 distinct `(label, value)` insertions, all
distinct. 32 tests green. The value pool holds 267,103 eligible values, so 193,300 remain unused.

Reuse, do not rewrite:
- `prw/values.py` — the filtered value pool and the deterministic draw order
- `prw/passages.py` — MultiCaRe passage iteration
- `prw/text.py` — the insertion-only diff check
- `prw/config.py` — paths, constants
- `clean_pass.py` — the residual-defect predicates, as a post-filter

Write new:
- `prw/free_client.py` — the batched free-model client
- `build_free.py` — the CLI
- `merge_datasets.py` — union of dataset3 and the free run into one verified dataset

## 2. The two facts I measured before writing this spec

**Free models are reachable through the `opencode` CLI with no key.** All of these answered a
one-line probe on 2026-12-08 06:10 UTC:

```
big-pickle, deepseek-v4.1-flash-free, flint-40b-free, hy4-flash-free, iceman-free,
mimo-v2.6-flash-free, nemotron-3.5-lightning-free, seaglass-alpha-free, tidepool-alpha-free,
tinsel-alpha-free, subq-savant-1.4-free, google/gemma-4-31b-it:free,
nvidia/nemotron-3.5-lightning:free, particle-ai/particle-1:free
```

**The limit is tokens, not requests.** A 9,705-token call failed with
`AI_APICallError: Free usage limit reached` while tiny calls kept working seconds later. So the
quota is consumed by volume, and the way to get rows per unit of quota is to make every call do
real work — batch many passages per invocation, keep the prompt lean, and never attach a file (a
file attach makes the agent call a read tool, which cost 9,705 tokens for a two-passage test).

**Measured throughput.** One invocation, five passages inline, 8 seconds, correct JSON array, all
five insertions valid. Process spawn is ~5–7 s, so batching is what makes this viable.

## 3. The client

`prw/free_client.py` shells out to the CLI. No HTTP, no key, no Zen endpoint.

```
opencode run -m opencode/<model> --format json "<prompt>"
```

Parse the `{"type":"text","part":{"text":...}}` events out of stdout; the last such event holds
the answer. Ignore every other event type.

**Prompt shape.** Inline only. One JSON block, N passages, one instruction, demand a JSON array
back. No file attach. No tool use. The measured prompt that works:

```
You are a text transformation tool. For each of the N passages below, insert its listed
values naturally into the prose, changing nothing else. Return ONLY a JSON array of objects
with keys id and rewritten. No prose, no code fence.
1: id=<uid> | values: label=value, label=value | passage: <text>
2: ...
```

**Batch size.** Start at **20** passages per call. Drop to 5 after two consecutive parse failures,
to 1 after two more. Never go back up within a model.

**Concurrency.** Run **4 workers** in parallel, each its own invocation. On the first
`Free usage limit reached` from any worker, drop to 2. On the next, drop to 1. This finds the
quota's shape without wasting it on retries.

**Model rotation.** On `Free usage limit reached` for a model, mark it exhausted for the rest of
the run and move to the next in this order:

```
deepseek-v4.1-flash-free   # same family as the paid model — keeps the dataset consistent
big-pickle
flint-40b-free
hy4-flash-free
iceman-free
mimo-v2.6-flash-free
nemotron-3.5-lightning-free
seaglass-alpha-free
tidepool-alpha-free
tinsel-alpha-free
subq-savant-1.4-free
google/gemma-4-31b-it:free
nvidia/nemotron-3.5-lightning:free
particle-ai/particle-1:free
```

When every model is exhausted, stop cleanly. That is the expected ending, not a failure.

**Transient errors.** A timeout, an empty output or a malformed JSON is a rejection, not an
exhaustion. Retry the batch once at a smaller size, then move on. Log every rejection with its
reason.

## 4. Rules that must not be broken

These carry over from job 202 unchanged. They are not negotiable because a free model is doing
the insertions.

1. **The target is the source passage, byte-identical.** No model writes a target.
2. **Insertions only.** Check with `difflib.SequenceMatcher` over word tokens; reject any opcode
   that is `delete` or `replace`. This proves the prose survived. It does **not** prove the result
   reads well, and no code or report may claim that it does.
3. **No form-syntax values.** Apply the predicate from `prw/values.py` and, on the finished rows,
   the residual predicates from `clean_pass.py` — a coordinate written with a space, and a value
   that is a sentence fragment.
4. **No contradicting labels.** Do not insert `age`, `gender`, `city`, `state`, `country` or `date`
   into a passage that already states one. Reuse `existing_labels()`.
5. **Split by report, never by passage.** A report in dataset3 keeps its split. A new report gets
   the same deterministic assignment function. No report may appear in both.
6. **No report may be reused across dataset3 and the free run.** Skip every `source_doc` already
   present in dataset3.
7. **No `(label, value)` pair may be reused across dataset3 and the free run.** Continue the draw
   from the manifest's `value_to_rows`.
8. **Deterministic.** No `random`. Same inputs, same output.
9. **No git remote, no fork, no Hugging Face dataset repo, no push.**
10. **No rule-based rewriter standing in for the model.** If the model returns nothing usable, the
    row is rejected. It is never synthesised.

## 5. Output

```
data/dataset3b/
  train.jsonl
  val.jsonl
  manifest.json
```

Same row schema as dataset3, plus `"model": "<opencode model id>"` so the provenance of every row
is recorded. `manifest.json` records: per-model row counts, per-model rejections by reason, the
batch sizes used, the concurrency at each point, wall-clock time, total invocations, and the reason
the run stopped (`quota_exhausted`, `target_reached`, or `corpus_exhausted`).

Write incrementally. Append a row the moment it passes validation; never hold 100,000 rows in
memory and never rewrite the whole file per row. Snapshot a full manifest every 500 rows.

## 6. Merge and verification

`merge_datasets.py` reads dataset3 and dataset3b, unions them, drops any duplicate report, and
writes:

```
data/dataset_final/
  train.jsonl
  val.jsonl
  manifest.json
```

Verification runs on `dataset_final`, not on the parts:

- zero rows where `target` is not the source passage
- zero reports straddling train and val
- zero insertion failures
- zero form-syntax values
- zero residual defects (space coordinate, sentence slice)
- zero contradicted labels
- zero repeated `(label, value)` pairs
- zero no-op rows where input equals target

Keep the existing 32 tests green and add: the free client parses a `--format json` transcript;
the client marks a model exhausted on the quota string; the merge drops a duplicate report; the
merge preserves dataset3's split assignment.

Run with `.venv/bin/python -m unittest discover -s tests -t .`

## 7. Definition of Done

- `data/dataset3b/` written and valid.
- `data/dataset_final/` merged and verified, every check above at zero.
- 200 rows of the free run read by eye, badly-reading rows named.
- Tests green.
- Handoff report at `jobs/results/204.md`.

## 8. Handoff report must contain

- Total rows, split counts, and the reason the run stopped.
- Rows per model, and which models were exhausted in order.
- Total invocations, wall-clock time, mean rows per invocation.
- Rejection counts by reason and by model.
- The verification table: every check, its count, all zero.
- Twenty rows, input → target, verbatim, including at least five from a model other than
  deepseek.
- The 200-row eyeball check, badly-reading rows named.
- An explicit statement that the code checks insertions only and cannot judge naturalness.
- The exact command used to invoke the model, so the run is reproducible.

---

## Progress Tracker

### Run 1 — 2026-12-08 — PLANNED

- [x] **APPROVED by Viswa in writing** — 2026-12-08 06:06 UTC, "cut another SDD job for same
      dataset generation but this use a free model in OC"
- [ ] Free client written, batching working
- [ ] Model rotation on quota exhaustion
- [ ] Free run executed to quota exhaustion or 100,000 total
- [ ] Merge and verification, all checks zero
- [ ] 200-row eyeball check
- [ ] Handoff report to `jobs/results/204.md`

### Acceptance criteria validated

None yet.
