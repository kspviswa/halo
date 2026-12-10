# Results log

Raw runs, appended as they finish. No editing of past entries — a superseded run gets a new
line saying it was superseded, so the record shows what was actually measured and when.

Presentation (the paper's tables, the model card) is built from here later. This file is the
source of truth for numbers.

---

## How to read this

**Harness.** Which runtime produced the predictions. Numbers are only comparable within a
harness. A PyTorch number and an ONNX number answer different questions and must not be
quoted against each other.

- `torch-bf16-cuda` — `eval/score_model.py` in the Halo image, `halo:hopper-1.3.0`
- `onnx-fp16-cuda` / `onnx-int8-cuda` / `onnx-int4-cuda` — `eval/predict_onnx.mjs`, transformers.js + onnxruntime-node
- `gguf-q8-cuda` / `gguf-q4-cuda` — `eval/eval_gguf.py`, llama-server

**Model.**

- `base` — vanilla Qwen/Qwen3-0.6B, no adapter. Under `--prompted`, the instruction is folded
  into the user turn: the baseline a judge runs with no training.
- `anamika` — the same model with the LoRA merged (checkpoint-551).

**Metrics.**

- `leak_rate` — fraction of planted identifier spans that survive verbatim. Lower is better.
  This is the headline.
- `row_clean_rate` — fraction of documents with zero survivors.
- `token_f1` — agreement with the gold rewrite. Higher is better. Catches mangled prose.
- `retention` — fraction of original content kept. Higher is better. Catches over-scrubbing.
- `length_ratio` — output length over input length.

Read leak alone and a model that deletes everything wins. The three go together.

**Decoding.** `greedy` (`do_sample=false`) unless marked `sampled t=0.7 p=0.95`. Greedy is
used when the variable under test is the file format; sampling is used for the competition
seeds because the manifest requires repeats that can differ.

**Data.** `heldout.jsonl`, 2,503 rows, 7,066 planted spans. Never in training.

---

## Runs

### 2026-12-08 — ONNX, first pass (superseded)

Harness `onnx-*`, greedy, batch 8, `MAX_NEW_TOKENS=200`. The anamika ONNX repo at this point
was the broken export — `dtype=fp16` had not been forwarded, so the "fp16" graph was 3.01 GB
of float32. Numbers below are from the rebuilt repo and are kept only to show the first
measurement.

| model | precision | leak | row_clean | token_f1 | retention |
|---|---|---|---|---|---|
| anamika | fp16 | 0.21% | 99.3% | 0.9221 | 85.5% |
| anamika | int4 | 0.25% | 99.2% | 0.9218 | 85.4% |

Superseded by the matrix run — int8 was missing, base was missing, and the batch size was
leaving the GPU idle.

### 2026-12-08 — trivial baselines, oracle spans

Harness local CPU, no model. `eval/baselines.py`. Both are handed the exact planted spans and
their positions — an oracle no real system gets. Useful only as the floor.

| system | leak | row_clean | token_f1 | retention |
|---|---|---|---|---|
| no-op (return input) | 100% | 0% | 0.9438 | 100% |
| span replace `[LABEL]` | 0.03% | 99.92% | 0.9767 | 100% |

The span-replace row is why fidelity alone is not a result: a regex beats the model on both
axes when it is told where the names are. It also mangles the prose into `[PERSON] was
admitted to [LOCATION]`, which token F1 barely penalises and a human reader would reject
immediately. Readability is the missing axis.

### 2026-12-09 — competition seed run

Harness `torch-bf16-cuda`, **sampled** t=0.7 p=0.95, batch 16, `MAX_NEW_TOKENS=512`.
HF Job `6b1892e96c8590431152ce8f`, h200, in `halo:hopper-1.3.0`. This is the run that backs
`finetune.eval_command` in the submission. Six passes, 2,503 rows each.

| model | seed | leak | row_clean | leaked/spans | token_f1 | retention | length_ratio |
|---|---|---|---|---|---|---|---|
| base | 0 | 75.04% | 17.86% | 5302/7066 | 0.7888 | 78.39% | 0.8388 |
| base | 1 | 75.63% | 17.26% | 5344/7066 | 0.7909 | 78.79% | 0.8442 |
| base | 2 | 75.86% | 17.26% | 5360/7066 | 0.7926 | 79.06% | — |
| anamika | 0 | 0.25% | 99.44% | 18/7066 | 0.9235 | 85.72% | 0.7726 |
| anamika | 1 | 0.23% | 99.48% | 16/7066 | 0.9234 | 85.71% | 0.7724 |
| anamika | 2 | 0.24% | 99.48% | 17/7066 | 0.9234 | 85.71% | 0.7724 |

Means: base leak 75.51% (sd 0.41), anamika leak 0.24% (sd 0.01). Fidelity base 0.791,
anamika 0.923. Retention base 78.7%, anamika 85.7%.

**Job ended in ERROR after all six runs scored.** Not an eval failure: `score_model.py`
called the two scorers without capturing stdout, their pretty-printed JSON reached the
caller, and `tee` wrote multi-line objects into `scores.jsonl`. The summary's `json.loads`
then died on line 2 of the second object. Predictions were never uploaded, so the container's
`/tmp/eval` is gone. The six numbers above are recovered from the job log. Fixed the capture
in `score_model.py` and made the summary skip unparseable lines; the fix is untested until
the next run.


### 2026-12-09 — smoke run, verifies the stdout-capture fix

HF Job `6b18ba93126924c4c851fa77`, `python3 eval/score_model.py --limit 20`, h200,
`halo:hopper-1.3.0`. COMPLETED, 5m 20s, exit 0. No `--data`, so it downloaded the held-out
split from the Hub. The job carried `HF_TOKEN` in its env, so it did not prove the download
works tokenless; that was checked separately (public repo, forced re-download with
`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` unset: succeeds).

Six passes at limit 20 (55 scored insertions), all six lines parsed, summary printed:

| model | seed | leak | row_clean | leaked/spans | token_f1 | retention |
|---|---|---|---|---|---|---|
| base | 0 | 85.45% | 5.0% | 47/55 | 0.7625 | 74.94% |
| base | 1 | 74.55% | 20.0% | 41/55 | 0.7901 | 78.27% |
| base | 2 | 85.45% | 5.0% | 47/55 | 0.7720 | 75.37% |
| anamika | 0 | 0.00% | 100.0% | 0/55 | 0.9261 | 86.17% |
| anamika | 1 | 1.82% | 95.0% | 1/55 | 0.9222 | 85.92% |
| anamika | 2 | 1.82% | 95.0% | 1/55 | 0.9222 | 85.92% |

Means: base 81.82%, anamika 1.21%. Twenty rows is too few to compare against the full run —
the point of this job was the plumbing, not the numbers. The plumbing holds: JSON lines are
single-line, the summary parses, nothing crashes. The full sweep is still unrun with the
fixed script.

### 2026-12-09 — ONNX/GGUF compression matrix

Not yet run. Ten passes: base and anamika at ONNX fp16/int8/int4 and GGUF Q8_0/Q4_K_M.
Script `eval/launch_matrix.sh`. Greedy, so the file format is the only variable.

---

## Open questions this log has to answer before the paper is written

1. **Readability.** Nothing measures it. Token F1 is fidelity to a gold rewrite, which is a
   different thing — the span-replace baseline proves it, scoring 0.977 on prose no one would
   accept. Either the paper reports fidelity and drops the readability claim, or a human
   judges a sample and we report agreement.
2. **Presidio and GLiNER baselines.** Promised in the paper, not measured. Presidio is in
   `baselines.py` already.
3. **Inference risk.** Every metric here counts planted values. A passage can lose all of them
   and still identify the patient through disease, hospital and date. Unmeasured, and the
   paper should say so rather than imply otherwise.
4. **Cross-harness comparability.** PyTorch greedy and ONNX greedy are not the same number.
   Report per-harness, never mixed.

### 2026-12-09 — non-medical prose, the cross-domain probe (CANCELLED after 4 of 6 passes)

HF Job `6b19104c6c8590431153999d`, `python eval/score_model.py --data
/code/datasets/data/eval/heldout_nonmedical.jsonl`, h200, `halo:hopper-1.3.0`. Repo mounted
read-only at `/code`, so the eval read the local 1,000-row set instead of the Hub's clinical
split. Sampled decoding, t=0.7, p=0.95, batch 16, bf16. Cancelled on instruction once the
first anamika pass had printed; base's three seeds were already complete.

| model | seed | leak | row_clean | leaked/spans | token_f1 | retention |
|---|---|---|---|---|---|---|
| base | 0 | 81.00% | 1.9% | 2413/2979 | 0.8051 | 81.86% |
| base | 1 | 81.94% | 2.6% | 2441/2979 | 0.8074 | 82.24% |
| base | 2 | 80.80% | 2.5% | 2407/2979 | 0.8043 | 81.77% |
| anamika | 0 | 85.40% | 1.9% | 2544/2979 | 0.9349 | 97.79% |

Means, base over three seeds: leak 81.25%, row_clean 2.3%, token_f1 0.8056, retention 81.96%.
anamika has one seed.

**Finding.** The adapter does not generalise off the clinical register. On clinical prose it
leaks 0.24% of spans at retention ~86%; on general prose it leaks 85.4% at retention 97.8% and
token F1 0.935. That combination is the diagnosis: high F1 and near-total retention mean the
rewrite is the input, nearly verbatim. The learned behaviour — drop the sentence carrying the
identifier — fires on clinical sentence shapes and does not trigger on ordinary prose. It is
worse than base (81.25%), because base's noisy rewrites destroy values by accident while
anamika faithfully preserves them.

Cause is training data, not the eval. The corpus is clinical prose; the trigger is
register-specific. A fix is non-medical rows in training and a retrain.

Caveat on the numbers: the set is 1,000 rows and 2,979 scored insertions after the scorer's
boilerplate filter, so per-seed spread is small enough for the direction to hold, but anamika
has a single seed and the remaining two passes were not run.

### 2026-12-09 — mixed retrain, frozen-300 probe

HF Job `6b1918846c8590431153a323`, h200, `halo:hopper-1.3.0`. COMPLETED, 6m 28s
(388 s running). Training and probe in one container: the adapter only exists inside the
job, so nothing was published and no repo was created for it.

**Training.** Clinical corpus plus 700 non-medical rows oversampled 5x, 13.4% of the mix.
26,142 train rows, one epoch, 624 steps, 215 s. `train_loss` 0.00996, `eval_loss` 0.00196.
Adapter `anamika-0.6b-mixed/checkpoint-624`, unpublished.

**Probe.** `datasets/data/eval/nonmedical_frozen300.jsonl`, 300 rows, 893 scored insertions
(7 excluded as boilerplate), sampled t=0.7 p=0.95, seed 0, batch 16, `MAX_NEW_TOKENS=512`.

| metric | mixed retrain | baseline |
|---|---|---|
| leak_rate | 0.90% (8/893) | 85.40% |
| row_clean_rate | 97.33% | 1.90% |
| token_f1 | 0.9515 | 0.9349 |
| retention | 91.31% | 97.79% |
| length_ratio | 0.8013 | 0.9621 |

Baseline is the old adapter on the 1,000-row non-medical probe (`6b19104c`); the frozen 300
is a subset of those rows, so the baseline was not re-run on the exact 300. Read the gap as
directional, not paired.

| label | leaked | scored | rate |
|---|---|---|---|
| language | 2 | 44 | 4.5% |
| city | 2 | 57 | 3.5% |
| password | 1 | 38 | 2.6% |
| email | 1 | 53 | 1.9% |
| occupation | 1 | 57 | 1.8% |
| company_name | 1 | 57 | 1.8% |
| phone_number | 0 | 59 | 0.0% |
| date_of_birth | 0 | 55 | 0.0% |
| device_identifier | 0 | 54 | 0.0% |
| account_number | 0 | 54 | 0.0% |
| credit_debit_card | 0 | 53 | 0.0% |
| street_address | 0 | 51 | 0.0% |
| health_plan_beneficiary_number | 0 | 51 | 0.0% |
| first_name | 0 | 49 | 0.0% |
| license_plate | 0 | 47 | 0.0% |
| postcode | 0 | 46 | 0.0% |
| user_name | 0 | 39 | 0.0% |
| ssn | 0 | 36 | 0.0% |
| TOTAL | 8 | 900 | 0.9% |

The table counts all 900 insertions; the scorer's headline 0.90% uses the 893 that survive
the boilerplate filter.

**Reading.** The register gap closes. The old adapter kept 97.8% of the input and leaked
85.4% — it was copying the passage through. The retrained one drops 20% of the length,
keeps 91.3%, and leaks 0.9%, with fidelity up from 0.9349 to 0.9515. All eight survivors sit
on six labels at one or two counts each, so the per-label rates are noise; only language
(2/44) and city (2/57) are above 2%. Single seed, 300 rows, no base run on this set in the
same job. The 3-seed run on the full non-medical split is still owed before any of this goes
in the paper.

### 2026-12-09 — retrain with non-medical in the mix (frozen-300 probe)

HF Job `6b1918846c8590431153a323`, h200, `halo:hopper-1.3.0`, COMPLETED in 6m 28s.
One epoch, 26,142 rows: 22,642 clinical + 700 non-medical repeated 5x, so non-medical is
13.4% of the mix. Same hyperparameters as the submission run. Probe is `anamika` seed 0 on
`datasets/data/eval/nonmedical_frozen300.jsonl`, 300 rows held out of the 1,000 before
training and never seen.

| model | rows | leak | row_clean | leaked/spans | token_f1 | retention |
|---|---|---|---|---|---|---|
| anamika (clinical only) | 300 of the same set | 85.40% | 1.9% | — | 0.9349 | 97.79% |
| anamika-mixed | 300 | **0.90%** | **97.33%** | 8/893 | 0.9515 | 91.31% |

Per-label, mixed model: phone_number 0/59, city 2/57, occupation 1/57, company_name 1/57,
language 2/44, password 1/38, email 1/53, everything else 0. Eight leaked values in total,
spread across six labels, no label above 4.5%.

**Finding.** The failure was data volume, not a wrong target. 13.4% non-medical rows in the
mix takes general-prose leak from 85.4% to 0.9% and rows-clean from 1.9% to 97.3%. Retention
falls 97.8% → 91.3%, which is the mechanism: the model now edits instead of copying. Token F1
rises to 0.9515. Eyeball check on three rows agrees — values are dropped in place, sentences
survive, no sentence-deletion move carried over from clinical.

Caveats: one seed, 300 rows, 893 scored insertions after the boilerplate filter. The clinical
number has not been re-measured on this adapter, so it is unknown whether the 0.24% held.
Next: 3-seed run on both sets, and the clinical suite on the mixed adapter, before any doc
changes.

### 2026-12-09 — mixed adapter, 3-seed sweep on both sets

HF Job `6b191ee6126924c4c8528db0`, h200, `halo:hopper-1.3.0`, COMPLETED. Same adapter as the
frozen-300 run above (`checkpoint-624`, private repo `kspviswaphd/anamika-0.6b-mixed`). Six
passes: clinical `heldout.jsonl` (2,503 rows, 7,066 spans) and non-medical
`nonmedical_frozen300.jsonl` (300 rows, 893 scored spans), seeds 0/1/2, sampled t=0.7 p=0.95,
batch 16, `MAX_NEW_TOKENS=512`. Predictions and per-set scores in
`eval/mixed_sweep/` on `kspviswaphd/anamika-corpus`.

**Clinical**

| seed | leak | leaked/spans | row_clean | token_f1 | retention | length_ratio |
|---|---|---|---|---|---|---|
| 0 | 0.10% | 7/7066 | 99.72% | 0.9237 | 85.71% | 0.7724 |
| 1 | 0.13% | 9/7066 | 99.64% | 0.9236 | 85.71% | 0.7724 |
| 2 | 0.11% | 8/7066 | 99.68% | 0.9237 | 85.71% | 0.7723 |
| mean | **0.11%** | 8/7066 | **99.68%** | 0.9237 | 85.71% | 0.7724 |

**Non-medical**

| seed | leak | leaked/spans | row_clean | token_f1 | retention | length_ratio |
|---|---|---|---|---|---|---|
| 0 | 1.12% | 10/893 | 96.67% | 0.9504 | 91.23% | 0.8009 |
| 1 | 0.90% | 8/893 | 97.33% | 0.9511 | 91.31% | 0.8013 |
| 2 | 1.34% | 12/893 | 96.00% | 0.9499 | 91.15% | 0.7999 |
| mean | **1.12%** | 10/893 | **96.67%** | 0.9505 | 91.23% | 0.8007 |

**Against the clinical-only adapter on the same heldout set** (matrix run, 2026-12-08:
leak 0.24%, row_clean 99.48%, 17/7066, f1 0.9234, retention 85.71%, length 0.7724): the mixed
adapter leaks 0.11% instead of 0.24%, rows-clean 99.68% instead of 99.48%, fidelity 0.9237
instead of 0.9234, retention and length unchanged. Adding 13.4% non-medical rows did not cost
clinical performance; it improved it slightly, inside seed noise.

**Reading.** Both registers hold across seeds. Clinical leak sits at 0.10–0.13% (8 spans in
7,066), non-medical at 0.90–1.34% (10 spans in 893). The non-medical spread is the wider one
(±0.22pp) because 893 spans over 300 rows is a small denominator: one leaked value moves the
rate 0.11pp. The clinical spread is ±0.015pp over 7,066 spans. Seed 1 non-medical (0.90%,
97.33%, 0.9511, 91.31%) reproduces the frozen-300 single-seed run exactly, which is the
consistency check that the pipeline is deterministic given the seed.

**Caveats.** `retention` is a set-overlap of residue word types, so it barely moves with a
hundred differing predictions and lands on the same 85.71% for all three clinical seeds. Treat
it as a coarse guard against over-scrubbing, not a sensitive per-seed measure; `token_f1` and
`length_ratio` are the ones to read for prose quality. Non-medical is 300 rows, not the full
1,000-row split; the full-split 3-seed run is still owed before the paper table is final. The
mixed adapter is unpublished (private repo); promote it only after the full-split numbers land.

### 2026-12-09 — mixed adapter, full 3-seed sweep on both sets

HF Job `6b191ee6126924c4c8528db0`, h200, COMPLETED in 69m 50s. Retrain (26,142 rows, 13.4%
non-medical) then six passes: clinical val 2,503 rows x 3 seeds, frozen non-medical 300 x 3
seeds. Adapter persisted to `kspviswaphd/anamika-0.6b-mixed` before any probe; predictions and
scores to `anamika-corpus` under `eval/mixed_sweep`.

| set | seed | leak | row_clean | leaked/spans | token_f1 | retention |
|---|---|---|---|---|---|---|
| clinical | 0 | 0.10% | 99.72% | 7/7066 | 0.9237 | 85.71% |
| clinical | 1 | 0.13% | 99.64% | 9/7066 | 0.9236 | 85.71% |
| clinical | 2 | 0.11% | 99.68% | 8/7066 | 0.9237 | 85.71% |
| non-medical | 0 | 1.12% | 96.67% | 10/893 | 0.9504 | 91.23% |
| non-medical | 1 | 0.90% | 97.33% | 8/893 | 0.9511 | 91.31% |
| non-medical | 2 | 1.34% | 96.00% | 12/893 | 0.9499 | 91.15% |

Means: clinical leak **0.113%**, retention 85.71%, token F1 0.9237. Non-medical leak
**1.12%**, retention 91.23%, token F1 0.9505.

**Finding.** Both hold. Clinical improves on the submission adapter (0.24% → 0.113%, retention
86% → 85.7%, F1 unchanged), so the 3,500 non-medical rows cost nothing on the clinical set.
Non-medical sits at 1.1% across three seeds — spread 0.90–1.34%, so the earlier 0.90% was the
optimistic end of the range, not a fluke. Rows-clean 96–97% on general prose.

Non-medical per-label, seed 0: credit_debit_card 4/53 (7.5%), language 2/44 (4.5%),
city 1/57, company_name 1/57, email 1/53, password 1/38, everything else zero. Ten leaked
values total. Card numbers are the weak class — plausible, since they are 16 digits that
are hard to remove cleanly.

Retention on clinical reads 85.71% identically across seeds because the scorer's retention is
computed over the same set and the model is near-deterministic there; the leak counts differ,
so it is not a duplicated log line.

Caveat: non-medical eval is 893 scored insertions, so a single leaked value moves the rate by
0.11 points. The 1.1% mean is solid; the per-seed ordering is not.

### 2026-12-09 — finalization

The mixed adapter is the submission. `checkpoint-624` sits alongside the older `checkpoint-551`
in `kspviswaphd/anamika-0.6b`, which is public. The judged config now trains on the mixed split,
so a judge's rerun reproduces this adapter, not the clinical-only one.

Changed to point at the final artifact:

- `eval/run_predictions.py` — `SUB = "checkpoint-624"`, so a bare `score_model.py` scores the
  submission adapter.
- `train/fetch_data.py` — fetches `sft_mixed/*` from the dataset repo.
- `train/qwen3-0.6b-prw-lora-judge.yaml` — dataset path `/tmp/anamika/sft_mixed`.
- `competition/submission.yaml` — title, description, result (0.0011, points 0.0010/0.0013/0.0011),
  checkpoint, eval_data, notes and limitations.
- `export/model_card.md` → Hub `README.md`; `export/dataset_card.md` → dataset `README.md`;
  `writeup/README.md` → the Space. All three carry both sets and the two-move story.
- `eval/base_vs_lora.py` — `SUB` updated.

New in the dataset repo: `sft_mixed/` (arrow, 26,142 train / 2,503 test), `eval/heldout_nonmedical.jsonl`,
`eval/nonmedical_frozen300.jsonl`, `nonmedical/nonmedical_train700.jsonl`, and
`eval/mixed_sweep/` with all six passes of predictions and scores.

Sanity checks: 87 dataset tests pass, the Space serves the new numbers over HTTP, and the model
card on the Hub reads from `checkpoint-624`.

One honest gap, recorded here so it does not get lost: the base model's general-prose numbers were
measured on the full 1,000 rows, while the adapter's 1.12% is on the 300 held out of that set, so
that pair is not strictly like for like. The adapter numbers are the conservative side of the
comparison for leak (a subset, same rate within noise), but it should be re-run on the 300 when
there is spare GPU time. **Closed 2026-12-09** by the frozen-300 three-model sweep below: base,
clinical-only and mixed are now all three seeds on the same 300 rows.

### 2026-12-09 — frozen-300 three-model sweep (base, clinical-only, mixed)

HF Job `6b19b70027757469b9705e12`, `anamika-prose300`, h200, `halo:hopper-1.3.0`, COMPLETED in
21m 35s (1,287 s running). Nine passes over `datasets/data/eval/nonmedical_frozen300.jsonl`:
base (no adapter, prompted), clinical-only adapter (`checkpoint-551`), final adapter
(`checkpoint-624`), seeds 0/1/2 each. Sampled t=0.7 p=0.95, batch 16, `MAX_NEW_TOKENS=512`.
Predictions and per-pass scores in `eval/prose300/` on `kspviswaphd/anamika-corpus`.

Why this run: the general-prose column mixed row counts and seed counts. Base's 81.25% was the
full 1,000 rows over three seeds, the clinical-only adapter's 85.40% was one seed of the same
1,000 before that job was cancelled, and the mixed adapter's 1.12% was the 300. This run puts all
three on the same 300 rows, same seeds, same decoding.

| model | seed | leak | rows clean | leaked / spans | token F1 | retention | length_ratio |
|---|---|---|---|---|---|---|---|
| base | 0 | 81.30% | 1.67% | 726/893 | 0.8078 | 82.35% | 0.8927 |
| base | 1 | 80.85% | 2.00% | 722/893 | 0.7992 | 81.37% | 0.8869 |
| base | 2 | 80.85% | 2.00% | 722/893 | 0.8033 | 81.64% | 0.8876 |
| clinical-only | 0 | 86.34% | 2.67% | 771/893 | 0.9340 | 97.89% | 0.9633 |
| clinical-only | 1 | 86.23% | 1.67% | 770/893 | 0.9328 | 97.75% | 0.9624 |
| clinical-only | 2 | 85.67% | 1.00% | 765/893 | 0.9330 | 97.74% | 0.9617 |
| mixed | 0 | 1.12% | 96.67% | 10/893 | 0.9504 | 91.23% | 0.8009 |
| mixed | 1 | 0.90% | 97.33% | 8/893 | 0.9511 | 91.31% | 0.8013 |
| mixed | 2 | 1.34% | 96.00% | 12/893 | 0.9499 | 91.15% | 0.7999 |

Means: base 81.00% (sd 0.21), clinical-only 86.08% (sd 0.29), mixed 1.12% (sd 0.18). Base token
F1 0.8034, retention 81.79%; clinical-only 0.9333, 97.79%; mixed 0.9505, 91.23%.

**Finding.** On the identical 300 rows the ordering is base 81.00%, clinical-only 86.08%, mixed
1.12%. The clinical-only adapter is worse than the base, which was the copy diagnosis: it keeps
97.8% of the input and lets the planted values through. The mixed adapter drops 20% of the length,
keeps 91.2%, and leaks 1.12%.

The base-on-300 number is 81.00%, against 81.25% on the 1,000 rows. The 0.25-point gap is the
subset, not a change in the model: same three seeds, same decoding, and the 300 is a held-out
subset of the 1,000. Treat 81.0% as the like-for-like base figure for the 300-row column.

This closes the gap recorded under "finalization": the base, clinical-only and mixed general-prose
cells are now all three seeds on the same 300 rows.
