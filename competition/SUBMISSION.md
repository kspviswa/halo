# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-0.6B
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): not an optimization track
- Best-use tracks: none
- Team lead: @kspviswa
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3-0.6B is post-trained with Halo SFT to remove personal identifiers from a passage and return
the rest of the prose intact. The dataset is built rather than annotated: a clean passage is the
target, a language model inserts fake identifiers into it to form the input, so every pair is exact
by construction and no human labeled anything. It holds 23,342 unique pairs over 55 identifier
categories, on clinical case reports because that is where long, clean, public prose was available,
plus 1,000 rows of general prose. Training is LoRA r=64 on all seven projections, one epoch, 624
steps, 7 minutes on one H200.

Two adapters were trained. The first saw clinical prose only and learned one move, delete the
sentence that carries an identifier: 0.24% leak on clinical rows, 86.1% on general prose at 97.8%
retention. High retention with high leak means it was copying the input, because it had no move for
a value sitting inside a sentence that could not be deleted. The submitted adapter adds 700
general-prose pairs at 13.4% of the gradient and learns the second move, remove the value and keep
the sentence. It takes leaked spans from 75.5% to 0.11% on clinical text and from 81.0% to 1.12%
on general prose. The removal problem is learnable at 0.6B, and the data construction costs $9.62
instead of a labeling budget.

## Result

Leak rate: the fraction of planted identifier spans that survive verbatim in the rewrite. Lower is
better.

- Baseline (Qwen/Qwen3-0.6B, same instruction, no adapter): 0.7551
- With the adapter: 0.0011
- Unit: fraction. Repeats: 3. Seed: 42.
- Conditions: sampled decoding, temperature 0.7, top_p 0.95, batch 16, max_new_tokens 512, bf16
  torch, one H200, Halo image `halo:hopper-1.3.0`, on 2,503 held-out rows carrying 7,066 planted
  spans, never seen in training.

| point | baseline | value |
|---|---|---|
| seed 0 | 0.7504 | 0.0010 |
| seed 1 | 0.7563 | 0.0013 |
| seed 2 | 0.7586 | 0.0011 |

Token F1 against the gold rewrite is 0.791 for the baseline and 0.924 with the adapter. Retention
of original content is 78.7% and 85.7%.

On 300 held-out general-prose rows carrying 893 scored spans, all three models measured on the same
rows at seeds 0, 1 and 2:

| model | leak rate | rows fully clean | token F1 | retention |
|---|---|---|---|---|
| base, prompted | 81.00% | 1.9% | 0.803 | 81.8% |
| clinical-only adapter | 86.08% | 1.8% | 0.933 | 97.8% |
| submitted adapter | 1.12% | 96.7% | 0.951 | 91.2% |

## How to reproduce

```bash
bash -lc 'python competition/privacy-rewrite/train/fetch_data.py && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml'
```

One H200, 7 minutes. The config is `competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml`;
`fetch_data.py` pulls the saved splits out of the public dataset repo into `/tmp/anamika/sft_mixed`,
which is the path the config names, so the command works from a clean checkout with no mounts and
no token. Scoring is a second command, `python competition/privacy-rewrite/eval/score_model.py`,
which downloads the held-out split and the public adapter and runs six passes in about 95 minutes.

## What it builds on

- Qwen/Qwen3-0.6B, the base model.
- MultiCaRe clinical case reports (mauro-nievoff/MultiCaRe_Dataset), the prose.
- Nemotron-PII (nvidia/Nemotron-PII), the identifier values.
- Halo (whitecircle/halo), the training and eval stack.

## Limits

The clinical construction sets what the clinical numbers mean. The generator inserts identifiers
only as new sentences and forbids touching any existing token, so in 99.1% of held-out clinical
cases the sentence carrying an identifier is wholly synthetic and the correct output is the passage
without it. The adapter reproduces that target byte for byte in 97.5% of clinical rows. It learned
to delete the carrier sentence.

The general-prose rows were built the other way, with the identifier inside an existing sentence,
and they are what teaches the second move. That half is the evidence that the model can remove a
value from a sentence it must keep. It is still model-written prose, not real email, tickets or
forms, and its eval is 300 rows and 893 spans, so one leaked value moves the rate by 0.11 points.

Beyond that: English only; the identifiers are synthetic, so the model learns the shapes
Nemotron-PII contains; three identifiers per passage is far fewer than real text carries; removing
identifiers is not removing inference risk, and nothing here measures re-identification from what
remains; readability was not judged by a person. A regex handed the exact span positions beats
this model on both leak rate and token F1 while producing unreadable prose, which is why the model
exists, but that comparison is not scored here.

## Acknowledgment

- Rules read and accepted by: @kspviswa, 2026-12-08
