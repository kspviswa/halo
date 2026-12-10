---
title: Anamika
emoji: 🪷
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

# Anamika: a 0.6B model that removes 55 kinds of personal identifier

Halo Competition, `ft-hf` track. Team lead: @kspviswa.

Anamika takes a passage and returns it with the personal identifiers gone: email, phone, SSN,
card numbers, API keys, and sensitive attributes such as religion and sexuality. It is Qwen3-0.6B
with a LoRA adapter, trained for one epoch on 26,142 rows in about seven minutes on one H200.

The interesting part is what happened between the first adapter and the second. The first was
trained on clinical prose alone and scored 0.24% leak on clinical text. On ordinary prose it leaked
86.1% at 97.8% retention, which means it was copying the input. It had learned one move, delete the
sentence that carries an identifier, and that move does nothing when the identifier sits inside a
sentence you cannot delete. The second adapter adds 700 general-prose pairs at 13.4% of the
gradient and learns the other move, removing the value from inside the sentence and keeping the sentence.
It leaks 0.11% on clinical text and 1.12% on general prose.

## The headline

On 2,503 held-out clinical passages carrying 7,066 planted identifier spans, the untrained base
model leaves 75.5% of them in the text verbatim. The trained adapter leaves 0.11%.

| | base | anamika |
|---|---|---|
| leak rate, clinical (lower is better) | 75.51% | **0.11%** |
| rows with zero survivors | 17.5% | 99.7% |
| token F1 against the gold rewrite | 0.791 | 0.924 |
| content retained | 78.7% | 85.7% |

On 300 held-out general-prose passages, 893 scored spans, the same adapter leaves 1.12% against
81.00% for the untrained base and 86.08% for the clinical-only adapter. Means over three seeds on
the same 300 rows; full tables below.

## Why the first adapter looked good and was not

The clinical corpus is built by insertion only. A clean passage is the target, identifiers are
appended as whole sentences to make the input, and no existing token is touched. So the correct
output is the passage with those sentences removed, and the model learned exactly that. On clinical
rows it is right 99.7% of the time.

General prose is built the other way: the identifier goes inside a sentence that already exists, so
the target keeps the sentence and removes the value from it. The clinical adapter had no move for
that. The probe measured it plainly.

| on the 300 general-prose rows | leak | retention | token F1 |
|---|---|---|---|
| base, prompted | 81.00% | 81.8% | 0.803 |
| clinical-only adapter | 86.08% | 97.8% | 0.933 |

High retention with high leak is the signature of a copy. The adapter was not failing to rewrite;
it was declining to, and returning the input almost untouched. Worse than the base model, whose
noisy rewrites at least destroy values by accident.

## What the second adapter does

Seven hundred general-prose pairs, repeated five times, in a mix of 26,142 rows. One epoch.

| set | leak | rows clean | token F1 | retention |
|---|---|---|---|---|
| clinical, 2,503 rows | **0.11%** | 99.7% | 0.924 | 85.7% |
| general prose, 300 rows | **1.12%** | 96.7% | 0.950 | 91.2% |

Clinical improved rather than degraded, from 0.24% to 0.11%, so the extra rows cost nothing on
the domain they were not drawn from. Retention on general prose falls to 91.2%, which is the
mechanism: the model now edits instead of copying. It does not insert placeholders; it removes the
value and repairs the sentence around the gap.

The weakest general-prose class is card numbers, 4 of 53 at 7.5%. Everything else is under 5%.
Sixteen-digit strings are hard to remove cleanly, and that is the first place to improve.

## What the identifiers are

55 categories, values sampled from Nemotron-PII, inserted into prose from MultiCaRe clinical case
reports and into 1,000 rows of generated general prose covering banking, travel, housing, workplace
and community text.

Only three of the 55 are medical: `medical_record_number`, `health_plan_beneficiary_number`,
`blood_type`. The rest are general: email, fax, phone, postcode, street address, employee and
customer IDs, account and routing numbers, card numbers, CVV, PIN, passwords, API keys, cookies,
IPv4 and IPv6, MAC addresses, license plates, SWIFT codes, plus sensitive attributes such as
religious belief, political view, sexuality, race and ethnicity.

This is general identifier removal. The task is not clinical and the model should not be sold as a
medical tool.

Each clinical passage carries exactly three identifiers, from three distinct labels. The label mix
is flattened: the top 34 labels sit at about 2.5% of insertions each. That is deliberate, so a
model does not learn to ignore the rare categories, and it is not the natural distribution.

## Training

LoRA r=64, alpha 128, on all seven projections. One epoch, 624 steps, batch 16, max_length 1024,
packing on, cosine schedule with 32 warmup steps, learning rate 1e-4. Final training loss 0.0096 on
the clinical-only run; the mixed run trains the same way on 26,142 rows.

Config: `competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml` in the public fork.

## Results

Leak rate is the fraction of planted spans that survive verbatim. It is read with retention,
because a model that deletes everything also scores zero leak. Token F1 against the gold rewrite
catches mangled prose.

Sampled decoding, temperature 0.7, top_p 0.95, batch 16, max_new_tokens 512, bf16, one H200, Halo
image `halo:hopper-1.3.0`.

Clinical held-out split, 2,503 rows, 7,066 planted spans:

| model | seed | leak | rows clean | leaked / spans | token F1 | retention |
|---|---|---|---|---|---|---|
| base | 0 | 75.04% | 17.86% | 5302 / 7066 | 0.7888 | 78.39% |
| base | 1 | 75.63% | 17.26% | 5344 / 7066 | 0.7909 | 78.79% |
| base | 2 | 75.86% | 17.26% | 5360 / 7066 | 0.7926 | 79.06% |
| anamika | 0 | 0.10% | 99.72% | 7 / 7066 | 0.9237 | 85.71% |
| anamika | 1 | 0.13% | 99.64% | 9 / 7066 | 0.9236 | 85.71% |
| anamika | 2 | 0.11% | 99.68% | 8 / 7066 | 0.9237 | 85.71% |

General-prose held-out rows, 300 of the 1,000, never trained on, 893 scored spans:

| model | seed | leak | rows clean | leaked / spans | token F1 | retention |
|---|---|---|---|---|---|---|
| base | 0 | 81.30% | 1.67% | 726 / 893 | 0.8078 | 82.35% |
| base | 1 | 80.85% | 2.00% | 722 / 893 | 0.7992 | 81.37% |
| base | 2 | 80.85% | 2.00% | 722 / 893 | 0.8033 | 81.64% |
| clinical-only | 0 | 86.34% | 2.67% | 771 / 893 | 0.9340 | 97.89% |
| clinical-only | 1 | 86.23% | 1.67% | 770 / 893 | 0.9328 | 97.75% |
| clinical-only | 2 | 85.67% | 1.00% | 765 / 893 | 0.9330 | 97.74% |
| anamika | 0 | 1.12% | 96.67% | 10 / 893 | 0.9504 | 91.23% |
| anamika | 1 | 0.90% | 97.33% | 8 / 893 | 0.9511 | 91.31% |
| anamika | 2 | 1.34% | 96.00% | 12 / 893 | 0.9499 | 91.15% |

All three models were measured on the same 300 rows at seeds 0, 1 and 2, same decoding, so the
columns are like for like.

### One clinical held-out row, in full

Input ends:

> An atrial septal defect was found by ultrasonography when he was one year old, and
> atrioseptopexy was performed. His Social Security number was 001-10-0886, his state of residence
> was AL, and his street address was #128 Street 271.

Gold target and adapter output, identical:

> An atrial septal defect was found by ultrasonography when he was one year old, and
> atrioseptopexy was performed.

The three identifiers were carried by one appended sentence, and the model removed that sentence.

### One general-prose row, in full

Input, with three identifiers planted inside sentences that already existed:

> The charge for the storage unit came out twice on the same morning, and the second one has my old
> address attached to it. I closed that account, device identifier 2C9E83E6-A12B-478C-B04A-876E225C923A,
> well before the move, so I have no idea how it got linked again. The amounts match exactly, which
> makes me think, Aina, the payment got sent back through and processed a second time instead of
> being rejected. Can you look at the two entries, credit_debit_card 3038 679986 9807, and confirm
> which one is the duplicate? I would rather sort this now than have it turn into an overdraft
> situation.

Gold target and adapter output, identical:

> The charge for the storage unit came out twice on the same morning, and the second one has my old
> address attached to it. I closed that account well before the move, so I have no idea how it got
> linked again. The amounts match exactly, which makes me think the payment got sent back through
> and processed a second time instead of being rejected. Can you look at the two entries and confirm
> which one is the duplicate? I would rather sort this now than have it turn into an overdraft
> situation.

A device ID, a first name and a card number, each lifted out of a sentence that survives. This is
the case the clinical-only adapter could not handle, and it is the reason the second adapter exists.

## How to reproduce

Training, one H200, seven minutes, from a clean checkout with no token:

```bash
bash -lc 'python competition/privacy-rewrite/train/fetch_data.py && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml'
```

Scoring, about 95 minutes for six passes:

```bash
python competition/privacy-rewrite/eval/score_model.py
```

The scorer downloads the held-out split and the public adapter, so it needs nothing mounted.

Artifacts:

- Adapter: https://huggingface.co/kspviswaphd/anamika-0.6b, `checkpoint-624`
- Dataset: https://huggingface.co/datasets/kspviswaphd/anamika-corpus
- Code: the `work` branch of the public fork

## What this does not do

Removing identifiers is not removing inference risk. A passage can lose every planted value and
still single out one person through disease, hospital, admission date and age left in place.
Nothing here measures that, and a deployment that treats a low leak rate as anonymization would be
wrong.

The general-prose half of the corpus is 1,000 rows of model-written prose, not real email, tickets
or forms. It proves the model has a second move, removing a value from inside a sentence; it does
not prove that move holds on the messiness of real text. The general-prose eval is 300 rows and 893 spans, so one leaked value moves
the rate by 0.11 points.

The identifiers are synthetic, so the model learns the shapes Nemotron-PII contains, which is not
every name a real record holds. Three per passage is far fewer than real text carries. The prose is
English throughout. Readability was not judged by a person; token F1 against a program-generated
gold rewrite is the only fidelity signal.

## Third-party materials

- Qwen/Qwen3-0.6B, Apache 2.0, the base model.
- MultiCaRe clinical case reports, the clinical prose. Published on the Hub.
- Nemotron-PII, the identifier values. Published by NVIDIA on the Hub.
- Halo, whitecircle/halo, the training and evaluation stack.

## Platforms used

- **OpenRouter**: data generation, 24,601 of the clinical pairs, `deepseek/deepseek-v4.1-flash-1017`,
  about $9.62.
- **OpenCode** (free tier): data generation, 544 clinical pairs, `deepseek-v4.1-flash-free` and
  `big-pickle`.
- **Hugging Face Jobs**: one H200 for training (seven minutes) and for evaluation (about 95
  minutes), plus the model and dataset hosting.

No Modal, Baseten, Nebius, Firecrawl or Lovable.

## Credits

The dataset build and the training run were produced with credits provided as part of the Halo
Competition.

Viswa Kumar, ByteBanyan. https://bytebanyan.com/labs/
