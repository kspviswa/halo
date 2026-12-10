# Anamika — privacy-preserving rewrite

A 0.6B student model that rewrites prose with the personal identifiers removed and the sentence
intact. Submission for the Halo `ft-hf` track.

Qwen3-0.6B with a LoRA adapter, one epoch on 26,142 rows, about seven minutes on one H200.

Clinical held-out, 2,503 rows, three seeds: leaked spans fall from 75.51% to 0.11%.
Frozen 300 general-prose rows, three seeds: 81.00% to 1.12%.

## Layout

```
datasets/   builds the training pairs
train/      the training config the judge reruns, and the data fetcher
eval/       scoring, GGUF and ONNX probes
writeup/    the Hugging Face Space page
```

## Why the target is free

The clean passage is the target. Identifiers are inserted into it, so the pair is exact by
construction: no annotation, no teacher model, no judge.

## Reproduce

```
bash -lc 'python competition/privacy-rewrite/train/fetch_data.py && \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml'
```

Scores any checkpoint in a few minutes with `eval/score_model.py`. Full numbers and run history
are in `RESULTS.md`.
