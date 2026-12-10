# Privacy-preserving rewrite — entry one

This repo produces the model. It is the submission: a small student model that rewrites text
so that personal identifiers are gone while the prose survives.

## Layout

```
privacy-rewrite/
  datasets/     build dataset3 — the training pairs (see datasets/SPEC.md)
  train/        Halo training config and run notes
  eval/         scoring of the trained model
```

## Where the work is now

`datasets/SPEC.md` — job 202, status planned. Builds 110,000 input/target pairs from clean
clinical prose (MultiCaRe) with fake identifiers (Nemotron-PII) woven in.

## Why the target is free

The clean passage is the target. Identifiers are inserted into it, so the pair is exact by
construction: no annotation, no teacher model, no judge.
