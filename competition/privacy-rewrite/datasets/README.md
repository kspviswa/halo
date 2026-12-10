# datasets

The only job in this directory: build dataset3, the training pairs.

- `SPEC.md` — the job spec (job 202). Starts from an empty directory; nothing here is reused
  from an earlier design.

Output, once built:

```
data/dataset3/train.jsonl   100,000 rows
data/dataset3/val.jsonl      10,000 rows
data/dataset3/manifest.json
```

Each row: `input` is a clean passage with identifiers woven in, `target` is that passage
untouched.
