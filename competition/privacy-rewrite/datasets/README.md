# datasets

Builds the training pairs.

Each row: `input` is a clean passage with fake identifiers woven in, `target` is that passage
untouched. The target is free — it is the source text, so no annotation is involved.

```
build_pilot.py     small run, checks the pipeline end to end
build_full.py      the main run, paid model
build_free.py      continuation on the free tier
merge_datasets.py  fold the parts into one split
make_sft_data.py   turn the pairs into the SFT split the trainer reads
```

Output, `data/dataset_final/`:

```
train.jsonl   22,642 rows
val.jsonl      2,503 rows
manifest.json  accepted rows, distinct pairs, insertion counts
```

`make_sft_data.py` then mixes in the 700 general-prose pairs, repeated five times, for the
26,142-row split the judge config trains on.

`prw/` holds the generator package. `tools/` builds the general-prose rows. `tests/` covers the
value pools, the insertion rules and the split logic.
