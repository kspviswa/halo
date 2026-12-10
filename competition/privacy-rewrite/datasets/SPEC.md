# datasets — two jobs

There is no pause or resume in the job workflow, so the work is split in two.

| file | job | what it does |
|---|---|---|
| `spec-pilot.md` | 203 | builds the pipeline, produces 200 rows, measures cost. Ceiling $2. |
| `spec-full.md` | 202 | reuses that pipeline, produces 110,000 rows. Budget = the pilot's approved projection. |

Job 202 does not start until job 203 is closed and Viswa has approved its projection.

Both specs carry the same non-negotiable rules: split by report, deterministic, the target is
the source passage byte-identical, insertions only, every dataset2 value used.

Output:

```
data/dataset3/train.jsonl   100,000 rows
data/dataset3/val.jsonl      10,000 rows
data/dataset3/manifest.json
```
