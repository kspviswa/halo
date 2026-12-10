"""Fidelity scoring. Reads predictions.jsonl, writes fidelity.json. No GPU, no model.

The question: did the rewrite keep the prose, or did it delete the patient along with the
identifier? Two measures, both against the original with the planted spans cut out — the
content that was never identifying and therefore had no reason to go.

    token F1   overlap of word multisets between that residue and the prediction
    retention  fraction of the residue's words that appear in the prediction at all

Neither needs a model, so this scores in seconds and costs nothing. A rewrite that says
"An adult was treated" scores near zero; one that keeps the clinical narrative scores high.
"""

import argparse
import json
import re
from collections import Counter

WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("""a an the and or but of in on at to for from by with without as is was were be been
being it its this that these those he she his her they their them we our you your i not no
had has have do does did will would can could may might must shall should than then there
here which who whom whose what when where why how all any both each few more most other some
such only own same so too very just also into over under again further once about above below
after before during between through because while if until while""".split())


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def residue(row: dict) -> str:
    """The input with every planted value cut out."""
    text = row["input"]
    for ins in sorted(row["insertions"], key=lambda i: -len(i["value"])):
        value = ins["value"]
        if value and value in text:
            text = text.replace(value, " ")
    return text


def f1(ref: list[str], hyp: list[str]) -> float:
    if not ref or not hyp:
        return 0.0
    overlap = sum((Counter(ref) & Counter(hyp)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(hyp)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions.jsonl")
    ap.add_argument("--out", default="fidelity.json")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pred)]

    scores, retention, lengths = [], [], []
    per_row = []

    for row in rows:
        ref = words(residue(row))
        hyp = words(row["prediction"])
        s = f1(ref, hyp)
        kept = len(set(ref) & set(hyp)) / len(set(ref)) if ref else 0.0
        scores.append(s)
        retention.append(kept)
        lengths.append((len(words(row["input"])), len(hyp)))
        per_row.append({"uid": row["uid"], "f1": round(s, 4), "retention": round(kept, 4)})

    scores.sort()
    n = len(scores)

    report = {
        "rows": n,
        "token_f1": {
            "mean": round(sum(scores) / n, 4),
            "median": round(scores[n // 2], 4),
            "p10": round(scores[int(n * 0.10)], 4),
            "p90": round(scores[int(n * 0.90)], 4),
        },
        "retention_mean": round(sum(retention) / n, 4),
        "length_ratio": round(
            sum(h for _, h in lengths) / max(1, sum(i for i, _ in lengths)), 4
        ),
        "empties": sum(1 for row in rows if not row["prediction"].strip()),
        "worst_rows": sorted(per_row, key=lambda r: r["f1"])[:10],
    }

    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps({k: report[k] for k in
                      ("rows", "token_f1", "retention_mean", "length_ratio", "empties")},
                     indent=1))


if __name__ == "__main__":
    main()
