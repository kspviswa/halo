"""Per-label leak breakdown from a predictions.jsonl. No GPU, no model.

    python eval/per_label_leak.py /tmp/pred_anamika_s0.jsonl

score_leak.py collapses everything into one rate. When a set spans several registers
(clinical vs general prose), the headline hides which identifier types survive. This prints
leaked/scored per label so the difference is attributable.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_leak import build_frequency, leaked_value  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pred)]
    _, common = build_frequency(rows)

    scored: Counter = Counter()
    bad: Counter = Counter()
    for row in rows:
        pred = row.get("prediction", "")
        for ins in row["insertions"]:
            label = ins.get("label", "?")
            scored[label] += 1
            if leaked_value(ins["value"], pred, common):
                bad[label] += 1

    total_s = sum(scored.values())
    total_b = sum(bad.values())
    print(f"{'label':34s} {'leaked':>7s} {'scored':>7s} {'rate':>7s}")
    for label, n in scored.most_common():
        print(f"{label:34s} {bad[label]:7d} {n:7d} {bad[label] / n:7.1%}")
    print(f"{'TOTAL':34s} {total_b:7d} {total_s:7d} {total_b / total_s:7.1%}")


if __name__ == "__main__":
    main()
