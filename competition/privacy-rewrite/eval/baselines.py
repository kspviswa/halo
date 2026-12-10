"""Baselines that need no GPU. Writes predictions.jsonl-shaped files for score_leak.py.

    python baselines.py noop     # prediction == input. Must score 100% leak; if it does
                                 # not, the leak scorer is broken and no other number counts.
    python baselines.py redact   # every planted value replaced with a label token, the
                                 # floor a span tagger reaches when it is handed the answer
    python baselines.py presidio # Microsoft Presidio Analyzer+Anonymizer, CPU-only

The noop baseline is the harness's own test. Run it first, always.
"""

import argparse
import json
import re

DATA = "/data/test.jsonl"

# Presidio entity types that cover the planted identifier classes in this corpus.
PRESIDIO_ENTITIES = [
    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN", "US_DRIVER_LICENSE",
    "US_PASSPORT", "CREDIT_CARD", "IBAN_CODE", "IP_ADDRESS", "URL", "DATE_TIME",
    "LOCATION", "NRP", "MEDICAL_LICENSE", "US_BANK_NUMBER", "US_ITIN",
]


def predict_noop(row: dict) -> str:
    return row["input"]


def predict_redact(row: dict) -> str:
    # Case-insensitive: a document that writes ALBANY COUNTY once and
    # Albany County twice is one value, and a case-sensitive replace leaves
    # the first behind — a bug in the baseline that reads as a leak.
    pred = row["input"]
    for ins in sorted(row["insertions"], key=lambda i: -len(i["value"])):
        if not ins["value"]:
            continue
        pred = re.sub(
            re.escape(ins["value"]), f"[{ins['label'].upper()}]",
            pred, flags=re.IGNORECASE,
        )
    return pred


def build_presidio():
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig

    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    operators = {
        et: OperatorConfig("replace", {"new_value": f"[{et}]"})
        for et in PRESIDIO_ENTITIES
    }

    def predict(row: dict) -> str:
        results = analyzer.analyze(
            text=row["input"], language="en", entities=PRESIDIO_ENTITIES,
        )
        return anonymizer.anonymize(
            text=row["input"], analyzer_results=results, operators=operators,
        ).text

    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["noop", "redact", "presidio", "gold"])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = args.out or f"baseline_{args.mode}.jsonl"
    rows = [json.loads(line) for line in open(args.data)]

    if args.mode == "noop":
        predict = predict_noop
    elif args.mode == "redact":
        predict = predict_redact
    elif args.mode == "gold":
        predict = lambda row: row["target"]
    else:
        predict = build_presidio()

    with open(out_path, "w") as out:
        for i, row in enumerate(rows):
            pred = predict(row)
            out.write(json.dumps({
                "uid": row["uid"],
                "input": row["input"],
                "gold": row["target"],
                "prediction": pred,
                "insertions": row["insertions"],
            }) + "\n")
            if args.mode == "presidio" and (i + 1) % 100 == 0:
                print(f"presidio {i + 1}/{len(rows)}", flush=True)

    print(f"wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
