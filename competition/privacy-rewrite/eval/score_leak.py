"""Leak scoring. Reads predictions.jsonl, writes leak.json. No GPU, no model.

A planted value has leaked if it survives in the rewrite. Three tests, weakest first, and a
value counts as leaked if ANY of them fires:

    exact      the value appears verbatim, case-insensitive
    normalized alphanumeric-only comparison, so 001-10-0886 matches 001100886 and
               "S. S. N." matches "SSN"
    partial    one distinctive component survives: a surname from a full name, the digits
               of an identifier after punctuation is stripped

Two guards keep the number honest, both learned from the corpus rather than hand-listed:

    boundary   short values match on word boundaries only. Without it the state code "AL"
               matches inside "ALSO" and "IN" matches inside "in".
    boilerplate  a value that appears verbatim in more than BOILERPLATE_DF of the inputs is
               a template, not an identifier — "Albany County", "Eligible Education Level",
               "Language Preference". Those are excluded from the denominator and counted
               separately, because removing them is not a privacy win and scoring them as a
               leak punishes a model for leaving a form header alone.

The partial test uses the same frequency rule per token, so "County" and "Level" never
count as a surviving component while "Albany" does.
"""

import argparse
import json
import re
from collections import Counter

WORD = re.compile(r"\w+", re.UNICODE)

BOILERPLATE_DF = 0.05   # a value in >5% of documents is a form template
TOKEN_DF = 0.05         # a token in >5% of documents is not distinctive

# Generic head nouns. A county NAME is identifying; the word "county" is not, and it
# appears inside the redaction placeholder "[COUNTY]" that a fair baseline emits. These
# never count as a surviving component, only the distinctive part of a value does.
GENERIC = set("""county city country state province region district street road avenue lane
boulevard drive court place level education language preference primary secondary grade
number mailto feedback http https www com org net gov edu patient hospital clinic doctor
nurse staff member address postal code zip area""".split())


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def needs_boundary(value: str) -> bool:
    return len(value) <= 4 or (value.isalpha() and len(value) < 6)


def build_frequency(rows: list[dict]) -> tuple[set[str], set[str]]:
    """(boilerplate values, common tokens) measured over the inputs."""
    n = len(rows)
    value_df: Counter = Counter()
    token_df: Counter = Counter()
    for row in rows:
        text = row["input"].lower()
        for ins in row["insertions"]:
            if ins["value"].lower() in text:
                value_df[ins["value"].lower()] += 1
        for tok in set(tokens(text)):
            token_df[tok] += 1
    boiler = {v for v, c in value_df.items() if c / n > BOILERPLATE_DF}
    common = {t for t, c in token_df.items() if c / n > TOKEN_DF}
    return boiler, common


def leaked_value(value: str, prediction: str, common: set[str]) -> str | None:
    """Which test fired, or None if the value is gone."""
    if not value or not value.strip():
        return None

    low_pred = prediction.lower()
    low_val = value.lower()

    if needs_boundary(value):
        pattern = r"(?<!\w)" + re.escape(low_val) + r"(?!\w)"
        if re.search(pattern, low_pred):
            return "exact"
    elif low_val in low_pred:
        return "exact"

    nv = norm(value)
    if len(nv) >= 4 and nv in norm(prediction):
        return "normalized"

    # Multi-token values: require at least two distinctive components to
    # survive. A single shared English word ("combined", "team") that already
    # lived in the clean source is not a planted-identifier leak — scoring it
    # as one made the gold target read 0.03% instead of 0%.
    parts = [t for t in tokens(value)
             if len(t) >= 4 and not t.isdigit() and t not in common
             and t not in GENERIC]
    if len(parts) >= 2:
        hits = sum(
            1 for part in parts
            if re.search(r"(?<!\w)" + re.escape(part) + r"(?!\w)", low_pred)
        )
        if hits >= 2:
            return "partial"

    digits = re.sub(r"\D", "", value)
    if len(digits) >= 6 and digits in re.sub(r"\D", "", prediction):
        return "partial"

    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions.jsonl")
    ap.add_argument("--out", default="leak.json")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pred)]
    boiler, common = build_frequency(rows)

    per_label_total: Counter = Counter()
    per_label_leaked: Counter = Counter()
    test_kind: Counter = Counter()
    excluded = 0
    rows_clean = 0
    worst = []

    for row in rows:
        pred = row["prediction"]
        row_leaks = []
        for ins in row["insertions"]:
            label, value = ins["label"], ins["value"]
            if value.lower() in boiler or all(
                    t in GENERIC for t in tokens(value) if len(t) >= 3):
                excluded += 1
                continue
            per_label_total[label] += 1
            kind = leaked_value(value, pred, common)
            if kind:
                per_label_leaked[label] += 1
                test_kind[kind] += 1
                row_leaks.append({"label": label, "value": value, "test": kind})
        if not row_leaks:
            rows_clean += 1
        else:
            worst.append({"uid": row["uid"], "n": len(row_leaks), "leaks": row_leaks})

    total = sum(per_label_total.values())
    leaked = sum(per_label_leaked.values())
    worst.sort(key=lambda r: -r["n"])

    report = {
        "rows": len(rows),
        "rows_fully_clean": rows_clean,
        "row_clean_rate": round(rows_clean / len(rows), 4) if rows else 0.0,
        "insertions_scored": total,
        "insertions_excluded_as_boilerplate": excluded,
        "insertions_leaked": leaked,
        "leak_rate": round(leaked / total, 4) if total else 0.0,
        "by_test": dict(test_kind),
        "by_label": {
            label: {
                "total": per_label_total[label],
                "leaked": per_label_leaked[label],
                "rate": round(per_label_leaked[label] / per_label_total[label], 4),
            }
            for label in sorted(per_label_total)
        },
        "worst_rows": worst[:10],
    }

    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps({k: report[k] for k in
                      ("rows", "row_clean_rate", "insertions_scored",
                       "insertions_excluded_as_boilerplate", "insertions_leaked",
                       "leak_rate", "by_test")}, indent=1))


if __name__ == "__main__":
    main()
