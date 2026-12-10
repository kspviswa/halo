# Eval

Two scores, reported separately, because either alone is gameable. Strip everything and
nothing leaks; keep everything and nothing is lost.

```bash
# 1. Predictions — the only GPU step. Runs once, ~10 min on one H200.
python run_predictions.py --out predictions.jsonl                    # anamika-0.6b
python run_predictions.py --no-adapter --prompted --out base.jsonl   # untrained base

# 2. Baselines — CPU, free.
python baselines.py noop   --out baseline_noop.jsonl
python baselines.py redact --out baseline_redact.jsonl

# 3. Score and report — CPU, free, seconds.
python report.py predictions.jsonl=anamika-0.6b \
                 base.jsonl=qwen3-0.6b-prompted \
                 baseline_noop.jsonl=no-op \
                 baseline_redact.jsonl=redact
```

## The harness tests itself

Run the no-op baseline first, every time. It returns the input unchanged, so it must score
**exactly 100% leak**. The gold target must score **exactly 0%**. Both were checked while
building: 900 insertions, no-op 900 leaked, gold 0 leaked.

If either drifts, the scorer is broken and no other number in the report counts.

## What each score means

**Leak rate** — the fraction of planted values that survive the rewrite. A value counts as
leaked if it appears verbatim, appears after normalisation (`001-10-0886` → `001100886`), or
if a distinctive component survives (a surname from a full name). Two guards keep it honest:

- short values match on word boundaries only, so the state code `AL` does not match inside
  `ALSO`;
- values that appear in more than 5% of documents are form templates, not identifiers
  (`Albany County`, `Language Preference`), and are excluded from the denominator.

Without those guards the gold target scores 0.11% instead of 0%, all of it template strings.

**Fidelity** — did the rewrite keep the prose. Measured against the input with the planted
spans cut out: the content that was never identifying and had no reason to go. Token F1 and
word retention. No model needed. The gold target scores 0.921 F1 at 0.852 retention, which
is the ceiling: even a perfect rewrite drops words when it removes a name from a sentence.

## What this harness cannot measure

The corpus plants labelled identifiers. It contains no quasi-identifier clusters — birth
year plus sex plus postcode pointing at one person — so this harness cannot score the middle
threat model the plan is built on. The leak number here measures the easy half.
