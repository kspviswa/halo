"""Paths, model settings and constants. No I/O here."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
PILOT_OUT = DATA / "dataset3" / "pilot"
FULL_OUT = DATA / "dataset3"
FREE_OUT = DATA / "dataset3b"
FINAL_OUT = DATA / "dataset_final"
FREE_LOG = DATA / "free_run.log"

MULTICARE_DIR = RAW / "multicare"
MULTICARE_CASES = MULTICARE_DIR / "cases.parquet"
NEMOTRON_DIR = RAW / "nemotron"
NEMOTRON_TRAIN = NEMOTRON_DIR / "data" / "train-00000-of-00001.parquet"
COMMIT_SHAS_FILE = RAW / "commit_shas.json"

MULTICARE_REPO = "mauro-nievoff/MultiCaRe_Dataset"
NEMOTRON_REPO = "nvidia/Nemotron-PII"

# The only model call allowed by the spec.
MODEL = "deepseek/deepseek-v4.1-flash-1017"
TEMPERATURE = 0.0
MAX_TOKENS = 1200

OPENROUTER_BATCH_URL = "https://openrouter.ai/api/v1/batches"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Existing credential path on this box: OpenCode's OpenRouter auth file.
OPENCODE_AUTH = Path.home() / ".local" / "share" / "opencode" / "auth.json"

# Build shape.
TARGET_ROWS = 200
VALUES_PER_ROW = 3
VAL_PERCENT = 10  # reports whose sha256 % 100 < this go to val
PASSAGE_MIN_WORDS = 70
PASSAGE_MAX_WORDS = 180
PASSAGE_MIN_KEEP_WORDS = 40

# The full run has no cost ceiling: the key's hard limit is the ceiling. Stop
# cleanly once the remaining balance falls below this, and write what we have.
BUDGET_STOP_USD = 0.50
# Target is deliberately above what the budget can buy, so the budget stops it.
TARGET_ROWS_FULL = 30000

# Concurrency for the sync endpoint.
SYNC_WORKERS = 48
BATCH_CHUNK = 100

# --------------------------------------------------------------------------- #
# Free-model continuation (job 204). The ceiling is the free tier, not dollars.
# --------------------------------------------------------------------------- #
TARGET_ROWS_TOTAL = 100_000
FREE_VALUES_PER_ROW = 2  # the measured prompt carries two values per passage
FREE_MODEL_ORDER = [
    "opencode/deepseek-v4.1-flash-free",   # same family as the paid model
    "opencode/big-pickle",
    "opencode/flint-40b-free",
    "opencode/hy4-flash-free",
    "opencode/iceman-free",
    "opencode/mimo-v2.6-flash-free",
    "opencode/nemotron-3.5-lightning-free",
    "opencode/seaglass-alpha-free",
    "opencode/tidepool-alpha-free",
    "opencode/tinsel-alpha-free",
    "opencode/subq-savant-1.4-free",
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/nvidia/nemotron-3.5-lightning:free",
    "openrouter/particle-ai/particle-1:free",
]
FREE_INITIAL_BATCH = 10
FREE_REDUCED_BATCH = 5
FREE_MIN_BATCH = 1
FREE_CONCURRENCY = 4
FREE_TIMEOUT_SECONDS = 120
FREE_SNAPSHOT_EVERY = 500
FREE_LOG_EVERY = 100
FREE_MAX_VALUE_RETRIES = 3
FREE_MAX_CONSEC_PARSE = 12  # a model that cannot emit JSON at all is dropped
FREE_MAX_CONSEC_TRANSIENT = 3  # repeated timeouts mean the model is unusable now

# Write the output files after this many newly accepted rows, as insurance
# against an interrupted run. The final write always happens.
SNAPSHOT_EVERY = 5000


def openrouter_key() -> str:
    """Return the OpenRouter key from the environment or OpenCode's auth file."""
    env = os.environ.get("OPENROUTER_API_KEY")
    if env:
        return env.strip()
    import json

    with OPENCODE_AUTH.open() as fh:
        data = json.load(fh)
    key = data.get("openrouter", {}).get("key")
    if not key:
        raise RuntimeError(
            "No OpenRouter key: set OPENROUTER_API_KEY or log in with OpenCode."
        )
    return key
