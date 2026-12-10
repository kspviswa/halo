#!/bin/bash
# Runs INSIDE the Halo container, after the repo is cloned to /repo.
#   job_entry.sh smoke   20 optimizer steps
#   job_entry.sh full    one epoch
set -euo pipefail

MODE="${1:-smoke}"
CONFIG="competition/privacy-rewrite/train/qwen3-0.6b-prw-lora.yaml"

# The mounted dataset lives at /data; point the config at it.
python - "$CONFIG" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
s = s.replace("competition/privacy-rewrite/datasets/data/sft", "/data")
p.write_text(s)
PY

grep -E '^(dataset|- /data|conversation_field)' "$CONFIG" || true

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "$MODE" = "smoke" ]; then
  python scripts/training/sft.py "$CONFIG" --max_steps 20
else
  python scripts/training/sft.py "$CONFIG"
fi
