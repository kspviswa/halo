#!/bin/bash
# Launch the Anamika Qwen3-0.6B LoRA SFT on Hugging Face Jobs (H200, Halo image).
#
#   ./launch_sft.sh smoke    # 20 optimizer steps, proves the config end to end
#   ./launch_sft.sh full     # one epoch over all 22,642 pairs, then upload the adapters
#
# No repo clone: the Halo image ships the source at /workspace (Dockerfile COPY halo/
# scripts/ examples/), so the job runs the image's own scripts against the config and
# data mounted from the private HF dataset repo. The image version is then the code
# version, which is the version the judges rerun.
#
# Requires: hf auth login, the dataset uploaded (upload_dataset.sh --push) with
# config.yaml beside the sft/ directory, and HF_TOKEN holding repo.write.
#
# Cost: h200 is $5.00/hr. Smoke measured 51 s wall, full epoch about 8 min.
set -euo pipefail

MODE="${1:-smoke}"
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DATASET_REPO="kspviswaphd/anamika-corpus"
MODEL_REPO="kspviswaphd/anamika-0.6b"

TRAIN="cd /workspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /data/config.yaml"

UPLOAD="python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('kspviswaphd/anamika-0.6b', repo_type='model', private=True, exist_ok=True)
api.upload_folder(
    folder_path='checkpoints/anamika-0.6b',
    repo_id='kspviswaphd/anamika-0.6b',
    repo_type='model',
    commit_message='anamika-0.6b: LoRA adapters, one epoch over 22,642 pairs',
)
print('uploaded')
PY"

case "$MODE" in
  smoke)
    NAME="anamika-06b-smoke"
    INNER="$TRAIN --max_steps=20"
    ;;
  full)
    NAME="anamika-06b-full"
    INNER="$TRAIN && $UPLOAD"
    ;;
  *) echo "usage: $0 [smoke|full]" >&2; exit 1 ;;
esac

hf jobs run \
  --flavor h200 \
  --name "$NAME" \
  --timeout 2h \
  --secrets HF_TOKEN \
  -v "hf://datasets/$DATASET_REPO:/data:ro" \
  "$IMAGE" \
  -- bash -lc "$INNER"
