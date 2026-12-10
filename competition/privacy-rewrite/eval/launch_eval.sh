#!/bin/bash
# Score the base model and the fine-tune inside the Halo image.
#
#   ./launch_eval.sh          # print the command, run nothing
#   ./launch_eval.sh --run    # launch on HF Jobs
#
# Why the Halo image and not a hand-built container: the competition reruns this command
# themselves, in this image. If it only works in a container I assembled, the submission is
# not reproducible and the numbers are not the numbers they will get.
#
# Why three seeds: submission.yaml wants repeats >= 3. Generation samples at temperature
# 0.7, so the seeds produce genuinely different files and the spread across them is real
# variance rather than a formality.
#
# No data mount and no token. The eval rows come from the public dataset repo, downloaded
# by score_model.py itself, which is what the judge's clean checkout can do and a mount
# cannot.
set -euo pipefail

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DATASET_REPO="kspviswaphd/anamika-corpus"

INNER="$(cat <<'EOF'
set -euo pipefail
cd /code
mkdir -p /tmp/eval

# Bare invocation: base + anamika, seeds 0 1 2, one JSON line per pass, then a summary.
python3 eval/score_model.py | tee /tmp/eval/scores.jsonl

# Upload is a convenience for keeping the artifacts next to the dataset. The scored command
# above never needs a token; this step is skipped when none is present.
if [ -n "${HF_TOKEN:-}" ]; then
  python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path='/tmp/eval', path_in_repo='eval/seed_run',
                  repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                  commit_message='base vs anamika, 3 seeds, sampled decoding')
print('uploaded eval/seed_run')
PY
fi
EOF
)"

if [ "${1:-}" != "--run" ]; then
  echo "would run on h200: base + anamika x 3 seeds, sampled, no mount, no token"
  exit 0
fi

hf jobs run --detach --flavor h200 --name anamika-eval-seeds --timeout 2h \
  -v "$(cd "$(dirname "$0")/.." && pwd):/code:ro" \
  "$IMAGE" -- bash -lc "$INNER"
