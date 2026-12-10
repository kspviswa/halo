#!/bin/bash
# Score three models on the frozen 300 general-prose rows, 3 seeds each.
#
#   ./launch_prose300.sh
#
# Why: the general-prose column in the docs mixes row counts and seed counts. The base's
# 81.25% came from the 1,000-row probe (exp 2), the clinical-only adapter's 85.40% was one
# seed of the same 1,000 rows before the job was cancelled, and the mixed adapter's 1.12% is
# the frozen 300 (exp 3). This job puts all three on the same 300 rows, same seeds, same
# decoding, so the column is one harness and one row set.
#
# Nine passes of 300 rows. Uploads predictions and scores as it goes.
set -euo pipefail

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"

INNER="$(cat <<'EOF'
set -euo pipefail
cd /repo/competition/privacy-rewrite
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA=datasets/data/eval/nonmedical_frozen300.jsonl
ADAPTER=kspviswaphd/anamika-0.6b
mkdir -p /tmp/ev300

score() {  # $1 tag  $2 extra args
  TAG="$1"; shift
  python eval/run_predictions.py --data "$DATA" --out "/tmp/ev300/pred_${TAG}.jsonl" \
    --batch 16 --temperature 0.7 --top-p 0.95 "$@"
  python eval/score_leak.py     --pred "/tmp/ev300/pred_${TAG}.jsonl" --out "/tmp/ev300/leak_${TAG}.json"
  python eval/score_fidelity.py --pred "/tmp/ev300/pred_${TAG}.jsonl" --out "/tmp/ev300/fid_${TAG}.json"
  python - "$TAG" <<'PY'
import json, sys
tag = sys.argv[1]
leak = json.load(open(f"/tmp/ev300/leak_{tag}.json"))
fid  = json.load(open(f"/tmp/ev300/fid_{tag}.json"))
print("SUMMARY", json.dumps({
    "tag": tag,
    "leak_rate": leak["leak_rate"], "row_clean_rate": leak["row_clean_rate"],
    "insertions_leaked": leak["insertions_leaked"], "insertions_scored": leak["insertions_scored"],
    "token_f1": fid["token_f1"]["mean"], "retention": fid["retention_mean"],
    "length_ratio": fid["length_ratio"],
}))
PY
}

for S in 0 1 2; do
  score "base_s${S}"   --seed "$S" --no-adapter --prompted
done

for S in 0 1 2; do
  score "clin_s${S}"   --seed "$S" --adapter "$ADAPTER" --subfolder checkpoint-551
done

for S in 0 1 2; do
  score "mixed_s${S}"  --seed "$S" --adapter "$ADAPTER" --subfolder checkpoint-624
done

echo "--- per-label, mixed seed 0"
python eval/per_label_leak.py /tmp/ev300/pred_mixed_s0.jsonl

python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path="/tmp/ev300", path_in_repo="eval/prose300",
                  repo_id="kspviswaphd/anamika-corpus", repo_type="dataset",
                  commit_message="frozen 300: base, clinical-only and mixed adapters, 3 seeds each")
print("uploaded eval/prose300")
PY
EOF
)"

hf jobs run --detach --flavor h200 --name anamika-prose300 --timeout 2h \
  --secrets HF_TOKEN \
  -v "$(git -C "$(dirname "$0")" rev-parse --show-toplevel):/repo:ro" \
  "$IMAGE" -- bash -lc "$INNER"
