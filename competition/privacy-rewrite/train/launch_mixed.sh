#!/bin/bash
# Retrain with non-medical prose in the mix, persist the adapter, then sweep both eval sets.
#
#   ./launch_mixed.sh
#
# Order matters and is not negotiable:
#   1. train
#   2. upload the adapter to a private repo      <- before any probe
#   3. six probe passes (2 sets x 3 seeds), uploading predictions and scores
#
# Step 2 exists because a container is ephemeral. The previous run produced a good adapter,
# never uploaded it, and the artifact died with the job, which cost a retrain to recover.
#
# Mount: the repo read-only at /repo, so the config and the frozen eval set come from the
# working tree and the image's own scripts/training/sft.py does the training.
set -euo pipefail

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ADAPTER_REPO="kspviswaphd/anamika-0.6b-mixed"
ARTIFACT_REPO="kspviswaphd/anamika-corpus"

INNER="$(cat <<'EOF'
set -euo pipefail
cd /workspace
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Halo loads a directory only in save_to_disk form, and /repo is read-only, so the mixed
# jsonl is converted into a DatasetDict under /tmp and the config points at that.
python - <<'PY'
from datasets import Dataset, DatasetDict
import json
src = "/repo/competition/privacy-rewrite/datasets/data/sft_mixed"
load = lambda p: [json.loads(l) for l in open(p)]
dd = DatasetDict({"train": Dataset.from_list(load(f"{src}/train.jsonl")),
                  "test": Dataset.from_list(load(f"{src}/test.jsonl"))})
dd.save_to_disk("/tmp/sft_mixed_ds")
print("converted:", {k: len(v) for k, v in dd.items()})
PY

# /repo is mounted read-only, so the config is copied out before patching.
CFG=/tmp/mixed.yaml
cp /repo/competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-mixed.yaml "$CFG"
python - "$CFG" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); s = p.read_text()
s = s.replace("competition/privacy-rewrite/datasets/data/sft_mixed", "/tmp/sft_mixed_ds")
p.write_text(s)
print("dataset path ->", [l for l in s.splitlines() if l.startswith("- /tmp")])
PY

python scripts/training/sft.py "$CFG"

CKPT=$(ls -d /workspace/checkpoints/anamika-0.6b-mixed/checkpoint-* | sort -t- -k2 -n | tail -1)
echo "ADAPTER=$CKPT"

# --- persist the adapter BEFORE probing -------------------------------------------------
python - "$CKPT" <<'PY'
import sys
from huggingface_hub import HfApi
ckpt = sys.argv[1]
api = HfApi()
api.create_repo("kspviswaphd/anamika-0.6b-mixed", private=True, exist_ok=True)
api.upload_folder(folder_path=ckpt, repo_id="kspviswaphd/anamika-0.6b-mixed",
                  commit_message="mixed adapter: clinical + 700 non-medical 5x, 1 epoch")
print("uploaded adapter -> kspviswaphd/anamika-0.6b-mixed")
PY

# --- sweep: 2 sets x 3 seeds -----------------------------------------------------------
cd /repo/competition/privacy-rewrite
mkdir -p /tmp/ev
CLIN=datasets/data/dataset_final/val.jsonl
NONMED=datasets/data/eval/nonmedical_frozen300.jsonl

for SPEC in "clinical:$CLIN" "nonmedical:$NONMED"; do
  SET="${SPEC%%:*}"; DATA="${SPEC#*:}"
  for SEED in 0 1 2; do
    OUT=/tmp/ev/pred_${SET}_s${SEED}.jsonl
    python eval/run_predictions.py --data "$DATA" --adapter "$CKPT" \
      --out "$OUT" --seed "$SEED" --batch 16
    python eval/score_leak.py     --pred "$OUT" --out /tmp/ev/leak_${SET}_s${SEED}.json
    python eval/score_fidelity.py --pred "$OUT" --out /tmp/ev/fid_${SET}_s${SEED}.json
    python - "$SET" "$SEED" "$OUT" <<'PY'
import json, sys
set_name, seed, pred = sys.argv[1], sys.argv[2], sys.argv[3]
leak = json.load(open(f"/tmp/ev/leak_{set_name}_s{seed}.json"))
fid  = json.load(open(f"/tmp/ev/fid_{set_name}_s{seed}.json"))
print("SUMMARY", json.dumps({
    "model": "anamika-mixed", "set": set_name, "seed": int(seed),
    "leak_rate": leak.get("leak_rate"),
    "row_clean_rate": leak.get("row_clean_rate"),
    "insertions_leaked": leak.get("insertions_leaked"),
    "insertions_scored": leak.get("insertions_scored"),
    "token_f1": (fid.get("token_f1") or {}).get("mean"),
    "retention": fid.get("retention_mean"),
}))
PY
  done
done

echo "--- per-label, nonmedical seed 0"
python eval/per_label_leak.py /tmp/ev/pred_nonmedical_s0.jsonl

echo "--- three rewrites, eyeball check"
python - <<'PY'
import json
rows = [json.loads(l) for l in open("/tmp/ev/pred_nonmedical_s0.jsonl")]
for r in rows[:3]:
    print("IN  :", r["input"][:300].replace("\n", " "))
    print("GOLD:", r["gold"][:300].replace("\n", " "))
    print("PRED:", r["prediction"][:300].replace("\n", " "))
    print()
PY

# --- persist the predictions and the scores --------------------------------------------
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path="/tmp/ev", path_in_repo="eval/mixed_sweep",
                  repo_id="kspviswaphd/anamika-corpus", repo_type="dataset",
                  commit_message="mixed adapter: 6-pass sweep, predictions and scores")
print("uploaded eval/mixed_sweep")
PY
EOF
)"

hf jobs run --detach --flavor h200 --name anamika-mixed-sweep --timeout 3h \
  --secrets HF_TOKEN \
  -v "$(git -C "$(dirname "$0")" rev-parse --show-toplevel):/repo:ro" \
  "$IMAGE" -- bash -lc "$INNER"
