#!/bin/bash
# Rent a GPU, run base vs fine-tuned through identical code, score both, upload.
#
#   ./base_vs_lora.sh          # print the plan
#   ./base_vs_lora.sh --run    # run it
#
# a10g-small: 24 GB, $1.00/hr. 0.6B in fp16, batch 32, 2503 rows x 200 tokens each.
# Both models fit comfortably; expect ~15 min per model plus scoring.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA_IMAGE="nvidia/cuda:13.0.1-cudnn-runtime-ubuntu22.04"

INNER="$(cat <<'EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates python3 python3-pip >/dev/null

python3 -m pip install -q --break-system-packages uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --system -q 'transformers>=4.51' peft accelerate huggingface_hub

echo "===== base vs lora ====="
python3 /src/eval/base_vs_lora.py /data/eval/heldout.jsonl /work

echo "===== score base ====="
for f in base lora; do
  echo "--- $f leak ---"
  python3 /src/eval/score_leak.py --pred /work/pred_$f\_fp16.jsonl --out /work/leak_$f.json
  echo "--- $f fidelity ---"
  python3 /src/eval/score_fidelity.py --pred /work/pred_$f\_fp16.jsonl --out /work/fid_$f.json
done

echo "===== upload ====="
python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
for f in ('base', 'lora'):
    api.upload_file(path_or_fileobj=f'/work/pred_{f}_fp16.jsonl',
                    path_in_repo=f'eval/pred_{f}_fp16.jsonl',
                    repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                    commit_message=f'{f} model predictions on the held-out split (base-vs-LoRA ablation)')
    for kind in ('leak', 'fid'):
        api.upload_file(path_or_fileobj=f'/work/{kind}_{f}.json',
                        path_in_repo=f'eval/{kind}_{f}.json',
                        repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                        commit_message=f'{kind} scores for {f}')
print('uploaded')
PY

echo "===== summary ====="
python3 - <<'PY'
import json
for f in ('base', 'lora'):
    leak = json.load(open(f'/work/leak_{f}.json'))
    fid = json.load(open(f'/work/fid_{f}.json'))
    print(f"{f:5s} leak={leak['leak_rate']*100:6.2f}%  clean_rows={leak['row_clean_rate']*100:6.2f}%  "
          f"f1={fid['token_f1']['mean']:.4f}  retention={fid['retention_mean']:.4f}  "
          f"len_ratio={fid['length_ratio']:.4f}  empty={fid['empties']}")
PY
echo "===== done ====="
EOF
)"

if [ "${1:-}" != "--run" ]; then
  echo "would run on a10g-small (~\$1-2, ~40 min): base vs LoRA, identical code"
  exit 0
fi

hf jobs run --detach --flavor a10g-small --name anamika-base-vs-lora --timeout 4h \
  --secrets HF_TOKEN \
  -v "hf://datasets/kspviswaphd/anamika-corpus:/data:ro" \
  -v "$HERE/..:/src:ro" \
  "$CUDA_IMAGE" -- bash -lc "$INNER"
