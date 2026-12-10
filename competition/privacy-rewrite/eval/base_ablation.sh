#!/bin/bash
# Base-model ablation: vanilla Qwen3-0.6B, same system prompt, same 2,503 held-out rows.
#
# This is the number that says whether fine-tuning did anything. Without it, "anamika
# scores 0.922 token F1 and 0.21% leak" is unanchored — the base model may already do that
# from the prompt alone, in which case the LoRA bought nothing.
#
# Exported and scored through the same transformers.js + onnxruntime-node harness as the
# shipped artifacts, so the comparison is prompt-vs-prompt and runtime-vs-runtime, with
# no confound from a different library.
set -euo pipefail

BASE="Qwen/Qwen3-0.6B"
REPO="kspviswaphd/qwen3-0.6b-onnx-base"
DATA_REPO="kspviswaphd/anamika-corpus"
HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA_IMAGE="nvidia/cuda:13.0.1-cudnn-runtime-ubuntu22.04"

INNER="$(cat <<'EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates python3 python3-pip git >/dev/null
curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null
apt-get install -y -qq nodejs >/dev/null

# Ubuntu 22.04 ships pip 22.0.2, which predates --break-system-packages (a Debian 12 /
# 24.04 concern). Plain install works here.
python3 -m pip install -q --upgrade pip
python3 -m pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q 'transformers>=4.51' 'optimum[onnxruntime]' onnx onnxruntime \
  onnx_ir huggingface_hub

echo "===== export vanilla Qwen3-0.6B to ONNX fp16 ====="
python3 - <<'PY'
import sys
sys.path.insert(0, '/src/export')
from pathlib import Path
from huggingface_hub import snapshot_download
import merge_export as mx

base = Path(snapshot_download('Qwen/Qwen3-0.6B',
                              ignore_patterns=['*.safetensors', '*.bin', '*.gguf']))
# snapshot_download skips weights above; fetch the single safetensors file explicitly.
from huggingface_hub import hf_hub_download
w = hf_hub_download('Qwen/Qwen3-0.6B', 'model.safetensors')
import shutil
shutil.copy(w, base / 'model.safetensors')
print('base dir', base)

src = mx.export_onnx(base, Path('/tmp/base_export'), 'fp16')
out = Path('/tmp/baseout/onnx'); out.mkdir(parents=True, exist_ok=True)
mx.rehome_external_data(src, out / 'model_fp16.onnx', 'model_fp16.onnx_data')
print('exported', out / 'model_fp16.onnx')

# config + tokenizer travel with the graph
for f in ('config.json', 'generation_config.json', 'tokenizer.json',
          'tokenizer_config.json', 'chat_template.jinja', 'vocab.json', 'merges.txt'):
    s = base / f
    if s.exists():
        shutil.copy(s, Path('/tmp/baseout') / f)
print('copied config/tokenizer')
PY

echo "===== upload base ONNX repo ====="
python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('kspviswaphd/qwen3-0.6b-onnx-base', repo_type='model',
                private=True, exist_ok=True)
api.upload_folder(folder_path='/tmp/baseout', repo_id='kspviswaphd/qwen3-0.6b-onnx-base',
                  repo_type='model',
                  commit_message='vanilla Qwen3-0.6B ONNX fp16 — base-model ablation for anamika')
print('uploaded base')
PY

echo "===== eval base on the held-out split ====="
mkdir -p /work && cd /work
npm init -y >/dev/null 2>&1
npm install --silent @huggingface/transformers onnxruntime-node >/dev/null 2>&1
cp /src/eval/predict_onnx.mjs /work/
DATA=/data/eval/heldout.jsonl DEVICE=cuda REQUIRE_CUDA=1 MAX_NEW_TOKENS=200 \
  node predict_onnx.mjs kspviswaphd/qwen3-0.6b-onnx-base fp16 /work/pred_base_fp16.jsonl 0 16 \
  2>&1 | tail -8

python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='/work/pred_base_fp16.jsonl',
                path_in_repo='eval/pred_base_fp16.jsonl',
                repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                commit_message='base-model ablation: vanilla Qwen3-0.6B on the held-out split')
print('uploaded base predictions')
PY

echo "===== done ====="
EOF
)"

if [ "${1:-}" != "--run" ]; then
  echo "would run on a10g-small (~\$3-4, ~3.5h): vanilla Qwen3-0.6B export + eval"
  exit 0
fi

hf jobs run --detach --flavor a10g-small --name anamika-base-ablation --timeout 6h \
  --secrets HF_TOKEN \
  -v "hf://datasets/$DATA_REPO:/data:ro" \
  -v "$HERE/..:/src:ro" \
  "$CUDA_IMAGE" -- bash -lc "$INNER"
