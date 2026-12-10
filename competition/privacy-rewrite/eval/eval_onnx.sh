#!/bin/bash
# Score the three shipped ONNX builds on the held-out split, in onnxruntime-node.
#
#   ./eval_onnx.sh                 # print the GPU job plan
#   ./eval_onnx.sh --run           # GPU: 3 parallel a10g-small jobs (fp16/q8/q4f16)
#   ./eval_onnx.sh --run-cpu-check # CPU cross-check: q8, 300 rows, cpu-performance
#
# GPU path: CUDA 13 base image + ONNXRUNTIME_NODE_INSTALL=cuda12 + device:"cuda".
# A provider check on ONE row runs before the full split; if CUDAExecutionProvider
# is absent the job stops and uploads nothing.
#
# Batch size is 1 on purpose. transformers.js batched generate (batch>1) does not
# stop early after EOS — it always burns max_new_tokens steps. On A10G, batch-1
# with early stop (~29 tok/s, ~110 new tokens) finishes a dtype faster wall-clock
# than batch-16 forced to 200 tokens (~43 tok/s). Measured on anamika-batch-probe.
#
# Honesty: the shipped artifact runs on the user's CPU/WASM in the browser. GPU
# numbers are not the browser's numbers — report the CPU cross-check beside them.
set -euo pipefail

MODEL_REPO="kspviswaphd/anamika-0.6b-onnx"
DATA_REPO="kspviswaphd/anamika-corpus"
HERE="$(cd "$(dirname "$0")" && pwd)"

# ORT 1.30's nuget CUDA EP links against libcublasLt.so.13 — needs CUDA 13 + cuDNN.
CUDA_IMAGE="nvidia/cuda:13.0.1-cudnn-runtime-ubuntu22.04"
NODE_IMAGE="public.ecr.aws/docker/library/node:22-slim"

build_gpu_inner() {
  local DT="$1"
  cat <<EOF
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates python3 python3-pip xz-utils >/dev/null
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y -qq nodejs >/dev/null
node -v && npm -v
nvidia-smi || true

mkdir -p /work && cd /work
export ONNXRUNTIME_NODE_INSTALL=cuda12
npm install --silent @huggingface/transformers@4.3.2
ls -la node_modules/onnxruntime-node/bin/napi-v6/linux/x64/libonnxruntime_providers_cuda.so \\
  || { echo "CUDA EP .so missing after npm install"; exit 1; }

cp /src/eval/predict_onnx.mjs /work/predict_onnx.mjs

export DEVICE=cuda
export MAX_NEW_TOKENS=200
export REQUIRE_CUDA=1
export DATA=/data/eval/heldout.jsonl

echo "=== provider check (1 row, ${DT}) ==="
node /work/predict_onnx.mjs ${MODEL_REPO} ${DT} /work/pred_probe.jsonl 1 1

echo "=== ${DT} (full split, batch 1, cuda) ==="
node /work/predict_onnx.mjs ${MODEL_REPO} ${DT} /work/pred_${DT}.jsonl 0 1

pip3 install -q huggingface_hub
python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj="/work/pred_${DT}.jsonl",
                path_in_repo="eval/pred_${DT}.jsonl",
                repo_id="${DATA_REPO}", repo_type="dataset",
                commit_message="anamika-0.6b: ${DT} GPU predictions on the held-out split")
print("uploaded ${DT}")
PY
EOF
}

build_cpu_inner() {
  cat <<EOF
set -euo pipefail
mkdir -p /work && cd /work
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32
export ORT_NUM_THREADS=32
export UV_THREADPOOL_SIZE=32
npm install --silent @huggingface/transformers@4.3.2
cp /src/eval/predict_onnx.mjs /work/predict_onnx.mjs
export DEVICE=cpu
export MAX_NEW_TOKENS=200
export DATA=/data/eval/heldout.jsonl
echo "=== cpu cross-check: q8, 300 rows, batch 1 ==="
node /work/predict_onnx.mjs ${MODEL_REPO} q8 /work/pred_q8_cpu300.jsonl 300 1
pip install -q huggingface_hub
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj="/work/pred_q8_cpu300.jsonl",
                path_in_repo="eval/pred_q8_cpu300.jsonl",
                repo_id="${DATA_REPO}", repo_type="dataset",
                commit_message="anamika-0.6b: q8 CPU cross-check (300 rows)")
print("uploaded cpu cross-check")
PY
EOF
}

launch_gpu_dtype() {
  local DT="$1"
  local INNER
  INNER="$(build_gpu_inner "$DT")"
  hf jobs run --detach \
    --flavor a10g-small \
    --name "anamika-eval-${DT}" \
    --timeout 5h \
    --secrets HF_TOKEN \
    -v "hf://datasets/$DATA_REPO:/data:ro" \
    -v "$HERE/..:/src:ro" \
    "$CUDA_IMAGE" \
    -- bash -lc "$INNER"
}

MODE="${1:-}"
case "$MODE" in
  "")
    echo "would run 3 parallel a10g-small jobs (~\$1/hr each) on $CUDA_IMAGE"
    echo "batch=1 (transformers.js batch>1 skips early EOS stop; measured faster wall-clock)"
    echo "--- fp16 inner ---"
    build_gpu_inner fp16 | head -20
    echo "..."
    echo "CPU cross-check (after GPU): ./eval_onnx.sh --run-cpu-check"
    exit 0
    ;;
  --run)
    # Three parallel dtype jobs: same GPU-hours as sequential, ~3x less wall clock.
    launch_gpu_dtype fp16
    launch_gpu_dtype q8
    launch_gpu_dtype q4f16
    ;;
  --run-cpu-check)
    INNER="$(build_cpu_inner)"
    hf jobs run \
      --flavor cpu-performance \
      --name anamika-eval-onnx-cpu300 \
      --timeout 2h \
      --secrets HF_TOKEN \
      -v "hf://datasets/$DATA_REPO:/data:ro" \
      -v "$HERE/..:/src:ro" \
      "$NODE_IMAGE" \
      -- bash -lc "$INNER"
    ;;
  *)
    echo "usage: $0 [--run|--run-cpu-check]" >&2
    exit 2
    ;;
esac
