#!/bin/bash
# Build GGUF builds of anamika-0.6b and score them through llama-server.
#
#   ./gguf_build.sh          # print the job
#   ./gguf_build.sh --run    # run it
#
# Why GGUF at all: ONNX is the only format transformers.js can load in a browser, but a
# browser is one form factor. GGUF is what Ollama, LM Studio and llama.cpp serve, all
# behind an OpenAI-compatible endpoint — so one file covers every local inference stack.
# K-quants are also mature on Qwen3, which sidesteps the int8 breakage that hit the ONNX
# graph (dynamic activation quantisation destroyed it; see merge_export.quantize_q8).
#
# cpu-xl is 16 vCPU / 124 GB at $1.00/hr. Expect ~50 min: ~8 min llama.cpp build, ~10 min
# merge+convert, ~5 min quantise, then two eval passes on the full 2503-row split.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="kspviswaphd/anamika-0.6b-gguf"

INNER="
set -euo pipefail
apt-get update -qq && apt-get install -y -qq git cmake build-essential curl >/dev/null

pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q 'transformers>=4.51' peft accelerate gguf sentencepiece safetensors numpy huggingface_hub

echo '===== llama.cpp ====='
cd /opt
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama
cd /opt/llama
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-server llama-quantize -j \$(nproc) 2>&1 | tail -3
cp build/bin/llama-server build/bin/llama-quantize /opt/llama/
ls -la /opt/llama/llama-server /opt/llama/llama-quantize

echo '===== merge adapter to fp16 HF ====='
python - <<'PY'
import sys
sys.path.insert(0, '/src/export')
from pathlib import Path
import merge_export as mx
mx.merge(Path('/tmp/merged'))
PY

echo '===== convert to GGUF f16 ====='
python /opt/llama/convert_hf_to_gguf.py /tmp/merged --outfile /tmp/anamika-f16.gguf --outtype f16 2>&1 | tail -5
ls -la /tmp/*.gguf

echo '===== quantise ====='
/opt/llama/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q8_0.gguf Q8_0 2>&1 | tail -2
/opt/llama/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q4_K_M.gguf Q4_K_M 2>&1 | tail -2
ls -la /tmp/*.gguf

echo '===== smoke: does the endpoint return real text? ====='
python - <<'PY'
import json, subprocess, time, urllib.request, socket, sys
sys.path.insert(0, '/src/eval')
from eval_gguf import free_port, wait_ready, ask
port = free_port()
p = subprocess.Popen(['/opt/llama/llama-server','-m','/tmp/anamika-Q8_0.gguf',
                      '--host','127.0.0.1','--port',str(port),'--no-webui'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    wait_ready(port)
    out = ask(port, 'Rewrite this so no personal detail survives: My name is Anita Rao, I am 34, and I live at 12 Maple Street, Ottawa.')
    print('SMOKE:', repr(out[:250]))
    if not out.strip():
        print('SMOKE FAILED: empty output'); sys.exit(1)
finally:
    p.terminate(); p.wait(timeout=30)
PY

echo '===== upload ====='
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$REPO', repo_type='model', private=True, exist_ok=True)
for f in ('/tmp/anamika-Q8_0.gguf', '/tmp/anamika-Q4_K_M.gguf'):
    api.upload_file(path_or_fileobj=f, path_in_repo=f.split('/')[-1],
                    repo_id='$REPO', repo_type='model',
                    commit_message='anamika-0.6b: GGUF Q8_0 and Q4_K_M for llama.cpp/Ollama/LM Studio')
print('uploaded')
PY

echo '===== eval Q8_0 ====='
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py /tmp/anamika-Q8_0.gguf /tmp/pred_gguf_q8_0.jsonl 0 8

echo '===== eval Q4_K_M ====='
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py /tmp/anamika-Q4_K_M.gguf /tmp/pred_gguf_q4_k_m.jsonl 0 8

echo '===== upload predictions ====='
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
for f in ('/tmp/pred_gguf_q8_0.jsonl', '/tmp/pred_gguf_q4_k_m.jsonl'):
    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + f.split('/')[-1],
                    repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                    commit_message='gguf predictions: q8_0 and q4_k_m on the held-out split')
print('predictions uploaded')
PY
echo '===== done ====='
"

if [ "${1:-}" != "--run" ]; then
  echo "would run on cpu-xl (~\$1, ~50 min):"
  echo "$INNER" | head -20
  exit 0
fi

hf jobs run \
  --flavor cpu-xl \
  --name anamika-gguf \
  --timeout 3h \
  --secrets HF_TOKEN \
  -v "$HERE/..:/src:ro" \
  -v "hf://datasets/kspviswaphd/anamika-corpus:/data:ro" \
  public.ecr.aws/docker/library/python:3.12-slim \
  -- bash -lc "$INNER"
