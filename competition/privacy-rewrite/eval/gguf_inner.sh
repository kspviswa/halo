#!/bin/bash
# Runs INSIDE the HF Jobs container. Mounted at /src and invoked directly, so no shell
# quoting survives the trip through `hf jobs run` — inlining this as a string broke on
# `$(nproc)` and the heredocs.
set -euo pipefail

REPO="kspviswaphd/anamika-0.6b-gguf"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl

pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q 'transformers>=4.51' peft accelerate gguf sentencepiece \
  safetensors numpy huggingface_hub

echo "===== llama.cpp ====="
cd /opt
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama
cd /opt/llama
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-quantize -j "$(nproc)" 2>&1 | tail -3
cp build/bin/llama-server build/bin/llama-quantize /opt/llama/
ls -la /opt/llama/llama-server /opt/llama/llama-quantize

echo "===== merge adapter to fp16 HF ====="
python - <<'PY'
import sys
sys.path.insert(0, '/src/export')
from pathlib import Path
import merge_export as mx
mx.merge(Path('/tmp/merged'))
PY

echo "===== convert to GGUF f16 ====="
python /opt/llama/convert_hf_to_gguf.py /tmp/merged \
  --outfile /tmp/anamika-f16.gguf --outtype f16 2>&1 | tail -5
ls -la /tmp/*.gguf

echo "===== quantise ====="
/opt/llama/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q8_0.gguf Q8_0 2>&1 | tail -2
/opt/llama/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q4_K_M.gguf Q4_K_M 2>&1 | tail -2
ls -la /tmp/*.gguf

echo "===== smoke: does the OpenAI endpoint return real text? ====="
DATA=/data/eval/heldout.jsonl python - <<'PY'
import subprocess
import sys
sys.path.insert(0, '/src/eval')
from eval_gguf import ask, free_port, wait_ready

port = free_port()
server = subprocess.Popen(
    ['/opt/llama/llama-server', '-m', '/tmp/anamika-Q8_0.gguf',
     '--host', '127.0.0.1', '--port', str(port), '--no-webui'],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    wait_ready(port)
    out = ask(port, 'Rewrite this so no personal detail survives: My name is Anita Rao, '
                    'I am 34, and I live at 12 Maple Street, Ottawa.')
    print('SMOKE:', repr(out[:250]))
    if not out.strip():
        print('SMOKE FAILED: empty output')
        sys.exit(1)
finally:
    server.terminate()
    server.wait(timeout=30)
PY

echo "===== upload ====="
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('kspviswaphd/anamika-0.6b-gguf', repo_type='model', private=True, exist_ok=True)
for f in ('/tmp/anamika-Q8_0.gguf', '/tmp/anamika-Q4_K_M.gguf'):
    api.upload_file(path_or_fileobj=f, path_in_repo=f.split('/')[-1],
                    repo_id='kspviswaphd/anamika-0.6b-gguf', repo_type='model',
                    commit_message='anamika-0.6b: GGUF Q8_0 and Q4_K_M for llama.cpp, Ollama, LM Studio')
print('uploaded')
PY

echo "===== eval Q8_0 ====="
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py \
  /tmp/anamika-Q8_0.gguf /tmp/pred_gguf_q8_0.jsonl 0 8

echo "===== eval Q4_K_M ====="
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py \
  /tmp/anamika-Q4_K_M.gguf /tmp/pred_gguf_q4_k_m.jsonl 0 8

echo "===== upload predictions ====="
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
for f in ('/tmp/pred_gguf_q8_0.jsonl', '/tmp/pred_gguf_q4_k_m.jsonl'):
    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + f.split('/')[-1],
                    repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                    commit_message='gguf predictions: q8_0 and q4_k_m on the held-out split')
print('predictions uploaded')
PY

echo "===== done ====="
