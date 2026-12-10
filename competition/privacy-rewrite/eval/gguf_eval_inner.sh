#!/bin/bash
# Runs INSIDE the HF Jobs container. Eval-only: the GGUF files are already on the Hub, so
# this downloads them instead of rebuilding llama.cpp and re-merging.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl

pip install -q uv
uv pip install --system -q huggingface_hub

echo "===== llama.cpp (server only) ====="
cd /opt
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama
cd /opt/llama
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-server -j "$(nproc)" 2>&1 | tail -3
cp build/bin/llama-server /opt/llama/llama-server
ls -la /opt/llama/llama-server

echo "===== fetch GGUF ====="
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ('anamika-Q8_0.gguf', 'anamika-Q4_K_M.gguf'):
    p = hf_hub_download('kspviswaphd/anamika-0.6b-gguf', f, local_dir='/tmp')
    print('got', p)
PY
ls -la /tmp/*.gguf

echo "===== smoke: rewrite must DROP the PII, not echo it ====="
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
    print('SMOKE:', repr(out[:300]))
    leaked = [s for s in ('Anita', 'Rao', '34', 'Maple', 'Ottawa') if s in out]
    if not out.strip():
        print('SMOKE FAILED: empty output')
        sys.exit(1)
    if leaked:
        print(f'SMOKE FAILED: rewrite still leaks {leaked} — thinking mode or template wrong')
        sys.exit(1)
    print('SMOKE OK: no PII survived')
finally:
    server.terminate()
    server.wait(timeout=30)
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
