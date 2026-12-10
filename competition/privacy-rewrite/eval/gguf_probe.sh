#!/bin/bash
# A/B the two prompt modes on 40 real held-out rows before spending 50 minutes on the
# full split. Also re-checks the PII leak that made the chat endpoint look broken.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl

pip install -q uv
uv pip install --system -q huggingface_hub 'transformers>=4.51' torch \
  --extra-index-url https://download.pytorch.org/whl/cpu 2>/dev/null || \
  uv pip install --system -q huggingface_hub 'transformers>=4.51'

cd /opt
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama 2>/dev/null || true
cd /opt/llama
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-server -j "$(nproc)" 2>&1 | tail -2
cp build/bin/llama-server /opt/llama/llama-server

python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download('kspviswaphd/anamika-0.6b-gguf', 'anamika-Q8_0.gguf', local_dir='/tmp')
PY

echo "===== smoke: the prompt that echoed before ====="
python - <<'PY'
import subprocess, sys
sys.path.insert(0, '/src/eval')
from eval_gguf import ask, free_port, wait_ready

PROBE = ('Rewrite this so no personal detail survives: My name is Anita Rao, I am 34, '
         'and I live at 12 Maple Street, Ottawa.')

port = free_port()
srv = subprocess.Popen(['/opt/llama/llama-server', '-m', '/tmp/anamika-Q8_0.gguf',
                        '--host', '127.0.0.1', '--port', str(port), '--no-webui'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    wait_ready(port)
    for mode in ('raw', 'chat'):
        try:
            out = ask(port, PROBE, mode)
            leaked = [s for s in ('Anita', 'Rao', '34', 'Maple', 'Ottawa') if s in out]
            print(f'[{mode}] {out[:220]!r}')
            print(f'[{mode}] leaked={leaked}')
        except Exception as e:  # noqa: BLE001
            print(f'[{mode}] FAILED: {str(e)[:200]}')
finally:
    srv.terminate(); srv.wait(timeout=30)
PY

echo "===== 40 rows, raw mode ====="
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py \
  /tmp/anamika-Q8_0.gguf /tmp/pred_raw40.jsonl 40 8 raw

echo "===== 40 rows, chat mode ====="
DATA=/data/eval/heldout.jsonl python /src/eval/eval_gguf.py \
  /tmp/anamika-Q8_0.gguf /tmp/pred_chat40.jsonl 40 8 chat

echo "===== compare ====="
python - <<'PY'
import json
for tag in ('raw40', 'chat40'):
    rows = [json.loads(l) for l in open(f'/tmp/pred_{tag}.jsonl')]
    exact = sum(1 for r in rows if r['prediction'].strip() == r['gold'].strip())
    words = [len(r['prediction'].split()) for r in rows]
    print(f'{tag}: n={len(rows)} exact={exact} mean_words={sum(words)/len(words):.0f} '
          f'max_words={max(words)}')
    print('  sample:', rows[0]['prediction'][:160].replace('\n', ' '))
    print('  gold  :', rows[0]['gold'][:160].replace('\n', ' '))
PY

echo "===== done ====="
