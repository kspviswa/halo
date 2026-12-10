#!/bin/bash
# Why does llama-server echo the input instead of rewriting it?
#
# Hypotheses:
#   A. The smoke prompt was unrepresentative — real held-out rows work fine.
#   B. chat_template_kwargs is unsupported/ignored by this llama-server build, so Qwen3
#      opens a thinking block and never reaches the rewrite.
#   C. The merged model has no chat template, so the GGUF fell back to a default that
#      does not match how the adapter was trained.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl

pip install -q uv
uv pip install --system -q huggingface_hub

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

echo "===== C: what chat template is embedded in the GGUF? ====="
python - <<'PY'
import json, struct

def read_gguf_meta(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == b'GGUF', magic
        version = struct.unpack('<I', f.read(4))[0]
        n_tensors = struct.unpack('<Q', f.read(8))[0]
        n_kv = struct.unpack('<Q', f.read(8))[0]

        def rd_str():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', 'replace')

        TYPES = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',8:'s',9:'[]',10:'u',11:'l',12:'d'}
        def rd_val(t):
            if t == 8: return rd_str()
            if t in (0,1): return struct.unpack('<B' if t==0 else '<b', f.read(1))[0]
            if t in (2,3): return struct.unpack('<H' if t==2 else '<h', f.read(2))[0]
            if t == 4: return struct.unpack('<I', f.read(4))[0]
            if t == 5: return struct.unpack('<i', f.read(4))[0]
            if t == 6: return struct.unpack('<f', f.read(4))[0]
            if t == 7: return struct.unpack('<?', f.read(1))[0]
            if t == 10: return struct.unpack('<I', f.read(4))[0]
            if t == 11: return struct.unpack('<Q', f.read(8))[0]
            if t == 12: return struct.unpack('<d', f.read(8))[0]
            if t == 9:
                sub = struct.unpack('<I', f.read(4))[0]
                n = struct.unpack('<Q', f.read(8))[0]
                return [rd_val(sub) for _ in range(n)]
            raise ValueError(f'type {t}')

        meta = {}
        for _ in range(n_kv):
            key = rd_str()
            t = struct.unpack('<I', f.read(4))[0]
            meta[key] = rd_val(t)
        return meta

m = read_gguf_meta('/tmp/anamika-Q8_0.gguf')
tpl = m.get('tokenizer.chat_template', '')
print('has chat_template:', bool(tpl))
print('template length:', len(tpl))
for k in ('tokenizer.ggml.eos_token_id', 'tokenizer.ggml.pad_token_id',
          'tokenizer.ggml.bos_token_id'):
    print(k, '=', m.get(k))
print('--- template contains thinking switch? ---')
for needle in ('enable_thinking', 'think', 'im_start'):
    print(f'  {needle!r}:', needle in tpl)
print('--- first 600 chars ---')
print(tpl[:600])
PY

echo "===== A+B: real held-out rows, with and without the thinking switch ====="
DATA=/data/eval/heldout.jsonl python - <<'PY'
import json, subprocess, sys, urllib.request
sys.path.insert(0, '/src/eval')
from eval_gguf import free_port, wait_ready, SYSTEM

port = free_port()
server = subprocess.Popen(
    ['/opt/llama/llama-server', '-m', '/tmp/anamika-Q8_0.gguf',
     '--host', '127.0.0.1', '--port', str(port), '--no-webui'],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    wait_ready(port)

    # C: does the server expose the template it will use?
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/props', timeout=10) as r:
        props = json.load(r)
    print('server chat_template present:', bool(props.get('chat_template')))
    srv_tpl = props.get('chat_template') or ''
    print('server template mentions enable_thinking:', 'enable_thinking' in srv_tpl)

    rows = [json.loads(l) for l in open('/data/eval/heldout.jsonl') if l.strip()][:2]

    def call(text, kwargs):
        body = {"messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": text}],
                "max_tokens": 200, "temperature": 0.0, "top_k": 1, "stream": False}
        if kwargs is not None:
            body["chat_template_kwargs"] = kwargs
        req = urllib.request.Request(
            f'http://127.0.0.1:{port}/v1/chat/completions',
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)['choices'][0]['message']['content']

    for i, row in enumerate(rows, 1):
        print(f'\n----- row {i} -----')
        print('INPUT :', row['input'][:160].replace('\n', ' '))
        print('GOLD  :', row['gold'][:160].replace('\n', ' '))
        for label, kw in (('no kwargs', None),
                          ('enable_thinking=False', {'enable_thinking': False})):
            try:
                out = call(row['input'], kw)
                print(f'[{label}] {out[:200]!r}')
            except Exception as e:  # noqa: BLE001
                print(f'[{label}] FAILED: {str(e)[:200]}')
finally:
    server.terminate()
    server.wait(timeout=30)
PY

echo "===== done ====="
