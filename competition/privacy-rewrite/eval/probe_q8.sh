#!/bin/bash
# Probe: why does the int8 graph never emit a stop token?
set -uo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1
apt-get install -y -qq curl ca-certificates xz-utils >/dev/null 2>&1
curl -fsSL https://deb.nodesource.com/setup_20.x 2>/dev/null | bash - >/dev/null 2>&1
apt-get install -y -qq nodejs >/dev/null 2>&1

mkdir -p /work && cd /work
npm install --silent @huggingface/transformers@4.3.2 >/dev/null 2>&1
cp /src/eval/predict_onnx.mjs /work/predict_onnx.mjs

echo "===== special token ids ====="
node -e "
import('@huggingface/transformers').then(async (m)=>{
  const t = await m.AutoTokenizer.from_pretrained('kspviswaphd/anamika-0.6b-onnx');
  console.log('eos_token_id =', t.eos_token_id);
  console.log('pad_token_id =', t.pad_token_id);
  console.log('bos_token_id =', t.bos_token_id);
  console.log('eos_token =', JSON.stringify(t.eos_token));
  console.log('pad_token =', JSON.stringify(t.pad_token));
});
" 2>&1 | grep -E "token" | head -8

for DT in q8 fp16; do
  echo "===== $DT: 4 rows, raw ====="
  DATA=/data/eval/heldout.jsonl DEVICE=cpu MAX_NEW_TOKENS=200 \
    node /work/predict_onnx.mjs kspviswaphd/anamika-0.6b-onnx $DT /work/probe_$DT.jsonl 4 1 2>&1 \
    | grep -E "loaded|/4|tok/s" | head -6
  echo "--- text ---"
  node -e "
const fs=require('fs');
for(const l of fs.readFileSync('/work/probe_$DT.jsonl','utf8').trim().split('\n')){
  const r=JSON.parse(l);
  console.log('PRED('+r.prediction.split(/\s+/).length+'w):', r.prediction.slice(0,220));
  console.log('GOLD('+r.gold.split(/\s+/).length+'w):', r.gold.slice(0,220));
  console.log('');
}
" 2>&1 | head -30
done
echo "===== done ====="
