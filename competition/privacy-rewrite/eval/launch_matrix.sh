#!/bin/bash
# The full compression matrix, both formats, one job.
#
#   ./launch_matrix.sh          # print the plan, run nothing
#   ./launch_matrix.sh --run    # launch on HF Jobs
#
# What it answers, in one table:
#
#   does training help?        base vs anamika, same precision, same runtime
#   does compression hurt?     fp16 vs int8 vs int4 (ONNX), Q8_0 vs Q4_K_M (GGUF)
#   does compression hurt
#     the untrained model too? base at every precision, not just the fine-tune
#
# Ten runs over the same 2,503 held-out rows:
#
#   ONNX  base fp16 | base int8 | base int4 | anamika fp16 | anamika int8 | anamika int4
#   GGUF  base Q8_0 | base Q4_K_M | anamika Q8_0 | anamika Q4_K_M
#
# Greedy decoding throughout. The competition run samples because the manifest wants
# seed-varying repeats; this study does not, because the variable under test is the
# file format and a sampler would add variance that belongs to neither.
#
# Base artifacts do not exist yet, so phase 1 builds them from vanilla Qwen3-0.6B with the
# same export code that produced the anamika files. Same script, same flags, one fewer step
# (no adapter merge) — otherwise the comparison is not like-for-like.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DATA_REPO="kspviswaphd/anamika-corpus"
BATCH="${BATCH:-48}"

INNER="$(cat <<'EOF'
set -euo pipefail
cd /code
mkdir -p /tmp/mx /tmp/art
: > /tmp/mx/scores.jsonl

# ---------------------------------------------------------------- phase 1: base artifacts
echo "########## phase 1: export vanilla Qwen3-0.6B ##########"
python3 - <<'PY'
import shutil, sys
from pathlib import Path
sys.path.insert(0, '/code/export')
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import merge_export as mx

base = Path('/tmp/base_src'); base.mkdir(parents=True, exist_ok=True)
for f in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
          'chat_template.jinja', 'vocab.json', 'merges.txt'):
    p = hf_hub_download('Qwen/Qwen3-0.6B', f)
    shutil.copy(p, base / f)
# snapshot_download already returns the weight; copying it onto itself raises
# SameFileError, which is what killed the first attempt at this job.
w = Path(hf_hub_download('Qwen/Qwen3-0.6B', 'model.safetensors'))
link = base / 'model.safetensors'
if not link.exists():
    link.symlink_to(w)
print('base source ready:', base, 'weight ->', w)

out = Path('/tmp/art/base_onnx'); out.mkdir(parents=True, exist_ok=True)
src = mx.export_onnx(base, Path('/tmp/base_export'), 'fp16')
mx.rehome_external_data(src, out / 'onnx' / 'model_fp16.onnx', 'model_fp16.onnx_data')
print('fp16 done')
PY

echo "########## phase 1b: upload base ONNX ##########"
python3 - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import HfApi
src = Path('/tmp/base_src'); out = Path('/tmp/art/base_onnx')
for f in ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
          'chat_template.jinja','vocab.json','merges.txt'):
    if (src/f).exists(): shutil.copy(src/f, out/f)
api = HfApi()
api.create_repo('kspviswaphd/qwen3-0.6b-onnx-base', repo_type='model', private=True, exist_ok=True)
api.upload_folder(folder_path=str(out), repo_id='kspviswaphd/qwen3-0.6b-onnx-base',
                  repo_type='model', commit_message='vanilla Qwen3-0.6B ONNX — compression-matrix base')
print('base ONNX uploaded')
PY

echo "########## phase 1c: GGUF artifacts (base built here, anamika downloaded) ##########"
python3 - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download
art = Path('/tmp/art')
for name, remote in (('anamika_q8.gguf', 'anamika-Q8_0.gguf'),
                     ('anamika_q4.gguf', 'anamika-Q4_K_M.gguf')):
    p = hf_hub_download('kspviswaphd/anamika-0.6b-gguf', remote)
    (art / name).symlink_to(p)
    print('linked', name)
PY

# llama.cpp ships in the Halo image at /opt/llama. Convert the same base source the ONNX
# export used, then quantise to the two levels anamika ships, so the pair differs only by
# the adapter.
if [ ! -x /opt/llama/convert_hf_to_gguf.py ] && [ -f /opt/llama/convert_hf_to_gguf.py ]; then :; fi
python3 /opt/llama/convert_hf_to_gguf.py /tmp/base_src --outfile /tmp/art/base_fp16.gguf \
  --outtype f16 2>&1 | tail -2
/opt/llama/llama-quantize /tmp/art/base_fp16.gguf /tmp/art/base_q8.gguf Q8_0 2>&1 | tail -1
/opt/llama/llama-quantize /tmp/art/base_fp16.gguf /tmp/art/base_q4.gguf Q4_K_M 2>&1 | tail -1
ls -la /tmp/art/*.gguf

echo "########## phase 2: ONNX matrix ##########"cd /code/eval
for model in base anamika; do
  if [ "$model" = base ]; then REPO=kspviswaphd/qwen3-0.6b-onnx-base; else REPO=kspviswaphd/anamika-0.6b-onnx; fi
  for dt in fp16 int8 int4; do
    if [ "$dt" = int8 ]; then FILE=quantized; else FILE=$dt; fi
    echo "===== onnx $model $dt ====="
    DATA=/data/eval/heldout.jsonl DEVICE=cuda REQUIRE_CUDA=1 MAX_NEW_TOKENS=200 \
      node predict_onnx.mjs "$REPO" "$FILE" "/tmp/mx/onnx_${model}_${dt}.jsonl" 0 "$BATCH" 2>&1 | tail -3
    python3 score_leak.py --pred "/tmp/mx/onnx_${model}_${dt}.jsonl" --out "/tmp/mx/l.json" >/dev/null
    python3 score_fidelity.py --pred "/tmp/mx/onnx_${model}_${dt}.jsonl" --out "/tmp/mx/f.json" >/dev/null
    python3 - <<PY | tee -a /tmp/mx/scores.jsonl
import json
l=json.load(open('/tmp/mx/l.json')); f=json.load(open('/tmp/mx/f.json'))
print(json.dumps({"format":"onnx","model":"$model","precision":"$dt",
  "leak_rate":l["leak_rate"],"row_clean_rate":l["row_clean_rate"],
  "insertions_leaked":l["insertions_leaked"],"insertions_scored":l["insertions_scored"],
  "token_f1":f["token_f1"]["mean"],"retention":f["retention_mean"],
  "length_ratio":f["length_ratio"],"empties":f["empties"]}))
PY
  done
done

echo "########## phase 3: GGUF matrix ##########"
# llama-server is launched CPU-only by default in eval_gguf.py; -ngl is set via env there.
for model in base anamika; do
  if [ "$model" = base ]; then
    GGUF_Q8=/tmp/art/base_q8.gguf; GGUF_Q4=/tmp/art/base_q4.gguf
  else
    GGUF_Q8=/tmp/art/anamika_q8.gguf; GGUF_Q4=/tmp/art/anamika_q4.gguf
  fi
  for spec in "Q8_0:$GGUF_Q8" "Q4_K_M:$GGUF_Q4"; do
    dt="${spec%%:*}"; f="${spec#*:}"
    echo "===== gguf $model $dt ====="
    GGUF_NGL=99 DATA=/data/eval/heldout.jsonl TOKENIZER_SRC=kspviswaphd/anamika-0.6b-onnx \
      python3 eval_gguf.py "$f" "/tmp/mx/gguf_${model}_${dt}.jsonl" 0 8 raw 2>&1 | tail -3
    python3 score_leak.py --pred "/tmp/mx/gguf_${model}_${dt}.jsonl" --out /tmp/mx/l.json >/dev/null
    python3 score_fidelity.py --pred "/tmp/mx/gguf_${model}_${dt}.jsonl" --out /tmp/mx/f.json >/dev/null
    python3 - <<PY | tee -a /tmp/mx/scores.jsonl
import json
l=json.load(open('/tmp/mx/l.json')); f=json.load(open('/tmp/mx/f.json'))
print(json.dumps({"format":"gguf","model":"$model","precision":"$dt",
  "leak_rate":l["leak_rate"],"row_clean_rate":l["row_clean_rate"],
  "insertions_leaked":l["insertions_leaked"],"insertions_scored":l["insertions_scored"],
  "token_f1":f["token_f1"]["mean"],"retention":f["retention_mean"],
  "length_ratio":f["length_ratio"],"empties":f["empties"]}))
PY
  done
done

echo "########## done ##########"
cat /tmp/mx/scores.jsonl
python3 - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path='/tmp/mx', path_in_repo='eval/matrix',
                  repo_id='kspviswaphd/anamika-corpus', repo_type='dataset',
                  commit_message='compression matrix: base vs fine-tune x ONNX fp16/int8/int4 x GGUF Q8_0/Q4_K_M')
print('uploaded eval/matrix')
PY
EOF
)"

if [ "${1:-}" != "--run" ]; then
  cat <<'PLAN'
would run on h200 (~$10, ~2h), one job, ten scored runs:

  phase 1  export vanilla Qwen3-0.6B to ONNX fp16, upload base repo      ~20 min
  phase 2  ONNX  base fp16 | int8 | int4 | anamika fp16 | int8 | int4    ~60 min
  phase 3  GGUF  base Q8_0 | Q4_K_M | anamika Q8_0 | Q4_K_M              ~40 min

greedy decoding, batch 48, same 2,503 held-out rows, same scorers
PLAN
  exit 0
fi

hf jobs run --detach --flavor h200 --name anamika-matrix --timeout 4h \
  --secrets HF_TOKEN \
  -v "hf://datasets/$DATA_REPO:/data:ro" \
  -v "$ROOT:/code:ro" \
  "$IMAGE" -- bash -lc "$INNER"
