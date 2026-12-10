#!/bin/bash
# Run the int8 strategy experiment on an HF CPU box.
#
#   ./q8_lab.sh          # print the job
#   ./q8_lab.sh --run    # run it
#
# cpu-xl is 16 vCPU / 124 GB at $1.00/hr. The fp32 export peaks near 7 GB; expect ~25 min.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

INNER="
set -euo pipefail
pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q 'transformers>=4.51' peft accelerate onnx onnxruntime onnx_ir 'optimum[onnxruntime]'
python /src/eval/q8_variants.py
"

if [ \"\${1:-}\" != \"--run\" ]; then
  echo "would run on cpu-xl (~\$0.45):"
  echo "\$INNER"
  exit 0
fi

hf jobs run \
  --flavor cpu-xl \
  --name anamika-q8-lab \
  --timeout 2h \
  --secrets HF_TOKEN \
  -v "$HERE/..:/src:ro" \
  public.ecr.aws/docker/library/python:3.12-slim \
  -- bash -lc "$INNER"
