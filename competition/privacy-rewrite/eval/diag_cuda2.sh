#!/bin/bash
# Diag v2: prove whether an InferenceSession actually gets the CUDA EP.
set -uo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1
apt-get install -y -qq curl ca-certificates xz-utils python3 python3-pip >/dev/null 2>&1
curl -fsSL https://deb.nodesource.com/setup_20.x 2>/dev/null | bash - >/dev/null 2>&1
apt-get install -y -qq nodejs >/dev/null 2>&1

echo "===== cudnn present? ====="
find / -name "libcudnn.so*" -not -path "*/proc/*" 2>/dev/null | head -5
echo "--- cublas ---"
find / -name "libcublasLt.so*" -not -path "*/proc/*" 2>/dev/null | head -5

mkdir -p /work && cd /work
export ONNXRUNTIME_NODE_INSTALL=cuda12
npm install --silent @huggingface/transformers@4.3.2 >/dev/null 2>&1
ORTDIR=/work/node_modules/onnxruntime-node

echo "===== build tiny model ====="
pip3 install -q onnx 2>&1 | tail -2
python3 - <<'PY'
import onnx
from onnx import helper, TensorProto
n = helper.make_node("Add", ["a","b"], ["c"])
g = helper.make_graph([n], "t",
    [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
     helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
    [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
onnx.save(m, "/work/tiny.onnx")
print("tiny.onnx written")
PY

echo "===== create session with cuda EP, verbose ====="
node -e "
const ort=require('$ORTDIR');
(async()=>{
  ort.env.logLevel='verbose';
  try{
    const s=await ort.InferenceSession.create('/work/tiny.onnx',{executionProviders:['cuda'], logSeverityLevel:0});
    console.log('SESSION OK');
    console.log('executionProviders =', JSON.stringify(s.executionProviders));
    const a=new ort.Tensor('float32',Float32Array.from([1]),[1]);
    const b=new ort.Tensor('float32',Float32Array.from([2]),[1]);
    const r=await s.run({a,b});
    console.log('run ok, c =', r.c.data[0]);
  }catch(e){
    console.log('SESSION FAILED:', String(e&&e.message||e).slice(0,1500));
  }
})();
" 2>&1 | grep -iE "SESSION|executionProviders|run ok|cuda|cudnn|error|fail|fallback|provider" | head -30

echo "===== done ====="
