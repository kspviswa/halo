#!/bin/bash
# Diag v3: prove CUDA EP registration with a valid-IR tiny model, then the real graph.
set -uo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1
apt-get install -y -qq curl ca-certificates xz-utils python3 python3-pip >/dev/null 2>&1
curl -fsSL https://deb.nodesource.com/setup_20.x 2>/dev/null | bash - >/dev/null 2>&1
apt-get install -y -qq nodejs >/dev/null 2>&1

mkdir -p /work && cd /work
export ONNXRUNTIME_NODE_INSTALL=cuda12
npm install --silent @huggingface/transformers@4.3.2 >/dev/null 2>&1
ORTDIR=/work/node_modules/onnxruntime-node

pip3 install -q onnx >/dev/null 2>&1
python3 - <<'PY'
import onnx
from onnx import helper, TensorProto
n = helper.make_node("Add", ["a","b"], ["c"])
g = helper.make_graph([n], "t",
    [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
     helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
    [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 10
onnx.save(m, "/work/tiny.onnx")
print("tiny.onnx written, ir_version", m.ir_version)
PY

echo "===== tiny model, cuda EP ====="
node -e "
const ort=require('$ORTDIR');
(async()=>{
  for (const eps of [['cuda'],['cpu']]) {
    try{
      const s=await ort.InferenceSession.create('/work/tiny.onnx',{executionProviders:eps});
      const a=new ort.Tensor('float32',Float32Array.from([1]),[1]);
      const b=new ort.Tensor('float32',Float32Array.from([2]),[1]);
      const r=await s.run({a,b});
      console.log('eps='+JSON.stringify(eps)+' OK  executionProviders='+JSON.stringify(s.executionProviders)+' c='+r.c.data[0]);
    }catch(e){ console.log('eps='+JSON.stringify(eps)+' FAILED: '+String(e&&e.message||e).slice(0,600)); }
  }
})();
" 2>&1 | grep -E "^eps=" | head -6

echo "===== real fp16 graph, cuda EP ====="
python3 - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download('kspviswaphd/anamika-0.6b-onnx',
                      allow_patterns=['onnx/model_fp16.onnx*'],
                      local_dir='/work/model')
print('downloaded to', p)
PY

node -e "
const ort=require('$ORTDIR');
(async()=>{
  const t0=Date.now();
  try{
    const s=await ort.InferenceSession.create('/work/model/onnx/model_fp16.onnx',{executionProviders:['cuda']});
    console.log('REAL SESSION OK in '+((Date.now()-t0)/1000).toFixed(1)+'s');
    console.log('executionProviders='+JSON.stringify(s.executionProviders));
    console.log('inputNames='+JSON.stringify(s.inputNames));
  }catch(e){ console.log('REAL SESSION FAILED: '+String(e&&e.message||e).slice(0,900)); }
})();
" 2>&1 | grep -E "REAL SESSION|executionProviders|inputNames" | head -5

echo "===== done ====="
