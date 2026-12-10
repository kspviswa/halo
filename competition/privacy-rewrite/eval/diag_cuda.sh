#!/bin/bash
# Diagnose why onnxruntime-node reports CUDA as not bundled on the HF GPU box.
set -uo pipefail

echo "===== nvidia-smi ====="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "no nvidia-smi"

echo "===== CUDA runtime present ====="
ls -1 /usr/local/cuda/lib64/libcublasLt.so* /usr/local/cuda/lib64/libcudnn.so* 2>/dev/null | head
echo "cuda version file: $(cat /usr/local/cuda/version.json 2>/dev/null | head -c 200)"

echo "===== install node ====="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1
apt-get install -y -qq curl ca-certificates xz-utils binutils >/dev/null 2>&1
curl -fsSL https://deb.nodesource.com/setup_20.x 2>/dev/null | bash - >/dev/null 2>&1
apt-get install -y -qq nodejs >/dev/null 2>&1
node -v

echo "===== npm install ====="
mkdir -p /work && cd /work
export ONNXRUNTIME_NODE_INSTALL=cuda12
npm install --silent @huggingface/transformers@4.3.2 2>&1 | tail -3

ORTDIR=/work/node_modules/onnxruntime-node
echo "===== ort version ====="
node -e "console.log(require('$ORTDIR/package.json').version)"
echo "===== bin dir ====="
ls -la $ORTDIR/bin/napi-v6/linux/x64/

echo "===== ldd on cuda provider ====="
ldd $ORTDIR/bin/napi-v6/linux/x64/libonnxruntime_providers_cuda.so 2>&1 | grep -iE "not found|cublas|cudnn|cuda\.so|shared" | head -20

echo "===== listSupportedBackends (raw) ====="
node -e "
const ort=require('$ORTDIR');
console.log(JSON.stringify(ort.listSupportedBackends(),null,1));
"

echo "===== force cuda session, capture the real error ====="
node -e "
const ort=require('$ORTDIR');
(async()=>{
  try{
    const s=await ort.InferenceSession.create('/work/tiny.onnx',{executionProviders:['cuda']});
    console.log('session created; providers=', s.executionProviders||'(not exposed)');
  }catch(e){
    console.log('CUDA SESSION FAILED:');
    console.log(String(e && e.message || e).slice(0,1200));
  }
})();
"

echo "===== make a tiny onnx model to test with ====="
pip3 install -q onnx 2>/dev/null
python3 - <<'PY' 2>&1 | tail -3
try:
    import onnx
    from onnx import helper, TensorProto
    n = helper.make_node("Add", ["a","b"], ["c"])
    g = helper.make_graph([n], "t", [
        helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("b", TensorProto.FLOAT, [1]),
    ], [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])])
    m = helper.make_model(g)
    onnx.save(m, "/work/tiny.onnx")
    print("tiny.onnx written")
except Exception as e:
    print("onnx build failed:", e)
PY

echo "===== retry cuda session with the tiny model ====="
node -e "
const ort=require('$ORTDIR');
(async()=>{
  try{
    const s=await ort.InferenceSession.create('/work/tiny.onnx',{executionProviders:['cuda']});
    console.log('OK providers=', s.executionProviders||'(not exposed)');
  }catch(e){ console.log('FAILED:', String(e&&e.message||e).slice(0,800)); }
})();
"
echo "===== done ====="
