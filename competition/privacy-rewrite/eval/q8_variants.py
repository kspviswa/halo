#!/usr/bin/env python3
"""Find an int8 quantisation that keeps Qwen3-0.6B coherent.

The shipped model_quantized.onnx emits the same token forever ("人人人..."). The export
smoke test only checked that logits were finite, so a broken graph passed. This script
rebuilds the fp32 graph once, applies four int8 strategies, and prints the top-5 next
tokens each one predicts. A coherent graph predicts plausible words; a broken one
predicts the same garbage token regardless of prompt.

Run on cpu-xl (124 GB): the fp32 export peaks near 7 GB.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/src/export")
import merge_export as mx  # noqa: E402

import numpy as np
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer

WORK = Path("/tmp/q8lab")
MERGED = WORK / "merged"
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEM = ("You rewrite a passage so that no personal detail survives. Remove every name, "
          "number, address, date and any combination that could single out one person. "
          "Keep the meaning and the prose. Return only the rewritten passage.")

PROMPT = ("Rewrite this so no personal detail survives: My name is Anita Rao, I am 34, "
          "and I live at 12 Maple Street, Ottawa. I was diagnosed with diabetes in 2019.")


def probe(path: Path, tag: str) -> None:
    """One forward pass; print top-5 next tokens. Coherent vs degenerate is the signal."""
    tok = AutoTokenizer.from_pretrained(MERGED)
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(text, return_tensors="np")
    ids = enc["input_ids"].astype(np.int64)
    mask = enc["attention_mask"].astype(np.int64)
    seq = ids.shape[1]

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {"input_ids": ids, "attention_mask": mask}
    for inp in sess.get_inputs():
        if inp.name in feeds:
            continue
        if inp.name == "position_ids":
            feeds[inp.name] = np.arange(seq, dtype=np.int64)[None, :]
            continue
        shape = []
        for i, d in enumerate(inp.shape):
            if i == 0:
                shape.append(1)
            elif i == 2:
                shape.append(0)
            else:
                shape.append(d if isinstance(d, int) else 1)
        feeds[inp.name] = np.zeros(shape, dtype=np.float32)

    logits = sess.run(None, feeds)[0]
    last = logits[0, -1].astype(np.float32)
    top = np.argsort(last)[-5:][::-1]
    words = [tok.decode([int(t)], skip_special_tokens=False) for t in top]
    print(f"[{tag}] top5={words!r}  max={float(last.max()):.2f}", flush=True)


def main() -> None:
    print("=== merge adapter ===", flush=True)
    mx.merge(MERGED)

    print("=== export fp32 ===", flush=True)
    fp32 = mx.export_onnx(MERGED, WORK / "fp32_export", "fp32")
    print(f"fp32 graph: {fp32}", flush=True)

    m = onnx.load(str(fp32), load_external_data=False)
    lm = [n.name for n in m.graph.node if "lm_head" in n.name.lower()]
    print(f"lm_head nodes: {lm[:6]}", flush=True)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    variants = {}

    print("=== A: dynamic QInt8 per-channel (current production) ===", flush=True)
    a = OUT / "A.onnx"
    quantize_dynamic(str(fp32), str(a), weight_type=QuantType.QInt8,
                     per_channel=True, extra_options={"MatMulConstBOnly": True})
    variants["A"] = a
    print(f"[A] {a.stat().st_size / 1e6:.0f} MB", flush=True)

    print("=== B: MatMulNBits 8-bit block32 on fp32 ===", flush=True)
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import (
            MatMul4BitsQuantizer as MatMulNBitsQuantizer,
        )
    model = onnx.load(str(fp32), load_external_data=True)
    try:
        q = MatMulNBitsQuantizer(model=model, block_size=32, is_symmetric=True,
                                 accuracy_level=None, bits=8)
    except TypeError:
        q = MatMulNBitsQuantizer(model=model, block_size=32, is_symmetric=True,
                                 accuracy_level=None)
    q.process()
    b = OUT / "B.onnx"
    mx.save_onnx(q.model.model, b, data_name="B.onnx_data")
    variants["B"] = b
    size = b.stat().st_size + (b.with_name("B.onnx_data").stat().st_size
                               if b.with_name("B.onnx_data").exists() else 0)
    print(f"[B] {size / 1e6:.0f} MB", flush=True)

    print("=== C: dynamic QUInt8 per-tensor ===", flush=True)
    c = OUT / "C.onnx"
    quantize_dynamic(str(fp32), str(c), weight_type=QuantType.QUInt8,
                     per_channel=False, extra_options={"MatMulConstBOnly": True})
    variants["C"] = c
    print(f"[C] {c.stat().st_size / 1e6:.0f} MB", flush=True)

    print("=== D: dynamic QInt8, lm_head excluded ===", flush=True)
    d = OUT / "D.onnx"
    quantize_dynamic(str(fp32), str(d), weight_type=QuantType.QInt8,
                     per_channel=True, nodes_to_exclude=[n for n in lm if n],
                     extra_options={"MatMulConstBOnly": True})
    variants["D"] = d
    print(f"[D] {d.stat().st_size / 1e6:.0f} MB", flush=True)

    print("=== coherence probe ===", flush=True)
    for tag, path in variants.items():
        try:
            probe(path, tag)
        except Exception as e:  # noqa: BLE001
            print(f"[{tag}] probe FAILED: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
