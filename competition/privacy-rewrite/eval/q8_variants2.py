#!/usr/bin/env python3
"""Round 2: find an int8 build that is both coherent AND actually small.

Round 1 result (job 6b1881fc):
  A dynamic QInt8 per-channel (production)  top5=['企业','诱','理','星','split']  max=12.4  BROKEN
  B MatMulNBits 8-bit on fp32               top5=[' thinking','</think>','<|im_start|>',...] max=36.8  COHERENT but 1295 MB
  C dynamic QUInt8 per-tensor               top5=[... 'ог','닝']                  max=31.8  partly garbage
  D dynamic QInt8, lm_head excluded         identical to A                                   BROKEN

Conclusions: dynamic int8 (activation quantisation) destroys this model; excluding the
lm_head is irrelevant, so the damage is inside the transformer blocks. Weight-only 8-bit
(MatMulNBits) survives. B is large because the fp32 embedding table stays fp32 (622 MB).

Round 2 applies MatMulNBits 8-bit to the *fp16* graph — the exact code path q4f16 already
uses successfully — so embeddings and activations stay fp16 and only the MatMuls shrink.
Also retries dynamic int8 after ORT's recommended quant_pre_process, to see whether the
warning was the whole story.

Greedy generation is done by re-running the full forward pass each step (no KV cache) for
12 tokens. Short sequences, so it is cheap, and it cannot be wrong the way a hand-rolled
cache loop can.

Run on cpu-xl (124 GB). fp32 + fp16 export peaks near 7 GB.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/src/export")
import merge_export as mx  # noqa: E402

import numpy as np
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer

WORK = Path("/tmp/q8lab2")
MERGED = WORK / "merged"
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEM = ("You rewrite a passage so that no personal detail survives. Remove every name, "
          "number, address, date and any combination that could single out one person. "
          "Keep the meaning and the prose. Return only the rewritten passage.")

PROMPT = ("Rewrite this so no personal detail survives: My name is Anita Rao, I am 34, "
          "and I live at 12 Maple Street, Ottawa. I was diagnosed with diabetes in 2019.")

EOS = {151645, 151643}


def load_tok():
    try:
        return AutoTokenizer.from_pretrained(MERGED, fix_mistral_regex=True)
    except TypeError:
        return AutoTokenizer.from_pretrained(MERGED)


def build_prompt(tok):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True,
    )


def generate(path: Path, tag: str, n_new: int = 12) -> str:
    """Greedy decode by re-running the full graph each step. No KV cache, no bugs."""
    tok = load_tok()
    prompt = build_prompt(tok)
    ids = tok(prompt)["input_ids"]
    n_prompt = len(ids)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    specs = {i.name: i for i in sess.get_inputs()}
    past_dtype = np.float16 if "float16" in (specs.get("past_key_values.0.key").type
                                             if "past_key_values.0.key" in specs else "") else np.float32

    out_ids = []
    for _ in range(n_new):
        arr = np.array([ids], dtype=np.int64)
        feeds = {"input_ids": arr, "attention_mask": np.ones_like(arr)}
        for name, inp in specs.items():
            if name in feeds:
                continue
            if name == "position_ids":
                feeds[name] = np.arange(len(ids), dtype=np.int64)[None, :]
                continue
            shape = []
            for i, d in enumerate(inp.shape):
                if i == 0:
                    shape.append(1)
                elif i == 2:
                    shape.append(0)
                else:
                    shape.append(d if isinstance(d, int) else 1)
            feeds[name] = np.zeros(shape, dtype=past_dtype)
        logits = sess.run(None, feeds)[0]
        nxt = int(np.argmax(logits[0, -1]))
        ids.append(nxt)
        out_ids.append(nxt)
        if nxt in EOS:
            break

    text = tok.decode(out_ids, skip_special_tokens=True)
    print(f"[{tag}] {text[:220]!r}", flush=True)
    return text


def size_of(p: Path) -> float:
    total = p.stat().st_size
    side = p.with_name(p.name + "_data")
    if side.exists():
        total += side.stat().st_size
    return total / 1e6


def matmul_nbits(src: Path, dst: Path, bits: int) -> Path:
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import (
            MatMul4BitsQuantizer as MatMulNBitsQuantizer,
        )
    model = onnx.load(str(src), load_external_data=True)
    try:
        q = MatMulNBitsQuantizer(model=model, block_size=32, is_symmetric=True,
                                 accuracy_level=None, bits=bits)
    except TypeError:
        q = MatMulNBitsQuantizer(model=model, block_size=32, is_symmetric=True,
                                 accuracy_level=None)
    q.process()
    mx.save_onnx(q.model.model, dst, data_name=dst.name + "_data")
    return dst


def main() -> None:
    print("=== merge adapter ===", flush=True)
    mx.merge(MERGED)

    print("=== export fp32 ===", flush=True)
    fp32 = mx.export_onnx(MERGED, WORK / "exp32", "fp32")
    print("=== export fp16 ===", flush=True)
    fp16 = mx.export_onnx(MERGED, WORK / "exp16", "fp16")

    variants = {}

    # E — the q4f16 code path at 8 bits. Most likely winner: proven path, small file.
    print("=== E: MatMulNBits 8-bit on the fp16 graph ===", flush=True)
    e = OUT / "E.onnx"
    matmul_nbits(fp16, e, 8)
    variants["E"] = e
    print(f"[E] {size_of(e):.0f} MB", flush=True)

    # F — dynamic int8 after the pre-processing ORT asks for.
    print("=== F: quant_pre_process + dynamic QInt8 ===", flush=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = OUT / "fp32_pre.onnx"
        quant_pre_process(str(fp32), str(pre))
        f = OUT / "F.onnx"
        quantize_dynamic(str(pre), str(f), weight_type=QuantType.QInt8,
                         per_channel=True, extra_options={"MatMulConstBOnly": True})
        variants["F"] = f
        print(f"[F] {size_of(f):.0f} MB", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[F] failed: {str(e)[:300]}", flush=True)

    # G — dynamic int8, activation quantisation off (weights only via MatMulConstBOnly
    # already), but per-tensor so a single outlier channel cannot wreck a whole row.
    print("=== G: dynamic QInt8 per-tensor on the pre-processed fp32 ===", flush=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        pre = OUT / "fp32_pre.onnx"
        if not pre.exists():
            from onnxruntime.quantization.shape_inference import quant_pre_process
            quant_pre_process(str(fp32), str(pre))
        g = OUT / "G.onnx"
        quantize_dynamic(str(pre), str(g), weight_type=QuantType.QInt8,
                         per_channel=False, extra_options={"MatMulConstBOnly": True})
        variants["G"] = g
        print(f"[G] {size_of(g):.0f} MB", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[G] failed: {str(e)[:300]}", flush=True)

    print("=== generation (12 greedy tokens) ===", flush=True)
    print("--- control: fp16 (known good) ---", flush=True)
    try:
        generate(fp16, "fp16-ref")
    except Exception as e:  # noqa: BLE001
        print(f"[fp16-ref] FAILED: {str(e)[:300]}", flush=True)

    for tag, path in variants.items():
        try:
            generate(path, tag)
        except Exception as e:  # noqa: BLE001
            print(f"[{tag}] FAILED: {str(e)[:300]}", flush=True)

    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
