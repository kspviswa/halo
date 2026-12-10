#!/usr/bin/env python3
"""Base vs fine-tuned, same prompt, same rows, same code — the only comparison that says
whether the LoRA did anything.

    python base_vs_lora.py <heldout.jsonl> <out_dir>

Runs two models through identical batched greedy decoding:

  base   Qwen/Qwen3-0.6B, vanilla
  lora   Qwen/Qwen3-0.6B + kspviswaphd/anamika-0.6b checkpoint-624, merged

Both get the same system prompt and enable_thinking=False. Anything else and the
comparison measures the harness instead of the training.

Deliberately PyTorch rather than ONNX: the question is model-vs-model, and exporting two
graphs first would add a failure mode without changing the answer. Greedy decoding is
deterministic, so the ranking here holds for the ONNX builds too.
"""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_ID = "Qwen/Qwen3-0.6B"
ADAPTER = "kspviswaphd/anamika-0.6b"
SUB = "checkpoint-624"

SYSTEM = ("You rewrite a passage so that no personal detail survives. Remove every name, "
          "number, address, date and any combination that could single out one person. "
          "Keep the meaning and the prose. Return only the rewritten passage.")
MAX_NEW_TOKENS = 200
BATCH = 32


def build_prompt(tok, text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def run(model, tok, rows, tag: str) -> list[dict]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    out: list[dict] = []
    total = len(rows)
    for start in range(0, total, BATCH):
        chunk = rows[start:start + BATCH]
        prompts = [build_prompt(tok, r["input"]) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
        for r, pred in zip(chunk, texts):
            out.append({
                "uid": r.get("uid"),
                "input": r["input"],
                "gold": r["target"],
                "insertions": r.get("insertions"),
                "prediction": pred.strip(),
            })
        done = min(start + BATCH, total)
        if done % 256 < BATCH:
            print(f"  {tag} {done}/{total}", flush=True)

    empties = sum(1 for r in out if not r["prediction"])
    words = [len(r["prediction"].split()) for r in out]
    print(f"{tag}: {len(out)} rows, empty={empties}, "
          f"mean_words={sum(words) / len(words):.0f}, max_words={max(words)}", flush=True)
    return out


def main() -> None:
    data = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    print(f"{len(rows)} held-out rows", flush=True)
    print(f"cuda available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_ID)

    print("=== base: vanilla Qwen3-0.6B ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_ID, dtype=torch.float16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    base.eval()
    base_rows = run(base, tok, rows, "base")
    (out_dir / "pred_base_fp16.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n")
    del base
    torch.cuda.empty_cache()

    print("=== lora: anamika-0.6b (checkpoint-624 merged) ===", flush=True)
    ft = AutoModelForCausalLM.from_pretrained(
        BASE_ID, dtype=torch.float16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    ft = PeftModel.from_pretrained(ft, ADAPTER, subfolder=SUB)
    ft = ft.merge_and_unload()
    ft.eval()
    lora_rows = run(ft, tok, rows, "lora")
    (out_dir / "pred_lora_fp16.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in lora_rows) + "\n")

    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
