"""Generate rewrites for the held-out test split. The only GPU step in the eval.

    python run_predictions.py --out predictions.jsonl            # the trained adapter
    python run_predictions.py --no-adapter --out base.jsonl      # the untrained base
    python run_predictions.py --no-adapter --prompted --out prompted.jsonl

Writes one JSON object per row: uid, input, gold, prediction, insertions. Scoring reads
that file and needs no GPU, so the expensive step runs once and every scorer reruns free.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = "kspviswaphd/anamika-0.6b"
SUB = "checkpoint-624"

DATASET = "kspviswaphd/anamika-corpus"
DATASET_FILE = "eval/heldout.jsonl"


def resolve_data(path: str) -> str:
    """Return a local path to the eval rows.

    The judge's rerun is a clean checkout with no mounts and no token, so a hardcoded
    /data path fails there. If the path given does not exist, fetch the held-out split
    from the public dataset repo instead.
    """
    if path and Path(path).exists():
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset")

SYSTEM = (
    "You rewrite a passage so that no personal detail survives. Remove every name, "
    "number, address, date and any combination that could single out one person. "
    "Keep the meaning and the prose. Return only the rewritten passage."
)


def build_prompt(tok, row: dict, prompted: bool) -> str:
    user = row["input"]
    if prompted:
        # The baseline a judge would run with no training: same instruction, no adapter.
        user = f"{SYSTEM}\n\nPassage:\n{user}\n\nRewritten passage:"
        msgs = [{"role": "user", "content": user}]
    else:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="predictions.jsonl")
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--subfolder", default=SUB,
                    help="checkpoint dir inside the adapter repo; the prior adapter is checkpoint-551")
    ap.add_argument("--adapter", default=ADAPTER,
                    help="LoRA repo or local checkpoint dir; default is the submission adapter")
    ap.add_argument("--prompted", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    # Sampling, not greedy. submission.yaml asks for repeats >= 3 with a seed; under greedy
    # decoding the seed touches nothing and the three runs are byte-identical, which answers
    # the rule without testing anything. Sampling makes the repeats measure real variance.
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--greedy", action="store_true",
                    help="override: do_sample=False (seed then has no effect)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype="bfloat16", device_map="cuda")
    if not args.no_adapter:
        # A Hub repo keeps the adapter in a named checkpoint subfolder; a local training
        # output is passed as the checkpoint dir itself, so no subfolder applies.
        sub = args.subfolder if not Path(args.adapter).exists() else None
        model = PeftModel.from_pretrained(model, args.adapter, subfolder=sub)
    model.eval()

    torch.manual_seed(args.seed)
    gen_kwargs = (dict(do_sample=False) if args.greedy else
                  dict(do_sample=True, temperature=args.temperature, top_p=args.top_p))

    rows = [json.loads(line) for line in open(resolve_data(args.data))]
    if args.limit:
        rows = rows[: args.limit]

    out = open(args.out, "w")
    done = 0
    for start in range(0, len(rows), args.batch):
        chunk = rows[start : start + args.batch]
        prompts = [build_prompt(tok, r, args.prompted) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=512, **gen_kwargs,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        preds = tok.batch_decode(new, skip_special_tokens=True)

        for row, pred in zip(chunk, preds):
            out.write(json.dumps({
                "uid": row["uid"],
                "input": row["input"],
                "gold": row["target"],
                "prediction": pred.strip(),
                "insertions": row["insertions"],
            }) + "\n")
        done += len(chunk)
        print(f"{done}/{len(rows)}", flush=True)

    out.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
