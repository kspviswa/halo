"""ONE command that scores a model. This is what goes in `finetune.eval_command`.

    python eval/score_model.py                 # base + anamika, seeds 0 1 2, prints summary
    python eval/score_model.py --model anamika --seed 0   # one model, one seed

A bare invocation does the full sweep, because the manifest describes one command that
produces the numbers for the base model and for the trained one. The flags exist for
debugging a single pass.

The competition runs this from a clean checkout on the public image, with no token and no
mounts, so the eval rows are downloaded from the public dataset repo when no local path is
given. Nothing else is fetched.

`--model base` is vanilla Qwen3-0.6B with the same instruction and no adapter — the
prompted baseline. `--model anamika` is the same model with the LoRA merged in. Same data,
same seed, same decoding, so the gap between them is the training and nothing else.

Generation samples (temperature 0.7, top_p 0.95) because the manifest wants repeats that
can differ. Under greedy decoding three seeds produce one file three times.

Prints one JSON line per pass on stdout:

    {"model": "anamika", "seed": 0, "leak_rate": 0.0021, "token_f1": 0.9221, ...}

Headline metric is leak_rate (lower is better). Fidelity and retention ride along because a
leak rate alone rewards a model that deletes everything.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def run(cmd: list[str]) -> None:
    # Capture stdout: the scorers print their own pretty JSON, and letting that reach the
    # caller's stdout corrupts any JSONL the caller is teeing. Cost me a job's summary step
    # on 2026-12-09 — the six runs scored fine, then the summary choked on multi-line JSON.
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def score_one(model_name: str, seed: int, data: str, out_path: str | None,
              limit: int, batch: int, temperature: float, top_p: float) -> dict:
    out = Path(out_path or f"/tmp/pred_{model_name}_s{seed}.jsonl")
    leak_out = out.with_suffix(".leak.json")
    fid_out = out.with_suffix(".fid.json")

    gen = [sys.executable, str(HERE / "run_predictions.py"),
           "--data", data, "--out", str(out),
           "--seed", str(seed), "--batch", str(batch),
           "--temperature", str(temperature), "--top-p", str(top_p)]
    if limit:
        gen += ["--limit", str(limit)]
    if model_name == "base":
        # No adapter, and the instruction folded into the user turn: the baseline a judge
        # would run on an untrained model.
        gen += ["--no-adapter", "--prompted"]
    run(gen)

    run([sys.executable, str(HERE / "score_leak.py"), "--pred", str(out), "--out", str(leak_out)])
    run([sys.executable, str(HERE / "score_fidelity.py"), "--pred", str(out), "--out", str(fid_out)])

    leak = json.loads(leak_out.read_text())
    fid = json.loads(fid_out.read_text())
    return {
        "model": model_name,
        "seed": seed,
        "leak_rate": leak["leak_rate"],
        "row_clean_rate": leak["row_clean_rate"],
        "insertions_leaked": leak["insertions_leaked"],
        "insertions_scored": leak["insertions_scored"],
        "token_f1": fid["token_f1"]["mean"],
        "retention": fid["retention_mean"],
        "length_ratio": fid["length_ratio"],
        "empties": fid["empties"],
        "temperature": temperature,
        "top_p": top_p,
        "predictions": str(out),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    # No --model means the full sweep: base and anamika, seeds 0 1 2. That is the shape the
    # manifest describes ("one command that scores a model, with numbers for the base model
    # and for the trained one"), so a bare invocation is what the judge's rerun needs.
    ap.add_argument("--model", choices=("anamika", "base"), default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default=None, help="predictions path; default /tmp/pred_<model>_<seed>.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    models = [args.model] if args.model else ["base", "anamika"]
    seeds = [args.seed] if args.seed is not None else [0, 1, 2]

    rows = []
    for m in models:
        for s in seeds:
            r = score_one(m, s, args.data, args.out if len(models) * len(seeds) == 1 else None,
                          args.limit, args.batch, args.temperature, args.top_p)
            print(json.dumps(r))
            rows.append(r)

    if len(rows) > 1:
        # Summary block in the shape section 3 wants, so the numbers can be pasted straight
        # into the manifest instead of transcribed by hand.
        by = {}
        for r in rows:
            by.setdefault(r["model"], []).append(r["leak_rate"])
        summary = {m: {"leak_rate_mean": sum(v) / len(v), "repeats": len(v)}
                   for m, v in by.items()}
        print(json.dumps({"summary": summary}))


if __name__ == "__main__":
    main()
