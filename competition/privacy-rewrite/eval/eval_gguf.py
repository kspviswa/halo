#!/usr/bin/env python3
"""Score a GGUF build through llama-server, matching the ONNX eval exactly.

Same prompts, same system message, same 200-token cap, same held-out split as
predict_onnx.mjs — so the two formats land in one table honestly.

Two prompt modes:

  raw  (default)  Render the chat template here with the same tokenizer and the same
                  enable_thinking=False the ONNX eval uses, then POST the finished string
                  to /completion. Byte-identical input to the ONNX path, and immune to
                  whether a given llama-server build honours chat_template_kwargs.
  chat            POST messages to /v1/chat/completions and let the server apply its
                  embedded template. Useful for proving the OpenAI endpoint works, but the
                  template is the server's, not ours.

The default changed to raw after a smoke test where the chat endpoint echoed the input
verbatim instead of rewriting it. The model was fine; the thinking block was not being
suppressed.

  python eval_gguf.py <gguf> <out.jsonl> [limit] [concurrency] [raw|chat]
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = ("You rewrite a passage so that no personal detail survives. Remove every name, "
          "number, address, date and any combination that could single out one person. "
          "Keep the meaning and the prose. Return only the rewritten passage.")
MAX_NEW_TOKENS = 200
DATA = Path(os.environ.get("DATA", "/data/eval/heldout.jsonl"))
TOKENIZER_SRC = os.environ.get("TOKENIZER_SRC", "kspviswaphd/anamika-0.6b-onnx")
STOP = ["<|im_end|>", "<|endoftext|>"]

_TOK = None


def build_prompt(text: str) -> str:
    """The exact string predict_onnx.mjs feeds transformers.js."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(TOKENIZER_SRC)
    return _TOK.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(port: int, timeout: float = 900) -> None:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - server not up yet
            pass
        time.sleep(1)
    raise RuntimeError("llama-server did not become ready")


def _post(port: int, path: str, body: dict, retries: int = 3) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    last = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:  # noqa: PERF203
            last = e
            time.sleep(2)
    raise RuntimeError(f"{path} failed: {last}")


def ask(port: int, text: str, mode: str) -> str:
    if mode == "chat":
        payload = _post(port, "/v1/chat/completions", {
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": text}],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0, "top_k": 1, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        return payload["choices"][0]["message"]["content"].strip()

    payload = _post(port, "/completion", {
        "prompt": build_prompt(text),
        "n_predict": MAX_NEW_TOKENS,
        "temperature": 0.0, "top_k": 1,
        "stop": STOP, "stream": False,
    })
    return payload["content"].strip()


def main() -> None:
    gguf = Path(sys.argv[1])
    out = Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    conc = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    mode = sys.argv[5] if len(sys.argv) > 5 else "raw"

    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    # heldout.jsonl names the reference rewrite `target`; predict_onnx.mjs renames it to
    # `gold` on the way out. Accept either so this script reads the split directly.
    def gold_of(r: dict) -> str:
        return r.get("gold") or r.get("target") or ""

    port = free_port()
    # Offload every layer to the GPU. Without -ngl llama-server runs CPU-only, which is
    # why the first GGUF eval took 30 tok/s on an A10G that was sitting idle.
    ngl = os.environ.get("GGUF_NGL", "99")
    server = subprocess.Popen(
        ["/opt/llama/llama-server", "-m", str(gguf), "--host", "127.0.0.1",
         "--port", str(port), "-np", str(conc), "-c", str(4096 * conc),
         "--no-webui", "-ngl", ngl, "-t", str(os.cpu_count() or 4)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        t0 = time.time()
        wait_ready(port)
        print(f"llama-server ready in {time.time() - t0:.0f}s "
              f"({gguf.name}, {conc} slots, mode={mode})", flush=True)

        if mode == "raw":
            build_prompt(rows[0]["input"])  # warm the tokenizer before timing
        print(f"prompt mode: {mode}", flush=True)

        done = 0
        t_start = time.time()

        def work(row):
            nonlocal done
            pred = ask(port, row["input"], mode)
            done += 1
            if done % 100 == 0:
                rate = done / max(time.time() - t_start, 1e-9)
                print(f"{done}/{len(rows)}  {rate * 60:.0f} rows/min", flush=True)
            return {"input": row["input"], "gold": gold_of(row), "prediction": pred}

        with ThreadPoolExecutor(max_workers=conc) as pool:
            results = list(pool.map(work, rows))

        with out.open("w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        empty = sum(1 for r in results if not r["prediction"].strip())
        exact = sum(1 for r in results
                    if r["prediction"].strip() == r["gold"].strip())
        words = [len(r["prediction"].split()) for r in results]
        print(f"wrote {out}: {len(results)} rows, empty={empty}, exact_gold={exact}, "
              f"mean_words={sum(words) / len(words):.0f}, max_words={max(words)}", flush=True)
        print(f"elapsed {time.time() - t_start:.0f}s", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
