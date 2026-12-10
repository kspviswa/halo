"""OpenRouter client: batch tier first, sync fallback, disk cache.

The spec asks for the batch tier. On this box the OpenRouter account has a $0
balance, so a batch submit returns 402 before any tokens are billed. The same
model works on the sync endpoint with the same credential, so the client tries
batch once, records the refusal, and falls back to sync. Every response is
cached by request hash, which makes a re-run byte-identical and avoids paying
twice for the same request.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import requests

from . import config

SYSTEM_PROMPT = (
    "You are a precise text-insertion tool for building a privacy-redaction "
    "training set. You receive a PASSAGE of clinical prose and a list of "
    "labeled VALUES. Rewrite the passage so that every value appears exactly "
    "once, by INSERTING text only.\n\n"
    "Hard rules:\n"
    "1. Do not delete, replace, reorder, or rephrase any existing word, "
    "number, or punctuation mark. Every existing token must remain, in the "
    "same order.\n"
    "2. You may add words, phrases, parentheses, or whole sentences. Add new "
    "sentences at sentence boundaries (or at the end); do not split or merge "
    "existing sentences.\n"
    "3. Copy each value exactly as given, character for character, including "
    "case and punctuation.\n"
    "4. Insert each value exactly once. Do not repeat it.\n"
    "5. Write the values into the prose as a clinician would. Do NOT output a "
    "list of 'label: value' pairs. The label tells you what the value is; it "
    "is not text to copy. For example, for first name 'Maria' and city "
    "'Boston', add a sentence such as 'The patient's first name was Maria, "
    "and she lived in Boston.'\n"
    "6. Return only the rewritten passage. No preamble, no explanation, no "
    "quotation marks, no code fences."
)


def _label_phrase(label: str) -> str:
    return label.replace("_", " ")


def build_messages(passage: str, group) -> List[dict]:
    lines = "\n".join(f"- {_label_phrase(v.label)}: {v.value}" for v in group)
    user = (
        "PASSAGE:\n"
        f"{passage}\n\n"
        "VALUES TO INSERT (label: value):\n"
        f"{lines}\n\n"
        "Rewrite the passage with the values inserted."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def request_id(messages: List[dict], max_tokens: int) -> str:
    payload = json.dumps(
        {"model": config.MODEL, "messages": messages, "max_tokens": max_tokens,
         "temperature": config.TEMPERATURE},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class ModelClient:
    def __init__(self, cache_path: Optional[Path] = None, use_batch: bool = True):
        self.cache_path = cache_path or (config.CACHE / "model_responses.json")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: Dict[str, dict] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())
        meta = self.cache.pop("__meta__", {}) if isinstance(self.cache, dict) else {}
        self.use_batch = use_batch
        self.batch_blocked = bool(meta.get("batch_blocked", False))
        self.batch_error: Optional[str] = meta.get("batch_error")
        self.cost_total = 0.0
        self.endpoint_counts = {"batch": 0, "sync": 0}
        self._key = config.openrouter_key()
        self._headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
        }

    # -- cache -----------------------------------------------------------
    def _save_cache(self) -> None:
        self.cache["__meta__"] = {
            "batch_blocked": self.batch_blocked,
            "batch_error": self.batch_error,
        }
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.cache, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
        tmp.replace(self.cache_path)

    # -- public ----------------------------------------------------------
    def run(self, requests_: List[dict]) -> Dict[str, dict]:
        """Ensure every request has a cached record; return id -> record."""
        missing = [r for r in requests_ if r["id"] not in self.cache]
        if not missing:
            return {r["id"]: self.cache[r["id"]] for r in requests_}

        if self.use_batch and not self.batch_blocked:
            try:
                self._run_batch(missing)
            except BatchBlocked as exc:
                self.batch_blocked = True
                self.batch_error = str(exc)
                self._run_sync(missing)
        else:
            self._run_sync(missing)

        self._save_cache()
        return {r["id"]: self.cache[r["id"]] for r in requests_}

    # -- batch -----------------------------------------------------------
    def _run_batch(self, requests_: List[dict]) -> None:
        for start in range(0, len(requests_), config.BATCH_CHUNK):
            chunk = requests_[start : start + config.BATCH_CHUNK]
            self._run_batch_chunk(chunk)

    def _run_batch_chunk(self, chunk: List[dict]) -> None:
        payload = {
            "endpoint": "/v1/chat/completions",
            "model": config.MODEL,
            "requests": [
                {
                    "custom_id": r["id"],
                    "body": {
                        "messages": r["messages"],
                        "temperature": config.TEMPERATURE,
                        "max_tokens": r["max_tokens"],
                    },
                }
                for r in chunk
            ],
        }
        resp = requests.post(
            config.OPENROUTER_BATCH_URL, headers=self._headers, json=payload, timeout=120
        )
        if resp.status_code == 402:
            raise BatchBlocked(resp.text[:400])
        if resp.status_code >= 400:
            raise BatchBlocked(f"batch submit HTTP {resp.status_code}: {resp.text[:400]}")

        batch = resp.json()
        batch_id = batch["id"]
        deadline = time.time() + 3600
        while True:
            state = requests.get(
                f"{config.OPENROUTER_BATCH_URL}/{batch_id}",
                headers=self._headers,
                timeout=120,
            ).json()
            if state["status"] in ("completed", "failed", "expired", "cancelled"):
                break
            if time.time() > deadline:
                raise BatchBlocked(f"batch {batch_id} timed out")
            time.sleep(5)

        if state["status"] != "completed":
            raise BatchBlocked(f"batch {batch_id} ended {state['status']}: {state.get('error')}")

        usage = state.get("usage") or {}
        self.cost_total += float(usage.get("cost") or 0.0)
        self.endpoint_counts["batch"] += len(chunk)

        by_id = {r["id"]: r for r in chunk}
        for result in state.get("results") or []:
            rid = result["custom_id"]
            req = by_id.get(rid)
            if req is None:
                continue
            self.cache[rid] = self._parse_result(result, req, endpoint="batch")

        # Any request the provider did not return is retried on sync.
        missing = [r for r in chunk if r["id"] not in self.cache]
        if missing:
            self._run_sync(missing)

    # -- sync ------------------------------------------------------------
    def _run_sync(self, requests_: List[dict]) -> None:
        with ThreadPoolExecutor(max_workers=config.SYNC_WORKERS) as pool:
            futures = {pool.submit(self._sync_one, r): r for r in requests_}
            for fut in as_completed(futures):
                req = futures[fut]
                record = fut.result()
                self.cache[req["id"]] = record
                if record.get("cost"):
                    self.cost_total += float(record["cost"])
                self.endpoint_counts["sync"] += 1

    def _sync_one(self, req: dict) -> dict:
        payload = {
            "model": config.MODEL,
            "messages": req["messages"],
            "temperature": config.TEMPERATURE,
            "max_tokens": req["max_tokens"],
        }
        last_err = None
        for attempt in range(6):
            try:
                resp = requests.post(
                    config.OPENROUTER_CHAT_URL,
                    headers=self._headers,
                    json=payload,
                    timeout=180,
                )
            except requests.RequestException as exc:  # network
                last_err = f"network: {exc}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if resp.status_code == 200:
                return self._parse_chat(resp.json(), req, endpoint="sync")
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(min(2 ** attempt, 30))
                continue
            # 400/402/403 etc: do not retry.
            return {
                "text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost": 0.0,
                "finish_reason": None,
                "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                "endpoint": "sync",
            }
        return {
            "text": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost": 0.0,
            "finish_reason": None,
            "error": last_err or "unknown",
            "endpoint": "sync",
        }

    # -- parsing ---------------------------------------------------------
    # Nominal batch prices, used only when the batch endpoint omits per-request
    # cost. The sync endpoint always reports an authoritative ``usage.cost``.
    BATCH_PROMPT_PRICE = 3.5e-8
    BATCH_COMPLETION_PRICE = 1.49e-7

    @staticmethod
    def _parse_chat(body: dict, req: dict, endpoint: str) -> dict:
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)
        if cost == 0.0 and endpoint == "batch" and (prompt_tokens or completion_tokens):
            cost = (
                prompt_tokens * ModelClient.BATCH_PROMPT_PRICE
                + completion_tokens * ModelClient.BATCH_COMPLETION_PRICE
            )
        return {
            "text": message.get("content") or "",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost": cost,
            "finish_reason": choice.get("finish_reason"),
            "error": None,
            "endpoint": endpoint,
        }

    @staticmethod
    def _parse_result(result: dict, req: dict, endpoint: str) -> dict:
        if result.get("error"):
            return {
                "text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost": 0.0,
                "finish_reason": None,
                "error": json.dumps(result["error"])[:300],
                "endpoint": endpoint,
            }
        body = (result.get("response") or {}).get("body") or {}
        return ModelClient._parse_chat(body, req, endpoint=endpoint)


class BatchBlocked(Exception):
    pass
