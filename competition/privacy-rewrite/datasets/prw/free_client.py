"""Batched client for OpenCode's free models, driven through the ``opencode`` CLI.

No HTTP and no API key: one ``opencode run --format json`` invocation carries a
batch of passages inline in the prompt. A file attach would make the agent call
a read tool and burn the quota, so the prompt never attaches a file and asks the
model not to use tools.

The event stream is JSON Lines. Only ``{"type": "text", ...}`` events carry the
answer and only ``{"type": "error", ...}`` events carry a failure. Every other
event type is ignored. The caller decides what a valid rewrite is; this module
only parses the transport and classifies the failure.

The free tier's limit is a token volume, reported as ``Free usage limit
reached``. That message means the model is done for the run. A missing or
unavailable model means the same. Timeouts, empty output and unparseable JSON
are transient and are reported as such.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import config

_STREAM_ERROR = re.compile(r'error\.error="([^"]*)"')

Runner = Callable[[str, str], Tuple[int, str, str]]

_TITLE = "pii-free-batch"


def _default_opencode_bin() -> str:
    found = shutil.which("opencode")
    if found:
        return found
    fallback = os.path.expanduser("~/.opencode/bin/opencode")
    return fallback if os.path.exists(fallback) else "opencode"


def _label_phrase(label: str) -> str:
    return label.replace("_", " ")


def _one_line(text: str) -> str:
    """Collapse newlines and runs of spaces so an item stays on one line."""
    return " ".join(text.split())


def build_prompt(items: Sequence[dict]) -> str:
    """Inline N passages and their values into one prompt. No file attach.

    ``items`` are dicts with ``id``, ``passage`` and ``pairs`` (label, value).
    """
    n = len(items)
    lines = [
        "You are a text transformation tool. For each of the "
        f"{n} passages below, insert its listed values naturally into the "
        "prose, changing nothing else. Copy every value exactly as given and "
        "keep every original word, number and punctuation mark in the same "
        "order; only add text. Do not call any tool, do not read or write any "
        "file. Return ONLY a JSON array of objects with keys id and rewritten. "
        "No prose, no code fence.",
        "",
    ]
    for idx, item in enumerate(items, 1):
        pairs = ", ".join(
            f"{_label_phrase(label)}={value}" for label, value in item["pairs"]
        )
        lines.append(
            f"{idx}: id={item['id']} | values: {pairs} | passage: "
            f"{_one_line(item['passage'])}"
        )
    return "\n".join(lines)


@dataclass
class InvokeResult:
    results: Dict[str, str] = field(default_factory=dict)
    error_kind: Optional[str] = None  # quota | unavailable | parse | empty | transient
    error: Optional[str] = None
    tokens: int = 0
    raw_text: str = ""


def parse_transcript(stdout: str) -> Tuple[str, Optional[str], int]:
    """Return the joined text parts, the last error message, and token total.

    Non-JSON lines and event types other than text/error/step_finish are ignored.
    """
    text_parts: List[str] = []
    error: Optional[str] = None
    tokens = 0
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "text":
            part = event.get("part") or {}
            text = part.get("text") if isinstance(part, dict) else None
            if isinstance(text, str):
                text_parts.append(text)
        elif kind == "error":
            err = event.get("error") or {}
            data = err.get("data") if isinstance(err, dict) else None
            message = None
            if isinstance(data, dict):
                message = data.get("message")
            if message is None and isinstance(err, dict):
                message = err.get("name")
            if message:
                error = str(message)
        elif kind == "step_finish":
            part = event.get("part") or {}
            usage = part.get("tokens") if isinstance(part, dict) else None
            if isinstance(usage, dict):
                tokens += int(usage.get("total") or 0)
    return "".join(text_parts).strip(), error, tokens


def classify_error(message: Optional[str], returncode: int) -> Optional[str]:
    """Map a transport error to a kind, or ``None`` when there is no error."""
    low = (message or "").lower()
    if "free usage limit" in low or "usage limit reached" in low:
        return "quota"
    if (
        "model is unavailable" in low
        or "model not found" in low
        or "no such model" in low
        or "unknown model" in low
    ):
        return "unavailable"
    if message:
        return "transient"
    if returncode != 0:
        return "transient"
    return None


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t[3:]
        if "\n" in t:
            first, rest = t.split("\n", 1)
            if first.strip().lower() in ("", "json", "jsonl"):
                t = rest
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def parse_json_array(text: str) -> Optional[List[dict]]:
    """Extract the JSON array from a model reply, or return ``None``."""
    body = _strip_code_fence(text or "")
    start = body.find("[")
    end = body.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(body[start : end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    return [entry for entry in parsed if isinstance(entry, dict)]


class FreeClient:
    """One batched invocation against a single free model."""

    def __init__(
        self,
        runner: Optional[Runner] = None,
        timeout: int = config.FREE_TIMEOUT_SECONDS,
        cwd: Optional[str] = None,
        opencode_bin: Optional[str] = None,
        title: str = _TITLE,
        log_path: Optional[str] = None,
    ):
        self.timeout = timeout
        self.cwd = cwd or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "tmp_free_cwd",
        )
        os.makedirs(self.cwd, exist_ok=True)
        self.opencode_bin = opencode_bin or _default_opencode_bin()
        self.title = title
        self.runner = runner or self._run_cli
        self.log_path = log_path or os.environ.get(
            "OPENCODE_LOG",
            os.path.expanduser("~/.local/share/opencode/log/opencode.log"),
        )

    def _log_offset(self) -> int:
        try:
            return os.path.getsize(self.log_path)
        except OSError:
            return 0

    def _log_error(self, offset: int, model: str) -> Optional[str]:
        """Find the CLI's own ``stream error`` for ``model`` written since ``offset``.

        The CLI logs a quota or unavailable error and then can hang without
        emitting a JSON error event, so a timeout alone cannot tell those apart.
        """
        needle = model.split("/", 1)[1] if "/" in model else model
        marker = f"modelID={needle}"
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(offset)
                tail = fh.read()
        except OSError:
            return None
        found = None
        for line in tail.splitlines():
            if "stream error" in line and marker in line:
                match = _STREAM_ERROR.search(line)
                if match:
                    found = match.group(1)
        return found

    def _run_cli(self, model: str, prompt: str) -> Tuple[int, str, str]:
        cmd = [
            self.opencode_bin,
            "run",
            "-m",
            model,
            "--format",
            "json",
            "--title",
            self.title,
            prompt,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            cwd=self.cwd,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def invoke(self, model: str, items: Sequence[dict]) -> InvokeResult:
        """Run one batch. Returns per-id rewrites or an error kind."""
        prompt = build_prompt(items)
        log_offset = self._log_offset()
        try:
            code, stdout, stderr = self.runner(model, prompt)
        except subprocess.TimeoutExpired:
            logged = self._log_error(log_offset, model)
            kind = classify_error(logged, 1) or "transient"
            return InvokeResult(error_kind=kind, error=logged or "timeout")
        except Exception as exc:  # transport/process failure
            return InvokeResult(error_kind="transient", error=f"{type(exc).__name__}: {exc}")

        text, error, tokens = parse_transcript(stdout)
        kind = classify_error(error, code)
        if kind is None and code != 0 and not text:
            kind = "transient"
        if kind is not None:
            logged = self._log_error(log_offset, model)
            logged_kind = classify_error(logged, code)
            if logged_kind in ("quota", "unavailable"):
                kind, error = logged_kind, logged
            # An error message may come on stderr when stdout had no event.
            if kind == "transient" and not error and stderr:
                error = stderr.strip()[:400]
            return InvokeResult(
                error_kind=kind, error=error, tokens=tokens, raw_text=text
            )

        if not text:
            logged = self._log_error(log_offset, model)
            if logged:
                kind = classify_error(logged, code) or "empty"
                return InvokeResult(
                    error_kind=kind, error=logged, tokens=tokens
                )
            return InvokeResult(
                error_kind="empty", error="no text event", tokens=tokens
            )

        parsed = parse_json_array(text)
        if parsed is None:
            return InvokeResult(
                error_kind="parse", error=text[:400], tokens=tokens, raw_text=text
            )

        results: Dict[str, str] = {}
        for entry in parsed:
            uid = entry.get("id")
            rewritten = entry.get("rewritten")
            if uid is None or not isinstance(rewritten, str):
                continue
            results[str(uid)] = rewritten
        if not results:
            return InvokeResult(
                error_kind="parse",
                error="JSON array held no id/rewritten entries",
                tokens=tokens,
                raw_text=text,
            )
        return InvokeResult(results=results, tokens=tokens, raw_text=text)
