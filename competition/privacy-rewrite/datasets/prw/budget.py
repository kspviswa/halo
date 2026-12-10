"""Read the OpenRouter key's remaining balance.

The spec makes the key's hard limit the only ceiling.  There is no cost guard:
the build reads the balance at the start and before each batch of work, and
stops cleanly when the balance falls below ``config.BUDGET_STOP_USD``.
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from . import config

AUTH_KEY_URL = "https://openrouter.ai/api/v1/auth/key"


def fetch_balance_usd(key: Optional[str] = None, retries: int = 3) -> float:
    """Return the remaining spendable USD on the key."""
    key = key or config.openrouter_key()
    headers = {"Authorization": f"Bearer {key}"}
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = requests.get(AUTH_KEY_URL, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json().get("data") or {}
            for field in ("limit_remaining",):
                if data.get(field) is not None:
                    return float(data[field])
            budget = data.get("effective_budget") or {}
            if budget.get("remaining_usd") is not None:
                return float(budget["remaining_usd"])
            for field in ("remaining_usd",):
                if data.get(field) is not None:
                    return float(data[field])
            limit = data.get("limit")
            usage = data.get("usage")
            if limit is not None and usage is not None:
                return float(limit) - float(usage)
            raise ValueError(f"no balance field in response: {sorted(data)}")
        except Exception as exc:  # network or shape
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not read OpenRouter balance: {last_err}")
