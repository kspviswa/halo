"""Fetch the two input datasets and record their Hugging Face commit SHAs."""

from __future__ import annotations

import json
from typing import Dict

from . import config


def _snapshot(repo: str, patterns, dest) -> str:
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().dataset_info(repo)
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        allow_patterns=list(patterns),
        local_dir=str(dest),
    )
    return info.sha


def ensure_inputs() -> Dict[str, str]:
    """Download only the text parquet files if missing. Return commit SHAs.

    The 8.7 GB of PMC image zips are deliberately not fetched: this is a
    language task and ``cases.parquet`` already holds every case text.
    """
    config.RAW.mkdir(parents=True, exist_ok=True)
    shas: Dict[str, str] = {}
    if config.COMMIT_SHAS_FILE.exists():
        shas = json.loads(config.COMMIT_SHAS_FILE.read_text())

    if not config.MULTICARE_CASES.exists():
        shas[config.MULTICARE_REPO] = _snapshot(
            config.MULTICARE_REPO,
            ["cases.parquet", "abstracts.parquet"],
            config.MULTICARE_DIR,
        )
    if not config.NEMOTRON_TRAIN.exists():
        shas[config.NEMOTRON_REPO] = _snapshot(
            config.NEMOTRON_REPO,
            [
                "data/train-00000-of-00001.parquet",
                "data/test-00000-of-00001.parquet",
            ],
            config.NEMOTRON_DIR,
        )

    # Fill any SHA we could not read from the cache file.
    if config.MULTICARE_REPO not in shas or config.NEMOTRON_REPO not in shas:
        from huggingface_hub import HfApi

        api = HfApi()
        shas.setdefault(config.MULTICARE_REPO, api.dataset_info(config.MULTICARE_REPO).sha)
        shas.setdefault(config.NEMOTRON_REPO, api.dataset_info(config.NEMOTRON_REPO).sha)

    config.COMMIT_SHAS_FILE.write_text(json.dumps(shas, indent=2, sort_keys=True) + "\n")
    return shas


def load_commit_shas() -> Dict[str, str]:
    return json.loads(config.COMMIT_SHAS_FILE.read_text())
