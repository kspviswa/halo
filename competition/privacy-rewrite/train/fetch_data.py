#!/usr/bin/env python3
"""Fetch the SFT splits the judge config reads.

    python competition/privacy-rewrite/train/fetch_data.py

The judge rerun is a clean checkout with no mounts and no token, so the training config
cannot point at a path only this machine has. This pulls the saved splits out of the public dataset repo into /tmp/anamika/sft_mixed,
which is what qwen3-0.6b-prw-lora-judge.yaml names. The repo is public, so no token is needed.

Only sft_mixed/* is fetched: the final training mix (26,142 rows), not the whole repo.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path("/tmp/anamika")
PATTERNS = ["sft_mixed/*"]


def main() -> None:
    path = snapshot_download(
        "kspviswaphd/anamika-corpus",
        repo_type="dataset",
        local_dir=str(DEST),
        allow_patterns=PATTERNS,
    )
    sft = DEST / "sft_mixed"
    for split in ("train", "test"):
        if not (sft / split).is_dir():
            raise SystemExit(f"missing split after download: {sft / split}")
    print(f"dataset ready at {sft} (from {path})")


if __name__ == "__main__":
    main()
