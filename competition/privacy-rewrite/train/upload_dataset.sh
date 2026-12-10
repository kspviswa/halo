#!/bin/bash
# Upload the SFT-ready dataset to a private HF dataset repo.
#
#   ./upload_dataset.sh            # dry run: show what would be uploaded
#   ./upload_dataset.sh --push     # create the repo and upload
#
# Two files only: train.jsonl and test.jsonl in Halo's {messages: [...]} chat format,
# plus the manifest that records the split counts and the zero-straddle evidence.
set -euo pipefail

REPO="kspviswaphd/anamika-corpus"
SRC="$(dirname "$0")/../datasets/data/sft"

if ! command -v hf >/dev/null; then echo "hf CLI missing" >&2; exit 1; fi

echo "repo : $REPO"
echo "src  : $SRC"
wc -l "$SRC"/train.jsonl "$SRC"/test.jsonl

if [ "${1:-}" != "--push" ]; then
  echo
  echo "dry run. add --push to create the repo and upload."
  exit 0
fi

hf repos create "$REPO" --repo-type dataset --private --exist-ok
hf upload "$REPO" "$SRC" . --repo-type dataset --private
echo "uploaded: https://huggingface.co/datasets/$REPO"
