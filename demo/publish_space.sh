#!/usr/bin/env bash
# Assemble the Hugging Face Space from this repo and push it.
# Needs: `hf auth login` with a write token, and the local index (copilot ingest).
# Usage: demo/publish_space.sh <hf-user>/energy-contract-copilot
set -euo pipefail
SPACE="${1:?usage: demo/publish_space.sh <hf-user>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(mktemp -d)"
hf repo create "$SPACE" --repo-type space --space_sdk gradio --exist-ok >/dev/null
mkdir -p "$OUT/src" "$OUT/data/index"
cp "$ROOT/demo/app.py" "$ROOT/demo/examples.json" "$ROOT/demo/requirements.txt" "$OUT/"
cp "$ROOT/demo/SPACE_README.md" "$OUT/README.md"
cp -R "$ROOT/src/copilot" "$OUT/src/"
cp "$ROOT/data/index/chunks.jsonl" "$ROOT/data/index/vectors.npy" "$ROOT/data/index/stats.json" "$OUT/data/index/"
find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
hf upload "$SPACE" "$OUT" . --repo-type space --commit-message "Update demo from GitHub"
echo "https://huggingface.co/spaces/$SPACE"
