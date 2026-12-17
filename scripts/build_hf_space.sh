#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for the Run 18 app (Run 22). Usage: scripts/build_hf_space.sh [out_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-build/hf_space}"
rm -rf "$OUT" && mkdir -p "$OUT/runs/Exp_2Docs_DOH_NCVBDC"
cp -r app.py src assets .streamlit "$OUT/"
cp runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl "$OUT/runs/Exp_2Docs_DOH_NCVBDC/"
mkdir -p "$OUT/prebuilt_index" && cp -r deploy/prebuilt_index/chroma_db "$OUT/prebuilt_index/"
cp deploy/hf_space/Dockerfile deploy/hf_space/requirements.txt deploy/hf_space/README.md "$OUT/"
find "$OUT" -name "__pycache__" -prune -exec rm -rf {} +
echo "Space folder ready: $OUT ($(du -sh "$OUT" | cut -f1))"
