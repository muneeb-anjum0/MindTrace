#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:?Usage: scripts/smoke-test.sh MODEL_ID}"
uv run mindtrace models discover --json
uv run mindtrace infer --model "$MODEL_ID" --prompt "Explain gravity in one sentence."
