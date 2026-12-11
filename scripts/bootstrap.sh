#!/usr/bin/env bash
set -euo pipefail

if command -v uv >/dev/null 2>&1; then
  UV=uv
elif [[ -x "$HOME/.local/bin/uv" ]]; then
  UV="$HOME/.local/bin/uv"
else
  echo "uv is not installed" >&2
  exit 1
fi

"$UV" python install 3.12
"$UV" sync --locked
mkdir -p data/cache artifacts logs
"$UV" run mindtrace db upgrade
printf 'MindTrace environment ready.\n'
