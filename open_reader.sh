#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-8765}"
URL="http://127.0.0.1:${PORT}/index.html"
echo "Starting DeepSeek-V4.1-Flash AI Infra Reader at ${URL}"
echo "Online GitHub Pages: https://yuancaoyaohw.github.io/deepseek-v41-flash-book/"
echo "Tip: You can also open file://${ROOT}/docs/index.html directly (zero CORS!)."
if command -v open >/dev/null 2>&1; then
  (sleep 0.6 && open "${URL}") &
fi
cd "${ROOT}/docs"
exec python3 -m http.server "${PORT}" --bind 127.0.0.1
