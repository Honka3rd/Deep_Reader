#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/load_local_env.sh"
cd "${ROOT_DIR}/Deep_Reader_UI"
if [[ ! -x node_modules/.bin/vite ]]; then
  printf 'UI dependencies missing. Run npm ci inside Deep_Reader_UI first.\n' >&2
  exit 1
fi
export DEEP_READER_API_URL="${DEEP_READER_API_URL:-http://127.0.0.1:${DEEP_READER_API_PORT:-8000}}"
exec npm run dev -- --host 127.0.0.1 --strictPort --port "${DEEP_READER_UI_PORT:-5173}"
