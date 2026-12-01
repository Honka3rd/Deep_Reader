#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/load_local_env.sh"
cd "${ROOT_DIR}/Deep_Reflective_Reader"

API_KEY_CHECK="${OPENAI_API_KEY:-}"
if [[ -z "${API_KEY_CHECK//[[:space:]]/}" ]]; then
  printf 'Set DEEP_READER_LLM_API_KEY in .env.local, or export OPENAI_API_KEY. No key was printed.\n' >&2
  exit 1
fi
unset API_KEY_CHECK
"${ROOT_DIR}/scripts/python_local.sh" -m scripts.prepare_tokenizer_assets --verify-only
if [[ "${DEEP_READER_PDF_OCR_ENABLED:-0}" =~ ^(1|true|yes|on)$ ]]; then
  "${ROOT_DIR}/scripts/python_local.sh" -m scripts.verify_ocr_assets --load-models
fi
# One foreground process. Ctrl-C stops only this API; no reload/workers/installer.
exec "${ROOT_DIR}/scripts/python_local.sh" -m uvicorn main:app \
  --host 127.0.0.1 --port "${DEEP_READER_API_PORT:-8000}"
