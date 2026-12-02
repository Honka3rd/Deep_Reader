#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/load_local_env.sh"
cd "${ROOT_DIR}/Deep_Reflective_Reader"

"${ROOT_DIR}/scripts/python_local.sh" -m scripts.provider_startup
if [[ "${DEEP_READER_PDF_OCR_ENABLED:-0}" =~ ^(1|true|yes|on)$ ]]; then
  "${ROOT_DIR}/scripts/python_local.sh" -m scripts.verify_ocr_assets --load-models
fi
# One foreground process. Ctrl-C stops only this API; no reload/workers/installer.
exec "${ROOT_DIR}/scripts/python_local.sh" -m uvicorn main:app \
  --host 127.0.0.1 --port "${DEEP_READER_API_PORT:-8000}"
