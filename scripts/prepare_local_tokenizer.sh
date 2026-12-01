#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="${ROOT_DIR}/Deep_Reflective_Reader"
if [[ -f "${ROOT_DIR}/.env.local" ]]; then
  source "${ROOT_DIR}/scripts/load_local_env.sh"
fi

cd "${BACKEND_DIR}"
exec "${ROOT_DIR}/scripts/python_local.sh" -m scripts.prepare_tokenizer_assets "$@"
