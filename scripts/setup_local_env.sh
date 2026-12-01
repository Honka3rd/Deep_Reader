#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${ROOT_DIR}/Deep_Reflective_Reader"
VENV_PYTHON="${BACKEND}/.venv/bin/python"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  BASE_PYTHON="${DEEP_READER_BASE_PYTHON:-python3.12}"
  "${BASE_PYTHON}" -E -s -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Python 3.12 is required")'
  "${BASE_PYTHON}" -E -s -m venv "${BACKEND}/.venv"
fi
"${VENV_PYTHON}" -E -s -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix else "Expected isolated Python 3.12 venv; existing directory was not modified")'

PYTHON_RUN="${ROOT_DIR}/scripts/python_local.sh"
"${PYTHON_RUN}" -m pip --disable-pip-version-check install --only-binary=:all: --timeout 15 --retries 0 \
  -r "${BACKEND}/requirements-bootstrap.lock"
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
  "${PYTHON_RUN}" -m pip --disable-pip-version-check install --require-hashes --only-binary=:all: --timeout 15 --retries 0 \
    -r "${BACKEND}/requirements-macos-arm64-py312.lock"
else
  printf 'Using pinned versions on an unverified platform; this is not deployment acceptance.\n'
  "${PYTHON_RUN}" -m pip --disable-pip-version-check install --only-binary=:all: --timeout 15 --retries 0 \
    -c "${BACKEND}/constraints-py312.txt" -r "${BACKEND}/requirements-dev.txt"
fi
"${PYTHON_RUN}" -m pip check

if [[ ! -e "${ROOT_DIR}/.env.local" ]]; then
  (umask 077; set -o noclobber; cat "${ROOT_DIR}/.env.local.example" > "${ROOT_DIR}/.env.local")
fi
# Existing secrets/configuration are never overwritten.
source "${ROOT_DIR}/scripts/load_local_env.sh"
cd "${BACKEND}"
"${PYTHON_RUN}" -m scripts.prepare_tokenizer_assets
printf '\nEnvironment ready. Start API: scripts/start_native_api.sh\n'
printf 'Install UI once: cd Deep_Reader_UI && npm ci\n'
printf 'Start UI in another terminal: scripts/start_native_ui.sh\n'
