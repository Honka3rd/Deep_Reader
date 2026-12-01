#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/Deep_Reflective_Reader/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  printf 'Project venv missing. Run scripts/setup_local_env.sh first.\n' >&2
  exit 1
fi

# -E/-s prevent global Python settings and user packages from entering this venv.
# Pass the cache explicitly because -E deliberately ignores PYTHON* variables.
CACHE_ROOT="${XDG_CACHE_HOME:-${HOME}/.cache}/deep-reader"
export DEEP_READER_TOKENIZER_ASSET_DIR="${DEEP_READER_TOKENIZER_ASSET_DIR:-${CACHE_ROOT}/tokenizer-assets}"
exec "${PYTHON}" -E -s -X "pycache_prefix=${DEEP_READER_PYCACHE_DIR:-${CACHE_ROOT}/pycache}" "$@"
