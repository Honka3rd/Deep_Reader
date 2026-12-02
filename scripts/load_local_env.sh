#!/usr/bin/env bash

# Source this file from local development scripts to load .env.local into the
# current shell before starting Docker Compose or other child processes.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  printf 'This script must be sourced, not executed directly.\n' >&2
  printf 'Usage: source scripts/load_local_env.sh [path/to/.env.local]\n' >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${1:-${ROOT_DIR}/.env.local}"
ENV_TEMPLATE="${ROOT_DIR}/.env.local.example"

if [[ ! -f "${ENV_FILE}" ]]; then
  printf 'Missing local environment file: %s\n' "${ENV_FILE}" >&2
  if [[ -f "${ENV_TEMPLATE}" ]]; then
    printf 'Create one with: cp %s %s\n' "${ENV_TEMPLATE}" "${ENV_FILE}" >&2
  fi
  return 1
fi

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

# Python owns type/key validation; do not export vendor aliases.
export DEEP_READER_ENV_FILE="${ENV_FILE}"
