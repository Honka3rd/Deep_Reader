#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env.local"
BACKEND_ONLY=false
case "${1:-}" in
  --backend-only) BACKEND_ONLY=true ;;
  --help|-h) printf 'Usage: scripts/stop_local_dev.sh [--backend-only]\nStops the configured stack without building, pulling or deleting data.\n'; exit 0 ;;
  '') ;;
  *) printf 'Usage: scripts/stop_local_dev.sh [--backend-only]\n' >&2; exit 2 ;;
esac
[[ "$#" -le 1 ]] || { printf 'Too many arguments.\n' >&2; exit 2; }
source "${ROOT_DIR}/scripts/load_local_env.sh" "${ENV_FILE}"
case "${DEEP_READER_STRUCTURED_STORAGE_BACKEND:-file}" in
  file) COMPOSE_FILE="${ROOT_DIR}/docker-compose.runtime.yml" ;;
  postgres) COMPOSE_FILE="${ROOT_DIR}/docker-compose.yml" ;;
  *) printf 'Unsupported storage mode; expected file or postgres.\n' >&2; exit 2 ;;
esac

if [[ "${BACKEND_ONLY}" == false ]] && command -v lsof >/dev/null; then
  pids="$(lsof -nP -tiTCP:"${DEEP_READER_UI_PORT:-5173}" -sTCP:LISTEN 2>/dev/null | sort -u || true)"
  for pid in ${pids}; do
    process_dir="$(lsof -a -p "${pid}" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')"
    if [[ -n "${process_dir}" && "${process_dir}" -ef "${ROOT_DIR}/Deep_Reader_UI" ]]; then
      kill -TERM "${pid}" 2>/dev/null || true
      printf 'Requested shutdown of this project UI (pid %s).\n' "${pid}"
    else
      printf 'Left unrelated listener on UI port unchanged (pid %s).\n' "${pid}"
    fi
  done
fi
command -v docker >/dev/null || { printf 'Docker is required to stop the API.\n' >&2; exit 1; }
docker compose --ansi never --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" stop
printf 'Configured services stopped; containers, images and data volumes retained.\n'
