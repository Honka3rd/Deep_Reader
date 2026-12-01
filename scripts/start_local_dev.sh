#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env.local"
UI_DIR="${ROOT_DIR}/Deep_Reader_UI"
BACKEND_ONLY=false
BUILD=false

show_help() {
  cat <<'HELP'
Usage: scripts/start_local_dev.sh [--backend-only] [--build]

Default: reuse the installed image, wait for API health, then start the host UI.
No image pull/build or model connectivity request occurs during ordinary startup.
--backend-only leaves the host UI unchanged.
--build explicitly rebuilds the API first; use after changing backend source.

.env.local selects the existing storage mode:
  file:     docker-compose.runtime.yml, isolated volume, API port 18000 by default.
  postgres: docker-compose.yml, existing SQL stack/migrations, API port 8000.
No data is migrated between these modes. Missing images fail with instructions.
Docker uses the current context (or the caller's DOCKER_CONTEXT).
Builds still require Docker Hub/package network access. An API proxy does not
configure Docker Desktop's image-pull proxy. Preserve existing caches and volumes.
HELP
}
for arg in "$@"; do
  case "${arg}" in
    --backend-only) BACKEND_ONLY=true ;;
    --build) BUILD=true ;;
    --help|-h) show_help; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "${arg}" >&2; show_help >&2; exit 2 ;;
  esac
done
command -v docker >/dev/null || { printf 'Docker is required.\n' >&2; exit 1; }
source "${ROOT_DIR}/scripts/load_local_env.sh" "${ENV_FILE}"

case "${DEEP_READER_STRUCTURED_STORAGE_BACKEND:-file}" in
  file)
    COMPOSE_FILE="${ROOT_DIR}/docker-compose.runtime.yml"
    API_IMAGE="${DEEP_READER_API_IMAGE:-deep-reader-recovery:20261129}"
    API_PORT="${DEEP_READER_CONTAINER_API_PORT:-18000}"
    ;;
  postgres)
    COMPOSE_FILE="${ROOT_DIR}/docker-compose.yml"
    API_IMAGE="${DEEP_READER_API_IMAGE:-deep_reader-api:latest}"
    API_PORT="${DEEP_READER_API_PORT:-8000}"
    ;;
  *) printf 'Unsupported storage mode; expected file or postgres.\n' >&2; exit 2 ;;
esac
COMPOSE=(docker compose --ansi never --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}")
"${COMPOSE[@]}" config --quiet
if ! docker info >/dev/null 2>&1; then
  printf 'Docker Engine is unavailable in the selected context. Start it first.\n' >&2
  exit 1
fi
if [[ "${BACKEND_ONLY}" == false ]]; then
  command -v npm >/dev/null || { printf 'npm is required for the UI.\n' >&2; exit 1; }
  [[ -x "${UI_DIR}/node_modules/.bin/vite" ]] || { printf 'Run npm ci in Deep_Reader_UI first.\n' >&2; exit 1; }
  if command -v lsof >/dev/null && lsof -nP -iTCP:"${DEEP_READER_UI_PORT:-5173}" -sTCP:LISTEN >/dev/null 2>&1; then
    printf 'UI port is occupied; use --backend-only or stop that UI first.\n' >&2
    exit 1
  fi
fi

if [[ "${BUILD}" == true ]]; then
  printf 'Explicit API build requested.\n'
  if "${COMPOSE[@]}" build --progress "${BUILDKIT_PROGRESS:-plain}" api; then
    :
  else
    result=$?
    printf 'API image build failed (exit %s); services were not changed by this launcher.\n' "${result}" >&2
    printf 'For auth.docker.io EOF, check Docker Desktop/daemon network or proxy. No automatic retry or cache deletion.\n' >&2
    exit "${result}"
  fi
fi
if ! docker image inspect "${API_IMAGE}" >/dev/null 2>&1; then
  printf 'Local API image is missing: %s\nRun scripts/start_local_dev.sh --build --backend-only first. No pull/build was attempted.\n' "${API_IMAGE}" >&2
  exit 1
fi
printf 'Using installed image %s; backend source changes require --build.\n' "${API_IMAGE}"

if [[ "${DEEP_READER_STRUCTURED_STORAGE_BACKEND:-file}" == postgres ]]; then
  if ! docker image inspect postgres:16-alpine >/dev/null 2>&1; then
    printf 'Local postgres:16-alpine image is missing. Pull it explicitly before SQL startup.\n' >&2
    exit 1
  fi
  "${COMPOSE[@]}" up -d --no-build --pull never --wait postgres
  # Retain the reviewed additive migration transaction for the explicit SQL mode.
  cat "${ROOT_DIR}/Deep_Reflective_Reader/db/migrations/003_interaction_version_guards.sql" \
      "${ROOT_DIR}/Deep_Reflective_Reader/db/migrations/004_reading_preferences.sql" \
      "${ROOT_DIR}/Deep_Reflective_Reader/db/migrations/005_learning_persistence.sql" \
    | "${COMPOSE[@]}" exec -T postgres \
      sh -c 'exec psql -X -v ON_ERROR_STOP=1 --single-transaction -f - -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
fi
if "${COMPOSE[@]}" up -d --no-build --pull never --no-deps --wait api; then
  :
else
  result=$?
  printf 'API startup/health failed (exit %s). Inspect this stack with:\n' "${result}" >&2
  printf 'docker compose --env-file .env.local -f %s logs --tail 50 api\n' "$(basename "${COMPOSE_FILE}")" >&2
  exit "${result}"
fi
printf 'API ready: http://127.0.0.1:%s (storage=%s)\n' "${API_PORT}" "${DEEP_READER_STRUCTURED_STORAGE_BACKEND:-file}"
if [[ "${BACKEND_ONLY}" == true ]]; then
  exit 0
fi
# Point the UI at this stack, not at an old container on the native API port.
export DEEP_READER_API_URL="http://127.0.0.1:${API_PORT}"
cd "${UI_DIR}"
exec npm run dev -- --host 127.0.0.1 --strictPort --port "${DEEP_READER_UI_PORT:-5173}"
