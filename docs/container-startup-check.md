# Container startup check — 2026-11-29

This is the user's explicitly requested Docker follow-up to native environment
recovery. It uses the current working source, including uncommitted environment
changes; it is not an exact-SHA release or restoration of Units18–23.

## Scope

Build the existing root Dockerfile and start the actual API using
`docker-compose.runtime.yml`. The separate Compose project is
`deep-reader-runtime-check`, image `deep-reader-recovery:20261129`, with a new
named data volume and loopback port 18000. The API uses the supported file backend,
OCR disabled, at most 2 CPUs/1 GiB memory/128 processes, and no automatic restart.
It does not start PostgreSQL, modify the old stack, mount old book directories,
invoke models, or run the old test suite. The existing Dockerfile still builds and
checks its OCR assets; disabling runtime OCR does not remove those build stages.

The current Dockerfile uses Python 3.11; native recovery uses Python 3.12.6.
This exercise checks the existing container configuration as-is. It does not
claim the macOS wheel lock is a Linux lock or that both environments are identical.

## Commands

The supported launcher pair now selects the Compose file from `.env.local`:
`file` uses this verified runtime stack at port 18000; `postgres` uses the legacy
SQL stack. They do not move data between these modes.

```bash
scripts/start_local_dev.sh                 # existing image, API + host UI
scripts/start_local_dev.sh --backend-only  # existing image, API only
scripts/start_local_dev.sh --build --backend-only  # explicit rebuild, API only
scripts/stop_local_dev.sh                  # stop this stack and its host UI
```

Ordinary startup uses `--no-build --pull never`, checks the local image first,
and makes no model connectivity request. A missing image fails before services
are changed. Backend source changes require an explicit `--build`; ordinary
startup does not establish that a cached image includes new code. Stop retains
containers/images/data volumes and only signals a UI listener whose working
directory is this project's UI directory. `--backend-only` also works for stop.
The Docker launcher explicitly points the UI proxy to the selected API port.

Low-level commands used for the original scoped container verification:

Run from the project root with Docker Engine running. On this Mac the verified
context is `desktop-linux`; on another host choose that host's local Docker
context instead. No script assumes Docker Desktop is installed on every OS.

```bash
docker --context desktop-linux compose --env-file .env.local \
  -f docker-compose.runtime.yml config --quiet
docker --context desktop-linux compose --env-file .env.local \
  -f docker-compose.runtime.yml build api
docker --context desktop-linux compose --env-file .env.local \
  -f docker-compose.runtime.yml up -d --no-build --pull never api
curl --fail --max-time 3 http://127.0.0.1:18000/health
```

Historical 2026-11-29 behavior: `.env.local` bridged `DEEP_READER_LLM_API_KEY`
to `OPENAI_API_KEY`. That bridge is removed in the code-approved LLM Registry SHA
`c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8`; native and container configuration now
forward only `DEEP_READER_LLM_TYPE` and `DEEP_READER_LLM_API_KEY`, with shared Python
validation. Follow the [current collaborator settings](python-environment-portability.md#llm-provider-configuration).
The startup results below remain historical and do not validate deployment of
that new SHA. Do not print expanded Compose configuration or the container's
environment into a report. The secret file, host venv, user data,
node_modules and UI build outputs are excluded from the build context.

Stop this check without deleting its data:

```bash
docker --context desktop-linux compose --env-file .env.local \
  -f docker-compose.runtime.yml stop
```

Do not use `down -v`, prune images/volumes, or stop the original stack as cleanup.
The UI is not included in this Compose file; API docs are available under `/docs`.

## Evidence and result

The current-source image built successfully (exit 0):
`sha256:9ac0935f1512445f7148abfa69296b405c8d30fd96c928ff37fc859669e8f24e`.
The tokenizer and 23 OCR models passed the existing offline build checks.
This does not establish OCR recognition quality or generation behavior.

Observed runtime:

- Python 3.11.17 / aarch64, executable `/opt/venv/bin/python`.
- FastAPI 0.141.1, Pydantic 2.13.5, OpenAI 2.54.0,
  llama-index-core 0.14.24 and tiktoken 0.14.0; `pip check` passed.
- The container reached healthy. `/health`, `/reading-preferences/options`,
  `/reading-preferences/workspace`, `/documents`, and `/docs` returned HTTP 200.
  Options contained 19 languages; the new isolated library was empty. Preference
  responses retained `no-store`.
- Container hashes for `main.py`, `learning_routes.py`, `learning/service.py`,
  `app/qa_coordinator.py`, and `config/container.py` match the current working
  files. This is a five-file check, not a whole-repository integrity audit.
- Compose 2.13 discarded its `cpus` setting. The configuration was corrected to
  explicit CFS quota/period, then only this new container was recreated. Inspect
  confirms quota 200000 / period 100000 (2 CPUs), memory 1073741824 bytes and
  PID limit 128. The same named volume and built image were retained.
- The original `deep_reader-api-1` and old data mount were not replaced or
  modified. They restarted with Docker Desktop; their health is not counted as
  evidence for this build. No PostgreSQL validation or migration was performed.

The new API is intentionally left running at `http://127.0.0.1:18000`; `/docs`
serves its API documentation. The UI is not containerized in this check. No paid
model request, business regression suite, OCR semantics, or VPS validation ran.
No commit or push was made.

Transient evidence, which may disappear when `/tmp` is cleared:

- `/tmp/deep-reader-docker-build-20261129.log`
- `/tmp/deep-reader-docker-source-20261129.json`
- `/tmp/deep-reader-docker-http-20261129.json`

Follow-up environment hardening can align the native/container Python versions
and create a separately validated Linux dependency lock. The existing floating
Docker base tag and transitive dependency resolution were not changed by this
startup exercise, so this result is not a reproducible-release guarantee.

## Launcher correction after Docker Hub EOF

The reported `resolve image config ... docker/dockerfile:1` / anonymous-token
EOF occurred before application build/start. The old `start_local_dev.sh`
unconditionally used `up --build` and started PostgreSQL even for the recovered
file configuration; `stop_local_dev.sh` did not build. Both launchers now select
the same storage-mode stack, and ordinary startup reuses the installed image.
The existing Dockerfile syntax directive is retained. As documented by
[Docker](https://docs.docker.com/build/buildkit/frontend/), it selects an external
frontend; an explicit build can still need Docker Hub connectivity.

A single subsequent `docker pull docker/dockerfile:1` succeeded; the earlier EOF
cannot be attributed to a specific proxy/DNS/TLS cause from the available evidence.
No Docker network settings, login credentials, caches, or volumes were reset.

Validation: the missing-image control failed immediately with exit 1 and no
pull/build; a real backend stop/start preserved container ID, image and volume;
the ordinary full launcher started the UI and API without building or pulling.
UI `/`, UI `/api/health`, and the API's direct `/health` returned HTTP 200.
The full stop command then terminated only this project's UI and selected API;
ports 5173/18000 closed while the original stack stayed running. A final ordinary
start reopened both, retaining the same API container ID/image and data volume.
UI `/api/reading-preferences/options` also returned HTTP 200. The working UI/API
are left running for the user at ports 5173/18000.
The real PostgreSQL/migration branch and an additional full rebuild were not run
as part of this launcher correction. Bash syntax and Compose configuration checks
passed. The rebuild commands in AGENTS/workflow/main-agent instructions were
mechanically updated to include `--build`; review/approval policy is unchanged.
