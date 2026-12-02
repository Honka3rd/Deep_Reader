# Python environment and native startup

Reconstructed on 2026-11-29 from source commit `5610e058`, not recovered from the
lost venv. The local baseline is CPython 3.12.6, macOS arm64, Node 24.16.0, and
pytest 8.4.2. `.python-version` and `.nvmrc` record these versions. Setup accepts
Python 3.12 patch releases, but a different interpreter/platform requires its own
validation. The legacy Dockerfile still uses Python 3.11 and is not covered by
this local recovery; no Docker/VPS deployment is claimed. UI `engines` and
`.npmrc` enforce Node 24.16+ within major 24 and npm major 11; the npm version
used here is 11.13.0. The dependency graph in the existing package lock was kept.

A later explicit Docker startup request is recorded separately in
[Container startup check](container-startup-check.md). It passed with the
existing Python 3.11.17 container configuration; it does not change the native
baseline or establish version parity/Linux locking.

## One environment

Run commands from the repository root. Install a native CPython 3.12 interpreter,
then use the standard library's venv; no global pip/Conda packages are inherited.
If `python3.12` is not on PATH, pass its absolute executable explicitly:

```bash
DEEP_READER_BASE_PYTHON=/path/to/python3.12 scripts/setup_local_env.sh
```

Or, when it is already on PATH:

```bash
scripts/setup_local_env.sh
```

The script reuses an existing compatible `Deep_Reflective_Reader/.venv`. It never
deletes a venv, clears caches, installs an OS interpreter, or overwrites an
existing `.env.local`. It installs the declared packages and explicitly prepares
the existing hash-verified tokenizer asset; these setup steps may use the network.
Normal launch commands do not install packages or download tokenizer assets.

Dependency inputs:

- `requirements.txt`: retained application direct pins.
- `requirements-dev.txt`: the same runtime plus pytest and HTTP client.
- `requirements-bootstrap.lock`: pinned setup tool.
- `requirements-macos-arm64-py312.lock`: resolved transitive pins and wheel hashes
  for the locally verified platform, installed with `--require-hashes` and wheels
  only. Regenerate intentionally when changing dependencies, never at startup.
- `constraints-py312.txt`: the same resolved versions for another platform's
  resolver. This constrains versions but is not a cross-platform wheel lock or
  proof of Linux compatibility. A missing wheel must fail rather than silently
  build a large dependency from source.

Do not copy `.venv` between machines or after moving the repository. Recreate it
at the destination from the tracked installation inputs. Continue using that one
environment for both the application and future tests.

## Configuration and secrets

Setup creates `.env.local` from `.env.local.example` with private permissions if
the file is missing. Configure only the two LLM fields below in that private file;
never put real keys in tracked templates, examples or validation logs. The legacy
`OPENAI_API_KEY` application bridge described in historical recovery records has
been removed. A successful health request does not verify remote credentials.

Native defaults: file repository, API 8000, UI 5173, loopback only, OCR disabled.
Native data paths are relative to `Deep_Reflective_Reader`, whose `data/` directory
is ignored. No PostgreSQL service or migration is started. OCR is optional and
requires separately prepared system executables and language assets before it is
enabled. `.env.example` remains the separate Docker Compose configuration example.

## LLM provider configuration

Current code-approved baseline (2026-12-02):
`c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8`. This is code approval, not deployment
or real-provider acceptance. The existing 80 lightweight controls are reused for
this documentation update; no tests or service startup were performed here.

Use only these two LLM settings (the example key is intentionally blank):

```dotenv
DEEP_READER_LLM_TYPE=Gemini
DEEP_READER_LLM_API_KEY=
```

- TYPE is required. Currently implemented types are `OpenAI` and `Gemini`;
  Grok, Qwen and other types are not implemented. Type spelling is case-insensitive.
- Both values are trimmed; missing/blank TYPE or KEY is rejected explicitly.
  A missing TYPE never selects OpenAI. No provider is guessed from key contents.
- Enter the matching provider's key privately. The generic KEY is its only
  application credential source; `OPENAI_API_KEY`, `GEMINI_API_KEY` and
  `GOOGLE_API_KEY` are not alternative configuration paths. There is no provider
  order, provider-specific key/model environment field, or cross-provider fallback.
- Existing shell loading forwards the two fields to the common Python settings
  parser for native and container use. Adapters do not read `.env.local` themselves.
- The runtime/container captures an immutable settings snapshot. After changing
  either setting, restart with a new runtime/container. Explicit resource
  shutdown/reinitialization in the *same* container keeps that original snapshot;
  it creates a new lazy adapter lifetime, not new configuration.

Actual resolver calls, from the backend package context, assuming the Gemini
configuration above has already been loaded by the normal environment entry:

```python
from config.llm_settings import LLMSettings
from llm.provider_registry import LLMProviderResolver
from llm.provider_types import LLMProviderType

resolver = LLMProviderResolver(LLMSettings.from_environment())
resolver.validate_configuration()  # Local base admission/dependencies; no remote probe.
try:
    default = resolver.get()
    by_string = resolver.get(" gemini ")
    by_enum = resolver.get(LLMProviderType.GEMINI)
    assert default is by_string is by_enum
    # resolver.get("openai") would raise provider_not_configured here.
finally:
    resolver.close()
```

For an OpenAI-configured runtime, use `"openai"` or `LLMProviderType.OPENAI`.
An explicit different type is rejected before that provider's SDK is constructed;
the same key is never tried against another vendor, and a mismatch does not silently
fall back to the configured vendor. Blank, unknown and non-string/non-Enum selections
also fail local validation. `get()` lazily constructs/reuses the selected adapter,
but these examples do not dispatch a completion. Application services should keep
using the injected `container.llm_provider()` facade, not create/close a resolver
per request; its Resource owns lifetime and dependent-work shutdown ordering.

`available` is a local admission concept, not a remote health result: required
configuration, registered implementation, installed dependencies, selected model
and the capabilities needed by the operation must be valid. Base
`validate_configuration()` does not establish every service-specific capability;
`get(required_capabilities=...)` and the consuming service perform their required
checks. No key authentication, quota or remote service availability is guaranteed.
There is no automatic probe, provider switch, retry or continuation added here.

### Gemini limits and remaining acceptance

| Boundary | Current status and impact |
|---|---|
| General text/structured completion adapter | Real SDK with mocked transport verified; real auth, quotas and semantic quality remain unverified. Only registered model `gemini-3.5-flash-lite`; default belongs to registration. |
| Local input token count | Returns `None`, not an OpenAI encoding or an invented count. Learning-mode translation/hints generation requiring measured capacity rejects before dispatch (`*_capacity_unavailable`). |
| Other generation services | Keep their existing admission/fallback contracts. For example ordinary Translate already has its own UTF-8-byte fallback; this closeout neither adds nor changes it, and does not certify its Gemini end-to-end behavior. Missing local counts do not imply that every service has the same refusal rule. |
| Embedding | No compatible Gemini implementation. OpenAIEmbedder never receives the Gemini key; required single/batch/dimension operations reject as `embedding_provider_unavailable`. No empty vectors or alternate credential fallback. |
| Index/QA/Prepare | Index creation and semantic retrieval/QA requiring that embedder are unavailable under Gemini-only configuration; a Prepare mode requiring index readiness cannot be claimed complete. Text-only paths and saved-data reads are separate; full Prepare/index/QA is not accepted. Existing optional heuristic scoring fallback does not make an index ready. |
| Persisted results and lifecycle | Existing saved-data behavior and explicit resource reinitialization have bounded regression evidence; not real persistence, concurrency or full application acceptance. |

Keep two independent future proposals: (1) Gemini local token counting, including
model/version compatibility, offline availability and measured-capacity admission
controls, without adding an estimate or remote count as an unreviewed substitute;
(2) compatible Gemini Embedding, including credential boundaries, model/dimension
and existing-index identity compatibility. Neither proposal authorizes a second key,
an embedding implementation, index migration/rebuild or new environment field.
Each needs its own scope and review before implementation. Deployment, real-model
and full-flow validation are subsequent separately authorized stages.

## Cache and interpreter isolation

Use `scripts/python_local.sh` instead of a bare `python`, `pip`, or `pytest`.
It invokes the project interpreter with `-E -s`, ignoring host PYTHON settings and
user site packages. It explicitly sets `-X pycache_prefix` to a local cache:

```text
${XDG_CACHE_HOME:-$HOME/.cache}/deep-reader/pycache
${XDG_CACHE_HOME:-$HOME/.cache}/deep-reader/tokenizer-assets
```

Optional absolute overrides are `DEEP_READER_PYCACHE_DIR` and
`DEEP_READER_TOKENIZER_ASSET_DIR`. Keep source, venv and caches on locally available
storage; no iCloud or OS-specific download/hydration operation is used. Cache
placement alone cannot guarantee filesystem availability.

## Start and stop locally

API terminal:

```bash
scripts/start_native_api.sh
```

UI terminal, after installing the Node version from `.nvmrc`:

```bash
cd Deep_Reader_UI
npm ci
cd ..
scripts/start_native_ui.sh
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` to the native API. Both services
run in the foreground, with no reload process for the API; Ctrl-C in each terminal
stops that service. There is no broad process-killing stop script for this mode.
`start_local_dev.sh`/`stop_local_dev.sh` are Docker-specific, not these native
launchers. Their corrected default reuses installed images; explicit `--build`
rebuilds. File mode selects the verified container stack at port 18000 and points
the host UI there. PostgreSQL mode selects the legacy SQL stack. See the container
startup document; native startup verification did not invoke those scripts.

## Validation and future guards

Small environment checks:

```bash
scripts/python_local.sh -m pip check
scripts/python_local.sh -c 'import sys, pytest; print(sys.executable, pytest.__version__)'
curl --fail --max-time 3 http://127.0.0.1:8000/health
```

Root pytest configuration disables third-party plugin autoload and selects only
`Deep_Reflective_Reader/scripts/tests`. That directory has no restored cases yet;
zero collected tests is not a PASS. Future guards must explicitly select the
new lightweight cases and use memory ports and fixed JSON. Do not run the old
flat scripts suite, real DB/model/OCR/UI scenarios, or a full guard as an
environment check. Never extend a stalled check into a long automatic retry loop.

## Recovery validation record

Completed on 2026-11-29, macOS arm64:

| Check | Observed result |
| --- | --- |
| Isolated venv | Python 3.12.6; `sys.prefix != sys.base_prefix` |
| Installation | 89 wheel packages; all installed versions match the recorded resolution |
| Dependency consistency | `pip check`: no broken requirements |
| Reusable setup entry | exit 0; reused the same venv and preserved `.env.local` |
| Tool imports | pytest 8.4.2, FastAPI 0.141.1, HTTPX 0.28.1; one combined import took 2.801 seconds |
| Tokenizer | o200k asset SHA-256 and runtime counting verification passed |
| UI installation/build | `npm ci` and `npm run build` exit 0; Vite reported a large-chunk warning |
| UI root page | HTTP 200 |
| Native API | startup completed; `/health`, `/reading-preferences/options`, `/reading-preferences/workspace`, `/documents` all HTTP 200 |
| UI-to-API proxy | `/api/health` and `/api/reading-preferences/options` both HTTP 200 |
| Secret handling | `.env.local` mode 0600; template key blank; startup used the preexisting shell key without copying it |
| Missing-key behavior | explicit safe startup failure before importing the application |
| Shutdown | API completed lifespan shutdown with exit 0; Vite stopped by Ctrl-C |

Installation download time is separate from test/import time. No old or new
business suite was run; these are environment/startup observations, not a pytest
PASS count or model/API-key acceptance. No paid generation, real database, OCR
semantics, interactive browser flow, Docker or VPS validation was performed.

Local transient evidence (not a portable artifact; `/tmp` may be cleared):
`/tmp/deep-reader-recovery-install-20261129.log`, its sibling `.json` pip report,
`/tmp/deep-reader-recovery-setup-20261129.log`,
`/tmp/deep-reader-recovery-ui-install-20261129.log`,
`/tmp/deep-reader-recovery-ui-build-20261129.log`, and
`/tmp/deep-reader-recovery-http-20261129.json`.
The tracked locks and this record preserve the installation inputs and outcomes.

Documentation read for this work: current AGENTS, backend standards, the scoped
scripts design/checklist ownership entries, and official references below.
Documentation written: this environment contract, `recovery-plan.md` for work
order/results, and the empty lightweight test directory's README for scope.
No historical module completion status or `progress.md` was promoted.

## Official references

- [Python venv](https://docs.python.org/3.12/library/venv.html): isolated,
  disposable environments, recreated rather than copied.
- [Python interpreter options](https://docs.python.org/3.12/using/cmdline.html):
  `-E`, `-s`, and `-X pycache_prefix`.
- [pip repeatable installs](https://pip.pypa.io/en/stable/topics/repeatable-installs/)
  and [hash checking](https://pip.pypa.io/en/stable/topics/secure-installs/).
- [pytest plugin control](https://docs.pytest.org/en/stable/how-to/plugins.html).
