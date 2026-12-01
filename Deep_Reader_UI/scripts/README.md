# UI checks by scope

Run from `Deep_Reader_UI` using the installed Node 24 / TypeScript toolchain:

```sh
npm run test:guard -- --list
npm run test:guard -- reading-settings
npm run test:guard -- summary-note enhancement
npm run test:guard -- reader-input
```

From the repository root, the equivalent entry is
`node Deep_Reader_UI/scripts/test-guard.mjs <group>`. Paths are resolved from the
entry, not the caller's working directory. A selection is required. Unknown
arguments, an empty selection or mixing `--all` with groups exits 2 before any
compilation or temporary directory. Repeated groups run once. The execution-only
`test-guard.mjs` always calls the core, including through a project-directory
symlink with spaces. It is not a library: import `test-guard-core.mjs` for
`runGuard`, `selectGroups` and the group definitions. Core imports (ordinary files,
node:test, stdin and node -e with application arguments) do not inspect entry
identity, dispatch work, emit guard diagnostics or change the caller's exit status.
Node reports an unreadable execution entry as an error; there is no silent entry
identity fallback or custom Node flag parser.

| Group | Existing test file | Production roots compiled (dependencies follow imports) |
|---|---|---|
| summary-note | test-summary-note-controller.mjs | summary-note/controller, generation-tasks |
| enhancement | test-enhancement-controller.mjs | structure-enhancement/controller |
| reader-workspace | test-reader-workspace-controller.mjs | reader-workspace/controller, generation-tasks |
| reading-settings | test-reading-settings.mjs | reading-settings/model, ReadingPreferencesService |
| reader-input | test-reader-input-model.mjs | shared/components/readerPaneResizeModel |

`npm run test:guard -- --all` explicitly selects **only these five groups**, currently
52 existing methods. This is not a default, commit gate, full UI acceptance or
replacement for DOM/backend checks. The entry is not attached to build/commit hooks.

The launcher compiles selected current source roots once using the locally installed
TypeScript with `rootDir=src`, then runs one native `node --test --test-concurrency=1`
command with explicit files. Node's standard per-file process isolation remains;
there is no custom per-case runner. Every invocation creates a fresh owned temp
output with a CommonJS package marker, overrides old build-root environment values,
and removes only that output after the direct child closes. No cache/global temp
cleanup, caller-output deletion, install, network, Python, browser or backend startup.
Compile errors stop before tests; test status remains native/nonzero and diagnostics
print the exact original groups to rerun. No fallback to `--all` or automatic retry.
SIGINT/SIGTERM forward only to the active direct child and wait for its close before
cleanup; an externally forced SIGKILL cannot be handled or certify cleanup.

Loader note: `READER_INPUT_BUILD_DIR`, like the other four internal build variables,
now points at the compiled **src root**. Its model is under
`shared/components/readerPaneResizeModel.js`. Prefer the launcher over manual build
variables; old pre-F root-level model output is not compatible. Static preference
JSON lives in `fixtures/`; maintain from reviewed API contracts, never generate
expected data from production validators during execution.

Entry/launcher controls, reported separately from business counts:

```sh
node --test scripts/test-guard-launcher.mjs
# Entry-boundary regression, including one real reader-input compilation/test run:
node --test --test-concurrency=1 scripts/test-guard-cli.mjs scripts/test-guard-launcher.mjs
```

## Mounted and other scripts

The five `summary-note`, `enhancement`, `reader-workspace`, `reading-settings`, and
`reader-input` `*-browser.html/.tsx` fixtures remain opt-in under an already running
Vite dev server. They use fixed mock data and supplement pure checks; this entry
never launches them. Their A–E observations do not certify all App, mobile/touch,
accessibility, persistence or backend behavior.

`accept-learning-reader.mjs` and `test-library-suite.mjs` are retired aggregate
notices: **exit 2, no dispatch, no PASS**. `npm run test:library` is retained only
as that compatibility notice. The scoped guard does not replace the Library/LLRN
integration suites they historically launched. Do not use old aggregate commands
from historical evidence as current acceptance instructions.

Deleted in F: `test-summary-note-live.mjs`, `test-content-read-live.mjs`, and
`test-reader-large-section-real.mjs`. These targeted hard-coded historical private
books/corpus, default localhost services and (for
summary-note) real writes/deletes. They had no executable consumers; historical
Markdown evidence remains. Their real persistence/large-book performance coverage
is retired, not proved by pure test results.

Other existing browser suites, Python/SQL/file-backed harnesses and supporting
fixtures are retained because they contain distinct coverage not replaced by A–E.
They are **outside the lightweight entry and unvalidated in F**, with no daily
aggregate. They must not be run as part of these commands; any external-harness
execution requires a separately authorized isolated scope. No current statement
here certifies old fixtures against current APIs. In particular:

- `test-library-*`, hierarchy/interaction/reader browser checks: full-App/DOM
  integration beyond pure owner logic; the aggregate body is retired.
- learning/translation tests, `learning-controller-api-fixture.py` and its three
  clients (`test-learning-reader-api`, `test-reader-mode-control`,
  `test-shared-translation-api`): separate session or HTTP/file-backed coverage,
  not selected merely because their names include controller/API.
- cleanup/source-review/region repair, enhancement live clients, `accept-*.py`,
  `test-cleanup-audit.py`: explicit external harness/SQL/file/backup or unique DOM
  scope; not lightweight acceptance or an instruction to run them.
- `learning-controller-fixtures.mjs`, `cleanup-menu-driver.mjs`: still referenced
  by retained scripts; not deleted as allegedly unused helpers.
- standalone rename-command-service and smart-cleanup-contract controls retain
  their own distinct scope; not automatically promoted into this five-group list.

See UI module design's F classification and checklist for actual execution evidence
and review status. Historical evidence is preserved without renewing its acceptance.
