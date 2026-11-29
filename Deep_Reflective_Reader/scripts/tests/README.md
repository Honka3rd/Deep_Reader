# Lightweight API guards

During initial environment recovery this directory was intentionally empty.
That historical state did not constitute a PASS. The first recovery batch below
now restores Units1–3 and the language normalization case.
Root `pytest.ini` selects only this directory and disables third-party plugin
autoload. Do not run the older flat `scripts/test_*.py` suite as a recovery check.

Future guards use pytest, an in-process FastAPI client, fixed JSON, and memory
ports. Restore and review one unit at a time; no UI, real database, model calls,
OCR, Docker, process farms, or whole-repository scans belong in these guards.

## Recovery batch: Units1–3 (2026-11-29; external review pending)

Recovered tests: workspace preferences (3 API +4 error mappings), reading options
(3), book preference read (7), and language normalization (1). Their original
source was recovered from surviving diffs and recorded source reads, rather than
replaced with a new testing framework. The later Unit11 import-list correction
is retained. Workspace fixture cleanup now explicitly clears overrides in finally.

Run only this batch with the existing environment entry:

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_workspace_preferences_api.py \
  Deep_Reflective_Reader/scripts/tests/test_reading_options_api.py \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_language_code.py
```

Initial recovery run: 1 passed, 1 teardown error (unexpected OpenAI imports), exit1,
pytest1.99s/command2.67s. Restoring the previously implemented lazy package exports
in section_tasks and document_structure corrected the missing recovery prerequisite.
Final affected selection: 18 passed, 1 deprecation warning, exit0, no skip/xfail;
pytest0.57s/command0.88s. These runs overlap and are not additive coverage.
No dependency changes were made in response to the warning.

This is in-process API/memory evidence, not persistence, main startup or deployment
acceptance. At that checkpoint Units4–17 source recovery was inventoried only; Units18–23 remain deferred.
See [recovery inventory](../../../docs/guard-recovery.md) for provenance and limits.

## Recovery batch: Units4–7 (2026-11-29; external review pending)

Restore reviewed originals: book preference apply10, inactive learning read9,
saved learning read9 API +2 key controls, operation read10 including OPREAD-01.
Shared key calculations and existing service delegates are restored from their
original diff; generator execution is not part of this selection.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_apply_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_saved_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_operation_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py
```

One invocation (prefixed with `/usr/bin/time -p` for elapsed time): **47 passed**,
exit0, no skip/xfail, one existing TestClient deprecation warning; pytest1.14s,
whole command1.49s. The adjacent Unit3 seven cases protect apply/read behavior;
this is a scoped recovery selection, not a requirement to run every guard.
No package upgrade or environment/cache repair. Four test files match the recovered
source hashes exactly, including the independent wrong-book identity rejection.

Evidence and raw output: sibling `Deep_Reader-recovery-evidence-20261129/units4-7/`.
At that checkpoint Units8–17 remained inventory-only. No physical storage, generation, real concurrency,
main startup or deployment acceptance is claimed. Stop for review without commit.

## Recovery batch: Units8–11 (2026-11-29; external review pending)

Recovered reviewed originals: command receipts10, partial-result reads12, generate
request validation11 API +one direct control, existing-receipt replay10. Their
original context delegates and optional worker factory are restored. No successful
new-generation, worker execution or real storage acceptance is implied.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_learning_command_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_partial_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_validation_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_replay_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_operation_read_api.py
```

One invocation, prefixed with `/usr/bin/time -p`: **54 passed**, exit0, no skip/xfail,
one existing TestClient deprecation warning. Pytest1.28s; command1.64s. The ten
Unit7 cases protect directly shared status/identity behavior, including OPREAD-01.
No other guards ran; this scoped selection is not a mandatory all-guard policy.

Original test hashes, pure method-move/constructor AST proof, native output and
source/preservation records: sibling `Deep_Reader-recovery-evidence-20261129/units8-11/`.
Prior tests and environment are unchanged. At that checkpoint Units12–17 remained inventory-only;
Units18–23 are deferred. Stop for review without commit, push or container work.

## Recovery batch: Units12–17 (2026-11-29; external review pending)

Six original tests restore saved-result reuse10, existing operations10, terminal
flows11, notes11, summary12 and quiz15. Only necessary original route/dependency
prerequisites are restored. See the recovery inventory for exact-original versus
reassembled product boundaries and source hashes.

Do not combine these files indiscriminately: the original import-isolation assertions
intentionally prohibit dependencies needed by other functional groups. Keep the
following scoped selections separate; no new runner or module-unloading workaround.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_reuse_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_existing_operation_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_terminal_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_replay_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_note_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_summary_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_quiz_api.py
```

Using `/usr/bin/time -p`, results respectively:41/11/12/15 passed, each exit0,
zero skip/xfail. Pytest1.11/0.59/0.64/0.65s; whole commands1.46/0.92/0.97/1.00s.
Each has one existing TestClient deprecation warning, no environment repair.

Retained failure: combined note/summary/quiz initially reported1 passed/1 teardown
error, exit1, pytest0.86s/command1.22s. It mixed incompatible import bans and exposed
the missing original TopicGuidanceRegistry annotation-import isolation (FAISS).
After restoring that exact historical diff, the separate note/summary/quiz selections
passed. Tests were unchanged; failed invocation is not acceptance or extra coverage.

All1–17 restored units have separate scoped evidence, not a combined full run.
Units18–23 remain deferred. Commands/logs/diffs/source identities are in sibling
`Deep_Reader-recovery-evidence-20261129/units12-17/`. No physical persistence, CAS,
concurrency, model quality, worker execution, full application or deployment claim.

## Recovery batch: Units18–23 (2026-11-29; partial validation)

All six tests are restored byte-for-byte from the final recovered source manifest.
These units were historically implemented but unaccepted:18/19 had interrupted
startup/collection;20–23 had no execution result. Current results below supersede
neither the original failures nor external review. Unit18's old startup blocker did
not reproduce in the current environment; no environment/cache change was made.

The following are the exact six commands executed, each once from the repository
root. Do not treat this list as a mandatory daily suite or automatically retry the
two failing files. Original import-isolation bans require separate selections.

```bash
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_insight_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_thinking_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_qa_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_document_library_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py
```

| Unit | Result / exit | Pytest / command |
| --- | --- | --- |
|18 Insight |13 passed /0 |0.58s /0.95s |
|19 Critical thinking |8 passed /0 |0.56s /0.90s |
|20 QA |9 passed /0 |0.59s /0.94s |
|21 Reading content |1 passed,1 failed,1 teardown error /1 |0.81s /1.18s |
|22 Library/upload rejection |14 passed /0 |0.53s /0.93s |
|23 Lifecycle preflight |1 failed /1 |0.46s /0.80s |

Unit21's recovered fixture forbids the coordinator's `task_unit_resolver.split_mode`
configuration read; the resulting pytest failure also triggers a TestClient shutdown
error. Eight later nodes were not executed. Unit23's empty `chapters` fixture fails
formal document validation before HTTP;14 later nodes were not executed. Neither
file was changed to obtain PASS or rerun. They need a separately reviewed correction.
Each command has one pre-existing TestClient deprecation warning, no skip/xfail.

Raw output, source hashes, static wiring proof and preservation records are in
`../Deep_Reader-recovery-evidence-20261129/units18-23/` relative to the repository root.
See [recovery inventory](../../../docs/guard-recovery.md) for source provenance,
restored schema/QA prerequisites and the old startup evidence. Current main/schema
were merged locally rather than overwritten by a historical file. No physical
storage, upload publication, rename/delete success, real models, concurrency,
complete application startup or deployment acceptance is claimed. No commit/push.

## Applied Unit21/23 fixture correction (2026-11-29; review pending)

The historical failures above remain retained. Unit21 now supplies only the needed
read-only split-mode configuration and the real pure EnhancedParseTriggerEvaluator;
all resolution/preparation/generation calls remain prohibited. Unit23 now creates
a valid minimal hierarchy instead of chapters=[]. All25 original business test
functions and assertions are unchanged. Added3 controls keep stale layout source/
options and empty hierarchy explicitly rejected.

```bash
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py
```

Executed once:28 passed, exit0, no skip/xfail, one existing TestClient deprecation
warning. Pytest0.79s; command1.16s. No product/environment/dependency changes.
This closes the two local execution failures, pending external review of the fixture
changes; it does not certify physical persistence, concurrent operations or full
startup. Evidence: sibling `Deep_Reader-recovery-evidence-20261129/fixture-fix-21-23/`.

## Historical RECOVERY-01/02 correction — 2026-11-29 (superseded scope)

The original note+summary mixed run failed in the note teardown: 1 pass/1 error,
exit1, pytest0.60s/wall0.95s. Do not require mutually exclusive guard groupings.
All23 guards now observe only modules added during their own fixture/test execution;
existing prohibited lists, memory-state and immediate forbidden-call checks remain.
This is not collection-time import isolation, nor proof about cached module reuse.

The corrected mixed selection passed70/70 (exit0, no skips/xfails), pytest1.74s,
wall2.18s: Unit23/notes/summary39, adjacent selected cases20, backup controls9,
forbidden-call controls2. The retained Starlette deprecation warning is unrelated;
no dependency upgrade was made. Exact commands/output and recovery provenance are
in `docs/guard-recovery.md` and `/tmp/deep-reader-recovery-final-20261129/`.

`test_backup_identity_api.py` uses formal PostgreSQL identity logic over fixed
external read replies. It never connects to PostgreSQL, reads a book or deletes
files. The actual adapter wiring is static-only. The file-backend token remains
unrecovered/unsupported; RECOVERY-01 is not closed. RECOVERY-02 awaits external
review. No full API, real storage, model, startup or deployment acceptance.

## Current scope: lightweight schema/API closeout — 2026-11-29

RECOVERY-01 backend restoration is removed from this test acceptance scope; the
product gap is tracked separately. The restored product files remain unchanged.
Do not require PostgreSQL/file implementation or real storage validation to run
these guards. The previous SQL/catalog/file-stat test_backup_identity_api.py has
been removed, not disabled or relocated as another runnable test. Its prior diff
and execution logs remain historical evidence outside the repository.

Unit23 uses DocumentDeleteContextResponse.model_validate for fixed token fixtures,
StructuredDocument.from_dict for hierarchy data, and autospec/spec_set against
DocumentArtifactRepository. Formal request/response schemas and route preflight
execute unchanged. These are DTO/port contracts, not SQL schema acceptance.
Invalid fixtures fail at construction; malformed API input stops before external
ports. Existing stale-token, safe-storage-error and zero-write controls remain.
RECOVERY-02 case-local import observations and immediate forbidden-call sentinels
remain unchanged; note and summary run together.

Current execution: **46 passed**, exit0, zero skip/xfail; pytest1.00s, whole
command1.42s, one existing Starlette TestClient/httpx deprecation warning.
Unit23 contributes21 nodes (previous16 +3 invalid-fixture values,1 invalid API
request and1 autospec/signature control); note11, summary12 and prohibited-call
negative controls2 run in the same process. All pre-existing Unit23 test functions
and assertions are AST-identical; only fixture validation and the new controls
were added. No product/environment/dependency change in this narrowing step.

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py Deep_Reflective_Reader/scripts/tests/test_note_api.py Deep_Reflective_Reader/scripts/tests/test_summary_api.py Deep_Reflective_Reader/scripts/tests/test_guard_dependency_boundaries.py
```

Evidence: `/tmp/deep-reader-lightweight-closeout-20261129/` contains the native
pytest.log, exact command, scoped delta, schema/port mapping, source identities and
preservation checks. Previous failure and50/70-node evidence remains historical;
it is not combined into a new unique count or substituted for this run.

Lightweight schema/API closeout is locally validated, pending external review.
Backup backend product recovery remains separately tracked and is not a blocker
for this scoped test delivery. No real SQL schema/permissions, database behavior,
file backup identity, physical deletion, transactions, concurrency, models, full
startup or deployment acceptance is claimed. No stage/commit/push/container action.

## Original25-unit plan — Unit24 handoff

Units1–23 retain scoped recovery and lightweight closeout evidence above. Unit24
adds preparation API/readiness checks; Unit25 (manual structure/reparse/source
review) waits for explicit Unit24 approval and has not been implemented here.
RECOVERY-01 backend restoration remains outside lightweight guard acceptance.

### Unit24 execution / review handoff (2026-11-29)

First selected run:24 passed, exit0, no skip/xfail; pytest0.76s, command1.15s.
It contains22 Unit24 cases plus2 adjacent Unit21 layout/content cases. A subsequent
supervisor review requested independent missing-FAISS and missing-profile controls.
Those two rows were added to the existing readiness parametrize (no product change).
Affected readiness rerun:6 passed, exit0, no skip/xfail; pytest0.55s, command0.89s.
Four rows overlap the first run; do not add the runs into30 unique cases. The final
Unit24 file contains24 nodes, and the adjacent selected file contributed2 nodes.
One existing Starlette TestClient/httpx warning remains in each invocation.

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_preparation_api.py Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py::test_layout_and_ordered_content_share_identity
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_preparation_api.py::test_readiness_uses_formal_mode_requirements
```

Static evidence compares both moved route bodies, PDF helpers/mappings and shared
tracker against the pre-unit main.py; only injected port/activity references differ.
All other existing main functions, including reparse, are AST-identical. Formal
default wiring uses the same QA pipeline, section coordinator and single activity
object; the reparse decorator delegates to that shared tracker. Four original
package export names/implementations remain, now loaded on demand so the assets DTO
does not load the pipeline or FAISS. This was not verified by starting main.app.

Scope: formal API request/result orchestration and real cached-layout readiness/
projection over memory repository; preset PreparedDocumentAssets at the external
pipeline boundary. No actual parsing, asset creation, profile generation, OCR,
model, FAISS build, repository persistence, cross-process busy exclusion or full
startup acceptance. PrepareDocumentRequest.mode/structured_parser_mode retain
their existing string fields; validation of arbitrary mode values inside the real
pipeline is not claimed. PDF enum, unsafe-name and wrong-JSON-type transport
rejections are covered. No schema weakening or product policy change.

Evidence: `/tmp/deep-reader-unit24-20261129/` (native logs, commands, static proof,
scoped diff and source hashes). Unit24 is locally verified, pending supervisor
external review. Unit25 remains planned/not started. Original plan=25 units;
unit counts, test files and pytest nodes are distinct. No stage/commit/push,
container operation, dependency/environment repair or progress change.


## Unit25 lightweight handoff — 2026-11-29

Current original25-unit status: Units1–23 retain prior scoped evidence; Unit24
received supervisor scoped approval (independent26 passed/0.77s,24new+2adjacent).
The earlier Unit24 pending/not-started wording is historical. Unit25 is now locally
validated and pending external review; no global product/deployment promotion.

Production changes: move five manual/reparse endpoints and their unchanged mapping
helpers to structure_routes; register that same router in main with the original
section coordinator, enhancement service and PreparationOperations. Move image
preview to existing reading_content_routes with its existing service dependency.
Unit24 tracker/routes/tests and all previous guards are unchanged. Static AST
comparison finds13 moved functions identical after dependency/decorator changes;
all remaining main and reading route methods are unchanged. No main startup used.

Thirty Unit25 nodes exercise real manual projection, invalid depth/anchor/name,
overlap rejection; common/manual/enhanced request/result dispatch; invalid modes/
option combinations; real process-local confirmation-required check; preset source/
confirmation failure mapping; all three result-failure branches (manual409 included);
real preflight missing-source and activity/operation reads; real ReadingContentService
review state/PNG byte forwarding/missing/mismatch/storage error handling.
Coordinator parse/commit outcomes are preset formal DTOs, not an executed parser or
commit algorithm. Repository is autospec/spec_set; unselected methods immediately
fail. Fixture uses formal StructuredDocument and response validation. Loader ports
are narrowly spec_set and match the existing dynamic method signatures. All case
state is checked unchanged in finally, overrides cleared, client closed. Case-local
module observations do not certify imports performed before fixture setup.

Initial execution: exit1,1 setup error in2.36s; wall3.11s. The new fixture incorrectly
used empty chapters and the formal StructuredDocument validator rejected it. Zero
business cases passed. Raw failure is retained in pytest.log. Corrected only the
fixture to a tiny chapters/sections/task_units hierarchy and its independent token
expectation; no validator or product assertion was relaxed. Added supervisor's
manual commit409 matrix row with full response/failed activity/one commit/no reparse.

Corrected execution:34 passed, exit0, no skip/xfail/error; pytest3.19s, wall4.26s.
Counts:30 Unit25 nodes +2 Unit21 read/edit cases +2 Unit24 busy controls. Do not
add repeated attempts as unique coverage. Native durations show setup dominates
the listed slowest entries (largest0.12s); no stable speedup/benchmark claim. One
existing Starlette/httpx deprecation warning, no dependency changes.

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_structure_review_api.py Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py::test_default_and_selected_read_are_pure Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py::test_edit_delete_undo_use_formal_callback Deep_Reflective_Reader/scripts/tests/test_preparation_api.py::test_busy_same_document_has_no_external_calls
```

Limits: the real manual projector does not load source or validate that a supplied
source hash matches an actual file; this guard claims projection only. Real preview
forwards persisted review hash and server region to renderer. Memory renderer error
fixtures test mapping, not physical source validation or PNG rendering. Request/
result handling over preset coordinator DTOs does not validate parsing, OCR, model
execution, consent/source checks inside the real coordinator, commit transactions,
persistence, cross-process exclusion or full application startup. Enhanced operation
register/execute/lookup run the real synchronous memory code with fixed clock; no
worker, network, database or container used. RECOVERY-01 remains separate.

Evidence: /tmp/deep-reader-unit25-20261129/ (original failure, corrected native log,
commands, scoped diff, source identities, static proof). No stage, commit, push,
deploy, environment repair, progress edits or subsequent unit work.


## Final scoped external review — 2026-11-29

The supervisor has approved Unit24 and Unit25 within their stated lightweight
boundaries. These are independently executed external-review results:

- Unit24: 26 passed in 0.77s, exit 0, no skip/xfail; 24 Unit24 nodes plus
  2 adjacent Unit21 nodes. One existing warning.
- Unit25: 34 passed in 3.55s, exit 0, no skip/xfail; 30 Unit25 nodes plus
  4 adjacent nodes. One existing warning.

These durations are pytest-reported times, not whole-command measurements.
The selections overlap prior execution evidence and must not be added together
as unique business coverage. The supervisor also checked the route-move AST
equivalence, scoped file identities and preservation of pre-existing work.

The original 25 business units now each have their own scoped lightweight guard
and review record. This final round did not rerun all Units1–25 together. Earlier
failures and pending-review statements above are retained as historical evidence;
this entry records the subsequent limited approval without rewriting that history.

This is not exact-SHA approval, full-environment acceptance, or authorization for
commit/deployment. Real database/storage, parsing/OCR/model execution, physical
source verification and other explicitly excluded integration boundaries remain
unverified. RECOVERY-01 remains a separately tracked product gap.

This closeout changed only these two documentation files; no code/test changes,
test reruns, progress update, staging, commit, push or deployment were performed.


## EDGE-01/02 batch A delivery — 2026-11-29

Base is e8a4bbb05471a32a000c771203cd112794cbfbd7 with pre-existing environment
changes retained. Only batch A is implemented; EDGE-03/04/05 remain pending
separate approval and are not fixed or tested by this delivery.

EDGE-01: AskDocumentRequest now rejects empty/whitespace query with422 before
the route runs. QACoordinator.ask independently rejects with question_empty
before session creation/switch or preparation/retrieval/provider activity, protecting
direct callers. Valid input is returned unchanged by the validator; a mixed Unicode
question with leading/trailing spaces/newline reaches the standardizer and session
history unchanged. The fixed provider still only supplies external outputs; real
context, scope/relevance, prompt, capacity and session logic execute.

EDGE-02: note routes opt into production UnicodeSafeValidationRoute. Only a
RequestValidationError containing surrogate code points in body/error data is
converted to a constant safe422 detail with type invalid_unicode, loc body and
message Request contains invalid Unicode. It omits input/ctx/private text entirely.
Other validation errors are re-raised to the original FastAPI handler. main and
TestClient include the same note router; no app-only test exception handler,
raise_server_exceptions override, swallowed arbitrary exception or model bypass.
Note schema, service and Unicode code-point limit are unchanged. Ordinary invalid
note/revision response comparisons and successful text/tokens/revisions remain.

Local red run:6 failed,23 deselected,exit1; pytest1.08s,wall1.52s. Two API blank
queries returned200; two direct-service controls failed to raise; two escaped
high/low surrogate requests raised UnicodeEncodeError while serializing the
validation response. These failures are retained in red.log. No setup/environment
repair was involved. External earlier evidence is also retained separately.

Corrected selection:31 passed,exit0,zero skip/xfail; pytest0.74s,wall1.09s.
Counts:14 QA nodes (including2 direct service controls),15 note nodes,2 existing
forbidden-dependency controls. Nine new nodes:QA API2/direct2/validUnicode1,
note surrogate2/code-point limit2. The six red nodes are included in the31; do not
sum them as37 unique coverage. The note10000-emoji save/read succeeds;10001
rejects before repository access. Existing Chinese/emoji/newline/whitespace CRUD,
mutation conflict, stale token/revision and failure-preservation assertions pass.
Both new and existing sessions are unchanged after invalid QA requests.
One existing Starlette/httpx warning remains; no dependencies changed.

Commands:

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -q --tb=short --durations=10 Deep_Reflective_Reader/scripts/tests/test_qa_api.py Deep_Reflective_Reader/scripts/tests/test_note_api.py -k 'blank_query or unpaired_surrogate'
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_qa_api.py Deep_Reflective_Reader/scripts/tests/test_note_api.py Deep_Reflective_Reader/scripts/tests/test_guard_dependency_boundaries.py
```

Evidence: /tmp/deep-reader-edge-a-20261129/ (raw red/green output, limited diff,
static/source checks). Validation is in-process API and memory business logic;
no UI, real repository/database, model/network, OCR/FAISS, complete startup,
transaction/concurrency or deployment acceptance. Case-local import observation
is retained; it does not certify dependencies already loaded at collection.
No staging, commit, push, environment repair, progress update or B/C work.
External review pending.


## Batch B / EDGE-03 — repository reply identity (2026-11-29)

Base HEAD: e8a4bbb05471a32a000c771203cd112794cbfbd7 plus retained Batch A and
existing environment changes. Batch A subsequently passed the supervisor's
independent scoped review:34 passed in0.84s (31 formal regressions plus3 external
controls). That is separate historical evidence, not rerun in Batch B.

ReadingPreferencesService.read_book now checks each observed workspace scope,
book scope and exact requested document identity against the server-bound port.
Initial mismatches stop before source/profile resolution; later mismatches stop
before success projection. Existing LearningRoute safely maps PreferenceStorageError
to503 with detail unavailable/preference_storage_unavailable and no-store. No
foreign identity, scope or settings are returned. Legitimate revision changes
retain409 conflict/preference_snapshot_changed and the original workspace-change
short circuit. There is no retry, repair, implicit write or extra profile lookup.
Save/resolve_snapshot, routes, projections and repository implementations are unchanged.

New tests use decode_workspace/decode_book over fixed schema-valid JSON, including
legal but incompatible identities. Each mismatch changes only document, book scope
or workspace scope, at either the first or second observation; independent field
comparisons verify that isolation. A spec_set ReadingPreferencesRepository supplies
prepared DTO sequences, without deciding identity or snapshot validity. Assertions
check exact ordered calls and stopping points, complete error JSON, safe output,
zero writes and preserved memory, with existing case-local import checks retained.
Three full-response legacy controls retain tombstone, unknown mode and unsupported
settings-version reasons and stored data; two revision controls retain409 behavior.
The original seven book-read test bodies are unchanged.

Original external wrong-book control, before the fix:1 failed,exit1; pytest0.89s,
wall1.27s. API returned200 with doc_name=other.txt. Raw red.log is retained.
After the fix:31 passed,exit0,zero skip/xfail; pytest1.04s,wall1.42s.
Selection:18 book-read nodes (7 existing+6 identity+2 revision+3 legacy),10 book-apply,
2 adjacent learning-read,1 original external wrong-book control. The red node is
included in31; these runs are not32 unique cases. One existing Starlette/httpx
warning remains. No dependency changes were made.

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -c pytest.ini -q --tb=short /tmp/deep-reader-edge-data-review-20261129/test_external_edges.py::test_storage_wrong_book_reply_is_not_exposed_as_success
/usr/bin/time -p scripts/python_local.sh -m pytest -c pytest.ini -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py Deep_Reflective_Reader/scripts/tests/test_book_preferences_apply_api.py Deep_Reflective_Reader/scripts/tests/test_learning_read_api.py::test_normal_two_blocks_preserve_order_and_repeatability Deep_Reflective_Reader/scripts/tests/test_learning_read_api.py::test_learning_without_native_language_retains_saved_settings /tmp/deep-reader-edge-data-review-20261129/test_external_edges.py::test_storage_wrong_book_reply_is_not_exposed_as_success
```

Evidence: /tmp/deep-reader-edge-b-20261129/ (native red/green output, batch-only diff,
source identity and preservation checks). Memory API tests demonstrate rejection
of an incompatible port reply, not an observed real-database cross-book incident
or real repository isolation/authorization, persistence, transactions or concurrency.
No UI, database, model/network, OCR/FAISS, complete startup or deployment tested.
Batch B awaits external review; EDGE-04/05 remain unimplemented. No staging,
commit, push, environment changes, progress update or Batch C work.


## Batch C / EDGE-04/05 — persisted summary safety (2026-11-29)

HEAD e8a4bbb05471a32a000c771203cd112794cbfbd7 plus retained A/B/environment work.
Batch B received independent scoped external approval:31 passed,pytest1.01s,
wall1.38s,exit0. This historical evidence is separate from Batch C's selection.

SummaryInteractionService._load now validates the stored record's complete identity
against the resolved target independently of the map key/policy: interaction_type,
document_id,target_level,target_id,chapter_id,section_id,task_unit_id,content_block_id.
Completed payloads pass the existing SummaryPayload validator; original persisted
values are returned unchanged, without trimming, coercion or repair. Outer
StructuredDocument metadata can legally contain JSON that fails this domain check.
Invalid records raise content-free SummaryStorageError. Modern summary routes map
this error and response ValidationError to503 with exact detail summary_storage_invalid.
The fault belongs to stored/server data, not request validation (422). No raw
ValidationError/input/foreign identity is returned. Shared helpers and legacy routes
are unchanged; valid not-found/conflict and request error mappings are preserved.

Read and generate reuse reject corrupt data before provider/capacity/mutation.
Explicit refresh also fails closed for corrupt persisted records; it does not
automatically repair them. Valid/stale records retain normal explicit refresh and
source/publication checks. Legitimate old prompt/source-generation records remain
409/stale_target, distinct from503 corruption. No backend persistence repair added.

New controls:8 isolated identity fields (read or generate, not a Cartesian product),
6 persisted payload shapes (object body,blank,missing headline,12001-char body,
invalid point,13 points),1 corrupt refresh,1 metadata response-validation privacy,
2 legitimate stale controls. Fixed JSON uses StructuredDocument.from_dict; each
identity precondition proves only its selected field changed. Memory repository
only copies data/executes formal mutation callbacks, never decides freshness or
validity. Readonly fixtures compare the entire state, including corrupt artifact,
other book,notes/preferences, and profile in finally; provider accesses fail
immediately and zero mutation/capacity calls plus exact read counts are asserted.
Original12 summary node assertions remain unchanged.

Original external red:2 failed/1 passed,exit1,pytest0.66s,wall1.07s. Wrong-book was
200/completed; wrong-type body leaked stored-only-value. Blank body was already
rejected. Corrected selection:35 passed,exit0,pytest0.87s,wall1.23s,zero skip/xfail.
30 summary nodes (12 prior+18 new),2 note regressions (CRUD and missing-document),
3 original external controls. These overlap the red run; not38 unique cases.
One existing Starlette/httpx warning retained; no package changes.

Commands from repository root:

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -c pytest.ini -q --tb=short /tmp/deep-reader-edge-data-review-20261129/test_external_edges.py::test_storage_abnormal_summary_is_not_a_completed_success
/usr/bin/time -p scripts/python_local.sh -m pytest -c pytest.ini -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_summary_api.py Deep_Reflective_Reader/scripts/tests/test_note_api.py::test_note_crud_preserves_text_and_other_data Deep_Reflective_Reader/scripts/tests/test_note_api.py::test_missing_document_keeps_existing_error_contract /tmp/deep-reader-edge-data-review-20261129/test_external_edges.py::test_storage_abnormal_summary_is_not_a_completed_success
```

Evidence: /tmp/deep-reader-edge-c-20261129/ (native logs, batch-only diff, source
identity and preservation checks). Only _load and modern _summary_route changed
in existing product methods; original test bodies, main router registration and
shared interaction helper remain unchanged. No progress/global instruction edits.

Batch C awaits external review. Scope is real API/coordinator/service/domain logic
against schema-valid memory ports, not file/SQL integrity, authorization, concurrency,
model quality, complete startup, UI or deployment. Case-local imports cannot certify
modules already loaded during collection. General errors in other routes and legacy
transport boundaries were not redesigned or fully audited. No staging/commit/push,
container operations, environment repair, whole-suite run or further batch work.
