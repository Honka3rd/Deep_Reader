# Lightweight guard recovery — 2026-11-29

Current HEAD is `5610e05882c1b9ea0db8d2878215b7f1d96aa81b`, plus the existing
uncommitted environment/startup work and this recovery batch. The later baseline
`fa2d92c94e4933a85add1ad1b23f0719eaa7061c` is still unavailable as a Git object.
Recovered source excerpts do not recreate that commit or confer its approval.

## Recovery inventory

Initial inspection found only the Unit1 patch and summaries. A subsequent bounded
inspection of the surviving November25/27 Codex source-read records found complete
test source for all seventeen units. This supersedes the earlier summary-only
assessment. These are source recovery results, not current business validation.

| Unit | Guard | Source available | This batch |
| --- | --- | --- | --- |
| 1 | workspace preferences | full original patch and matching source hash | restored; 3 API +4 mapping controls pass |
| 2 | reading options | complete cat output; matches reviewed SHA256 aacbe8a8… | restored; 3 pass |
| 3 | book preference read | complete git show of fa2d92c, including product extraction diff | restored; 7 pass |
| 4 | book preference apply | complete source reconstructed from overlapping reads, historical hash match | restored; 10 pass in current batch; external review pending |
| 5 | inactive learning read | complete source, historical hash match | restored; 9 pass in current batch; external review pending |
| 6 | saved learning read | complete source, historical hash match | restored; 11 pass in current batch; external review pending |
| 7 | operation read | complete source plus OPREAD-01 correction, historical hash match | restored; 10 pass in current batch; external review pending |
| 8 | command read | complete source, historical hash match | restored; 10 pass in current batch; external review pending |
| 9 | partial-result read | complete source, historical hash match | restored; 12 pass in current batch; external review pending |
| 10 | generate validation | complete source, historical hash match | restored; 12 pass in current batch; external review pending |
| 11 | receipt replay | complete source, historical hash match | restored; 10 pass in current batch; external review pending |
| 12 | saved-result reuse | complete source, historical hash match | restored; 10 pass in current batch; external review pending |
| 13 | existing operation | complete source, historical hash match | restored; 10 pass in current batch; external review pending |
| 14 | immediate terminal flows | complete source, historical hash match | restored; 11 pass in current batch; external review pending |
| 15 | notes | complete source, historical hash match | restored; 11 pass in current batch; external review pending |
| 16 | summary | complete source, historical hash match | restored; 12 pass in current batch; external review pending |
| 17 | quiz | complete source, historical hash match | restored; 15 pass in current batch; external review pending |

The language-code test is restored verbatim from the complete user-supplied source.
No final test file in this batch is a summary-based rewrite. The initial Unit2/3
reconstruction drafts were replaced with recovered originals before validation.
The test sources above are available in full; the complete later production
dependency changes and their final reviewed versions still require reconciliation
before further batches can be restored and executed. Units4–7 prerequisites are now reconciled below. Partial method/route/constructor
diffs and contracts are not treated as a complete product recovery.

## Applied scope and necessary differences

- Four test files only: test_workspace_preferences_api.py,
  test_reading_options_api.py, test_book_preferences_read_api.py, test_language_code.py.
- Original learning errors move to learning/errors.py; generation error types move
  to section_tasks/learning_errors.py. Existing imports re-export the same classes.
  learning/__init__.py resolves exports lazily. These changes are from the original patch.
- Recovered section_tasks/__init__.py and document_structure/__init__.py defer
  heavyweight exports. Their complete export-name/module mappings and __all__ order
  match the old source statically. The optional exports retain original fallback semantics.
- Recovered learning/book_preferences.py and the service delegation retain the exact
  document-first, preferences-second read body. AST comparison proves the moved method
  unchanged and every other LearningService method unchanged. No service/worker import
  was used for this verification.
- The three old tests retain Unit11's removal of only learning.service from their
  forbidden-import lists. Worker/models/concrete stores remain forbidden. Unit11's
  constructor changes themselves are not restored in this batch.
- Workspace fixture teardown explicitly clears overrides in finally; its business
  tests and mapping assertions are unchanged. This small recovery adjustment is
  disclosed separately from exact source restoration.

## Validation evidence

Only the four files in the tests README command were selected. Native pytest8.4.2
was used through unchanged scripts/python_local.sh and the existing venv/cache.
`/usr/bin/time -p` measured the whole command; it is not an additional runner.

1. Initial attempt: 1 passed, 1 teardown error, 1 warning; exit1; pytest1.99s,
   real2.67s. The first workspace business assertions passed, but the forbidden-import
   assertion caught openai. This is a failed selection, not acceptance.
2. Static investigation found two missing historical package-boundary changes:
   section_tasks eagerly imported ChapterSummaryService/LLM split and embedding
   helpers, and document_structure eagerly imported concrete storage/splitters.
   Their original lazy-export implementations were recovered from a recorded cat.
3. After that code correction, the same affected selection passed18/18, exit0,
   zero skip/xfail, one existing Starlette HTTPX deprecation warning.
   Pytest0.57s; command real0.88s. No environment repair or warning-driven upgrade.

The final 18 nodes comprise 13 API cases, 4 error mapping controls and 1 language
case. Repeated nodes from the failed attempt are not additional coverage. No timing
claim is made about other units, cold environments or complete application startup.

Evidence directory (outside the repository):
`/Users/wangzeli/Projects/Deep_Reader-recovery-evidence-20261129/units1-3/`.
It includes original source/provenance, both raw pytest logs, scoped AST proofs,
source hashes, minimal diffs, prior-work preservation checks, and the Units4–17
source-fragment index and historical hash matches. Original session logs are read
as data only, never executed. At completion of that first batch, Units4–17 files remained outside pytest collection.
The second batch below restores Units4–7 only; Units8–17 still remain outside it.

## Unrecovered and unverified scope

Beyond the current shared-key recovery, later context source/partial delegates, worker_factory,
terminal-flow wiring, and note/summary/quiz router and dependency boundaries need
their own source reconciliation and review. Other completed product protections,
retired test removal, and all Units18–23 remain outside this batch.
No real database, disk persistence, SQL/CAS/concurrency, generation, main startup,
UI, model quality, container, or deployment acceptance is claimed.
Historical PASS is not substituted for the current result. No stage, commit or push.

- [ ] Review recovered Units1–3 and the necessary import boundaries; current18/18
  is scoped self-validation, not renewed external approval or whole-module completion.
  Timestamp: 2026-11-29

## Recovery batch: Units4–7 (2026-11-29; external review pending)

Restore the four hash-matched reviewed test originals, including OPREAD-01's
same-operation-ID/wrong-document control. Recover only Unit6's original pure
translation/hints key extraction and delegates. Preserve version constants,
validation order and all generator behavior. No new cases or testing framework.
Verify the four restored files and adjacent Unit3 book-read in one selected
pytest invocation through scripts/python_local.sh; historical PASS is not current
evidence. Keep existing environment, source changes and previous evidence intact.

- [ ] Review the recovered Units4–7 and pure key boundaries after current execution.
  Timestamp: 2026-11-29

Current result: one invocation passed **47/47**, exit0, zero skip/xfail, one existing
Starlette HTTPX deprecation warning. Pytest1.14s; whole command real1.49s. Counts:
Unit4 apply10, Unit5 inactive-read9, Unit6 saved-read9 API +2 direct key controls,
Unit7 operation-read10, plus adjacent Unit3 book-read7. No other guards ran.
The previous batch's18 results are historical and are not added to this selection.

All four restored tests are byte-identical to the recovered reviewed source and
its historical SHA256 records. Unit7 keeps OPREAD-01: operation_id=OP equals the
request, only bound document=OTHER differs, with explicit pre-request assertions.
No OTHER_OP remains. No assertion was reconstructed or weakened.

The original three-file Unit6 patch was recovered from November25 session record947
and applied without changes: learning_cache gains translation_key_for/hints_key_for;
the two generation services delegate. Scoped AST proof establishes unchanged
signatures, exact calculation/validation order after version-alias normalization,
all keyword arguments forwarded, and unchanged remaining cache/generator AST.
Generator modules were not imported for that check. Existing Unit1–3 lazy-package
and error boundaries remain intact; no additional import workaround was necessary.

Only the four tests, three key implementation files, this recovery record and
tests/README.md changed in this batch. The latter documents current commands and
results; this record tracks provenance and pending review. No dependency, environment,
startup/Docker script, global instruction, pytest default or progress change.
Evidence: sibling Deep_Reader-recovery-evidence-20261129/units4-7, including raw
pytest.log, pytest-result.json, historical-unit6-diff.txt, unit6-original.patch,
test-source-proof.json, static-proof.json, batch.diff, tested-source.json and
preservation-final.json. Existing uncommitted work is preserved except the explicitly
recovered key changes and these two recovery-document updates.

Memory API success does not validate physical repository lookup/authorization,
transactions, durable persistence, real concurrency/lease transitions, generator
execution, model quality or complete application startup. Units8–17 are not restored
by this batch; Units18–23 remain deferred. No stage/commit/push/container operation.

## Recovery batch: Units8–11 (2026-11-29; external review pending)

Restore the four last-reviewed, hash-matched original tests: command receipt10,
partial-result12, generate validation11 API +1 direct control, receipt replay10.
Apply only their original context-method relocations/delegates and optional worker
factory. Preserve request/reconcile/wait/shutdown policies, default worker wiring,
all prior work and OPREAD-01. Previous tests already retain Unit11's sole
learning.service import-ban removal; other heavy import bans remain.
Validate this batch plus adjacent Unit7 operation status in one scoped invocation
using scripts/python_local.sh, after static original-source/delegation checks.
Historical results are provenance only, never this batch's execution acceptance.

- [ ] Review recovered Units8–11 and their necessary context/constructor boundaries.
  Timestamp: 2026-11-29

Current result: one invocation passed **54/54**, exit0, zero skip/xfail, one existing
Starlette HTTPX deprecation warning. Pytest1.28s; whole command real1.64s. Counts:
Unit8 command-read10, Unit9 partial-read12, Unit10 eleven API rejection cases +one
direct valid source control, Unit11 replay10, adjacent Unit7 operation-read10.
Thus53 API cases +one direct control; no successful new-generation acceptance.
Prior selections are historical and are not added to this invocation's coverage.

All four tests are byte-identical to the recovered reviewed source and historical
SHA256 records. Unit7 including OPREAD-01, all previous test files, and their
retained Unit11 import-list corrections are unchanged this batch.

Product recovery uses original source diffs from November27 records23/160/286:
- lookup_command, read_partial_snapshot and source_binding move unchanged from
  LearningService to LearningContext; service forwards all original parameters.
- read_partial retains its batch-only response; two status observations and
  source/settings/checkpoint checks retain their exact original method body.
- Optional keyword-only worker_factory=None lazily imports the original worker
  only for the default branch, preserving context/clock/lease_ms/max_workers.
  The injected branch constructs the formal service without importing a worker.
- Scoped AST proof verifies exact moves/signatures/delegates, constructor/default
  parameters and unchanged remaining context/service AST, including request,
  reconcile, wait and shutdown. Static checks never import the worker.

This batch changes eight files: four restored tests, context.py, service.py, this
recovery record and tests/README.md. Documentation records provenance, commands,
results and pending review without promoting module or deployment status.
Environment/venv/cache/dependency locks, Docker/startup files, pytest defaults,
progress and previous work are preserved. No stage/commit/push/container operation.

Evidence: sibling Deep_Reader-recovery-evidence-20261129/units8-11/. Files include
original patches, test-source-proof.json, static-proof.json, selected-nodes.txt,
pytest.log, pytest-result.json, batch.diff, tested-source.json, preservation-final.json
and delivery-report.txt. Original session output was treated as data, not executed.

Only prepared memory replies through formal API/business logic were exercised.
Actual repository lookup/authorization, checkpoint integrity, durable receipts,
transaction/CAS/concurrency, worker lifecycle, paid dispatch, successful generation,
model quality, main startup and deployment remain unverified. Default worker wiring
has static equivalence evidence only. Units12–17 remain source inventory, not
restored/executed here; Units18–23 remain deferred. Stop for external review.

## Recovery batch: Units12–17 (2026-11-29; external review pending)

Restore the six reviewed original tests for saved-result reuse, existing operations,
immediate terminal branches, notes, summary and quiz. Recover their original shared
routers and necessary annotation/on-demand import boundaries; production main must
register the same routers. Keep formal services, validators, source protection and
publication callbacks unchanged. Compare original source hashes and scoped AST before
scoped pytest executions through scripts/python_local.sh. Preserve prior
work, environments and historical evidence. No new testing design or heavy suite.

- [ ] Review recovered Units12–17 and the necessary routing/import prerequisites.
  Timestamp: 2026-11-29

### Current result and retained failed selection

| Selection | Native result | Exit | Pytest | Whole command |
| --- | --- | --- | --- | --- |
| Units12–14 + adjacent Unit11 | 41 passed, 1 warning | 0 | 1.11s | 1.46s |
| Initial combined note/summary/quiz attempt | 1 passed, 1 teardown error, 1 warning; incomplete | 1 | 0.86s | 1.22s |
| Unit15 note, corrected prerequisite/isolated selection | 11 passed, 1 warning | 0 | 0.59s | 0.92s |
| Unit16 summary | 12 passed, 1 warning | 0 | 0.64s | 0.97s |
| Unit17 quiz | 15 passed, 1 warning | 0 | 0.65s | 1.00s |

Final successful selections have zero skip/xfail. This batch restores69 test nodes
plus ten adjacent Unit11 regressions; the initial note execution overlaps and is
not added to coverage. Each warning is the existing Starlette TestClient/HTTPX
deprecation; no dependency changes were made. No timeout or cold-start speedup claim.

The initial combined selection was incorrectly grouped: note prohibits importing
summary services, and summary prohibits the quiz generator; pytest collection imports
all selected modules before any case. Learning guards also prohibit config while
the coordinator imports a pure configuration class. Preserve these original guards
and run the corresponding selections separately; do not weaken bans or unload modules.
The same failed attempt also exposed an omitted historical prerequisite:
TopicGuidanceRegistry imported annotation-only embedding dependencies, which import
FAISS through EmbeddingSimilarityService. The original TYPE_CHECKING diff was found
in November22 session record9504 and restored, retaining every executable method.
No unchanged failed command was retried. Notes were revalidated after code correction
in an isolated selection; summary and quiz then ran separately. The failure remains
in pytest-B.log, not replaced by the later PASS results.

### Restoration source and necessary differences

- Six test files are byte-identical to recovered last-reviewed source, with historical
  SHA256 matches. No fixture, assertion, callback, expected result or test count changed.
- Five production route/helper files are complete originals with historical hashes:
  note_routes, reading_interaction_route_support, summary_routes, summary_route_support,
  quiz_routes. main registers those same routers with its existing coordinator.
- Unit15 main and Unit17 quiz import changes use original diffs. Summary/quiz main
  registration is reassembled from full router sources and original main functions.
  Scoped AST proof covers23 moved route/helper functions, preserving bodies, schemas,
  decorators/paths and error semantics after only coordinator dependency substitution.
  Other main AST is unchanged. Main application itself was not launched.
- ChapterSummaryService has its exact original historical file hash after restoring
  annotation-only imports. Coordinator has the original recorded import header and
  local availability/splitter/preparation imports at their documented use sites.
  Complete coordinator bytes are reassembled, not claimed as an exact full-file copy.
- The recorded prompt_version function is restored exactly, with summary/quiz-only
  constant lookup. Other policy AST is unchanged; versions still come from original
  modules. ChapterQuizService, quiz generator and TopicGuidanceRegistry recover
  annotation-only dependency boundaries. All five import-only files retain their
  executable AST after import statements/TYPE_CHECKING blocks are excluded.
- The six tests, five route/helper files, main, coordinator and five section_tasks
  import/policy files, plus this recovery record and tests README comprise20 files.
  No old heavy runner, registry, manifest, receipt framework or retired tests restored.

Read contracts: reused AGENTS/backend standards; current/recovered scripts unit
scopes, app TASK-05/S06B-01 boundary, section_tasks §24.5 summary/note and quiz
contracts, original router/service bodies and prior recovery documentation.
Documentation changes are limited to recovery inventory/provenance/results and the
tests README's scoped commands and limits. Pending review items remain unchecked.
No progress, global instruction, dependency/cache/venv, pytest-default, env, Docker
or startup-script modifications. Existing uncommitted changes remain protected.

Evidence: sibling Deep_Reader-recovery-evidence-20261129/units12-17; original sources/
patches, reassembly-notes.txt, test/product source proofs, static-proof.json, all five
raw pytest logs and command/result JSONs, batch.diff, tested-source.json and
preservation-final.json. No stage/commit/push/container operation.

All Units1–17 now have restored source and batch-specific execution evidence. This
is not a new combined all-guard run or whole-module approval. Each earlier batch's
result remains separate. Units18–23 are deferred. Real persistence, repository CAS/
claim decisions, concurrency, paid models, worker generation/waits, complete main
startup, Docker and deployment remain unverified. Memory callback publication and
fixed provider outputs do not establish physical transactions or model quality.
Stop for external review.

## Recovery batch: Units18–23 (2026-11-29; source restored, partial validation)

Historical status differs from Units1–17: these six units were implemented but not
accepted. The original combined implementation stopped in Unit18/19 startup or
collection; Units20–23 had no execution evidence. The later November28 Unit18-only
investigation found pytest's nodeids read followed by Pydantic-core native-file
loading blocked, and did not run Units19–23. Preserve both records; the latter's
"not run" statement does not erase the earlier interrupted Unit19 attempt.
Neither source hashes nor AST checks count as business acceptance.

Recover last-recorded source/diffs first, prioritize Unit18 with existing local
Python wrapper/cache and no environment changes. Later units follow only if this
prerequisite finishes. Preserve all prior work and stop on any unresolved execution
blocker rather than retrying unchanged commands. Do not resurrect heavy testing.

- [ ] Review restored Units18–23 source and new bounded execution evidence.
  Timestamp: 2026-11-29

### Source and prerequisite recovery

All six test files and six production routers match the final historical SHA256
manifest from the November27 review session record1034. Ten supporting production
files also match: analysis/critical-thinking annotation imports, prompt policy
identity, QACoordinator, three context files, two question files and SessionManager.
That is22 exact source matches, not22 accepted tests. Routes assembled from original
main source plus recorded extraction changes were hash-checked before writing.
No tests were rebuilt from a summary; no assertion or fixture was changed.

Main is deliberately reassembled onto the current checkout, preserving existing
startup/environment changes and Units1–17 registration. Scoped AST checks compare
42 moved functions:41 retain original bodies after dependency substitution; delete
also restores its recorded backup-token guard. Remaining main functions are unchanged
except the namespace delegate and the existing prepare route's explicit coordinator
argument. Default QA construction still uses the same AppDIConfig/container and
original arguments; runtime_factory is the recovered optional keyword-only boundary.
No main application or default heavy container was launched.

Two additional missing prerequisites were recovered from actual source records:
- QA's562-byte distinction between absent raw source and unprepared accepted snapshot,
  from author record13297. The resulting complete file matches its historical hash.
- DocumentDeleteContextResponse, expected_backup_token and delete-only validation,
  from the November20 review record310 and November28 author record13253. Only these
  original schema additions were merged. The repository backup subsystem is not
  restored or accepted by this batch; an unavailable backup-token port fails closed.

Recovery sources: surviving November22 implementation session, November27 review
session (full test reads, diff and final manifest), and the narrow November20 schema
diff. Commands in old records were parsed as data, not replayed. Original code remains
distinguishable from the merged main/schema files in batch.diff and source proofs.

### Unit18 startup evidence

The retained `/tmp/deep-reader-unit18-startup-20261128/report.txt` records a four-second
stack in `_pytest.cacheprovider.NFPlugin → Cache.get → json.load → fp.read`, with
`.pytest_cache/v/cache/nodeids` (26,711bytes) open. Its next, explicitly changed
command observed Pydantic-core's4,219,840-byte native library open. Both files had
`hidden,compressed,dataless` flags. The second observation lacks a Python stack;
neither proves the final filesystem/network cause or a model/download operation.

The current local wrapper completed unchanged Unit18 in0.95s. No cacheprovider
override, package installation, cache deletion, environment repair or extra startup
probe was used. The old blocker did not reproduce here; this is current execution
evidence, not a controlled cold/warm comparison or proof that all historical I/O
latency has been solved.

### Current execution results

Each command ran once, separately, through `/usr/bin/time -p scripts/python_local.sh
-m pytest -q -x --durations=10 <file>` from the repository root. Exact commands and
native output are in the sibling evidence directory. Separate invocations preserve
the original groups' import bans; no module unloading or weakened checks.

| Unit / test file | Native result | Exit | Pytest | Whole command |
| --- | --- | --- | --- | --- |
|18 / test_insight_api.py |13 passed |0 |0.58s |0.95s |
|19 / test_thinking_api.py |8 passed |0 |0.56s |0.90s |
|20 / test_qa_api.py |9 passed |0 |0.59s |0.94s |
|21 / test_reading_content_api.py |1 passed,1 failed,1 teardown error;8 unexecuted |1 |0.81s |1.18s |
|22 / test_document_library_api.py |14 passed |0 |0.53s |0.93s |
|23 / test_document_lifecycle_preflight_api.py |1 failed;14 unexecuted |1 |0.46s |0.80s |

Every invocation has one existing Starlette TestClient/HTTPX deprecation warning.
No skip/xfail, timeout, dependency update or automatic rerun. The six original files
contain69 planned nodes;45 passed and2 failed before `-x` stopped the affected files;
22 were not executed. Unit21's teardown error is additional to its failed node.
This is not a complete69-case acceptance or an all-guard regression run.

Unit21 fails at `test_layout_and_ordered_content_share_identity[default]`: the
original fixture supplies an Unused task-unit resolver, while the real coordinator
reads its `split_mode` configuration. The fixture raises pytest Failed before source
loading; TestClient shutdown then reports "This portal is not running". Do not infer
a product layout defect or successful cleanup from that run. Source checks confirm
the recovered test is the original unexecuted implementation. Preserve the failure;
a separately reviewed fixture correction must retain real layout/resolver logic.

Unit23 fails in `test_contexts_are_read_only_and_source_bound[pdf]` before any HTTP
request: its original fixture passes `chapters=[]`, which formal StructuredDocument
rejects. It has no passing API evidence. Do not weaken hierarchy validation or count
source restoration as acceptance. The original fixture and failure are retained.

### Scope, documentation and remaining work

Changed26 files: six tests, six routers, main, api_schemas, seven QA-related files,
three section_tasks import/policy files, this record and tests README. Existing test
files and environment/startup changes are preserved; no progress/global instructions,
pytest defaults, dependency locks, env, Docker or startup scripts changed. No stage,
commit, push or container operations. HEAD remains5610e05882c1b9ea0db8d2878215b7f1d96aa81b.

Read: reused root AGENTS/backend standards and earlier recovery contracts; scripts
historical scopes; app/section_tasks interaction contracts; QA capacity/session rules
in app/context/question/session; reading-content mutation protection; main catalog,
upload and lifecycle contracts/checklist; api_schemas lifecycle contract. Documentation
edits only record provenance, necessary differences, actual results and pending review.
All review items stay unchecked; other modules' historical status is not promoted.

Evidence: `../Deep_Reader-recovery-evidence-20261129/units18-23/` contains originals,
source/diff excerpts, historical-source-manifest.json, original-source-proof.json,
static-proof.json, unit18–23-pytest.log and result JSONs, tested-source.json, batch.diff,
preservation-final.json and report.txt. Unit21/23 remain unaccepted. Real persistence,
backup-token storage, CAS/claim policies, successful physical upload/rename/delete,
concurrency, actual model/provider execution, full startup and deployment are unverified.
Stop for external review; no further unit or fixture redesign in this batch.

## Unit21/23 fixture correction (2026-11-29; locally verified, review pending)

Apply the separately investigated fixture corrections, without changing production
logic or existing business assertions: Unit21 supplies read-only split-mode
configuration and the formal pure EnhancedParseTriggerEvaluator; Unit23 provides
a small valid chapter/section/task-unit hierarchy. Keep all unauthorized operations
fail-fast. Retain the original failure evidence and add the three diagnostic
rejection controls for stale layout source/options and empty hierarchy.
Select only these two files through scripts/python_local.sh; original25 cases plus
three rejection controls. No environment changes or full-suite requirement.

- [ ] Externally review the applied fixture-only correction and actual validation.
  Timestamp: 2026-11-29

One actual invocation from the repository root:

```bash
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py
```

Result:28 passed, exit0, zero skip/xfail; pytest0.79s, whole command1.16s.
This comprises Unit21's original10 +2 stale-layout rejection controls and Unit23's
original15 +1 empty-hierarchy rejection control. One existing TestClient/HTTPX
deprecation warning remains; no package changes. Both clients close without error.
AST comparison confirms all25 original test functions/assertions are unchanged.
Only fixture inputs/dependencies and the3 rejection controls were changed; no
product code, source validation, revision/token checks or data protection was relaxed.

The previous failures and investigation remain historical evidence. The original
six-unit recovery remains a set of separate runs, not a new all-guard/full run.
Units18–23 now each have passing scoped execution evidence, with this fixture
correction still awaiting external review. Physical storage, concurrency, successful
upload/rename/delete, models, full application startup and deployment remain unverified.

Modified files:the two test files, this recovery record and tests README. Evidence:
`../Deep_Reader-recovery-evidence-20261129/fixture-fix-21-23/` includes native pytest.log,
result.json, original-assertion proof, minimal diffs and preservation hashes. Existing
work remains intact; no stage, commit, push or container operation.
