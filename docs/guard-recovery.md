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

## Historical RECOVERY-01/02 scope (2026-11-29; superseded by lightweight closeout below)

Base: b4618cf18deee3d50eea1af55abc30aeb6562ac7. Preserve environment/startup
work and all prior red/green evidence. The requested note CRUD + missing-summary
read reproduction stopped with 1 passed / 1 teardown error (exit1, pytest0.60s,
wall0.95s): collection loaded the summary services before the note fixture.

RECOVERY-02: keep existing prohibited-dependency tuples and immediate-failure
external ports, but measure module additions during each case instead of all
process history. This does not certify collection-time isolation or detect reuse
of an already-imported module; explicit forbidden dependency calls remain guarded.
Check all restored guards, exercise mixed collection, and add negative controls.

RECOVERY-01: recover the original PostgreSQL identity reader and its v2 pristine-
workspace correction from surviving November20 source/diff records. Preserve
cluster/catalog identity, namespace, row snapshot, physical source/stat/content
binding and delete-time recheck. No file-backend token implementation has yet
been recovered: do not invent a name-only token or claim that backend complete.
Expose the port in the repository contract with fail-closed unsupported behavior;
use contract-constrained doubles and fixed external read replies for lightweight
controls. Real PostgreSQL/file storage and deletion remain untested.

- [ ] RECOVERY-01: complete backup-identity recovery and review; file implementation
  provenance remains unresolved, no new backup system authorized.
  Timestamp: 2026-11-29
- [ ] RECOVERY-02: review case-scoped import observations and retained forbidden-call
  controls after mixed-guard execution.
  Timestamp: 2026-11-29

### RECOVERY-01/02 execution and recovery result

Current selection: **70 passed**, exit0, zero skips/xfails, one existing
Starlette TestClient/httpx deprecation warning; pytest1.74s, wall2.18s.
This includes Unit23's16, notes11, summary12, 20 individual cases from the other
modified guards, nine backup identity/contract controls and two prohibited-call
negative controls. Repeated cases from the red reproduction are not new coverage.
The two originally conflicting cases both completed in this mixed invocation.

RECOVERY-02 is locally corrected, pending external review. All23 original
prohibited-module tuples are unchanged. Existing test function ASTs/response and
call assertions are unchanged (the options case only gains an import baseline).
Module deltas observe fixture/test execution after collection, not collection
itself; cached module reuse is outside that observation. Immediate external-port
sentinels and teardown call/state checks remain, including two deliberate calls
to the actual note guard's prohibited summary/preparation dependencies.

RECOVERY-01 is **partial, not closed**. Recovered source:
November20 session `rollout-2026-11-20T12-03-55-01a1c36e-8333-7653-89c4-58c622c54d4b_01a1f720-0d4e-7e50-adbb-add45699f535.jsonl`,
record310 (complete97-line module and PostgreSQL adapter patch), record486
(v2 correction). The reconstructed111-line blob matches historical Git blob
`9f2319410e484b0fd69fdcd41a44bf0fbac8f346` from the reviewed v2 diff.
Only driver loading is now lazy through `_connect`; its default psycopg
connection/row-factory arguments are unchanged, and all recovered calculation
functions pass AST comparison after that sole call-boundary normalization.
No acceptance/rebuild scripts or backup creation system were restored.

The repository contract now declares the port and defaults to explicit
NotImplementedError. PostgreSQL uses its recovered adapter with actual DSN and
namespace forwarded internally. The file adapter inherits the unsupported port:
there is no recovered implementation, so delete-context fails closed (503), and
a supplied expected token cannot authorize deletion (409). No fixed/name-only
token is substituted. This is not successful file-backend acceptance. The existing
optional-token route behavior has not been expanded into a new deletion policy.

Available matching source records were inspected in eight surviving sessions
under November20/22/27. They provide PostgreSQL code and test doubles, but no
complete file token implementation. Remaining plan: recover a verifiable matching
file implementation, or separately authorize a scoped design binding physical
roots/namespace, source generation and all protected storage owners before any
file support is added. Neither a synthetic token nor PostgreSQL behavior can
stand in for that missing design/implementation.

The identity controls execute formal capture, name resolution, catalog/source
hashing and delete-time comparison over fixed read replies/BytesIO. They check
namespace/cluster/epoch/content mismatches, exact read queries, sanitized read
failure, stream closure, unchanged state and zero deletion. The PostgreSQL adapter
is checked statically without loading a driver or storage implementation.
SQL validity/permissions, real file/DB snapshots, atomicity, concurrency, backup
completeness and physical deletion remain unverified.

Evidence: `/tmp/deep-reader-recovery-final-20261129/` contains before.log, after.log,
exact commands/selection, source provenance, AST proof and preservation hashes.
No commit, stage, push, container operation, environment repair or progress edit.

Exact successful command:

```sh
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_note_api.py /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_summary_api.py /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_backup_identity_api.py /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_guard_dependency_boundaries.py /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_book_preferences_apply_api.py::test_enable_learning_and_read_back /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py::test_default_normal_read_is_repeatable_without_writes /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_document_library_api.py::test_empty_catalog /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_insight_api.py::test_missing_read_is_pure /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_command_read_api.py::test_missing_receipt_is_not_found /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_generate_existing_operation_api.py::test_claimed_translation_returns_original_operation /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_generate_replay_api.py::test_translation_claimed_replay_twice_without_execution /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_generate_reuse_api.py::test_translation_saved_result_reuse /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_generate_validation_api.py::test_valid_source_direct_dto_context_and_verification /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_operation_read_api.py::test_missing_operation_has_complete_empty_response /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_partial_read_api.py::test_translation_batches_first_second_and_end /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_read_api.py::test_normal_two_blocks_preserve_order_and_repeatability /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_saved_read_api.py::test_both_components_missing_without_generation /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_learning_terminal_api.py::test_whitespace_generate_has_no_sentences_or_execution /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_qa_api.py::test_invalid_request_has_no_external_calls /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_quiz_api.py::test_missing_read_is_pure /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py::test_default_and_selected_read_are_pure /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_reading_options_api.py::test_options_readonly_without_runtime_or_backends /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_thinking_api.py::test_missing_is_readonly /Users/wangzeli/projects/Deep_Reader/Deep_Reflective_Reader/scripts/tests/test_workspace_preferences_api.py::test_workspace_json_save_and_readback
```

## Current lightweight closeout scope (2026-11-29)

The user explicitly removes RECOVERY-01 product backend restoration from lightweight
guard acceptance. It is **out of lightweight test scope; product gap tracked
separately**, not a claim that file/SQL support has been fixed. Stop backend-source
search/design and database wiring validation. Previously restored production code
and owner documents remain unchanged as separate uncommitted product recovery work.

Remove only this batch's new test_backup_identity_api.py (SQL/capture/stat/hash/
adapter checks). Unit23 retains formal router/schema/rename preflight behavior
over contract-constrained memory ports, with fixed tokens validated by the formal
response DTO. Retain the original business cases and RECOVERY-02 observation/call
sentinels. Add only fixture-schema and API-request/port-boundary controls. No SQL
engine, database connection or physical identity computation is required.

The supervisor's50/50 mixed run (pytest1.13s) is reported external evidence for
the previous scope, not this revision's result. Preserve the original two-case
red reproduction and70/70 author selection above as historical evidence.

- [ ] Review the narrowed schema/API closeout; product backup-identity gaps are
  tracked separately and do not block this lightweight test delivery.
  Timestamp: 2026-11-29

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

## Unit24 scope — preparation API / readiness (2026-11-29)

Original plan contains25 units, not25 files or25 pytest nodes. Units1–23 retain
the scoped recovery evidence above; current lightweight closeout is supervisor-
reviewed. Unit24 is now in progress; Unit25 (manual structure/reparse/source review)
is planned only and must wait for explicit Unit24 approval. RECOVERY-01 backend
implementation remains separately tracked, outside lightweight acceptance.

Extract only prepare/prepare-task-layout and their PDF/status helpers into one
production APIRouter. Share original activity tracking with the reparse route;
preserve all existing branches, schemas, errors and default pipeline/coordinator.
Make document_preparation package exports lazy so importing the formal assets DTO
does not load the pipeline/FAISS. No preparation/worker strategy changes.

Finite checks: base/free_qa readiness and option forwarding; invalid name/PDF mode/
JSON type before external calls; layout-only restrictions; ready cached hierarchy
through formal coordinator/projection; missing/not-ready/PDF/general error mapping;
real memory PreparationOperations busy and final states. Pipeline responses are
formal PreparedDocumentAssets, not evidence that parsing/model/index work ran.
Only memory/external-port responses, no real storage, OCR, models or main startup.

- [ ] Unit24: preparation/readiness lightweight API guard, pending current execution
  and external review; Unit25 not started.
  Timestamp: 2026-11-29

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


## Unit25 scope before implementation — 2026-11-29

Unit24 received scoped external approval: independent run 26 passed in0.77s
(24 Unit24 +2 adjacent nodes), no skip/xfail. No commit/deployment approval.
Unit25 now covers real manual-plan projection, reparse transport/result mapping
over explicitly preset coordinator outputs, real memory operation receipts/activity,
and real ReadingContentService preview with memory renderer bytes/errors.
Minimal production router extraction only; main defaults unchanged. No parser,
OCR, model, database, actual file-source validation or transaction acceptance.
Manual preview echoes the supplied hash, not a trusted source verification.
Renderer receives the stored review hash; mismatch errors are external-port
fixtures, not evidence of actual file hashing. Unit21 editing is not duplicated.
Selected cases: legal/invalid/overlapping manual plans; common/manual/enhanced
dispatch; confirmation/source conflict and failure mapping; activity/result reads;
preview bytes/missing/mismatch/storage errors with zero writes.

- [ ] Unit25 implementation/execution and scoped external review pending.
  Timestamp: 2026-11-29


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


## Edge-data batch A scope — 2026-11-29

Actual HEAD e8a4bbb05471a32a000c771203cd112794cbfbd7 includes reviewed recovery
and Units24/25; earlier b4618cf reference is historical. Existing environment and
startup changes remain untouched. This batch addresses only EDGE-01 empty/blank
QA and EDGE-02 safe rejected-Unicode note response. B/C remain pending approval.
External original evidence: /tmp/deep-reader-edge-data-review-20261129/; first
configured19-node run15pass/4fail, later QA2fail; not one combined21-node run.

Plan: add minimal real API counterexamples and direct QA service defense; reject
blank questions before preparation/retrieval/provider/session mutation without
trimming valid input. Note schema/code-point limit remains unchanged; ensure its
rejected lone-surrogate error is returned safely by the same production router
used by main/TestClient, never echoing invalid Unicode/private input. Normal
validation errors and valid Chinese/emoji/whitespace round trips stay covered.
Retain case-local import observations, finally cleanup and forbidden-call controls.
Only affected QA/note guards and their direct negative controls will execute.

- [ ] EDGE-A scoped implementation and external review pending.
  Timestamp: 2026-11-29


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
