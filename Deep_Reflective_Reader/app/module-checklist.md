# app Checklist

## RETRIEVAL-05 selected capacity (2026-11-19)

- [x] RETRIEVAL-05: Preserve selected context capacity through final QA admission.
  Acceptance: Actual global full-text/local/retrieval paths, cold/warm and explicit caps, true overflow rejects before answer/session, no retry or output change.
  Evidence: `/tmp/retrieval-unit5-d698ab5/report.txt`; external 4/4 red-to-green, dedicated 9/9, cumulative 202/202 zero skips, 8 immutable-book GLOBAL flows.
  Status: Locally verified; cumulative exact-SHA external review pending.
  Timestamp: 2026-11-19

## RETRIEVAL-03 integration (2026-11-19)

- [x] Validate assembled QA prompt before answer dispatch (app boundary).
  Acceptance: Exact local count when available, safe capacity refusal without answer/session effects, unchanged positive routes and no retries.
  Evidence: `/tmp/retrieval-unit3-51813cd/report.txt`; final prompt capacity refusal preserves session and zero answer dispatch; cumulative 188/188 zero skips.
  Status: Locally verified supporting integration; external review pending.
  Timestamp: 2026-11-19


## SESSION-01 (2026-11-18)

- [x] Submit the captured ordinary QA session snapshot without retrying stale results.
  Evidence: `scripts/test_session_lifecycle.py` (12/12); cumulative scoped regression
  70/70, no skips. External races: 7 baseline failed subassertions -> 5/5 methods;
  lifecycle controls 5/5 with documented snapshot-read fixture adaptation.
  `/tmp/session-01-3dab1fa/report.txt`; original capacity assertions retained.
  Status: Locally verified; exact-SHA external review required; no deployment/push.
  Timestamp: 2026-11-18

## EPUB rename journal support (2026-12-01)

Source-branch history from c6203b65; retained as historical evidence only.
The WINTER-INTEGRATION section supersedes its settings and acceptance claims.


- [x] EPUB-07: Allow `.epub` raw move entries in `app/document_rename.py` journal validation while preserving generation and inode fences.
  Acceptance: Pending/completed `.epub` rename journals validate cleanly; invalid extensions still raise `RenameRecoveryRequired`.
  Evidence: `app/document_rename.py`; `DocumentRename._validate_record` positive `.epub` and negative `.exe` cases pass in `scripts/test_epub_loader_and_gemini_vision.py`.
  Timestamp: 2026-12-01

## TASK-05 supporting contract (2026-11-15)

- [x] TASK-05: Validate legacy summary/quiz outputs without masking corruption or losing valid prior artifacts.
  Acceptance: Strict complete-result validation, compatible read-only caches, actual file/SQL HTTP and retained source guards.
  Evidence: New file/real SQL HTTP suite 22/22 (original 18-method red subset: 133 failed assertions, zero errors/skips); external five observational cases satisfy desired assertions after absence-safe diagnostic adaptation. Adjacent suites 114/114 after one fixture setup correction; TASK-04 20/20, prior focused 229 pass/one skip, app 529 pass/six skips, translation/storage 404/404. Two full immutable backups hash-verified; bounded first-2000-character section/chapter HTTP on both stores preserves valid outputs on rejected refresh. `/tmp/task05-fix-3f85191/report.txt`. Local verification only; exact-SHA external section_tasks review required.
  Timestamp: 2026-11-15

## Section tasks audit unit 3 (2026-11-15)

- [x] TASK-03 support: Delegate Summary content-block evidence to its resolver while retaining document publication policy.
  Acceptance: absent/null/valid distinct/stale evidence, no provider or persistence on rejection, positive complete workflows and preserved source/lifecycle/editor guards.
  Evidence: New file/real SQL HTTP 14/14; eight baseline assertions red/zero errors; external four failures -> 2/2 green. Final focused 229 pass/one skip; app 529 pass/six skips; two immutable full-source copies with bounded block evidence pass, hashes unchanged. `/tmp/task03-fix-3f85191/report.txt`. Local unit verification only; section_tasks external gate remains open.
  Timestamp: 2026-11-15

## APP-06 correction (2026-11-14)

- [x] APP-06: Unambiguous default/segmented source identity and mapping acceptance.
  Acceptance: file/real SQL single/batch HTTP exact source/hash, availability isolation, custom/heading/short paragraphs and retained lifecycle/CAS guards; original app regressions and explicit skips.
  Evidence: external mapping red four assertions / green eight subcases; new mapping 20/20 plus expanded custom rerun 2/2; archive matrix red 24 assertions/zero errors. Preserved targets 15/15, focused 77/77, interaction 96/96, mapping support 118/118, app 321/327 with six opt-in skips. Two immutable backups: bounded first-five-unit mapping and eight file/SQL default/segmented session checks. `/tmp/app06-fix-eaae891/report.txt`; locally verified, external app gate remains open.
  Timestamp: 2026-11-14

## App audit remediation (2026-11-13)

- [x] APP-05: Restore unchanged PostgreSQL content-block critical-thinking publication with optional client evidence.
  Acceptance: real file/SQL HTTP five-level generate/submit/read/timeout/retry; source and competing-result publication guards retained; original app and interaction suites remain green with explicit skip accounting.
  Evidence: external block HTTP red 1 pass/1 failure becomes 2/2; 15/15 new file/SQL target methods, 77/77 focused, 96/96 interaction, original external app 3/3 and app 321/327 with six private opt-in skips/zero failures or errors. Both admission and publication separate block evidence from document policy. `/tmp/app05-fix-b8f5b94/report.txt`; locally verified, new exact-SHA external review pending.
  Timestamp: 2026-11-14

- [x] APP-01: Bind explicit layout publication and duplicate-ID repair to the captured source under the storage mutation boundary.
  Acceptance: file/real SQL late/reparse/reimport/rename/Edit/Undo races, rollback, preserved artifacts and content endpoint readback; read-only layout fixtures.
  Evidence: 31 publication cases, 101 adjacent regressions, 12 layout-fixture cases and 36 content/page/profile/hierarchy cases pass, zero skips. Five baseline regression selections fail; original external APP-01 now rejects without modifying the new snapshot. Two complete immutable backup copies retain exact source/body and reject late same-text reparse. `/tmp/app-fix-5b3291a3/unit-1-report.txt`. Unit locally verified; complete app audit/review remains pending.
  Timestamp: 2026-11-13

- [x] APP-02: Resolve enhancement/cleanup sources and commit rechecks through qualified/exact and evidence-backed legacy identity rules.
  Acceptance: actual SQL HTTP preflight/cleanup/execute/commit for PDF/TXT/Chinese/uppercase/coexistence, missing/replaced/symlink sources; file accepted-source resolution and unsupported-runtime gate; no generation/save on rejected preflight or save on commit conflict. Preserve existing file snapshot/lease availability contract.
  Evidence: 14/14 source-resolution methods and original external APP-02 assertion pass. Baseline selected five methods fail with eleven subtest assertions; separate cleanup late-retarget red/green proves rejection before commit. Adjacent suites: 342 pass/eight private-source opt-in skips/zero failures or errors. Two complete immutable backup copies pass file/SQL read-only source acceptance. `/tmp/app-fix-5b3291a3/unit-2-report.txt`; locally verified, full app audit/external review pending.
  Timestamp: 2026-11-14

- [x] APP-03: Persist accepted answers before remote evaluation and conditionally publish evaluation for the same session/answer/source.
  Acceptance: file/real SQL/HTTP transport/malformed output/reload/retry/concurrent/source-change cases, safe failure responses and unknown-save reconciliation.
  Evidence: 32/32 file/real SQL session methods pass, including actual HTTP conflicts/faults, provider-time durable answer/unlocked mutation, SQL rollback/file atomic failure, exact acknowledgement readback and legacy read-only rejection. Original external timeout reproduction passes on both backends; two complete immutable books pass four backend combinations. `/tmp/app-fix-5b3291a3/final-report.txt`; locally verified, external app review pending.
  Timestamp: 2026-11-14

- [x] APP-04: Correct all twelve outdated fixture failures without relaxing current read/source/hierarchy/alias contracts.
  Acceptance: isolated seven-suite reruns and related regression groups; exact failures/skips recorded.
  Evidence: seven originally failing suites pass in isolated processes; all eighteen original app suites execute 327 cases, 321 pass/six private-source opt-in skips/zero failures or errors. Actual persisted file hierarchy replaces object repositories; reads forbid preparation, layout artifacts use current guarded writes, migration checks guard filesystem mutation and snapshots. Separate answer-submitted persistence assertions replace obsolete one-save counts. Valid semantic output/current server prompt and supported-type fixtures retain original intent. Twelve adjacent interaction suites pass 96/96; legacy fixtures simulate old bytes rather than bypass new-write guards. `/tmp/app-fix-5b3291a3/final-report.txt`.
  Timestamp: 2026-11-14


## STRUCT-04 supporting integration (2026-11-13)

- [x] STRUCT-04: Capture generation source before providers, consume effective reading text, reject stale persistence and validate section/chapter/unit caches. Four actual coordinator entrypoints pass across file/real SQL; original summary/quiz cache assertions retained.
  Evidence: `/tmp/struct-fix-2c897af/`; locally verified for document_structure audit dependencies only; external review pending.
  Timestamp: 2026-11-13

## STRUCT-03 conditional manual commit support (2026-11-13)

- [x] Use the conditional manual repository port with preparation-owned source proof. Preserve validation responses; return 409 for stale commit evidence and 500 for persistence failure without success. Eight coordinator source-evidence tests, ten validate/route cases and the 16-method real storage suite pass.
  Evidence: `/tmp/struct-fix-2c897af/`; unit locally verified, whole document_structure audit/external review pending.
  Timestamp: 2026-11-13

- [x] MAIN-06 pending recovery: reject same-byte reimports using durable file generations and move-stage identity.
  Evidence: `scripts/test_main_rename_audit.py`: 120 file/real PostgreSQL rename cases including 10 TCP cases; before/after-move same-byte reimport and simulated inode/stat reuse leave replacement/journal unchanged. All existing normal recovery stages plus new stage-write/ack cases pass. Related regression: 393 tests, no skips; nine route/schema scripts and compile/diff checks pass. Red/green evidence: `/tmp/audit-main-b6d5df24/`; external review pending.
  Timestamp: 2026-11-11

- [x] MAIN-01/05/06 follow-up: verify incarnation fences and explicit rename command identity.
  Evidence: `scripts/test_main_rename_audit.py` (90 file/real PostgreSQL HTTP cases, including six TCP cases) and the related 361-test regression run pass without skips; two final incarnation/byte-preservation checks also pass. Nine route/schema scripts pass after updating rename request fixtures. UI type/build, 21 controller groups, lifecycle service retry checks and 1280px/390px rename flows pass. Local evidence: `/tmp/audit-main-ac544288/`. External review pending; no deployment/push.
  Timestamp: 2026-11-11


- [x] MAIN-01–03: coordinate active repository rename and recoverable raw/derived moves.
  Evidence: `scripts/test_main_rename_audit.py` final 64 file/real PostgreSQL HTTP cases pass, including actual TCP routes, preflight conflicts, per-stage failures, recovery/retry, references/tombstones and late writers. Relevant regression run: 333 tests pass, no skips; upload streaming and logging included. Nine existing route/schema scripts pass; UI type/build and 21 controller groups pass. Private before/after logs: `/tmp/audit-main-0497d65/`. No deployment/push; external review pending.
  Timestamp: 2026-11-11

## Shared sentence translation (2026-11-09)

- [x] Share durable translation generation and reuse across ordinary and learning entrypoints.
  Owner: app. Status: Implemented and verified.
  Acceptance: Follow the shared sentence translation contract in section_tasks; preserve reads, compatibility and explicit generation boundaries.
  Evidence: 470 backend tests pass, including 35 shared file/PostgreSQL cases; actual API/React mode roundtrips at 1280/390, two backed-up real-source offline cases and type/build checks pass. No duplicate aggregate is persisted.
  Follow-up (2026-11-10): Local user flow returned 200 for learning/read and translate/read with no generation request/batch event. Reference-block API/SQL comparison retained the same operation and revision 1; docs distinguish exact-key generation from target-grouped reads and mark prior artifact orchestration historical. Evidence and log attribution limits: [manual acceptance](../section_tasks/module-detailed-design.md#manual-reuse-acceptance-2026-11-10).
  Timestamp: 2026-11-10


## Vocabulary filtering and completion observation (2026-11-09)

Owned checklist moved to [learning](../learning/module-checklist.md#vocabulary-filtering-and-completion-observation-2026-11-09).

## Language Learning Reading Mode Queue (2026-10-28)

### LLRN-13

The single owned checkbox and original evidence moved to
[learning](../learning/module-checklist.md#llrn-13). App retains ordinary translation
integration; this historical anchor does not count as another completed task.

## Persisted Block Translation (2026-10-26)

Implemented and verified: 1/1 owned task. [Shared queue](../section_tasks/module-checklist.md#persisted-block-translation-queue-2026-10-26).

- [x] TRUI-04: Persist and read language-keyed translations through guarded orchestration.
  Priority: P1. Depends on: TRUI-01/03. Acceptance: Reuse TranslationService, existing profile and current block resolution; domain-owned records through atomic repository mutation, no LLM under lock. One current result per target code; merge other languages, same-language CAS and same-command replay. Commit-time source/epoch checks, completed/partial-only saves, read-only retrieval and preserved old records on failure. No hidden prepare/profile construction.
  Evidence required: Real record reload/restart, parallel same/different language writes, idempotent replay/unknown outcomes, source edit/delete/reparse races, legacy-save protection, rollback, profile/registry failures and no-call reads on both storage adapters. Domain/db support belongs to this task, not duplicate checked items.
  Evidence: TranslationAction uses domain translation_records and existing atomic repository ports after model completion. File/SQL concurrency, same-command different-model-output replay, stale source/edit-Undo/reparse, rename and legacy-save tests pass. Real provider/API/SQL/browser saves and reloads two languages for both immutable book excerpts; profile/backups unchanged.
  Reuse correction: Valid block/To results are returned unchanged after source default/pair validation and before model/write, regardless of new mutation ID or a different valid From. Only absent To generates. 80 focused file/SQL/service/API tests pass; real-book acceptance 20261026T113558Z-5d5c71b0 verifies direct API reuse and unchanged records.
  Distinct-language correction: Explicit/profile-default equal pairs reject before saved lookup/replay with no model or writes; omitted-source profile errors cannot bypass validation through cache. Explicit distinct source still permits reuse without profile lookup. 65 service/action/persistence tests pass, including preserved records after rejection.
  Timestamp: 2026-10-26

## Translation Action (2026-10-26)

- [x] TRANS-API-01: Resolve current reading targets and optional source language for translation.
  Acceptance: Resolve block ownership using doc_name and content_block_id only, reuse effective hierarchy content and existing profile language; explicit override wins. No preparation/profile writes, persistence or parent-summary generation. Reject stale versions/content before returning results. Delegate prompt/capacity/output rules to TranslationService.
  Evidence: app/translation_action.py composes the existing hierarchy/overlay resolver, profile store and TranslationService. Real DocumentProfile.document_language is reused; read-only path configuration suppresses mkdir/migration. 20 new action/API tests cover defaults/overrides, opaque/duplicate/missing/deleted blocks, effective edits, reparse/version/epoch conflicts, no source-text inputs, zero writes and sanitized failures. Included in 92 passing regressions; live backed-up TXT/PDF block API checks pass (main TRANS-API-02 evidence). No production deployment or frontend implementation.
  Timestamp: 2026-10-26

## Offline Preflight Follow-up (2026-10-24)

Owned WAIT tasks 1/1 (100%). [Shared order](../llm/module-checklist.md#offline-preflight-follow-up-2026-10-24).

- [x] WAIT-04: Instrument preflight stages and safe terminal outcomes.
  Priority: P1. Depends on: WAIT-02. Owner: app; reuse llm initialization/count logs.
  Acceptance: Request-correlated lease/input/capacity/consent/overall start-end/failure timing and safe availability/reason on every exit. Reuse existing helpers without additional source reads, leaked source/prompt/keys/consent, duplicate token counting, new API fields or document mutations. Keep preflight zero model/OCR/profile calls and preserve shared leases/short transactions.
  Evidence required: Success, capacity refusal, unavailable asset fallback, missing source, busy lease and exception tests prove stage attribution, request isolation, privacy and unchanged behavior. Real incident-book timeline is accepted in WAIT-05, not counted twice.
  Evidence: standalone_cleanup delegates its unchanged preflight operation to timed lease/reconciliation/input/capacity/consent stages and one overall terminal span. Scoped cleanup_preflight_logging reuses log_stage and request context, allowlists diagnostic reasons and absorbs sink failures for new records. No duplicate source reads/counts, domain writes, prompt construction, HTTP/schema changes or global logging changes.
  Validation: 14 new cases are included in 208 passing scoped tests with verified real assets, immutable OCR/TXT/PDF backups and disposable PostgreSQL. Deterministic timing separates lease acquisition from held work; actual FastAPI request IDs, concurrent isolation, all refusal/error paths, cancellation, missing-asset conservative fallback, sink failure, private-data exclusion, unchanged DTOs and one read/count pass. Test DB dropped; no paid LLM, production data changes or deployment. One unrelated legacy prepare-cache assertion fails identically in pre-change image 62776af533ea; documented separately, not counted as passing or relaxed. WAIT-05 remains the final incident-book/browser gate.
  Timestamp: 2026-10-24

## Independent Smart Cleanup Backlog (2026-10-23)

Owned tasks 1/1. [Shared order](../document_structure/module-checklist.md#independent-smart-cleanup-backlog-2026-10-23).

- [x] SCLEAN-05: Implement independent cleanup use-case orchestration and reconciliation.
  Priority: P0. Depends on: SCLEAN-02/03/04. Owner: app.
  Acceptance: Narrow service coordinates preflight/consent, snapshot, planner, commit and explicit reading continuation; delegate all matching/storage details. Fresh standalone consent permits generated invalidation only on actual change, never all-interaction discard. Same operation replays/reconciles; explicitly new attempts regenerate cleanup only. Separate provider failure, semantic skip, commit conflict/unknown and layout failure. Durable committed receipts, safe process-local precommit recovery and concurrent-operation guards; no long DB transactions or implicit OCR/profile/structure generation.
  Evidence required: Service/fault tests with exact call counts for duplicate submit, stale consent/source/edit, restart/lost response, read failure versus missing receipt, no-op, provider retry/capacity refusal, partial outcome, supersession and layout-only resume. Privacy-safe stage logs required.
  Evidence: standalone_cleanup.py injects accepted-input/repository/provider/shared document lease and readiness ports, delegating prompt/budget/validation/application to existing structure helpers. Separate short-lived consent binds input/policy/capacity; durable lineage-bound receipts reconcile committed work, unknown reads fail closed, same-operation replay never regenerates, and explicit layout resume makes zero model/cleanup-commit calls. No HTTP or production composition is introduced; SCLEAN-06/07 remain pending.
  Validation: 32 file and 32 isolated SQL service cases; combined 248 local plus 146 SQL/API/enhancement regressions pass. Three immutable backup books pass accepted-adapter/shared-engine/file/SQL paths with deterministic provider responses and unchanged backup hashes. Covers concurrency, stale source/edit/model, no-op/partial, transient retries, commit rollback/lost acknowledgement, restart/read failures, Undo and layout recovery. git diff --check passes. No live LLM, production-data changes or deployment; actual runtime/browser acceptance remains SCLEAN-07/10.
  Timestamp: 2026-10-24

## Optional OCR Cleanup Operation Backlog (2026-10-22)

Shared track: [structure checklist](../document_structure/module-checklist.md#optional-ocr-cleanup-plan-backlog-2026-10-22).
Historical delivery; this module owns one completed CLEAN task. Current shared
foundation status is in the linked canonical checklist; SCLEAN above is new work.

- [x] CLEAN-06: Expose and orchestrate independently recoverable cleanup after successful splitting.
  Depends on: CLEAN-05.
  Acceptance: Update preflight/consent, strict additive execution/result DTOs and stage orchestration; keep structure change_kind separate from cleanup outcome/revision. Bind cleanup policy and reading revision, reconcile durable minimal stage receipts after refresh/response loss, preserve at-most-once mutations and allow stage-specific transient retries without cost gates. Optional capacity/provider/validation/application failure retains the uncleaned split candidate; one final hierarchy/overlay commit precedes layout. Final storage failure rolls back the entire write, never reports success. No intermediate save-reload-clean-save cycle; commit conflicts reject the stale operation. No-op structure can still clean; no manual Prepare and no transactions held during LLM calls.
  Review resolution: Expose authoritative remaining review state after commit/Undo, including automatic removal of proven fully resolved regions; cleanup success alone cannot clear review guards.
  Evidence: enhancement_cleanup.py, consent v3, strict additive DTO/routes, atomic PostgreSQL operation receipts and automatic explicit layout. test_enhancement_cleanup_api.CleanupApiTests adds 27 actual disposable-SQL route cases for legacy/strict contracts, stale policy/revision, capacity zero-call, transient retry, preserved manual edits/notes, partial/resolved reviews and Undo, lost acknowledgement/restart/replay, layout-only retry, concurrent model-time edits, privacy and real final-write rollback. Combined regression: 360 cases, 359 pass, one existing private-source opt-in skip; git diff --check passes. No production mutations, paid LLM or deployment. Committed receipts survive restart; precommit work remains process-local and unknown is never permission to regenerate. UI CLEAN-07/08 and acceptance CLEAN-09/10 stay unchecked.
  Timestamp: 2026-10-23


## Format-Neutral Extraction Backlog (2026-10-21)

Implemented; evidence and scope are recorded per item. Ordered design: [shared plan](../document_preparation/module-detailed-design.md#format-neutral-extraction-plan-2026-10-21).

- [x] EXTRACT-08: Connect TXT/PDF preflight and execution to generic accepted sources.
  Depends on: EXTRACT-06, EXTRACT-07.
  Acceptance: Common full-prompt capacity gate, source versus capacity reasons, normalized consent, correlated logs and automatic layout flow; zero model calls for failed preflight and zero extraction/profile regeneration.
  Evidence: Live Madame Bovary preflight ready=true, execution_available=true, capacity=fits; generic accepted snapshots reach existing API/consent/capacity flows.
  Timestamp: 2026-10-21

## Enhancement Outcome Follow-up

- [x] ENH-REV-03: Expose three-way enhancement results and conditional consent.
  Depends on: document_structure ENH-REV-01 and db ENH-REV-02.
  Acceptance: Coordinate validated comparison/commit; additive typed change_kind/committed/version/cleanup/layout-required semantics distinguish no-op, label commit and structural commit. Preflight warns conditionally before generation and binds baseline labels as well as hierarchy/source/policy. API schemas/routes must be implemented before UI adoption. Permit retry of transient generation failures without cost gates; reconcile unknown outcomes and prevent duplicate commit/cleanup. No hidden task-layout writes.
  Evidence: `enhancement_operations.py`, preflight/coordinator, reparse result/DTO/routes and safe provider failure classification; `test_enhancement_outcome_api.py` and `test_enhancement_operations.py` cover three outcomes, legacy defaults, stale label consent, same-version response-loss reconciliation/replay, in-flight exclusion, transient retry, invalid plans and unknown state after restart/record expiry. Existing API/DB tests retain capacity-zero-call and explicit layout-only recovery coverage.
  Validation: Seven-suite acceptance runs 124 tests: 123 passed, one private-source opt-in skipped. No paid LLM or production mutation. Process-local result registry: 1024 records, one-hour inactive retention, unknown on another worker/restart; no durable job guarantee. UI integration remains ENH-REV-05.
  Timestamp: 2026-10-21

## Full-Source Enhancement Follow-up

- [x] FULL-03: Expose capacity-aware preflight and consent-bound execution checks.
  Depends on: FULL-01 and FULL-02.
  Acceptance: Shared full-source budgeting exposes safe nullable capacity/count details; no token or execution when capacity fails. Bind model/prompt/output/budget identity to consent and revalidate before dispatch. Preserve existing source readiness, atomic cleanup and concurrency guards; no OCR, LLM or writes in preflight.
  Evidence: `enhancement_preflight.py`, coordinator/pipeline capacity handoff, shared builder observation, request-scoped dispatch identity, typed API capacity response and `test_enhancement_capacity_preflight.py`. No token unless storage/source/capacity checks pass; consent v2 and under-lease rechecks preserve existing atomic commit guards.
  Validation: 139 tests discovered, 138 passed, one explicit private-source opt-in skip; includes 11 new cases and isolated PostgreSQL/API regression. git diff --check passed. No paid LLM, production mutation or frontend implementation.
  Timestamp: 2026-10-20

## Content Read Performance (2026-10-21)

- [x] CONTENT-01: Read content from one persisted snapshot; remove prepare and per-block storage/profile I/O.
  Acceptance: See app detailed design Content Read Recovery; evidence required before completion.
  Evidence: Coordinator direct repository reads, snapshot artifact adapter, request-level profile reuse and version-aware status projection; content endpoint regressions and ten new recovery cases pass. Real largest-section API acceptance passes.
  Timestamp: 2026-10-21

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `app` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/app/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/app/`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Expose task-unit content lookup through coordinator boundary
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: 新增 `get_task_unit_content(doc_name, task_unit_id)`，只讀 hierarchy sections/task_units，不走 title/root sections/structure_nodes fallback。

- [x] Pass through rich content blocks in task-unit content coordinator response
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: coordinator 透過 `selected_task_unit.to_content_blocks()` 傳遞 additive `content_blocks`，未改動 hierarchy-only lookup / fail-fast semantics。

- [x] Pass segmented content option through task-unit content coordinator
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: `get_task_unit_content(..., segmented: bool = False)` 新增顯式 passthrough；`segmented=true` 使用 shared segmentation helper，`segmented=false/省略` 保持舊行為；未新增 fallback/hidden mutation/profile write-back。

- [x] Suppress duplicated leading hierarchy title in segmented render blocks
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; live API validation for `/documents/Madame%20Bovary/task-units/2703/content?segmented=true`
  Notes: coordinator 在 `segmented=true` content projection 中移除首個 block 內與 section/chapter title 相同的 leading line，保留原 `TaskUnit.content` 與 quote-span 回溯語義；不改 task-layout、不寫 persistence、不改 parser hierarchy。

- [x] Project structured parse provenance through task-layout coordinator response
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; live API validation for `/documents/task-layout` and `/api/documents/task-layout`
  Notes: `get_document_task_layout` exposes advisory `parse_provenance` from the accepted `StructuredDocument`; this is read-only projection and does not control parser behavior or mutate hierarchy/profile state.

- [x] Define manual structure commit coordinator boundary before persistence orchestration
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_validate_route.py`
  Notes: Adds app-layer manual structure DTO/result contracts and `commit_manual_structure_reparse(...)` as the explicit mutation entry point separate from task-layout.

- [x] Gate manual structure commit path with document_structure projection validation
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_projection.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_validate_route.py`
  Notes: `commit_manual_structure_reparse(...)` delegates schema-valid manual plans to the deterministic document_structure projector before persistence. Invalid projections return stable 422 without hierarchy persistence, task-layout mutation, profile diagnostics write-back, or artifact writes.

- [x] Gate manual structure commit path with raw source evidence loading
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`
  Notes: After projection validation, `commit_manual_structure_reparse(...)` loads canonical source evidence through the preparation handoff. Missing source returns 404 and stale `source_hash` returns 409 before persistence.

- [x] Build manual structure draft hierarchy after source evidence gates
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_document_builder.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`
  Notes: After projection validation, raw source loading, and optional `source_hash` match, `commit_manual_structure_reparse(...)` builds an in-memory hierarchy-only `StructuredDocument` draft through `document_structure/`. Draft validation failures return 422 before persistence; valid drafts continue to the explicit repository save step without task-layout mutation, profile diagnostics write-back, or artifact writes.

- [x] Implements QA orchestration via `QACoordinator` across prepare, retrieval, prompt, and session update paths.
  Evidence: `Deep_Reflective_Reader/app/qa_coordinator.py; Deep_Reflective_Reader/app/module-detailed-design.md (Main Responsibilities)`
  Notes: Coordinator layer exists as application orchestration, not API schema code.

- [x] Implements section/chapter task orchestration via `SectionTaskCoordinator`, including task-layout projection assembly.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py; Deep_Reflective_Reader/app/module-detailed-design.md (Main Flows)`
  Notes: Task-layout and task execution paths are coordinated in one runtime service.

- [x] Maintains hierarchy-required fail-fast behavior for incompatible runtime structure states.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py; Deep_Reflective_Reader/app/module-detailed-design.md (Error Semantics)`
  Notes: Legacy masking fallbacks are tightened in runtime coordinator paths.

- [x] Replace legacy chapter-title fallback with fail-fast hierarchy lookup behavior.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_hierarchy_first_task_target_resolution.py`
  Notes: chapter_title 查找僅接受 hierarchy chapter；缺失/歧義均 fail-fast，不再回退 root sections 或合成 chapter。

- [x] Orchestrate task-layout anchor evidence for TOC editor prefill
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/structure_anchor_evidence.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`.
  Notes: `SectionTaskCoordinator.get_document_task_layout(...)` delegates existing hierarchy-span evidence projection to `document_structure/`, converts it into lightweight `AnchorEvidenceDTO`, and attaches it to chapter/section DTOs without raw text, page text, OCR geometry, hidden mutation, profile write-back, or artifact writes. Public API schema/route mapping is covered by the root-module checkpoints.

- [x] Use preparation page boundaries for task-layout anchor evidence prefill
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_preparation/document_preparation_pipeline.py`; `Deep_Reflective_Reader/document_structure/structure_anchor_evidence.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`.
  Notes: `SectionTaskCoordinator.get_document_task_layout(...)` loads optional preparation-owned page boundary evidence and passes it to the document_structure anchor projector. Chapters/sections now prefer lightweight `page_range` anchor evidence when boundaries cover the parsed span, while preserving `char_range` fallback and keeping task-layout read-only without raw/page text exposure or artifact/profile mutation.

- [x] Orchestrate page-backed manual-structure validation and commit
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_document_builder.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`.
  Notes: `commit_manual_structure_reparse(...)` accepts schema-valid `page_range` manual anchors, loads preparation-owned page-boundary source evidence, rejects missing/stale/ambiguous evidence before save, and commits only after `document_structure` materializes a valid hierarchy-only draft. Invalid page-backed commits do not save hierarchy, mutate task-layout/profile/artifacts, or fallback to common parser.

- [x] Audit app-layer reading interaction orchestration exposure
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/app/module-detailed-design.md`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `Deep_Reflective_Reader/main.py`.
  Notes: Confirmed that app-layer target resolution exists, and `section_tasks/` owns code-confirmed service/orchestrator behavior for analysis, quiz interaction, and critical-thinking sessions. At audit time, `SectionTaskCoordinator` had not yet exposed public REST-facing read/generate/submit/retry orchestration methods; FE-INT-05 records the later method-contract implementation.
  Timestamp: 2026-10-08

- [x] FE-INT-05 Define REST-facing app orchestration method contracts
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `python3 -m py_compile Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`.
  Notes: `SectionTaskCoordinator` now exposes app methods for analysis read/generate/refresh, quiz read/generate/refresh, and critical-thinking read/generate-question/submit-answer/retry-evaluation. Each method resolves the target once, delegates to the configured service/orchestrator/session-store dependency, and returns response-safe `ReadingInteractionResponseDTO` metadata without raw target content or frontend UI state.
  Timestamp: 2026-10-09

- [x] FE-INT-06 Define artifact persistence/read contract for public interaction APIs
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py`; `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py Deep_Reflective_Reader/app/section_task_coordinator.py`.
  Notes: App-level public interaction behavior is now locked by regression coverage: read paths return persisted current artifacts/sessions or `not_generated` without generation or placeholder writes; explicit generate/refresh writes persist only validated current-artifact statuses; completed current artifacts are reused by generate, while persisted insufficient-content analysis/quiz artifacts are preflight-rechecked on read/generate so stale insufficient-content results can recover; stale targets surface as `stale_target` without overwriting current artifacts; critical-thinking failed evaluation preserves and saves the submitted answer for retry under the same session id. Hard reparse derived-resource cleanup remains owned by the repository reparse boundary, not ordinary interaction read/generate methods.
  Timestamp: 2026-10-11

- [x] Add analysis artifact read/generate orchestration as the first vertical slice
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/config/container.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: Analysis/insight now has a wired app vertical slice: route requests dispatch through `SectionTaskCoordinator` analysis read/generate/refresh methods, target resolution remains hierarchy-only, reads return persisted current analysis or `not_generated`, and explicit generate/refresh calls the LLM-backed analysis service through the configured orchestrator/store path. The response DTO remains compact for inline insight and does not carry raw target content or frontend UI state.
  Timestamp: 2026-10-10

- [x] Add quiz artifact read/generate orchestration through the same target abstraction
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`.
  Notes: App orchestration exposes `read_quiz_artifact(...)`, `generate_quiz_artifact(...)`, and `refresh_quiz_artifact(...)` using the shared hierarchy-aware target resolver. The coordinator delegates to the quiz interaction orchestrator, returns response-ready DTOs, keeps LLM type-mix decisions in the service layer, and route regressions verify the generic drawer API stays separate from legacy section/chapter quiz endpoints.
  Timestamp: 2026-10-10

- [x] Add critical-thinking session orchestration
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`.
  Notes: App orchestration exposes `read_critical_thinking_session(...)`, `generate_critical_thinking_question(...)`, `submit_critical_thinking_answer(...)`, and `retry_critical_thinking_evaluation(...)`. Reads remain separate from question generation, answer submission preserves failed evaluations under the same session id, and route regressions verify retry completes evaluation without regenerating the question.
  Timestamp: 2026-10-10

- [x] Reuse current critical-thinking session on read without session id
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `python3 -m py_compile Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`.
  Notes: `read_critical_thinking_session(...)` now loads the latest persisted current session for the resolved target when callers omit `session_id`, and returns `not_generated` only when no current session exists. The response can derive `session_id` from persisted session metadata, so frontend read-first target clicks can reopen existing questions without generating new sessions or needing prior session-id knowledge.
  Timestamp: 2026-10-13

- [x] Return response-ready reading interaction DTOs from app orchestration
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`.
  Notes: App orchestration maps analysis artifacts, quiz artifacts, and critical-thinking sessions into `ReadingInteractionResponseDTO` with shared target metadata, status, artifact/session ids, provenance, and metadata handoff. DTOs do not carry frontend-only state such as drawer visibility, menu state, inline expansion, loading state, or pending answer drafts.
  Timestamp: 2026-10-10

- [x] Accept content-block target identity at the app reading-interaction boundary
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`.
  Notes: App-level reading interaction methods now accept and forward `content_block_id` to the resolver boundary so route dispatch does not drop block target identity. Resolver support remains explicitly unimplemented for this slice; the app layer does not slice block source text, write block artifacts, mutate task-layout, or add successful block-level generation behavior.
  Timestamp: 2026-10-11

- [x] Project content-block interaction availability during task-unit content reads
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `python3 -m py_compile Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: App task-unit content assembly now projects menu-ready availability for canonical content-block targets from existing analysis, quiz, and critical-thinking state. The projection remains read-only, emits no artifact payload or UI state, does not persist placeholders, and skips non-canonical segmented render blocks until segmented artifact-target alignment is explicitly implemented.
  Timestamp: 2026-10-11

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

### Source-Preserving Enhancement (2026-10-19)

- [x] ENH-APP-01: Add read-only enhancement preflight and explicit discard consent contract.
  Depends on: ENH-PREP-01; public execution remains gated by ENH-DB-01.
  Scope: app orchestration plus main/api_schemas adapters; readiness/impact inventory, server-bound token, explicit consent, stale/missing-consent conflicts and single-flight handoff.
  Acceptance: no preflight writes/OCR/LLM; no paid work without valid consent; token bound to document/source/structure/interaction state; execution availability is explicit. Actual committed-version/timeout reconciliation remains integration acceptance under DB-01/PREP-03, not a claim of successful execution here.
  Evidence: storage-backed coordinator reader; PostgreSQL repeatable-read read-only snapshot and full-row revision fingerprint; embedded/relational inventory with unknown counts; advisory single-flight handoff; explicit unsupported file backend. Eight live disposable-schema tests, nine consent tests and fourteen PDF-mode regressions passed. No production documents modified or live deployment claim.
  Boundary: ready is not execution_available. PREP-02/DB-01 remain mandatory before execution; process-local tokens require renewed consent after restart/worker change.
  Timestamp: 2026-10-19

New future tasks for this module must be added here first as unchecked items:

- [ ] Support content-block-level lookup/read API orchestration
- [ ] Support fine-grained interaction target resolution (sentence/paragraph/content-block)
- [ ] Preserve fail-fast hierarchy lookup semantics for content-block interactions
- [ ] Keep task-layout API lightweight and separate from on-demand rich-content read API
- [ ] Route future content-block interactions through explicit id-based targeting and service boundaries
- [ ] Define document management orchestration service boundary.
  Evidence needed: app-layer service/coordinator contract reads document source/preparation status without entering prepare, OCR, profile, retrieval, task-layout mutation, or interaction generation.
  Notes: File-management UI state remains frontend-local; app responses should be response-ready DTOs only.
  Timestamp: 2026-10-13
- [ ] Define upload orchestration boundary.
  Evidence needed: app-layer upload flow validates/registers raw source candidates, returns lightweight source metadata/status, and stops before prepare unless explicitly requested by a separate flow.
  Notes: Conflict handling should be centralized here rather than in route code or UI.
  Timestamp: 2026-10-13
- [ ] Define document lifecycle cleanup policy.
  Evidence needed: archive/delete/replace behavior coordinates raw source, structured/profile/retrieval artifacts, and reading-interaction artifacts through explicit policy.
  Notes: Destructive behavior must preserve user-scope and raw-file ownership boundaries.
  Timestamp: 2026-10-13
- [x] Define reading-target resolver orchestration for document/chapter/section/task-unit interactions
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`.
  Notes: `SectionTaskCoordinator.resolve_reading_target(...)` loads one base hierarchy snapshot and delegates to `ReadingTargetResolver` for document/book, chapter, section, and task-unit targets. The resolver validates optional parent ids and rejects title-primary lookup, root `sections[]`, `structure_nodes`, and duplicate hierarchy matches.
  Timestamp: 2026-10-08
- [ ] Add future cost and permission gates around generation, refresh, evaluation, and retry write paths
  Evidence needed: app orchestration exposes a single guard point before costly LLM actions and never gates ordinary persisted-artifact reads.
  Notes: Permission policy can evolve later, but the route/service split must leave a clean insertion point.
  Timestamp: 2026-10-05
- [ ] Orchestrate artifact-aware context lookup for higher-level generation
  Evidence needed: app layer can request lower-level artifact summaries scoped to the resolved section/chapter/document target and pass them as secondary context without auto-generating missing child artifacts.
  Notes: Primary source context and secondary artifact context must remain separate through orchestration.
  Timestamp: 2026-10-05
- [ ] Expose artifact-aware generation metadata from orchestration results
  Evidence needed: generated artifact result metadata includes whether lower-level artifacts were referenced, referenced artifact ids, and deduplication/abstraction hint flags.
  Notes: Metadata supports UI observability and future debugging.
  Timestamp: 2026-10-05
- [x] Add app orchestration methods for summary read/generate/refresh
  Evidence needed: coordinator resolves a hierarchy-aware target once, dispatches summary read without generation, and performs higher-level summary preparation only for explicit generate/refresh paths.
  Notes: Response DTOs should carry summary envelope/payload metadata without raw ancestor text or frontend UI state.
  Evidence: coordinator methods and configured service provider; direct repository read (no prepare), existing profile only, stored version validation. Real route/coordinator tests and ten live targets pass.
  Timestamp: 2026-10-21
- [x] Add app orchestration methods for user-authored notes
  Evidence needed: coordinator supports note read/list/save/delete or an explicitly chosen note route pattern with target validation and length-limit errors before persistence.
  Notes: Notes must not call LLMs, prepare/reparse documents, generate summaries, mutate task-layout, or write profile diagnostics.
  Evidence: read_note/save_note/delete_note dispatch explicit NoteInteractionService, no provider dependency. File/PostgreSQL and actual API tests pass including conflict/length checks.
  Timestamp: 2026-10-21
- [x] Orchestrate batch task-unit content lookup through a single hierarchy load
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; validation with `.venv` task-unit content endpoint regression and `py_compile`.
  Notes: Coordinator batch path resolves the document/hierarchy once, validates ordered unique task-unit ids, returns per-task-unit content in request order, and preserves single endpoint segmented semantics. It replaces frontend selected-section request fan-out with one on-demand content call while remaining read-only and avoiding task-layout heavy payload, profile write-back, parser authority, and legacy fallback paths.
  Timestamp: 2026-10-05
- [x] Prevent ordinary task-layout cache-hit reads from loading manual source evidence
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_layout_persistence_cache.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_layout_persistence_cache.py`.
  Notes: `SectionTaskCoordinator.get_document_task_layout(...)` now tracks whether task-layout reused an existing cache entry and skips preparation-owned manual source evidence/page-boundary loading on ordinary cache-hit reads unless `include_anchor_page_evidence=True` is explicitly requested for TOC edit-existing prefill. Ordinary cache-hit layout projection remains read-only, falls back to character-range anchor evidence, and avoids hidden scanned-PDF OCR/source loading on reading-page access.
  Timestamp: 2026-10-05
- [x] Orchestrate source-agnostic manual structure validation
  Evidence needed: coordinator-level path validates user-supplied structure for any document type without persisting hierarchy during preview.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_projection.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_validate_route.py`.
  Notes: The app layer should normalize intent and delegate projection semantics to `document_structure/`; it must not mutate task-layout/profile/artifacts during validation.
- [x] Gate manual structure reparse commit with source evidence checks
  Evidence needed: coordinator-level path rejects missing source evidence and stale source hashes before any hierarchy persistence.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`.
  Notes: Checks missing source/stale client hash before building. Conditional commit then revalidates server-owned accepted source/version/epoch/reading revision under the storage lock/transaction; stale commit evidence returns 409.
  Timestamp: 2026-11-13
- [x] Orchestrate explicit manual structure reparse commit
  Evidence needed: coordinator-level path commits a validated manual structure as a normal `StructuredDocument` hierarchy and preserves existing structured artifacts on failure.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_document_builder.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`.
  Notes: `commit_manual_structure_reparse(...)` validates projection, accepted evidence, source hash and complete canonical coverage, then calls `commit_manual_structure(...)`. No generic save fallback is permitted. Source/draft failures retain the existing hierarchy; persistence failures return 500 without success. This explicit mutation remains separate from `/documents/task-layout`.
  Timestamp: 2026-11-13
- [x] Orchestrate page-backed manual-structure validation and commit
  Evidence needed: manual commit path accepts schema-valid `page_range`, loads source page evidence, rejects missing/stale/ambiguous page evidence before save, and commits only after document_structure materializes a valid hierarchy draft.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/document_structure/manual_structure_document_builder.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`.
  Notes: `char_range` remains fallback. Page-backed failures preserve the current structured artifact and must not silently fallback to common parser.
- [x] Route manual_structure commit through an explicit PostgreSQL hierarchy replacement boundary
  Evidence: `Deep_Reflective_Reader/document_structure/document_artifact_repository.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_commit_source_evidence.py`; `.venv` validation of manual structure commit source evidence tests; `.venv` validation of manual structure route tests; `.venv` `py_compile` for changed Python files.
  Notes: `commit_manual_structure(...)` is mandatory for this route; unsupported repositories fail explicitly. PostgreSQL validates, replaces and verifies on the same locked connection using `replace_existing_hierarchy=True`; file uses its per-document lock and verifies before atomic replace. Regular artifact/task-layout writes remain non-replacement.
  Timestamp: 2026-11-13
- [x] Add regression coverage for existing-document manual_structure PostgreSQL replacement
  Evidence: `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_duplicate_chapter_order.py`; rebuilt Docker API container validation with `docker compose exec -T api python scripts/test_postgres_manual_reparse_duplicate_chapter_order.py`; `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`.
  Notes: Regression covers an existing PostgreSQL document whose current hierarchy already has `chapter_order=0`, then commits a manual-style replacement hierarchy starting again at order `0`. It verifies hierarchy-first readback, old row replacement, structure-version advancement, hard-reparse event persistence, and rollback/no partial write on forced failure. Separate repository-boundary regression confirms artifact/task-layout non-reparse saves preserve non-replacement semantics.

After implementation, the task owner must update this checklist and mark the task as completed:

No coding task should be considered complete unless the corresponding module checklist is updated.

## Task-Layout Readiness / Latency Follow-up (2026-10-15)

Design's dated investigation section records logs, residual timing uncertainty and
the read/write boundary gap. New track: 3/3 implemented. Coordinate with UI LIB-01..05
and loader PDF-MODE-02/03, PDF-FIX-02/03, deferred PDF-AUTO-01; main PDF-MODE-01
and preparation PDF-MODE-04/05 own mode integration. UI now includes LIB-06.
Existing preparation language-cache tasks are not duplicated.

- [x] LAYOUT-01: Instrument the post-preparation task-layout stages and establish matched baselines.
  Acceptance: Request-correlated task-unit/embedding orchestration, cache hit/miss reason, repository and optional anchor-evidence spans; actual external call counts without source/prompt/credentials. Cold, structured-ready and layout-ready measurements in disposable storage distinguish nested spans and residual work. Cover content-free logs with tests; do not attribute all timestamp gaps to remote API latency.
  Evidence: `section_task_coordinator.py`, `logging_config.py`, preparation repository-read spans, embedding SDK spans; `scripts/test_task_layout_logging.py` (5 passing tests), existing persistence-cache and upload/preparation logging regressions. Same-fixture temporary JSON cold/structured-ready/layout-ready baselines are recorded in detailed design; fake external dependencies, not production latency claims. HTTP counters measure completed responses including retry statuses, not transport attempts without responses. Historical requests remain observational context, not matched benchmarks.
  Timestamp: 2026-10-15

- [x] LAYOUT-02: Move preparation/cache repair writes behind explicit reader-readiness orchestration.
  Acceptance: Ordinary task-layout reads do not prepare, resolve/persist new task units, repair IDs, call OCR/LLM/embeddings or write on cache miss. Missing/stale/invalid layout yields actionable readiness failure; explicit prepare-task-layout still creates valid hierarchy/task-unit cache and readback before success. Preserve existing management structured-ready semantics; define any finer readiness response before changing it. Poison-write/LLM tests cover both hits and misses, plus explicit prepare success and Library service handling.
  Depends on: LAYOUT-01 baseline; coordinates main route/preparation/section-task services and UI LIB-03/04 without moving parser authority or heavy content into DTOs.
  Evidence: `ensure_document_task_layout`, `TaskLayoutNotReadyError`, explicit prepare route with persisted readback, Library `prepareReader`, and layout-only refresh after explicit repair/TOC commit. `test_task_layout_readiness.py` (10 tests), persistence-cache, logging, PDF API contract and intercepted Playwright Library tests pass; UI build passes. Management structured-ready semantics unchanged; LAYOUT-03 evidence refactor remains pending.
  Timestamp: 2026-10-16

- [x] LAYOUT-03: Remove implicit page-evidence reload and language detection from ordinary reading.
  Acceptance: No manual source-evidence calls for ordinary task-layout reads, including misses; use character anchors when page evidence was not requested. Explicit TOC/page-evidence reads use source-validated boundary-only evidence without unrelated language/profile generation. Retain manual commit freshness checks and regression coverage for native/scanned/cache/changed-source cases.
  Depends on: LAYOUT-01 and LAYOUT-02. Broader language detection cache priority remains in the existing preparation checklist.
  Evidence: Dedicated persisted boundary-only pipeline read and same-snapshot coordinator handoff. `test_task_layout_page_evidence.py` (8), `test_task_layout_readiness.py` (11), `test_pdf_mode_preparation.py` (10), cache smoke and manual preparation/commit source-evidence regressions pass. Source/hash/schema/span guards fail closed to character anchors; no read-time extraction/LLM/write or relaxed commit validation.
  Timestamp: 2026-10-16

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.


## Edge-data batch A

- [ ] External review: EDGE-01 direct QA precondition before session/preparation, preserving valid original text.
  Evidence: /tmp/deep-reader-edge-a-20261129/;6 red controls, corrected31/31
  (14 QA,15 note,2 forbidden-call controls),exit0,pytest0.74s/wall1.09s.
  Prior failure output retained; zero skip/xfail. Memory/API scope only; no
  broader module, real storage/model or deployment acceptance. B/C not started.
  Timestamp: 2026-11-29
# Ordinary translation recovery (2026-12-01)

- [ ] TR-RECOVERY-01: Source-bound read-only operation discovery and explicit consented retry through existing generation policy; preserve old unknown evidence, stable retry command and exact-key saved reuse. 16 new recovery cases + 10 adjacent cases pass (pytest 0.75s / wall 1.12s); external review pending. No real provider retry or persistence acceptance.
  Timestamp: 2026-12-01

- [ ] CT-RECOVERY-01 — submitted-answer recovery with readback, revision and explicit unknown-cost consent.
  Scope: Deep_Reflective_Reader/app; preserve source/CAS and zero automatic dispatch. Limited mock verification passed (backend18/18; UI4 pure/static +9 mounted scenarios; type/build). External exact-SHA review still required before deployment. Refresh excluded.
  Timestamp: 2026-12-02


## WINTER-INTEGRATION (2026-12-02, pending review)

- [ ] Integrate the EPUB increment under current owner contracts.
  Accept EPUB raw moves in the existing rename journal validator only; keep generation, inode, source token and recovery checks. No new lifecycle algorithm or journal format.
  Partner entries dated 2026-12-01 are source-branch history, not acceptance of this merge.
Timestamp: 2026-12-02

WINTER-INTEGRATION evidence: 48 EPUB + 131 disjoint adjacent nodes pass;
UI 4 pure + 4 mounted scenarios pass. See owner design and preserved raw logs.
Integration remains unchecked pending exact-SHA external review; historical
partner checkmarks do not approve this candidate or real storage/models/deployment.
Timestamp: 2026-12-02
