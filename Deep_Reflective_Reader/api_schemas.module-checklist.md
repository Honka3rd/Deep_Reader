# api_schemas.py Checklist

## EPUB transport schemas (2026-12-01)

- [x] EPUB-08: Add `"epub"` to `DOCUMENT_SOURCE_TYPES` and expose `epub_extraction_mode` / `EpubExtractionMetadataResponse` without altering `PdfExtractionMode`.
  Acceptance: `PdfExtractionMode` enum stays `["fast", "ocr", "auto"]`; `"epub"` upload/management items and `native`/`gemini_vision` provenance validate strictly; conflicting explicit PDF+EPUB modes reject.
  Evidence: `api_schemas.py`; verified in `scripts/test_epub_loader_and_gemini_vision.py`.
  Timestamp: 2026-12-01

## Learning public recovery audit (2026-11-17)

- [x] LEARN-03: Preserve known recovery failures across the public contract.
  Status: Locally verified; exact-SHA external learning review pending.
  Acceptance: Both failure codes observable, strict invalid-response rejection, saved/history preserved, explicit retry only; real file/SQL HTTP and UI consumer evidence.
  Evidence: Public recovery 4/4 file/SQL methods; external 28 failing assertions now pass; cumulative backend 534/534, typed payloads 16/16, controller 22/22, desktop/mobile display/lifecycle and type/build pass. `/tmp/learn03-fix-cafc4ab/report.txt`.
  Timestamp: 2026-11-17


- [x] SCHEMA-03: retain safe legacy document names without hiding or rewriting books.
  Acceptance: Upgrade fixtures with colon/question/angle-bracket titles remain listed and readable through HTTP; preserve exact body/notes, allow note editing and lifecycle rename/retry/delete on file and real PostgreSQL, and retain traversal/control/drive/symlink protections.
  Evidence: `scripts/test_legacy_document_names.py` has ten file/real PostgreSQL upgrade cases (including two TCP cases); all fail on exact baseline83c244f and pass after correction. Body and full note payloads survive reads and rename/replay; file reads preserve exact bytes. Combined 384-test regression passes without skips, including SCHEMA-01/02, source-review fixture and MAIN-01–06; 11 existing scripts pass. Evidence: `/tmp/audit-api-schemas-83c244f/`. External review pending.
  Timestamp: 2026-11-11

- [x] SCHEMA-01: unify public document-name validation and enforce file repository containment.
  Acceptance: HTTP invalid-name read/write rejection before services, unchanged outside files, symlink containment, legal Unicode/suffix behavior; retain source-review assertions with an explicit-reparse fixture.
  Evidence: `scripts/test_api_schema_audit.py` reproduces unsafe requests on baseline 440471fa and verifies HTTP/TCP read/write rejection, outside-file preservation, root/lock symlinks and Unicode/suffix compatibility after correction. The combined 374-test file/real PostgreSQL regression (including source review, learning and MAIN-01–06) passes without skips; 11 existing route/schema scripts pass. Local evidence: `/tmp/audit-api-schemas-440471fa/`. External review pending.
  Timestamp: 2026-11-11

- [x] SCHEMA-02: bound batch task-unit content to 20 IDs and verify UI batching.
  Acceptance: 20 succeeds, 21/empty/duplicates reject before services, ordered results and unknown-ID 404; UI sequential 20-ID batches retain cancellation and response identity checks.
  Evidence: HTTP schema tests verify 20/21/empty/duplicate/unknown IDs and ordered responses, with service-call counters proving early rejection. `Deep_Reader_UI/scripts/test-content-batch-contract.mjs` passes nine Chromium service cases, including serial 20/21/45-ID batches and cancellation; UI type checking/build pass. Production UI batching is unchanged.
  Timestamp: 2026-11-11

- [x] MAIN-01/05/06 follow-up: verify incarnation fences and explicit rename command identity.
  Evidence: `scripts/test_main_rename_audit.py` (90 file/real PostgreSQL HTTP cases, including six TCP cases) and the related 361-test regression run pass without skips; two final incarnation/byte-preservation checks also pass. Nine route/schema scripts pass after updating rename request fixtures. UI type/build, 21 controller groups, lifecycle service retry checks and 1280px/390px rename flows pass. Local evidence: `/tmp/audit-main-ac544288/`. External review pending; no deployment/push.
  Timestamp: 2026-11-11


- [x] MAIN-03 transport: expose durable rename recovery requirement and operation identity.
  Evidence: `scripts/test_main_rename_audit.py` final 64 file/real PostgreSQL HTTP cases pass, including actual TCP routes, preflight conflicts, per-stage failures, recovery/retry, references/tombstones and late writers. Relevant regression run: 333 tests pass, no skips; upload streaming and logging included. Nine existing route/schema scripts pass; UI type/build and 21 controller groups pass. Private before/after logs: `/tmp/audit-main-0497d65/`. No deployment/push; external review pending.
  Timestamp: 2026-11-11

## Vocabulary filtering and completion observation (2026-11-09)

- [x] Project optional vocabulary assessment and wait contract.
  Owner: api_schemas.py. Status: Implemented and verified.
  Acceptance: Saved/partial hints expose typed counts/reasons with strict validation; absent legacy assessment is accepted. Wait reuses operation DTOs; tuple reasons are serialized as arrays.
  Evidence: Schema/HTTP tests, assessed hints save/read in file/SQL orchestration and actual API Reader projection checks.
  Timestamp: 2026-11-09

## Language Learning Reading Mode Queue (2026-10-28)

**Implemented and verified: 1/1 owned task (LLRN-14).** [Shared dependency queue](section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)；[canonical design](section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)。本檔只持有 api_schemas.py 的唯一 checklist；LLRN-15 DI 已交付，LLRN-16 production routes/lifespan 已交付，UI 仍由後續 owner 交付。

### LLRN-14

- [x] LLRN-14: Learning and preference transport schemas.
  Owner: api_schemas.py. Status: Implemented and verified (transport schemas and pure projections; production routes delivered by LLRN-16).
  Depends on: LLRN-02, LLRN-03, LLRN-05.
  Deliverable: 定義最小設定/options、當頁 batch saved read、generate/regenerate、operation lookup DTO；正式命名與 route contract 於實作時固定。 包含 mode catalog/eligibility、active mode 及以 mode ID 區分的 typed/versioned settings；mode/settings 同一套用命令。
  Acceptance: 只接受必要 document/block/命令及 expected revision；拒絕 raw source、parent plans、arbitrary user/workspace IDs 與模型調參。區分 missing/ready/pending/failed/stale/unknown，空 hints 非 missing。
  Evidence: `api_learning_schemas.py`、`api_learning_projection.py` 與 `api_schemas.py` additive facade；`scripts/test_learning_api_schemas.py` 56 tests passed，含 11 operations isolated OpenAPI/HTTP、strict extras/revisions、registry/scheme、normal/unknown modes、保留設定、opaque source/跨書 handle、ready/empty hints/refresh/partial/unknown、commit revision proof 與 error union。Temporary file + app/service 固定 provider 契約驗證通過；另 154 項底層回歸與五份既有 schema scripts 通過。Production routes/DI/API deployment、SQL 及 live-provider/UI acceptance 不屬本項。
  Timestamp: 2026-10-28

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `api_schemas.py` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`
- `Deep_Reflective_Reader/api_schemas.py`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Define task-unit content API request/response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: 新增 `TaskUnitContentResponse`，支援 frontend 按需讀取 render content，且不回填 task-layout heavy payload。

- [x] Add backward-compatible content block payload to task-unit content response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`
  Notes: 在保留 `content: str` 下新增 `content_blocks` schema，對既有客戶端保持 backward-compatible additive evolution。

- [x] Normalize official rich-content API response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`
  Notes: 正式建立 top-level `TaskUnitContentBlockResponse` 與標準化 `TaskUnitContentResponse`（`content + content_blocks`）；保持 additive evolution，無 API breaking change/無 task-layout heavy payload 擴張。

- [x] Validate content-block artifact target metadata response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`
  Notes: 新增 `ArtifactTargetRefResponse` 並重用 shared `ArtifactTargetLevel`；非法 `target_level` fail-fast，`content_block`/`task_unit` level 目標欄位需符合最小約束；metadata key vocabulary 收斂為 approved glossary。

- [x] Reuse shared artifact target level contract to remove duplicated enum definitions
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/shared/artifact_target_model.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: 移除 API schema 層重複 enum 定義，改為共用 shared single-source `ArtifactTargetLevel`，降低跨模組 vocabulary drift 風險。

- [x] Preserve backward-compatible schema for segmented task-unit content response
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: `GetTaskUnitContentRequest` 新增 `segmented: bool = False` 顯式 opt-in；`TaskUnitContentResponse` 保持 `content + content_blocks` additive contract，不移除 `content`、不引入 breaking change。

- [x] Reduce raw content exposure in task-unit content API response
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: `TaskUnitContentResponse.content` 改為 nullable compatibility/debug field；新增 `include_raw_content: bool = False` request flag，預設 content-block-first（`content` 不填），`include_raw_content=true` 才回傳 legacy raw content；`content_blocks` 仍為必備 render payload。

- [x] Defines external API schemas used by request and response boundaries.
  Evidence: `Deep_Reflective_Reader/api_schemas.py; Deep_Reflective_Reader/api_schemas.module-detailed-design.md (Main Responsibilities)`
  Notes: Root Python module documented as an API contract boundary.

- [x] Defines task-layout response contract with chapters-first projection fields and diagnostics response model.
  Evidence: `Deep_Reflective_Reader/api_schemas.py; Deep_Reflective_Reader/api_schemas.module-detailed-design.md (Important Data Structures / Contracts)`
  Notes: Task-layout public contract is represented in schema layer.

- [x] Defines chapter summary/quiz request validation boundary for id/title target fields.
  Evidence: `Deep_Reflective_Reader/api_schemas.py; Deep_Reflective_Reader/api_schemas.module-detailed-design.md (Main Responsibilities)`
  Notes: Schema-level validation supports chapter targeting constraints.

- [x] Define lightweight document list/search API schemas
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_document_list_search_api.py`
  Notes: 新增 `DocumentListItemResponse` / `DocumentListResponse`；response 只返回 document candidates，不暴露 hierarchy/content/diagnostics heavy payload。

- [x] Define task-layout parse provenance response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; live `/api/documents/task-layout` validation
  Notes: `DocumentTaskLayoutResponse` includes optional `parse_provenance` with requested/effective parser mode and fallback metadata. The field is lightweight observability metadata and does not expose raw text or task-unit content.

- [x] Define task-layout anchor evidence response schema for TOC editing
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: `AnchorEvidenceResponse` is exposed as optional metadata on `DocumentTaskLayoutChapterResponse` and `SectionTaskLayoutResponse`. It carries anchor type/status/reason, char offsets, and optional page indices/labels without raw text, page text, OCR boxes, task-unit content, or a second hierarchy source.

- [x] Audit reading interaction public schema exposure
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`; `Deep_Reflective_Reader/main.py`.
  Notes: Confirmed that `ArtifactAwareInteractionMetadataResponse` exists as metadata-only provenance, but generic reading target schemas and public read/generate/submit/retry schemas for `analysis`, target-agnostic `quiz`, and `critical_thinking_session` are not yet implemented. Existing section/chapter quiz schemas remain legacy task endpoints, not the new interaction API schema family.
  Timestamp: 2026-10-08

- [x] Define generic reading target request schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: Adds `ReadingInteractionTargetRequest` for document/book, chapter, section, and task-unit target identity. The schema trims ids, normalizes `book` to `document`, rejects title-primary locator fields, validates required/forbidden child ids per target level, and preserves optional source provenance fields for stale-target checks.
  Timestamp: 2026-10-09

- [x] Define shared reading interaction response envelope for frontend UI
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: Adds `ReadingInteractionTargetResponse` and `ReadingInteractionResponseEnvelope` for shared response metadata. The envelope validates interaction type/status, reason-required failure states, critical-thinking-only statuses, `not_generated` id rules, source/schema/prompt provenance, and artifact-aware context metadata while forbidding frontend-only UI state fields.
  Timestamp: 2026-10-09

- [x] FE-INT-02 Define analysis artifact read/generate schemas
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: Adds `AnalysisInteractionReadRequest`, `AnalysisInteractionGenerateRequest`, `AnalysisInteractionRefreshRequest`, `AnalysisArtifactPayloadResponse`, and `AnalysisInteractionResponse`. The schemas reuse the shared target/envelope, validate compact inline fields `summary`, `reasoning`, `interpretation`, optional `explanation`, optional `key_points`, accept missing/insufficient/failure states without payload, and require payload for completed analysis responses.
  Timestamp: 2026-10-09

- [x] FE-INT-03 Define quiz artifact schemas with strict validation envelope
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: Adds `QuizInteractionReadRequest`, `QuizInteractionGenerateRequest`, `QuizInteractionRefreshRequest`, `QuizArtifactItemResponse`, `QuizArtifactPayloadResponse`, and `QuizInteractionResponse`. The schemas reuse the shared target/envelope, enforce allowed item types `short_answer`, `multiple_choice`, and `true_false`, validate max item count, answers, explanations, multiple-choice options, missing/insufficient/failure states without payload, and completed quiz payload requirements.
  Timestamp: 2026-10-09

- [x] FE-INT-04 Define critical-thinking session schemas
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: Adds `CriticalThinkingSessionReadRequest`, `CriticalThinkingQuestionGenerateRequest`, `CriticalThinkingAnswerSubmitRequest`, `CriticalThinkingEvaluationRetryRequest`, `CriticalThinkingEvaluationResponse`, `CriticalThinkingSessionPayloadResponse`, and `CriticalThinkingSessionResponse`. The schemas reuse the shared target/envelope, validate generated-question, submitted-answer, evaluation-failed retry, completed-evaluation, missing, insufficient-content, and invalid lifecycle payload shapes while preserving submitted answers on evaluation failure.
  Timestamp: 2026-10-09

- [x] Align critical-thinking submit/retry requests with shared target contract
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: `CriticalThinkingAnswerSubmitRequest` and `CriticalThinkingEvaluationRetryRequest` now require the shared reading target request object alongside `session_id`, keeping submit/retry route mapping hierarchy-aware and avoiding route-local global session lookup.
  Timestamp: 2026-10-10

- [x] FE-INT-01 Freeze shared reading interaction contract for route integration
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`.
  Notes: Insight, quiz, and critical-thinking route-level tests now verify the shared reading interaction contract uses `ReadingInteractionTargetRequest`, `ReadingInteractionTargetResponse`, `ReadingInteractionResponseEnvelope`, shared status vocabulary, and artifact-aware metadata without introducing route-local target/status variants or frontend-only UI state fields.
  Timestamp: 2026-10-10

- [x] Expose content-block reading interaction target request schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `.venv` execution of analysis, quiz, and critical-thinking route regression scripts; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`.
  Notes: `ReadingInteractionTargetRequest` accepts normalized `content_block` targets with required `task_unit_id + content_block_id` and optional parent ids. The same shared schema is now covered across insight, quiz, and critical-thinking route families, preserving `content_block_id` through app dispatch and public envelopes without route-local target variants or UI-state fields.
  Timestamp: 2026-10-11

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

New future tasks for this module must be added here first as unchecked items:

- [ ] Design rich task-unit content response schema (future direction, not implemented)
- [ ] Define content-block artifact metadata schema (future direction, not implemented)
- [ ] Define backward-compatible content response evolution strategy (future direction, not implemented)
- [x] Define document management list/status schemas.
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_document_management_route.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_document_management_route.py`; `Deep_Reflective_Reader/.venv/bin/python -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/scripts/test_document_management_route.py`.
  Notes: Adds `DocumentManagementItemResponse` and `DocumentManagementListResponse` for backend-owned document identity, source label, source filename/type/size, source status, preparation status, optional timestamps, and optional last error. The schemas forbid extra fields and do not expose raw text, hierarchy, task-unit content, content blocks, profile payload, retrieval records, or artifacts.
  Timestamp: 2026-10-13
- [x] Define upload metadata and response schemas.
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_document_upload_api_schemas.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_document_upload_api_schemas.py`; `Deep_Reflective_Reader/.venv/bin/python -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_document_upload_api_schemas.py`.
  Notes: Adds `DocumentUploadMetadataRequest` for optional title and explicit conflict policy, plus `DocumentUploadResponse` for backend-owned document identity, source filename/type/size/hash, upload timestamp, source/preparation status, conflict policy, and failure reason taxonomy. Multipart file bytes remain route input; no upload route, storage write, prepare/reparse, OCR/profile/retrieval, task-layout, or interaction generation behavior is implemented by this task.
  Timestamp: 2026-10-13
- [x] Define explicit conflict and lifecycle action schemas.
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_document_upload_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_document_lifecycle_api_schemas.py`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_document_lifecycle_api_schemas.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_document_upload_api_schemas.py`; `Deep_Reflective_Reader/.venv/bin/python -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_document_lifecycle_api_schemas.py`.
  Notes: Adds explicit lifecycle request/response DTOs for future `archive`, `restore`, `delete`, and `rename` actions while preserving the existing upload conflict-policy vocabulary. Lifecycle responses distinguish accepted/rejected/conflict/failed/not-implemented states, typed reasons, and source/structured/derived-resource effects without implying destructive routes are implemented.
  Timestamp: 2026-10-13
- [x] Define artifact-aware interaction metadata schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_artifact_aware_interaction_metadata_schema.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_artifact_aware_interaction_metadata_schema.py`.
  Notes: Adds `ArtifactAwareInteractionMetadataResponse` for metadata-only artifact-aware context provenance. It represents artifact context mode, primary source evidence ids, referenced artifact ids, artifact types, target levels, coverage counts, deduplication/abstraction flags, and pruning reason without embedding lower-level artifact payloads or making artifacts hierarchy/source authority.
  Timestamp: 2026-10-08
- [x] Prevent nested child artifact payload expansion in higher-level responses
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_artifact_aware_interaction_metadata_schema.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_artifact_aware_interaction_metadata_schema.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_artifact_aware_interaction_metadata_schema.py`.
  Notes: `ArtifactAwareInteractionMetadataResponse` now forbids extra fields so nested lower-level artifact payloads such as `child_artifacts` or `referenced_artifact_payloads` fail validation. Higher-level interaction metadata exposes only referenced artifact ids/types/target levels and bounded provenance fields.
  Timestamp: 2026-10-08
- [x] Define summary interaction request/response schemas
  Evidence needed: public schemas define summary read/generate/refresh requests, summary payload response, shared envelope mapping, and strict no-heavy-payload behavior.
  Notes: Summary must reuse shared reading targets but not reuse analysis payload semantics.
  Evidence: `SummaryInteractionReadRequest/GenerateRequest/RefreshRequest/Response`, strict `SummaryPayloadResponse`; `scripts/test_summary_note_contracts.py` passes. Route exposure remains separate.
  Timestamp: 2026-10-21
- [x] Define note interaction request/response schemas with max-length validation
  Evidence needed: public schemas define user-authored note save/read/list/delete or equivalent route payloads, max text length, optional title/tags, target metadata, note id, and timestamps.
  Notes: Note schemas must forbid raw target content, LLM prompt fields, generated artifacts, and frontend-only UI state.
  Evidence: `NoteReadRequest/SaveRequest/DeleteRequest/Response`; code-point limit, strict revision, mutation id and target token, extra fields forbidden; `scripts/test_summary_note_contracts.py` passes. Optional title/tags deferred by single-note contract.
  Timestamp: 2026-10-21
- [x] Design batch task-unit content request/response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; validation with `.venv` task-unit content endpoint regression and `py_compile`.
  Notes: `BatchTaskUnitContentRequest` accepts ordered non-empty unique `task_unit_ids` plus `segmented` / `include_raw_content`; `BatchTaskUnitContentResponse` returns ordered per-task-unit `TaskUnitContentResponse` items while preserving the single endpoint schema contract. Batch content remains an on-demand content API path, not a task-layout payload expansion.
  Timestamp: 2026-10-05
- [x] Design source-agnostic manual structure override request schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_api_schemas.py`
  Notes: Adds `ManualStructureAnchorRequest`, `ManualStructureEntryRequest`, `ManualStructurePlanRequest`, and `ManualStructureValidationRequest`. Request schema supports typed `char_range` / `page_range` anchors, trims doc/title metadata, rejects empty titles, rejects mixed anchor fields, rejects orphan sections, and enforces current `chapter -> section` maximum depth.
- [x] Design manual structure validation/preview response schema
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_api_schemas.py`
  Notes: Adds `ManualStructureValidationResponse` and nested issue/normalized-entry/preview/provenance DTOs. Response schema exposes validation status, normalized entries, warnings/errors, lightweight preview chapter/section shape, and `manual_structure` provenance preview without raw text or task content; issue code validation covers malformed payload, unsupported anchor, out-of-range anchor, overlapping range, empty projected range, invalid level sequence, unsupported depth, and stale source evidence.
- [x] Design manual structure commit reparse schema evolution
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_api_schemas.py`
  Notes: `ReparseDocumentStructureRequest` now accepts normalized `parser_mode=manual_structure` with a required `manual_structure` plan, preserves existing `common` / `llm_enhanced` modes, rejects manual plans for non-manual modes, and remains schema-only without task-layout payload expansion or runtime/persistence behavior.
- [x] Define page-backed manual-structure validation/commit schema semantics
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_manual_structure_validate_route.py`.
  Notes: Schema-valid `page_range` remains explicit vocabulary while route regressions distinguish missing/unsupported page evidence (`422`), out-of-range page anchors (`422`), stale source evidence (`409`), and successful page-backed commit response mapping (`200`). `char_range` remains the universal fallback and task-layout remains lightweight/read-only.

After implementation, the task owner must update this checklist and mark the task as completed:

No coding task should be considered complete unless the corresponding module checklist is updated.

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.


## Edge-data batch A

- [ ] External review: EDGE-01 blank-query schema rejection and EDGE-02 unchanged note code-point constraints.
  Evidence: /tmp/deep-reader-edge-a-20261129/;6 red controls, corrected31/31
  (14 QA,15 note,2 forbidden-call controls),exit0,pytest0.74s/wall1.09s.
  Prior failure output retained; zero skip/xfail. Memory/API scope only; no
  broader module, real storage/model or deployment acceptance. B/C not started.
  Timestamp: 2026-11-29

- [ ] CT-RECOVERY-01 — submitted-answer recovery with readback, revision and explicit unknown-cost consent.
  Scope: Deep_Reflective_Reader/api_schemas; preserve source/CAS and zero automatic dispatch. Limited mock verification passed (backend18/18; UI4 pure/static +9 mounted scenarios; type/build). External exact-SHA review still required before deployment. Refresh excluded.
  Timestamp: 2026-12-02


## WINTER-INTEGRATION (2026-12-02, pending review)

- [ ] Retain partner EPUB request/source/provenance DTO additions; explicit non-default PDF and EPUB modes cannot be combined. Effective EPUB mode requires applied/reused matching intent. Optional EPUB metadata is also returned for non-EPUB as unknown/null; bounded existing response assertions are updated explicitly.
Timestamp: 2026-12-02

WINTER-INTEGRATION evidence: 48 EPUB + 131 disjoint adjacent backend nodes;
4 pure UI + 4 mounted scenarios; type/build pass. Exact-SHA external review pending.
No real DB/model/books/deployment acceptance. Historical evidence remains intact.
Timestamp: 2026-12-02


- [ ] EPUB-CAPABILITY-01: provider-neutral EPUB modes and local capability boundary.
  Implement owner design; preserve legacy records, source/cache/lifetime and zero
  implicit dispatch. Synthetic/memory and scoped UI evidence required; external review pending.
  Evidence: backend82/82; UI pure6/6 and mounted7/7; type/build pass.
  /tmp/deep-reader-epub-capability-20261202/ retains failures, commands and bounds.
  This is mock/local contract evidence, not real model/storage/deployment approval.
Timestamp: 2026-12-02
