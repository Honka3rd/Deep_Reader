# db Checklist

## EPUB document-name resolution support (2026-12-01)

Source-branch history from c6203b65; retained as historical evidence only.
The WINTER-INTEGRATION section supersedes its settings and acceptance claims.


- [x] EPUB-06: Support 5-character `.epub` suffix resolution in `PostgresStructuredDocumentStore` alongside `.pdf` and `.txt`.
  Acceptance: `resolve_document_names` and `_NAMESPACE_EXTENSIONS` handle `.epub` qualified and legacy stems cleanly without DDL changes.
  Evidence: `db/postgres_structured_document_store.py`; SQL query and legacy/ambiguous resolution verified in `scripts/test_epub_loader_and_gemini_vision.py` (live PostgreSQL not running on host).
  Timestamp: 2026-12-01

## Section tasks audit unit 4 (2026-11-15)

- [x] TASK-04: Support exact explicit compatibility translation targets without duplicate enumeration.
  Acceptance: file/real SQL HTTP exact source and saved reuse; source lifecycle/CAS protection, read-only behavior and unchanged primary pagination.
  Evidence: New exact-target suite 20/20 file/real SQL; original 12-method subset red 24 assertions/zero errors. External four default assertions red -> 2/2 methods green. Translation/storage 404/404; prior focused 229 pass/one skip; app 529 pass/six retained opt-in skips. Two hash-verified complete backups with bounded 2000-character HTTP samples pass. `/tmp/task04-fix-3f85191/report.txt`. Locally verified; section_tasks external gate remains open.
  Timestamp: 2026-11-15

## DB audit correction (2026-11-13)

- [x] DB-01: Preserve non-owned SQL metadata during ordinary saves without reviving cleared artifacts.
  Evidence: `scripts/test_db_metadata_preservation.py`: 11/11 real SQL tests; metadata/notes and supported snapshot projection retained; Clear/hard reparse, NULL, ID reallocation, parallel writes and rollback verified. External original reproduction now passes. `/tmp/db-fix-79240386/final-report.txt`; local verification only, external review pending.
  Timestamp: 2026-11-13

- [x] DB-02: Use validated rename source paths consistently across rows and snapshots.
  Evidence: `scripts/test_db_rename_source_location.py`: 9/9 actual HTTP/real SQL tests with source/hash/row/snapshot and notes/preferences/learning/replay checks. Existing 120 rename cases pass. `/tmp/db-fix-79240386/final-report.txt`; external review pending.
  Timestamp: 2026-11-13

- [x] DB-03: Align parity/delete fixtures with incarnation and source-evidenced alias contracts.
  Evidence: Parity suite 49/49 including old-epoch missing-file negative case; deletion script retains cascade/namespace assertions and adds unproven-alias rejection. Ten existing groups: 310 pass/3 private opt-in skips/0 errors, 313 executions; four storage checks pass. `/tmp/db-fix-79240386/final-report.txt`; no production fence weakened.
  Timestamp: 2026-11-13

## PROFILE-05 follow-up (2026-11-13)

- [x] PROFILE-05: Coordinate formal Prepare structure publication with profile validation/replacement and preserve own-write readback.
  Acceptance: File/real SQL both ordering cases, full Prepare and enrichment; old results rejected, previous profile preserved; lifecycle, warm QA and atomic rollback retained.
  Evidence: `scripts/test_profile_prepare_publication.py` passes 18/18 file/real PostgreSQL cases; external publication races change from 2 failures to 2 passes. Original six 6/6, persistence 32/32, runtime 24/24, atomic artifacts 18/18, generated-source 23/23, PREP 142/142 and SQL support 16/16 pass; seven scripts pass. See `/tmp/profile05-fix-2c1ece0c/final-report.txt`. Local validation only; latest SHA requires external review.
  Timestamp: 2026-11-13

## Profile audit support (2026-11-13)

- [x] PROFILE-01 support: same-connection SQL snapshot boundary fences lifecycle writes and missing-row insertion without SQL/profile cross-resource atomicity claims.
  Evidence: `test_profile_persistence_contract.py` 32/32 file/real SQL publication/lifecycle/read cases; PREP 142, runtime 24, index 10, atomic artifact 18, generated-source 23 and config 35 pass; 16 SQL support tests/seven scripts pass. `/tmp/profile-fix-fc1dd285/final-report.txt`; supporting integration only, external review pending.
  Timestamp: 2026-11-13

## STRUCT-04 supporting integration (2026-11-13)

- [x] STRUCT-04 support: Validate generated artifacts on the locked connection and advance rename generation identity in metadata/snapshot atomically. File/real SQL source matrix and all 120 HTTP rename cases pass; existing rollback and lifecycle behavior retained.
  Evidence: `/tmp/struct-fix-2c897af/`; locally verified for document_structure audit dependencies only; external review pending.
  Timestamp: 2026-11-13

## STRUCT-03 manual replacement support (2026-11-13)

- [x] Conditional manual replacement validates accepted source on the locked SQL connection, preserves trusted source evidence, advances hierarchy version/epoch and rolls back failures. Eight SQL integrity methods / 28 matrix subcases and existing repository replacement regressions pass; no schema migration.
  Evidence: `/tmp/struct-fix-2c897af/`; unit locally verified, whole document_structure audit/external review pending.
  Timestamp: 2026-11-13

## STRUCT-01 audit correction (2026-11-13)

- [x] STRUCT-01 support: Serialize latest read, target validation, owned-field merge and save.
  Evidence: `test_atomic_hierarchy_artifacts.py`: 18/18 pass, both baseline concurrency cases fail. Existing 535 executions: 529 pass/6 opt-in skips/0 failures/0 errors; original two task-layout fixture errors corrected without weakening assertions. `/tmp/struct-fix-2c897af/`. Unit locally verified; whole audit/external review pending.
  Timestamp: 2026-11-13

## Earlier lifecycle corrections

- [x] MAIN-01/05/06 follow-up: verify incarnation fences and explicit rename command identity.
  Evidence: `scripts/test_main_rename_audit.py` (90 file/real PostgreSQL HTTP cases, including six TCP cases) and the related 361-test regression run pass without skips; two final incarnation/byte-preservation checks also pass. Nine route/schema scripts pass after updating rename request fixtures. UI type/build, 21 controller groups, lifecycle service retry checks and 1280px/390px rename flows pass. Local evidence: `/tmp/audit-main-ac544288/`. External review pending; no deployment/push.
  Timestamp: 2026-11-11

- [x] MAIN-02 dependency: SQL-scoped rename coordination identity; no inactive file access.
  Evidence: `scripts/test_main_rename_audit.py` final 64 file/real PostgreSQL HTTP cases pass, including actual TCP routes, preflight conflicts, per-stage failures, recovery/retry, references/tombstones and late writers. Relevant regression run: 333 tests pass, no skips; upload streaming and logging included. Nine existing route/schema scripts pass; UI type/build and 21 controller groups pass. Private before/after logs: `/tmp/audit-main-0497d65/`. No deployment/push; external review pending.
  Timestamp: 2026-11-11

## Shared sentence translation (2026-11-09)

- [x] Load translation projections with bounded SQL selections and verify file/SQL parity.
  Owner: db. Status: Implemented and verified.
  Acceptance: Follow the shared sentence translation contract in section_tasks; preserve reads, compatibility and explicit generation boundaries.
  Evidence: 470 backend tests pass, including 35 shared file/PostgreSQL cases; actual API/React mode roundtrips at 1280/390, two backed-up real-source offline cases and type/build checks pass. No duplicate aggregate is persisted.
  Timestamp: 2026-11-09


## Language Learning Reading Mode Queue (2026-10-28)

**LLRN-07/08 implemented and verified; lifecycle delivered by LLRN-12 and runtime DI by LLRN-15.** [Shared dependency queue](../section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)；[canonical design](../section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)。本檔只持有 db 的唯一 checklist；完成狀態依下列實作及驗收證據。

### LLRN-07

- [x] LLRN-07: Preference persistence and explicit migration.
  Owner: db. Status: Implemented and verified; lifecycle and runtime DI delivered by LLRN-12/15.
  Depends on: LLRN-02.
  Deliverable: 實作 reading_preferences port 的 SQL adapter、workspace/book identity/revision 約束與 migration。
  Acceptance: 資料可跨重啟讀回；單人 scope 非多用戶 auth；namespace、rename/delete 跟既有 lifecycle 一致。Migration/rollback 明確，不在讀取或 import 時建表。
  Evidence: `postgres_reading_preferences_repository.py`、004 forward/explicit destructive rollback migration、共用 `reading_preferences/commands.py`；36 項 disposable PostgreSQL tests 通過，包含 migration/reapply/rollback/backup restore、原 documents 保留、target-bounded reads、typed/file parity、scope/registry、CAS/replay、多程序首次競爭、rename/delete race、workspace lock、第二筆寫入及 deferred COMMIT 失敗、lost ack 與程序退出。連同原 file 28 項及其它相關回歸共 250 tests passed、無 skips；另 PostgreSQL server restart 後讀回/replay 通過。未部署使用者資料庫或接入 document lifecycle/API/UI。
  Deployment follow-up (2026-10-29): local 004/005 tables were missing. After verified backup/restore, the unchanged additive migrations were applied explicitly in one transaction. Preference/workspace/learning reads now return 200; all 12 existing-table fingerprints match, seven new tables stay empty on read. Startup/fresh-volume wiring corrected; evidence in `data/maintenance/preference-schema-20261029/` and owner design.
  Timestamp: 2026-10-29

### LLRN-08

- [x] LLRN-08: Learning artifact and operation persistence.
  Owner: db. Status: Implemented and verified; lifecycle/orchestration/runtime integration delivered by LLRN-12/13/15, API/lifespan delivered by LLRN-16, UI pending.
  Depends on: LLRN-05, LLRN-06, LLRN-07 (SQL preference schema/transaction coordination).
  Deliverable: 落實 typed artifact payload、sentence resource 與 operation claim/commit 的 SQL 儲存、索引、唯一約束和 migration；物理 schema 在本任務具體化。
  Acceptance: 不為每語言/等級建表，不把全書結果塞進單一巨大 JSON；短交易取得生成權，LLM 在交易外，提交再核對 source/claim/result revision；同 key 原子替換並保留其它 cache。
  Evidence: `postgres_learning_repository.py`、`learning_rows.py`、005 forward/rollback migrations、共用 `learning_repository_behavior.py` 與兩個 owner 的 caller-owned transaction helpers。47 PostgreSQL 專測通過；連同回歸共 279 個不同 tests 有通過證據、無 skips。涵蓋六程序 claim/四程序 dispatch、同/不同 key、row-lock/source/settings races、MVCC reads、stale worker/fence、partial/empty hints、receipt/checkpoint/final rollback、lost ack、三階段 COMMIT 前後程序中斷、bounded queries、file parity、migration/backup restore/constraints。另 PostgreSQL server restart 保存 result/running operation/replay 通過。全來源物理失效、rename 協調與 runtime/API/UI 待後續任務；未部署使用者資料庫。
  Deployment follow-up (2026-10-29): local 004/005 tables were missing. After verified backup/restore, the unchanged additive migrations were applied explicitly in one transaction. Preference/workspace/learning reads now return 200; all 12 existing-table fingerprints match, seven new tables stay empty on read. Startup/fresh-volume wiring corrected; evidence in `data/maintenance/preference-schema-20261029/` and owner design.
  Timestamp: 2026-10-29

## Independent Smart Cleanup Backlog (2026-10-23)

Owned tasks 1/1. [Shared order](../document_structure/module-checklist.md#independent-smart-cleanup-backlog-2026-10-23).

- [x] SCLEAN-04: Implement content-only cleanup commit with file/PostgreSQL parity.
  Priority: P0. Depends on: SCLEAN-01/03. Owner: db; document_structure owns repository port/file adapter support.
  Acceptance: Under the existing mutation boundary, atomically recheck source/hierarchy/revision and write overlays/audit/review/Undo/receipt, changed-only generated invalidation and valid layout stamp. Preserve hierarchy, labels, all IDs, structure_version, raw/page/profile, notes and manual edits. No-op/failure does not bump reading revision or invalidate outputs. Idempotent replay, supersession, late-writer guards and rollback; no LLM within transaction or hidden migration. Combined enhance continues to stage/commit once via shared primitives.
  Evidence required: Real disposable SQL and file tests for content-only/no-op/partial commits, concurrent cleanup/edit/reparse, lost acknowledgement, receipt-write rollback, note preservation, stable generated block IDs, five-level no-resurrection and Undo. Any necessary migration must be explicit and justified.
  Evidence: cleanup_commit.py shares baseline/evidence/view/policy checks, exact validator and minimal receipt handling across file/PostgreSQL ports. Both independent and combined paths reuse stage_validated_cleanup; shared transaction-local SQL writer keeps snapshots/generated metadata consistent. Content-only commit preserves source/hierarchy/notes/profile/IDs; no-op, replay, supersession, readiness stamp and unknown-ack handling are explicit. No schema migration or provider work in transactions.
  Validation: 22 file and 27 standalone SQL cases; total 216 local plus 114 isolated PostgreSQL/API/enhancement regressions pass. Three backed-up Common/OCR books exercise temporary file/SQL commit/reload/replay; Sample2 reviewed deletion and Undo pass with backups unchanged. Tested concurrent cleanup/manual/reparse, rollback after SQL writes and receipt writes, nonempty profile/note rows, late saves and five-level no-resurrection. No new live model call, production mutation, deployment or standalone HTTP/UI exposure.
  Timestamp: 2026-10-24

## Format-Neutral Extraction Backlog (2026-10-21)

Implemented; evidence and scope are recorded per item. Ordered design: [shared plan](../document_preparation/module-detailed-design.md#format-neutral-extraction-plan-2026-10-21).

- [x] EXTRACT-07: Integrate generic identities into atomic enhancement persistence.
  Depends on: EXTRACT-06.
  Acceptance: Normalize candidate/current identities and provenance whitelist; PostgreSQL/file readback, stale source/consent/concurrent writers, rollback and conditional cleanup tests; no implicit migration or table creation.
  Evidence: Normalized atomic source comparisons and generic whitelist; 75 existing PostgreSQL tests pass (two opt-in skips), plus two TXT migration/commit tests.
  Timestamp: 2026-10-21

## Conditional Enhancement Follow-up

- [x] ENH-REV-02: Implement atomic unchanged/title-only/structural persistence.
  Depends on: document_structure ENH-REV-01.
  Acceptance: No-op performs no version/hierarchy/cleanup write; title-only changes labels atomically with stable IDs/structure version and all interactions retained; structural changes reuse full replacement/cleanup. Revalidate baseline labels as well as source/hierarchy. Keep relational and snapshot labels consistent; no fake hard-reparse event for title edits, no partial reparse.
  Evidence: `postgres_structured_document_store.py`; `scripts/test_enhancement_conditional_commit.py` runs 43 disposable PostgreSQL tests (42 pass, one private-source opt-in skipped), covering all branches, label/snapshot readback, same-version title changes, concurrent label/artifact writers, rollback and delayed writes retaining latest labels. 20 comparator tests and manual-reparse repository boundary regression pass.
  Notes: Existing row fingerprint includes labels; no new migration required. Internal result now includes change_kind. Public outcome/consent/recovery integration remains ENH-REV-03/05; no production migration or paid LLM call performed.
  Timestamp: 2026-10-21

## Purpose

This checklist records completed documentation decisions and future implementation tasks for the documentation-only `db/` module.

It is used to:

- preserve DB-era identity and lifecycle decisions from maintainer grill-me review
- prevent future schema work from centering current Python-generated `unit_id`
- keep DB implementation work gated behind explicit future tasks
- synchronize DB planning status with `progress.md`

## Source Documents

- `Deep_Reflective_Reader/db/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/db/storage-contract-inventory.md`
- `Deep_Reflective_Reader/db/storage-contract-design.md`
- `Deep_Reflective_Reader/db/structured-document-jsonb-evaluation.md`
- `Deep_Reflective_Reader/db/structured-document-jsonb-evaluation-readiness.md`
- `Deep_Reflective_Reader/db/phase-1-schema-design.md`
- `Deep_Reflective_Reader/db/phase-1-sql-ddl-migration-plan.md`
- `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`
- `Deep_Reflective_Reader/db/phase-1-orm-model-mapping-plan.md`
- `Deep_Reflective_Reader/db/phase-1-repository-storage-interface-plan.md`
- `Deep_Reflective_Reader/db/phase-1-document-structure-storage-integration-plan.md`
- `Deep_Reflective_Reader/db/phase-1-raw-source-metadata-persistence-plan.md`
- `Deep_Reflective_Reader/db/phase-1-document-profile-persistence-plan.md`
- `Deep_Reflective_Reader/db/phase-1-migration-evaluation-fixtures-plan.md`
- `Deep_Reflective_Reader/db/phase-1-empty-database-ingestion-path-plan.md`
- `Deep_Reflective_Reader/db/phase-1-hard-reparse-transaction-plan.md`
- `Deep_Reflective_Reader/db/phase-1-parse-event-persistence-plan.md`
- `Deep_Reflective_Reader/db/phase-1-content-block-persistence-plan.md`
- `Deep_Reflective_Reader/db/phase-1-artifact-persistence-plan.md`
- `Deep_Reflective_Reader/db/phase-1-derived-row-validation-plan.md`
- `Deep_Reflective_Reader/db/phase-1-config-backend-integration-plan.md`
- `Deep_Reflective_Reader/db/phase-1-structured-document-jsonb-parity-snapshot-plan.md`
- `Deep_Reflective_Reader/db/phase-1-current-state-hierarchy-validation-test-plan.md`
- `Deep_Reflective_Reader/db/phase-1-db-parity-validation-fixtures-plan.md`
- `Deep_Reflective_Reader/db/phase-1-runtime-read-write-switch-plan.md`
- `Deep_Reflective_Reader/db/phase-1-db-failure-mode-rollback-plan.md`

## Rules

- Only completed documentation decisions are listed as checked.
- Future implementation work must remain unchecked until code, tests, and documentation evidence exist.
- This checklist does not authorize schema design, ORM work, migrations, repository interfaces, fixtures, or runtime behavior changes by itself.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Implement namespace-scoped permanent document deletion in PostgreSQL.
  Evidence: `postgres_structured_document_store.py`; `postgres_structured_document_artifact_repository.py`; Docker execution of `scripts/test_postgres_document_delete.py` on 2026-10-14.
  Notes: Transactional document deletion uses existing FK cascades for all owned rows including OCR pages, preserves other namespaces/documents, and returns false for missing retries. The regression uses a unique disposable schema.
  Timestamp: 2026-10-14

- [x] Capture DB-era identity strategy as documentation-only golden source.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (DB-Era Identity Strategy)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: DB-generated primary keys are the default internal identity; public/domain IDs are introduced only for concrete external stability needs; current Python-generated `unit_id` is reference/import evidence only.

- [x] Capture document-level `structure_version` policy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Structure Version Policy)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: `documents.current_structure_version` is authoritative; version starts at `1` on initial successful parse and advances monotonically on successful hard reparse.

- [x] Capture current-state-only hierarchy policy for early DB design.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Current-State-Only Hierarchy Model)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: No historical hierarchy snapshots, row aliases, staging hierarchy tables, candidate hierarchy states, promotion workflows, or per-row hierarchy versions in the first DB design.

- [x] Capture hard reparse transaction and cleanup policy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Hard Reparse Policy)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: Validate candidate first; in one transaction replace current hierarchy, advance version, explicitly delete all content blocks/artifacts for the document, write parse event, and commit.

- [x] Capture derived-resource provenance and validation policy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Content-Block Persistence Policy, Artifact Target Policy, Validation Semantics)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: Derived rows store `source_structure_version` for provenance and application-level defensive validation, not DB-enforced lifecycle constraints.

- [x] Capture minimal parse event provenance policy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Parse Event Provenance)`; maintainer-confirmed grill-me decisions in current architecture task.
  Notes: Required event types are `initial_parse` and `hard_reparse`; events are provenance only, not full audit/history or version authority.

- [x] Derive Phase 1 logical DB schema proposal from repository memory.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Logical DB Schema Proposal (Phase 1))`; `Deep_Reflective_Reader/db/storage-contract-design.md`; `Deep_Reflective_Reader/document_structure/module-detailed-design.md`; `Deep_Reflective_Reader/shared/module-detailed-design.md`; `Deep_Reflective_Reader/document_preparation/module-detailed-design.md`; `Deep_Reflective_Reader/config/module-detailed-design.md`; maintainer request for logical schema proposal in current architecture task.
  Notes: Documentation-only logical persistence model covering domains, entities, responsibilities, relationships, ownership boundaries, JSONB-vs-relational placement rationale, and open design questions; no SQL, DDL, ORM, repository interface, migration, fixtures, runtime behavior, or API changes.

- [x] Confirm optional `StructuredDocument` JSONB snapshot boundary for Phase 1.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (JSONB vs Relational Placement Rationale)`; maintainer clarification in current architecture task.
  Notes: Optional full `StructuredDocument` JSONB snapshot may exist only as a validation/parity/debug artifact; relational current hierarchy and `Document.current_structure_version` remain authoritative, and JSONB conflict is a validation failure rather than fallback or dual-authority behavior.

- [x] Confirm Phase 1 advisory profile snapshot placement and minimum metadata.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Logical DB Schema Proposal (Phase 1), ProfileSnapshot)`; maintainer clarification in current architecture task.
  Notes: Phase 1 includes `ProfileSnapshot` / `document_profiles` as a separate document-scoped logical entity linked to `Document`, storing profile payload, version metadata, generation/source metadata, optional language/script/title/author/source metadata, optional `source_structure_version`, and advisory diagnostics when produced. It remains advisory only and must not become hierarchy truth, parser authority, artifact availability authority, retrieval authority, or a mutator of chapters/sections/task units.

- [x] Confirm Phase 1 artifact payload grouping strategy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Logical DB Schema Proposal (Phase 1), Artifact)`; maintainer clarification in current architecture task.
  Notes: Phase 1 uses one common logical `Artifact` entity with `artifact_type`, target metadata, type-specific payload, and lifecycle/provenance metadata. It must not split into category-specific artifact tables in Phase 1; splitting can be reconsidered later only if schemas stabilize, type-specific constraints become important, query patterns require dedicated tables, or generic payload validation becomes insufficient.

- [x] Confirm Phase 1 public document identity requirement.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (DB-Era Identity Strategy, Logical DB Schema Proposal (Phase 1))`; maintainer clarification in current architecture task.
  Notes: There is no current explicit business requirement for a separate public document identity. `documents.id` is sufficient for the first DB-backed internal API and application use. Public document UUID/key/slug remains a future extensibility point only for concrete external stability requirements such as public sharing, external SDK/API, cross-system integration, permanent external references, or multi-tenant public URLs.

- [x] Confirm Phase 1 parse event retention policy.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Parse Event Provenance, Retention Policy)`; maintainer clarification in current architecture task.
  Notes: Parse events are retained for the lifetime of the document and deleted when the document is deleted. They remain document-scoped provenance only; Phase 1 does not keep parse events after document deletion as independent audit records and does not introduce archival, TTL, or compliance retention.

- [x] Confirm Phase 1 raw document storage boundary.
  Evidence: `Deep_Reflective_Reader/db/module-detailed-design.md (Logical DB Schema Proposal (Phase 1), RawSourceMetadata)`; maintainer clarification in current architecture task.
  Notes: Raw uploaded documents remain canonical user-owned file-backed source files for the first DB rollout. The DB stores only raw-source metadata such as `document_id`, source location/file path/object key, original filename, MIME type, file size, checksum/fingerprint when available, `uploaded_at`, and ownership scope when applicable. Raw bytes, future object storage, and DB-backed raw storage remain separate tracks.

- [x] Convert Phase 1 schema design into SQL/DDL migration plan.
  Evidence: `Deep_Reflective_Reader/db/phase-1-sql-ddl-migration-plan.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/module-detailed-design.md`.
  Notes: Documentation-only migration planning reference covering DDL work units, dependency order, foreign-key direction, delete/retention strategy, rollback expectations, validation gates, future migration file shape, and governance guardrails. It does not create executable SQL DDL, ORM models, repository interfaces, migration scripts, runtime behavior, fixtures, tests, API changes, or backend selection.

- [x] Define physical table, column, foreign-key, uniqueness, and index candidates for Phase 1.
  Evidence: `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/phase-1-sql-ddl-migration-plan.md`.
  Notes: Documentation-only candidate physical schema reference covering table names, column/type candidates, required/nullability candidates, foreign-key directions, uniqueness candidates, index candidates, delete behavior candidates, cross-table consistency rules, and governance guardrails. It does not create executable SQL DDL, ORM models, repository interfaces, migration scripts, runtime behavior, fixtures, tests, API changes, or backend selection.

- [x] Define ORM/model mapping plan for Phase 1 entities without making ORM classes parser authority.
  Evidence: `Deep_Reflective_Reader/db/phase-1-orm-model-mapping-plan.md`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only ORM/model mapping plan covering candidate ORM record classes, table mapping, relationship mapping, model responsibility boundaries, DTO/domain conversion boundaries, loading/session policy candidates, cascade/lifecycle boundaries, and validation responsibility split. It does not create executable ORM model code, SQL DDL, repository interfaces, migration scripts, runtime behavior, fixtures, tests, API changes, or backend selection.

- [x] Define DB repository/storage interfaces without making schema authority.
  Evidence: `Deep_Reflective_Reader/db/phase-1-repository-storage-interface-plan.md`; `Deep_Reflective_Reader/db/phase-1-orm-model-mapping-plan.md`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`.
  Notes: Documentation-only repository/storage interface plan covering candidate storage ports, ownership boundaries, pseudo-interface operations, transaction/unit-of-work boundary, DTO boundary candidates, schema authority guardrails, and runtime integration boundaries. It does not create Python repository interfaces, executable ORM model code, SQL DDL, migration scripts, runtime behavior, fixtures, tests, API changes, or backend selection.

- [x] Define document_structure storage integration plan for DB-backed hierarchy writes and reads.
  Evidence: `Deep_Reflective_Reader/db/phase-1-document-structure-storage-integration-plan.md`; `Deep_Reflective_Reader/db/phase-1-repository-storage-interface-plan.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only integration plan covering `document_structure` ownership, DB-backed initial hierarchy writes, current hierarchy reads, hard-reparse replacement, mapper/DTO boundaries, fail-fast behavior, file/DB coexistence, and governance guardrails. It does not create Python code, repository interfaces, executable ORM model code, SQL DDL, migration scripts, runtime behavior, fixtures, tests, API changes, or backend selection.

- [x] Define raw-source metadata persistence plan while keeping raw bytes file-backed/object-backed.
  Evidence: `Deep_Reflective_Reader/db/phase-1-raw-source-metadata-persistence-plan.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/module-detailed-design.md`.
  Notes: Documentation-only plan for DB metadata rows that reference file/object-backed raw sources without storing raw bytes or making source metadata parser authority. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, object storage integration, or backend selection.

- [x] Define advisory document_profile persistence plan without profile hierarchy authority.
  Evidence: `Deep_Reflective_Reader/db/phase-1-document-profile-persistence-plan.md`; `Deep_Reflective_Reader/profile/module-detailed-design.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only plan for document-scoped advisory profile snapshots, including metadata boundaries and profile non-authority rules. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, profile parser changes, or backend selection.

- [x] Define migration/evaluation fixtures that do not production-migrate existing JSON identity.
  Evidence: `Deep_Reflective_Reader/db/phase-1-migration-evaluation-fixtures-plan.md`; `Deep_Reflective_Reader/db/structured-document-jsonb-evaluation-readiness.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only fixture planning that treats existing JSON IDs as reference evidence only and focuses future validation on semantic hierarchy shape and ordering. It does not create fixtures, Python code, SQL DDL, ORM models, repository interfaces, migrations, tests, runtime behavior, API changes, or backend selection.

- [x] Define empty-database / new-document ingestion migration path before any existing JSON production migration.
  Evidence: `Deep_Reflective_Reader/db/phase-1-empty-database-ingestion-path-plan.md`; `Deep_Reflective_Reader/db/phase-1-document-structure-storage-integration-plan.md`; `Deep_Reflective_Reader/db/phase-1-raw-source-metadata-persistence-plan.md`.
  Notes: Documentation-only rollout plan that prioritizes new-document ingestion into an empty DB before production migration of existing JSON outputs. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define transaction-level hard reparse implementation plan.
  Evidence: `Deep_Reflective_Reader/db/phase-1-hard-reparse-transaction-plan.md`; `Deep_Reflective_Reader/db/phase-1-document-structure-storage-integration-plan.md`; `Deep_Reflective_Reader/db/module-detailed-design.md`.
  Notes: Documentation-only transaction plan for validated hard reparse replacement, document-level structure-version advance, derived-row deletion, and parse-event append. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define parse event persistence implementation plan.
  Evidence: `Deep_Reflective_Reader/db/phase-1-parse-event-persistence-plan.md`; `Deep_Reflective_Reader/db/module-detailed-design.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only plan for minimal `initial_parse` and `hard_reparse` provenance retained for document lifetime. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define content-block relational persistence implementation plan.
  Evidence: `Deep_Reflective_Reader/db/phase-1-content-block-persistence-plan.md`; `Deep_Reflective_Reader/shared/module-detailed-design.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only plan for lazy materialized content blocks linked to current task-unit hierarchy with application-level freshness validation. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define artifact relational persistence implementation plan.
  Evidence: `Deep_Reflective_Reader/db/phase-1-artifact-persistence-plan.md`; `Deep_Reflective_Reader/document_structure/module-detailed-design.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only plan for one common artifact entity with `artifact_type`, validated hierarchy-aware target metadata, type-specific payload, and provenance metadata. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, artifact generators, or backend selection.

- [x] Define application-level stale/invalid derived-row validation behavior.
  Evidence: `Deep_Reflective_Reader/db/phase-1-derived-row-validation-plan.md`; `Deep_Reflective_Reader/db/phase-1-content-block-persistence-plan.md`; `Deep_Reflective_Reader/db/phase-1-artifact-persistence-plan.md`.
  Notes: Documentation-only plan for validating derived-row freshness against `documents.current_structure_version` at the application layer. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define backend configuration integration with `config/`.
  Evidence: `Deep_Reflective_Reader/db/phase-1-config-backend-integration-plan.md`; `Deep_Reflective_Reader/config/module-detailed-design.md`; `Deep_Reflective_Reader/db/phase-1-repository-storage-interface-plan.md`.
  Notes: Documentation-only plan for future backend policy ownership in `config/` without enabling DB reads, DB writes, hidden dual-write behavior, or runtime fallback. It does not create Python code, config implementation, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Define optional `StructuredDocument` JSONB parity snapshot validation plan without runtime fallback authority.
  Evidence: `Deep_Reflective_Reader/db/phase-1-structured-document-jsonb-parity-snapshot-plan.md`; `Deep_Reflective_Reader/db/structured-document-jsonb-evaluation.md`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`.
  Notes: Documentation-only plan for optional JSONB parity/debug snapshots as validation evidence only, not runtime hierarchy authority or fallback. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, JSONB persistence, or backend selection.

- [x] Define validation tests for current-state-only hierarchy replacement.
  Evidence: `Deep_Reflective_Reader/db/phase-1-current-state-hierarchy-validation-test-plan.md`; `Deep_Reflective_Reader/db/phase-1-hard-reparse-transaction-plan.md`; `Deep_Reflective_Reader/db/phase-1-document-structure-storage-integration-plan.md`.
  Notes: Documentation-only future test plan for initial parse, current hierarchy reads, hard reparse replacement, derived-row deletion, and no JSONB fallback. It does not create tests, fixtures, Python code, SQL DDL, ORM models, repository interfaces, migrations, runtime behavior, API changes, or backend selection.

- [x] Define DB parity validation fixtures against file-backed `StructuredDocument` golden outputs.
  Evidence: `Deep_Reflective_Reader/db/phase-1-db-parity-validation-fixtures-plan.md`; `Deep_Reflective_Reader/db/structured-document-jsonb-evaluation-readiness.md`; `Deep_Reflective_Reader/db/phase-1-migration-evaluation-fixtures-plan.md`.
  Notes: Documentation-only fixture plan for future semantic parity checks between DB-backed relational hierarchy and file-backed golden outputs without making JSON IDs production identity. It does not create fixtures, tests, Python code, SQL DDL, ORM models, repository interfaces, migrations, runtime behavior, API changes, or backend selection.

- [x] Define runtime read/write switch plan behind explicit backend policy, without enabling it by default.
  Evidence: `Deep_Reflective_Reader/db/phase-1-runtime-read-write-switch-plan.md`; `Deep_Reflective_Reader/db/phase-1-config-backend-integration-plan.md`; `Deep_Reflective_Reader/config/module-detailed-design.md`.
  Notes: Documentation-only plan for future explicit, observable, reversible backend read/write policy. It does not enable DB runtime reads, DB runtime writes, hidden dual writes, silent fallback, Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, API changes, or backend selection.

- [x] Define rollback and failure-mode behavior for failed initial parse, failed hard reparse, and failed derived-resource cleanup.
  Evidence: `Deep_Reflective_Reader/db/phase-1-db-failure-mode-rollback-plan.md`; `Deep_Reflective_Reader/db/phase-1-hard-reparse-transaction-plan.md`; `Deep_Reflective_Reader/db/module-detailed-design.md`.
  Notes: Documentation-only failure-mode plan covering initial parse failure, hard reparse validation failure, hard reparse transaction failure, and derived cleanup failure. It does not create Python code, SQL DDL, ORM models, repository interfaces, migrations, fixtures, tests, runtime behavior, API changes, or backend selection.

- [x] Implement Phase 1 core DB hierarchy persistence slice for new-document isolated validation.
  Evidence: `Deep_Reflective_Reader/db/sqlite_validation/phase_1_core_hierarchy_schema.sql`; `Deep_Reflective_Reader/db/phase_1_core_schema.py`; `Deep_Reflective_Reader/db/sqlite_core_document_store.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_core_hierarchy_persistence.py`.
  Notes: Keeps the executable SQLite schema under `db/sqlite_validation/` for isolated local validation. The validation slice covers schema application, accepted hierarchy write, required namespace/document-name identity, DB-generated identity readback, raw-source metadata readback, no `documents.raw_text`, and initial parse provenance validation. It does not enable production runtime DB reads/writes, profile persistence, content-block persistence, artifact persistence, JSONB runtime fallback, public/domain IDs, existing JSON production migration, or backend selection.

- [x] Complete PostgreSQL Phase 1 DDL surface for remaining schema entities.
  Evidence: `Deep_Reflective_Reader/db/migrations/001_phase_1_core_hierarchy.sql`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`.
  Notes: Extends the PostgreSQL-targeted migration shape beyond the core hierarchy subset to include `document_profile`, `content_blocks`, `artifacts`, and optional `structured_document_snapshots`, while preserving raw-source metadata-only storage, one common artifact table, application-level polymorphic artifact target validation, and no runtime backend switch.

- [x] Enforce same-document parent consistency for PostgreSQL hierarchy and content-block rows.
  Evidence: `Deep_Reflective_Reader/db/migrations/001_phase_1_core_hierarchy.sql`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_relational_consistency_smoke.py`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`; `Deep_Reflective_Reader/db/phase-1-sql-ddl-migration-plan.md`.
  Notes: Adds parent-side `unique(id, document_id)` constraints and composite foreign keys for `sections(chapter_id, document_id)`, `task_units(section_id, document_id)`, and `content_blocks(task_unit_id, document_id)` so duplicated child `document_id` values cannot disagree with static parent ownership. Artifact polymorphic target validation remains application-level and no composite artifact target foreign keys were added.

- [x] Enforce PostgreSQL parse_event event-specific row-shape constraints.
  Evidence: `Deep_Reflective_Reader/db/migrations/001_phase_1_core_hierarchy.sql`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_relational_consistency_smoke.py`; `Deep_Reflective_Reader/db/phase-1-parse-event-persistence-plan.md`; `Deep_Reflective_Reader/db/phase-1-hard-reparse-transaction-plan.md`.
  Notes: Adds named CHECK constraints for `initial_parse` and `hard_reparse` version semantics plus non-negative invalidation counts. The constraints validate parse-event provenance row shape only; `documents.current_structure_version` remains authoritative and no triggers, event sourcing, hierarchy history, or parse-event-driven version advancement were introduced.

- [x] Enforce conservative PostgreSQL numeric and span representation constraints.
  Evidence: `Deep_Reflective_Reader/db/migrations/001_phase_1_core_hierarchy.sql`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_relational_consistency_smoke.py`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`.
  Notes: Adds named CHECK constraints for non-negative hierarchy/content ordering, raw-source file size, section char offsets, and quote-span endpoints, plus ordered section and quote-span ranges. One-sided quote spans remain allowed because quote-span metadata is optional; the DB validates representation integrity only and does not infer, repair, or classify parser/content spans.

- [x] Define PostgreSQL `updated_at` ownership as application-managed.
  Evidence: `Deep_Reflective_Reader/db/migrations/001_phase_1_core_hierarchy.sql`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_relational_consistency_smoke.py`; `Deep_Reflective_Reader/db/phase-1-schema-design.md`; `Deep_Reflective_Reader/db/phase-1-physical-schema-candidates.md`; `Deep_Reflective_Reader/db/phase-1-orm-model-mapping-plan.md`; `Deep_Reflective_Reader/db/phase-1-repository-storage-interface-plan.md`.
  Notes: Chooses application-managed timestamps for Phase 1. `documents.updated_at` keeps its insert default but must be explicitly set by document mutation statements. `artifacts.updated_at` remains nullable until the first explicit artifact mutation. No PostgreSQL timestamp trigger, lifecycle trigger, hidden ORM hook, or domain mutation trigger was introduced.

- [x] Implement Docker PostgreSQL structured document runtime read/write switch for new documents.
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/config/app_DI_config.py`; `Deep_Reflective_Reader/config/container.py`; `Deep_Reflective_Reader/document_preparation/document_preparation_pipeline.py`; `docker-compose.yml`; Docker smoke validation against `documents`, `chapters`, `sections`, `task_units`, and `structured_document_snapshots`; `python -m py_compile`; `Deep_Reflective_Reader/scripts/test_db_phase_1_core_hierarchy_persistence.py`; `Deep_Reflective_Reader/scripts/test_db_phase_1_postgresql_migration_shape.py`.
  Notes: Adds an explicit `file` / `postgres` structured storage backend switch, with Docker defaulting to PostgreSQL and local runtime defaulting to file storage. PostgreSQL writes current hierarchy rows and reads runtime hierarchy from relational `documents -> chapters -> sections -> task_units` rows; optional `structured_document_snapshots` remain parity/debug evidence only, not runtime authority. Existing `data/structured` files are not production-migrated and remain outside this new-document DB path.

- [x] Fix PostgreSQL structured runtime read path for section-summary verification.
  Evidence: `Deep_Reflective_Reader/document_preparation/document_preparation_pipeline.py`; `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; `Deep_Reflective_Reader/scripts/test_postgres_structured_uri_prepare_and_load.py`; `Deep_Reflective_Reader/docs/postgres-structured-runtime-verification.txt`; Docker verification of `/documents/task-layout` returning HTTP 200 after the URI fix; Docker verification of `/documents/section-summary` for `Madame Bovary` runtime section id `2` returning HTTP 200.
  Notes: Preserves `postgres://structured/...` targets through the structured store abstraction instead of converting them through local filesystem `Path` handling, and makes PostgreSQL task-unit writes idempotent on `(section_id, task_unit_order)` to avoid duplicate-key failures during repeated or overlapping task-layout writes. The fix keeps relational hierarchy rows as runtime authority and does not introduce JSONB snapshot fallback.

- [x] Add PostgreSQL lightweight document list/search support
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/main.py`
  Notes: Adds `list_documents(query, limit)` against active `documents` rows with namespace scoping and title/name filtering. The API remains read-only and no-heavy-payload; it does not alter hierarchy persistence, parser authority, or task-layout semantics.

- [x] Fix PostgreSQL hard reparse replacement and task-layout id alignment.
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; Docker verification of `/documents/reparse-structure` for `Madame Bovary` with `parser_mode=llm_enhanced` returning HTTP 200 and `section_count=29`; Docker verification of `/documents/task-layout` with `refresh_task_units=true` returning DB task-unit id `1364`; Docker verification of `/documents/Madame%20Bovary/task-units/1364/content?segmented=true` returning HTTP 200 with 8 content blocks.
  Notes: Existing-document parser replacement now clears current hierarchy and derived rows inside the PostgreSQL save transaction before inserting the accepted candidate hierarchy and writing a `hard_reparse` parse event. Repository task-layout/artifact saves preserve `current_structure_version`, and PostgreSQL task-layout refresh returns reloaded DB-generated task-unit ids that the content endpoint can resolve.

- [x] Persist PostgreSQL structured parse provenance for task-layout observability
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; live reparse validation for `Madame Bovary`; live `/documents/task-layout` validation showing `requested_parser_mode=llm_enhanced`, `effective_parser_mode=common`, `fallback_used=true`, `fallback_reason=abnormal_section_output`
  Notes: PostgreSQL document metadata stores `parse_provenance`, and parse events record the effective parser mode. This is provenance only; `documents.current_structure_version` remains hierarchy version authority.

- [x] Persist OCR run pages through PostgreSQL cursor batching
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; container `/documents/prepare` verification for `國富論lite`; PostgreSQL verification showing one completed `ocr_runs` row and three `ocr_pages` rows for `國富論lite`.
  Notes: OCR run persistence now uses cursor-level `executemany`, avoiding the previous psycopg connection-method failure. OCR text and pages are persisted as OCR provenance/output only and do not become parser or hierarchy authority.

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

### Source-Preserving Enhancement (2026-10-19)

- [x] ENH-DB-01: Guard atomic enhancement replacement with confirmed source, structure and interaction revisions.
  Depends on: ENH-APP-01 and ENH-PREP-02; required before public structure-only activation.
  Scope: inventory relational and embedded interactions at all affected levels; coordinate writers/revisions and document single-flight; prevent candidate artifact resurrection; preserve source provenance.
  Acceptance: stale/concurrent writes and failed commits preserve prior state; successful replacement clears consented data atomically and increments version once; supported storage adapters pass equivalent tests or report explicit unavailability.
  Evidence: `commit_enhancement`, migration `003_interaction_version_guards.sql`, server-bound interaction versions; 22 live disposable-schema cases in `scripts/test_enhancement_postgres_preflight.py` passed, including delayed book insight through the real artifact store. Candidate, policy identity, orchestration and artifact-store/model regressions passed.
  Boundary: PREP-03 now accepts guarded public PostgreSQL execution and version-aware file-profile invalidation; file hierarchy enhancement stays unsupported. No user documents were changed and no production migration was run during acceptance.
  Timestamp: 2026-10-19

New future tasks for this module must be added here first as unchecked items:

- [ ] Production DB rollout still needs broader hard-reparse transaction implementation, relational artifact/content-block persistence beyond structured-document payload metadata, profile persistence wiring, existing JSON migration tooling if required, and broader API/path regression coverage.
- [x] Map reading interaction artifacts onto the common artifact entity
  Evidence: `Deep_Reflective_Reader/shared/common_artifact_model.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `python3 -m py_compile Deep_Reflective_Reader/shared/common_artifact_model.py Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`.
  Notes: `CommonArtifact` and `CommonArtifactTarget` provide one DTO shape for `analysis`, `quiz`, and `critical_thinking_session`, using `artifact_type` rather than category-specific tables or top-level serialization roots. The section_tasks adapter preserves hierarchy-aware target ids and keeps artifacts as derived interaction output; durable repository read/write wiring remains a later DB rollout task.
  Timestamp: 2026-10-08
- [x] Validate current-artifact semantics for analysis and quiz
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`.
  Notes: Analysis and quiz read paths return only the current persisted artifact for the target or a non-persisted `not_generated` artifact. Explicit generate reuses current artifacts unless `refresh=True`, persists only `completed` and `insufficient_content` artifacts, and leaves generation failures unpersisted. No historical artifact layer is introduced for the first version.
  Timestamp: 2026-10-08
- [ ] Validate critical-thinking session lifecycle against the common artifact model
  Evidence needed: generated question sessions persist before answers, answer/evaluation updates preserve recoverable states, and multiple sessions can attach to the same target.
  Notes: Statuses include question_generated, insufficient_content, answer_submitted, evaluation_failed, and completed.
  Timestamp: 2026-10-05
- [x] Preserve hard-reparse derived-resource cleanup for reading interaction artifacts
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_store.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/document_structure/structured_document_artifact_repository.py`; `Deep_Reflective_Reader/scripts/test_hard_reparse_reading_interaction_cleanup.py`; `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_hard_reparse_reading_interaction_cleanup.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`.
  Notes: PostgreSQL hard reparse already deletes current `artifacts` and `content_blocks` with hierarchy rows inside the replacement transaction. The repository wrapper now also sanitizes accepted replacement structured payloads so stale analysis/quiz/critical-thinking artifacts and referenced-artifact metadata are not reinserted from copied document/chapter/section/task-unit task artifacts.
  Timestamp: 2026-10-08
- [ ] Add referenced-artifact metadata for higher-level interaction artifacts
  Evidence needed: artifact persistence can record referenced lower-level artifact ids, artifact types, target levels, artifact context mode, coverage counts, and deduplication/abstraction hint flags.
  Notes: References are derived interaction memory, not hierarchy/source truth.
  Timestamp: 2026-10-05
- [ ] Validate hard-reparse cleanup for artifact reference relationships
  Evidence needed: generated artifacts and any referenced-artifact relationships are deleted or invalidated when the source hierarchy is replaced.
  Notes: No orphan-preserving history layer is required for the first version.
  Timestamp: 2026-10-05
- [x] Fix PostgreSQL manual_structure hard-reparse replacement path for existing documents
  Evidence: `Deep_Reflective_Reader/document_structure/document_artifact_repository.py`; `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `.venv` validation of manual structure commit source evidence tests; `.venv` validation of manual structure route tests; `.venv` `py_compile` for changed Python files.
  Notes: The fix adds an explicit parser-level `save_reparsed_document(...)` boundary. PostgreSQL manual reparse now routes to `replace_existing_hierarchy=True`, which uses the existing transactional hierarchy/derived-row replacement behavior in `PostgresStructuredDocumentStore.save(...)`. This preserves current-state-only hierarchy storage and does not introduce row-level structure versions, staging hierarchy tables, root `sections[]`, `structure_nodes`, or JSONB snapshot fallback. Full duplicate `chapter_order` regression coverage remains tracked separately below.
- [x] Preserve non-replacement PostgreSQL artifact/task-layout save semantics while adding manual replacement
  Evidence: `Deep_Reflective_Reader/db/postgres_structured_document_artifact_repository.py`; `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_repository_boundary.py`; `.venv` validation of PostgreSQL manual reparse repository boundary regression; `.venv` `py_compile` for the new regression script.
  Notes: Regression verifies generic PostgreSQL `save_document(...)` still calls the store with `replace_existing_hierarchy=False`, while manual/parser-level `save_reparsed_document(...)` calls the store with `replace_existing_hierarchy=True`. This guards against converting ordinary interaction writes into hidden hard reparse mutations. Full live duplicate `chapter_order` PostgreSQL integration coverage remains tracked separately below.
- [x] Add PostgreSQL regression coverage for manual_structure duplicate chapter_order failure
  Evidence: `Deep_Reflective_Reader/scripts/test_postgres_manual_reparse_duplicate_chapter_order.py`; rebuilt Docker API container validation with `docker compose exec -T api python scripts/test_postgres_manual_reparse_duplicate_chapter_order.py`; container `py_compile` for the new and related regression scripts.
  Notes: Regression creates an existing PostgreSQL document with current chapter rows at `chapter_order=0` and `1`, commits a manual-style replacement draft whose first chapter also has order `0`, verifies the replacement succeeds without `uq_chapters_document_order`, verifies old chapter rows are removed, verifies `current_structure_version` advances with `initial_parse` + `hard_reparse` events, and verifies a forced replacement failure rolls back without partial hierarchy rows or a stray `hard_reparse` event.

After implementation, the task owner must update this checklist and mark the task as completed:

- [x] <completed task>

No DB coding task should be considered complete unless the corresponding module checklist item is updated.

## Maintenance Notes

- This checklist is module memory for DB planning.
- It does not replace `proposal.md`, `high-level-design.md`, or storage contract documents.
- It does not replace future tests or schema validation evidence.
- It intentionally keeps implementation tasks unchecked until implemented.

## RECOVERY-01 backup identity restoration

- [ ] Review restored PostgreSQL identity and explicit repository port; retain the
  unresolved file implementation gap. Memory controls/static wiring do not close
  real storage, deletion or integration acceptance. Evidence: recovery record and
  `/tmp/deep-reader-recovery-final-20261129/`; selected70/70, exit0, wall2.18s.
  Timestamp: 2026-11-29


## WINTER-INTEGRATION (2026-12-02, pending review)

- [ ] Integrate the EPUB increment under current owner contracts.
  Carry the partner EPUB suffix handling into existing namespaced resolution, including the five-character suffix. Verify only synthetic schema-shaped rows through a mocked connection; no SQL engine, database migration or persistence acceptance.
  Partner entries dated 2026-12-01 are source-branch history, not acceptance of this merge.
Timestamp: 2026-12-02

WINTER-INTEGRATION evidence: 48 EPUB + 131 disjoint adjacent nodes pass;
UI 4 pure + 4 mounted scenarios pass. See owner design and preserved raw logs.
Integration remains unchecked pending exact-SHA external review; historical
partner checkmarks do not approve this candidate or real storage/models/deployment.
Timestamp: 2026-12-02
