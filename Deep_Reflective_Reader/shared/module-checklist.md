# shared Checklist

## EPUB logical suffix guard (2026-12-01)

Source-branch history from c6203b65; retained as historical evidence only.
The WINTER-INTEGRATION section supersedes its settings and acceptance claims.


- [x] EPUB-03: Reject empty or dot-only stems before `.epub` in `document_name` while preserving valid `.epub` titles.
  Acceptance: `".epub"`, `"..epub"` and `" .epub"` reject; Unicode/spaced `.epub` names pass.
  Evidence: `shared/document_name.py`; verified in `scripts/test_epub_loader_and_gemini_vision.py`.
  Timestamp: 2026-12-01

## TASK-05 supporting contract (2026-11-15)

- [x] TASK-05: Validate legacy summary/quiz outputs without masking corruption or losing valid prior artifacts.
  Acceptance: Strict complete-result validation, compatible read-only caches, actual file/SQL HTTP and retained source guards.
  Evidence: New file/real SQL HTTP suite 22/22 (original 18-method red subset: 133 failed assertions, zero errors/skips); external five observational cases satisfy desired assertions after absence-safe diagnostic adaptation. Adjacent suites 114/114 after one fixture setup correction; TASK-04 20/20, prior focused 229 pass/one skip, app 529 pass/six skips, translation/storage 404/404. Two full immutable backups hash-verified; bounded first-2000-character section/chapter HTTP on both stores preserves valid outputs on rejected refresh. `/tmp/task05-fix-3f85191/report.txt`. Local verification only; exact-SHA external section_tasks review required.
  Timestamp: 2026-11-15

## Vocabulary filtering and completion observation (2026-11-09)

- [x] Add backward-compatible vocabulary assessment DTOs.
  Owner: shared. Status: Implemented and verified.
  Acceptance: Immutable counts/reasons validate aggregate and accepted-item consistency; legacy missing assessment remains unknown; aggregation does not invent legacy coverage.
  Evidence: DTO/hints tests and legacy codec digest/round-trip regression; downstream file/SQL save/reuse checks.
  Timestamp: 2026-11-09

## Language Learning Reading Mode Queue (2026-10-28)

**LLRN-03 implemented and verified; downstream integration pending.** [Shared dependency queue](../section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)；[canonical design](../section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)。本檔只持有 shared 的唯一 checklist；資料契約完成不代表完整模式已可用。

### LLRN-03

- [x] LLRN-03: Source-bound sentence and learning DTOs.
  Owner: shared. Status: Implemented and verified (pure DTO foundation).
  Depends on: None.
  Deliverable: 新增純資料契約：source binding、block 內 sentence ID/span、aligned translation、詞語提示與版本；保留現有 TaskUnit/content block 相容性。
  Acceptance: 句子不是 hierarchy/navigation 層；offset 明定 Unicode code-point、block-local 半開區間，附原文 hash/epoch；前端不以 UTF-16 直接重切來源。
  Evidence: `shared/learning_source.py`、`shared/learning_results.py`；`scripts/test_learning_contracts.py` 25 tests passed，覆蓋 exact Unicode projection、hash/epoch/ownership/reference、非法 span/alignment ID、hint source、strict serialization 與 legacy compatibility。既有 content-block 19 項及 common-artifact 6 項回歸通過。無新增 hierarchy level、source lookup、LLM/persistence/API/UI 行為。
  Timestamp: 2026-10-28

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `shared` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/shared/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/shared/`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Defines cross-module `TaskUnit` contract including parent identity and artifact payload fields.
  Evidence: `Deep_Reflective_Reader/shared/task_unit_model.py; Deep_Reflective_Reader/shared/module-detailed-design.md (Important Data Structures / Contracts)`
  Notes: Task unit serialization/deserialization contract is centralized.

- [x] Defines summary/quiz artifact schemas and document-level artifact container models.
  Evidence: `Deep_Reflective_Reader/shared/task_artifacts.py; Deep_Reflective_Reader/shared/module-detailed-design.md (Main Responsibilities)`
  Notes: Artifact metadata/version fields are part of shared contract.

- [x] Defines generic abstract result contract for service execution outputs.
  Evidence: `Deep_Reflective_Reader/shared/abstract_result.py; Deep_Reflective_Reader/shared/module-detailed-design.md (Key Files)`
  Notes: Success/failure payload structure is standardized.

- [x] Implements shared rich task-unit content block foundation with deterministic adapter behavior.
  Evidence: `Deep_Reflective_Reader/shared/task_unit_model.py; Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py; Deep_Reflective_Reader/shared/module-detailed-design.md (Rich Task-Unit Content Foundation and Future Direction)`
  Notes: Added `TaskUnitContentBlock`, deterministic block id builder (`<task_unit_id>:content:<index>`), and `TaskUnit.to_content_blocks()` adapter while preserving `TaskUnit.content: str`; task-layout/API/persistence behavior unchanged.

- [x] Stabilize TaskUnit rich content internal representation
  Evidence: `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`; `Deep_Reflective_Reader/shared/module-detailed-design.md (Rich Task-Unit Content Foundation and Future Direction)`
  Notes: Added additive `TaskUnit.content_blocks` field with post-init auto-stabilization from `content`; `TaskUnit.content` remains supported; `to_dict(include_content_blocks=True)` enables additive round-trip while default serialization remains compatibility-safe; no endpoint/task-layout/API/persistence migration changes in this slice.

- [x] Define shared content-block artifact target foundation
  Evidence: `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`; `Deep_Reflective_Reader/shared/module-detailed-design.md (Rich Task-Unit Content Foundation and Future Direction)`
  Notes: Added shared `ArtifactTargetLevel` + `ArtifactTargetRef` metadata model with supported levels (`document/chapter/section/task_unit/content_block`), plus additive `TaskUnitContentBlock.artifact_target_refs`; serialization/deserialization remains backward-compatible and keeps `artifact_ids` behavior unchanged; no artifact persistence/API/task-layout/repository changes.

- [x] Extract shared artifact target level contract into dedicated shared module
  Evidence: `Deep_Reflective_Reader/shared/artifact_target_model.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: Moved `ArtifactTargetLevel`/`ArtifactTargetRef` to `shared/artifact_target_model.py` as single source of truth; kept `shared.task_unit_model` import compatibility and aligned API schema to reuse the same enum contract.

- [x] Prepare shared segmentation design direction for future deterministic content-block generation
  Evidence: `Deep_Reflective_Reader/shared/module-detailed-design.md (Future Direction Note: Content Block Segmentation Design Preparation)`; `Deep_Reflective_Reader/shared/module-checklist.md`; `Deep_Reflective_Reader/progress.md`
  Notes: Documentation/design-preparation only; defined segmentation contract, deterministic id/source-hash/span policy direction, reparse-stability risk model, and compatibility staging from `content` to multi-block generation; no source code/tests/API/persistence/task-layout behavior changes.

- [x] Implement deterministic content block segmentation foundation
  Evidence: `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`; `Deep_Reflective_Reader/shared/module-detailed-design.md`; `Deep_Reflective_Reader/progress.md`
  Notes: Added explicit opt-in shared segmentation (`TaskUnit.segment_content_blocks()` / `segment_task_unit_content`) with deterministic paragraph-first + list-item-safe split rules, deterministic block ids (`<task_unit_id>:content:<index>`), advisory metadata (`source_hash`, `content_block_id`, `quote_span_start`, `quote_span_end`, `schema_version`), and idempotent behavior; preserved default `to_content_blocks()` compatibility, old payload support, and no endpoint/API/task-layout/persistence/retrieval/LLM changes.

- [x] Define common artifact entity DTO for reading interaction artifacts
  Evidence: `Deep_Reflective_Reader/shared/common_artifact_model.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `python3 -m py_compile Deep_Reflective_Reader/shared/common_artifact_model.py Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`.
  Notes: Adds `CommonArtifact` and `CommonArtifactTarget` as one shared DTO shape for `analysis`, `quiz`, and `critical_thinking_session` artifacts. The artifact category is stored in `artifact_type`; type-specific content stays in `payload`, provenance stays in `metadata`, hierarchy-aware target ids are preserved, and no category-specific artifact tables or category-specific top-level roots are introduced.
  Timestamp: 2026-10-08

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

New future tasks for this module must be added here first as unchecked items:

- [ ] Finalize content-block identity and artifact attachment semantics beyond shared foundation metadata
- [ ] Harden deterministic segmentation rules for heading/sentence/table-like structures beyond paragraph/list baseline
- [ ] Define reparse-resilient block-id/source-hash/span evolution strategy across segmentation-version changes
- [ ] Define promotion strategy from explicit opt-in segmentation to default multi-block behavior
- [ ] Define lazy content-block persistence boundary separate from StructuredDocument JSONB

After implementation, the task owner must update this checklist and mark the task as completed:

- [x] <completed task>

No coding task should be considered complete unless the corresponding module checklist is updated.

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.


## WINTER-INTEGRATION (2026-12-02, pending review)

- [ ] Integrate the EPUB increment under current owner contracts.
  Extend only the recognized EPUB suffix for name validation; retain safe Unicode/legacy punctuation, qualified identity, length, containment and empty-stem rejection.
  Partner entries dated 2026-12-01 are source-branch history, not acceptance of this merge.
Timestamp: 2026-12-02

WINTER-INTEGRATION evidence: 48 EPUB + 131 disjoint adjacent nodes pass;
UI 4 pure + 4 mounted scenarios pass. See owner design and preserved raw logs.
Integration remains unchecked pending exact-SHA external review; historical
partner checkmarks do not approve this candidate or real storage/models/deployment.
Timestamp: 2026-12-02
