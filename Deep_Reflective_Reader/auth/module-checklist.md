# auth Checklist

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `auth` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/auth/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/auth/`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Defines abstract API key contract via `APIKeyProvider`.
  Evidence: `Deep_Reflective_Reader/auth/api_key_provider.py; Deep_Reflective_Reader/auth/module-detailed-design.md (Key Files)`
  Notes: LLM and embedding providers depend on this abstraction.

- [x] Provides environment-backed OpenAI API key loader via `OpenAIAPIKeyProvider`.
  Evidence: `Deep_Reflective_Reader/auth/openai_api_key_provider.py; Deep_Reflective_Reader/auth/module-detailed-design.md (Completed Responsibilities)`
  Notes: Provider resolves `OPENAI_API_KEY` and exposes `get()`.

- [x] Uses fail-fast initialization when API key is missing.
  Evidence: `Deep_Reflective_Reader/auth/openai_api_key_provider.py; Deep_Reflective_Reader/auth/module-detailed-design.md (Current Risks)`
  Notes: RuntimeError is raised at provider initialization boundary.

- [x] AUTH-01: Trim the selected environment value before rejecting missing, empty or whitespace-only keys; preserve source selection, snapshots, safe errors and lazy DI reads.
  Evidence: `auth/openai_api_key_provider.py`; `scripts/test_auth_api_key_provider.py` (7 tests); combined with existing `test_learning_container_wiring.WiringBoundaryTests`, `FileCompositionTests` and `test_learning_provider_once`: 31 passed, zero skips. Before the fix, the same auth suite reports 9 failing whitespace subcases; after the fix all pass.
  Notes: Provider initialization is distinct from application startup; no new eager validation.
  Timestamp: 2026-11-13

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

New future tasks for this module must be added here first as unchecked items:

- [ ] <future task>

After implementation, the task owner must update this checklist and mark the task as completed:

- [x] <completed task>

No coding task should be considered complete unless the corresponding module checklist is updated.

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.

- [x] LLM-REGISTRY-02: selected-provider application/startup integration and embedding isolation.
  Original plan (historical): fixed JSON, formal DI/services and mocked SDK transports; no remote models,
  real database or deployment. Gemini SDK compatibility and dispatch admission must
  be verified, not replaced by fake-provider evidence. Originally pending exact-SHA review; approval recorded below.
  Approved code SHA: `c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8` (2026-12-02).
  Evidence: user-confirmed exact-SHA external approval and existing 80 lightweight
  controls; no rerun in this documentation-only closeout. This closes only this
  implemented boundary, not real-model, full-pipeline, storage or deployment acceptance.
Timestamp: 2026-12-02

- [x] LLM-REGISTRY-02 implementation and bounded evidence accepted for the code-review scope.
  Notes: Two-field configuration/selected adapter wiring implemented; related mock/AST
  evidence recorded in this owner design and /tmp/deep-reader-llm-unit2-20261202/.
  No live model, database, deployment or full pipeline acceptance; previous failures retained.
  Approved code SHA: `c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8` (2026-12-02).
  Evidence: user-confirmed exact-SHA external approval and existing 80 lightweight
  controls; no rerun in this documentation-only closeout. This closes only this
  implemented boundary, not real-model, full-pipeline, storage or deployment acceptance.
Timestamp: 2026-12-02
