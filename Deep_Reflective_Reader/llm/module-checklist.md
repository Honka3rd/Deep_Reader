# llm Checklist

## RETRIEVAL-03 support (2026-11-19)

- [x] Align ordinary output allowance and retrieval budgeting (llm ownership).
  Acceptance: Public provider contract, target-preserving resolver, cold/warm endpoint and capacity regressions in the affected owner.
  Evidence: `/tmp/retrieval-unit3-51813cd/report.txt`; new 10/10, cumulative 188/188 zero skips; original external red/green and bounded immutable-book controls.
  Status: Locally verified supporting integration; external review pending.
  Timestamp: 2026-11-19


## LLM-01 (2026-11-18)

- [x] Reject incomplete or unavailable completion before successful publication.
  Evidence: `/tmp/llm-01-fb7f9dc/report.txt`; external provider/QA 5/5 and file
  summary 2/2 red-to-green; new 13/13; scoped regression 82/82, zero skips.
  Two immutable books: 24 bounded deterministic SDK flows, preserved hashes.
  Status: Locally verified; cumulative exact-SHA external review pending.
  Timestamp: 2026-11-19


- [x] LLM-02: Reject retired nano configuration before external dispatch.
  Evidence: `/tmp/llm-fix-fb7f9dc/report.txt`; official status verified 2026-11-19;
  external 2 failures -> 4/4, new admission 15 failed assertions -> 7/7.
  Canonical/enum/alias, real DI, other models, history/offline mapping preserved.
  Status: Locally verified; cumulative 105/105, zero skips; external review pending.
  Timestamp: 2026-11-19

## Offline Preflight Follow-up (2026-10-24)

Shared WAIT track: 5/5 implemented and accepted (100%); backend 4/4, UI 1/1.
WAIT-01..05 have evidence in their owner checklists. Existing SCLEAN
completion remains historical scoped evidence. Runtime deployment is not claimed.
Timestamp: 2026-10-24
Design: [incident and contract](module-detailed-design.md#offline-preflight-follow-up-2026-10-24).
Checkboxes live only with their owners; this table is the execution index.

| Order | Task | Owner | Scope | Dependency |
| --- | --- | --- | --- | --- |
| 1 | WAIT-01 | [UI](../../Deep_Reader_UI/module-checklist.md#request-wait-policy-follow-up-2026-10-24) | Remove frontend fixed request deadlines, retain lifecycle/recovery | None |
| 2 | WAIT-02 | llm | Shared offline-only token counting | None |
| 3 | WAIT-03 | [scripts](../scripts/module-checklist.md#offline-preflight-follow-up-2026-10-24) | Package/verify tokenizer assets in image and local setup | WAIT-02 |
| 4 | WAIT-04 | [app](../app/module-checklist.md#offline-preflight-follow-up-2026-10-24) | Correlated preflight stage/outcome timings | WAIT-02 |
| 5 | WAIT-05 | [scripts](../scripts/module-checklist.md#offline-preflight-follow-up-2026-10-24) | Cold/offline/real-book and browser acceptance | WAIT-01..04 |

- [x] WAIT-02: Make shared token counting offline-only with explicit safe fallback.
  Priority: P0. Owner: llm; document_structure supports existing budget/fingerprint consumers.
  Acceptance: Verified model-matched local encoding only; no request/import-time download, wrong-encoding fallback, zero-count acceptance or prompt truncation. Missing/corrupt/unsupported assets return unavailable promptly; existing labelled conservative capacity decision remains fail-closed where necessary. Preflight/dispatch identity changes require fresh consent. Add private-data-safe local initialization/count timings.
  Evidence required: Network-denied cold/warm/missing/corrupt/unsupported/concurrent initialization tests; special-token text and full prompt/schema accounting; unchanged model limits/output reserve; zero completion calls and prompt/source-free logs. Tests accompany this task rather than wait for final acceptance.
  Evidence: offline_token_counter owns the five-model/o200k manifest, hash/size-verified local reads, pinned public Encoding recipe and synchronized shared successful cache. OpenAILLMProvider delegates without registry download. Missing/corrupt/mismatched/unavailable paths return None, preserving the labelled conservative budget fallback. Internal recipe/hash/library identity flows through SemanticPlanProvider into existing split/cleanup consent fingerprints, without new API exposure or changed capacity policy. Safe stage durations distinguish verification, initialization and counting.
  Validation: 129 tests pass, including 13 new counter cases and opt-in verified real-asset/immutable-book checks. Fresh processes with denied network and empty temporary cache, warm/concurrent counts, missing/corrupt/unreadable assets, absent dependency, unsupported mapping, special-token/multilingual parity, full schema accounting and changed identity/fallback refusal pass. Madame Bovary/Red Roulette complete accepted-text counting preserves manifest hashes; zero model calls. No production mutation/deployment; default asset packaging remains WAIT-03, app spans WAIT-04 and full incident-book/container acceptance WAIT-05.
  Timestamp: 2026-10-24

## Full-Source Enhancement Follow-up

- [x] FULL-01: Separate verified context/input/output capacity and migrate budget consumers.
  Acceptance: Preserve verified gpt-4.1-mini context=1047576/output=32768; label current effective output=3276 as policy. Add explicit context-window versus optional input-only semantics, audit all legacy max_input_tokens consumers, avoid double output reservation, match tokenizer identity and fail closed on unavailable capacity. Verify other models independently before migrating their constants.
  Evidence needed: Official source recorded in design; capability/config/normalizer boundary tests and migration compatibility tests. No provider switch or assumed account quota.
  Delivery: Explicit context/input/output fields, shared input ceiling and QA combined-budget adapter; all in-repository consumers/fixtures audited and migrated. Provider, retrieval and planner logs distinguish limits; planner budget v2 retains fail-closed behavior. Other model entries independently verified against official pages linked in design.
  Validation: 66 unittest cases including 9 new capacity cases and 10 standalone regression scripts passed; git diff --check passed. No paid LLM or deployment. Full-source assembly and frontend preflight remain FULL-02..05.
  Timestamp: 2026-10-20

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `llm` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/llm/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/llm/`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Defines LLM provider abstraction contract for completion and capability reporting.
  Evidence: `Deep_Reflective_Reader/llm/llm_provider.py; Deep_Reflective_Reader/llm/module-detailed-design.md (Key Files)`
  Notes: Shared provider contract is used across multiple modules.

- [x] Implements OpenAI-backed provider with model-capability mapping and endpoint routing.
  Evidence: `Deep_Reflective_Reader/llm/openai_llm_provider.py; Deep_Reflective_Reader/llm/module-detailed-design.md (Main Responsibilities)`
  Notes: Provider selects responses vs chat-completions based on model capabilities.

- [x] Implements capability-aware prompt text normalization fallback helper.
  Evidence: `Deep_Reflective_Reader/llm/llm_provider.py; Deep_Reflective_Reader/llm/module-detailed-design.md (Main Flows)`
  Notes: Normalization computes safe excerpts with fallback when capabilities unavailable.

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

New future tasks for this module must be added here first as unchecked items:

- [ ] Expose model capability metadata for reading interaction context gating
  Evidence needed: interaction orchestration can determine full-target versus compact-context mode using provider capability metadata.
  Notes: Provider remains a capability/completion boundary, not a target resolver or artifact owner.
  Timestamp: 2026-10-05
- [ ] Preserve provider boundary during structured interaction generation
  Evidence needed: provider returns completion output while strict JSON validation, artifact persistence, and permission/cost gating stay outside `llm/`.
  Notes: This keeps LLM integration reusable across analysis, quiz, and critical-thinking flows.
  Timestamp: 2026-10-05

After implementation, the task owner must update this checklist and mark the task as completed:

- [x] <completed task>

No coding task should be considered complete unless the corresponding module checklist is updated.

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.

- [ ] PREP-RELIABILITY: Preparation single-attempt completion.
  Implemented narrow operation reusing the existing no-retry SDK adapter; ordinary
  completion policy unchanged. Combined selection 44 passed / pytest 2.59s /
  wall 3.43s / exit 0, including SDK timeout/client cleanup and both API modes.
  Evidence: /tmp/deep-reader-prepare-fix-20261201-w5aUHr/.
  Pending external review; no live network/model or deployment acceptance.
  Timestamp: 2026-12-01

- [ ] LLM-REGISTRY-01: two-field snapshot, explicit lazy registry/resolver and OpenAI compatibility (unit 1).
  Final synthetic-key/fake-builder and mocked-SDK selection: 33 new + 3 adjacent
  cases passed, pytest 1.89s / wall 2.70s, exit 0, zero skip/xfail. No remote calls.
  Evidence: /tmp/deep-reader-llm-registry-unit1-20261202/.
  Gemini production adapter, application/startup/embedding/provenance wiring are
  deferred to unit 2; this item remains pending exact-SHA external review.
  Timestamp: 2026-12-02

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

- [x] LLM-U2-R1: preserve explicit same-container resource reinitialization and retained consumers.
  Plan: closed calls still reject; explicit Resource start opens a fresh lazy adapter
  lifetime under the original snapshot; shutdown remains idempotent and ordered.
  Evidence: R1 red 2 failed / 4 passed; corrected selection72/72, pytest4.51s /
  process5.60s, exit0, no skip/xfail. Closed periods, retained consumers, lazy
  repeated lifetimes and exactly-once closure covered with memory providers.
  Previously pending exact-SHA external review; no real model/DB/deployment acceptance.
  Approved code SHA: `c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8` (2026-12-02).
  Evidence: user-confirmed exact-SHA external approval and existing 80 lightweight
  controls; no rerun in this documentation-only closeout. This closes only this
  implemented boundary, not real-model, full-pipeline, storage or deployment acceptance.
Timestamp: 2026-12-02

- [ ] WINTER-INTEGRATION: selected-provider EPUB image capability and bounded integration review.
  Preserve two-field settings, lazy/lifetime contracts, once-only completion admission
  and OpenAI rejection before dispatch; synthetic native/router/cache/UI and actual
  SDK mocked-transport evidence required. No real-model or deployment acceptance.
Timestamp: 2026-12-02

WINTER-INTEGRATION evidence: 48 EPUB + 131 disjoint adjacent nodes pass;
UI 4 pure + 4 mounted scenarios pass. See owner design and preserved raw logs.
Integration remains unchecked pending exact-SHA external review; historical
partner checkmarks do not approve this candidate or real storage/models/deployment.
Timestamp: 2026-12-02


- [ ] EPUB-CAPABILITY-01: provider-neutral EPUB modes and local capability boundary.
  Implement owner design; preserve legacy records, source/cache/lifetime and zero
  implicit dispatch. Synthetic/memory and scoped UI evidence required; external review pending.
  Evidence: backend82/82; UI pure6/6 and mounted7/7; type/build pass.
  /tmp/deep-reader-epub-capability-20261202/ retains failures, commands and bounds.
  This is mock/local contract evidence, not real model/storage/deployment approval.
Timestamp: 2026-12-02
