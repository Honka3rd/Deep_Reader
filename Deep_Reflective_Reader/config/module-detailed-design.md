# config Detailed Design

## RETRIEVAL-04 compatible default QA budget (2026-11-19, locally verified)

The default AppDIConfig combined retrieval/local prompt-plus-output cap becomes
10,000 tokens. Keep gpt-4.1-mini, output target 500, actual ordinary allowance
3276 and context target 1500 unchanged. This leaves 6724 tokens before prompt and
context consumption; it does not increase the maximum evidence context or output.
Only the dataclass default changes. Explicit constructor/serialized caps, including
3200, remain authoritative and can fail safely without answer/session mutation.
Grouped budget and DI serialization must carry the selected value unchanged.

Acceptance: baseline red/green, formal HTTP cold/warm and explicit-cap controls,
scoped regressions and bounded immutable-book samples. External review remains
required; no deployment/push or next-module work.

Local evidence: `/tmp/retrieval-unit4-d698ab5/report.txt`. Original external
3-method runner: default cold/warm 2 failed subassertions -> 3/3 methods green.
New formal suite 5/5; explicit 3200 negative keeps zero answer/session mutation.
Scoped regression: 16 suites, 193/193 executions, zero skips, including actual
PostgreSQL; groups overlap and are not unique business scenarios.
Two complete immutable backups retain hashes; four bounded default-DI cold/warm
HTTP sample flows pass with output 3276, cap 10000, one answer per flow.
No live model, whole-book semantics, full main/TCP, UI or deployment acceptance.
Unit 4 evidence is retained; RETRIEVAL-05 is now locally verified in the
context/app/retrieval contracts. Cumulative exact-SHA external review remains pending.

## RETRIEVAL-03 ordinary output reserve (2026-11-19, locally verified)

resolve_effective_token_budgets accepts an optional declared output allowance
separately from the configured output target. Preserve target diagnostics and
existing configured input/context caps and ratios. A declared allowance must be a
positive integer and cannot exceed a known model output maximum; reject invalid
values with a fixed safe error instead of clamping below actual dispatch. Absent
allowance retains legacy target/clamp fallback. combined_token_limit still adapts
to QA's downstream single output deduction; no new configuration or model policy.

Acceptance: near-limit red/green and cold/warm consistency, no automatic retry or
smaller provider allowance; bounded real-input copies and scoped regressions.
Cumulative external review required before deployment/push.


Local evidence: `/tmp/retrieval-unit3-51813cd/report.txt`. Original near-limit
reproduction 3 methods /1 failure -> 3/3 unchanged; configured reserve 500 -> 1638,
actual dispatched output remains 1638. Expanded Responses boundary exposed a
newline-count underestimate; final prompt admission now rejects that candidate
before answer dispatch/session update. New suite 10/10, cumulative 15 suites
188/188 executions, zero skips, including real PostgreSQL and verified offline
encoding. Two full immutable-book copies retain hashes; 8 bounded cold/warm QA
flows pass for both endpoints. Groups overlap earlier evidence, not unique cases.
3200 combined tokens cannot accommodate the 3276 Responses default output allowance;
this explicit setting fails safely, but using it as the default was a blocking
RETRIEVAL-04 regression, not successful default acceptance. The correction above
supersedes that default; explicit caps and provider output remain unchanged.
No live models, semantic/full-book QA, full server/TCP, UI or deployment acceptance.
All three retrieval units locally verified; cumulative exact-SHA external review
pending. No deployment, push or next-module work before that review.

## EPUB namespace extension support (2026-12-01, locally verified)

Source-branch history from c6203b65; retained as historical evidence only.
The WINTER-INTEGRATION section supersedes its settings and acceptance claims.


`StorageNamespaceHelper.DEFAULT_EXTENSIONS`, `FaissStorageConfig._NAMESPACE_EXTENSIONS` and `StructuredDocumentStorageConfig._NAMESPACE_EXTENSIONS` include `.epub` alongside `.pdf` and `.txt`, preserving distinct qualified identities, legacy stem resolution, destination conflict detection and pure read-only path checks.

## APP-02 raw source resolution support (2026-11-14, locally verified)

StorageNamespaceHelper owns a pure raw-source selection port: validate the logical
document name, choose exact qualified PDF/TXT entries, or require one supported raw
candidate for a legacy bare name. Extension spelling remains part of identity;
uppercase suffixes are supported without inventing lowercase fallback. Reuse the
existing stem/raw_names/path-boundary rules. Reject absent, ambiguous or external
symlink targets without touching directories or data. Return a validated source path;
accepted extraction evidence and publication source/lifecycle checks remain caller
responsibilities, not config policy. App uses this port at preflight and commit;
it never selects from persisted source_path. File backend capabilities are unchanged.

Validation: 14/14 app source-resolution methods include real file and SQL evidence,
qualified HTTP enhancement/cleanup commit and source-retarget rejection; existing
CONFIG identity/pure-read suite passes 35/35. The original external APP-02 assertion
and two immutable-book copy source-read checks pass. Full adjacent results and
eight private-source opt-in skips: `/tmp/app-fix-5b3291a3/unit-2-report.txt`.
Supporting integration only; full app review remains pending.

## PROFILE audit integration (2026-11-13)

PROFILE-01 supporting assembly: assemble profile publication guards with the existing
raw-root DocumentFileIdentity lifecycle owner, source-session verifier and active
structured store snapshot port. Construction is pure; lock acquisition occurs only in
explicit preparation publication/capture. This adds no runtime-read mutation and does
not select an inactive storage backend.

Validation: profile persistence 32/32 file/real SQL methods, original six assertions
6/6, PREP runtime 24/24, exact-index 10/10 and 142 related regressions pass.
Atomic artifact 18/18 and generated-source 23/23 preserve existing fences; config
35/35 passes with valid profile fixtures. No new module audit or deployment.
Evidence: `/tmp/profile-fix-fc1dd285/final-report.txt`; external review pending.

## CONFIG-03 destination conflicts (2026-11-12, implemented)

Upload and new rename commands share a pure destination-conflict predicate owned
by `StorageNamespaceHelper`. Consult exact identities in the active repository:
a qualified destination conflicts with both its exact identity and a stored bare
legacy stem. Thus `Legacy` plus `Legacy.pdf` prevents introducing `Legacy.txt`.
Independent qualified PDF/TXT documents without a bare owner remain supported.
Existing raw destinations also conflict; a bare destination must not adopt any
existing raw source of that stem. Upload's explicit replace policy may replace
only its existing exact source, and create_distinct tests every proposed name.

New renames check before creating coordination state and recheck under the lock
before publishing a journal or changing body, source, index or lifecycle sidecars.
Known pending commands and completed receipts instead retain their existing
identity/stage/generation validation; destination occupancy caused by that same
operation must not prevent legitimate recovery or replay. No reads repair data.

Acceptance: file and real PostgreSQL HTTP rejection of `Source.txt -> Legacy.txt`
with unchanged body/notes, raw/index files, journal and sidecars; both original
documents remain readable. Cover upload policy parity, independent PDF/TXT rename,
repository-only sources, lock-time revalidation and existing recovery/generation
regressions. External review is required before deployment or push.

Validation: the two original HTTP repros returned incorrect 200/accepted on
2a213b9 (file and real PostgreSQL), and now return 409/conflict with unchanged
storage snapshots and readable body/notes. The config suite passes 35 cases,
including 12 new cases for this correction. Related rename, lifecycle, legacy
names, schema safety and upload regressions pass 199 cases; seven standalone
route/schema scripts pass. Two additional immutable PDF/TXT backup acceptance
cases pass on file/real PostgreSQL, preserving body, notes, files and backup
hashes. All 236 test executions pass without skips. Evidence and commands:
`/tmp/audit-config-03/validation-report.txt`. Index checks verify bytes/path
preservation, not retrieval quality. No parsing/provider call, UI change,
deployment, production-data migration or push is part of this correction.

## CONFIG-01/02 storage identity and pure resolution (2026-11-12, implemented)

Document names retain supported source suffixes; normalization must not merge PDF
and TXT sources. One shared resolver accepts exact existing identities first and
legacy aliases only when the active backend and raw-source candidates identify one
owner. Ambiguous bare names fail with source_ambiguous; qualified requests must not
fall through to an unrelated format or inactive backend. Upload conflict handling
uses the same identity domain, including pre-existing legacy stem ownership, and
create_distinct/reject/replace cannot overwrite a different source. Lifecycle operations use
the active repository identity and preserve source incarnation/command fences.

Qualified legacy aliases require one matching raw source and a sole bare stored
owner. Bare identities never rebind to a remaining qualified book after deletion
or rename. SQL-only legacy books remain accessible by their exact stored name.
Lifecycle journal paths/locks are exact canonical identities, not alias lookups.
For a legacy bare owner whose derived data remains in one qualified directory,
pure FAISS/profile resolution may select that directory only when the active
repository confirms the alias. Explicit rename/delete use the same physical path;
rename journals bind a qualified derived move to the corresponding raw move.


Storage config constructors and exists/path/profile/layout/content reads perform no
mkdir, rename or migration. Existing qualified/legacy locations are selected without
rewriting them; coexistence never authorizes overwriting another location. Storage
owners create parent directories only on explicit writes. Any physical migration
must use an explicit lifecycle/maintenance operation, not a read side effect.

Acceptance: file and real PostgreSQL tests cover duplicate-stem PDF/TXT sources,
upload policies, body/note/index and lifecycle isolation, safe legacy aliases and
ambiguous legacy data. Read-path snapshots cover missing directories, legacy-only
and coexisting paths, including layout/content/profile reads. Keep prior MAIN and
SCHEMA regression fences. No deployment or push before new external approval.

Validation: `scripts/test_config_storage_audit.py` has 23 file/real PostgreSQL
cases (including TCP). Four focused repros fail on dcb3095 and pass after repair:
PDF requests read TXT body on both backends; config reads create/move paths.
The final complete 479-test regression passes without skips, including immutable
sample/sample2/noise backup HTTP cases on both backends. Fourteen standalone
route/schema/config scripts pass. Python compilation and diff checks pass.
Evidence: `/tmp/audit-config-dcb3095/` (baseline.log, final-all.log,
standalone-results.json, route logs and validation-report.txt).
No paid provider, UI/browser deployment or production data migration was performed.
Historically merged data with unknown ownership is not guessed or automatically
repaired. External review is pending.


## Shared sentence translation (2026-11-09)

Production TranslationAction receives a lazy factory for the same learning_service
resource used by learning routes. It uses the existing single-attempt provider,
model capabilities, repositories, admission and worker pool. The factory avoids an
import-time runtime initialization and resolves a fresh worker after resource
shutdown/reinitialization. TranslationService remains an explicit legacy adapter
for historical callers/tests; production has no fallback to it when shared storage
or generation is unavailable. No additional provider, language config or migration.

Validation: 470 backend tests and actual API/React mode-switch acceptance pass; detailed evidence and limits are recorded in the shared section_tasks design.


## Language Learning Reading Mode Plan (2026-10-28)

**[Code-Confirmed: LLRN-15 implemented]** [Canonical design](../section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)；[task dependency queue](../section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)。Production routes/lifespan 綁定已由 LLRN-16 完成，UI 與完整模式驗收尚未交付。

只組裝 language definitions、偏好/學習 repositories、services、learning application module 和既有 provider/capability。母語/每書能力屬持久化偏好，不放 env、AppDIConfig 常量或另一份語言白名單；source/prompt policy 不在 DI 重新實作。支援既有 file/SQL 選擇但缺契約明確 unavailable，無 silent fallback、import-time DDL/LLM 或讀取時初始化。

### LLRN-15 composition and lifecycle

`learning_storage.py` 由既有 `structured_storage_backend` 選 file/PostgreSQL。Container 的 raw document selector 只供組裝；公開 `structured_document_artifact_repository`、`reading_preferences_repository`、`learning_repository` 都來自同一 singleton aggregate。File 以實際 document repository namespace 建立 `WorkspaceScope`，在公開給一般讀寫 consumers 前安裝 `FileLearningDocumentLifecycle`，rename/delete 因此使用同一偏好及 learning sidecar；不改原有 structured file 路徑。SQL 以實際 store namespace/DSN 校驗組裝，將同一 store/preferences 注入 `PostgresLearningRepository`，不依賴 SQL artifact adapter 繼承的 file namespace。Constructor 不查 DB、不建表；004/005 等 migrations 必須由部署顯式執行，缺表 read 明確失敗，不轉 missing 或 fallback file。

`learning_runtime.py` 從 `learning` 公開入口匯入 `LearningService`，以 `providers.Resource` 擁有 `ReadingPreferencesService`、兩個生成 service 與 `LearningService`。`learning_service` / `reading_preferences_service` 為同一 resource 的公開入口；公開 document repository 若被 override 成另一實例，learning 組裝拒絕不一致。`learning_admission` 是可注入的單一 policy，預設 `AllowValidGeneration`，claim 與每次 dispatch 共用；不冒充已存在的用戶／配額系統。

`LearningRuntimeConfig` 只集中 operational resources：preferences `data/reading-preferences`、results `data/learning`、4 workers、600,000 ms lease，可由 AppDIConfig 注入；不新增母語、能力、語言白名單或模型 token 常量。啟動／一般 reads 不初始化 provider、tokenizer、sidecar 或 recovery。呼叫 `container.shutdown_resources()` 會等待已接受工作完成；reinitialize 會建新 worker、保留同一 storage/lifecycle。LLRN-16 已在 application lifespan 啟動時發布唯一 runtime、關閉時接入該 resource shutdown，不能跟 browser request cancellation 綁定。程序崩潰後仍需明確 reconcile；無隱式接管 scheduler。File journal 恢復入口為 `container.learning_storage().lifecycle.recover()`，只可由明確維護操作使用，pending journal 仍 fail closed。

Profile reader 綁定 server scope/exact document ID，透過 `FaissStorageConfig(..., read_only=True)` 與 `VersionedDocumentProfileStore.load_source` 讀既有 source language；不重入 document/preferences locks、不查 structure invalidation 或生成／回寫 profile。缺檔、壞檔、不可用保持不同原因；拒絕文件 alias。Profile 仍是原有 `data/faiss/<doc>/profile.json` 獨立檔案，未新增 workspace 分區或跨資源原子性保證。

`LearningProvider` 延後取得現有 `llm_provider` singleton；能力及 offline tokenizer 沿用同一 provider，輸出 allowance 來自既有 model capability。只接受公開 `complete_text_once_with_output_budget` 契約，沒有該契約／key／能力時 preflight 回報 domain capacity_unavailable，不寫 claim。OpenAI 實作在既有 provider 內使用 request-local SDK client、`max_retries=0`，沿用其 model/API base/key/temperature，完成或失敗皆 close；不改共享 ordinary interaction adapter 的 retry/default allowance。429/5xx/timeout 不偷偷重送付費請求，unknown 仍經既有 durable recovery。沒有新 provider 設定來源，也沒有改 prompt 或語義品質判定。

Supporting fix：file rename/delete 已取得 preference lock 並留下 tombstone 時，遲到 learning writer 先拒絕 `learning_document_missing`，避免再開啟已移除原文件而漏出 FileNotFoundError；SQL 原有拒絕行為保持一致。

驗證入口：`scripts/test_learning_container_wiring.py`、`scripts/test_learning_provider_once.py`。涵蓋 file/真 SQL 組裝、同一 instance/scope、缺 migration/key/capability/一次請求契約、零 import/startup network/files、純讀、profile 無交易重入、journal fail closed、admission、shutdown drain/reinit、生成保存與 offline reuse、rename/delete late writer。真 SDK 使用 HTTP mock transport 驗證兩類 endpoint 的成功、429/500/503/timeout 都只送一次；不當作真模型語義驗收。既有 storage/lifecycle/orchestration、preferences、schemas、ordinary DI/capacity 回歸證據見 owner checklist；未部署或修改使用者 DB/書籍。

## Block Translation Wiring (2026-10-26)

TRANS-API-02 injects the existing llm_provider into TranslationService and wires it
with the selected structured repository and profile store into TranslationAction.
Main exposes the action through app.state; no model settings/new provider/private
key handling or import-time completion. All FaissStorageConfig callers now use pure resolution (CONFIG-02); the historical
read_only keyword remains accepted. No automatic migration occurs on any read.

## Smart Cleanup Wiring (2026-10-24)

SCLEAN-07 supporting composition: the configured llm_provider is injected directly
as DocumentPreparationPipeline.cleanup_provider and into the singleton standalone
service factory. Coordinator supplies coherent accepted-input, shared enhancement
lease and explicit readiness ports; main installs the resulting service in app.state.
No splitter-private provider discovery, new model settings or import-time request.
Backends lacking coherent enhancement snapshot/lease ports remain unavailable; no
unlocked fallback. Container/default-route and isolated SQL tests are counted once
in preparation SCLEAN-07, not a second config task.

## Summary Service Wiring (2026-10-21)

SN-10 supporting composition: SummaryInteractionService receives the configured
structured repository and current LLM provider, and is injected into the task
coordinator. Notes require only that existing repository and no provider. No
private key, model selection or capacity configuration changes were introduced.

## FULL-01 Capacity Consumer Migration (2026-10-20)

Token budget resolver uses combined_token_limit because QA's TokenBudgetManager
subtracts output downstream. Existing target caps/utilization and no-capability
fallback remain unchanged. EffectiveTokenBudgets now reports context_window_tokens
separately from optional input-only capacity; no model/DI setting changed.
Completion/testing evidence belongs to llm FULL-01, not a new config task.

## Enhancement Profile Wiring (2026-10-19)

Supporting PREP-03: the shared profile-store provider uses VersionedDocumentProfileStore
with the selected structured repository injected. All existing runtime consumers get
this adapter; PostgreSQL invalidates file-derived structure advice through committed
provenance, while file storage keeps existing behavior. Config only wires dependencies,
not invalidation semantics. Container wiring and real API/DB acceptance pass.

## 1. Module Purpose

`config/` 負責應用層設定契約與依賴注入組裝，並提供 storage namespace normalization 與 token budget 解析策略。 **[Code-Confirmed]**

## 2. Position in Overall Architecture

- Configuration / DI Layer

## 3. Key Files

| File | Responsibility | Notes |
|---|---|---|
| `config/app_DI_config.py` | `AppDIConfig` 與多組 policy dataclass | 集中 app-level policy 值 **[Code-Confirmed]** |
| `config/container.py` | `ApplicationLookupContainer` 依賴注入組裝 | services/repositories/providers wiring **[Code-Confirmed]** |
| `config/token_budget_resolver.py` | capability-aware token budget 計算 | 有 fallback_used 訊號 **[Code-Confirmed]** |
| `config/faiss_storage_config.py` | FAISS artifact path resolution | 無隱式建立或搬移 **[Code-Confirmed]** |
| `config/structured_document_storage_config.py` | structured JSON path resolution | 無隱式建立或搬移 **[Code-Confirmed]** |
| `config/storage_namespace_helper.py` | namespace normalization 共用 helper | 保留 `.pdf/.txt`，以明確且無歧義的舊名稱別名相容 **[Code-Confirmed]** |

## 4. Main Responsibilities

1. 提供統一 app policy（retrieval/profile/scope/task-unit/recommendation）。 **[Code-Confirmed]**
2. 組裝跨模組依賴圖。 **[Code-Confirmed]**
3. 提供 token budget capability clamp/fallback。 **[Code-Confirmed]**
4. 提供 artifact namespace/path normalization 與無歧義舊名稱的唯讀解析；實體遷移由明確生命週期操作處理。 **[Code-Confirmed]**

## 5. Non-Responsibilities

1. 不實作業務流程（prepare、task-layout、artifact write）。 **[Code-Confirmed]**
2. 不定義 API request/response schema。 **[Code-Confirmed]**
3. 不應承擔 parser 決策 authority。 **[From HLD]**

## 6. Important Data Structures / Contracts

- `AppDIConfig`
- `RetrievalTokenBudgetConfig`
- `PromptTextNormalizationConfig`
- `ProfilePromptPolicyConfig`
- `QuestionScopePolicyConfig`
- `TaskUnitSplitPolicyConfig`
- `EnhancedParsePolicyConfig`
- `EffectiveTokenBudgets`
- `FaissStorageConfig`
- `StructuredDocumentStorageConfig`

## 7. Module Relationships

- used by: almost all runtime modules via `container.py`
- depends on: `llm/`, `document_structure/`, `profile/`, `section_tasks/`, `retrieval/`, `question/`, `context/`, `auth/`
- writes/reads: 僅設定與 path 解析，非業務資料

## 8. Main Flows Involving This Module

1. 啟動時 DI assembly flow。 **[Code-Confirmed]**
2. prepare/ask/task path 注入 policy。 **[Code-Confirmed]**
3. 無損 storage identity 及純讀取的 legacy alias resolution。 **[Code-Confirmed]**

## 9. Persistence / Side Effects

- read persistence：間接（storage path 檢查）
- write persistence：否
- mutate artifact：否
- side effect：無；寫入 owner 在明確寫入時建立目錄。 **[Code-Confirmed]**

## 10. Known Legacy / Compatibility Behavior

1. 舊名稱只在來源及啟用儲存後端可唯一定位時作別名，不搬移目錄或檔案。
2. 新舊位置並存時不覆寫、不合併；同 stem 多來源未能確定舊 artifact 歸屬時回報 `source_ambiguous`。

## 11. Current Risks

1. risk：`AppDIConfig` 欄位數量持續膨脹
- why：維護理解成本高
- guardrail：分組 dataclass 與文件化 policy owner

2. risk：DI container 過度集中
- why：改一處可能波及多模組
- guardrail：維持 module-level docs + smoke tests

3. risk：歷史資料缺少來源歸屬證據
- why：舊版曾移除副檔名，可能已合併不同來源
- guardrail：拒絕歧義別名；必須由明確維護或重新匯入操作修復，不猜測或在讀取時改寫

## 12. Open Questions for Maintainer

1. `AppDIConfig` 是否要進一步分檔（僅文件與組織，不改行為）？ **[Needs Confirmation]**
2. storage migration 是否需要版本標記或一次性工具？ **[Needs Confirmation]**

## 13. Suggested Next Documentation Improvements

1. 補 container dependency graph（高層）。
2. 補 policy groups 對應的 owner/調參策略。

## 14. Future Direction Note: Storage Backend Governance

> 本節是 future DB migration governance preparation，非目前 implementation。 **[Future Direction]**

1. Future DB migration should be configured through the `config/` layer. **[Future Direction]**
2. Storage backend selection belongs in `config/`, including eventual file / DB coexistence policy and DI wiring choice. **[Future Direction]**
3. Persistence semantics do not belong in `config/`; hierarchy semantics remain owned by `document_structure/`, profile semantics by `profile/`, retrieval semantics by `retrieval/`, and raw loading semantics by `doc_loaders/`. **[Code-Confirmed] + [Inferred]**
4. `config/` may own backend selection policy, namespace normalization policy, and provider assembly, but must not define schema authority, parser authority, artifact authority, or runtime projection semantics. **[Future Direction]**
5. Current file path behavior remains active; this note does not introduce storage abstractions, DB dependencies, schema design, dual write, or runtime switch behavior. **[Doc-Confirmed]**

### 14.1 Future Storage Backend Governance Boundary

`config/` should eventually own the configuration policy for:
- file backend enablement
- DB backend enablement
- migration rollout switches

`config/` does not own:
- hierarchy contracts
- document semantics
- parser semantics

Backend governance may select and route storage implementations, but it must not redefine the domain meaning of structured documents, profiles, retrieval artifacts, or raw document inputs. **[Maintainer-Provided] + [Future Direction]**

## 15. Future Direction Note: Reading Interaction Configuration

> 本節記錄 reading interaction policy configuration；不代表目前 implementation。 **[Maintainer-Provided] + [Future Direction]**

1. Config should own target-level quiz default maximums: `task_unit=3`, `section=5`, `chapter=10`, `document/book=25`. **[Maintainer-Provided] + [Future Direction]**
2. Config should expose valid quiz type vocabulary only as policy input to services/prompts; schema/service validation remains the enforcement boundary. **[Future Direction]**
3. Config should expose interaction token/cost policy hooks for generation, refresh, critical-thinking evaluation, and retry. **[Maintainer-Provided] + [Future Direction]**
4. Config should not define prompt wording, artifact payload schema, hierarchy semantics, or route behavior. **[From HLD] + [Future Direction]**
5. Config should support future permission/quota integration without gating ordinary persisted artifact reads. **[Maintainer-Provided] + [Future Direction]**
6. Current code wires the analysis/insight vertical slice through DI: `AnalysisInteractionLLMGenerator -> AnalysisInteractionService -> DocumentReadingInteractionArtifactStore -> AnalysisInteractionOrchestrator -> SectionTaskCoordinator`. This is dependency assembly only; `config/` does not own the analysis prompt contract, target resolution semantics, route mapping, or artifact storage semantics. **[Code-Confirmed]**
7. Current code wires the generic quiz drawer API through DI: `QuizInteractionLLMGenerator -> QuizInteractionService -> DocumentReadingInteractionArtifactStore -> QuizInteractionOrchestrator -> SectionTaskCoordinator`. This makes the exposed `/documents/reading-interactions/quiz/*` route family runtime-usable without using the legacy section/chapter quiz routes. **[Code-Confirmed]**
8. Current code wires the critical-thinking session API through DI: `CriticalThinkingLLMGenerator -> CriticalThinkingSessionService -> DocumentReadingInteractionArtifactStore -> SectionTaskCoordinator`. The store persists session ids and session-shaped artifacts through the shared reading-interaction metadata path. **[Code-Confirmed]**

## LLM-REGISTRY-01 — two-field configuration boundary (2026-12-02)

Unit 1 introduces a frozen `LLMSettings` snapshot from the environment mapping
already loaded by the application's environment entry. Only
`DEEP_READER_LLM_TYPE` and `DEEP_READER_LLM_API_KEY` are consumed; type is required,
trimmed/normalized before key validation, and key is trimmed/nonempty with repr
redaction. No `.env.local` reads, SDK initialization or environment writes occur.
Changes require a new configuration/resolver lifecycle (application restart).
`AppDIConfig` uses the lightweight OpenAI model Enum, preserving its values and
existing constructor contract. New resolver integration is intentionally separate
from the legacy application's OpenAI key provider until unit 2 is reviewed.

Inspected unit-2 worklist: container.py currently creates OpenAILLMProvider and
OpenAIEmbedder from one OpenAIAPIKeyProvider; load_local_env.sh bridges the generic
key to OPENAI_API_KEY and back; runtime Compose maps generic key into OPENAI_API_KEY,
while regular Compose passes OPENAI_API_KEY. These are NOT migrated by unit 1.
Do not configure/deploy Gemini through these legacy entry points. Next unit must
pass the same two fields in local/container startup, use Python's single registry
instead of a shell provider dictionary, and gate incompatible embedding. Templates
will show a required type and empty key only; private environment remains unread.
Availability is local implementation/key/dependency/capability admission, not
remote authentication/quota or end-to-end Prepare readiness.

Unit-1 result: final limited pytest 36 passed (33 new + 3 adjacent), 1.89s / wall
2.70s, exit 0, zero skips/xfails. Evidence and native output:
`/tmp/deep-reader-llm-registry-unit1-20261202/`. Settings use synthetic values;
private `.env.local` was not read or changed. The container, OpenAI key provider,
embedder, local loader/start script, Compose and templates match the baseline.
This intentionally does not claim that the existing startup already honors
DEEP_READER_LLM_TYPE. Application/startup migration remains unit 2 and is blocked
on review of unit 1 plus the real Gemini adapter; no deployment in this unit.

## LLM-REGISTRY-02 — unit 2 plan (2026-12-02)

Wire the selected resolver through a lightweight LLMProvider facade;
its public methods resolve the same cached adapter and enforce requested capability
before dispatch. Container build captures the two-field settings once; no default
OpenAI selection or credential fallback. AppDIConfig.llm_model becomes None for
registration-owned defaults; explicit OpenAI aliases remain compatible. A resource
owns the lazy facade and closes the built adapter at shutdown after dependent work.
Learning provenance uses the canonical configured provider, not "configured".
No stored result/receipt rewriting or changed recovery/admission policy.

### Unit 2 implementation and bounded evidence (historical delivery; approval below)

Current application wiring uses one LLMSettings snapshot captured by container
build, one resolver and an application Resource facade. AppDIConfig model=None
selects the registration default; explicit OpenAI Enum/normalized aliases still
resolve through the OpenAI registration. No eager concrete SDK/client construction
is needed for QACoordinator/preparation graph assembly. The facade preserves the
existing effective_output_budget property as well as methods, so summary/profile/
structure admission does not accidentally reserve the model ceiling instead.

Learning runtime depends on the provider resource, preserving shutdown order;
its lazy factory checks single-attempt/output-budget capability at preflight and
its new provenance is canonical openai/gemini. Historic configured provenance is
not rewritten. Resource closure is idempotent and never builds an unused client.
The formal QACoordinator + container assembly test uses synthetic environment,
forbidden network, no prepare operation, and confirms zero SDK builds and shared
provider identity. Environment changes cannot mutate an existing snapshot.

## LLM-U2-R1 — explicit resource reinitialization (2026-12-02)

Plan before implementation: candidate 0abf79ae253194aaa63121d6a6fb8b956db20eb8
was rejected for same-container reinitialization. A Resource facade was recreated
over the permanently closed singleton resolver; retained singleton consumers also
kept the closed resolver. Previous 71-case external PASS did not cover this lifecycle.

Keep the resolver identity and immutable settings/registration/model/budget snapshot
for the container lifetime. Add an explicit begin-lifetime operation, called only
by Resource initialization, that discards the closed adapter reference and permits
lazy creation of a fresh adapter. An already active lifetime is unchanged. get()
never reopens a closed lifetime; retained facades therefore reject between shutdown
and explicit reinitialization, then resolve the active adapter through the same
resolver. Never reopen a closed client, reread env or change selected provider.
Existing Resource dependency/drain order and locked idempotent close stay intact.

Acceptance: real DI/resource/facade/detector with memory-only provider builders,
synthetic settings and forbidden sockets; repeated lifetimes, retained consumers,
original snapshot despite environment changes, no eager build, each created adapter
closed once, unused lifetime zero construction, independent containers isolated.
No real worker, model, DB, full application, deployment or Refresh acceptance.

R1 implementation/evidence (pending external review): Resource initialization now
explicitly calls resolver.begin_lifetime(). The resolver retains identity/snapshot;
only a closed lifetime drops its old adapter reference and reopens lazy admission.
get()/close() and DI dependencies/drain ordering are unchanged. Product diff is
13 added lines across config/llm_runtime.py and llm/provider_registry.py.

New real-DI memory regressions reproduced 2 failed / 4 passed on the rejected
candidate (pytest1.78s, process2.45s). After correction, the same6 controls plus
existing wiring13, registry33 and Gemini SDK/mock-transport20 passed:72/72,
pytest4.51s, process5.60s, exit0, no skip/xfail. Repeated3 lifetimes cover both
configured types, retained document_language_detector and facade, original key/model
after env changes, lazy initialization, closed-period rejection and exactly-once
close. Independent-container/unused-resource controls and a memory dependent
Resource verify bounded DI shutdown ordering without a real worker.
Evidence: /tmp/deep-reader-llm-u2-r1-20261202/{red.log,green.log,delivery.md}.
No deployment, real DB/model, worker drain stress or whole-history acceptance.

## LLM Registry exact-SHA approval closeout (2026-12-02)

External code approval: `c9ab13f9f3825535ecbae2af35f3a0bb942ecdb8`. Unit 2 and
LLM-U2-R1 are accepted only for their implemented, bounded code/contract scope.
This documentation closeout reuses the existing 80 lightweight controls confirmed
in the user's approval instruction; it does not rerun them, invent new timings or
add earlier overlapping test counts. The rejected 0abf79a candidate, original R1
reproduction and 72-case local correction record remain historical evidence.
Related supported checklist items are closed; broader module status is unchanged.
No real provider authentication/quota/quality, full Prepare/index/QA, real storage,
Docker or deployment acceptance follows from this approval. Gemini local counting
and compatible Embedding remain separate follow-up proposals, not implementation
in this closeout. See [collaborator configuration](../../docs/python-environment-portability.md#llm-provider-configuration)
for the current two-field contract and feature limits.


## WINTER-INTEGRATION (2026-12-02, pending review)

Inject a narrow ConfiguredImageTranscriber borrowing the active llm_provider Resource into DocumentLoaderFactory. Native creation does not initialize SDKs. The image adapter uses the same registry/settings/model/client lifetime; no second key or fallback. Preserve explicit resource restart and embedding isolation. Namespace extension changes retain qualified identities.

The partner sections dated 2026-12-01 record source-branch claims only. This
merge requires new bounded evidence; real DB/model/books/deployment remain unverified.

### WINTER-INTEGRATION bounded result (2026-12-02; pending exact-SHA review)

The container injects one borrowed ConfiguredImageTranscriber over the existing LLM Resource. Explicit repeated lifetimes remain lazy and preserve retained consumers; no separate key or client owner is introduced.

Final non-overlapping selections: EPUB partner/integration 48 passed (pytest 2.74s,
process 3.57s); registry/lifetime/SDK/wiring/current API adjacent 131 passed
(pytest 7.76s, process 8.97s). These are 179 distinct nodes in two invocations,
not one full-suite run. Earlier failed executions are preserved under
`/tmp/deep-reader-winter-integration-20261202/`; overlapping retries are not added.
UI fixed-JSON contracts 4/4 and mounted StrictMode scenarios 4/4 pass; project and
fixture types and build pass. Browser fixture cleanup emitted one React act warning;
build retains its large-chunk advisory. No true DB, model, private-book, Docker,
deployment, push, complete UI or semantic-quality acceptance is claimed.

Current configuration supersedes partner environment/model selection: only
DEEP_READER_LLM_TYPE and DEEP_READER_LLM_API_KEY; no vendor-key fallback or model
environment override. Native extraction is model-free, but full preparation can
still require language/profile services. Gemini local token counting and compatible
Embedding remain unavailable; capacity-required learning/profile/structure work and
embedding-dependent index/retrieval/QA are not certified by this image capability.
No estimate, fallback, index migration or additional provider implementation is added.


## EPUB-CAPABILITY-01 — provider-neutral extraction (2026-12-02, implemented; pending review)

Expose one named image_transcriber singleton borrowing the existing LLM Resource;
use it for both loader injection and local capability projection. Registry admission
checks implementation registration, model, selected dependencies and lifetime without
building SDK clients. Report safe functional reasons, never keys/vendor diagnostics.
Reinitialize explicitly under the immutable two-field snapshot; retained consumers
use the active lifetime, closed lifetimes reject. No new credentials or fallback.

Bounded verification (2026-12-02): backend82/82 (pytest3.64s, process4.69s,
exit0, no skips/xfails) = new capability9 + existing EPUB67 + lifetime6.
UI pure contracts6/6 (Node105.2995ms, process0.18s); fresh compile0.75s,
project noEmit3.31s, final fixture noEmit1.33s, build0.95s, all exit0.
Mounted StrictMode/formal hook/service/MUI fixed-JSON scenarios7/7,380.3ms native;
manual keyboard selection and390px controls checked. No model/backend/DB requests.
Initial mounted selection clicked before the mock Response.json body completed;
the fixture now awaits its owned body promise, without sleep/polling or product
policy relaxation. Both original failure captures remain in evidence. The previous
React act cleanup warning and build chunk advisory are recorded, not hidden.
Evidence: /tmp/deep-reader-epub-capability-20261202/{backend-1.log,ui-node.log,
mounted-1.json,mounted-2.txt,mounted-3.json,commands.txt,delivery.md}.
Times/counts overlap across tests; they are not one combined or full-suite result.
No new adapter, PDF OCR/Embedding change, real storage/model/whole-book pipeline,
full App/PWA or deployment validation. Exact-SHA external review remains required.
