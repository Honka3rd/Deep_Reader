# section_tasks Checklist

## LANG-03 support (2026-11-17)

- [x] LANG-03: Apply versioned hints script compatibility without changing source or publication authority.
  Status: Locally verified; external language review pending.
  Evidence: New script boundary suite: baseline 10 methods / 7 failed assertions / zero errors or skips; fixed 10/10 including real file/PostgreSQL persistence. Cumulative 23 suites: 470/470 executions, zero skips (overlapping inherited scenarios are not unique business cases). External persistence probe and 11 controls pass with documented observation-only harness changes. Both immutable books retain hashes; bounded English negative / Chinese positive samples pass four file/SQL flows. `/tmp/lang-unit2-847f0d6/report.txt`. External exact-SHA language review remains pending.
  Timestamp: 2026-11-17

## Learning audit (2026-11-15)

- [x] LEARN-01: Guard partial recovery provenance and provide explicit recovery for unassemblable complete checkpoints.
  Status: Locally verified; external learning review pending.
  Acceptance: Changed generation identity performs zero recovery dispatch; valid complete checkpoints finish offline; explicit retry preserves history and old saved; real file/PostgreSQL controls.
  Evidence: 22/22 new recovery tests, 370/370 adjacent executions, 56/56 routes, 8/8 external guards; corrected external matrix 4/4, two immutable-book excerpts/8 flows. `/tmp/learn01-fix-471db7b/report.txt`.
  Timestamp: 2026-11-15

## Section tasks audit unit 1 (2026-11-14)

- [x] TASK-01: Reject stale generated interactions and Note editors across document lifecycle changes.
  Acceptance: exact source/incarnation/rename/revision checks at locked publication; positive reuse/new generation, notes/receipt/CAS preservation, rollback and delayed result matrices.
  Evidence: New lifecycle suite 28/28 file/SQL; archive matrix red 68 assertions/zero errors; external 10+3+3 assertions red -> 4+3+3 methods green. Final focused 197 pass/one skip; app 529 pass/six skips; interaction 178 pass/one skip; full immutable-source file/SQL checks. `/tmp/task01-fix-3f85191/report.txt`. Unit 1 locally verified, module external review remains open.
  Timestamp: 2026-11-14


- [x] TASK-02: Persist deterministic current critical-thinking session identity; JSON order is not chronology.
  Acceptance: atomic target-scoped pointer, file/real SQL reload/current/availability, old-session update isolation, concurrency/rollback and read-only legacy ambiguity; retain source/session CAS.
  Evidence: New current-session suite 18/18 file/real SQL; original 16-method subset red 12 assertions/zero errors; external SQL failure -> 2/2 file/SQL green. Focused 215 pass/one private opt-in skip; app 529 pass/six retained skips; full backup current/history checks pass with unchanged hashes. `/tmp/task02-fix-3f85191/report.txt`. Unit 2 locally verified; external module review remains open.
  Timestamp: 2026-11-15

- [x] TASK-03: Separate optional block evidence from server-owned document versions across Summary and Note.
  Acceptance: file/real SQL HTTP absent/null/valid distinct/stale evidence across read/generate/refresh/save/delete; canonical/overlay note hashes, locked source identity, non-block guards and zero provider/write on rejected admission.
  Evidence: New file/real SQL HTTP 14/14; eight baseline assertions red/zero errors; external four failures -> 2/2 green. Final focused 229 pass/one skip; app 529 pass/six skips; two immutable full-source copies with bounded block evidence pass, hashes unchanged. `/tmp/task03-fix-3f85191/report.txt`. Local unit verification only; section_tasks external gate remains open.
  Timestamp: 2026-11-15

- [x] TASK-04: Resolve supported default compatibility aliases through exact translation ownership without duplicating primary enumeration.
  Acceptance: file/real PostgreSQL single/batch HTTP omitted/false/true modes; exact source/hash, repeated reads without generation, cross-projection isolation and unchanged primary enumeration; retain source/lifecycle/CAS fences.
  Evidence: New exact-target suite 20/20 file/real SQL; original 12-method subset red 24 assertions/zero errors. External four default assertions red -> 2/2 methods green. Translation/storage 404/404; prior focused 229 pass/one skip; app 529 pass/six retained opt-in skips. Two hash-verified complete backups with bounded 2000-character HTTP samples pass. `/tmp/task04-fix-3f85191/report.txt`. Locally verified; section_tasks external gate remains open.
  Timestamp: 2026-11-15

- [x] TASK-05: Reject malformed legacy summary/quiz generation and identifiable corrupt caches while preserving valid saved outputs.
  Acceptance: Required file/real PostgreSQL/public-flow positive and negative matrices from the 2026-11-14 external audit; prior protections preserved.
  Evidence: New file/real SQL HTTP suite 22/22 (original 18-method red subset: 133 failed assertions, zero errors/skips); external five observational cases satisfy desired assertions after absence-safe diagnostic adaptation. Adjacent suites 114/114 after one fixture setup correction; TASK-04 20/20, prior focused 229 pass/one skip, app 529 pass/six skips, translation/storage 404/404. Two full immutable backups hash-verified; bounded first-2000-character section/chapter HTTP on both stores preserves valid outputs on rejected refresh. `/tmp/task05-fix-3f85191/report.txt`. Local verification only; exact-SHA external section_tasks review required.
  Timestamp: 2026-11-15


## APP-06 correction (2026-11-14)

- [x] APP-06 support: Unambiguous shared default/segmented target projections.
  Acceptance: file/real SQL single/batch HTTP exact source/hash, availability isolation, custom/heading/short paragraphs and retained lifecycle/CAS guards; original app regressions and explicit skips.
  Evidence: external mapping red four assertions / green eight subcases; new mapping 20/20 plus expanded custom rerun 2/2; archive matrix red 24 assertions/zero errors. Preserved targets 15/15, focused 77/77, interaction 96/96, mapping support 118/118, app 321/327 with six opt-in skips. Two immutable backups: bounded first-five-unit mapping and eight file/SQL default/segmented session checks. `/tmp/app06-fix-eaae891/report.txt`; locally verified, external app gate remains open.
  Timestamp: 2026-11-14

## App audit support (2026-11-14)

- [x] APP-05 support: separate optional block evidence from locked document-version policy validation.
  Acceptance: unchanged segmented blocks work on file/real SQL; supplied stale evidence, stale source and competing sessions still reject without modifying the current result.
  Evidence: 15/15 file/real SQL target methods, five-level HTTP flows, block lifecycle and competing result rejection; document policy version still differs from custom block evidence. Preserved 77/77 and 96/96 suites; external block HTTP 2/2. `/tmp/app05-fix-b8f5b94/report.txt`; local verification only, app review pending.
  Timestamp: 2026-11-14

- [x] APP-03 support: conditional session transitions, server-owned source identity and safe retryable evaluation failures.
  Acceptance: exact file/SQL locked compare-and-save; durable submitted answers before provider calls, safe errors and acknowledgement reconciliation; legacy read-only behavior and existing service contracts retained.
  Evidence: 32/32 publication cases, 96/96 adjacent interaction executions, original external timeout assertions on both backends and four complete-book/backend combinations pass. Full app regression: 321 pass/six private-source opt-in skips/zero failures or errors. `/tmp/app-fix-5b3291a3/final-report.txt`; supporting integration locally verified, external app review pending.
  Timestamp: 2026-11-14

## Shared sentence translation (2026-11-09)

- [x] Allow ordinary commands to use aligned generation and aggregate validated sentence rows.
  Owner: section_tasks. Status: Implemented and verified.
  Acceptance: Follow the shared sentence translation contract in section_tasks; preserve reads, compatibility and explicit generation boundaries.
  Evidence: 470 backend tests pass, including 35 shared file/PostgreSQL cases; actual API/React mode roundtrips at 1280/390, two backed-up real-source offline cases and type/build checks pass. No duplicate aggregate is persisted.
  Follow-up (2026-11-10): Canonical design now records storage/reuse rationale, exact-key versus target-display grouping, legacy limitations and the manual acceptance procedure. Learning-to-normal user run plus separate API/SQL comparison confirms aggregation, unchanged saved identity/revision/payloads and zero observed translation generation; no new-creation or semantic claim. See [manual acceptance](module-detailed-design.md#manual-reuse-acceptance-2026-11-10).
  Timestamp: 2026-11-10


## Vocabulary filtering and completion observation (2026-11-09)

- [x] Filter independent vocabulary candidates and preserve usable siblings.
  Owner: section_tasks. Status: Implemented and verified.
  Acceptance: Candidate/annotation errors are local; exact source grounding and strict envelopes remain. Persist safe assessment, distinguish all-invalid from no hints, and introduce no automatic refill/retry. Policy v5 retains prompt v4.
  Evidence: Hints regression suite; file/SQL service save/reuse; 357 backend tests plus SQL assessment commit regression; captured real-book API/SQL/Reader replay with zero live calls.
  Timestamp: 2026-11-09

## Language Learning Reading Mode Queue (2026-10-28)

**Implementation status: 22/22 system tasks complete (2026-10-29).** Language proficiency foundation 已有 18 項專測；偏好契約/file adapter 已有 28 項專測，均有語言 registry 回歸證據；句子/學習 DTO 已有 25 項專測及 25 項舊 shared 契約回歸。多語切句已有 19 項專測、既有邊界回歸與兩本備份正文驗收。Cache/operation 純策略已有 38 項專測及 90 項基礎回歸。Learning repository/file adapter 已有 45 項專測及既有來源回歸。偏好 SQL/migration 已有 36 項真 PostgreSQL 專測。Learning SQL 已有 47 項真 PostgreSQL 專測與重啟/回復證據。偏好有效設定服務已有 64 項 file/真 SQL 專測及 82 項基礎回歸。逐句翻譯生成已有 24 項專測、149 項相關回歸及兩本備份短段落真模型對齊/保存檢查（語義品質未通過）。能力提示生成已有 29 項專測及 169 項回歸，兩本備份/混語案例定位保存通過、語義品質未通過。來源／文件生命週期已有 43 file/真 SQL 專測及來源回歸，含 rollback/concurrency/file process recovery；LLRN-13 application orchestration 已有 81 項 file/真 SQL 專測、290 項回歸及兩本備份固定 provider 流程驗證；runtime DI 已由 LLRN-15 交付，API 已由 LLRN-16 交付，LLRN-17 settings UI 與 LLRN-18 當頁 controller 已交付，LLRN-19 逐句呈現也已交付。LLRN-14 transport schemas/pure projections 已有 56 項專測、154 項底層回歸及五份既有 schema scripts 證據；LLRN-15 dependency composition 已有 33 項 file/真 SQL/SDK HTTP mock 專測與既有回歸；LLRN-16 routes/lifespan 已有 50 項 file/真 SQL HTTP/main 專測及相關回歸，兩本備份經 offline HTTP fixtures 保存/reuse；LLRN-17 settings UI 在 1280/390 通過受控 API 與實際 API/temporary file persistence 驗收，詳見 UI owner evidence；LLRN-18 當頁 controller 的 14 組專測、1280/390 Actual App 及真 API/temporary file/offline provider 驗收通過；LLRN-19 逐句顯示/分項 action、1280/390 Actual App 與真 API/固定 provider 顯示驗收通過；LLRN-20 backend integration 的 738 項不同測試通過（14 新流程 + 724 回歸），零 skips，隔離 SQL 已清理；LLRN-21 已通過 type/build 及 10 組 controller/browser suites，含 1280/390 第三種測試模式、設定到 edit/Undo 的連續流程、keyboard/traces/截圖與臨時 file/固定 provider 真 API；LLRN-22 依 maintainer 指示完成系統驗收：765 項 backend tests、原始回應／legacy 重播與 API/SQL/1280/390 Reader 證據；模型語義評分移出本任務，歷史抽查不改判通過。每項 checkbox 僅放在唯一 owner checklist，此表不重複計數；既有普通翻譯證據不能代替此模式驗收。

[Canonical design](module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28) 定義產品決策、資料/生成/生命週期；各項交付、驗收與 evidence required 見 owner 連結。Depends on 是完成整合的必要前提，契約及 mock 開發可提前但不能跳過驗收 gate。無依賴的工作可獨立進行。

| ID | 唯一 Owner / checkbox | Deliverable | Depends on |
| --- | --- | --- | --- |
| LLRN-01 | [language](../language/module-checklist.md#llrn-01) | Registry-bound proficiency definitions — complete | — |
| LLRN-02 | [reading_preferences](../reading_preferences/module-checklist.md#llrn-02) | Workspace and book preference contracts/file adapter — complete | LLRN-01 |
| LLRN-03 | [shared](../shared/module-checklist.md#llrn-03) | Source-bound sentence and learning DTOs — complete | — |
| LLRN-04 | [section_tasks](module-checklist.md#llrn-04) | Multilingual sentence segmentation — complete | LLRN-01, LLRN-03 |
| LLRN-05 | [section_tasks](module-checklist.md#llrn-05) | Learning cache and generation operation policy — complete | LLRN-02, LLRN-03 |
| LLRN-06 | [document_structure](../document_structure/module-checklist.md#llrn-06) | Hierarchy-aware learning repository and file adapter — complete | LLRN-03, LLRN-05 |
| LLRN-07 | [db](../db/module-checklist.md#llrn-07) | Preference persistence and explicit migration — complete | LLRN-02 |
| LLRN-08 | [db](../db/module-checklist.md#llrn-08) | Learning artifact and operation persistence — complete | LLRN-05, LLRN-06, LLRN-07 |
| LLRN-09 | [reading_preferences](../reading_preferences/module-checklist.md#llrn-09) | Validated reading preferences service — complete | LLRN-01, LLRN-02, LLRN-07 |
| LLRN-10 | [section_tasks](module-checklist.md#llrn-10) | Aligned paragraph translation generation — complete | LLRN-01, LLRN-03, LLRN-04, LLRN-05 |
| LLRN-11 | [section_tasks](module-checklist.md#llrn-11) | Ability-aware words and phrases — technical foundation complete | LLRN-01, LLRN-03, LLRN-04, LLRN-05 |
| LLRN-12 | [document_structure](../document_structure/module-checklist.md#llrn-12) | Learning source and document lifecycle — complete | LLRN-06, LLRN-08 |
| LLRN-13 | [learning](../learning/module-checklist.md#llrn-13) | Learning orchestration and admission integration — complete | LLRN-08, LLRN-09, LLRN-10, LLRN-11, LLRN-12 |
| LLRN-14 | [api_schemas.py](../api_schemas.module-checklist.md#llrn-14) | Learning and preference transport schemas — complete | LLRN-02, LLRN-03, LLRN-05 |
| LLRN-15 | [config](../config/module-checklist.md#llrn-15) | Learning dependency composition — complete | LLRN-08, LLRN-09, LLRN-10, LLRN-11, LLRN-13 |
| LLRN-16 | [main.py](../main.module-checklist.md#llrn-16) | Learning and settings route integration — complete | LLRN-13, LLRN-14, LLRN-15 |
| LLRN-17 | [Deep_Reader_UI](../../Deep_Reader_UI/module-checklist.md#llrn-17) | Workspace and per-book reading settings UI — complete | LLRN-01, LLRN-16 |
| LLRN-18 | [Deep_Reader_UI](../../Deep_Reader_UI/module-checklist.md#llrn-18) | Current-page learning controller — complete | LLRN-16, LLRN-17 |
| LLRN-19 | [Deep_Reader_UI](../../Deep_Reader_UI/module-checklist.md#llrn-19) | Sentence-pair reading display — complete | LLRN-18 |
| LLRN-20 | [scripts](../scripts/module-checklist.md#llrn-20) | Backend integration acceptance — complete | LLRN-12, LLRN-16 |
| LLRN-21 | [Deep_Reader_UI](../../Deep_Reader_UI/module-checklist.md#llrn-21) | Reader lifecycle and accessibility acceptance — complete | LLRN-17, LLRN-18, LLRN-19, LLRN-20 |
| LLRN-22 | [scripts](../scripts/module-checklist.md#llrn-22) | Real-book and provider system acceptance — complete; semantic scoring outside scope | LLRN-20, LLRN-21 |

工作分組：設定/語言 01/02/07/09；資料契約 03/05/14；切句/儲存/失效 04/06/08/12；生成/API 10/11/13/15/16；UI 17/18/19；驗收 20/21/22。分組非嚴格流水線，依上表 DAG 執行。各 owner 實作時必須同時交付自己的必要測試，20/21/22 為整合關卡。

模式清單補充：02/09 擁有 catalog 與分模式設定/套用；14 擁有 transport；17 擁有 list/detail shell 和學習設定，18/19 擁有 active mode controller/reader feature 組裝，21 驗收複雜切換與擴充。仍是 22 項任務，依賴不變。

完成規則：保留可審閱實作、對應驗收證據與限制後，才可在 owner checklist 勾選並更新該項 Timestamp；不得批次關閉或拿文檔完成冒充功能完成。偏好與 learning SQL/schema/migrations 已交付 LLRN-07/08；LLRN-14 transport schemas 已交付，production endpoints/lifespan 已由 LLRN-16 交付，尚未宣稱部署；LLRN-17 settings UI 與 LLRN-18 當頁 controller 已交付，LLRN-19 逐句呈現與 LLRN-20 backend integration 已交付，LLRN-21 reader lifecycle/accessibility 已驗證，LLRN-22 品質仍待後續 gate。08 的實際 SQL 整合依賴 07 的 preference transaction coordination，故補列依賴。LLRN-20 已同步 scripts owner 計數；LLRN-22 已交付真 provider/API/SQL/Reader 工具與失敗語義紀錄；修正已存結果在設定往返後被舊操作誤標 stale。完成數仍為 21/22，scripts 仍 67 checked / 1 unchecked，backend `progress.md` 計數不變。

### LLRN-04

- [x] LLRN-04: Multilingual sentence segmentation.
  Owner: section_tasks. Status: Implemented and verified (conservative offline segmentation foundation).
  Depends on: LLRN-01, LLRN-03.
  Deliverable: 對 backend resolved effective block 產生可重現的句子清單；保留完整段落上下文與原文 span，支援 registry 語言及混語。
  Acceptance: 原文覆蓋、順序、標點與空白無遺漏重複；縮寫、數字、引號、無空格語言、清單及空段落有明確規則。既有 terminal normalizer 不等於完整切句器。
  Evidence: `learning_sentence_segmenter.py` 與 `language/learning_sentence_rules.py`；19 新專測 + 25 DTO 回歸 + 12 舊 boundary + 19 content-block checks passed。含 19 registry 語言預期句界與 150 組 Unicode 重組案例；兩本備份敘事正文 12 blocks / 320 sentences 驗收通過，backups/document unchanged。私有報告 `data/test-books/learning-segmentation/llrn04-20261028-v2/report.json`；設計記錄標準庫方案、Unicode/ICU 參考與保守合併限制。未接入生成/儲存/API/UI。
  Timestamp: 2026-10-28

### LLRN-05

- [x] LLRN-05: Learning cache and generation operation policy.
  Owner: section_tasks. Status: Implemented and verified (pure cache/admission/state-machine foundation).
  Depends on: LLRN-02, LLRN-03.
  Deliverable: 定義分離的 translation/hints cache key、read/get-or-generate/regenerate 語義、operation 狀態與 pre-provider admission 契約。
  Acceptance: 同 key 請求合併；成功提交才取代舊結果；翻譯不含能力等級 key；提示按 scheme/version/level 分存。Unknown 不可盲重試，集中保留未來用戶生成限制接點。
  Evidence: `learning_cache.py`、`learning_generation_policy.py` 及 `scripts/test_learning_generation_policy.py`；38 新專測 + 90 LLRN-01..04 基礎回歸，共 128 passed。涵蓋 key 維度、12 競爭者模擬 CAS 合併、command/history replay、dispatch/commit CAS、lost ack、source/settings/version guards、partial checkpoints、failed refresh 保留、unknown recovery/expiry/明確重試 fencing 及 admission deny。設計已固定 repository 原子邊界與人工重試條件；實際 file/SQL durable claim、provider、API/UI 待後續任務，未宣稱 exactly-once billing。
  Timestamp: 2026-10-28

### LLRN-10

- [x] LLRN-10: Aligned paragraph translation generation.
  Owner: section_tasks. Status: Implemented and verified (provider-injected service; runtime orchestration pending).
  Depends on: LLRN-01, LLRN-03, LLRN-04, LLRN-05.
  Deliverable: 傳完整段落與 backend sentence IDs 給現有 provider，驗證逐句翻譯並交給 repository commit；用母語解釋其它語言引文。
  Acceptance: 不得由 LLM 改寫原文/分配 ID；對齊覆蓋、順序、非空輸出驗證，失敗不假報完成；避免每句一個模型請求，僅過大輸入用可追蹤的 bounded 分批。
  Evidence: `learning_translation_prompt.py`、`learning_translation_service.py`；`scripts/test_learning_translation_service.py` 24 tests passed，另 149 項 policy/DTO/segmentation/file repository/普通翻譯回歸通過。涵蓋嚴格 JSON/完整 ID 順序、缺句/重複/未知 ID、模型容量/分批/不可拆長句、模型及 tokenizer 變更、混語/Unicode、不自動重試、真 file checkpoint/commit、刷新失敗保留舊結果與偏好競爭。`scripts/accept_learning_translation_books.py --live` 使用兩本 hash-verified 備份短段落、既有 gpt-4.1-mini provider 與臨時 repositories；6 句對齊並成功保存，原始備份不變。容量使用配置模型輸出上限及離線 tokenizer；語義品質限制見設計。API/worker/完整 lifecycle 尚待 LLRN-13 等任務。
  Timestamp: 2026-10-28

### LLRN-11

- [x] LLRN-11: Ability-aware words and phrases.
  Owner: section_tasks. Status: Implemented and technically verified (provider-injected foundation; runtime integrated; semantic quality not accepted).
  Depends on: LLRN-01, LLRN-03, LLRN-04, LLRN-05.
  Deliverable: 依段落、學習語言、母語和能力描述挑選理解當段值得注意的單字/固定片語/慣用語，生成 source form、適用時 lemma、詞性/類型與母語語境義。
  Acceptance: 不強制數量；空列表是有效已生成結果。非學習語言的引文不套用本書能力分級；原文定位可驗證，不生成完整文法課；提示不依賴譯文修訂。
  Evidence: `learning_hints_service.py`、`learning_hints_prompt.py`、`learning_hints_output.py` 及共用容量策略；29 項專測 + 169 項回歸通過。實際 file 測試覆蓋級別 cache 分離、空結果 reuse、原文 occurrence/code-point 定位、foreign/null 排除、版本 guards、分批/刷新/unknown 與翻譯雙向失敗隔離。真模型兩本備份各兩等級及混語控制共 5 calls，定位、保存及重用通過，backups unchanged；report `data/test-books/learning-hints/20261028T055725Z-c517abe9/report.json`。能力適配、詞義與混語判斷仍有錯誤，設計及 private semantic-review 明列限制；未宣稱品質通過或 API/UI 可用，LLRN-22 保留品質 gate。
  Follow-up (2026-10-29): hints policy/prompt v3 adds registry-ordered candidate filtering, language-set exclusion and optional lexical metadata normalization; public DTO/storage unchanged. Current live hints save/reuse 5 A1, 0 C2 and 12 TOCFL-1 items; TOCFL-6 invalid occurrence rejected. Separate en/fr control yields no hints. Model role/meaning errors remain; LLRN-22 stays open. See owner design and scripts follow-up for retained evidence.
  Validation: 744 distinct backend tests passed, zero failures/errors/skips; includes 35 hints tests and 24 translation tests. Disposable SQL schemas cleaned; live semantic gate remains open.
  Anchor follow-up (2026-10-29): v4 replaces occurrence counts with exact unique source anchors; six new grounding tests, 65 hints/translation tests pass. Eight-call two-book/two-level/mixed live API/SQL/Reader technical gate passes (6/0, 14/0, 0 hints), including TOCFL-6, runtime restart and 1280/390 reload with zero extra calls. Two synthetic repeated-word calls retain initial missing-anchor rejection and final distinct-span success after prompt-example clarification. Semantic role/figurative errors remain; LLRN-22 is not closed. Evidence: `data/test-books/learning-live/llrn22c-20261029-v1/` and owner design.
  Anchor validation: 750 distinct backend tests pass with zero failures/errors/skips; 65 focused tests pass after final prompt clarification. Disposable SQL schemas/container removed. Queue/progress counts unchanged.
  Timestamp: 2026-10-29

## Persisted Block Translation Queue (2026-10-26)

Implemented and verified: **11/11 (100%)**, backend 6/6, frontend 5/5.
Evidence: 408 backend tests pass without skips, UI build/lifecycle/refresh/pagination
checks pass, and real-model/SQL/browser backup-excerpt acceptance passes at 1280/390.
Private report: data/test-books/persisted-translation/20261026T070158Z-06e6f6e0.
Production Docker was not restarted; this is implementation acceptance, not deployment.
Prior TRANS-01..04 and TRANS-API-01/02 remain historical foundation evidence.
[Canonical design](module-detailed-design.md#persisted-block-translation-plan-2026-10-26).
Execute in order; owner files hold the only checkboxes, not this index table.

| Order | ID | Owner | Deliverable | Dependencies |
| --- | --- | --- | --- | --- |
| 1 | TRUI-01 | section_tasks | Registry-only codes and persistence contracts | Existing foundation |
| 2 | TRUI-02 | document_structure | Atomic effective-text equality/no-op | 01 |
| 3 | TRUI-03 | document_structure | Mandatory translation/summary cleanup; optional other metadata | 01, 02 |
| 4 | TRUI-04 | app | Language-keyed persistence and guarded orchestration | 01, 03 |
| 5 | TRUI-05 | main.py | Read/options and persisted generate API | 04 |
| 6 | TRUI-06 | scripts | Backend SQL/file/lifecycle/real-book acceptance | 02..05 |
| 7 | TRUI-07 | Deep_Reader_UI | Typed services and model | 05, 06 |
| 8 | TRUI-08 | Deep_Reader_UI | Block menu and searchable-language Modal | 07 |
| 9 | TRUI-09 | Deep_Reader_UI | Async handoff, cancellation and stale-state guards | 08 |
| 10 | TRUI-10 | Deep_Reader_UI | Persisted multi-language drawer and local invalidation | 07, 09 |
| 11 | TRUI-11 | Deep_Reader_UI | Browser/real API acceptance | 06, 08..10 |

- [x] TRUI-01: Define registry-only interactive languages and persisted-result contracts.
  Priority: P0. Owner: section_tasks, with language registry/schema support.
  Acceptance: Use actual LanguageProfileRegistry codes excluding unknown; public source/target reject unregistered variants without changing the generic service. Define one result per block/target code, source provenance, partial/untranslatable rules, atomic replace/CAS/replay binding and minimal read/default-language DTOs. Freeze mandatory translation/summary cleanup and optional other-metadata rules. No duplicate registry or source text in public requests.
  Evidence required: Contract tests for registry parity, code rejection, profile override/missing language, language-key uniqueness, saved statuses and private-field exclusion. Existing stateless routes are not persistence evidence.
  Evidence: translation_records.py enforces exact registry codes and private source bindings; typed saved/read DTOs and minimal mutation IDs. Registry, replay, same/different-language CAS, profile defaults and partial/untranslatable tests pass on file/SQL; the generic text service retains its broader tag contract.
  Timestamp: 2026-10-26

## Translation Service Foundation (2026-10-26)

Scope: first-step backend service only; no UI/persistence delivery.
Subsequent block API work is tracked once as app TRANS-API-01 and main TRANS-API-02;
the four foundation tasks below do not count that follow-up implementation.
Foundation implementation/verification: 4/4 complete (100%). Live response-contract
checks pass; literary semantic accuracy is NOT certified (see TRANS-04 evidence).
Design: [translation contract](module-detailed-design.md#translation-service-foundation-2026-10-26).

- [x] TRANS-01: Define translation inputs, immutable results, errors and language tags.
  Acceptance: Explicit text/source/target; preserve script/region including Chinese variants; reject empty/unknown/malformed inputs. Future caller defaults source from existing profile with user override, never regeneration/detection.
  Evidence: translation_contracts.py immutable result, explicit error codes and strict language-tag normalization; all current base languages and Chinese script/region variants tested. Profile default remains documented caller responsibility, not a shipped UI control.
  Distinct-language correction: Shared guard rejects equal normalized codes before provider/capacity work; distinct script conversions remain valid in the generic service. 65 service/action/persistence tests pass. Live backup acceptance data/test-books/translation/20261026T145146Z-8dc0b6df/report.json passes five cases with backups unchanged; response checks do not certify literary accuracy.
  Timestamp: 2026-10-26
- [x] TRANS-02: Build versioned faithful-translation prompt and strict output contract.
  Acceptance: Exact source as data, no summary/invented reconstruction; completed/partial/untranslatable; reject malformed, extra or duplicate response keys and empty successful output.
  Evidence: translation_prompt_v1 encodes exact source as JSON data; translation_service rejects invalid result shapes and clear en/zh script mismatches. Live pure-symbol control exposed partial-versus-untranslatable ambiguity; explicit meaningful-content requirement fixed that control in two subsequent runs. Prompt instructions cannot certify semantic accuracy.
  Timestamp: 2026-10-26
- [x] TRANS-03: Implement provider-injected translation service with capacity and safe errors.
  Acceptance: Count the full prompt once and reserve the declared model maximum output for every translation; no source-length/output estimate, truncation or chunking. Dispatch that maximum without mutating shared defaults; unsupported providers must already use the same maximum or fail explicitly. Retain model input/shared-context checks. No document/profile/DB coupling or hidden retries. Metadata-only logging.
  Evidence: translation_service.py uses the injected LLMProvider only. 61 service/action/persistence tests pass, covering fixed maximum dispatch for short/long inputs, unchanged defaults, legacy-provider incompatibility, exact input/context limits, UTF-8 fallback, unavailable capabilities/counts and no fallback after provider failure. API routes and persistence are unchanged by this capacity correction.
  Capacity correction: The intermediate length-derived 4,762 allowance is superseded. The actual 1,562-character Chinese incident now completes with the model maximum of 32,768 allowed, versus the unchanged shared default of 3,276; five backed-up-book/control live checks pass with unchanged source hashes. Evidence: data/test-books/translation-capacity/incident-model-limit-result.json and data/test-books/translation/20261026T135402Z-58fc3dc0/report.json. This does not certify literary accuracy.
  Timestamp: 2026-10-26
- [x] TRANS-04: Verify contracts/failure paths and live translation on backed-up real books.
  Acceptance: Multilingual/script tags, OCR ambiguity, injection-shaped text, malformed output, capacity boundaries, provider failure and privacy tests. Use immutable backup excerpts with the configured real provider; report live results separately from deterministic tests and verify backup hashes unchanged.
  Evidence: 50 tests pass with real tokenizer/book opt-ins enabled and zero skips (16 new translation tests). accept_translation_books.py uses hash-verified Madame Bovary and Red Roulette backups, gpt-4.1-mini and existing local-env injection. Final data/test-books/translation/20261026T053241Z-6a232d39/report.json passes 5 response-contract checks (four translations and one synthetic unreadable control); backup hashes unchanged, no live book/DB/profile writes. Review in semantic-review.json identifies a Bovary archaic-idiom/pronoun mistranslation in Chinese; literary accuracy remains a known follow-up, not a passed quality gate. No UI/API/deployment acceptance claimed.
  Timestamp: 2026-10-26

## Summary And Note Delivery Index (2026-10-21)

This resumes the 2026-10-13 backlog, unrelated to TOC or enhancement prompt work.
Existing ancestor summaries and the checked standalone-summary planning item
did not constitute delivery of either public action. Original 13 tasks are
retained below/in their owners and now checked with implementation evidence.

| ID | Owner | Original task |
|---|---|---|
| SN-01 | section_tasks | Define standalone summary interaction contract and payload shape |
| SN-02 | section_tasks | Design summary prompt assembly with higher-level summary context |
| SN-03 | section_tasks | Reuse ancestor-summary readiness and staleness policy for summary generation |
| SN-04 | section_tasks | Implement summary service validation and insufficient-content behavior |
| SN-05 | section_tasks | Persist summary artifacts as hierarchy-aware reading interaction artifacts |
| SN-06 | section_tasks | Define note interaction contract and validation limits |
| SN-07 | section_tasks | Persist notes without colliding with current single-artifact interaction actions |
| SN-08 | api_schemas | Define summary interaction request/response schemas |
| SN-09 | api_schemas | Define note interaction request/response schemas with max-length validation |
| SN-10 | app | Add app orchestration methods for summary read/generate/refresh |
| SN-11 | app | Add app orchestration methods for user-authored notes |
| SN-12 | main | Expose summary reading-interaction route family |
| SN-13 | main | Expose note route family for user-authored annotations |

Gap tasks: SN-14..16 below; SN-17..20 in the UI checklist. Total 20
implementation tasks (backend 16, UI 4), 20/20 (100%) accepted on 2026-10-21.
Owner checkboxes and linked test evidence remain authoritative.
Recommended one-task-at-a-time order:
SN-01 -> SN-06 -> SN-08 -> SN-09 -> SN-07 -> SN-14 -> SN-11 -> SN-13 ->
SN-15 -> SN-17 -> SN-19 -> SN-02 -> SN-03 -> SN-04 -> SN-05 -> SN-10 ->
SN-12 -> SN-18 -> SN-16 -> SN-20.
Each owner remains authoritative; this table is a navigation/dependency index,
not a second checkbox list. Contract decisions precede persistence/UI implementation.

- [x] SN-14: Implement explicit note CRUD service and conflict handling.
  Acceptance: Validate target ownership and chosen text/count limits before writes; list/read never call LLM or prepare. Server-issued note IDs, stable ordering, update/delete concurrency and duplicate-submit behavior follow SN-06/09. Failed saves preserve existing notes; empty/missing/stale targets return explicit errors. No hidden autosave or generated-artifact collision.
  Evidence: `note_interaction_service.py`; real file/PostgreSQL service tests, route tests and live two-book five-level save/read/idempotency acceptance. Revision/token conflicts reject without writes; deletion epoch prevents delayed create resurrection.
  Timestamp: 2026-10-21
- [x] SN-15: Integrate summary/note lifecycle and stale-write protection.
  Acceptance: Reconcile new storage with existing document rename/delete, source/hash changes and confirmed enhancement outcomes. Unchanged/title-only retain data; confirmed structural replacement clears targeted-document interactions under the established full-clear policy, with notes included in consent inventory. Failure preserves data. Never silently reattach block notes by title/text similarity or let delayed writes recreate cleared data. Verify both supported persistence adapters; schema/migration work stays with its owner.
  Evidence: file/PostgreSQL note tests, atomic Summary/Note coexistence and delayed legacy writer protection; `test_summary_note_lifecycle.py` passes four real conditional-commit outcomes. `interaction_rename.py` rekeys without modifying user text; actual PostgreSQL rename route passes retention and conflict rollback. Delayed reparse-time writes are rejected by version/epoch guards. Authorized runtime deletion/rebuild of both backed-up books passed.
  Timestamp: 2026-10-21
- [x] SN-16: Accept backend composition and real-book summary/note workflows.
  Depends on: SN-01..15 as applicable; UI acceptance remains SN-20.
  Acceptance: Verify actual container/service/store wiring and all five target levels through isolated APIs/storage. Use immutable backed-up books and an authorized live provider for summary usefulness/language/context; note operations use zero LLM calls. Cover max-length boundary, concurrent edits, persistence/reload, source staleness, ancestor failure, read-no-generation, repeated generate reuse and lifecycle cleanup. Record actual routes/schemas and results in owner docs; mocks/skipped live prerequisites alone cannot close this task.
  Evidence: 32 contract/service/route/disposable-PostgreSQL tests plus four conditional-commit tests and one real rename-route test pass. `accept_summary_note_books.py` verifies immutable raw/DB/derived backups, actual authorized deletion/reupload/Common Fast parse, both languages and all ten target workflows. Live reports `accept-20261021T062938.json` and final deployed `accept-20261021T064438.json` pass; generation uses configured gpt-4.1-mini, repeated generate/read reuse saved artifacts. Private reports/sources remain ignored. Actual user-authorized runtime books are used for the destructive/live check; fault/lifecycle tests use disposable storage.
  Timestamp: 2026-10-21

## Purpose

This checklist records completed, code-confirmed or design-confirmed tasks for the `section_tasks` module.

It is used to:
- preserve module-level implementation memory
- reduce hallucination in future Codex tasks
- prevent context-window compression from losing completed work
- track future task completion explicitly

## Source Documents

- `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`
- `Deep_Reflective_Reader/proposal.md`
- `Deep_Reflective_Reader/high-level-design.md`
- `Deep_Reflective_Reader/section_tasks/`

## Rules

- Only completed work is listed as checked.
- Future work must not be added unless explicitly requested.
- If a new task is added later, it must first be added unchecked.
- Once completed, it must be checked in this file.
- Uncertain items must go to `Needs Confirmation`, not the completed checklist.

## Completed Checklist

- [x] Add task-unit content lookup support for frontend rendering
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: 新增 `TaskUnitContentDTO` 與 hierarchy-only `task_unit_id` 查詢能力；missing/duplicate 明確 fail-fast；未修改 task-layout DTO 的 content contract。

- [x] Add rich content blocks to task-unit content lookup response
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`
  Notes: 既有 `content: str` 保留，新增 additive `content_blocks`，且由 `TaskUnit.to_content_blocks()` 生成；task-layout response contract 未變更且不返回 `content_blocks`。

- [x] Add explicit segmented content-block option to task-unit content endpoint
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`
  Notes: 新增顯式 opt-in 參數 `segmented`；`segmented=true` 使用 shared `TaskUnit.segment_content_blocks()`，`segmented=false/省略` 保持 compatibility-safe 預設 block 行為；`content: str` 保留，不改 task-layout/API route/persistence contract。

- [x] Implements chapters-first task-layout DTO contracts and diagnostics DTO types.
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py; Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Important Data Structures / Contracts)`
  Notes: Task-layout contract is explicit at module level.

- [x] Implements hierarchy-first task unit resolution entry using effective hierarchy sections.
  Evidence: `Deep_Reflective_Reader/section_tasks/task_unit_resolver.py; Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Key Files)`
  Notes: Resolver path was aligned with hierarchy-first model.

- [x] Implements section task context lookup with hierarchy-only section resolution behavior.
  Evidence: `Deep_Reflective_Reader/section_tasks/section_task_context_builder.py; Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Known Legacy / Compatibility Behavior)`
  Notes: Legacy section fallback is disabled by default at context-builder path.

- [x] Documentation governance cleanup for hierarchy-first task-layout semantics
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Read/Write Boundary Matrix, Public API Boundary Clarification, Terminology Governance Audit)`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/progress.md`
  Notes: 已明確分離 task-layout projection/read path 與 artifact persistence write path，並固定 public chapters-first contract 與 diagnostics no-write-back 邊界。

- [x] Clarify artifact availability projection and task-layout boundary
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Artifact Governance and Projection Boundary, Terminology Governance Audit, Persistence / Side Effects)`; `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/progress.md`
  Notes: 明確分離 persisted hierarchy truth、artifact persistence write path、runtime availability projection、diagnostics projection 與 API DTO shape，並保持 no hidden mutation/no profile write-back。

- [x] Close terminology governance item: deprecate `artifact mirror` as formal contract wording
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Terminology Governance Audit, Terminology Validation Notes)`; maintainer decision in current documentation-governance task; `Deep_Reflective_Reader/progress.md`
  Notes: `artifact mirror` 僅保留為 historical/migration/compatibility reference；正式術語統一為 `transitional internal field`，並明確非 persistence authority/non-public-contract terminology。

- [x] Pass through content-block artifact target metadata safely in task-unit content response
  Evidence: `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`
  Notes: task-unit content endpoint 在保留 `content + content_blocks` 下新增 pass-through `artifact_target_refs`；metadata 僅允許最小 glossary keys（`source_hash`, `content_block_id`, `quote_span_start`, `quote_span_end`, `schema_version`）；不觸發 artifact repository read/write，不改 task-layout payload。

- [x] Document minimum artifact target metadata glossary for content endpoint pass-through
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Artifact Target Metadata Glossary and Target Constraints)`; `Deep_Reflective_Reader/section_tasks/module-checklist.md`; `Deep_Reflective_Reader/progress.md`
  Notes: 明確固定 metadata keys（`source_hash`, `content_block_id`, `quote_span_start`, `quote_span_end`, `schema_version`）、allowed target combinations（content_block 需 `task_unit_id + content_block_id`；task_unit 需 `task_unit_id`），並標示 metadata-only boundary；no source code changes in this documentation patch.

- [x] Prepare section_tasks segmentation design direction for future content-block projection behavior
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md (Future Direction Note: Content Block Segmentation Design Preparation)`; `Deep_Reflective_Reader/section_tasks/module-checklist.md`; `Deep_Reflective_Reader/progress.md`
  Notes: Documentation/design-preparation only; defined segmented content endpoint projection semantics, failure/validation boundaries, task_unit/content_block identity constraints, and artifact-target alignment guardrails; no runtime/API/task-layout/persistence changes.

- [x] Harden segmented task-unit content endpoint behavior and multilingual fixtures
  Evidence: `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_shared_task_unit_content_blocks.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `Deep_Reflective_Reader/progress.md`
  Notes: 強化 omitted/false/true segmented flag 行為矩陣、compatibility regression、deterministic block id/metadata key 驗證，並新增 CJK/mixed-format fixture coverage（Chinese/Japanese paragraph、mixed paragraph+list、heading-like、table-like）；未修改 task-layout payload/persistence/artifact repository/retrieval/LLM/evaluated_answer。

- [x] Suppress duplicated section/chapter heading line in segmented content endpoint projection
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; live API validation for `/documents/Madame%20Bovary/task-units/2703/content?segmented=true`
  Notes: `segmented=true` response no longer exposes a duplicated leading hierarchy title inside `content_blocks[0].content`; metadata spans remain mapped to original task-unit content. This is render projection only and does not change task-layout payload, parser authority, hierarchy truth, or artifact persistence.

- [x] Add lightweight parse provenance DTO to task-layout projection
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`
  Notes: `DocumentTaskLayout` carries optional `ParseProvenanceDTO` with requested/effective parser mode and fallback metadata. It does not add heavy content and does not alter Chapter -> Section -> Task Unit hierarchy rendering.

- [x] Add lightweight chapter/section anchor evidence to task-layout DTOs
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/scripts/test_task_layout_anchor_evidence_dto.py`
  Notes: `DocumentTaskLayoutChapterDTO` and `DocumentTaskLayoutSectionDTO` can carry optional `AnchorEvidenceDTO` for UI edit-existing prefill. The DTO supports page-range and char-range metadata, omits unset evidence to preserve current payload shape before API mapping, and excludes raw text, OCR text, geometry, and content blocks.

- [x] Define hierarchy-only reading interaction target resolver
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`.
  Notes: `ReadingTargetResolver` resolves document/book, chapter, section, and task-unit targets from `chapters[].sections[].task_units[]` only. It requires id-based targets, validates optional parent ids, rejects duplicate hierarchy matches, rejects title-primary lookup, and does not fall back to root `sections[]` or `structure_nodes`.
  Timestamp: 2026-10-08

## Needs Confirmation

No unresolved confirmation items identified in this pass.

## Future Task Policy

New future tasks for this module must be added here first as unchecked items:

- [x] Support content-block-level interaction targeting
  Evidence: completed fine-grained content-block tasks in this checklist, including public target schema, resolver read-model activation, stale source policy, hierarchy-first content-block resolution, source-context slicing, block-level preflight/limits, block-safe artifact persistence, artifact-aware context policy, generic route exposure, and backend-to-frontend target handoff; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/main.py`; route and service regressions listed under those completed subitems.
  Notes: This coarse planning item is now closed by the completed decomposition below. Content blocks are supported as reading-interaction targets through id-based `content_block` request targets and hierarchy-owned parent task-unit validation, while remaining non-hierarchy render/interaction identities. This does not add content blocks to `/documents/task-layout`, does not revive root `sections[]` / `structure_nodes`, and does not make UI state backend truth.
  Timestamp: 2026-10-11
- [x] Define content-block artifact availability projection
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `python3 -m py_compile Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: Task-unit content responses now auto-project lightweight `interaction_availability` slots for canonical content blocks when the app interaction dependencies are configured. Analysis and quiz slots read current artifact state, critical-thinking reads the latest matching current session, and missing state is represented as `not_generated`; no artifact payload, block text, secondary context text, UI state, placeholder save, generation, or task-layout mutation is introduced. Segmented render blocks that are not yet canonical resolver targets skip availability projection, leaving segmented artifact-target alignment to its dedicated future task.
  Timestamp: 2026-10-11
- [x] Preserve lightweight task-layout metadata contract
  Evidence: `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py Deep_Reflective_Reader/section_tasks/document_task_layout.py`.
  Notes: Task-layout regression coverage now verifies that a document whose task units contain content blocks, artifact target refs, and block interaction availability still exposes only lightweight task-unit metadata plus existing summary/quiz availability through `/documents/task-layout`. The task-layout payload must not include `content_blocks`, block `interaction_availability`, `artifact_target_refs`, quote span metadata, block text, interaction artifact payloads, or UI state; rich block data remains on the on-demand task-unit content endpoint.
  Timestamp: 2026-10-11
- [x] Define segmented content-block endpoint projection semantics
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `python3 -m py_compile Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/shared/task_unit_model.py Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`.
  Notes: `segmented=true` task-unit content responses now have documented and regression-tested projection semantics: deterministic per-task-unit block ids after heading trim, raw `content` suppressed unless `include_raw_content=true`, quote-span/source-hash metadata preserved, OCR display normalization declared when applied, and no automatic artifact refs or interaction availability invented for segmented render blocks. Segmentation remains a read-only runtime projection and does not add block payloads to `/documents/task-layout`, mutate hierarchy/profile/task-layout state, or complete segmented artifact-target alignment.
  Timestamp: 2026-10-11
- [x] Define duplicate/missing content-block validation behavior
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`.
  Notes: Content-block target validation is now documented and regression-tested as fail-fast resolver behavior. `content_block` targets require `task_unit_id + content_block_id`; non-content-block targets reject `content_block_id`; parent chapter/section mismatches, missing block ids, duplicate block ids inside the resolved task unit, and stale source evidence all produce explicit errors. Resolver identity remains hierarchy-owned and does not fall back to title text, UI row position, segmented render order, root `sections[]`, `structure_nodes`, or hidden mutation.
  Timestamp: 2026-10-11
- [x] Define segmented block artifact-target alignment behavior
  Evidence: `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_target_resolver.py Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`.
  Notes: Segmented render blocks are now accepted as content-block interaction targets when the hierarchy-resolved parent task unit can deterministically reconstruct the same segmented read model. Reading-interaction artifact targets still resolve through hierarchy-first task-unit ownership; explicit custom `TaskUnit.content_blocks` remain accepted when their ids do not collide with segmented render ids. Segmented endpoint responses still do not invent `artifact_target_refs`, placeholder artifacts, UI state, or artifact payloads.
  Timestamp: 2026-10-12
- [x] Define public reading-interaction target schema for content-block targets.
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`.
  Notes: Shared API schema accepts `target_type=content_block` with required `task_unit_id + content_block_id` and optional parent consistency ids. Route mapping preserves `content_block_id` through the app boundary, and resolver support now accepts hierarchy-owned segmented task-unit content block ids without making content blocks persisted hierarchy levels or adding block payloads to `/documents/task-layout`.
  Timestamp: 2026-10-12
- [x] Activate content-block read-model source for resolver validation.
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`.
  Notes: Resolver validation read model now accepts deterministic segmented task-unit content blocks reconstructed from the hierarchy-resolved task unit, using the same heading-trim/reindex/OCR-display normalization semantics as the task-unit content endpoint. Explicit custom `TaskUnit.content_blocks` are also accepted when their ids do not collide with segmented render ids. The resolver still does not read the relational `content_blocks` table directly or use visible UI row order/title text/retrieval/LLM classification as authority.
  Timestamp: 2026-10-12
- [x] Define source hash and stale-content policy for content-block targets.
  Evidence: `Deep_Reflective_Reader/section_tasks/artifact_validity.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/artifact_validity.py Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`.
  Notes: Content-block source evidence policy now treats missing client source evidence as current, but supplied `source_hash` and `source_structure_version` must match the selected block metadata. Missing metadata for supplied evidence or mismatched evidence returns `ReadingInteractionTargetValidity.stale(...)`, so shared service preflight surfaces `stale_target` before LLM generation instead of hard-failing schema validation or silently regenerating against stale block evidence.
  Timestamp: 2026-10-11
- [x] Define lightweight block-level artifact availability contract for UI menus.
  Evidence: `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `python3 -m py_compile Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/shared/task_unit_model.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`.
  Notes: Content-block responses can carry optional `interaction_availability` with menu-ready `insight`, `quiz`, and `critical_thinking` slots. Each slot is limited to interaction type, status, artifact/session id, timestamps, and reason; schema tests reject artifact payload, block text, UI state, invalid slot type, and missing required reason. Availability may be populated from resolver-backed artifact/session reads for accepted segmented block ids without adding block payloads to `/documents/task-layout`.
  Timestamp: 2026-10-12
- [x] Resolve content-block targets through hierarchy-first task-unit ownership.
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`; route regression execution for analysis, quiz, and critical-thinking interaction routes; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py Deep_Reflective_Reader/app/section_task_coordinator.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/api_schemas.py Deep_Reflective_Reader/scripts/test_reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py Deep_Reflective_Reader/scripts/test_reading_interaction_api_schemas.py`.
  Notes: `content_block` targets now resolve through the hierarchy-resolved parent `task_unit_id` and optional chapter/section consistency checks, using the segmented task-unit content read model for block lookup. Missing blocks, duplicate block ids within the accepted read model, parent mismatches, and supplied stale source evidence fail fast. Response/service/common-artifact identity preserves `content_block_id`; selected block text is assigned to `ResolvedReadingTarget.content`.
  Timestamp: 2026-10-12
- [x] Build content-block source context for reading-interaction services.
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_target_resolver.py Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`.
  Notes: Content-block resolution now assigns the selected `TaskUnitContentBlock.content` to `ResolvedReadingTarget.content` as the primary source context while preserving parent task-unit/chapter/section metadata. It does not concatenate parent task-unit or sibling block content; that remains reserved for the explicit artifact-aware secondary-context policy task.
  Timestamp: 2026-10-11
- [x] Define block-level preflight thresholds and generation limits.
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`.
  Notes: Analysis, quiz, and critical-thinking services now have content-block regression coverage for readable blocks and tiny/insufficient blocks. The shared readable-content preflight keeps the default `min_content_chars=20` and `min_alnum_chars=8`, so tiny blocks return reasoned `insufficient_content` without generator calls. Quiz now defines an explicit `content_block` max of `1`, lower than the task-unit default of `3`, and caps generated quiz items to that limit. Source budget remains bounded to the selected block text; parent/sibling context is still reserved for the explicit artifact-aware context policy task.
  Timestamp: 2026-10-11
- [x] Persist block-level interaction artifacts without colliding with task-unit artifacts.
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: Analysis and quiz current-artifact ids now append an explicit `content_block::<content_block_id>` segment when block identity is present, and generated critical-thinking session ids include the same segment before their UUID suffix. Artifact target metadata still preserves parent task-unit identity plus `content_block_id`, and store matching compares `content_block_id` so parent task-unit requests cannot read matching block-level artifacts or sessions. Artifact persistence remains interaction output under repository/coordinator boundaries; it does not mutate hierarchy truth, task-layout, profile diagnostics, or parser metadata.
  Timestamp: 2026-10-11
- [x] Define artifact-aware context policy for content-block targets.
  Evidence: `Deep_Reflective_Reader/context/artifact_aware_context.py`; `Deep_Reflective_Reader/scripts/test_artifact_aware_context_builder.py`; `Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`; `Deep_Reflective_Reader/scripts/test_referenced_artifact_metadata_persistence.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_artifact_aware_context_builder.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_referenced_artifact_metadata_persistence.py`; `python3 -m py_compile Deep_Reflective_Reader/context/artifact_aware_context.py Deep_Reflective_Reader/scripts/test_artifact_aware_context_builder.py Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`.
  Notes: `content_block` targets now have an explicit artifact-aware context policy: parent task-unit artifacts for the same `task_unit_id` may be injected as compact secondary context, while sibling `content_block` artifacts are excluded until a separate sibling-context policy exists. The selected block remains the primary `request.target.content`; persisted artifact metadata records bounded provenance only and does not store secondary context text or child payloads.
  Timestamp: 2026-10-11
- [x] Expose generic reading-interaction routes for content-block targets.
  Evidence: `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py Deep_Reflective_Reader/main.py Deep_Reflective_Reader/api_schemas.py`.
  Notes: Generic insight read/generate/refresh, quiz read/generate/refresh, and critical-thinking read/generate-question/submit-answer/retry-evaluation routes now have content-block route-level regression coverage. The routes reuse shared reading-interaction schemas/envelopes, preserve `content_block_id` through app dispatch and public envelopes, avoid legacy section/chapter quiz dispatch, and do not introduce UI-state fields or route-local target variants.
  Timestamp: 2026-10-11
- [x] Hand off backend content-block target contract to UI per-block menus.
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `Deep_Reflective_Reader/api_schemas.module-detailed-design.md`; `Deep_Reflective_Reader/main.module-detailed-design.md`; `Deep_Reader_UI/module-detailed-design.md`; `Deep_Reader_UI/module-checklist.md`; `Deep_Reflective_Reader/api_schemas.py`; `Deep_Reflective_Reader/shared/task_unit_model.py`; route regression coverage for insight, quiz, and critical-thinking content-block targets.
  Notes: Backend-to-frontend handoff now defines the stable per-block mapping: use task-unit content response parent ids plus `content_blocks[].block_id` as reading-interaction `target.content_block_id`, with optional `metadata.source_hash` as stale-target evidence. UI can plan `ContentBlockView` per-block `MoreVert` menus without silently mapping block actions to the parent task unit. This does not implement UI menus, add content blocks to `/documents/task-layout`, make content blocks hierarchy nodes, or make UI menu/drawer/draft state backend truth.
  Timestamp: 2026-10-11
- [x] Fix book/document target readable-content aggregation for insight, quiz, and critical-thinking generation.
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_target_resolver.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`.
  Notes: `ReadingTargetResolver` now assembles document/book, chapter, and section source context from hierarchy task-unit content, falling back only to hierarchy section content when a section has no task-unit content. Regression coverage proves document targets with empty `raw_text` still expose readable hierarchy content and do not backfill from legacy root `sections[]`.
  Timestamp: 2026-10-11
- [x] Align critical-thinking question and evaluation language with document profile language.
  Evidence: `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_app_reading_interaction_orchestration.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`.
  Notes: Reading interaction requests now carry profile-first `document_language` metadata with structured-document language fallback. `CriticalThinkingLLMGenerator` turns that advisory metadata into an output-language instruction for both generated questions and answer evaluations while preserving strict JSON validation, target identity validation, and the existing session lifecycle.
  Timestamp: 2026-10-11
- [x] Define target-agnostic reading interaction service contracts
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/reading_target_resolver.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`.
  Notes: Adds `ReadingInteractionRequest`, `ReadingInteractionArtifact`, and `ReadingInteractionService` Protocol. Contracts accept resolved reading targets, validate interaction types/statuses, preserve hierarchy target metadata, allow reasoned `insufficient_content`, scope critical-thinking-only statuses, reject empty successful artifacts, and do not own route mapping or persistence internals.
  Timestamp: 2026-10-08
- [x] Implement analysis interaction service with strict JSON validation
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`.
  Notes: `AnalysisInteractionService` accepts a resolved reading interaction request, fast-paths insufficient readable content before calling the generator, validates JSON/dict output for non-empty `summary`, `reasoning`, and `explanation`, records schema/prompt/context metadata, returns completed artifacts only for valid payloads, and maps invalid JSON or missing fields to `generation_failed` rather than successful artifacts.
  Timestamp: 2026-10-08
- [x] Add analysis read/generate split orchestration
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`.
  Notes: `AnalysisInteractionOrchestrator` separates persisted read from explicit generation. `read(...)` returns the current artifact or `not_generated` without generator calls or placeholder persistence; `generate(...)` reuses existing artifacts unless `refresh=True`, persists only `completed` and `insufficient_content` analysis artifacts, and leaves `generation_failed` results unpersisted.
  Timestamp: 2026-10-08
- [x] Add quiz read/generate split orchestration
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`.
  Notes: `QuizInteractionOrchestrator` separates persisted read from explicit generation. `read(...)` returns the current artifact or `not_generated` without generator calls or placeholder persistence; `generate(...)` reuses existing artifacts unless `refresh=True`, persists only `completed` and `insufficient_content` quiz artifacts, and leaves `generation_failed` results unpersisted.
  Timestamp: 2026-10-08
- [x] Implement quiz interaction service with configured target-level limits
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`.
  Notes: `QuizInteractionService` passes valid quiz types plus target-level max items to the generator, accepts fewer-than-max outputs, enforces default/configured limits for task-unit/section/chapter/document targets, validates short-answer/multiple-choice/true-false answer payloads, fast-paths insufficient readable content without generator calls, and does not own route mapping or persistence internals.
  Timestamp: 2026-10-08
- [x] Implement critical-thinking session service
  Evidence: `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`.
  Notes: `CriticalThinkingSessionService` implements the first-version question -> answer -> evaluation lifecycle without question pools. It generates one persisted-session-shaped question artifact, accepts optional delayed user answer submission, validates strict evaluation output, marks success as `completed`, preserves question/answer on `evaluation_failed` for retry, uses fixed service-level instructions for stable prompt behavior, fast-paths insufficient readable content, and does not own route mapping or persistence internals.
  Timestamp: 2026-10-08
- [x] Add interaction artifact validity and insufficient-content semantics
  Evidence: `Deep_Reflective_Reader/section_tasks/artifact_validity.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`.
  Notes: Adds shared `ReadingInteractionValidityPolicy` and `ReadingInteractionTargetValidity` preflight semantics. Analysis, quiz, and critical-thinking generation now report stale target context as `stale_target` with a required reason before generator calls, keep insufficient readable content as `insufficient_content` with required reason, and preserve service-level route/persistence separation.
  Timestamp: 2026-10-08
- [x] Add lower-level artifact reference policy for higher-level generation
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/context/artifact_aware_context.py`; `Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`.
  Notes: Analysis, quiz, and critical-thinking generation can consume compact lower-level artifact summaries through an `artifact_context_provider`. The generated request exposes this as `secondary_context` while preserving `target.content` as the primary source text; artifact metadata records provenance only (`referenced_artifact_ids/types/target_levels`, coverage, deduplication/abstraction hints) and does not persist child context text or raw child payloads. Empty child artifacts do not block generation.
  Timestamp: 2026-10-08
- [x] Add quiz deduplication behavior from lower-level artifacts
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_deduplication_from_lower_artifacts.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_deduplication_from_lower_artifacts.py`.
  Notes: Quiz generation appends fixed deduplication guidance when lower-level quiz/concept coverage signals exist, records guidance metadata without storing secondary context text or child payloads, preserves primary target content, does not concatenate child quiz items into higher-level payloads, and rejects exact repeats of lower-level focus phrases when validation can determine the duplicate.
  Timestamp: 2026-10-08
- [x] Add critical-thinking learning-continuity behavior from lower-level sessions
  Evidence: `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_abstraction_from_lower_sessions.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_abstraction_from_lower_sessions.py`.
  Notes: Critical-thinking question generation appends fixed learning-continuity guidance when lower-level session/focus/outcome abstraction signals exist, preserves the base question instruction, preserves primary target content, records guidance metadata without storing secondary context text or child payloads, and still produces one generated question for the current target.
  Timestamp: 2026-10-08
- [x] Persist artifact reference metadata for generated interaction artifacts
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_referenced_artifact_metadata_persistence.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_referenced_artifact_metadata_persistence.py`.
  Notes: Analysis, quiz, and critical-thinking generated artifacts now persist top-level `metadata.artifact_reference` with referenced artifact ids, types, target levels, coverage counts, and deduplication/abstraction flags. The metadata mirrors bounded provenance from `context.artifact_context` without storing secondary context text or child payloads; critical-thinking answer/evaluation lifecycle preserves the same reference metadata.
  Timestamp: 2026-10-08
- [x] Map reading interaction artifacts to the common artifact entity
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_common_artifact.py`; `Deep_Reflective_Reader/shared/common_artifact_model.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`; `.venv` execution of `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_common_artifact_model.py`.
  Notes: Adds adapter functions for `ReadingInteractionArtifact <-> CommonArtifact` so `analysis`, `quiz`, and `critical_thinking_session` outputs share one artifact entity shape while preserving document/chapter/section/task-unit target metadata. The adapter does not own route mapping or persistence internals.
  Timestamp: 2026-10-08
- [x] Add document-backed analysis interaction generator/store vertical slice
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: Adds the first concrete backend adapter pair for the analysis/insight vertical slice. `AnalysisInteractionLLMGenerator` adapts the configured LLM provider to strict JSON insight generation over one resolved target, and `DocumentReadingInteractionArtifactStore` persists current analysis artifacts as shared `CommonArtifact` payloads under document task artifact metadata while keeping hierarchy truth and repository writes outside `section_tasks/`.
  Timestamp: 2026-10-10

- [x] Add document-backed quiz and critical-thinking interaction runtime adapters
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_container_wiring.py`.
  Notes: `QuizInteractionLLMGenerator` and `CriticalThinkingLLMGenerator` adapt the configured LLM provider for strict JSON service validation. `DocumentReadingInteractionArtifactStore` now persists current quiz artifacts and critical-thinking sessions through the shared common artifact metadata path, stamps quiz artifact ids, generates/preserves critical-thinking session ids, and validates target identity on session reads. This does not mutate task-layout, profile diagnostics, parser metadata, or hierarchy truth.
  Timestamp: 2026-10-10

- [x] Normalize quiz multiple-choice `options` alias from LLM output
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`.
  Notes: The quiz LLM prompt now instructs models to emit canonical `choices` for multiple-choice items, while service validation accepts model-emitted `options` as an alias and normalizes it to canonical `choices` before persistence and route response mapping. This fixes generation failures caused by frontend/API wording leaking into model output without relaxing quiz item type, answer, or minimum-choice validation.
  Timestamp: 2026-10-10

- [x] Tolerate wrapped critical-thinking JSON model output
  Evidence: `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_interaction_routes.py`.
  Notes: Critical-thinking prompts now explicitly forbid markdown/code fences and surrounding prose, while service parsing can extract the first JSON object from fenced or model-prefixed output before applying the same strict question/evaluation field validation. Free-form output without a JSON object still fails as generation/evaluation failure.
  Timestamp: 2026-10-10
- [x] Tolerate wrapped analysis and quiz JSON model output
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_routes.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_routes.py`.
  Notes: Analysis and quiz generation now parse strict JSON objects directly, fenced JSON objects, or the first JSON object after model-prefixed text before applying the same schema, required-field, quiz item, answer, and limit validation. Non-JSON output and structurally invalid payloads still fail as `generation_failed`.
  Timestamp: 2026-10-11
- [x] Recheck persisted insufficient-content analysis and quiz artifacts on read and explicit generate
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_orchestrator.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_orchestrator.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_read_generate_split.py`; `Deep_Reflective_Reader/scripts/test_app_reading_interaction_persistence_contract.py`; live API validation for `/documents/reading-interactions/insight/refresh` and `/documents/reading-interactions/insight/generate` over document target `许三观卖血记`.
  Notes: Read still never calls LLM or writes placeholders, but persisted `insufficient_content` artifacts are preflight-rechecked against the current resolved target. If content is now readable, read returns `not_generated` and explicit generate regenerates; if content remains too small/noisy, the insufficient fast path is preserved without LLM calls. Completed artifacts remain reusable current artifacts.
  Timestamp: 2026-10-11
- [x] Cap overlong quiz model output to target-level max items
  Evidence: `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; live API validation for `/documents/reading-interactions/quiz/generate` over document target `许三观卖血记`.
  Notes: Quiz generation now caps model-overrun item arrays to the configured target-level max before strict per-item validation. This preserves item type, answer, choice/options normalization, and non-empty payload validation while avoiding document-level failure when the model emits a few extra otherwise valid questions.
  Timestamp: 2026-10-11
- [x] Preserve section-scoped task-layout ownership for TOC-derived hierarchy
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/app/section_task_coordinator.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `PYTHONPATH=. .venv/bin/python scripts/test_task_unit_content_endpoint.py`.
  Notes: Task-layout projection consumes effective `chapters[].sections[].task_units[]` ownership and exposes section-scoped task-unit metadata only. TOC-aware parsing may change section boundaries upstream, but task-layout does not merge content across sections or create a second ownership model.

- [x] Define task-layout consumption contract for page/layout-derived hierarchy
  Evidence: `Deep_Reflective_Reader/section_tasks/document_task_layout.py`; `Deep_Reflective_Reader/main.py`; `Deep_Reflective_Reader/scripts/test_task_layout_anchor_evidence_dto.py`; `Deep_Reflective_Reader/scripts/test_task_unit_content_endpoint.py`; `Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_task_layout_anchor_evidence_dto.py`; `PYTHONPATH=. .venv/bin/python scripts/test_task_unit_content_endpoint.py`.
  Notes: Task-layout consumes only the validated active hierarchy and may expose lightweight `anchor_evidence` as advisory prefill metadata. It does not reconstruct TOC structure from orientation, reading order, TOC scores, OCR/page text, geometry, root `sections[]`, or `structure_nodes`.

- [x] Define ancestor summary artifact contract for reading-interaction prompt context
  Evidence: `Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`.
  Notes: Added pure contract types for hierarchy-aware ancestor summary targets, compact summary artifacts, and prompt-context provenance metadata. The contract records target identity, schema version, prompt instruction version, source hash / structure version, language metadata, generated timestamp, and artifact id while excluding raw ancestor source text from serialized prompt metadata. It does not implement readiness/staleness, generation, persistence wiring, prompt assembly, or external research.
  Timestamp: 2026-10-12

- [x] Implement ancestor summary readiness and staleness policy
  Evidence: `Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`.
  Notes: Added pure readiness/staleness policy for ancestor summaries. `AncestorSummaryRequirement`, `AncestorSummaryReadinessResult`, and `evaluate_ancestor_summary_readiness(...)` classify existing summaries as `reusable`, `missing`, `stale`, or `refresh_required` by comparing hierarchy target identity, schema version, prompt instruction version, source structure version, source hash, document language, and explicit refresh intent. The policy does not use UI state, title lookup, root `sections[]`, `structure_nodes`, LLM generation, repository writes, or hidden task-layout/profile mutation.
  Timestamp: 2026-10-12

- [x] Add on-demand ancestor summary preparation for explicit generate / refresh flows
  Evidence: `Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`.
  Notes: Added `AncestorSummaryPreparationService` with read-only current-summary lookup and generator protocol boundaries. Preparation is allowed only for explicit `generate` or `refresh` operations; read-like operations fail before reader/generator calls. Generate reuses reusable summaries and generates missing/stale summaries in memory; refresh forces regeneration. Generated summaries are revalidated against the current requirement before entering prompt context. This task does not persist summaries, wire routes, or assemble prompts for analysis/quiz/critical-thinking generators.
  Timestamp: 2026-10-12

- [x] Persist ancestor summaries through hierarchy-aware derived-resource storage
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py Deep_Reflective_Reader/section_tasks/reading_interaction_artifact_store.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_store.py`.
  Notes: Added `DocumentAncestorSummaryArtifactStore` as a document-backed derived-resource store for ancestor summaries. It saves and reads `AncestorSummaryArtifact` payloads under `DocumentTaskArtifacts.metadata["ancestor_summary_artifacts"]`, keyed by document id, target level, and target id, with optional `doc_name` on the requirement for repository addressing. The store preserves hierarchy truth, task-layout projection, profile diagnostics, parser metadata, content-block segmentation state, and does not create `reading_interaction_artifacts` entries.
  Timestamp: 2026-10-12

- [x] Assemble block-level prompts with evidence-priority context sections
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py Deep_Reflective_Reader/section_tasks/quiz_interaction_llm_generator.py Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`.
  Notes: `ReadingInteractionRequest` now carries optional ancestor prompt context, and shared prompt assembly labels evidence-priority rules, target identity, primary source, ancestor summaries, document profile, and secondary artifact context. Analysis, quiz, and critical-thinking question generators use the helper while keeping selected target text as primary evidence and excluding raw ancestor source metadata from prompts. This task does not wire route-level ancestor preparation, ancestor-context artifact metadata persistence, degraded-mode policy, or external research.
  Timestamp: 2026-10-12

- [x] Record ancestor context metadata on generated interaction artifacts
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`.
  Notes: Generated analysis, quiz, and critical-thinking artifacts now persist top-level `ancestor_summary_context` provenance containing context mode/status, summary artifact ids, summary target levels/ids, missing/stale target levels, pruned reason, and primary source target identity. Metadata intentionally excludes ancestor summary text, raw ancestor source text, and child payloads; critical-thinking answer/evaluation lifecycle preserves the same bounded metadata.
  Timestamp: 2026-10-12

- [x] Define missing ancestor summary failure / degraded-mode semantics
  Evidence: `Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/ancestor_summary_context.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`.
  Notes: `AncestorSummaryPreparationService.prepare(...)` now defaults to fail-fast semantics via `AncestorSummaryPreparationError` when generation fails or produces stale output, preventing silent full-context claims. Callers may explicitly choose `failure_policy="degraded"` to receive partial prompt context with failed requirements omitted and bounded preparation failure metadata recording target level/id, readiness status, reason, and error type without raw ancestor text or summary text.
  Timestamp: 2026-10-12

- [x] Enforce no-external-research default for reading interactions
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`.
  Notes: Shared evidence-priority prompt context now includes a default instruction forbidding web search, external research, outside facts, or unstated background knowledge unless an explicit `external_research` mode is provided. Analysis, quiz, and critical-thinking question prompts inherit the guardrail through the shared context; critical-thinking answer evaluation also includes the same default instruction. This does not implement external research mode.
  Timestamp: 2026-10-12

- [x] Design explicit external_research mode with provenance and source labelling
  Evidence: `Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_service_contracts.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_quiz_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_service_contracts.py Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py Deep_Reflective_Reader/section_tasks/quiz_interaction_service.py Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Added explicit opt-in `ExternalResearchContext` and `ExternalResearchSourceReference` contracts requiring labelled sources and bounded usage scope. Prompt assembly renders source-labelled external research context only when the request carries explicit mode, keeps it subordinate to primary source evidence, and generated analysis/quiz/critical-thinking artifacts persist only external research provenance metadata. This does not implement external search providers, source fetching, or external research generation orchestration.
  Timestamp: 2026-10-12

- [x] Add regression coverage for ancestor context and read/no-generate boundaries
  Evidence: `Deep_Reflective_Reader/scripts/test_ancestor_context_regression_boundaries.py`; `Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`; `Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_context_regression_boundaries.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_ancestor_context_regression_boundaries.py Deep_Reflective_Reader/scripts/test_ancestor_summary_context_contract.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`.
  Notes: Added focused regression coverage proving read paths with ancestor context do not call interaction generators or persist placeholders, read-like ancestor preparation is rejected before reader/generator side effects, explicit generate preparation records bounded metadata without raw ancestor text, prompt assembly excludes raw ancestor metadata, external research remains default-off, and explicit external research is labelled and subordinate to primary source evidence. This task adds coverage only and does not change runtime behavior.
  Timestamp: 2026-10-12

- [x] Tighten analysis/insight semantic contract away from summary behavior
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Analysis prompt version advanced to `analysis_interaction_prompt_v2` and now explicitly states that insight is not a summary action, should not primarily recap what happens, and uses the existing strict JSON `summary` field as a short insight thesis rather than a plot summary or section overview. This preserves the current schema and leaves deeper textual-detail, complexity/tension, anti-recap guardrails, and standalone summary-action planning to separate checklist items.
  Timestamp: 2026-10-12

- [x] Add analysis prompt instructions for concrete textual details
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Analysis prompt version advanced to `analysis_interaction_prompt_v3` and now requires the insight to be grounded in one to three concrete textual details from the `Primary Source`, naming examples such as action, object, bodily condition, metaphor, diction, narrative angle, or ambiguity. This task only adds concrete-detail grounding; complexity/tension moves and anti-recap guardrails remain separate checklist items.
  Timestamp: 2026-10-12

- [x] Add analysis prompt instructions for complexity and tension moves
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Analysis prompt version advanced to `analysis_interaction_prompt_v4` and now asks the model to explain how selected primary-source details complicate or correct a simple reading, then identify a tension or contrast when supported by the primary source. This task adds prompt-level complexity/tension requirements only; stronger anti-recap guardrails and broader regression consolidation remain separate checklist items.
  Timestamp: 2026-10-12

- [x] Add analysis prompt guardrails against plot-summary primary output
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py`; `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/analysis_interaction_llm_generator.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Analysis prompt version advanced to `analysis_interaction_prompt_v5` and now explicitly rejects output dominated by plot recap, chapter overview, "this section mainly says" framing, or generic thematic summary. The prompt still allows brief orientation only when needed to anchor the insight, preserving the current strict JSON schema.
  Timestamp: 2026-10-12

- [x] Add regression coverage for deeper insight prompt requirements
  Evidence: `Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/reading_interaction_prompt_context.py Deep_Reflective_Reader/scripts/test_reading_interaction_prompt_context.py`.
  Notes: Regression coverage now asserts that `AnalysisInteractionLLMGenerator` includes insight-as-thesis wording, concrete textual detail grounding, complexity and tension moves, anti-recap guardrails, no-external-research default, document-language guidance, and evidence-priority ordering from Primary Source to Ancestor Summaries to Document Profile. Shared prompt context now renders document language in the Document Profile section when available.
  Timestamp: 2026-10-12

- [x] Plan future standalone summary interactive action separately from insight
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `Deep_Reflective_Reader/section_tasks/module-checklist.md`; `git diff --check -- Deep_Reflective_Reader/section_tasks/module-detailed-design.md Deep_Reflective_Reader/section_tasks/module-checklist.md`.
  Notes: Future summary action is now documented as a separate interaction type with its own route/API schema decisions, artifact identity, output schema version, prompt instruction version, and frontend presentation rules. The plan distinguishes summary's compression/recall job from insight's interpretive close-reading job, allows infrastructure reuse only at service boundaries, and forbids weakening `analysis` into mixed summary-plus-insight behavior or renaming `analysis.payload.summary` without an explicit compatibility plan.
  Timestamp: 2026-10-12

- [x] Add critical-thinking evaluation rubric for information gain
  Evidence: `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_session_service.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py Deep_Reflective_Reader/section_tasks/critical_thinking_llm_generator.py Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`.
  Notes: Critical-thinking answer evaluation now includes information-gain rubric wording in the fixed evaluation instruction: low-information answers that copy or repeat the question, primary source, existing insight, or uncited borrowed viewpoints should score lower, while evidence-bound distinctions, reframings, uncertainty reduction, and productive surprise should score higher. The task intentionally keeps the existing strict JSON fields and leaves explicit payload-shape decisions to the next checklist item.
  Timestamp: 2026-10-13

- [x] Decide critical-thinking evaluation payload shape for information gain
  Evidence: `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `Deep_Reflective_Reader/section_tasks/critical_thinking_session_service.py`; `git diff --check -- Deep_Reflective_Reader/section_tasks/module-detailed-design.md Deep_Reflective_Reader/section_tasks/module-checklist.md`.
  Notes: The current-version payload decision is feedback-only plus the existing optional numeric `score`: `information_gain`, `originality`, `critical_reasoning_quality`, and `productive_surprise` remain rubric concepts reflected in `feedback`, `strengths`, `improvements`, and `score`, not public API fields, persisted metadata keys, route request fields, or frontend contract fields. Any future machine-readable rubric fields require a separate schema-versioned task.
  Timestamp: 2026-10-13

- [x] Add critical-thinking information-gain regression pairs
  Evidence: `Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `Deep_Reflective_Reader/section_tasks/module-detailed-design.md`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_critical_thinking_llm_generator.py`.
  Notes: Generator prompt regression now includes paired examples: a low-information answer that mostly repeats the primary source, and a higher-information answer that introduces a supported distinction while acknowledging uncertainty. The test verifies both prompts carry low/high information-gain guidance and preserve the current strict JSON contract; it intentionally does not claim deterministic LLM scoring.
  Timestamp: 2026-10-13

- [x] Define standalone summary interaction contract and payload shape
  Evidence needed: `section_tasks` defines a `summary` interaction type, schema/prompt version policy, target levels, strict payload fields, and status semantics distinct from `analysis`.
  Notes: Summary is compression/recall support, not interpretive insight; it may reuse target resolution and common artifact infrastructure but must not overwrite or weaken analysis artifacts.
  Evidence: `summary_note_contracts.py`, shared interaction type registration and `scripts/test_summary_note_contracts.py` (5 passing tests). Strict headline/body/key_points, independent versions and existing five-level target/status contract.
  Timestamp: 2026-10-21

- [x] Design summary prompt assembly with higher-level summary context
  Evidence needed: prompt/context contract uses the selected target full resolved text as primary source and includes higher-level summaries as labelled advisory context without concatenating raw ancestor text.
  Notes: Desired chain is content_block -> task_unit summary -> section summary -> chapter summary -> document profile; task_unit -> section -> chapter -> profile; section -> chapter -> profile; chapter -> profile.
  Evidence: `summary_interaction_service.py`; full-primary prompt, profile language, no research, source abstention and actual provider capacity checks. `test_summary_interaction_service.py` and live ten-target generation pass.
  Timestamp: 2026-10-21

- [x] Reuse ancestor-summary readiness and staleness policy for summary generation
  Evidence needed: summary generation can reuse fresh higher-level summaries, generate missing/stale higher-level summaries only during explicit generate/refresh, and record bounded context provenance.
  Notes: Public summary artifacts and internal ancestor-summary cache should share compatible payload semantics where possible while avoiding divergent duplicate summaries for the same target.
  Evidence: `SummaryInteractionService` adapts public persisted summaries to `AncestorSummaryArtifact` and existing readiness checks; recursive parent generation is explicit, refresh affects only selected target. No second writable cache; read/reuse/parent-order tests pass.
  Timestamp: 2026-10-21

- [x] Implement summary service validation and insufficient-content behavior
  Evidence needed: summary service validates strict JSON output, applies readable-content/token limits, returns reasoned insufficient content for tiny targets, and preserves document-language/no-external-research guardrails.
  Notes: Summary output should prioritize headline/body/key retained points rather than insight-style tension, complexity, or close-reading payoff.
  Evidence: strict output shape/language, quantity preflight, model abstention and untruncated capacity checks; failed replacement retains previous output. Real Madame Bovary exposed a whole-book false positive in short-text vocabulary diversity; Summary does not use that heuristic. Service/route/live tests pass.
  Timestamp: 2026-10-21

- [x] Persist summary artifacts as hierarchy-aware reading interaction artifacts
  Evidence needed: summary artifacts carry `interaction_type=summary`, target metadata including content_block_id when present, schema/prompt versions, source hash/structure version, generated timestamp, and ancestor-summary context metadata.
  Notes: Reads must never generate; generate should reuse completed current summaries unless refresh is requested.
  Evidence: repository atomic mutation, public_summary metadata with independent artifact identities and bounded ancestor provenance. Real file/PostgreSQL coexistence tests and two-book five-level persisted read/reuse acceptance pass.
  Timestamp: 2026-10-21

- [x] Define note interaction contract and validation limits
  Evidence needed: note payload supports user-authored bounded text, optional title/tags, timestamps, target metadata, stable note ids, and explicit max text length errors before persistence.
  Notes: Note is not LLM-generated and must not assemble prompts, call LLMs, prepare documents, or mutate task-layout/profile diagnostics.
  Evidence: `summary_note_contracts.py`, `scripts/test_summary_note_contracts.py`. Single plain-text note per target; 10,000 Unicode code points, nonblank, whitespace preserved, revision and server identity/timestamps. Optional title/tags deferred.
  Timestamp: 2026-10-21

- [x] Persist notes without colliding with current single-artifact interaction actions
  Evidence needed: note storage supports multiple notes per target or an explicitly documented single-note policy, keys by document/target/note id, and separates user-authored note lifecycle from analysis/quiz/summary/critical-thinking artifacts.
  Notes: UI drawer/menu state and raw target content must not be persisted as note truth.
  Evidence: dedicated note metadata keyed by validated target; server note IDs, explicit single-note policy and atomic repository callback. File lock/PostgreSQL transaction tests cover simultaneous creation and Summary coexistence.
  Timestamp: 2026-10-21

- [x] Add semantic-content preflight guard for analysis/insight generation
  Evidence: `Deep_Reflective_Reader/section_tasks/artifact_validity.py`; `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_reading_interaction_artifact_validity.py`; `python3 -m py_compile Deep_Reflective_Reader/section_tasks/artifact_validity.py Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`.
  Notes: Analysis generation now enables a conservative semantic-content preflight on top of existing character/alphanumeric checks. It fast-paths obvious repeated boilerplate, index-like fragments, fragmented heading lists, and OCR-noise-shaped content to reasoned `insufficient_content` before the LLM call. The guard is enabled for analysis/insight only, preserves readable CJK source generation, does not use profile metadata as parser authority, and does not mutate task-layout/profile diagnostics.
  Timestamp: 2026-10-13

- [x] Add post-generation vacuity validation for analysis/insight payloads
  Evidence: `Deep_Reflective_Reader/section_tasks/analysis_interaction_service.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; updated source-grounded analysis fixtures in `Deep_Reflective_Reader/scripts/test_ancestor_context_metadata_persistence.py`, `Deep_Reflective_Reader/scripts/test_referenced_artifact_metadata_persistence.py`, `Deep_Reflective_Reader/scripts/test_lower_level_artifact_reference_policy.py`, and `Deep_Reflective_Reader/scripts/test_external_research_mode_contract.py`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_read_generate_split.py`; metadata/context regression scripts listed above; `python3 -m py_compile`.
  Notes: Analysis validation now rejects placeholder-like payloads and generic unsupported outputs that lack concrete primary-source detail overlap, returning existing `generation_failed` status rather than persisting a completed pseudo-insight. The check is conservative, preserves source-grounded English/CJK outputs, does not introduce a new public status, and does not mutate task-layout, hierarchy, profile diagnostics, or parser metadata.
  Timestamp: 2026-10-13

- [x] Add regression coverage for meaningless-content insight guards
  Evidence: `Deep_Reflective_Reader/scripts/test_meaningless_insight_guard_regression.py`; `Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; validation: `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_meaningless_insight_guard_regression.py`; `PYTHONPATH=Deep_Reflective_Reader Deep_Reflective_Reader/.venv/bin/python Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`; `python3 -m py_compile Deep_Reflective_Reader/scripts/test_meaningless_insight_guard_regression.py Deep_Reflective_Reader/scripts/test_analysis_interaction_service.py`.
  Notes: Regression coverage now locks the `國富論 lite`-style repeated-boilerplate fast path, a readable CJK positive control that still completes, and a generic pseudo-insight post-generation failure. The guard remains hierarchy-aware and does not fall back to root `sections[]`, `structure_nodes`, title text, or profile metadata as source authority.
  Timestamp: 2026-10-13

After implementation, the task owner must update this checklist and mark the task as completed:

No coding task should be considered complete unless the corresponding module checklist is updated.

## Fragmented Prose / Language Follow-up (2026-10-17)

3/3 implemented here; part of the 8/10 cross-module track in the
document_structure design. Existing completed guards are retained as historical
delivery, not evidence that these new PDF fragmentation cases work.

- [x] INTERACT-01: Make semantic preflight distinguish extraction fragmentation from meaningless text.
  Acceptance: Both reported native PDFs pass when their source is readable; true repeated boilerplate, TOCs, tiny targets and OCR junk remain rejected. Cover document/chapter/section/unit/block and independently reproduce quiz/thinking behavior. Preserve canonical source/IDs and bounded metadata-only diagnostics; no threshold disabling, OCR escalation or profile-as-source fallback.
  Depends on: NATIVE-01/02. Evidence: `artifact_validity.py`, `test_fragmented_interaction_preflight.py` (8 cases, including 15 service/level combinations); six unittest suites pass all 61 cases and five standalone service/validity/resolver scripts pass. Read-only fast extraction of both reported PDFs now passes the analysis semantic guard with unchanged source hashes. Quiz/thinking retain their existing quantity-only preflight, independently exercised with fake generators. No live LLM, deployment or stale-cache repair is claimed.
  Timestamp: 2026-10-19

- [x] INTERACT-02: Enforce a shared explicit output-language policy for generated interactions.
  Acceptance: Profile-first/document-fallback instructions constrain all user-facing analysis/quiz/thinking fields; keys and quoted names remain intact. Chinese/English, missing/conflicting context and conservative output-mismatch rejection tests pass without unbounded retry. Keep insight depth and non-summary requirements unchanged.
  Evidence: `interaction_output_language.py`, three generators/services, and `test_interaction_output_language.py` (12 cases). Three unittest suites pass 30 tests; 13 standalone service/prompt/orchestration/read-generate/route regressions pass. Typed mismatches use existing generation/evaluation failure contracts without retries; evaluation retains answers. Unknown language follows source/question; short/mixed/other-language output checks abstain. Prompt versions updated, but cache identity/recovery remains INTERACT-03. No live provider or deployment validation.
  Timestamp: 2026-10-19

- [x] INTERACT-03: Version effective interaction policy and recover stale artifacts without hidden generation.
  Acceptance: Persist server-owned prompt/language/guard/source identity; old English completed artifacts and old insufficient-content results recover on explicit actions. Reads never generate/write, current artifacts are reused, critical-thinking sessions/history survive ordinary opens, and reparse cleanup remains atomic and explicit. Verify app/API defaults rather than relying on optional client versions.
  Depends on: INTERACT-01/02. Supporting app/API/store tests are part of this task.
  Evidence: `interaction_policy_identity.py`, service metadata, analysis/quiz orchestrators and coordinator session/availability projections. `test_interaction_policy_identity.py` adds eight tests using temporary real file stores and real API/coordinator paths; four suites pass 38 tests and 12 standalone regressions pass, including hard-reparse cleanup. Missing/old identity is stale; explicit generation repairs it, refresh failure preserves prior results, and thinking history survives. One additional legacy task-layout availability script fails on its root-sections-only fixture before cache logic; no live PostgreSQL/LLM/deployment acceptance is claimed.
  Timestamp: 2026-10-19

## Maintenance Notes

- This checklist is module memory for completed work.
- It does not replace the module detailed design document.
- It does not replace tests and test evidence.
- It does not replace proposal/HLD decisions and governance context.

- [ ] EDGE-04/05: Persisted summary identity/content and safe API rejection.
  Status: implemented; selected35 passed, external review pending.
  Preserve freshness, independent target identity, complete payload validation,
  zero implicit repair and existing valid refresh/publication behavior.
  Evidence: red2 failed/1 passed; green35 passed,exit0,pytest0.87s,wall1.23s;
  zero skip/xfail. /tmp/deep-reader-edge-c-20261129/.
  Timestamp: 2026-11-29

- [ ] PREP-RELIABILITY: Preparation semantic scoring without redundant requests.
  Implemented invariant-winner pruning with original top-k budgets; batch failures
  do not fan out. Combined selection 44 passed / pytest 2.59s / wall 3.43s / exit 0.
  Offline supplied-book comparison: 425 identical units, 136 → 10 embedding batches,
  source unchanged; fixed embeddings and given language, not live preparation.
  Evidence: /tmp/deep-reader-prepare-fix-20261201-w5aUHr/; initial failures preserved.
  Pending external review and deployment; no persistence/network performance claim.
  Timestamp: 2026-12-01
