# language Detailed Design

## QUESTION-08 complete quoted-target role (2026-11-18, locally verified)

Provide finite English term/meaning heads and trailing term nouns consumed by question quote-role policy. Existing command/extent/exclusion vocabulary is retained. These are query cues, never document/parser authority or general language semantics.

Verification: Exact 4763650 baseline: core external 3 methods /2 failed sub-assertions; supporting 4 methods /4 failed sub-assertions; fixed 3/3 and 4/4, zero errors/skips. Expanded requested-scope suite 15 methods /33 baseline failures -> 15/15; cumulative 12 suites 99/99, zero skips. Prior quoted-positive/extent/envelope 4/4 each; QUESTION-01–04 probes 6/4/5/4 and current-contract smoke 11/11 pass. Twenty-one bounded immutable-book flows pass with canonical/raw/manifest hashes preserved. Groups overlap. `/tmp/question-terms-4763650/report.txt`. External exact-SHA question review remains pending.

## QUESTION-07 quote-role vocabulary (2026-11-18, locally verified)

Provide finite English summarization command prefixes, comparison command starts and target connectors for quoted extent admission. Question owns role interpretation and exclusion checks. Existing nineteen-language extent tables and other language behavior remain unchanged; this is not universal quote-role understanding.

Verification: At exact 56bbadd baseline, external quoted-positive suite: 4 methods /2 failed sub-assertions, zero errors/skips; fixed 4/4. Expanded formal scope suite: 12 methods /23 baseline failures -> 12/12; cumulative 12 suites: 96/96, zero skips. QUESTION-05 extent and QUESTION-06 envelope 4/4 each; original QUESTION-01–04 probes 6/4/5/4 pass and current-contract smoke 11/11. Sixteen bounded immutable-book flows pass with full backup hashes unchanged. Overlapping groups are not unique-case totals. `/tmp/question-quoted-56bbadd/report.txt`. Exact-SHA external review remains pending.

## QUESTION-05 requested-extent vocabulary (2026-11-18, locally verified)

Extend explicit extent phrases with all/every chapter/section requests. Provide bounded prefix/postfix exclusion cues consumed by question; they are query interpretation data only, never language detection or document/parser authority. Preserve existing 19-language extent entries and Unicode matching. New range/exclusion support is enumerated for English, Chinese, French, Japanese and Korean; all 19 existing extent tables remain. Prefix exclusions must immediately precede a cue, postfix exclusions immediately follow it; this is not full clause/verb negation or a complete grammar for all languages.


Verification: Exact 57a7d76 baseline: new formal suite 9 methods / 53 failed sub-assertions / zero errors or skips; fixed 9/9. External extent 4 methods / 6 failures and envelope 4 methods / 2 failures become 4/4 each. Cumulative 12 formal suites: 93/93 executions, zero skips; original external lexical/standardizer/context/diagnostic 6/4/5/4 pass; fixed-method smoke 11/11. Actual envelope context probe and twelve bounded immutable-book flows pass; full backup hashes unchanged. Groups overlap and are not unique-case totals. `/tmp/question-followup-57a7d76/report.txt`. Exact-SHA external question review remains open.

## QUESTION-01/02 extent vocabulary support (2026-11-18, locally verified)

Expose explicit document-extent phrases separately from existing generic scope keywords, for every supported language. UNKNOWN combines known entries; it does not invent a new supported language. These are query-routing cues owned as language data, not document language/parser authority. Question owns boundary-aware matching and extent precedence; existing detector/script/proficiency contracts remain unchanged. Verify coverage and genuine broad intent with local references.

Verification: New routing suite: baseline 9 methods / 50 failed sub-assertions / zero errors or skips; fixed 10/10 (one new extent-registry interface test). External lexical 6/6; external context routing 4/4 methods, with the separate invalid-standardization method retaining five QUESTION-03 failures. Ten formal suites: 69/69 executions, zero skips; offline smoke 11/11 and standalone context-builder CLI pass. Two hash-verified complete book copies supply four bounded routing flows; backup hashes unchanged. Evidence groups overlap and are not summed as unique cases. `/tmp/question-unit1-252db05/report.txt`. External question review remains pending; no live model, full-book semantic, SQL, HTTP/UI or deployment acceptance is claimed by this unit.

## LANG-03 script compatibility boundary (2026-11-17, locally verified)

`detect_script_system` remains advisory: Chinese neutral/mixed defaults do not prove that observed text is Chinese. Add a separate conservative compatibility predicate consumed by hints. For Chinese, zero Han (including Extension A), at least 40 Latin letters and at least eight Latin words is an obvious contradiction; shorter/uncertain text and Han with names remain compatible. Other languages retain existing script comparisons, including Japanese/Korean mixed compatibility. This is not universal language recognition or parser authority.

Verification: New script boundary suite: baseline 10 methods / 7 failed assertions / zero errors or skips; fixed 10/10 including real file/PostgreSQL persistence. Cumulative 23 suites: 470/470 executions, zero skips (overlapping inherited scenarios are not unique business cases). External persistence probe and 11 controls pass with documented observation-only harness changes. Both immutable books retain hashes; bounded English negative / Chinese positive samples pass four file/SQL flows. `/tmp/lang-unit2-847f0d6/report.txt`. External exact-SHA language review remains pending.


## LANG-01/02 detector boundary (2026-11-17, locally verified)

Detector normalization maps blank, unknown, unrecognized, punctuation-only and non-string replies to UNKNOWN. DocumentLanguageDetector returns None for unknown evidence, never an invented en. Existing valid codes/aliases and read-only profile/records precedence remain. Diagnostics record only stage, a fixed reason and output character count; no model reply/input excerpt. One explicit detection makes at most one provider call. Prepare consumes None through existing missing-language readiness; no new profile or structure can be generated from it.

Verification: New boundary suite 13/13 (real file/PostgreSQL); external detector 4/4 and normalization 3/3; adjacent/focused total 207/207, zero skips after documented runner cwd correction. Two full hash-verified book copies across file/SQL retain accepted assets under three invalid rebuild replies. `/tmp/lang-unit1-847f0d6/report.txt`. Unit 1 evidence is retained; LANG-03 is verified in its separate design section. External language approval remains pending.


## Language Learning Reading Mode Plan (2026-10-28)

**[Code-Confirmed: LLRN-01 language-owned foundation]** 已實作獨立 reading proficiency registry。原 2026-10-28 的待接入狀態是歷史 checkpoint；設定、生成、API 與 UI 現由 reading_preferences、learning、section_tasks、api_schemas 與 Deep_Reader_UI 各 owner 設計/checklist 記錄，不在本模組重複判定交付或審計核准。[Canonical design](../section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)；[task dependency queue](../section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)。

### Reading proficiency contract

`language_proficiency_registry.py` 是專用無副作用資料/驗證模組；LanguageProfileRegistry 仍是唯一支援語言來源，排除 unknown。分級 association 不決定語言是否支援；新增語言缺 mapping 或移除後有殘留 mapping 時，coverage gate 明確失敗，不偷偷配英文或通用級別。未改現有 profile/scope/script/discourse/OCR registry，也不新增依賴、網路、儲存、模型呼叫或 parser authority。

- `ProficiencyLevel`：穩定字串 level_id、由低到高 order、label、reading_description。
- `ProficiencyScheme`：scheme_id、version、label、scope_note、immutable levels 與 reference_urls。
- `LanguageProficiencyDefinition`：目前 registry code 對應一個 scheme。
- `ResolvedReadingProficiency`：已驗證 language/scheme/level；identity 是 `(language_code, scheme_id, scheme_version, level_id)`，不是完整來源/生成 cache key，也不包含使用者或母語偏好。
- `LanguageProficiencyRegistry.list_definitions()` 先驗 coverage/資料完整性，依 language registry 順序返回 tuple。`get_scheme(code)` 僅接受目前精確 code，不接受 unknown、別名、region tags 或隱式 normalize。
- `resolve_selection(language_code=..., scheme_id=..., scheme_version=..., level_id=...)` 嚴格拒絕錯語言方案、過期版本、錯 level 及型別 coercion；TOPIK/TOCFL 的數字級別仍是字串，JLPT 以 N5→N1 排序，不能依字母或數字字面排序。
- `ProficiencySelectionError.code` 區分 language invalid、scheme mismatch、version mismatch、level invalid；`ProficiencyConfigurationError` 表示 maintained data/coverage 錯誤，不可當 missing preference。錯誤不回顯輸入。

Definitions/levels/results 皆 frozen dataclass 與 tuple；mapping 使用不可變映射。可用 dataclasses.asdict 產生獨立資料投影，未定義 REST response；傳輸、設定與 UI tasks 各自消費此公開契約。未來 DI readiness 可呼叫 `validate_coverage()`，本項未接入啟動流程。

### Curated language assignments

**[Product selection, verified references on 2026-10-28]** 本表是當前 19 語言的可審閱選擇；不是第二份 runtime allowlist。CEFR 適用於多語言的閱讀自評，本產品選用其級別名稱，不宣稱下表各語言有相同考試或認證規則。中文選 TOCFL Level 1–6；準備級不在第一版選單內，不代表 TOCFL 只有六個可測層級，也不限制簡繁書寫。日/韓使用其讀者熟悉的方案。另五語言明確採產品自評，不是假定該語言沒有正式測驗。

| Language code | 語言 | Scheme ID / levels | 選擇理由 / 依據 |
| --- | --- | --- | --- |
| en | 英語 | cefr_reading / A1→C2 | CEFR 通用閱讀自評框架，來源 C |
| zh | 中文 | tocfl_reading / 1→6 | 明確中文級別與閱讀描述，來源 T |
| ja | 日語 | jlpt_reading / N5→N1 | 保留 JLPT 級別和由易到難順序，來源 J |
| ko | 韓語 | topik_reading / 1→6 | 保留 TOPIK I/II 的級別標識，閱讀描述由產品整理，來源 K |
| es | 西班牙語 | cefr_reading / A1→C2 | 使用 C 的通用能力描述，不綁定特定國家考試 |
| pt | 葡萄牙語 | cefr_reading / A1→C2 | 使用 C；不從 code 推定國家或地域考試 |
| fr | 法語 | cefr_reading / A1→C2 | 使用 C 的閱讀自評，不換算考試分數 |
| de | 德語 | cefr_reading / A1→C2 | 使用 C 的閱讀自評，不換算考試分數 |
| it | 義大利語 | cefr_reading / A1→C2 | 使用 C 的閱讀自評，不綁定考試機構 |
| ru | 俄語 | cefr_reading / A1→C2 | 選用 C 的跨語言框架，不宣稱對應俄語考試等級 |
| ar | 阿拉伯語 | deep_reader_reading / beginner→proficient | 產品 P 的白話閱讀自評，不要求讀者知道特定地區考試 |
| hi | 印地語 | deep_reader_reading / beginner→proficient | 產品 P；不用不熟悉的考試編號作必要輸入 |
| tr | 土耳其語 | cefr_reading / A1→C2 | 選用 C 的跨語言框架，不宣稱官方考試等值 |
| nl | 荷蘭語 | cefr_reading / A1→C2 | 使用 C 的閱讀自評，不綁定特定考試 |
| pl | 波蘭語 | cefr_reading / A1→C2 | 使用 C 的閱讀自評，不換算考試分數 |
| uk | 烏克蘭語 | cefr_reading / A1→C2 | 選用 C 的跨語言框架，不宣稱官方考試等值 |
| id | 印尼語 | deep_reader_reading / beginner→proficient | 產品 P；描述閱讀能力，不換算當地考試 |
| vi | 越南語 | deep_reader_reading / beginner→proficient | 產品 P；直接用白話描述閱讀能力 |
| th | 泰語 | deep_reader_reading / beginner→proficient | 產品 P；直接用白話描述閱讀能力 |

C：[Council of Europe CEFR levels](https://www.coe.int/en/web/common-european-framework-reference-languages/level-descriptions) 與 [CEFR reading descriptors](https://rm.coe.int/1680459f97)。採 A1/A2/B1/B2/C1/C2 的能力遞進，不建立跨考試對照。

T：[TOCFL 官方閱讀能力描述](https://tocfl.edu.tw/tocfl/index.php/test/reading/list/3) 與 [級別名稱](https://tocfl.edu.tw/tocfl/index.php/sign_up/rule/list/1)。保留入門、基礎、進階、高階、流利、精通標識；不換算 HSK/CEFR。

J：[JLPT 官方各級閱讀概要](https://www.jlpt.jp/e/about/levelsummary.html)。保留 N5→N1；不把讀者自評當作通過完整 JLPT。

K：[NIIED TOPIK 官方格式與級別](https://www.niied.go.kr/web/NIIED/contents/niiedEng/eng_topikOverview)。只取 I/II 級別標識；產品閱讀描述不是官方各級通過條件，也不代表 speaking 或綜合考試得分。

P：產品自定義 beginner、elementary、intermediate、advanced、proficient，明確在 scheme label/scope_note 標示 Deep Reader。閱讀描述從辨識少量詞語，到理解連續文章/隱含意思遞進；高級仍可遇到生僻詞與專業術語，無官方認證/CEFR 等值主張。

### Labels, versions and reuse boundary

初版 label 與 reading_description 使用目前 UI 可用的簡明英語，TOCFL 另保留中文級名；全部描述是產品整理的閱讀摘要，可供讀者自評與未來 LLM 使用，沒有複製完整官方評分規準。尚未交付 19 語言的介面翻譯。未來顯示翻譯不可改持久化 ID，也不能讓 LLM 推測級別序號。

全部方案初版 version 為字串 `1`，是 Deep Reader 定義版本，不是外部考試年度。改 level ID/order/閱讀語義時必須提升該方案 version；不能把已保存舊版本默認解讀為新版。語言方案改選時 scheme ID 也參與校驗；由之後的偏好服務處理重新選擇/顯式 migration。不同語言即使共用 CEFR 級名也有不同 selection identity；沒有跨方案 rank 比較或 score conversion API。

### Validation evidence

`python -m unittest scripts.test_language_proficiency_registry -v`：18 tests pass，涵蓋所有 registry codes、全部有效級別、scheme/level/version/型別拒絕、immutable/JSON projection、N5→N1、registry 增減/unknown/重複、missing/invalid definitions、版本升級與 identity 隔離。既有 `test_language_script_registry.py`、`test_language_discourse_registry.py` 各自執行通過。沒有 prompt/parser/SQL/UI 改動；不需要模型或真書生成驗收，也不宣稱完整模式已可用。

## Learning Sentence Tailoring (2026-10-28)

**[Code-Confirmed; supports section_tasks-owned LLRN-04]** `learning_sentence_rules.py` 提供 immutable `SentenceLanguageRules(prefix_abbreviations)`，公開 `sentence_rules(exact_code)` 與 RULES_VERSION。支援語言唯一來源是 `LanguageProfileRegistry`；mapping 必須完整對應目前 codes（排除 unknown），registry 新增/移除/重複時明確拒絕不完整設定，沒有默認英文 fallback 或額外可選語言白名單。

資料為可審閱的 prefix abbreviation baseline，包含不同語言的稱謂/引用等常見縮寫；zh/ja/ko 明確使用空的 prefix set，共用標點處理仍由 section_tasks 負責。只接受精確 str code，不接受 unknown、別名、region tags 或推測語言。回傳 frozenset，mapping 不可變；資料改動需提升 RULES_VERSION，使句子 resource identity 改變。

不是完整辭典或新語言偵測器；同形縮寫在句尾仍有歧義。切分、source hash/spans、版本組合及無標點 fallback 由 [LLRN-04 設計](../section_tasks/module-detailed-design.md#implemented-multilingual-sentence-segmentation-llrn-04) 擁有。未修改既有 code/profile/discourse/script/proficiency registry 的語義。

證據：`scripts/test_learning_sentence_segmenter.py` 19 tests passed，含全部 19 語言預期句界與 code/coverage failure tests；與 LLRN-03 DTO 25 項及舊 boundary/content-block 31 項回歸一起驗證。LLRN-04 只在 section_tasks checklist 計一次；本節不新增語言任務編號。

## 1. Module Purpose

`language/` 提供語言代碼正規化、語言檢測、以及多語言 registry（scope/discourse/script 等），支援 parser/profile/question scope 的語言相關判斷。 **[Code-Confirmed]**

## 2. Position in Overall Architecture

- Shared Utility Layer（跨 parser/profile/question）

## 3. Key Files

| File | Responsibility | Notes |
|---|---|---|
| `language/language_code.py` | `LanguageCode` 與 resolver/infer heuristics | canonical language enum **[Code-Confirmed]** |
| `language/document_language_detector.py` | 文件主語言檢測與快取讀取 | profile/records/LLM fallback **[Code-Confirmed]** |
| `language/language_profile_registry.py` | 多語言 scope/local signals registry | `question/` 主要消費方 **[Code-Confirmed]** |
| `language/language_proficiency_registry.py` | Registry-bound reading levels and strict selection/version validation | Pure LLRN-01 foundation; UI/API integration owned by their modules **[Code-Confirmed]** |
| `language/language_script_registry.py` | script system detection registry | `profile/parser_metadata_extractor` 消費 **[Code-Confirmed]** |
| `language/language_discourse_registry.py` | dialogue/discourse cue registry | 保守 speech hints policy **[Code-Confirmed]** |

## 4. Main Responsibilities

1. 統一語言 code contract 與 alias normalize。 **[Code-Confirmed]**
2. 提供文件語言偵測流程（優先載入既有 artifacts，再 LLM）。 **[Code-Confirmed]**
3. 提供多語言 keyword/signal/script/discourse registry。 **[Code-Confirmed]**
4. 提供全部 registry 語言的閱讀自評分級、不可變順序與版本化選擇驗證。 **[Code-Confirmed: LLRN-01]**

## 5. Non-Responsibilities

1. 不負責 parser 邊界切分。 **[Code-Confirmed]**
2. 不直接做 task-layout projection。 **[Code-Confirmed]**
3. 不應成為 API 層 DTO。 **[Code-Confirmed]**

## 6. Important Data Structures / Contracts

- `LanguageCode`
- `LanguageCodeResolver`
- `LanguageProfileRegistry`
- `LanguageScriptRegistry`
- `LanguageDiscourseRegistry`
- `DocumentLanguageDetector`

## 7. Module Relationships

- used by: `document_structure/`, `profile/`, `question/`, `document_preparation/`
- depends on: `llm/`（only detector）
- reads from: profile/records artifact paths（detector）

## 8. Main Flows Involving This Module

1. prepare flow 語言檢測。 **[Code-Confirmed]**
2. question scope flow 語言相關 keyword/signal 決策。 **[Code-Confirmed]**
3. parser metadata flow script/discourse detection。 **[Code-Confirmed]**

## 9. Persistence / Side Effects

- read persistence：部分（language detector 讀 profile/records）
- write persistence：否
- call LLM：部分（detector fallback）

## 10. Known Legacy / Compatibility Behavior

1. `document_language_detector` 可從舊 records/profile 讀語言，作為兼容載入路徑。 **[Code-Confirmed]**

## 11. Current Risks

1. risk：有效 code 仍可能是模型的語義誤判
- why：確定性格式驗證不等於全語言語義辨識
- guardrail：未知回覆不再預設 EN；返回 None/readiness，日誌只記固定原因及長度。保留既有 accepted 資料，不回溯猜測或改寫其語言；此修正不宣稱模型語義驗收。

2. risk：registry 擴張時配置分散
- why：不同 registry 可能語義漂移
- guardrail：維持 registry boundary 文檔

3. risk：多語言詞彙表偏差
- why：scope/discourse 誤判
- guardrail：保守 fallback + regression tests

## 12. Open Questions for Maintainer

1. `language_profile_registry.py` 長期是否仍保留，或再進一步收斂 registry 邊界？ **[Needs Confirmation]**

## 13. Suggested Next Documentation Improvements

1. 補各 registry consumer matrix。


## Preparation language detection: one attempt (2026-12-01, planned repair)

Add a narrow complete_text_once provider operation; OpenAI delegates to its existing request-local max_retries=0 path with unchanged model/budget/timeout/envelope validation. Detector uses it. No guessed language, transport retry or longer timeout. Other ordinary completion consumers retain their policy. Legacy provider base compatibility makes one invocation; production guarantee is tested against the real SDK with mock HTTP transport.

Evidence motivating repair: /tmp/deep-reader-pipeline-20261201-eD86jb/diagnosis.md. New evidence will distinguish controlled regressions from live-provider and deployment acceptance. No deployment, source-data writes or environment changes in this unit.

Implemented in the detector and provider port. Final bounded selection:
`scripts/python_local.sh -m pytest -q --durations=5 Deep_Reflective_Reader/scripts/tests/test_preparation_reliability.py Deep_Reflective_Reader/scripts/tests/test_preparation_api.py`
returned 44 passed (20 new reliability cases + 24 preparation cases), pytest 2.59s,
wall 3.43s, exit 0, no skips/xfails; one existing dependency warning. Actual SDK with
mock HTTP transport proves one timeout attempt/client close and valid Responses/Chat
language handling; unknown output remains unknown. No live provider was invoked.
The existing configured timeout is unchanged; one attempt is not a guarantee of a
successful network call or an overall 60-second deadline. The running backend image
has not been rebuilt. Evidence: `/tmp/deep-reader-prepare-fix-20261201-w5aUHr/`.
