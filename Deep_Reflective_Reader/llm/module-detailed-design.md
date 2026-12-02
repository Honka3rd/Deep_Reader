# llm Detailed Design

## RETRIEVAL-03 ordinary output reserve (2026-11-19, locally verified)

LLMProvider exposes get_default_output_budget() -> int | None as a read-only
ordinary-completion contract. None is the legacy provider's undeclared allowance.
OpenAILLMProvider returns the same effective allowance used by complete_text;
per-call schema/once overrides never mutate it. Preserve the model-specific floor,
clamp, endpoint, completion admission, timeout and single-attempt close behavior.
No private provider implementation access or newly duplicated floor policy.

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
this setting now fails safely, without changing configured caps or provider output.
No live models, semantic/full-book QA, full server/TCP, UI or deployment acceptance.
All three retrieval units locally verified; cumulative exact-SHA external review
pending. No deployment, push or next-module work before that review.

## LLM-02 dispatch availability (2026-11-19, locally verified)

Official OpenAI documentation checked on 2026-11-19 lists gpt-4.1-nano and its
2025-04-14 snapshot as shut down on 2026-10-23:
[deprecations](https://developers.openai.com/api/docs/deprecations),
[model status](https://developers.openai.com/api/docs/models/gpt-4.1-nano).
Reject the known nano canonical name, enum and underscore aliases at provider
construction before adapter creation/dispatch, with a fixed understandable
configuration error. No fallback or model substitution. Other four configured
models and their existing aliases retain current endpoint/capacity/timeout behavior;
future retirement dates are not treated as already elapsed.

Enum serialization, static capacity facts and offline tokenizer mappings retain
historical compatibility; these are not an allowlist for live dispatch. Inert
AppDIConfig serialization remains possible and runtime admission stays with llm.
No changes to stored provenance, cache keys, data or offline counting. Regression
covers direct and actual config/DI construction, no key.get/client/HTTP for denied
settings, unchanged valid model choices and legacy identifiers. No live API or
simulated 404 is evidence of remote retirement; the official pages establish that.


Final evidence (2026-11-19): `/tmp/llm-fix-fb7f9dc/report.txt`. LLM-02 external
canonical/alias failures -> 4/4 methods, with LLM-01 completed-envelope fixture
adaptation only; original assertions retained. New admission suite: 7 methods,
15 baseline failed assertions -> 7/7. Cumulative formal regression 105/105
methods/functions, zero skips; external tokenizer 8/8 and LLM-01 5/5 + 2/2 remain
separate overlapping groups. Real verified tokenizer asset and complete immutable
snapshot counts pass with hashes preserved. No live API/SQL/full application/TCP/UI
or Docker acceptance; exact-SHA external review required before deployment/push.

## LLM-01 completion admission (2026-11-18, locally verified)

HTTP success is not completed generation. Ordinary, per-call schema and once calls
share endpoint-aware validation of the actual SDK envelope before returning text.
Responses requires completed status, no error/incomplete details, completed message
output and no refusal; Chat requires a selected choice with finish_reason=stop,
no refusal/tool invocation and usable string content. Missing/unknown completion
metadata fails closed; whitespace/empty/refusal output is not successful text.
Fixed ValueError codes exclude prompt, partial text, provider reasons and payloads.
No semantic inference, automatic continuation or extra dispatch. Existing complete
text/schema output, per-call budgets and timeout policy remain. Once still uses
one request-local max_retries=0 client and closes on success or admission failure.

Regression uses installed SDK/llama-index with MockTransport, actual QA/isolated
ASGI and temporary file summary publication. Failed completion must not advance
QA history or create/overwrite a summary; preserved valid summary remains a cache
hit. Source/epoch/CAS boundaries and ordinary retry policy remain unchanged.
Tests retain original assertions and separate synthetic protocol evidence from
live model/semantic quality. LLM-02 dispatch admission is documented above.


Local unit evidence: `/tmp/llm-01-fb7f9dc/report.txt`. Original external provider/QA
10 failed subassertions -> 5/5 methods; file summary 10 failed subassertions ->
2/2 methods. New matrix baseline 12 methods/94 failed assertions -> final 13/13;
82 scoped regression methods pass with no skips. Two complete immutable backups
hash-verified; 24 bounded protocol flows using [0,1024) samples pass with controlled
SDK responses. No live-model semantic, SQL, full application/TCP/UI or deployment
acceptance. This records unit-1 evidence; cumulative delivery and review limits are above.

## Learning single-attempt dispatch (LLRN-15, 2026-10-28)

`OpenAILLMProvider.complete_text_once_with_output_budget` 是既有 provider 的一次請求入口。
Learning durable dispatch acknowledgement 只授權一次付費呼叫，因此此入口使用
request-local OpenAI SDK client、`max_retries=0`；成功／失敗後均 close，避免 adapter
與 SDK 隱藏 retry。沿用目前 provider 的 model capability、API base、key、temperature
和原有 output-budget timeout policy，不添加 model/key/env 配置來源，也不改普通
`complete_text_with_output_budget` 的 shared client／retry 行為。DI lazy adapter 只接受
這個公開契約，缺契約或能力時 preflight 明確 unavailable。

`scripts/test_learning_provider_once.py` 四項測試以真 SDK + HTTP mock transport 覆蓋
Responses/chat-completions 成功、429/500/503/timeout、budget rejection、client close
及原 shared defaults 保持。每個 failure case 只有一次 transport call；不宣稱真模型
語義品質、exactly-once billing 或 provider 已接受請求的已知結果，unknown 仍須 durable
operation 查詢／明確重試。沒有修改 learning prompt 或語義品質 gate。

## Offline Preflight Follow-up (2026-10-24)

**[Code-Confirmed: WAIT-02/03; WAIT-05 accepted 2026-10-24]** Request-time token
counting is offline-only; WAIT-03 packages verified encoding data with the application
and gates startup offline. Packaging commands and image/local evidence live in the
[scripts design](../scripts/module-detailed-design.md#wait-03-implementation-2026-10-24). Frontend fixed request
deadlines are temporarily disallowed, not merely lengthened. This is a new WAIT
track, not a reversal of completed SCLEAN/FULL work. Ordered owner tasks:
[WAIT checklist](module-checklist.md#offline-preflight-follow-up-2026-10-24).
Full incident-book offline HTTP and browser acceptance is recorded in the
[scripts delivery](../scripts/module-detailed-design.md#wait-05-delivery-2026-10-24);
it does not claim deployment of the acceptance image to the production service.

### Incident Evidence

The 2026-10-24 investigation of `POST /documents/暗水幽灵/smart-cleanup/preflight`
with `{}`, request `3fe5a300b7b842118a8779bbc6d69c52`, established:

- UTC 11:34:11.501 request start; accepted OCR source reuse at 11:34:11.795
  (176196 characters), input adaptation completed at 11:34:11.825 (23.8 ms).
- Capacity accepted at 11:36:49.012; HTTP 200 at 11:36:49.061, total 157571.2 ms.
  Required input 125047 tokens including overhead, available 964067: no overflow.
- UI's 120-second abort precedes this response. No cleanup execution/model call
  was observed for this attempt; HTTP 200 alone is not evidence of cleaned text.
- Container `o200k_base` cache was created at UTC 11:36:48.743755, immediately
  before counting completed. Installed tiktoken loads absent encoding data through
  `requests.get()` without an explicit timeout. This strongly supports cold encoding
  download as the delay; there was no separate download-span log to measure it exactly.
- Read-only same-book probe after caching: accepted input 0.188 s; full cleanup
  capacity calculation 0.304 s. No cleanup, OCR/profile regeneration or content write.
  These are diagnostic observations, not a latency SLA or implementation acceptance.

### Provider Boundary

WAIT-02 keeps model-to-encoding resolution and local counting in `llm/`, shared by
cleanup and structuring. Prompt composition, capacity limits/safety margin and
consent fingerprints remain with their existing owners. Do not duplicate tokenizer
initialization in routes/controllers or change model selection to mask the incident.

Counting must use verified local encoding assets only. Runtime absence, corrupt hash,
unsupported mapping or unavailable tokenizer must return an explicit unavailable
count promptly, never trigger download, return zero, truncate the prompt or silently
choose another encoding. Preserve the existing conservative byte-upper-bound path
where applicable and its measurement label; if capacity cannot safely be established,
retain unavailable/over-capacity refusal. Preflight and dispatch use the same counting
policy/identity; a changed fallback/encoding decision requires fresh consent, not
bypassing the existing capacity fingerprint guard.

WAIT-03 packages encoding assets for supported configured models, with version/hash
verification and a runtime-readable location outside ephemeral `/tmp`. Docker build
and explicit local development setup may acquire assets with bounded download
timeouts/errors; API requests and ordinary provider imports may not. Startup performs
offline verification and may warm the encoding in memory, but startup warmup alone
must not substitute for packaged data. Missing local assets have explicit diagnostic
status and safe fallback, not a hidden request-path repair. Container recreation must
not discard the packaged assets. No model API credential is required for acquisition.

Provider logs distinguish local asset validation, cold in-memory initialization and
encoding duration/cache outcome, with model/encoding/version and counts only. Do not
log prompt/source text, consent tokens, API keys or arbitrary upstream exceptions.
App-owned preflight stages and real-book acceptance are defined in the linked owners.

### WAIT-02 Delivery (2026-10-24)

`offline_token_counter.py` owns one immutable encoding manifest and one shared
thread-safe counter. The five historical model identifiers (including retired nano) map explicitly to
`o200k_base`; unsupported names or a conflicting installed-library mapping return
None. The public `encoding_asset_for_model` manifest is the future setup command's
single source for filename, URL, SHA-256 and size. It does not download anything.

The counter reads `DEEP_READER_TOKENIZER_ASSET_DIR` at process initialization, or
defaults to `llm/tokenizer_assets/`. Construction/import performs no asset reads.
First use verifies bounded local file bytes against the pinned size/hash, then
constructs tiktoken's public Encoding with the pinned o200k recipe. It never calls
the downloadable encoding registry, patches library globals, repairs files, or falls
back to a different encoding. Special-token spellings in source remain ordinary text.
Only successful verified encodings are cached; a lock serializes first initialization
across provider instances, while tokenization runs outside the lock. Verified in-memory
bytes remain the process snapshot even if the disk copy changes; restart activates
replacement setup assets. Failed initialization is not cached, allowing explicit setup
to supply a missing file later. Empty valid text can count as zero; failure cannot.

Missing/corrupt/unreadable assets or unavailable tokenizer return None promptly.
The existing budget owner retains the labelled UTF-8 byte upper bound, output reserve,
safety margin, full prompt/schema accounting and over-capacity refusal. Precise counts
carry an internal identity containing recipe, encoding hash and tiktoken version via
SemanticPlanProvider into the existing capacity fingerprint. Fallback transitions and
changed identities require fresh consent even if counts match; no API field is added.

Safe logs distinguish asset verification, cold initialization and counting, with
elapsed time, outcome/cache state, model/encoding/recipe and character/token counts.
Source, paths, keys, consent tokens and raw exception messages are excluded. App-wide
stage spans remain WAIT-04, not a second logging implementation in the provider.

Validation: 129 tests pass, including 13 new offline-counter cases. Network-denied
fresh import/missing assets, real-asset cold/warm processes with empty ephemeral cache,
concurrent initialization, corruption/read failures/dependency failures, mapping drift,
ordinary special tokens, multilingual upstream parity, schema accounting, fingerprint
rejection and no-completion guards pass. Immutable Madame Bovary and Red Roulette
snapshot/manifest tests count complete accepted text and retain all backup hashes;
existing three-book cleanup-input tests also pass. Real encoding bytes were copied
read-only from the existing container cache to a temporary test directory and verified,
not downloaded by runtime. These are counter/budget tests, not full incident-book HTTP
latency, rebuilt-image acceptance or live-model cleanup quality. No source/profile/OCR
regeneration, production writes or service restart. WAIT-03/04/05 remain open.

Reproduce from the backend root with `PYTHONPATH=.:scripts`,
`DEEP_READER_TEST_TOKENIZER_ASSETS=<verified asset directory>`,
`DEEP_READER_TEST_TOKENIZER_BOOKS=data/test-books`, and
`DEEP_READER_TEST_CLEANUP_INPUT_BOOKS=data/test-books/cleanup-20261023`:
`.venv/bin/python -m unittest test_offline_token_counter test_plan_prompt_budget test_llm_capacity_contract test_plan_prompt_metrics test_ocr_cleanup_planner test_cleanup_shared_engine test_enhancement_preflight test_enhancement_capacity_preflight test_standalone_cleanup_service.StandaloneCleanupServiceTests`.
Without the opt-in asset/book variables those specific real-data checks skip, not pass.
Until WAIT-03 supplies the default assets, ordinary runtime intentionally uses the safe
fallback rather than silently populating cache; deployment readiness is not claimed.

## Semantic Planner Output Scope (2026-10-21)

Supporting document_structure SEM-03: `complete_text_with_output_budget` accepts a
validated per-call allowance and optional response JSON schema. It never mutates
the shared `effective_output_budget`. Responses uses `text.format` JSON Schema;
Chat Completions uses `response_format`. Larger-than-default calls receive a
300-second timeout. Existing `complete_text` preserves the original interaction
allowance and request options. The planner adapter reserves exactly the allowance
it dispatches and includes the additional response schema in input accounting.
Structured output is a format guard, never source evidence or parser authority.
Reference: [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).
Tests exercise isolated/default budgets, strict schema dispatch and invalid limits;
real-provider generation is accepted in the owning SEM-04 task, not a duplicate LLM task.

## Full-Source Capacity Contract Plan (2026-10-20)

Runtime evidence: Compose API startup and requests b75c8cada17443509d0656d39a54a93d
and c963c8e6c987443b828d4d6a05ebbf45 use gpt-4.1-mini; default config agrees.
Official verification on 2026-10-20:
[GPT-4.1 mini model](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
lists context window 1047576 and maximum output 32768 tokens. Existing numeric
constants match; 1047576 is NOT a separately documented input-only maximum.
FULL-01 now stores this value in `context_window_tokens`; `max_input_tokens` is
optional and reserved for an independently documented input ceiling (None for all
current OpenAI entries). Verified numbers are unchanged. On 2026-10-20 the remaining
entries were independently checked against official pages:
[GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1),
[nano](https://developers.openai.com/api/docs/models/gpt-4.1-nano) (1047576/32768),
[GPT-4o](https://developers.openai.com/api/docs/models/gpt-4o),
[4o mini](https://developers.openai.com/api/docs/models/gpt-4o-mini) (128000/16384).

Current provider output policy sets target=500 and a 10%-of-output-maximum floor,
producing effective_output_budget=3276. This is application policy, not the model
output ceiling. It is not evidence of sufficient output for every book plan. Keep
model selection unchanged; capacity does not establish account TPM/quota availability.

FULL-01 delivered DTO separates context_window_tokens, optional independently
documented max_input_tokens, max_output_tokens and effective output allowance.
Optional unknown limits must not be invented. Migrate normalizers, budget resolvers,
config consumers, fixtures and logs with explicit compatibility; no global reinterpretation
of legacy max_input_tokens without auditing its callers. Tokenizer/model identity
must match the selected provider; fallback is labelled conservative and fail-closed
when no trustworthy capacity can be established.

Available input = min(known input-only limit, known context window minus effective
output allowance) minus safety margin. Apply only applicable known constraints;
at least one trustworthy applicable capacity bound is required. Reserve output once,
not twice. Margin is configurable, initially max(256, ceil(5% of limiting capacity)).
Full serialized prompt and transport overhead are included. Freeze policy/model/
tokenizer identities for preflight and revalidate before dispatch. No model call
is needed to measure capacity. Account rate limits remain distinct runtime failures.

Execution order: FULL-01 (llm), FULL-02 (document_structure), FULL-03 (app),
FULL-04 (UI), FULL-05 (document_structure integrated acceptance). Track 3/5 (60%);
FULL-02/03 are delivered in their owners; FULL-04/05 remain pending.

Implementation checkpoint: positional construction preserves the former shared-window
meaning in the third slot; all in-repository keyword fixtures migrated explicitly.
Old max_input_tokens-only construction without context_window_tokens now fails rather
than silently changing semantics. Input-only models explicitly pass context=None.
Strict positive integer validation rejects bool/invalid/unknown capacity. Shared
input_token_limit subtracts output only from context, then applies any input ceiling.
QA's existing TokenBudgetManager subtracts output downstream, so combined_token_limit
adapts to its combined budget contract; configured targets/utilization remain unchanged.
Normalizer, reading interaction context, full-text QA, config resolver, planner budget,
provider/retrieval/metrics logs and fixtures were audited/migrated. No persistence or
parser authority change. Enhancement budget policy v2 applies configurable margin
after limiting input capacity; unknown capability still rejects before model dispatch.
Existing non-enhancement fallback/excerpt behavior is retained, not presented as a
full-request guarantee. FULL-02 still owns complete source and transport accounting;
preflight/consent identity changes are now delivered by app FULL-03.

Validation: 66 unittest cases (9 new capacity cases plus 57 planner regressions),
10 standalone profile/config/interaction scripts, and git diff --check passed.
No paid LLM, production mutation, Docker restart or live deployment. Test entry:
PYTHONPATH=.:scripts .venv/bin/python -m unittest test_llm_capacity_contract
test_plan_prompt_budget test_plan_prompt_metrics test_structure_plan_contract
test_structure_plan_application. Standalone scripts run directly, not unittest discovery.

## Enhancement Token Counting Support (2026-10-20)

Supporting ENH-PLAN-04 (counted in document_structure only): LLMProvider exposes
optional count_input_tokens(text), default None. The original encoding_for_model
adapter could download on first initialization; WAIT-02 above replaces it with the
shared verified offline counter. Unsupported/missing tokenizer returns None without
logging source or exception text. encode uses disallowed_special=() so document
special-token spellings are ordinary input. This counts the local prompt, not
transport framing or billed provider usage. No completion request is made by this method.
Budget enforcement, conservative byte fallback,
output reserve and safe decision logs belong to document_structure, not provider
or parser authority. Mocked tokenizer adapter tests cover model selection, ordinary
special-token handling configuration and failure fallback; no live API evaluation.

## 1. Module Purpose

`llm/` 提供 completion provider 抽象與 OpenAI 實作，並定義模型能力 metadata，供 prompt 正規化與 token budget 計算使用。 **[Code-Confirmed]**

## 2. Position in Overall Architecture

- Prompt / LLM Interaction Layer（provider sub-layer）

## 3. Key Files

| File | Responsibility | Notes |
|---|---|---|
| `llm/llm_provider.py` | 抽象 provider + prompt text normalization helper | capability-aware excerpt normalize **[Code-Confirmed]** |
| `llm/openai_llm_provider.py` | OpenAI completion 實作 + model capability mapping | endpoint 分為 responses/chat_completions **[Code-Confirmed]** |
| `llm/llm_model_capabilities.py` | capability DTO | max input/output + endpoint kind **[Code-Confirmed]** |

## 4. Main Responsibilities

1. 封裝 completion backend。 **[Code-Confirmed]**
2. 提供模型能力資訊供 budgeting/normalization。 **[Code-Confirmed]**
3. 以統一 helper 進行 prompt excerpt normalize。 **[Code-Confirmed]**

## 5. Non-Responsibilities

1. 不負責 prompt 業務內容設計。 **[Code-Confirmed]**
2. 不負責 parser 邏輯。 **[Code-Confirmed]**
3. 不負責 persistence。 **[Code-Confirmed]**

## 6. Important Data Structures / Contracts

- `LLMProvider`
- `OpenAILLMProvider`
- `OpenAIModelName`
- `LLMModelCapabilities`

## 7. Module Relationships

- used by: `document_preparation/`, `profile/`, `question/`, `section_tasks/`, `app/qa_coordinator.py`
- depends on: `auth/`

## 8. Main Flows Involving This Module

1. QA answer generation completion。 **[Code-Confirmed]**
2. profile/question standardization/scope fallback LLM calls。 **[Code-Confirmed]**
3. prompt excerpt normalization by capability。 **[Code-Confirmed]**

## 9. Persistence / Side Effects

- read/write persistence：否
- call external service：是（OpenAI）
- diagnostics：provider init/complete logs

## 10. Known Legacy / Compatibility Behavior

1. model name underscore alias compatibility（`gpt_4.1_mini` -> `gpt-4.1-mini`）。 **[Code-Confirmed]**

## 11. Current Risks

1. risk：capability mapping 過期
- why：token budget 可能不準
- guardrail：定期校驗官方模型規格 **[Needs Confirmation]**

2. risk：輸出 token floor policy 與成本衝突
- why：輸出預留會影響延遲/成本
- guardrail：保留 config target + floor log

## 12. Open Questions for Maintainer

1. 是否要把 capability mapping 外部化配置？ **[Needs Confirmation]**

## 13. Suggested Next Documentation Improvements

1. 補 provider capability version policy。

## 14. Future Direction Note: Reading Interaction Capability Boundary

> 本節記錄 reading interaction 對 model capability metadata 的使用邊界；不代表目前 implementation。 **[Maintainer-Provided] + [Future Direction]**

1. Reading interaction context selection should use provider capability metadata to decide whether full target context fits in one request. **[Maintainer-Provided] + [Future Direction]**
2. If target content exceeds model capability or configured budget, orchestration should use compact semantic context rather than forcing oversized prompts. **[Maintainer-Provided] + [Future Direction]**
3. The LLM provider should remain a completion/capability boundary. It should not own reading target resolution, prompt business wording, artifact persistence, permission policy, or quiz count defaults. **[Code-Confirmed] + [Future Direction]**
4. Interaction artifacts should record the effective model/capability context used by upper layers where available, but provider metadata itself must not become parser or hierarchy authority. **[From HLD] + [Future Direction]**


## Preparation single-attempt completion (2026-12-01, planned repair)

Expose complete_text_once using existing once-with-budget implementation. Keep ordinary completion behavior, model selection, output reserve and completion admission unchanged. Test SDK attempts/close and detector propagation without network or real waits.

Evidence motivating repair: /tmp/deep-reader-pipeline-20261201-eD86jb/diagnosis.md. New evidence will distinguish controlled regressions from live-provider and deployment acceptance. No deployment, source-data writes or environment changes in this unit.

Implemented `complete_text_once` delegates to the existing single-attempt SDK
adapter; ordinary consumers retain their original retry settings. The base port's
compatibility method invokes legacy providers once; only adapters implementing the
no-retry transport can guarantee one external attempt. The production OpenAI path is
covered with the actual SDK and `httpx.MockTransport`, including timeout propagation,
client close, unchanged model/output budget/ordinary retries, and both API modes.
Combined preparation selection: 44 passed, pytest 2.59s / wall 3.43s, exit 0; no live
model or network/deployment acceptance. Logs in
`/tmp/deep-reader-prepare-fix-20261201-w5aUHr/`; pending external review.

## LLM-REGISTRY-01 — explicit provider selection (2026-12-02)

This design replaces the proposed multi-key/order/automatic-candidate design.
Unit 1 (implemented, external review pending): `LLMProviderType` canonical Enum,
explicit dictionary registrations, lazy resolver and existing OpenAI adapter.
`get()` uses the immutable configured type; string/Enum requests normalize trim
and case and must match it. Unknown/empty/wrong-type requests and mismatches fail
before dependency import or builder calls. No key guessing, fallback, probing,
polling, retry or alternate-provider dispatch. One resolver owns one cached
provider/model, including budgets and dispatch; requirements are checked even on
cached lookup. Errors contain only canonical type, stage and fixed reason codes.

Registration owns default model, supported models, declared capabilities and lazy
builder/dependencies. Unit 1 registers only real OpenAI; Gemini is a known type
but `provider_not_implemented` until its actual adapter is reviewed. Tests may
inject explicitly fake Gemini registration; that is not production support.
Registration capability declarations are adapter contracts, not remote guarantees.
The resolver verifies required methods and actual model identity before publishing
the instance. Text, structured-output and single-attempt capabilities remain
separate; no assumption that schema output and once dispatch can be combined.
OpenAI public model Enum moves to a lightweight module and is re-exported at its
old path. `llm` package exports become lazy; import-only paths do not load SDKs.
The existing APIKeyProvider get() injection remains; the new builder supplies a
private immutable key snapshot, never OpenAIAPIKeyProvider's environment lookup.
Ordinary and single-attempt transport/budget/completion policies remain unchanged.

Unit 2 (not implemented here): real Gemini adapter, ApplicationLookupContainer,
startup loader/Compose and provenance wiring. It must use the two fields from
config, remove the OpenAI bridge, preserve provider/model identity across count,
admission/dispatch/provenance, and reject incompatible embedding before any call.
Current OpenAIEmbedder cannot accept a Gemini key; no second key, vector model
switch, index rewrite or claim that Gemini completes Prepare/index is authorized.
Existing stored provenance remains readable without rewriting results.

Acceptance: synthetic keys and fake builders for selection/normalization/isolated
construction/snapshot/reuse/dependency/capability/model/errors; actual OpenAI with
mocked SDK transport for explicit-key injection, completion admission and a single
failed dispatch with close. No real services, databases, books or deployment.

Unit-1 local evidence: `/tmp/deep-reader-llm-registry-unit1-20261202/`.
First selection: new tests 30 passed, pytest 1.93s / command 2.72s, exit 0.
After explicit-None admission and dependency-error controls, final selection:
33 new cases + 3 existing detector/transport regressions = 36 passed,
pytest 1.89s / command 2.70s, exit 0, zero skip/xfail. Executions overlap;
they are not 66 unique cases. Both SDK endpoint transports stay mocked and close
after exactly one timeout attempt. Existing regressions also admit completed
responses for both endpoints. No remote credential/quota/quality acceptance.
AST comparison preserves the OpenAI Enum and entire adapter class except its
shared retired-model constant; AppDIConfig changes only the Enum import. This is
supporting static evidence, not a substitute for the native pytest result.

Explicit `get(None)` is invalid; only omitted selection uses configuration.
The new resolver model argument is programmatic/canonical and fixed per instance,
not a new environment field. Legacy direct adapter model aliases remain unchanged.
No new embedding builder or application wiring is present: registry tests prove
that selecting a fake Gemini does not import/create embeddings, not that the
legacy production bootstrap is safe to run with a Gemini key. Unit 2 must replace
that bootstrap before Gemini can be configured there. No stored provenance or
book content is touched. A real Gemini adapter must also reconcile its capability
DTO/endpoint contract before registration; OpenAI endpoint facts are not Gemini facts.

## LLM-REGISTRY-02 — unit 2 plan (2026-12-02)

Use partner commit c6203b65aba1a8a1f4e3f8bcd716da5cc6e2b34b as the
SDK invocation reference only (_GeminiInteractionsVisionTranscriber). It is not a
pre-existing LLMProvider. Do not merge its EPUB/UI/database changes or vendor env
fallbacks. A general Gemini adapter must explicitly inject the key, disable SDK
retry AND automatic continuation, require completed/non-refusal text, retain
output-budget/schema validation and close its owned client. Gemini metadata must
come from official model documentation, with an independent endpoint kind and
input/output limits. No OpenAI tokenizer impersonation; absent local counting
returns None so existing conservative/fail-closed policies apply. Real SDK/mock
transport verification is required before declaring Gemini implemented. Current
SDK 3.6.1 requires tenacity<9.2 while the existing lock pins 9.2.1; compatibility
planning is underway, no environment rebuild or unrelated package upgrades.

### Unit 2 implementation and bounded evidence (historical delivery; approval below)

Current implementation supersedes the unit-1 unimplemented-Gemini boundary. The
registry now explicitly registers OpenAI and Gemini; the latter uses the partner's
explicit-key Interactions pattern, not its EPUB/image rules or environment lookup.
Model `gemini-3.5-flash-lite` has a separate `gemini_interactions` endpoint identity,
1,048,576 input and 65,536 output ceilings from the official model page:
https://aistudio.google.com/docs/models/gemini-3.5-flash-lite . SDK source reference:
https://github.com/googleapis/python-genai (the tested package is pinned 3.6.1).
Only this Gemini model is registered; no general claim about other Gemini models.

The adapter sets explicit key, vertexai=False, base URL/API version, retry attempts=1,
automatic_continuation=False, store=False and one output budget per request. It
requires completed status, no errors/continuation, only nonempty model text (thought
steps may be ignored), and rejects refusal/tool/partial output. Known ignored schema
constraints are rejected before transport; domain output validation remains required.
Interactions wraps transport exceptions in its private `_interactions_errors`
hierarchy in SDK 3.6.1; this version-bound adapter normalizes those errors without
exposing SDK text. No fallback provider, remote count or authentication probe.
The owned sync client closes once; tests exercise SDK-owned HTTP clients, not
externally owned injected clients. Application logging filters SDK payload records.

SDK compatibility required tenacity 9.2.1 -> 9.1.4 plus ten new packages, including
google-genai 3.6.1 and its necessary dependencies. Requirements, constraints and
macOS lock were pinned consistently; pip check passes. No other existing version
changed, no environment rebuild. The initial dependency conflict remains recorded.

Gemini local counting is unavailable (`None`), not an OpenAI encoding estimate.
Language detection with the formal service and mock HTTP passes. Learning measured
capacity rejects before generation; ordinary service fallback exists only where
its existing contract allows it. There is no claim of a fully Gemini-enabled
Prepare/index/QA or learning generation pipeline. Schema-unsupported requests fail
before transport. Legacy stored results/provenance remain readable and unchanged.

Evidence: test_gemini_provider.py 20/20 (1.67s pytest, 2.17s process), real SDK with
httpx/httpx2 MockTransport; tests include success, JSON schema, blank/refusal,
partial/missing status, 429/500/503/timeout, one attempt/close, explicit key, zero
remote count and formal learning fail-closed/provenance. test_llm_provider_registry.py
33/33 ran within the earlier 59-case selection. Initial tests exposed a timeout
classification bug, now fixed; raw failure logs are retained. No live model/DB.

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

## WINTER-INTEGRATION — scoped EPUB/Vision merge (2026-12-02, planned)

Integrate partner c6203b65aba1a8a1f4e3f8bcd716da5cc6e2b34b into the current
7b88152ea1648e8aa8692a5f9335498ed36fcc01 lineage with a true two-parent merge.
Preserve the approved registry and explicit lifetime restart. EPUB native extraction
is local only. Explicit gemini_vision uses a narrow image transcription capability
on the selected provider, with the same immutable settings/model/client lifetime;
OpenAI must reject this capability before SDK construction or persistence. No new
vendor keys, model environment variables, provider fallback or embedding changes.

The loader owns bounded archive/XML/HTML parsing, extraction identity and source
verification. Current extracted routers own EPUB transport/lifecycle; UI forwards
mode and consumes authoritative readiness/provenance. Partner main.py handlers must
not replace current routers. Existing PDF/TXT and namespace/source protections stay.
Vision must issue one request, disable continuation, validate completion/content,
recognize only an explicit decorative sentinel and close owned resources exactly
once. Native and vision/settings cache identities are distinct.

Acceptance uses synthetic ZIP/JSON, formal services/routers and real SDK mocked
transport, plus scoped UI checks. No real DB/model/books, Docker, deployment or
push. Token counting and Gemini Embedding are separate follow-ups. Original partner
claims and prior approvals are historical evidence, not approval of this merge.

### WINTER-INTEGRATION bounded result (2026-12-02; pending exact-SHA review)

IMAGE_TRANSCRIPTION is a separate registered capability only for Gemini. OpenAI rejects before SDK construction. The selected Gemini adapter uses its existing explicitly keyed client, one request, timeout, no automatic continuation, completion validation and exactly-once Resource close.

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

ImageTranscriber remains an optional narrow port, now carrying admitted actual
provider_name as provenance alongside model_name. Registry alone maps configured
provider to real capability implementation. No vendor-based decisions in UI/API/loader,
no new implementations, no mandatory image method on text LLMProvider. Existing
single attempt/completion/resource and no-network local admission remain unchanged.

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
