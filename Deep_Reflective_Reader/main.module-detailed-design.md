# main.py Detailed Design

## EMBED-01 shared provider logging policy (2026-11-18, locally verified)

Both configured stream and rotating-file handlers reject raw records from the
`openai`, `httpx`, `httpcore` and `llama_index` logger namespaces, including children
and all levels. Filtering is at the output boundary, not an ancestor logger filter
or only a root/SDK level adjustment; explicitly enabled SDK DEBUG cannot bypass it.
No raw payload inspection, regex credential guessing, or body formatting is needed.
This covers these configured sinks; it is not a claim to sanitize arbitrary
application messages or third-party custom sinks outside configure_logging.

The existing httpx exchange observer remains upstream of the output filters and
emits only the allowlisted endpoint label, integer status and current stage ID via
`external_exchange`; full URL, query, userinfo, headers, reason phrase, body and
SDK exception text are excluded. Request ID is attached by the existing context
filter. Count each completed exchange once, independently of the two sinks; stage
completion/failure duration and safe error type remain available. Application
DEBUG and safe application metadata are retained. Reconfiguration must not duplicate
exchange observers. No changes to API error propagation, vectors or retries.

Local evidence: `/tmp/embed-01-121cc96/report.txt`. New sink/SDK suite 13/13;
scoped formal regression 72 methods/functions passed, zero skips. Original external
DEBUG privacy assertion failed before the change and passes afterward; INFO control
and eight SDK adapter methods pass. Numeric 17/17 and caller 16/16 named controls
pass separately. No live model, private-book semantics, SQL, full app/TCP/UI or
Docker acceptance. Latest local review SHA still requires external approval.

## EPUB upload, lifecycle and preparation transport (2026-12-01, locally verified)

`_RAW_DOCUMENT_EXTENSIONS` and raw/upload source-type helpers include `.epub` (`"epub"`). `/documents/prepare`, `/documents/prepare-task-layout` and `_pdf_extraction_failure_response` forward `request.epub_extraction_mode` to `DocumentPreparationPipeline` and project `epub_extraction` (`EpubExtractionMetadataResponse`) alongside `pdf_extraction` while preserving all existing upload bounds, conflict policies and generation fences.

## CONFIG-01 name-resolution dependency (2026-11-12)

Raw candidates keep their source suffix unless the active repository proves a
unique legacy owner. Upload reject/replace/create_distinct policies use the same
identity domain; replace only overwrites an existing exact raw source. Upload
advances both qualified and legacy-stem file generations so neither kind of stale
rename command can adopt a replacement. Lifecycle resolves aliases before file
effects. Rename receipts retain original raw-move evidence for alias retries;
source tokens, epochs, physical identities and generation fences still apply.
A legacy qualified derived directory is moved only with its matching raw source
evidence. No inactive structured backend is consulted or modified.

CONFIG-03 follow-up (implemented): upload and rename use config's shared destination
conflict predicate, including exact legacy stem ownership. A rejected new rename
leaves journals and all document resources unchanged; receipt/recovery handling
retains the existing identity fences. See config's CONFIG-03 acceptance contract.

## SCHEMA-01/02 transport dependency (2026-11-11, implemented)

All document path/query parameters consume the same api_schemas document-name
contract as JSON inputs. Invalid names and content batches above 20 IDs are rejected
at request validation before route services execute. Existing successful payloads,
unknown-ID 404 and no-hidden-mutation content behavior remain unchanged. Explicit
lifecycle helper validation also uses the shared logical-name policy. Multipart
filenames use the same policy while preserving the existing 400/unsafe_filename
upload envelope. Invalid JSON/path/query names return 422; a valid name resolving
to an outside-root stored symlink keeps the service's 400/invalid_document_path
error mapping. Neither path loads or modifies the outside document. Evidence:
`scripts/test_api_schema_audit.py` covers these HTTP boundaries, including TCP.

## MAIN-06 pending recovery correction (2026-11-11, implemented)

Upload publication and raw/derived delete join the app-owned file identity lock and
advance the affected logical name's persisted generation before changing files.
Rename retains its existing DTO and status contract. Its pending journal validates
captured source/destination generations and physical move identity before recovering
repository state or moving files. A deleted/reuploaded same-byte file cannot satisfy
an old pending command; return 503 failed/recovery_required with the original
operation ID and leave both replacement and journal unchanged. Normal lost move
acknowledgements reconcile the original inode and recorded stage.

Acceptance: file and real PostgreSQL HTTP upload -> rename interruption -> API delete
-> same-byte upload -> retry for before move, after move acknowledgement loss and
after acknowledged moves; include replacement at source and destination. Preserve
existing journal/repository/raw/derived/receipt failure-recovery cases and concurrent
same-command deduplication. Upload response, bounded streaming, no-parser/no-provider
contract and explicit reimport remain unchanged.

Validation: 393 backend regression executions pass without skips; final rename
matrix has 120 file/real PostgreSQL cases including 10 actual TCP HTTP cases.
The eight original HTTP repros fail with incorrect accepted responses on b6d5df24
and pass after this correction. Additional cases cover simulated inode/stat reuse,
new move-stage write/ack failures, v2 compatibility and identity-storage failure.
Nine standalone route/schema scripts pass; Python compilation and diff checks pass.
Evidence: `/tmp/audit-main-b6d5df24/`. No UI change, Docker deployment or push;
external review of the new candidate is pending.

## MAIN-01/05/06 follow-up (2026-11-11, implemented)

Rename requires a caller command_id and expected_source_token. GET /documents/lifecycle/rename-context?doc_name=... is a pure identity projection from the active repository and optional raw file identity; it neither creates journals nor repairs state. A new user command reads context then submits its UUID. Unknown-outcome retries keep the exact command and token. Missing identity is rejected before mutation. Completed historical commands cannot rename a recreated source. File and real PostgreSQL HTTP regressions cover raw-only cycles, explicit reimport, delayed commands, recovery and unchanged new-book payloads.

Validation: `scripts/test_main_rename_audit.py` (90 file/real PostgreSQL HTTP cases, including six TCP cases) and the related 361-test regression run pass without skips; two final incarnation/byte-preservation checks also pass. Nine route/schema scripts pass after updating rename request fixtures. UI type/build, 21 controller groups, lifecycle service retry checks and 1280px/390px rename flows pass. Local evidence: `/tmp/audit-main-ac544288/`. External review pending; no deployment/push.

Limits: the existing broad `test-library-workflow.mjs` times out while entering the reader, before reaching rename; this is not counted as passed. Focused Library rename flows use real React/service code with mocked HTTP. Backend tests use isolated files and disposable real PostgreSQL, not production books or paid providers. R1–R5 interaction code is unchanged; the full prior navigation/source-reset browser matrices were not rerun. Old version-1/2 pending journals fail closed for explicit maintainer recovery; completed historical receipts are retained.

## MAIN audit correction (2026-11-11, implemented)

Rename delegates to the active repository through `app.document_rename`. File
mode must use its installed learning lifecycle (preferences/tombstones, sentence
resources, results, operations and receipts); PostgreSQL-only documents require no
local artifact. Inactive structured JSON is neither inspected nor moved. Raw and
FAISS resources remain shared filesystem resources and are optional.

Preflight validates names, resource kinds, destinations (also when the source lacks matching files) and access before any
identity change. The application persists a scoped rename journal before invoking
the repository. Repository commit precedes optional file moves; interrupted work
returns HTTP 503, `status=failed`, `reason=storage_failure`, `recovery_required=true`
and an operation ID, never a total rejection. Repeating the same explicit rename
reconciles the recorded source epoch, completes matching repository recovery and
moves, and returns success only after all effects are durable. Other pending
renames in that scope conflict. Reads never recover. Conflicts before any durable
mutation remain 409. Recovery refuses changed/recreated identities or resources.

Upload keeps the existing typed response and conflict policies, but receives and
parses multipart incrementally: 50 MiB file, 51 MiB entire request, 16 KiB per
non-file field, three parts (one file, optional title and conflict_policy), bounded
part headers and boundary. Limits apply without Content-Length and with a false
length; excess stops application receive immediately and returns typed HTTP 413
`file_too_large`. Malformed/duplicate parts remain validation failures. Temporary
file resources close on every exit, including disconnect; destination publication
occurs only after complete validation. Upload does not prepare or call providers.

Acceptance: actual file/real PostgreSQL HTTP rename with populated learning state,
late writers, inactive leftovers, per-stage injected failures and explicit retry;
ASGI streaming upload early-stop/cleanup and existing response/logging regressions.
The logging fixture now uses the real StructuredDocumentBuilder to produce current
Common policy provenance. Assertions retain reuse, no raw load, one loader call,
and add unchanged save count. Upload receive/parse timing now includes incremental
hashing; upload_hash reports the completed digest rather than a second hashing pass.

Evidence: `scripts/test_main_rename_audit.py`, `scripts/test_upload_stream_limits.py`,
`test_upload_preparation_logging.py`, existing lifecycle/upload/schema scripts and
the learning lifecycle/routes regressions. Private before/after logs and commands
are in `/tmp/audit-main-0497d65/`; these are local review evidence, not deployment.
Final rename matrix: 64 cases pass. Related regression run: 333 cases pass with no
skips; nine existing route/schema scripts and UI build/21 controller groups pass.
The stream test also uploads an immutable backup excerpt into temporary storage
and checks exact bytes/SHA-256; no OCR, paid LLM or production books are mutated.


## Shared sentence translation (2026-11-09)

Recovery addition (2026-12-01, implemented; external review pending): POST translate/status accepts the existing
block/language selection, returns exact target/source revision/hash, safe operation
state/handle and optional saved record, with no-store. It is strictly read-only.
Generate gains an all-or-none explicit retry bundle: retry_operation_id,
acknowledge_possible_duplicate_cost=true, expected_content_hash and
expected_reading_revision, with an explicit new mutation_id. Invalid bundles are 422;
changed source or retry identity is 409; storage/status failures remain safe 503.
Unknown still means 503 translation_outcome_unconfirmed, not proof of a failed or
successful charge. No automatic retry, polling or changes to learning routes.
The existing main registration consumes this same translation router; no separate
test endpoint or main bootstrap is used. Complete status/generate JSON, no-store,
invalid consent, changed source/operation, safe read failure and replay are covered
by the 26-case bounded run documented in app; external exact-SHA review pending.

Ordinary translate/read and translate/generate retain their existing request and
successful response schemas. Saved records can be read-only aggregates of canonical
aligned results; persisted means the aligned result was durably committed, not that
another paragraph string was written. The response reports the actual generation
prompt version. translation_outcome_unconfirmed is a 503 response for unresolved
accepted work, preserving the same command identity for explicit recovery. Reads
never migrate legacy records or start generation. Learning routes remain unchanged.

Validation: 470 backend tests and actual API/React mode-switch acceptance pass; detailed evidence and limits are recorded in the shared section_tasks design.


## Learning completion wait route (2026-11-09)

POST `/documents/reading-interactions/learning/operations/wait` uses the existing
operation handle and response projection. The async route races the learning service's bounded
completion observation against ASGI disconnect; cancellation cleans observer tasks
without cancelling accepted generation. It shares the existing no-store/error
mapping and performs no generation, mutation, retry or recovery. An acceptance
receipt remains distinct from completion; callers read the saved result after
verified success. Existing status/read/reconcile endpoints remain available for
explicit recovery. File/PostgreSQL HTTP and real API Reader tests verify the new
route, committed revision, missing operation and no duplicate model dispatch.

## Language Learning Reading Mode Plan (2026-10-28)

**[Code-Confirmed: LLRN-16 implemented and verified]** [Canonical design](section_tasks/module-detailed-design.md#language-learning-reading-mode-plan-2026-10-28)；[task dependency queue](section_tasks/module-checklist.md#language-learning-reading-mode-queue-2026-10-28)。Production source 已註冊 API/lifespan；未宣稱已部署或完成 UI／LLRN-20..22 整合及語義品質 gate。

`learning_routes.py` 在 `main.app` 註冊 [12 個正式 endpoints（原 LLRN-14 加上 completion wait）](api_schemas.module-detailed-design.md#fixed-transport-surface)：options、workspace read/save、book read/apply、learning read/generate、operation read/wait/reconcile/partial、command lookup。既有 `/api` browser proxy 前綴不變。Routes 只驗 DTO、呼叫 learning/preferences services、使用既有純 projections；不實作 prompt、切句、SQL 或 claim policy。成功及錯誤回應均 `Cache-Control: no-store`。Saved read/options/status 不改設定、不啟動模型或 recovery；task-layout/content/catalog 仍維持原責任。

### Runtime ownership and request handling

`main` 將既有 container 綁到 app state；`learning_lifespan` 在接受並行 HTTP 前建立並發布唯一 runtime，避免第一批請求競爭建立 worker。Resource construction 不初始化 provider/tokenizer、建表、修復 journal 或生成。依賴只取得已發布 runtime，缺 runtime 明確 503，不在 request 再建一份。Shutdown 在 threadpool 執行 `container.shutdown_resources()` 並等待已接受工作完成，再移除 app state；browser/request cancellation 不擁有 worker。再次啟動同一 app 可重建 worker，storage instance 保留。Process crash／unknown 仍須明確 reconcile，沒有 startup 自動接管。

Book read/apply 透過 learning 的 `read_book_preferences` 先驗 canonical document 存在，再讀偏好；不存在返回 404，不建幽靈設定。Apply 使用 server 讀到且同 expected revision 的 book 做 `to_settings` 純 merge；override 省略保留、null 清除，inactive/unknown modes 保留。兩個 revisions 與 eligibility 仍由 preference owner 在保存邊界驗證；同語拒絕。No-op 不推進 revision；unknown preference commit 必須 read_preferences 對帳，不可把錯誤當 rollback 或盲重送不同 payload 的同一 mutation ID。

Generate 的 server learning `source_binding` 從 hierarchy 解出實際 block；DTO 比對 opaque source token，然後將 actual binding 交既有 `LearningService.request`。語言／級別／模型仍由 server 決定。Claimed/coalesced/resuming 只是已接受／進行中，沒有 result_revision；reuse 從 durable receipt 取得 revision，reconcile succeeded 從已成功 operation 取得證明。Receipt 保留原接受結果，不把原 claimed receipt 改成 saved；前端另查 operation/current result。Unknown 先用 command ID lookup，必要時明確 reconcile；unknown retry 必須新 command 及可能重複費用確認，HTTP 層不自動重送。

Operation handle 按書籍及 server scope 查找，不跨書搜尋。找不到 operation 的 read/reconcile 是 typed missing outcome；不存在的 document/block 讀取／生成是 404。Partial 使用 learning `read_partial_snapshot` 的 status → bounded checkpoints → status 樂觀一致性檢查；來源／設定／operation 改變回報 409，不回傳互相矛盾的 count/batches。這不是跨 profile/SQL 原子 snapshot；完整 checkpoints 仍不能冒充 final committed result。

`learning_route_errors.py` 的 route-local wrapper 使用 LLRN-14 error union：422 invalid/ineligible/capacity、404 missing、409 source/settings/operation/preference CAS、503 provider/storage/worker unavailable 或 unknown。未啟用 learning 回傳 domain 的 `learning_mode_not_active` 原因；active learning 不再 eligible 時保留實際原因（例如 same_language）。RequestValidationError 不回顯 raw input，未知 exception 不回傳 stack/provider body。Unexpected mutation failure 採 unknown + lookup_command/read_preferences，避免已提交後的 response/projection failure 被誤報 rollback。日誌只有 route name、安全 code/status；其它 API error shape 保持原樣。

### LLRN-16 verification (2026-10-28)

`scripts/test_learning_routes.py` 50 tests passed：23 file + 23 真 PostgreSQL HTTP cases，以及 4 application registration/lifespan cases。包括正式 main/OpenAPI、11 契約、no-store、read purity、same-language、mode retention、CAS、missing/storage distinction、provider unavailable、admission、雙 client coalescing、lost claim/preference/response ack、unknown retry consent、partial failure/race、source edit invalidation、shutdown drain/restart。另 201 schema/orchestration/preferences tests、35 ordinary translation/content tests、11 task-layout readiness tests passed；舊 layout test 的 sibling import 需 `PYTHONPATH=.:scripts`。沒有改現有讀取為生成入口。

兩本 hash-verified immutable 備份短段落經 production router/lifespan/DI 與真 SDK HTTP fixture，完成 workspace/book apply、read→generate、shutdown drain、restart→saved/reuse，分別 2/4 aligned rows、各一次 offline transport；backups unchanged。外部證據 `/tmp/llrn16-books.json`，不是 live-provider 語義驗收。SQL 使用 disposable PostgreSQL/random schemas；沒有使用者 migration、production restart、UI 或模型品質完成宣稱。

## Persisted Translation API Plan (2026-10-26)

**[Code-Confirmed]** TRUI-05 implements the
[shared plan](section_tasks/module-detailed-design.md#persisted-block-translation-plan-2026-10-26).
Retain block-only generate input doc_name/content_block_id/target_language and optional
source_language; a bounded mutation ID supports same-command replay. Never accept raw
text, parent IDs, client plans, arbitrary model settings or namespace overrides.
Constrain public language codes to the actual registry, not the first phase's wider
syntactic tag set. For example, use zh when zh-Hant is not itself registered.

Implemented read endpoint: POST /documents/reading-interactions/translate/read,
body doc_name/content_block_id. Return resolved current block/source binding,
language_codes, nullable default_source_language and bounded saved translations.
One read supplies Modal options and saved sections; no separate broad language/profile
API, whole-book fetch, model call or preparation is needed. Missing profile language
is not a reason to hide saved translations. Distinguish absent profile from storage
failure; never silently claim an empty saved list after a failed repository read.

Generate first validates the language pair after resolving an omitted/null source
from the existing profile. Equal source/target returns HTTP 422 with detail
`translation_same_language`, including saved-target hits and replay attempts, with
no model call or write. Then an existing source-valid target-language record returns without LLM
or writes; source_language and mutation_id in that record remain its original values.
Only a missing target language generates. New generation returns success only after durable commit, with language-keyed record
identity, resolved codes/text/status, timestamps/revision and source binding. Preserve
the existing envelope/payload pattern where practical; do not equate HTTP 200 with a
saved translation for untranslatable. The TRUI-01/05 payload/schema contract is
implemented. Saved result reads permit recovery after response loss without claiming
to report the status of an in-flight operation.
Retain sanitized 404/409/413/422/502/503 semantics and no-store responses. Backend
must validate registry membership again; UI combo-box restrictions are insufficient.

No translation delete/edit endpoint is requested; source-dependent cleanup uses the
existing body mutation transaction. Add only necessary no-change/invalidation fields
to body update responses so UI does not refresh layout or infer destructive scope.
Generate adds envelope.persisted and record (null for untranslatable); successful
records expose source/target language, status/text, timestamps, revision, mutation_id
and effective_content_hash. Same-language CAS/replay conflicts return 409. Read is
POST with no-store for private content, not a mutation. Pydantic rejects extra fields
and unregistered codes; response validation checks committed-record/payload parity.
The recorded route/container/OpenAPI and real SQL/browser acceptance passed without
restarting production Docker. The stateless contract below is historical phase evidence.

Recovery clarification (2026-10-26): `translation_routes.py` maps
`translation_provider_failed`/`translation_invalid_output` to 502, and capacity/profile
unavailability to 503. These recognized failures are distinct from a gateway's generic
502/504 or a network interruption. `translation_service_unavailable` can also cover
an unexpected action/commit exception, so HTTP 503 alone does not prove rollback.
The UI distinguishes these outcomes and offers explicit retry without locking
language selection; no new endpoint, automatic generation or operation-status API
is introduced by that correction.

## Block Translation API (2026-10-26)

**Historical TRANS-API-02 contract, superseded by the persisted API above.**
The generate-only/no-persistence scope and `zh-Hant` example below belong to the
initial phase. Current interactive requests use exact registry codes (for example
`zh` when `zh-Hant` is unregistered), and current routes include saved reads and writes.

`translation_routes.py` registers POST `/documents/reading-interactions/translate/generate`
(browser proxy prefix: `/api`). Main installs the container's TranslationAction in
app.state; the dependency is replaceable for isolated tests. No provider/domain
policy is implemented in the router. This phase exposes only block translation,
not a general text-translation, parent-target, read/cache or persistence endpoint.

Request example:

```json
{
  "doc_name": "Madame Bovary",
  "content_block_id": "20303:content:2",
  "target_language": "zh-Hant"
}
```

IDs above are illustrative; use the current server-returned block identity.
Optional `source_language` is Translate from: omitted/null uses the existing
profile language; explicit supported code overrides it. No source text, target
hierarchy object, parent IDs, model settings or raw prompt accepted. Unknown
request fields fail validation. Source language is never inferred from browser UI.

Response has envelope (resolved target, interaction_type=translate,
status=completed/partial/untranslatable, source_structure_version, reading_revision,
effective_content_hash, schema/prompt versions) and payload (resolved source_language,
target_language, translated_text). Untranslatable is HTTP 200 with null text;
partial remains explicitly partial. No fabricated artifact/session IDs or success
on malformed model output. effective_content_hash is SHA-256 of translated source
block text, not the existing task-unit source_hash field.

Errors are sanitized `{ "detail": "translation_..." }`: 404 document/block missing;
409 source changed during translation; 413 capacity exceeded without completion;
422 invalid request/target/text or source_language_required; 502 provider failure
or invalid output; 503 profile/capacity/service unavailable. All responses are
no-store. No automatic retry, new persistent state or frontend delivery is implied.

## Cleanup Record Transport (2026-10-25)

RCR-03 adds optional nested `refresh` to POST and a minimal GET variant on the same
route. Supply `refresh_mutation_id`, `expected_revision`, `source_token`, and optional
`block_offset`; this variant rejects review/history/block-filter combinations.
Transport forwards to `ReadingContentService.read_refresh`, without assembling
scope or loading layout. Stale/missing mutation binding returns 409; malformed query
types/ranges return 422. Successful same-ID POST replay may report stale refresh
scope while still acknowledging the original commit. Domain design is authoritative;
this supporting transport work is counted only under document_structure RCR-03.

CLEAN-RESTORE reuses GET/POST `/documents/{doc_name}/reading-content`; no new
route or route-owned mapping logic. GET projects cleanup records and backend block
edit flags without writes. POST forwards `cleanup_edit` or `cleanup_restore` with
opaque cleanup_record_id through the existing revision/source/mutation-ID guarded
repository service. Clients cannot supply insertion offsets or replacement block IDs.
Actual FastAPI contract tests in `scripts/test_cleanup_history.py` pass; source-domain
and persistence semantics belong to document_structure/db, not this transport layer.
This supporting change is counted once under CLEAN-RESTORE, not a new main task.

## Standalone Cleanup Transport Plan (2026-10-23)

**[Code-Confirmed: SCLEAN-06, 2026-10-24]** These three routes and their strict
schemas are registered in source. SCLEAN-07 now supplies production service composition;
an unconfigured service reports unavailable, not executable cleanup. Canonical
[service design](document_structure/module-detailed-design.md#independent-smart-cleanup-2026-10-23).

| Implemented route, relative to existing API mount | Purpose |
| --- | --- |
| POST /documents/{doc_name}/smart-cleanup/preflight | Read-only eligibility/capacity/impact and bound operation/consent handles; zero LLM calls |
| POST /documents/{doc_name}/smart-cleanup | Explicit execute or resume for the same confirmed operation |
| GET /documents/{doc_name}/smart-cleanup/{operation_id} | Read-only reconciliation of operation outcome; never resumes work |

Routes validate/forward to the app cleanup service and use existing namespace/access
resolution. They do not load raw source, match quotes, run transactions or choose a
model. No public generate-plan/apply-plan endpoints, provider tuning, raw prompt,
canonical offsets or hierarchy payload. Existing reading-content audit and single
Undo suffice; no duplicate cleanup history/Undo API. Add narrow DI at composition
without changing provider settings or import-time model execution.

Preflight creates a fresh opaque operation handle/confirmation binding without
persisting content. Execute submits only those handles; replay reconciles, while
an explicit new attempt obtains a fresh preflight. Unknown outcomes never imply
safe re-execution. Consistent 404/409/422/503 transport errors are distinct from
typed cleanup no-op/partial/failed outcomes and postcommit layout failure. Preserve
existing enhance routes and their structural success fields; do not turn Common
reparse into a disguised cleanup action. Old deployed servers remain unsupported,
not silently routed to reparse by the frontend.

### SCLEAN-06 Delivery (2026-10-24)

`main.py` registers the small `smart_cleanup_routes.py` router, owned by this API
module. Its dependency reads a server-configured namespace-scoped service from
`app.state.smart_cleanup_service`; tests inject the actual SCLEAN-05 use case.
No public namespace selector, new auth scheme, import-time model request or unlocked
fallback is introduced. SCLEAN-07 wires accepted-input/readiness ports and the shared
enhancement lease through container.smart_cleanup_service into app.state. Missing
ports/unsupported storage still return 503 with execution_available=false and
reason=cleanup_service_unavailable; execute/lookup return sanitized errors. Production
composition and the default route dependency are tested on disposable SQL; source
registration is not deployment. Frontend entry remains SCLEAN-08/09.

Preflight accepts no body or an empty object. Execute accepts only operation_id and
confirmation_token; submitting these is explicit consent. Same-operation POST calls
the app service, which can resume committed layout under its existing lease, without
regenerating cleanup. GET never executes or resumes. New attempts require new
preflight handles. App verifies a one-way token commitment even after restart;
the token itself is not persisted in receipts. Pending review counts come from the
app/domain snapshot, not another route-level document load or UI inference.

Transport mapping: 404 missing document; 409 stale/invalid/expired consent, busy
operation, source/revision/policy conflict or an unknown POST outcome; 422 invalid
body/path/query; 503 unavailable service/capacity measurement/storage reconciliation.
Unknown GET is 200 with phase=unknown, commit=unknown and retry_action=reconcile;
it is not permission to regenerate. Capacity overflow/ineligibility preflight is
200 with execution_available=false and no handles. Provider/plan failure, no-op,
partial cleanup and postcommit layout failure remain typed operation outcomes:
HTTP 200 alone never proves content changed or reading is ready. OpenAPI declares
the typed state/error unions for non-2xx responses. A missing outcome is never
filled with zero counts or success. Historic superseded results cannot claim ready.

All three routes reject unknown query parameters; GET also rejects a body. A scoped
route wrapper sanitizes validation/exception details and applies Cache-Control:
no-store on success and failure, without changing legacy route error behavior.
Plans, source text, private bindings, model limits and provider errors are excluded
from output. Existing enhance, audit, review and Undo APIs remain unchanged.

Validation: `test_smart_cleanup_api.py` adds 28 temporary-file and 28 isolated SQL
cases against the actual FastAPI application. Total 276 local plus 174 disposable
SQL/API/enhancement regressions pass. Includes strict unknown/coercion rejection,
OpenAPI route/schema inventory, namespace/document isolation, readonly preflight/GET,
source/edit conflicts, no-op/partial/failure, concurrent POST, restart/lost response,
token validation after restart, layout-only repeat POST and current review counts
after Undo. Three hash-verified Common/OCR backups pass the full transport/service/
storage path with deterministic provider responses; originals remain unchanged.
No live LLM, production-data mutation, deployment or frontend completion is claimed.

## Optional Cleanup Transport (2026-10-23)

Supporting app CLEAN-06: the existing preflight/reparse/result routes forward the
strict allow_ocr_cleanup flag (default false). Opted-in execution reconciles an
atomic commit receipt before generation and invokes coordinator-owned automatic
layout after commit. Result polling never invokes layout or model work and returns
sanitized 503 enhancement_result_unavailable on storage-read failure. Existing
non-opted-in requests retain legacy behavior; the UI opts in under CLEAN-07.
Responses preserve structural fields and forward typed cleanup, phase, retry_stage,
layout_error and authoritative review state. success=true with phase=layout means
committed but not reading-ready; repeat POST resumes layout only. No orchestration,
prompt construction or persistence policy moves into route handlers. Tests and
completion count belong to app CLEAN-06, not another checkbox here.

## Reading Content Routes (2026-10-21)

GET /documents/{doc_name}/reading-content returns revision/source token, review
regions/disposition and undo availability. Blocks are omitted by default; block_id
selects one, include_blocks=true opts into a bounded inventory page. POST accepts only edit,
delete, undo or discard_region. No add endpoint exists. The service, not the route,
owns atomic mutation/invalidation; 404 missing document/region, 409 conflict, 422
invalid request, 503 bounded infrastructure error. PNG original-region preview at
/documents/{doc_name}/source-review/{region_id}/image is no-store, server-bbox-only
and source-hash checked. Existing local namespace routing applies; no new auth layer.
Library exposes review_required; note responses expose source_stale. Neither reads
nor preview invoke OCR/profile/LLM. API tests run against isolated file/SQL storage.

SRMAP-04 (2026-10-25): typed ReadingContentResponse filters the existing GET/POST
responses. region_id scopes related surviving blocks; block_offset pages either
that set or the general include_blocks inventory in fixed pages of 20. Region
coverage/body status, reason, deleted count, manual-change time and structure
version support read-only UI navigation. Eligibility/counts/guards remain domain
policy, not route filtering. discard_region acknowledges review; it does not delete
linked body text. No public mapping-write endpoint, hidden GET backfill or expanded
task-layout payload. Five focused API tests cover shape/internal-field omission,
manual deletion/Ignore, unknown IDs, all-level guards and a 25-block paging fixture.

CLEAN-08 supporting projection (2026-10-23): GET reading-content optionally accepts
include_cleanup_audit=true and cleanup_offset (0..1000), returning a service-owned
ten-batch history page. Default reads omit history. Snapshot responses add undo_action
for the existing single Undo slot; no new mutation action or arbitrary batch undo.
The route only validates/forwards query parameters. Test evidence and completion
are owned by the UI CLEAN-08 checklist, not another backend task count.

## Summary And Note Routes (2026-10-21)

POST /documents/reading-interactions/summary/{read,generate,refresh} and
POST /documents/reading-interactions/note/{read,save,delete} are implemented.
Reads are pure. Summary has the shared envelope and strict payload; generation
failure returns 502 while stored output remains intact. Source hash/version and
timestamps are exposed when present. Note mutations require revision/source token;
conflicts return 409, malformed requests 422, missing documents 404.
No prompts or persistence logic belongs to the handlers. Routes/coordinator and
actual two-book generation/read/save/reuse acceptance pass.

Rename must use the active repository lifecycle and forward recovery described
in the MAIN audit correction above. The former file-first/rollback implementation
is superseded; production acceptance does not rename unrelated user books.

## FULL-03 Capacity Transport (2026-10-20)

Wire the coordinator capacity reader into preflight. Capacity recheck failures
return 413/503 with existing string detail plus schema-filtered capacity; confirmed
configuration changes immediately before dispatch map to 409. Normal diagnostic
preflight remains 200. Existing generation/commit errors retain their envelopes.
No source work or budget calculation lives in routes. See app FULL-03 for verified
consent behavior and isolated API/PostgreSQL evidence; frontend work remains pending.

## Enhancement Rejection Mapping (2026-10-20)

Supporting ENH-PLAN-05, counted in document_structure: known prefixed enhancement
rejection results retain ReparseDocumentStructureResponse success=false/error shape.
Invalid JSON/schema/reference/application plan => 422; prompt budget exceeded => 413;
FULL-02 also maps local_resource_limit to 413 while retaining the existing response
shape. This is supporting error mapping only, not FULL-03 capacity preflight delivery.
provider failure => 502; provider/budget unavailable or invalid output allowance =>
503; unexpected validation/builder failure => 500. Existing EnhancementConflict
status/reason paths remain unchanged. Unknown exceptions in enhanced execution
return only enhancement_execution_failed; Common/manual error behavior is unchanged.
Tests call the route with mocked coordinator results to verify status/envelope and
exception redaction, not live HTTP/DB execution. No implicit retry or mutation added.

## Enhancement Consent Transport (2026-10-19)

ENH-APP-01 owns this supporting adapter work. Read-only
`POST /documents/reparse-structure/preflight` and explicit consent fields on enhanced
reparse are implemented. The coordinator's PostgreSQL reader is wired; preflight
returns validated readiness, impact and a token only when evidence is sufficient.
Unsupported storage returns ready=false with an explicit reason and no token.
PREP-03 wires execution_available to storage/profile capability checks. Coordinator
rejects missing/stale consent with 409 and missing guards with 503 before generation.
Supported execution returns committed structure_version; nullable path does not imply
failure for PostgreSQL. Browser/API/storage acceptance passed in a disposable served
fixture; the user's running API was not redeployed.
Main only validates/forwards contracts
and maps readiness/conflict results; it must not extract text, start OCR, construct
plans or delete interactions. Missing/stale consent must not reach paid generation.
See app and api_schemas dated designs. Existing legacy intent compatibility does not
authorize unconfirmed destructive execution once this new contract is activated.

## Enhancement Semantics Correction (2026-10-19)

Reparse retains its current endpoint and legacy enhancement_intent inputs, but the
UI has one LLM enhance operation optimizing Common output. Both enhanced wire
values use that same planner policy; generated titles need no second user choice.
Transport/mode validation and explicit-write boundaries are unchanged. Current
policy supersedes the two-purpose interpretation in historical NATIVE-04 notes;
see document_structure's unified enhancement correction and local validation rules.

## READER-01 Public Layout (2026-10-19)

The existing task-layout mapper forwards bounded TOC/intent/implicit provenance
and section title_origin into the additive schemas. Ordinary reads remain read-only;
prepare-task-layout reuses the same response projection after explicit preparation.
No endpoint or parser authority is added. Four `test_reader_provenance.py` cases
cover real API serialization and isolated unchanged-file evidence; readiness
regressions pass eleven cases. UI READER-01 owns this supporting delivery/count.

## NATIVE-05 Runtime Status (2026-10-19)

The existing enhancement-intent forwarding now reaches active v2 application.
Prepare and Reparse succeed in isolated real-route tests with fake providers and
an in-memory store; invalid candidates fail without rewriting the stored hierarchy.
The NATIVE-04 staged 400 guard is removed. No route/schema expansion or read-path
mutation is introduced by this activation; live service deployment is not claimed.

## NATIVE-04 Intent Forwarding (2026-10-19)

Three explicit preparation/reparse routes forward enhancement_intent without
selecting OCR or silently changing parser mode. Incompatible requests fail schema
validation; valid generated intent currently receives 400 from the staged pipeline
guard, with no paid plan or write. Restore defaults remain compatible. API tests
verify independent toc_hint and intent propagation and the explicit rejection.
Full v2 runtime activation belongs to NATIVE-05, not this transport change.

## NATIVE-03 Explicit TOC Intent (2026-10-19)

Prepare and prepare-task-layout forward `toc_hint` to preparation; reparse forwards
it through the coordinator. The layout-only path rejects non-auto hints with 400,
since it cannot apply source-parser settings. Defaults preserve existing callers'
request shape while explicit preparation now checks Common policy identity.
GET/task-layout reads do not rebuild. Contract tests cover defaults, all three
hints, PDF-mode independence, forwarding and layout-only rejection. LLM prompt
consumption belongs to NATIVE-04, not route behavior.

## 1. Module Purpose

### Task-Layout Readiness Separation (2026-10-16)

App LAYOUT-02 owns this implementation. Ordinary `/documents/task-layout` reads
persisted units only; missing/stale/invalid layouts and refresh requests return
409 with actionable string `detail`. `/documents/prepare-task-layout` explicitly
prepares structure, ensures persisted units and validates repository readback before
returning the lightweight projection. Management `ready` remains structured-ready.
Additive `layout_only=true` skips base preparation and only ensures units on existing
structure; force_rebuild/page-evidence combinations return 400, missing structure
409, PDF effective mode null/provenance unknown. UI uses this after explicit repair
or TOC commit, while post-upload Prepare uses the full flow. Explicit page evidence
on ordinary reads now uses source-validated persisted page spans (LAYOUT-03), with
character-anchor fallback when unavailable; no read-time extraction/language LLM.
Evidence: readiness, page-evidence and PDF-mode route tests.

### PDF Extraction Mode API Contract (2026-10-15)

Implemented contract (PDF-MODE-01): `pdf_extraction_mode: fast | ocr | auto`, omitted => fast,
on explicit `/documents/prepare` and `/documents/prepare-task-layout` requests.
This is separate from `mode=base/free_qa` and `structured_parser_mode=common/...`.
Both routes forward the enum through the existing coordinator's preparation pipeline;
preparation owns execution/reuse. Unknown/null values fail validation before work.
TXT omitted/fast retains normal preparation; explicit ocr/auto returns 422.
Successful prepare responses add `pdf_extraction` with `requested_mode`, nullable
`effective_mode`, and `provenance` (unknown/not_applicable/applied/reused).
Only applied/reused permits an effective mode, which must match requested mode.
Prepare-task-layout uses a dedicated response subclass; ordinary layout reads are unchanged.
Typed failures contain `doc_name`, `reason`, `detail`, and `pdf_extraction`.
HTTP mappings: mode_unavailable=501; mode_not_applicable/no_text/quality_failed/
budget_exceeded=422; engine_unavailable=503; extraction_failed=502. Standard request
validation remains a separate 422 detail-array shape. Engine failure mappings are
contract-tested with injected errors, not evidence of implemented mode executors.
No new cancellation/job endpoint is implied. Raw upload stores only the source;
UI subsequently starts a visible explicit preparation using the returned unique
name. Management/Open reads cannot change mode or trigger preparation. Existing
artifacts lacking mode provenance remain readable and unknown, never backfilled
as fast by a read. Mode-changing rebuild is an explicit preparation operation.

PDF-MODE-05 removes the temporary 501 gate: both routes now dispatch fast/ocr/auto
through source-snapshot and identity-aware preparation. Auto retains existing
selective-policy/configuration limits. Engine availability and quality/budget
errors remain explicit; this is not a real-document accuracy acceptance claim.
TXT success reports not_applicable with no effective mode. Internal callers that
omit the pipeline argument retain legacy execution and unknown provenance; they
are not advertised as fast. No live deployment was performed. UI LIB-06 still owns
the selector; ordinary layout reads are unchanged. Evidence:
`test_pdf_extraction_mode_contract.py` and `test_pdf_mode_preparation.py`.

`main.py` 是 FastAPI 入口，負責 route 註冊、request 映射到 coordinator，以及 coordinator 結果映射回 API response schema。 **[Code-Confirmed]**

## 2. Position in Overall Architecture

- API Layer

## 3. Key Files

| File | Responsibility | Notes |
|---|---|---|
| `main.py` | FastAPI app 建立、routes、HTTP error mapping | 綁定 `QACoordinator` / `SectionTaskCoordinator` **[Code-Confirmed]** |
| `main_upload.py` | Bounded multipart transport and temporary stream cleanup | Same main module owner; no parser/preparation work |

## 4. Main Responsibilities

1. 建立 app 與健康檢查端點。 **[Code-Confirmed]**
2. `/documents/prepare`、`/documents/ask` 等 route dispatch。 **[Code-Confirmed]**
3. section/chapter summary/quiz route 映射。 **[Code-Confirmed]**
4. task-layout route 將 internal layout DTO 映射為 public chapters-first response。 **[Code-Confirmed]**
5. 統一 exception -> HTTP status translation（部分路徑）。 **[Code-Confirmed]**
6. 暴露 lightweight document list/search route，供 UI 取得可選 `doc_name` 候選；不返回 hierarchy/content heavy payload。 **[Code-Confirmed]**

## 5. Non-Responsibilities

1. 不應承擔 parser/task business logic。 **[From HLD]**
2. 不應直接操作 structured persistence。 **[From HLD]**
3. 不應在 route 內實作深層 cache/recommendation 決策。 **[From HLD]**

## 6. Important Data Structures / Contracts

- FastAPI route contracts via `api_schemas.py`
- `/documents/task-layout` response 的 chapters-first + diagnostics 映射

## 7. Route-to-Coordinator Mapping

| Endpoint | Coordinator / Service Entry | Path Type |
|---|---|---|
| `GET /health` | direct route handler | stateless read |
| `GET /documents` | `DocumentArtifactRepository.list_documents` | lightweight read/search |
| `GET /documents/management` | structured list + raw source metadata merge | lightweight management status read |
| `POST /documents/upload` | route-local raw source registration | explicit raw-source write |
| `POST /documents/lifecycle/delete` | active structured repository plus raw/derived file cleanup | explicit delete mutation |
| `POST /documents/lifecycle/rename` | active repository lifecycle plus recoverable raw/derived moves | explicit rename mutation |
| `POST /documents/prepare` | prepare pipeline via coordinator path | write-capable orchestration |
| `POST /documents/ask` | `QACoordinator` | runtime QA |
| `POST /documents/task-layout` | `SectionTaskCoordinator.get_document_task_layout` | projection/read-centric |
| `POST /documents/prepare-task-layout` | prepare pipeline + task-layout projection | prepare-then-read orchestration |
| `POST /documents/section-summary` | `SectionTaskCoordinator.summarize_section` | write path |
| `POST /documents/section-quiz` | `SectionTaskCoordinator.generate_section_quiz` | write path |
| `POST /documents/summarize-chapter` | chapter summary path | write path |
| `POST /documents/chapter-quiz` | chapter quiz path | write path |
| `POST /documents/reparse-structure` | explicit reparse path | explicit mutation |
| `POST /documents/reading-interactions/insight/read` | `SectionTaskCoordinator.read_analysis_artifact` | read persisted current artifact |
| `POST /documents/reading-interactions/insight/generate` | `SectionTaskCoordinator.generate_analysis_artifact` | explicit interaction write path |
| `POST /documents/reading-interactions/insight/refresh` | `SectionTaskCoordinator.refresh_analysis_artifact` | explicit replacement write path |
| `POST /documents/reading-interactions/quiz/read` | `SectionTaskCoordinator.read_quiz_artifact` | read persisted current quiz artifact |
| `POST /documents/reading-interactions/quiz/generate` | `SectionTaskCoordinator.generate_quiz_artifact` | explicit target-agnostic quiz write path |
| `POST /documents/reading-interactions/quiz/refresh` | `SectionTaskCoordinator.refresh_quiz_artifact` | explicit quiz replacement write path |
| `POST /documents/reading-interactions/critical-thinking/read` | `SectionTaskCoordinator.read_critical_thinking_session` | read persisted session state |
| `POST /documents/reading-interactions/critical-thinking/generate-question` | `SectionTaskCoordinator.generate_critical_thinking_question` | explicit question/session write path |
| `POST /documents/reading-interactions/critical-thinking/submit-answer` | `SectionTaskCoordinator.submit_critical_thinking_answer` | explicit answer/evaluation write path |
| `POST /documents/reading-interactions/critical-thinking/retry-evaluation` | `SectionTaskCoordinator.retry_critical_thinking_evaluation` | explicit evaluation retry write path |

## 8. Projection-Only and Mutation Boundary

1. `/documents/task-layout`：projection/read path，不應 hidden mutation。 **[Code-Confirmed] + [From HLD]**
2. diagnostics 是 runtime projection，不應在 route 層回寫 profile。 **[Code-Confirmed] + [From HLD]**
3. summary/quiz/reparse 端點屬明確 mutation path。 **[Code-Confirmed]**
4. `GET /documents`：lightweight discovery/read path，只返回 document metadata candidates；不讀取或返回 chapter/section/task-unit content。 **[Code-Confirmed]**

## 8.1 Document List API Contract

`GET /documents` supports the Reader UI document combo box without changing task-layout. The UI opens the combo box by calling the list form without `q`:

```http
GET /documents?limit=200
```

Query parameters:

- `q`: optional case-insensitive substring query against `doc_name` and title; not required for the Reader UI combo-box open behavior.
- `limit`: optional bounded result count.

Response shape:

- `items[]`: ordered document candidates.
- each item includes `doc_name`, optional `title`, and `source`.
- `query`: normalized query string used for filtering.
- `total`: number of items returned after filtering and limit.

Boundary:

- read-only
- no hidden prepare/reparse
- no hierarchy mutation
- no profile diagnostics write-back
- no task-layout heavy payload
- no `content_blocks`
- backend storage implementation remains behind repository/container selection

## 9. Manual Reparse Policy

1. 目前不自動觸發 parser mode 切換。 **[From Proposal] + [From HLD]**
2. 建議由 recommendation 提示使用者手動 reparse。 **[From Proposal]**
3. force refresh 仍是必要機制，用於清除 cache 相關問題。 **[From Proposal]**

## 10. Main Flows Involving This Module

1. prepare endpoint flow
2. ask endpoint flow
3. section/chapter summary & quiz endpoint flow
4. task-layout endpoint flow
5. reparse endpoint flow

（此模組僅負責 mapping/dispatch，不負責內部演算法） **[Code-Confirmed]**

## 11. Persistence / Side Effects

- read persistence：否（由 coordinator/pipeline/repository 處理）
- write persistence：否（由 coordinator/repository 處理）
- mutate structured document：否（間接觸發，不在本檔落盤）
- generate runtime projection：否（僅映射現有 DTO）
- call LLM：否（透過 coordinator/service）
- diagnostics only：否（只是傳遞 diagnostics payload）

## 12. Known Legacy / Compatibility Behavior

No known legacy compatibility responsibility（route 層不直接管理 sections/structure_nodes 兼容）。 **[Code-Confirmed]**

## 13. Current Risks

1. risk：route 映射邏輯與 coordinator DTO 漂移
- why：可能出現欄位缺失或語義不一致
- guardrail：integration tests + schema contract checks

2. risk：HTTP status mapping 不一致
- why：客戶端難以穩定處理失敗分支
- guardrail：集中化 failure reason mapping 規則

3. risk：public response 不慎暴露 heavy payload
- why：性能與隱私風險
- guardrail：持續 no-heavy-payload regression tests

4. risk：prepare-then-read route 被 UI 當成普通 read route 使用
- why：`/documents/prepare-task-layout` may first execute document preparation before returning task-layout. For already prepared documents, repeated UI selection can therefore enter OCR/language/profile stages and indirectly call LLM even when the client only expects to read an existing layout. **[Code-Observed] + [Inferred]**
- guardrail：document selection/read flows should prefer `/documents/task-layout` when an active structured document/layout exists. `/documents/prepare-task-layout` should be reserved for explicit prepare, first-time load, repair, or fallback flows with clear observability. **[Future Direction]**

## 14. Open Questions for Maintainer

1. 是否要把 endpoint failure reason code 系統化（尤其 cache invalidation 可觀測性）？
2. `profile_diagnostics` 在 API 層是否要有專屬版本號或 contract policy？
3. 是否需要 route-level observability doc（request id / correlation id）？

## 15. Suggested Next Documentation Improvements

1. 增加 endpoint flow mapping 圖（route -> coordinator -> response）。
2. 補 API error handling policy。
3. 補 task-layout response contract appendix（含 diagnostics）。

## 16. Future Direction Note: Manual Structure Override Route Boundary

> 本節記錄 source-agnostic manual structure override 的 route-layer boundary；不代表目前 implementation。 **[Maintainer-Provided] + [Future Direction]**

1. manual structure override routes should support any document type, not only OCR/PDF. **[Maintainer-Provided]**
2. route design should separate validation/preview from commit reparse. **[Future Direction]**
3. validation/preview route should be read/analysis-oriented: it may load raw text or page evidence through the coordinator, but must not persist hierarchy, task-layout metadata, profile diagnostics, or artifacts. **[Future Direction]**
4. commit route should be an explicit mutation path, either by extending `/documents/reparse-structure` with `parser_mode=manual_structure` or by adding a clearly named manual-structure reparse endpoint. **[Future Direction]**
5. `/documents/task-layout` must not accept manual structure edits and must not trigger hidden reparse; it continues to project the current active structured hierarchy. **[From HLD] + [Future Direction]**
6. route-level validation should reject unknown manual parser modes, malformed manual plans, unsupported anchors, and requests that try to combine preview-only and commit-only semantics. **[Future Direction]**
7. HTTP mapping should distinguish 400 malformed request, 404 missing document/source, 409 stale source evidence or conflicting active structure version, and 422 unprojectable manual structure plan. **[Future Direction]**
8. route response should not expose raw text or heavy content payload; preview may expose normalized hierarchy labels/ranges and validation errors only. **[Future Direction]**
9. This note does not add endpoints, source code, schema fields, or runtime behavior in this pass. **[Doc-Confirmed]**

## 16.1 Document Management, Upload, And Lifecycle Routes

> 本節記錄 file-management / upload 的 route-layer boundary. The explicit raw-source
> upload route, lightweight management status route, explicit delete lifecycle route, and
> explicit rename lifecycle route are implemented. **[Code-Confirmed]**

1. `GET /documents` remains the current lightweight discovery route for compact reader
   document selection. **[Code-Confirmed]**
2. `GET /documents/management` is the richer lightweight management/status read route.
   It merges structured document candidates with raw source metadata and returns source
   status plus preparation status without raw text, hierarchy, content blocks, profile
   payloads, retrieval records, or artifacts. **[Code-Confirmed]**
3. Management rows mark structured artifacts as `preparation_status=ready`, raw-only
   candidates as `preparation_status=not_prepared`, and same-name raw+structured
   candidates as one merged row preserving raw source metadata while keeping structured
   readiness. **[Code-Confirmed]**
4. `POST /documents/upload` is an explicit multipart raw-source write route. It stores a
   supported `.txt` or `.pdf` raw source candidate under the raw document directory and
   returns `DocumentUploadResponse` with lightweight source metadata. **[Code-Confirmed]**
5. The upload route accepts optional `title` and `conflict_policy` fields. Conflict
   policy supports `reject`, `replace`, and `create_distinct`; default duplicate handling
   is reject with a typed `duplicate_conflict` response. **[Code-Confirmed]**
   `create_distinct` preserves the existing raw source and resolves the upload to a
   backend-owned unique filename/doc_name, for example `Book (1).txt` and `Book (1)`.
   **[Code-Confirmed]**
6. Upload route failures return the typed upload response shape with stable failure
   reasons such as unsupported file type, unsafe filename, duplicate conflict, missing
   source, validation failure, file too large, or storage failure. **[Code-Confirmed]**
7. Upload routes must not silently call `/documents/prepare`, `/documents/task-layout`,
   OCR, profile generation, reparse, retrieval build, or reading-interaction generation.
   The current route only writes raw source bytes and lets `GET /documents` discover the
   raw candidate. **[Code-Confirmed] + [From HLD]**
8. Explicit prepare/open flows remain separate: upload success does not equate upload
   with prepared layout readiness and returns `preparation_status=not_prepared`.
   **[Code-Confirmed]**
9. Document management lifecycle routes such as archive/delete/rename must be explicit
   mutation routes with stable HTTP status mapping and confirmation-oriented frontend
   affordances. They must use explicit lifecycle request/response schemas rather than
   extending list/read/open/upload routes with hidden destructive behavior.
   **[Code-Confirmed] + [Future Direction]**
10. Current upload storage is a minimal route-level raw-file registration slice over the
    existing file-backed raw directory. A future storage service should own validation,
    storage, conflict handling, user scope, and cleanup policy when document management
    evolves beyond this raw-source slice. **[Code-Confirmed] + [Future Direction]**
11. Route responses must preserve user-scope and raw-file ownership boundaries; no list or
    upload response should imply cross-user document sharing. **[From Proposal] + [Future Direction]**
12. Lifecycle route handlers validate requests and map lightweight responses.
    Structured deletion delegates to the active repository; raw source and derived
    directory cleanup currently remain route-local helpers. Moving those file helpers
    into a dedicated storage/service layer remains future work.
    **[Code-Confirmed] + [Future Direction]**
13. `POST /documents/lifecycle/delete` is an explicit destructive lifecycle mutation
    route. It requires `action=delete` and `confirm=true`, removes matching raw source
    and derived FAISS/profile files, then calls the active repository's
    `delete_document(doc_name)` for structured JSON or PostgreSQL data. It returns a
    lightweight `DocumentLifecycleActionResponse` with effect flags only.
    It does not call prepare, reparse, task-layout, OCR/profile generation,
    retrieval build, or reading-interaction generation. **[Code-Confirmed]**
14. Maintainer-scoped lifecycle MVP is limited to `delete` and `rename`. `archive` and
    `restore` remain reserved lifecycle vocabulary only and should not be implemented or
    exposed in the file-management UI until explicitly reprioritized. **[Maintainer-Provided] + [Future Direction]**
15. Delete routing is now explicit and confirmation-gated at the API boundary. The
    frontend must still ask the user for confirmation before issuing the delete request;
    backend `confirm=true` is a route-level guard, not a replacement for user-facing UI
    confirmation. **[Code-Confirmed] + [Maintainer-Provided]**
16. Future rename routing must be an explicit mutation that changes backend-owned
    document identity or display identity according to storage policy, rejects conflicts
    deterministically, and must not be simulated through upload replace/create-distinct
    flows. **[Maintainer-Provided] + [Future Direction]**
17. `POST /documents/lifecycle/rename` requires `action=rename`, `new_doc_name`, `command_id` and `expected_source_token`.
    It delegates identity changes to the active repository lifecycle and coordinates
    optional raw/FAISS moves through the durable journal described above. It never
    edits inactive structured files. Responses include effect flags and operation ID;
    interrupted work reports recovery_required rather than a complete rejection.
    It does not call prepare, reparse, task-layout, OCR/profile generation, retrieval
    build, reading-interaction generation, or upload conflict-policy behavior.
    **[Code-Confirmed]**

### Delete Consistency And Recovery (2026-10-14)

- Root cause: deleting files alone left an active PostgreSQL document visible through
  both `GET /documents` and `GET /documents/management`. Raw-file absence does not prove
  document deletion. **[Code-Confirmed]**
- Structured cleanup follows the selected repository, without falling back to inactive
  structured JSON storage. `structured_artifacts_affected` includes DB document deletion
  and its owned rows; `derived_resources_affected` reports file-directory cleanup.
  **[Code-Confirmed]**
- File cleanup precedes repository deletion so a file failure retains the structured
  discovery record. Filesystem and PostgreSQL writes do not share an atomic transaction;
  a storage failure may leave files already removed, but must never return accepted.
  Retry removes remaining resources, including a database-only document. A fully absent
  target returns `404 / missing_document`. **[Code-Confirmed]**
- Live verification: the reported `《歸來》白事／喪葬／鄉村儀式素材整理稿` residual
  document (former DB id 18) was deleted through the corrected route. Both catalogs
  exclude it, the FAISS directory is absent, and other catalog names are unchanged.
  Evidence: `scripts/test_document_delete_route.py`, `scripts/test_postgres_document_delete.py`,
  local Docker API/SQL verification on 2026-10-14. **[Test-Confirmed]**

### Upload And Preparation Timing Logs (2026-10-14)

Each HTTP request receives a server-generated `request_id`, propagated to synchronous
worker logs and returned as `X-Request-ID`. Upload and prepare remain separate requests;
correlate them by the final backend-owned `doc_name` and timestamp, then filter each
request id for its stages. Health success probes remain suppressed. **[Code-Confirmed]**

`stage_started`, `stage_finished`, and `stage_failed` include a unique `stage_id`;
finish/failure includes monotonic `duration_ms`. Stages cover `upload_receive`,
`upload_multipart_parse`, `upload_write`, `upload_hash`, the preparation pipeline,
PDF/OCR substeps, and `task_layout_projection`. `upload_stored` records the actual
filename/doc_name and size, explicitly marking `preparation_started=false`.
Upload rejections log stable reason codes. **[Code-Confirmed]**

Default output is stderr/container logs plus rotating `data/logs/deep-reader.log`
at INFO level. From repository root, follow
`tail -f Deep_Reflective_Reader/data/logs/deep-reader.log` or
`docker compose logs -f api`. Filter by `request_id=<X-Request-ID>` for one request.
**[Code-Confirmed]**

Timing is server-observed: `upload_receive` measures application body reading, not
browser/proxy time before the request reaches the API. Nested stage durations are
inclusive and must not be summed. `stage_finished` means the call returned, not that
all assets succeeded; check `prepare_result` readiness/error codes and HTTP status.
A start without a finish identifies in-progress/interrupted work, not a diagnosed
performance cause. Added logs exclude document bodies, prompts, credentials, and
exception text; this change does not investigate latency or alter processing policy.
**[Code-Confirmed]**

## 17. Route Mapping For TOC Anchor Evidence

> 本節支援 UI TOC editor 的 page-first anchor UX。
> 目前 `/documents/task-layout` 已可 pass through coordinator DTO anchor evidence；manual page-backed validation/commit routing 仍屬後續 checkpoint。 **[Code-Confirmed] + [Future Direction]**

1. `/documents/task-layout` maps optional chapter/section anchor evidence from coordinator DTOs into public schema for UI prefill, while keeping the endpoint projection-only and lightweight. **[Code-Confirmed]**
2. Route mapping does not compute page boundaries or char offsets itself; it pass-through maps validated DTO evidence from `section_tasks/` / `app/`. **[Code-Confirmed] + [From HLD]**
3. `POST /documents/manual-structure/validate` should map `page_range` validation failures separately from malformed payload once backend page evidence is available. **[Future Direction]**
4. `POST /documents/reparse-structure` with `parser_mode=manual_structure` should continue to be the explicit mutation path; page-backed commit must fail before persistence when page evidence is missing, stale, ambiguous, or unprojectable. **[Future Direction]**
5. No route may accept manual TOC edits through `/documents/task-layout`, and no route may trigger hidden reparse from task-layout read. **[From HLD] + [Maintainer-Provided]**
6. Anchor evidence route mapping does not expose raw text, page text, OCR geometry, task-unit content, or content blocks. **[Code-Confirmed]**

## 18. Future Direction Note: Task-Layout Read Versus Prepare Boundary

> 本節記錄 task-layout route governance；不代表目前 implementation 已改變。 **[Code-Observed] + [Future Direction]**

1. `/documents/task-layout` is the read-centric projection route for the current active structured hierarchy. It must not accept manual TOC edits and must not trigger hidden reparse. **[Code-Confirmed] + [From HLD]**
2. `/documents/prepare-task-layout` is a prepare-then-read convenience route. It may be appropriate for first-time preparation or explicit repair/fallback, but it is not equivalent to a pure task-layout read. **[Code-Observed] + [Inferred]**
3. UI document selection for an already known backend document should prefer the pure task-layout route and only use prepare-then-read when the read path reports missing/unavailable layout or when the user explicitly starts a prepare/repair flow. **[Future Direction]**
4. Route-level observability should expose whether a prepare-then-read request actually reused existing structured artifacts or entered raw/OCR/language/profile work. **[Future Direction]**
5. This boundary preserves the existing architecture rule that API routes dispatch to coordinator/service behavior and do not implement parser/cache authority directly. **[From HLD]**

## 19. Batch Task-Unit Content Route Boundary

> 本節記錄 route-layer batch content boundary。Batch route 已落地，single content route 仍保留。 **[Code-Confirmed]**

1. `POST /documents/{doc_name}/task-units/content` loads all requested task units for one selected section with one HTTP request. **[Code-Confirmed]**
2. The route maps public request schema fields `task_unit_ids`, `segmented`, and `include_raw_content` to coordinator batch read plus response serialization. **[Code-Confirmed]**
3. The response mapping preserves the existing per-task-unit content response shape and returns items in request order. **[Code-Confirmed]**
4. The existing `GET /documents/{doc_name}/task-units/{task_unit_id}/content` endpoint remains compatibility/fallback behavior. **[Code-Confirmed] + [Future Direction]**
5. The route remains a read-only on-demand content path and does not expand `/documents/task-layout`, trigger prepare/reparse, mutate profile diagnostics, write artifacts, or compute parser semantics in route code. **[Code-Confirmed] + [From HLD]**

## 20. Reading Interaction Route Exposure Audit

> 本節記錄 analysis / quiz / critical-thinking route planning 與目前 REST exposure audit。Analysis/insight, target-agnostic quiz, and critical-thinking session route families are now exposed from `main.py`. **[Code-Confirmed]**

### 20.1 Current Route Exposure

1. `main.py` currently exposes the legacy task routes `POST /documents/section-quiz` and `POST /documents/chapter-quiz`; these routes generate the older section/chapter quiz payloads through `SectionTaskCoordinator.generate_section_quiz(...)` and `generate_chapter_quiz(...)`. **[Code-Confirmed]**
2. `main.py` exposes generic analysis/insight routes for reading persisted analysis artifacts, explicitly generating analysis artifacts, and explicitly refreshing/replacing the current analysis artifact. These routes map shared reading target request schemas to app orchestration and return `AnalysisInteractionResponse`. **[Code-Confirmed]**
3. `main.py` exposes generic target-agnostic quiz routes for reading persisted quiz artifacts, explicitly generating quiz artifacts, and explicitly refreshing/replacing the current quiz artifact. These routes map shared reading target request schemas to app orchestration and return `QuizInteractionResponse`; they do not use the legacy `/section-quiz` or `/chapter-quiz` endpoints. **[Code-Confirmed]**
4. `main.py` exposes generic critical-thinking session routes for reading existing session state, generating one question session, submitting an answer with evaluation, and retrying a failed evaluation. These routes map shared reading target request schemas plus session ids to app orchestration and return `CriticalThinkingSessionResponse`. **[Code-Confirmed]**
5. `main.py` imports and maps the analysis, quiz, and critical-thinking public response schemas, but it does not directly import or orchestrate `AnalysisInteractionOrchestrator`, `QuizInteractionOrchestrator`, or `CriticalThinkingSessionService`; service/orchestrator access remains behind `SectionTaskCoordinator` and DI assembly. **[Code-Confirmed]**
6. Existing task-layout and task-unit content routes must not be treated as substitutes for reading-interaction artifact routes. `/documents/task-layout` remains lightweight projection, and task-unit content routes remain on-demand content reads. **[From HLD] + [Code-Confirmed]**
7. Reading-interaction routes preserve `content_block_id` from schema-validated `content_block` target requests when dispatching to `SectionTaskCoordinator` and when mapping shared response envelopes. Route regressions cover insight read/generate/refresh, quiz read/generate/refresh, and critical-thinking read/generate-question/submit-answer/retry-evaluation. Route mapping itself still does not resolve block source text, perform hierarchy search, construct prompts, choose context, or own artifact persistence. **[Code-Confirmed]**
8. For UI per-block menus, route mapping expects the frontend to submit `target_type=content_block`, parent `task_unit_id`, optional parent `chapter_id` / `section_id`, and `content_block_id` copied from `content_blocks[].block_id` in the task-unit content response. The same target object is valid across insight, quiz, and critical-thinking generic route families. Route code must still avoid legacy quiz dispatch, UI state fields, hidden task-layout mutation, and route-local source slicing. **[Code-Confirmed]**

### 20.2 Future Route Boundary

1. Route families should be organized around explicit read versus write semantics: read persisted artifact/session state, generate or refresh artifact, generate critical-thinking session/question, submit answer, and retry evaluation. **[Maintainer-Provided] + [Future Direction]**
2. Read routes must never call LLM, generate artifacts, refresh artifacts, mutate task-layout, or prepare/reparse documents. Missing artifacts/sessions return a stable `not_generated` response. The exposed insight, quiz, and critical-thinking read routes follow this policy and are covered by route regressions. **[Code-Confirmed] + [From HLD]**
3. Generate/refresh routes are explicit mutation paths and should be the insertion point for future cost, quota, and permission checks. Insight and quiz generate/refresh currently preserve this route split. **[Code-Confirmed] + [Future Direction]**
4. Route mapping passes a validated reading target to app orchestration and avoids route-level hierarchy search, prompt assembly, context selection, parser decisions, or artifact persistence internals. **[Code-Confirmed] + [From HLD]**
5. Critical-thinking route mapping keeps three first-version write operations clear: generate question session, submit answer for evaluation, and retry failed evaluation. **[Code-Confirmed]**
6. Route responses expose structured statuses including missing/not-generated, insufficient-content, generation failed, validation failed, evaluation failed, and completed where appropriate. **[Code-Confirmed] + [Future Direction]**
7. No interaction route should expand `/documents/task-layout` or use task-layout as artifact truth; task-layout remains a lightweight hierarchy projection. **[From HLD] + [Future Direction]**

### 20.2.1 Reading Interaction HTTP Status Policy

The route-owned status policy is currently applied to analysis/insight, quiz, and critical-thinking route families. **[Code-Confirmed]**

| Condition / Envelope Status | HTTP Status | Route Meaning |
|---|---:|---|
| malformed request schema | `422` | FastAPI/Pydantic rejected the request before app orchestration. |
| missing document or hierarchy target | `404` | The request is well-formed, but the document or requested target id is absent. |
| `not_generated` | `200` | Read succeeded and no current artifact/session exists. |
| `completed` | `200` | Operation succeeded with completed artifact/session payload. |
| `insufficient_content` | `200` | Operation reached a terminal recoverable state without payload generation. |
| `question_generated` | `200` | Planned critical-thinking generation succeeded with a saved/generated question state. |
| `answer_submitted` | `200` | Planned critical-thinking answer submission state is accepted. |
| `evaluation_failed` | `200` | Planned critical-thinking evaluation failed as a retryable interaction state while preserving answer context. |
| `stale_target` | `409` | Target/source context is stale or conflicts with the active hierarchy. |
| `validation_failed` | `422` | Backend accepted the request but produced/received an invalid interaction payload state. |
| `generation_failed` | `502` | Upstream generation/model output failed validation or could not produce the requested artifact. |
| unexpected route exception | `500` | Route-level fallback for unclassified server failures. |

This policy does not move hierarchy search, prompt construction, context selection, or artifact persistence into `main.py`; it only converts app DTO status or route exceptions into stable HTTP status codes. **[Code-Confirmed] + [From HLD]**

### 20.3 Proposed Frontend-Facing Route Family

> 本節記錄 route exposure plan and status。Analysis/insight, quiz, and critical-thinking endpoints are code-confirmed. **[Code-Confirmed]**

1. Read-first insight/analysis routes are exposed:
   - `POST /documents/reading-interactions/insight/read`
   - `POST /documents/reading-interactions/insight/generate`
   - `POST /documents/reading-interactions/insight/refresh`
2. Read-first quiz routes are exposed:
   - `POST /documents/reading-interactions/quiz/read`
   - `POST /documents/reading-interactions/quiz/generate`
   - `POST /documents/reading-interactions/quiz/refresh`
3. Critical-thinking session routes are exposed:
   - `POST /documents/reading-interactions/critical-thinking/read`
   - `POST /documents/reading-interactions/critical-thinking/generate-question`
   - `POST /documents/reading-interactions/critical-thinking/submit-answer`
   - `POST /documents/reading-interactions/critical-thinking/retry-evaluation`
4. All request bodies carry the shared reading target request object from `api_schemas.py`. Critical-thinking submit/retry requests carry the same target object plus `session_id`, preserving hierarchy-aware session lookup through app orchestration instead of route-local global session lookup. Route paths identify interaction kind and operation; target identity stays in the request body so the same route shape works for book/chapter/section/task-unit UI menus. **[Code-Confirmed]**
5. The `read` operation is what the UI should call when opening inline insight or drawer panels. Insight, quiz, and critical-thinking read routes return persisted state or `not_generated`; they do not synthesize content, call LLM, create sessions, or mutate artifacts. **[Code-Confirmed]**
6. `generate`, `refresh`, `generate-question`, `submit-answer`, and `retry-evaluation` are explicit write paths. `refresh` is distinct from read and keeps a clear future insertion point for permission/cost confirmation before replacing a current artifact. **[Code-Confirmed] + [Future Direction]**
7. The legacy `POST /documents/section-quiz` and `POST /documents/chapter-quiz` routes remain compatibility/task endpoints until replaced. They should not be documented to the frontend as the generic quiz drawer API. **[Code-Confirmed] + [Future Direction]**
8. Route handlers should only validate schema, call app orchestration, and map result/status to HTTP response. They must not perform hierarchy search, prompt construction, context selection, parser decisions, or hidden task-layout persistence mutation. **[From HLD] + [Future Direction]**

### 20.3.1 Future Summary And Note Route Families

> 本節規劃新增 `summary` / `note` route family 的 route-layer 邊界；不代表目前
> route 已實作。 **[Future Direction]**

1. Summary routes should follow the existing generic reading-interaction route family:
   read returns current persisted summary or `not_generated`; generate is an explicit
   write path; refresh is an explicit replacement path. **[Future Direction]**
2. Summary route handlers should perform schema mapping and HTTP status mapping only.
   Prompt construction, higher-level summary preparation, generation, validation, and
   persistence must remain in app/section_tasks boundaries. **[Future Direction]**
3. Note routes should be explicit user mutation/read routes, such as save/list/delete
   or create/update/delete/read. They must not call LLM-backed summary generation,
   insight generation, quiz generation, critical-thinking session creation, prepare,
   reparse, retrieval build, or task-layout mutation. **[Future Direction]**
4. Route responses for both actions should preserve the no-heavy-payload rule and must
   not expose raw target text, raw ancestor summaries, frontend drawer/menu state,
   draft editing state, or selected-row state. **[Future Direction]**

### 20.4 Frontend Exposure Completion Plan: Route/Test-Owned Tasks

> 本節把 frontend exposure 12-task plan 中由 `main.py` / route regression 擁有的任務固定為 implementation backlog。These tasks turn app orchestration into a stable frontend API surface without treating legacy quiz routes as the new drawer API. **[Code-Confirmed] + [Future Direction]**

| Task ID | Task | Scope | Completion Evidence |
|---|---|---|---|
| FE-INT-07 | Define route family and HTTP status mapping | Finalize request/response mapping and HTTP status policy for read, generate, refresh, submit-answer, and retry-evaluation operations. | Implemented for insight, quiz, and critical-thinking route families by `main.py` helpers and route regressions in `scripts/test_analysis_interaction_routes.py`, `scripts/test_quiz_interaction_routes.py`, and `scripts/test_critical_thinking_interaction_routes.py`. |
| FE-INT-08 | Add no-auto-generation read regressions | Protect read routes from LLM calls, artifact writes, session creation, prepare, reparse, task-layout mutation, and profile diagnostics write-back. | Implemented across the exposed read route family: insight read uses a read-only poison coordinator, quiz read proves absent artifacts return `not_generated` without write dispatch, and critical-thinking read proves missing sessions do not generate questions or submit/retry evaluation. |
| FE-INT-09 | Add insight vertical slice route tests | Cover insight read/generate/refresh over at least one hierarchy target. | Implemented by `scripts/test_analysis_interaction_routes.py`; tests prove inline insight responses use shared envelope plus insight payload and preserve read/write split. |
| FE-INT-10 | Add quiz vertical slice route tests | Cover quiz read/generate/refresh with strict item validation. | Implemented by `scripts/test_quiz_interaction_routes.py`; tests prove quiz routes use the new generic API, not legacy section/chapter quiz endpoints, map strict quiz items into drawer payloads, and reject invalid item/count/type shapes. |
| FE-INT-11 | Add critical-thinking session route tests | Cover read, generate-question, submit-answer, evaluation failure preservation, retry-evaluation, and completed evaluation. | Implemented by `scripts/test_critical_thinking_interaction_routes.py`; tests prove missing reads do not generate sessions, generated-but-unanswered sessions persist, answer submission is preserved on evaluation failure, retry completes evaluation, and retry does not regenerate the question. |
| FE-INT-12 | Synchronize implementation documentation and checklists after API exposure | After coding completes, update detailed design/checklists with actual route names, schema names, orchestration methods, tests, and any adjusted boundaries. | Implemented by synchronizing `main`, `api_schemas`, `app`, and `scripts` module memory with the code-confirmed insight, quiz, and critical-thinking route families; `progress.md` remains untouched because no progress-sync request/skill is active. |

Route/test-owned tasks must preserve `/documents/task-layout` as lightweight projection, keep task-unit content on the on-demand content route, and avoid route-level hierarchy search, prompt assembly, parser decisions, or artifact persistence internals. **[From HLD] + [Maintainer-Provided]**

## Unit24 lightweight preparation boundary (2026-11-29; pending review)

Only POST /documents/prepare and /documents/prepare-task-layout moved to
preparation_routes.router. main registers that same router and exposes its original
QA pipeline, section coordinator and PreparationOperations through an app-state
port factory. The shared tracker retains the original success/failure/busy logic;
reparse uses it with the original activity object. PDF status maps, response DTOs,
layout-only restrictions, exception mapping and execution ordering are unchanged.
No other route or existing main function body is changed.

Evidence: original route/decorator/default-wiring AST proof and scoped24-pass
selection (22new+2adjacent,0.76s pytest/1.15s command), followed by6/6 readiness
checks (4repeated+2new,0.55s/0.89s). No real preparation/storage/main startup claim.
See docs/guard-recovery.md and /tmp/deep-reader-unit24-20261129/.


## Unit25 structure and source-review route boundary (2026-11-29)

structure_routes owns the existing manual validation, reparse/preflight/status/result
HTTP methods and pure mappings. main registers this exact router and supplies the
original section_task_coordinator, enhancement_preflight_service and shared
preparation_operations. Reparse uses Unit24's unchanged shared tracker.
Source-review image moves to reading_content_routes and the existing default
reading_content_factory; success remains image/png/no-store, error mapping unchanged.
No API/schema/domain policy, parser or persistence implementation changed.

Manual projection is real; parse/commit service results are preset validated DTOs
at an external boundary in Unit25. Real ReadingContentService selects stored region
and hash, while the renderer returns fixed bytes/errors. This is not actual file
hash verification, rendering, source authorization or commit acceptance.
Thirty new nodes plus four adjacent controls pass (34/34,pytest3.19s,wall4.26s).
Initial invalid empty hierarchy fixture failed setup and remains recorded; it was
corrected through the existing validator without product relaxation. Unit24 scoped
approval is recorded separately; Unit25 remains pending external review.


## EDGE-A boundary correction (2026-11-29)

The note router needs a narrowly scoped production RequestValidationError boundary for unencodable surrogate input. It must preserve ordinary error mapping, successful output, and main/TestClient wiring; no test-only handler or global error rewrite.
Implemented with scoped local evidence:6 red controls before correction;31 passed afterward (pytest0.74s/wall1.09s), external review pending. No integration/deployment claim.

Implementation: api_validation.UnicodeSafeValidationRoute is installed on the
production note APIRouter, already included by main. It catches only request
validation errors with surrogate input and returns a constant safe422 issue.
Ordinary validation and all note endpoint bodies remain unchanged. It is opt-in,
not a blanket promise that every other API family now handles invalid Unicode.

## EDGE-04/05 persisted summary boundary (2026-11-29)

Batch C checks the persisted public_summary record against the complete resolved
identity (interaction type, document, level/id and all parent/unit/block IDs),
independently of its map key and policy metadata. Completed payloads must pass
the existing SummaryPayload validator before read or generate reuse; validation
does not normalize or replace stored values. Invalid identities/content are storage
corruption, not missing data or legitimate freshness expiry. They raise a fixed
SummaryStorageError, mapped only by the modern summary routes to HTTP503 with
{"detail":"summary_storage_invalid"}. Raw validation diagnostics are never sent.
Legitimate old source/prompt/language policies retain existing stale behavior.
Read/generate do not repair or regenerate corrupt records. Explicit refresh still
replaces valid/stale records through normal validation/publication, but also fails
closed on corrupt persisted identity/content before provider or mutation; no new
repair workflow is introduced. Shared interaction error helpers and legacy section/
chapter routes remain unchanged. Verification is scoped memory API evidence, not
file/SQL integrity or deployment acceptance. External review pending.

Local evidence: original3 external controls gave2 failures/1 pass (pytest0.66s,
wall1.07s,exit1); corrected selection35 passed (pytest0.87s,wall1.23s,exit0,
zero skip/xfail).30 summary nodes,2 note regressions,3 overlapping external nodes.
Full original output and scoped diff: /tmp/deep-reader-edge-c-20261129/.
Only stored-summary and modern summary response validation receive the fixed503;
shared helper and legacy error behavior remain outside this correction. Pending
external review; no persistence, full startup or deployment approval.

## Critical-thinking recovery transport (CT-RECOVERY-01, implemented; external review pending 2026-12-02)

The existing thinking router remains the sole production/read-test implementation.
Read by session ID is read-only. Forward retry revision and duplicate-cost consent to
app; expose persisted session revision and confirmation requirement in typed payload.
Keep paths and HTTP mapping: stale revision/source conflict 409, missing recovery
confirmation 400, unconfirmed persistence failure remains failure (not acceptance).
No request-time generation on read, no new endpoint, no main application startup in guards.

Limited verification (2026-12-02):
```bash
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_thinking_recovery_api.py Deep_Reflective_Reader/scripts/tests/test_thinking_api.py
```
18 passed (10 recovery +8 original), zero skip/xfail, one existing Starlette warning;
pytest1.25s, command1.67s. Recovery tests execute formal source/CAS mutation callbacks,
not a fake admission policy: final-save failure leaves the answer readable; consent
and observed revision authorize one new attempt; same revision replay and stale source
stop before provider; original late evaluation cannot publish over recovered result;
acknowledgement loss confirms the exact saved revision without another evaluation.
Original red: 1 failed (retry_eligible=false), pytest0.55s/command0.93s. Initial green
selection stopped6passed/1failed because the new test expected session-conflict wording
at a source-validation boundary; corrected to the existing exact source-conflict code,
without changing that product logic. An intermediate17-pass run is overlapping evidence,
not additional unique coverage. Reads remain zero-write; no database, concurrency,
model quality, real paid dispatch or deployment acceptance. Legacy submitted artifacts
without a persisted revision remain read/check-only; no implicit migration or repair.

## LLM-REGISTRY-02 logging extension (2026-12-02)
Extend the existing configured-sink payload filter to the real Google GenAI SDK
namespaces (`google_genai`, `google.genai`) and its HTTP client (`httpx2`,
`httpcore2`). Preserve the original OpenAI namespaces and application diagnostics.
No raw SDK error/input/key text may escape through these sinks at DEBUG. This
narrow shared-boundary change does not change routes or inspect private payloads.

Unit-2 bounded result: the existing application-owned ProviderPayloadFilter now
rejects google_genai/google.genai/httpx2/httpcore2 records before formatting raw
SDK payloads. A memory logging handler verifies private markers cannot escape
while application stage records remain visible. No main routes/lifespan changed.
No live logging, provider health or deployment acceptance is claimed.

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
in this closeout. See [collaborator configuration](../docs/python-environment-portability.md#llm-provider-configuration)
for the current two-field contract and feature limits.


## WINTER-INTEGRATION (2026-12-02, pending review)

Port EPUB transport deltas to current document_library_routes, document_lifecycle_routes and preparation_routes, not removed main handlers. Keep authoritative readiness, source/namespace/delete token/rename checks and PDF/TXT error contracts. Preparation includes requested/effective EPUB provenance; no implicit generation on catalog reads.

### WINTER-INTEGRATION bounded result (2026-12-02; pending exact-SHA review)

Current document_library_routes, document_lifecycle_routes and preparation_routes implement EPUB integration. No partner main handlers are restored. main.py changes only its raw extension tuple; existing router registration and all function bodies are preserved.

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

Existing prepare responses carry only requested/effective/provenance, not feature
availability. Add GET /documents/preparation-capabilities on the same preparation
router, with a separate lazy image capability dependency (no pipeline/book access).
Return native available and image_transcription available/reason, Cache-Control no-store.
Read-only local admission never builds clients, probes network, reads books or writes.
Execution still independently admits capability. Invalid/unavailable settings become
fixed functional reasons without leaking provider diagnostics. Main only wires the
existing container port; no duplicate route or startup probe.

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
