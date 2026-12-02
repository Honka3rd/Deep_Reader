# embeddings Detailed Design

## EMBED-01 SDK diagnostic boundary (2026-11-18, locally verified)

Embedding single/batch/dimension-probe calls retain their installed SDK behavior,
order, batching and exception propagation. Shared `logging_config` (main owner)
protects configured file/stream sinks at INFO and DEBUG: raw records from OpenAI,
llama-index, httpx and httpcore namespaces are not application diagnostics and must
not expose request/response bodies, source strings, credentials or arbitrary SDK
exception text. Application DEBUG remains available. Existing embedding stage IDs,
request correlation, duration/type and one safe completed-exchange event per HTTP
response remain; no vector/index/persistence/provider dispatch changes.

Acceptance uses real configure_logging, installed llama-index/OpenAI SDK and
MockTransport with synthetic source/key/provider markers and forbidden sockets.
Cover INFO/DEBUG, single/batch success/failure, probe, empty batch and partitioned
batch order/counts. Capture both configured sinks and check safe diagnostic counts.
No private books or live models are needed to reproduce this logging boundary.

Local evidence: `/tmp/embed-01-121cc96/report.txt`. New sink/SDK suite 13/13;
scoped formal regression 72 methods/functions passed, zero skips. Original external
DEBUG privacy assertion failed before the change and passes afterward; INFO control
and eight SDK adapter methods pass. Numeric 17/17 and caller 16/16 named controls
pass separately. No live model, private-book semantics, SQL, full app/TCP/UI or
Docker acceptance. Latest local review SHA still requires external approval.

## 1. Module Purpose

`embeddings/` 提供 embedding backend 抽象、OpenAI 實作，以及向量正規化/相似度計算工具。 **[Code-Confirmed]**

## 2. Position in Overall Architecture

- Peripheral / Support Layer（retrieval/question semantic support）

## 3. Key Files

| File | Responsibility | Notes |
|---|---|---|
| `embeddings/embedder.py` | embedding 抽象介面 | single/batch/probe dimension **[Code-Confirmed]** |
| `embeddings/openai_embedder.py` | OpenAI embedding 實作 | 透過 llama-index OpenAIEmbedding **[Code-Confirmed]** |
| `embeddings/embedding_similarity_service.py` | 向量 normalize + best similarity | FAISS IP similarity helper **[Code-Confirmed]** |

## 4. Main Responsibilities

1. 提供 embedding 生成能力。 **[Code-Confirmed]**
2. 提供 semantic similarity 計算基礎工具。 **[Code-Confirmed]**

## 5. Non-Responsibilities

1. 不負責索引持久化。 **[Code-Confirmed]**
2. 不負責 parser/profile 決策。 **[Code-Confirmed]**
3. 不負責 LLM completion。 **[Code-Confirmed]**

## 6. Important Data Structures / Contracts

- `Embedder`
- `OpenAIEmbedder`
- `EmbeddingSimilarityService`

## 7. Module Relationships

- used by: `retrieval/`, `question/question_scope_resolver.py`, `section_tasks/embedding_semantic_boundary_scorer.py`
- depends on: `auth/`, OpenAI via llama-index

## 8. Main Flows Involving This Module

1. index build embedding。 **[Code-Confirmed]**
2. query embedding search。 **[Code-Confirmed]**
3. semantic scope/boundary similarity scoring。 **[Code-Confirmed]**

## 9. Persistence / Side Effects

- read/write persistence：否
- call external service：是（OpenAI embedding API）

## 10. Known Legacy / Compatibility Behavior

No known legacy compatibility responsibility.

## 11. Current Risks

1. risk：embedding model 切換造成索引不相容
- why：向量維度/語義分佈改變
- guardrail：fingerprint + rebuild policy

2. risk：外部 API latency/cost
- why：prepare/semantic path 延遲
- guardrail：batch、cache 與 fallback policy

## 12. Open Questions for Maintainer

1. 是否需要支援非 OpenAI embedding provider？ **[Needs Confirmation]**

## 13. Suggested Next Documentation Improvements

1. 補 embedding dimension/version compatibility note。

## LLM-REGISTRY-02 — unit 2 plan (2026-12-02)

A lazy gated Embedder port can be assembled without constructing a
concrete SDK. First single/batch/dimension use checks the immutable LLM selection:
OpenAI reuses that key snapshot and existing embedding model; Gemini rejects with
embedding_provider_unavailable before import/construction/dispatch. No second key,
vector substitution, empty/zero vectors, rebuilding or silent successful index.
Optional semantic scoring retains its existing fallback; required indexing/search
must fail. This does not add Gemini embeddings or make Gemini-only full QA ready.

### Unit 2 implementation and bounded evidence (historical delivery; approval below)

ConfiguredEmbedder captures the same LLMSettings as the LLM resolver and creates
OpenAIEmbedder only on first embedding use under OpenAI configuration. Model and
vector contracts stay text-embedding-3-small/unchanged. Gemini single/batch/dimension
ports all raise safe embedding_provider_unavailable before concrete import or
construction; no alternate environment key is consulted. Required index build
stops before creating FAISS or vectors. Optional scoring still fails up to its
existing heuristic owner, which may skip it; it does not receive fake zero vectors.
Tests exercise real OpenAIEmbedder with only the external embedding SDK substituted,
and real Gemini gate + index-builder rejection + heuristic fallback. No actual
index build/search/storage, compatible Gemini embeddings or index migration tested.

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
