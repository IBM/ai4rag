# Neo4j Indexing and Graph Search

This page describes the implemented Neo4j paths from collection creation to retrieval and cleanup.
`Neo4jGraphStore` accepts only `search_mode="graph"`.
That mode still uses vector search internally: one route returns vector matches directly, and another expands vector matches through the graph.

## Prerequisites

`Neo4jConfig` provides the URI, credentials, and database.
It can also read `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, and
the optional `NEO4J_CA_CERT`.

Use `neo4j+s://` or `bolt+s://` when the server certificate chains to a publicly
trusted CA. For a private or self-signed CA, set `Neo4jConfig.ca_cert` or
`NEO4J_CA_CERT` to inline PEM certificate text. With a custom CA, ai4rag accepts base
or `+s` URI schemes and configures encrypted, CA-verified transport explicitly. The
`+ssc` schemes are rejected. Without a custom CA, plaintext base schemes are allowed
only for local or in-cluster hosts. Passwords and CA text are hidden from config
representations.

Indexing needs an embedding model; search uses it to embed queries.
Knowledge graph extraction also needs a foundation model.
The Neo4j GraphRAG pipeline uses APOC for relationship writes and entity resolution, so the configured database must have the procedures it calls available.
GraphRAG writer setup, node and relationship writes, and temporary-ID cleanup all target `Neo4jConfig.database`, including when it differs from the driver's default database.

## End-to-end flow

```mermaid
flowchart TD
    A[DoclingDocument] --> B[ai4rag chunker]
    B --> C[Canonical AI4RAGChunk]
    C --> D[embed_documents]
    D --> E[Neo4j Document and Chunk nodes]
    C --> F[Per-chunk KG extractor + foundation model]
    F --> G[Entities and relationships]
    Q[Question] --> I[Two concurrent search routes]
    E --> I
    G -->|FROM_CHUNK to canonical chunks| E
    G --> I
    I --> J[RRF fusion and deduplication]
    J --> K[Top-k prompt context]
    K --> L[Foundation-model answer]
```

`AI4RAGExperiment.run_single_evaluation()` performs this flow for a new collection.
It passes its foundation model into `Neo4jGraphStore`, so `add_documents()` also extracts a knowledge graph, and it does so before persisting the canonical chunks.
When the experiment reuses a completed collection, it skips indexing.

## Index construction

### Collection reuse and indexes

For Neo4j, the experiment's collection-reuse key includes chunking settings, embedding model and parameters, foundation-model ID, temperature, the KG-specific maximum completion tokens, and the content-relevant subset of `kg_extraction_config`.
The foundation-model and KG settings are part of the key because they change the extracted graph even when the chunk embeddings are identical.
Execution-only settings (`max_concurrent`, `max_retries`, `retry_base_seconds`, `sdk_max_retries`, `rate_limit_breaker_threshold`) never change the extracted graph, so they are excluded from the key and can be tuned without forcing a re-index.
Knowledge-graph extraction runs before any chunk or graph is written. If it degrades, `add_documents()` aborts and nothing is persisted, so the collection is not recorded for reuse. The next pattern therefore rebuilds the collection from scratch instead of inheriting a partial graph; the trade-off is re-embedding every chunk on that retry. Any indexing failure behaves the same way: it does not record the collection.

If no exact match exists, ai4rag creates a namespaced `ai4rag_*` collection.
`Neo4jGraphStore` verifies connectivity. After canonical chunks are written, it creates one collection-scoped cosine vector index with `IF NOT EXISTS`:

- `{collection}__embedding` for chunk embeddings.

The index targets the collection label. Creating it after the bulk write lets Neo4j build the HNSW structure from the completed chunk set instead of maintaining it incrementally for every inserted chunk. ai4rag waits for the index to become online before the first search.
That label isolates ANN seed retrieval; graph expansion also filters by the `collection` property.
In the `add_documents()` workflow, both persistent `Document` nodes and canonical `Chunk` nodes receive the collection label; only chunks enter this vector index.

### Canonical chunks

| Method | Implementation | Behavior |
| --- | --- | --- |
| `recursive` | `LangChainChunker` | Markdown is recursively split; size and overlap use ai4rag's token-to-character approximation. |
| `hybrid` | `DoclingChunker` | Structured Docling content is split with a token ceiling; its overlap setting is unused. |

Each `AI4RAGChunk` has deterministic identity plus `document_id` and `sequence_number`.
`add_documents()` embeds all input text in one `embed_documents()` call, deduplicates chunk IDs, groups chunks by document, sorts each group by sequence number, and writes groups in transactions.
The default transaction threshold is 512 chunks.

```text
(:<collection>:Document {id, source, metadata})
    -[:CONTAINS]->
(:<collection>:Chunk {
    id, text, embedding, document_id, sequence_number, metadata, collection
})
```

Chunks keep their document order in the stored `sequence_number` property.
No sequential chunk-to-chunk relationship is written: graph retrieval expands only through extracted KG entities.

The Neo4j default search space fixes chunk size at `1024`, explores overlap `0` and `64`, and fixes the mode to `graph`.
The chunking rules require a positive overlap for `recursive` and zero overlap for `hybrid`, leaving two valid indexing configurations: `recursive/1024/64` and `hybrid/1024/0`.
Each can use `number_of_chunks` of `3`, `5`, or `10`, for six combinations per foundation-model/embedding-model pair.
Multiple model choices multiply that total.
Retrieval-only changes can reuse a completed collection; changing the chunking configuration requires new chunk embeddings and KG extraction.
The optimizer's `max_evals` caps how many combinations are actually evaluated.
Callers can override `chunking_methods`, `chunk_sizes`, and `chunk_overlaps` when preparing the search space; the same validity rules still apply.

### Knowledge-graph extraction

`add_documents()` runs per-chunk KG extraction on non-empty chunk text when a foundation model was supplied at store construction or as `model=` to `add_documents()`.
Extraction completes before the canonical chunks are written, so a run that degrades leaves no partial collection behind. Without a model, it stores only canonical chunks.
The extractor preserves the existing canonical text and chunk ID; it does not split recursive or hybrid chunks again. It always sends exactly one chunk per MaaS request, asks for a strict JSON Schema response, and validates each returned chunk graph locally. During extraction, ai4rag suppresses GraphRAG's verbose logs that include document text, retains warnings/errors, and logs extraction start and completion with chunk counts.
An entry that omits `nodes`/`relationships`, carries the wrong types, or fails `Neo4jGraph` validation is treated as malformed and counted as a skipped chunk; it is never accepted as a valid empty extraction. Only an omitted entry (`{"chunks": []}`) or an entry with empty lists records an entity-free chunk.
The default request concurrency is four. Set `kg_extraction_config.max_concurrent` (on `Neo4jGraphStore` or `AI4RAGExperiment`) to tune it for the foundation-model endpoint, or pass `kg_max_concurrent` directly to `Neo4jGraphStore.add_documents()` to override it for a single call. A request keeps its concurrency slot while backing off, so during a sustained rate-limit window every slot may sit in retry and no new requests are issued. Because each request carries one chunk, a malformed or incomplete response affects only that chunk and is never retried as part of a batch. The prompt sends a two-character chunk alias (`c0`) instead of the 64-character SHA-256 chunk id, because a model that must copy a long hash occasionally echoes a slightly different string; since the request holds exactly one chunk, the parser attributes the first usable entry to it without comparing ids. A valid response that omits the requested entry means the model found no entities, so the chunk is recorded as entity-free (an INFO log, not a failure) instead of being skipped; a run in which every chunk is validly entity-free is accepted as an empty knowledge graph rather than treated as degraded. The parser locally removes fences and a short preamble only when it can recover an already-valid JSON object, and never invents graph data.
Each request retries rate limits, transient server errors, and transport failures with exponential backoff and jitter, honouring a numeric `Retry-After` header and capping the delay at 60 seconds. `kg_extraction_config.max_retries` (default 4) sets the application-level attempts, so a chunk costs at most five HTTP requests, and `retry_base_seconds` (default 1.0) sets the backoff base. Extraction disables the OpenAI SDK's own retries by default (`sdk_max_retries` = 0) and also disables the model layer's extended-timeout fallback request, so one counted attempt is one HTTP request and every attempt is visible to the retry metrics and the breaker; raise `sdk_max_retries` only if you deliberately want nested retries. Client errors such as a malformed request are not retried. If the endpoint rejects `rate_limit_breaker_threshold` consecutive requests (default 12), extraction aborts with a rate-limit error instead of issuing hundreds of futile calls against an exhausted token quota; in-flight workers also stop before their next attempt, so no request starts after the breaker trips. Extraction also raises when every chunk was skipped, so a broken endpoint never yields a silently empty knowledge graph (a genuinely entity-free document, by contrast, is accepted).
Separately from those failure retries, a response that reports `finish_reason=length` (guided decoding hit the completion limit and the JSON is truncated) triggers one immediate re-request for the same chunk before the error policy runs; a cheap re-request usually completes the payload. The re-request appends a short hint that the previous response was cut off and asks for a shorter, complete JSON payload, so the model does not simply reproduce the same over-long output. The re-request is counted in the retry metrics.
`kg_extraction_config.response_format` defaults to `json_schema`, a required JSON Schema (`strict: true`) that lists every field in `required` and sets `additionalProperties: false` on every object, so a structured-output-capable endpoint enforces the payload. ai4rag does not use function calling: MaaS does not invoke a declared tool, so the extraction contract is carried by `response_format` and validated locally. Set `json_object` only for deployments without structured-output support. Extraction is strict by default: `max_skipped_chunks` is zero and `partial_failure_policy` is `raise`, so any skipped chunk fails the run instead of silently degrading the graph. Set `partial_failure_policy` to `degrade` (optionally with a non-zero `max_skipped_chunks`) to continue with a partially populated graph. `fail_on_empty_kg` defaults to `true` and raises when every chunk was skipped because extraction failed; it does not fire when chunks are skipped only because the text genuinely has no entities. Set it to `false` to continue with canonical chunks only. When a later chunk trips the rate-limit breaker, extraction aborts and the whole run writes nothing, so the next attempt rebuilds from scratch rather than reusing a partially extracted graph.
The foundation-model endpoint must therefore accept OpenAI-compatible structured output. vLLM implements `json_schema` through guided decoding with the xgrammar backend, which is enabled by default and needs no additional serving flags; verify the support with a single `response_format` probe before enabling graph extraction. Endpoints without structured-output support must be configured with `response_format: json_object`, which relies on the prompt contract and local validation instead of server-side enforcement.
ai4rag resolves named entity identity during bounded, collection-scoped ingestion writes, rather than running a database-wide post-extraction resolver.
Each chunk is therefore one KG extraction input; an upstream chunk that is too large for the foundation model can exceed its context limit.

| Extraction mode | Behavior |
| --- | --- |
| `constrained` (default) | Uses a configurable entity and relationship type set (default 7 labels and 6 types), and caps extraction at 5 entities and 5 relationships per chunk. |
| `free` | Passes `schema="FREE"`, lets the model choose types, and uses positive per-chunk entity and relationship limits. |

In free mode, a relationship type that reuses ai4rag's own `FROM_CHUNK` or `CONTAINS` name is discarded before writing, because those names carry provenance and ownership semantics that retrieval and cleanup depend on.

The prompt states both caps as hard limits and asks the model to keep entity names and any
schema-required descriptions to a short phrase (`KG_MAX_DESCRIPTION_WORDS`, default 8), so a dense
chunk cannot spend the completion budget on verbose output and truncate the JSON.
The `json_schema` contract enforces the same bounds server-side: `nodes` and `relationships` carry
`maxItems` equal to the configured per-chunk caps, entity names carry `maxLength`
(`KG_MAX_NAME_CHARS`, default 128), and model-invented node ids carry `maxLength`
(`KG_MAX_ID_CHARS`, default 64). A prompt-only limit is advisory, so guided decoding could otherwise
emit a legal but unbounded response and stop at `finish_reason=length` with unparseable JSON.
`json_object` mode cannot enforce these bounds; it relies on the prompt and local validation only.

Constrained mode ships with seven general node labels (`Person`, `Organization`, `Place`, `Event`,
`Product`, `Technology`, `Concept`) and six relationship types (`RELATED_TO`, `PART_OF`, `LOCATED_IN`,
`CREATED_BY`, `MENTIONS`, `USES`). Additional names such as `Process`, `Regulation`, `Metric`,
`Project`, `BELONGS_TO`, `DEPENDS_ON`, or `EMPLOYS` are opt-in and can be appended through the same
config keys. Override either set with
`kg_extraction_config.node_labels` and `kg_extraction_config.relationship_types`. The prompt renders a
short usage hint for every known entry so overlapping types stay distinguishable (`PART_OF` is
composition, `BELONGS_TO` is membership, `RELATED_TO` is the fallback), and the format examples are
generated from the configured set so the model never copies a label the endpoint would reject.
In `json_schema` mode both fields are emitted as `enum` constraints, so a structured-output-capable
endpoint rejects off-list values instead of inventing labels that would split entity identity. Custom
sets are validated: entries must be Cypher-safe names, unique case-insensitively, at most 32 per set,
and must not reuse ai4rag's own `Document`/`Chunk`/`__Entity__` labels or `CONTAINS`/`FROM_CHUNK`
relationship types. Because the taxonomy is part of the content-addressed collection-reuse key,
changing it triggers a rebuild. Keep both sets small: every distinct label splits entity identity in the
collection-scoped merge key.

Both modes accept `kg_extraction_config.max_completion_tokens`, a positive integer
defaulting to `2048`. It caps each entity-extraction response independently of the
model's answer-generation limit and does not mutate the model's general parameters.
For example, pass `kg_extraction_config={"mode": "constrained", "max_completion_tokens": 8192}`
to `AI4RAGExperiment` or `Neo4jGraphStore` for a larger extraction response.

The pipeline builds a temporary lexical graph for extraction, using `__AI4RAG_KG_SOURCE_DOCUMENT__` and `__AI4RAG_KG_SOURCE_CHUNK__` labels.
These are distinct from model-extracted entity types such as `Document` or `Chunk`.
ai4rag's canonical graph writer stores only the extracted entities and their relationships.
It connects each entity to the existing canonical chunk by its chunk ID.
No second source document or chunk node is persisted, and linking does not depend on matching text.
The writer records ownership on the relationships it writes; entity ownership is tagged during the same ingestion write.
During ingestion, same-name entities of the same type are merged through a collection-scoped, normalized identity key. Entities without a name remain local to their source chunk to avoid unsafe merges. This avoids a graph-wide post-ingestion APOC merge pass while preserving collection isolation. Relationship ownership tags ensure an edge from another collection does not become part of this collection's search path.

The public indexing paths are:

| Path | Input | Graph result |
| --- | --- | --- |
| `add_documents(chunks, model=model)` | `AI4RAGChunk` objects | Stores canonical chunks, extracts and links entities through the per-chunk KG extractor, and is the AutoRAG path. |
| `build_knowledge_graph_from_documents(documents, model)` | Docling documents | Splits documents into canonical chunks, calls `add_documents()` with the model, and uses the same persistent Document and Chunk schema. |

`build_knowledge_graph_from_documents()` uses its `chunk_size` and `chunk_overlap` as character counts for `FixedSizeSplitter`; the experiment's `recursive` chunker uses token estimates instead.
Calling both on the same documents with different chunking settings can therefore add distinct chunks to the same Document node.

Published experiment patterns store the extraction policy in
`settings.graph_extraction`, replacing `settings.knowledge_graph`. The policy is the
effective, validated extraction config—including the failure policy, skip budget, and
per-chunk limits—so a published pattern can be rebuilt exactly as it was evaluated.
The collection-reuse key separately drops execution-only knobs (concurrency, retries,
and failure policy), so tuning those never forces a re-index. The published payload no
longer carries a separate extraction-model ID/parameters block. Graph retrieval
controls remain in `settings.retrieval`.

## Graph retrieval

A RAG template's retrieval step (e.g. `SequentialRAG.generate(question)`, or `AgenticRAG`'s initial retrieval) calls `Retriever.retrieve(question)`, which passes `k`, graph mode, and graph options to `Neo4jGraphStore.search()`.
The store runs two routes concurrently.
By default, each requests `route_k = max(2 * k, 10)` candidates; fused output is trimmed to `k`.

| Route | Implementation | Returned evidence |
| --- | --- | --- |
| Direct vector | `VectorRetriever` on `{collection}__embedding` | Semantically similar canonical chunks without expansion. |
| Local graph | Direct Cypher read (auto-commit) on the same seed index | Individual chunks reached through shared entities and optional entity-to-entity links; a seed is returned only when it has no graph neighbors. |

The local Cypher query scopes seeds and discovered neighbor chunks to the active collection.
It runs as an auto-commit read rather than a managed transaction, because the driver's
managed-transaction retry loop would rerun the deterministic graph expansion on heap
exhaustion (`51N36`) before the error could be mapped to `Neo4jMemoryError`.
Direct entity expansion follows `(entity:__Entity__)-[:FROM_CHUNK]->(chunk)` links.
Optional relationship expansion traverses only entity-to-entity edges whose `ai4rag_kg_collections` includes the active collection.
Graph-linked chunks are returned as separate candidates, not appended to seed text.
Each candidate keeps its own text and document metadata.
The local route deduplicates candidate nodes and limits its results to `route_k`.

Entity-linked neighbors are ranked by their own embedding's cosine similarity to the query, then by the count of entities they share with the seed.
The per-seed entity limit is applied after that ordering.
Relationship pivots are ranked by their degree within the collection before the pivot limit is applied.
Relationship-linked chunks are ranked by their own cosine similarity, then by the number of distinct related entities reached from those pivots and the shortest hop count, before the relationship-neighbor limit is applied.

The local route independently rescores every selected chunk, including neighbors reached from multiple seeds.
Its score is `0.8 * cosine_similarity + 0.2 * graph_strength / (1 + graph_strength)`.
Graph strength sums shared-entity counts and distinct related-entity counts discounted by hop length.
Candidates sort by this score, then graph strength, then their stable canonical chunk ID—not Neo4j `elementId`.
This is a lightweight bi-encoder rescore, not a cross-encoder judgment.

The routes are fused in memory with reciprocal-rank contribution `1 / (60 + rank)`.
Equal text is deduplicated, contributing route names are recorded in chunk metadata, and at most `k` individual stored chunks are rendered into the foundation model's context template.
With `include_scores=True`, `search()` returns the fused ranking scores, not the original ANN scores.

## Parameters

Neo4j accepts only graph mode.
Hybrid settings (`ranker_strategy`, `ranker_k`, and `ranker_alpha`) do not apply.

| Parameter | Default | Effect |
| --- | --- | --- |
| `number_of_chunks` / `k` | search-space value / caller input | Final count after route fusion. |
| `route_k` | `max(2 * k, 10)` | Candidate count per route; can be overridden in `search()`. |
| `include_entity_neighbors` | `True` | Enables expansion through a shared entity. |
| `entity_neighbor_limit` | `5` | Maximum entity-linked chunks kept per seed after relevance ranking. |
| `entity_pivot_limit` | `3` | Highest-degree entity pivots used for relationship traversal; zero disables it. |
| `entity_relationship_hops` | `1` | Entity-to-entity hops when the related limits are nonzero. |
| `relationship_neighbor_limit` | `5` | Maximum relationship-linked chunks kept after relevance ranking. |
| `graph_hops` | `0` only | Only entity-based expansion is supported; another value raises `ValueError`. |

The relationship controls default to three pivots, one hop, and five related chunks per seed.
Set any of them to `0` to disable that part of the query.
`include_entity_neighbors=False` disables direct shared-entity expansion; relationship expansion is controlled separately.

For example, assume a vector search selects a chunk about “Acme launches Product X.”
The graph route selects Acme when it is one of the three highest-degree pivot entities.
It follows one owned entity relationship from Acme to Product X.
It then finds collection chunks linked to Product X and keeps up to five after relevance ranking.

```mermaid
flowchart LR
    Seed[Seed chunk: Acme launches Product X] <-- FROM_CHUNK --> Acme[Pivot entity: Acme]
    Acme <-- RELATED_TO --> Product[Related entity: Product X]
    Product <-- FROM_CHUNK --> Related[Related chunk: Product X details]
```

For a direct call, the supported controls look like this:

```python
results = vector_store.search(
    query=question,
    k=5,
    search_mode="graph",
    include_entity_neighbors=True,
    entity_neighbor_limit=5,
    entity_pivot_limit=5,
    entity_relationship_hops=1,
    relationship_neighbor_limit=5,
    include_scores=True,
)
```

Experiments pass these options through `graph_retrieval_config`.
A standalone `Retriever` accepts them in `search_kwargs`.

## Collection cleanup and operational implications

`clean_collection()` drops the collection's vector index, removes its ownership from shared entity relationships, and deletes relationships owned only by this collection.
It deletes legacy untagged entities only while they can still be traced exclusively to this collection's chunks.
Then it removes ownership from tracked entities, deleting those with no remaining collection owner, and deletes collection chunks and documents.
It does not delete unrelated orphan `__Entity__` nodes.
Collections indexed by older versions may still contain their pipeline-created chunks.
Rebuilding those collections is needed to obtain the single-set layout.

Graph indexing adds embedding, LLM extraction, and graph-write costs.
Exact collection reuse avoids them.
Changing the indexed foundation-model ID, temperature, KG-specific maximum completion tokens, or the content-relevant `kg_extraction_config` settings changes the experiment's collection-reuse key. Changing only the answer-generation completion-token limit, request concurrency, or retry policy does not require a new collection.
Search still returns direct vector evidence when graph extraction yields no useful links, while increasing final `k` increases the amount of prompt context.

Relationship expansion runs as one Cypher query inside the Neo4j server, so its working set competes with the server heap.
The query aggregates over distinct related entities rather than binding every path, which keeps memory proportional to the number of reachable entities instead of the number of simple paths.
If Neo4j still reports an out-of-heap error (`TransientError.General.OutOfMemoryError`, `51N36`), the store raises `Neo4jMemoryError` immediately instead of letting the driver retry the query.
Lower `entity_relationship_hops`, `entity_pivot_limit`, or `relationship_neighbor_limit` to shrink the expansion, or raise the Neo4j heap.
`Neo4jConfig.max_transaction_retry_time` (env `NEO4J_MAX_TRANSACTION_RETRY_TIME`, default 30 seconds) caps how long the driver retries any single transient failure.
