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

Indexing and search require an embedding model. Knowledge-graph extraction also needs a foundation model.
The Neo4j account must be able to create lookup constraints and vector indexes in `Neo4jConfig.database`.
For knowledge-graph writes, make `apoc.merge.node`, `apoc.create.addLabels`, and
`apoc.merge.relationship` available in that database.

## End-to-end flow

```mermaid
flowchart TD
    A[DoclingDocument] --> B[ai4rag chunker]
    B --> C[Canonical AI4RAGChunk]
    C --> D[embed_documents]
    D -->|Foundation model supplied| F[Per-chunk KG extractor + foundation model]
    D -->|Chunks only| E[Write Neo4j Document and Chunk nodes]
    F -->|Extraction completes| E
    E --> G[Write entities and relationships]
    Q[Question] --> V[Embed query once]
    V --> I[Two concurrent search routes]
    E --> I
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
Concurrency, retry, and extraction failure-policy settings are excluded from the key.
If extraction raises, `add_documents()` stops before writing chunks or graph data.
With `partial_failure_policy="degrade"`, a completed extraction can include skipped
chunks and the resulting collection can be reused. The experiment records a
collection as soon as `add_documents()` succeeds, even if the candidate later
fails during retrieval, generation, or evaluation.

If no exact match exists, ai4rag creates a namespaced `ai4rag_*` collection.
`Neo4jGraphStore` verifies connectivity. After canonical chunks are written, it creates one collection-scoped cosine vector index with `IF NOT EXISTS`:

- `{collection}__embedding` for chunk embeddings.

The index targets the collection label. Creating it after the bulk write lets Neo4j build the HNSW structure from the completed chunk set. On first search, the store ensures the index exists, waits for it to come online, and caches readiness for subsequent searches on that store instance. `clean_collection()` drops the index and clears that cache.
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
For custom Cypher that previously followed `NEXT_CHUNK` relationships, use
`sequence_number` to order chunks within each document and collection.

The Neo4j default search space fixes chunk size at `1024`, explores overlap `0` and `64`, and fixes the mode to `graph`.
The chunking rules require a positive overlap for `recursive` and zero overlap for `hybrid`, leaving two valid indexing configurations: `recursive/1024/64` and `hybrid/1024/0`.
Each can use `number_of_chunks` of `3`, `5`, or `10` and twelve combinations of graph retrieval settings,
for 72 combinations per foundation-model/embedding-model pair.
Multiple model choices multiply that total.
Retrieval-only changes can reuse a completed collection; changing the chunking configuration requires new chunk embeddings and KG extraction.
The optimizer's `max_evals` caps how many combinations are actually evaluated.
Callers can override `chunking_methods`, `chunk_sizes`, and `chunk_overlaps` when preparing the search space; the same validity rules still apply.

### Knowledge-graph extraction

For experiments, pass extraction settings in `graph_rag_config={"extraction": {...}}`.
For direct `Neo4jGraphStore` use, pass the same settings as `kg_extraction_config={...}`.
The descriptions below use `kg_extraction_config` as shorthand for this extraction mapping.
The experiment's former `kg_extraction_config` and `graph_retrieval_config` arguments remain available as
deprecated aliases. They may be used together, but not with `graph_rag_config`, which is supported only
with the Neo4j provider. Other providers continue to ignore the legacy graph settings.

`add_documents()` runs per-chunk KG extraction on non-empty chunk text when a foundation model was supplied at store construction or as `model=` to `add_documents()`.
Each request sends one canonical chunk using the short alias `c0`. The schema
permits at most one returned chunk entry, and the parser enforces this limit even
in JSON object mode. The entry is associated with the requested chunk regardless
of its returned ID. The
parser can recover a valid JSON object from a response wrapped in a fence or
preamble. A valid `{"chunks": []}` response or an entry with empty `nodes` and
`relationships` lists represents a chunk with no entities. Invalid JSON and
entries that fail graph validation are handled by the configured failure policy.

`kg_extraction_config.response_format` defaults to `json_schema`, which requires
an endpoint that supports OpenAI-compatible strict JSON Schema responses. Every
object in the response schema lists its required fields and disallows additional
properties. For endpoints that support JSON object mode only, pass
`kg_extraction_config={"response_format": "json_object"}`. This mode relies on
the prompt and local validation for the graph structure.

The default concurrency is four. Set `max_concurrent` in the extraction mapping on
`Neo4jGraphStore` or `AI4RAGExperiment`, or pass `kg_max_concurrent` to
`add_documents()` for one call. A chunk holds its slot through retries and backoff.
Rate limits, transient server errors, and transport failures use exponential
backoff with jitter or the endpoint's numeric `Retry-After` hint, capped at 60 seconds.
Each request has one initial attempt and up to `max_retries` retries (default `4`).
`retry_base_seconds` defaults to `1.0`. `sdk_max_retries` defaults to `0`, and
extraction disables the model wrapper's extended-timeout retry. A response with
`finish_reason="length"` triggers one further request with a shorter-output hint and
its own retry budget.

The rate-limit breaker aborts extraction after `rate_limit_breaker_threshold`
consecutive chunk requests exhaust their retries on HTTP 429 (default `12`). By
default, `partial_failure_policy="raise"` and `max_skipped_chunks=0` fail indexing
on extraction errors. Set `partial_failure_policy="degrade"` to store the
successful results, and use `max_skipped_chunks` to set the threshold for
`is_kg_extraction_degraded`. If every chunk is skipped, `fail_on_empty_kg=True`
(default) fails the run. Use `partial_failure_policy="degrade"` with
`fail_on_empty_kg=False` to keep the canonical chunks in that case. A document
whose chunks all contain no entities is a valid extraction.

| Extraction mode | Behavior |
| --- | --- |
| `constrained` (default) | Uses a configurable entity and relationship type set (default 7 labels and 6 types), and caps extraction at 5 entities and 5 relationships per chunk. |
| `free` | Lets the model choose types. Requires positive `max_entities_per_chunk` and `max_relationships_per_chunk` limits. |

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
For example, pass `graph_rag_config={"extraction": {"mode": "constrained", "max_completion_tokens": 8192}}`
to `AI4RAGExperiment` for a larger extraction response.

The extractor keeps the graph in memory until extraction completes. The graph
writer then batches entity and relationship writes and connects each entity to
its canonical chunk by chunk ID. The schema, taxonomy, and response contract
are defined in `ai4rag.rag.vector_store.neo4j_schema`.

During ingestion, same-name entities of the same type are merged using a normalized
key scoped to the collection. Unnamed entities stay local to their source chunk.
The writer tags entities and relationships with their collection ownership for
retrieval and cleanup.

The public indexing paths are:

| Path | Input | Graph result |
| --- | --- | --- |
| `add_documents(chunks, model=model)` | `AI4RAGChunk` objects | Stores canonical chunks, extracts and links entities through the per-chunk KG extractor, and is the AutoRAG path. |
| `build_knowledge_graph_from_documents(documents, model)` | Docling documents | Splits documents into canonical chunks, calls `add_documents()` with the model, and uses the same persistent Document and Chunk schema. |

`build_knowledge_graph_from_documents()` uses its `chunk_size` and `chunk_overlap` as character counts for `FixedSizeSplitter`; the experiment's `recursive` chunker uses token estimates instead.
Calling both on the same documents with different chunking settings can therefore add distinct chunks to the same Document node.
Use `kg_extraction_config.partial_failure_policy` in place of the removed `on_error`
argument. When upgrading callers of `resolve_entities()` or callers passing the
deprecated `perform_entity_resolution` argument, remove those calls or arguments.
The writer resolves entity identity during ingestion.

Published experiment patterns store the effective, validated extraction config in
`settings.graph_extraction`, including defaults, failure policy, skip budget, and
per-chunk limits. The reuse key excludes execution settings, so a candidate can
reuse a collection built with different concurrency, retries, or failure policy.
Graph retrieval controls are published in `settings.retrieval`.

## Graph retrieval

The `agentic_graph_rag` template calls `Retriever.retrieve(question)`, which passes
`k`, graph mode, and graph options to `Neo4jGraphStore.search()`. The store computes
one query embedding and shares it across both concurrent routes.
When `route_k` is not specified, each requests `max(2 * k, 10)` candidates; fused output is trimmed to `k`.
Experiments normally select `route_k` from the search space.

| Route | Implementation | Returned evidence |
| --- | --- | --- |
| Direct vector | `VectorRetriever` on `{collection}__embedding` | Semantically similar canonical chunks without expansion. |
| Local graph | Direct Cypher read (auto-commit) on the same seed index | Individual chunks reached through shared entities and optional entity-to-entity links; a seed is returned only when it has no graph neighbors. |

The local Cypher query scopes seeds and discovered neighbor chunks to the active collection.
It runs as an auto-commit read rather than a managed transaction, because the driver's
managed-transaction retry loop would rerun the deterministic graph expansion on heap
exhaustion (`51N36`) before the error could be mapped to `Neo4jMemoryError`.
Direct entity expansion follows `(entity:__Entity__)-[:FROM_CHUNK]->(chunk)` links.
Optional relationship expansion requires the active collection in the `ai4rag_kg_collections` of every traversed relationship and the related entity.
Graph-linked chunks are returned as separate candidates, not appended to seed text.
Each candidate keeps its own text and document metadata.
The local route deduplicates candidate nodes and limits its results to `route_k`.

Entity-linked neighbors are ranked by their own embedding's cosine similarity to the query, then by the count of entities they share with the seed.
The per-seed entity limit is applied after that ordering.
Relationship pivots are ranked by their degree within the collection before the pivot limit is applied.
Relationship-linked chunks are ranked by their own cosine similarity, then by the number of distinct related entities reached from those pivots and the shortest hop count, before the relationship-neighbor limit is applied.

The local route independently rescores every selected chunk, including neighbors reached from multiple seeds.
Its score is `w * cosine_similarity + (1 - w) * graph_strength / (1 + graph_strength)`,
where `w` is `graph_semantic_weight` (default `0.8` for direct searches).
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
| `graph_semantic_weight` | `0.8` | Weight from `0` to `1` for semantic similarity in local-route scoring; the remaining weight is assigned to graph support. |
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
    graph_semantic_weight=0.7,
    include_entity_neighbors=True,
    entity_neighbor_limit=5,
    entity_pivot_limit=5,
    entity_relationship_hops=1,
    relationship_neighbor_limit=5,
    include_scores=True,
)
```

Experiments accept graph controls alongside extraction settings:

```python
graph_rag_config = {
    "extraction": {"response_format": "json_object"},
    "retrieval": {"entity_relationship_hops": 2, "entity_neighbor_limit": 5},
}
```

Pass this mapping to `AI4RAGExperiment`. Retrieval settings are resolved when the experiment is created.
Move settings from the deprecated `graph_retrieval_config` argument into this `retrieval` mapping.
Experiments optimize `route_k`, `graph_semantic_weight`, and `entity_pivot_limit` through the search
space. Supplying one of them in `retrieval` fixes its default search dimension; an explicitly provided
search-space parameter takes precedence. A
`Neo4jGraphRetrievalConfig` object can be used instead of a retrieval mapping; its field values are treated
as explicitly supplied. A standalone `Retriever` accepts these controls in `search_kwargs`.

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
The query aggregates over distinct related entities, reducing the memory needed to rank chunks reachable through multiple paths.
If Neo4j still reports an out-of-heap error (`TransientError.General.OutOfMemoryError`, `51N36`), the store raises `Neo4jMemoryError` immediately instead of letting the driver retry the query.
For experiments, lower `entity_pivot_limit` in the search space, lower `entity_relationship_hops` or
`relationship_neighbor_limit` in `graph_rag_config["retrieval"]`, or raise the Neo4j heap.
Direct store searches can also lower these controls.
`Neo4jConfig.max_transaction_retry_time` (env `NEO4J_MAX_TRANSACTION_RETRY_TIME`, default 30 seconds) sets the driver's retry budget for managed transactions, such as graph writes.
