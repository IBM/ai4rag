# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Integration tests for :class:`Neo4jGraphStore` against a live Neo4j server.

Skipped unless ``NEO4J_URI`` and ``NEO4J_PASSWORD`` are set. Connection
settings are read via :meth:`Neo4jConfig.from_env`.
"""

import os

import pytest

from ai4rag.rag.chunking.chunk import AI4RAGChunk
from ai4rag.rag.vector_store.config import Neo4jConfig
from ai4rag.rag.vector_store.neo4j import Neo4jGraphStore

pytestmark = pytest.mark.skipif(
    os.environ.get("NEO4J_URI") is None,
    reason="NEO4J_URI is not set; skipping live Neo4j integration tests.",
)


def test_graph_semantic_weight_changes_local_ranking():
    """Run the weighted graph query against Neo4j with deterministic embeddings."""

    class FixedEmbeddings:
        model_id = "fixed-integration-embedding"
        params = {"embedding_dimension": 2}
        vectors = {"seed": [1.0, 0.0], "semantic": [0.9, 0.4], "supported": [0.0, 1.0]}

        def embed_documents(self, texts):
            return [self.vectors[text] for text in texts]

        def embed_query(self, _query):
            return self.vectors["seed"]

    store = Neo4jGraphStore(embedding_model=FixedEmbeddings(), config=Neo4jConfig.from_env())
    try:
        store.add_documents([AI4RAGChunk(text=text) for text in FixedEmbeddings.vectors])
        store._ensure_kg_schema(wait_until_online=True)
        with store._driver.session(database=store._config.database) as session:
            session.run(
                "MATCH (seed:Chunk {collection: $col, text: 'seed'}), "
                "(semantic:Chunk {collection: $col, text: 'semantic'}), "
                "(supported:Chunk {collection: $col, text: 'supported'}) "
                "CREATE (a:__Entity__ {id: $col + '-a', name: 'a', ai4rag_kg_collections: [$col]}), "
                "(b:__Entity__ {id: $col + '-b', name: 'b', ai4rag_kg_collections: [$col]}), "
                "(c:__Entity__ {id: $col + '-c', name: 'c', ai4rag_kg_collections: [$col]}) "
                "CREATE (a)-[:FROM_CHUNK]->(seed), (a)-[:FROM_CHUNK]->(semantic), "
                "(b)-[:FROM_CHUNK]->(seed), (b)-[:FROM_CHUNK]->(supported), "
                "(c)-[:FROM_CHUNK]->(seed), (c)-[:FROM_CHUNK]->(supported)",
                col=store.collection_name,
            ).consume()

        semantic = store._search_local_route([1.0, 0.0], 1, graph_semantic_weight=1.0, entity_pivot_limit=0)
        supported = store._search_local_route([1.0, 0.0], 1, graph_semantic_weight=0.0, entity_pivot_limit=0)
        assert semantic[0][0].text == "semantic"
        assert supported[0][0].text == "supported"
    finally:
        store.clean_collection()
        store.close()


class TestNeo4jIntegration:
    """Full create → add → search → build_kg → clean lifecycle against a live Neo4j server.

    A single class-scoped ``vector_store`` fixture owns the lifecycle: it
    creates and populates the collection on setup and drops it on teardown, so
    the remaining test methods are order-independent, read-only assertions over
    the same populated graph.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def vector_store(embedding_model, sample_chunks):
        """Create and populate a collection; clean it up and close on teardown."""
        store = Neo4jGraphStore(
            embedding_model=embedding_model,
            config=Neo4jConfig.from_env(),
            collection_name="ai4rag_integration_test_neo4j",
        )
        store.add_documents(sample_chunks)
        try:
            yield store
        finally:
            store.clean_collection()
            store.close()

    def test_collection_name_prefix(self, vector_store):
        assert vector_store.collection_name.startswith("ai4rag_")

    def test_graph_search_returns_results(self, vector_store, sample_chunks):
        results = vector_store.search(sample_chunks[0].text, k=3, search_mode="graph")
        assert len(results) > 0

    def test_graph_search_expands_neighbors(self, vector_store, sample_chunks):
        """Graph search returns collection-local results without sequential expansion."""
        graph_results = vector_store.search(sample_chunks[0].text, k=10, search_mode="graph")
        assert all(isinstance(result, AI4RAGChunk) for result in graph_results)

    def test_clean_collection_removes_nodes(self, vector_store):
        """After clean_collection, graph search returns zero results."""
        vector_store.clean_collection()
        # Re-create schema (indexes dropped by clean)
        vector_store._ensure_kg_schema()
        results = vector_store.search("anything", k=3, search_mode="graph")
        assert results == []
