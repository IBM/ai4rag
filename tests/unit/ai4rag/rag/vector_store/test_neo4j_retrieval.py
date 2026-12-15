# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import pytest

from ai4rag.rag.vector_store.neo4j import Neo4jGraphRetrievalConfig


class TestNeo4jGraphRetrievalConfig:
    """Tests for Neo4j graph-search configuration."""

    def test_defaults_serialize_to_search_kwargs(self):
        config = Neo4jGraphRetrievalConfig()

        assert config.to_search_kwargs() == {
            "graph_semantic_weight": 0.8,
            "include_entity_neighbors": True,
            "entity_neighbor_limit": 5,
            "entity_pivot_limit": 3,
            "entity_relationship_hops": 1,
            "relationship_neighbor_limit": 5,
        }
        assert "route_k" in Neo4jGraphRetrievalConfig.keys()
        assert "graph_route_k" in Neo4jGraphRetrievalConfig.keys()
        assert "graph_semantic_weight" in Neo4jGraphRetrievalConfig.keys()

    def test_from_mapping_accepts_partial_overrides(self):
        config = Neo4jGraphRetrievalConfig.from_mapping({"entity_pivot_limit": 3, "route_k": 20})

        assert config.entity_pivot_limit == 3
        assert config.to_search_kwargs()["graph_route_k"] == 20
        assert config.relationship_neighbor_limit == 5

    def test_accepts_graph_route_k_directly(self):
        config = Neo4jGraphRetrievalConfig.from_mapping({"graph_route_k": 30, "graph_semantic_weight": 0.7})

        assert config.to_search_kwargs()["graph_route_k"] == 30
        assert config.to_search_kwargs()["graph_semantic_weight"] == 0.7

    def test_from_mapping_rejects_unknown_setting(self):
        with pytest.raises(ValueError, match="Unsupported Neo4j graph retrieval settings"):
            Neo4jGraphRetrievalConfig.from_mapping({"unknown": 1})

    def test_rejects_non_positive_route_k(self):
        with pytest.raises(ValueError, match="route_k"):
            Neo4jGraphRetrievalConfig(route_k=0)

    def test_rejects_conflicting_route_k_names(self):
        with pytest.raises(ValueError, match="not both"):
            Neo4jGraphRetrievalConfig(route_k=10, graph_route_k=20)

    @pytest.mark.parametrize("value", [-0.1, 1.1, "0.8", True])
    def test_rejects_invalid_semantic_weight(self, value):
        with pytest.raises(ValueError, match="graph_semantic_weight"):
            Neo4jGraphRetrievalConfig(graph_semantic_weight=value)
