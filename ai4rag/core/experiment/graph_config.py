# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Resolve Neo4j graph RAG settings for experiment execution."""

import warnings
from collections.abc import Mapping
from typing import Any

from ai4rag.rag.vector_store.neo4j import Neo4jGraphRetrievalConfig
from ai4rag.rag.vector_store.neo4j_utils import _validate_kg_extraction_config
from ai4rag.search_space.src.search_space import AI4RAGSearchSpace
from ai4rag.utils.constants import AI4RAGParamNames


def _resolve_retrieval_config(
    options: Mapping[str, Any] | Neo4jGraphRetrievalConfig | None,
) -> tuple[Neo4jGraphRetrievalConfig, set[str]]:
    """Resolve retrieval defaults and track which settings the user supplied."""
    if options is None:
        return Neo4jGraphRetrievalConfig(), set()
    if isinstance(options, Neo4jGraphRetrievalConfig):
        return options, set(Neo4jGraphRetrievalConfig.keys())
    if isinstance(options, Mapping):
        return Neo4jGraphRetrievalConfig.from_mapping(options), set(options)
    raise TypeError("graph_rag_config.retrieval must be a dictionary, Neo4jGraphRetrievalConfig, or None.")


def _apply_retrieval_defaults(
    search_space: AI4RAGSearchSpace,
    retrieval_config: Neo4jGraphRetrievalConfig,
    configured_keys: set[str],
) -> AI4RAGSearchSpace:
    """Fix configured default dimensions while retaining explicit search dimensions."""
    settings = retrieval_config.to_search_kwargs()
    overrides = {
        name: settings[name]
        for name in (
            AI4RAGParamNames.ROUTE_K,
            AI4RAGParamNames.GRAPH_SEMANTIC_WEIGHT,
            AI4RAGParamNames.ENTITY_PIVOT_LIMIT,
        )
        if name in configured_keys and name in settings
    }
    return search_space._with_overridden_defaults(overrides)  # pylint: disable=protected-access


def _resolve_graph_rag_config(
    graph_rag_config: dict[str, Any] | None,
    kwargs: dict[str, Any],
    provider: str,
    search_space: AI4RAGSearchSpace,
) -> tuple[dict[str, Any], Neo4jGraphRetrievalConfig | None, AI4RAGSearchSpace]:
    """Validate experiment graph options and resolve retrieval search defaults."""
    if graph_rag_config is not None and not isinstance(graph_rag_config, dict):
        raise TypeError("graph_rag_config must be a dictionary or None.")
    if graph_rag_config is not None and provider != "neo4j":
        raise ValueError("graph_rag_config is only supported for Neo4j experiments.")
    legacy_options = {"kg_extraction_config": "extraction", "graph_retrieval_config": "retrieval"}
    if graph_rag_config is not None and any(name in kwargs for name in legacy_options):
        raise TypeError("Use graph_rag_config or legacy graph configuration arguments, not both.")
    config = dict(graph_rag_config or {})
    for name, section in legacy_options.items():
        if name in kwargs:
            warnings.warn(
                f"{name} is deprecated; use graph_rag_config['{section}'].",
                DeprecationWarning,
                stacklevel=3,
            )
            value = kwargs.pop(name)
            if value is not None:
                config[section] = value
    unknown = config.keys() - {"extraction", "retrieval"}
    if unknown:
        raise ValueError(f"Unsupported graph_rag_config options: {sorted(map(str, unknown))}.")
    if provider != "neo4j":
        if "retrieval" in config:
            _resolve_retrieval_config(config["retrieval"])
        return config, None, search_space
    extraction_options = config.get("extraction")
    if extraction_options is not None and not isinstance(extraction_options, dict):
        raise TypeError("graph_rag_config.extraction must be a dictionary or None.")
    _validate_kg_extraction_config(extraction_options)
    retrieval_config, configured_keys = _resolve_retrieval_config(config.get("retrieval"))
    search_space = _apply_retrieval_defaults(search_space, retrieval_config, configured_keys)
    return config, retrieval_config, search_space
