# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Graph schema, extraction taxonomy, and prompt-contract definitions."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from neo4j_graphrag.components.types import LexicalGraphConfig


class Neo4jGraphSchema:
    """Names used by ai4rag's persistent Neo4j graph schema."""

    DOCUMENT_LABEL = "Document"
    CHUNK_LABEL = "Chunk"
    ENTITY_LABEL = "__Entity__"

    CONTAINS_RELATIONSHIP = "CONTAINS"
    FROM_CHUNK_RELATIONSHIP = "FROM_CHUNK"

    ID = "id"
    TEXT = "text"
    EMBEDDING = "embedding"
    DOCUMENT_ID = "document_id"
    SEQUENCE_NUMBER = "sequence_number"
    METADATA = "metadata"
    COLLECTION = "collection"
    SOURCE = "source"
    KG_COLLECTIONS = "ai4rag_kg_collections"
    ENTITY_KEY = "ai4rag_entity_key"


_SCHEMA = Neo4jGraphSchema


# Small caps keep a single extraction response well inside the completion
# budget, so a dense chunk cannot spend it all on entities and truncate the JSON.
KG_MAX_ENTITIES_PER_CHUNK = 5
KG_MAX_RELATIONSHIPS_PER_CHUNK = 5
# Descriptions are optional and only used when the selected schema requires
# them; keep them to a short phrase so the JSON stays compact.
KG_MAX_DESCRIPTION_WORDS = 8
# Upper bound on an entity name in characters. The prompt asks for at most
# ``KG_MAX_DESCRIPTION_WORDS`` words; the schema bounds the raw string too so a
# verbose model cannot inflate the response past the completion budget.
KG_MAX_NAME_CHARS = 128
# Upper bound on a model-invented local node id. Extraction prompts use short
# ids (``n1``), so anything longer is runaway generation rather than data.
KG_MAX_ID_CHARS = 64


# Constrained-mode taxonomy. Both sets stay small, general, and mutually
# exclusive: every distinct node label splits entity identity in
# ``_CanonicalKGWriter._entity_key``, so a long tail costs recall instead of
# adding it. The hints below also cover opt-in names (Process, Regulation,
# Metric, Project, BELONGS_TO, ...) that users can add back through
# ``node_labels``/``relationship_types``. The defaults must not collide with
# ai4rag's own schema labels (``Document``, ``Chunk``, ``__Entity__``) or
# relationship types.
DEFAULT_KG_NODE_LABELS = (
    "Person",
    "Organization",
    "Place",
    "Event",
    "Product",
    "Technology",
    "Concept",
)
DEFAULT_KG_RELATIONSHIP_TYPES = (
    "RELATED_TO",
    "PART_OF",
    "LOCATED_IN",
    "CREATED_BY",
    "MENTIONS",
    "USES",
)
_KG_NODE_LABEL_HINTS = {
    "Person": "an individual",
    "Organization": "a company, agency, team, or institution",
    "Place": "a geographic or structural location",
    "Event": "a dated occurrence or meeting",
    "Product": "an offering, service, or artifact",
    "Technology": "a tool, framework, protocol, or platform",
    "Concept": "an idea or topic; use as the catch-all",
    "Process": "a workflow, procedure, or pipeline",
    "Regulation": "a law, policy, standard, or rule",
    "Metric": "a measurement, KPI, or score",
    "Project": "an initiative or programme",
}
_KG_RELATIONSHIP_HINTS = {
    "RELATED_TO": "fallback; use only when no other type fits",
    "PART_OF": "A is a component of B",
    "LOCATED_IN": "A is physically or logically inside B",
    "BELONGS_TO": "A is a member of the group or set B",
    "CREATED_BY": "A was created or authored by B",
    "MENTIONS": "A's text refers to B",
    "USES": "A uses B",
    "PRODUCES": "A produces or emits B",
    "REQUIRES": "A requires B",
    "DEPENDS_ON": "A cannot work without B",
    "OWNS": "A owns or is responsible for B",
    "EMPLOYS": "A employs or contains B as a member",
}
_KG_TAXONOMY_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_KG_TAXONOMY_ENTRIES = 32
_RESERVED_KG_NODE_LABELS = frozenset(
    {Neo4jGraphSchema.DOCUMENT_LABEL, Neo4jGraphSchema.CHUNK_LABEL, Neo4jGraphSchema.ENTITY_LABEL}
)
_RESERVED_KG_RELATIONSHIP_TYPES = frozenset(
    {Neo4jGraphSchema.CONTAINS_RELATIONSHIP, Neo4jGraphSchema.FROM_CHUNK_RELATIONSHIP}
)


def describe_kg_taxonomy(node_labels: Sequence[str], relationship_types: Sequence[str]) -> str:
    """Render the constrained taxonomy with usage hints for the extraction prompt.

    Hints keep overlapping types distinguishable (for example ``PART_OF`` as
    composition versus ``BELONGS_TO`` as membership), which matters because an
    inconsistent choice splits entity identity in the graph.
    """
    labels = ", ".join(
        f"{label} ({_KG_NODE_LABEL_HINTS[label]})" if label in _KG_NODE_LABEL_HINTS else label for label in node_labels
    )
    relationships = ", ".join(
        f"{name} ({_KG_RELATIONSHIP_HINTS[name]})" if name in _KG_RELATIONSHIP_HINTS else name
        for name in relationship_types
    )
    return f'Node labels: {labels}. Relationship types, read as "A TYPE B": {relationships}.'


# MaaS does not call tools on our behalf, so extraction cannot rely on
# function calling. The contract is a required JSON Schema instead: every
# field is listed in ``required`` and every object forbids extra properties,
# which lets structured-output-capable endpoints enforce the payload.
def _validate_kg_taxonomy(values: Any, *, kind: str, reserved: frozenset[str]) -> tuple[str, ...]:
    """Validate a constrained-mode node-label or relationship-type list.

    Entries must be Cypher-safe names, unique case-insensitively, and must not
    reuse a label or relationship type that ai4rag's own schema depends on.
    """
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise ValueError(f"kg_extraction_config.{kind} must be a list of names.")
    entries: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not _KG_TAXONOMY_NAME_PATTERN.match(value):
            raise ValueError(f"kg_extraction_config.{kind} entries must be Cypher-safe names: {value!r}.")
        if value in reserved:
            raise ValueError(f"kg_extraction_config.{kind} entry {value!r} is reserved by ai4rag's graph schema.")
        folded = value.casefold()
        if folded in seen:
            raise ValueError(f"kg_extraction_config.{kind} contains a duplicate entry: {value!r}.")
        seen.add(folded)
        entries.append(value)
    if not entries:
        raise ValueError(f"kg_extraction_config.{kind} must not be empty.")
    if len(entries) > _MAX_KG_TAXONOMY_ENTRIES:
        raise ValueError(f"kg_extraction_config.{kind} accepts at most {_MAX_KG_TAXONOMY_ENTRIES} entries.")
    return tuple(entries)


def _kg_name_schema(values: Sequence[str] | None) -> dict[str, Any]:
    """Return a string schema, optionally constrained to an ``enum`` of *values*."""
    schema: dict[str, Any] = {"type": "string"}
    if values:
        schema["enum"] = list(values)
    else:
        # Free extraction invents its own names; bound them so a single label or
        # relationship type cannot grow past the per-response completion budget.
        schema["maxLength"] = KG_MAX_NAME_CHARS
    return schema


def _kg_node_schema(node_labels: Sequence[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string", "maxLength": KG_MAX_ID_CHARS},
            "label": _kg_name_schema(node_labels),
            "properties": {
                "type": "object",
                "properties": {"name": {"type": "string", "maxLength": KG_MAX_NAME_CHARS}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        "required": ["id", "label", "properties"],
        "additionalProperties": False,
    }


def _kg_relationship_schema(relationship_types: Sequence[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "start_node_id": {"type": "string", "maxLength": KG_MAX_ID_CHARS},
            "end_node_id": {"type": "string", "maxLength": KG_MAX_ID_CHARS},
            "type": _kg_name_schema(relationship_types),
        },
        "required": ["start_node_id", "end_node_id", "type"],
        "additionalProperties": False,
    }


def _kg_extraction_arguments_schema(
    node_labels: Sequence[str] | None = None,
    relationship_types: Sequence[str] | None = None,
    max_entities: int | None = None,
    max_relationships: int | None = None,
) -> dict[str, Any]:
    nodes_schema: dict[str, Any] = {"type": "array", "items": _kg_node_schema(node_labels)}
    relationships_schema: dict[str, Any] = {
        "type": "array",
        "items": _kg_relationship_schema(relationship_types),
    }
    # Enforce the per-chunk caps in the schema itself, not only in the prompt:
    # unambiguous array bounds stop guided decoding from legal but unbounded
    # over-generation that otherwise exhausts the completion budget.
    if max_entities is not None:
        nodes_schema["maxItems"] = max_entities
    if max_relationships is not None:
        relationships_schema["maxItems"] = max_relationships
    return {
        "type": "object",
        "properties": {
            "chunks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "nodes": nodes_schema,
                        "relationships": relationships_schema,
                    },
                    "required": ["chunk_id", "nodes", "relationships"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["chunks"],
        "additionalProperties": False,
    }


def _kg_array_limit(config: Mapping[str, Any], key: str, default: int) -> int:
    """Return a positive integer per-chunk cap from *config*, else *default*."""
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return default
    return value


def kg_extraction_json_schema_response_format(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the strict structured-output contract for an extraction *config*.

    In constrained mode the label and relationship-type ``enum`` lists mirror
    the configured taxonomy, so a structured-output-capable endpoint rejects
    off-list values instead of inventing labels that would fragment entity
    identity. Free mode leaves both unconstrained. Both modes bound the
    ``nodes``/``relationships`` arrays so guided decoding cannot spend the whole
    completion budget on one dense chunk and truncate the JSON.
    """
    node_labels: Sequence[str] | None = None
    relationship_types: Sequence[str] | None = None
    config = config or {}
    if config.get("mode", "constrained") == "constrained":
        node_labels = tuple(config.get("node_labels", DEFAULT_KG_NODE_LABELS))
        relationship_types = tuple(config.get("relationship_types", DEFAULT_KG_RELATIONSHIP_TYPES))
        max_entities = KG_MAX_ENTITIES_PER_CHUNK
        max_relationships = KG_MAX_RELATIONSHIPS_PER_CHUNK
    else:
        max_entities = _kg_array_limit(config, "max_entities_per_chunk", KG_MAX_ENTITIES_PER_CHUNK)
        max_relationships = _kg_array_limit(config, "max_relationships_per_chunk", KG_MAX_RELATIONSHIPS_PER_CHUNK)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "kg_extraction",
            "strict": True,
            "schema": _kg_extraction_arguments_schema(node_labels, relationship_types, max_entities, max_relationships),
        },
    }


KG_EXTRACTION_JSON_OBJECT_RESPONSE_FORMAT = {"type": "json_object"}
KG_EXTRACTION_JSON_SCHEMA_RESPONSE_FORMAT = kg_extraction_json_schema_response_format()
_KG_RESPONSE_FORMATS = frozenset({"json_object", "json_schema"})

# GraphRAG's lexical nodes are temporary: _CanonicalKGWriter discards them in
# favor of the canonical nodes already stored by add_documents. Keep their
# labels distinct from entity types chosen by free extraction (e.g. Document).
_KG_LEXICAL_GRAPH_CONFIG = LexicalGraphConfig(
    document_node_label="__AI4RAG_KG_SOURCE_DOCUMENT__",
    chunk_node_label="__AI4RAG_KG_SOURCE_CHUNK__",
)
