# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""The stateless Responses settings supported by a single synchronous evaluation."""

from jsonschema import Draft202012Validator

from ai4rag.search_space.src.json_pointer import child_path
from ai4rag.utils.network import validate_endpoint_url


def _object(properties: dict, *required: str) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


_STRING = {"type": "string", "minLength": 1}
_POSITIVE = {"type": "integer", "minimum": 1}
_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
_STRINGS = _array(_STRING)
_WEB = ["web_search", "web_search_preview", "web_search_2025_08_26", "web_search_preview_2025_03_11"]
_TOOL_TYPES = ["file_search", "mcp", *_WEB]
_FILE_SEARCH = _object(
    {
        "type": {"const": "file_search"},
        "vector_store_ids": {**_STRINGS, "minItems": 1},
        "max_num_results": {**_POSITIVE, "maximum": 50},
        "filters": {"$ref": "#/$defs/filter"},
        "ranking_options": _object(
            {
                "ranker": _STRING,
                "score_threshold": _UNIT,
                "hybrid_search": _object(
                    {"embedding_weight": _UNIT, "text_weight": _UNIT}, "embedding_weight", "text_weight"
                ),
            }
        ),
    },
    "type",
    "vector_store_ids",
)
_FILTER = {
    "oneOf": [
        _object(
            {
                "type": {"enum": ["eq", "ne", "gt", "gte", "lt", "lte", "in", "nin"]},
                "key": _STRING,
                "value": {"type": ["number", "boolean", "string", "array"]},
            },
            "type",
            "key",
            "value",
        ),
        _object({"type": {"enum": ["and", "or"]}, "filters": _array({"$ref": "#/$defs/filter"})}, "type", "filters"),
    ]
}
_WEB_SEARCH = _object(
    {
        "type": {"enum": _WEB},
        "search_context_size": {"enum": ["low", "medium", "high"]},
        "filters": _object({"allowed_domains": _STRINGS}),
        "user_location": _object(
            {"type": {"const": "approximate"}, **dict.fromkeys(("country", "city", "region", "timezone"), _STRING)}
        ),
    },
    "type",
)
_MCP = _object(
    {
        "type": {"const": "mcp"},
        "server_label": _STRING,
        "server_url": _STRING,
        "server_description": _STRING,
        "allowed_tools": {"oneOf": [_STRINGS, _object({"tool_names": _STRINGS, "read_only": {"type": "boolean"}})]},
        "require_approval": {"const": "never"},
    },
    "type",
    "server_url",
    "server_label",
    "require_approval",
)

_REQUEST = _object(
    {
        "model": _STRING,
        "instructions": {"type": "string"},
        "max_output_tokens": _POSITIVE,
        "max_tool_calls": _POSITIVE,
        "temperature": {"type": "number", "minimum": 0, "maximum": 2},
        "top_p": _UNIT,
        "parallel_tool_calls": {"type": "boolean"},
        "truncation": {"enum": ["auto", "disabled"]},
        "reasoning": _object(
            {
                "effort": {"enum": ["none", "minimal", "low", "medium", "high", "xhigh"]},
                "summary": {"enum": ["auto", "concise", "detailed"]},
            }
        ),
        "text": _object(
            {"verbosity": {"enum": ["low", "medium", "high"]}, "format": _object({"type": {"const": "text"}}, "type")}
        ),
        "tools": _array({"type": "object", "properties": {"type": {"enum": _TOOL_TYPES}}, "required": ["type"]}),
        "include": _array({"enum": ["file_search_call.results", "web_search_call.action.sources"]}),
        "tool_choice": {
            "oneOf": [
                {"enum": ["none", "auto", "required"]},
                _object({"type": {"enum": ["file_search", *_WEB]}}, "type"),
                _object({"type": {"const": "mcp"}, "server_label": _STRING, "name": _STRING}, "type", "server_label"),
            ]
        },
    }
)


def _validate(value: dict, schema: dict, path: str) -> None:
    validator = Draft202012Validator({**schema, "$defs": {"filter": _FILTER}})
    error = next(validator.iter_errors(value), None)
    if error is not None:
        for token in error.absolute_path:
            path = child_path(path, token)
        if error.validator == "additionalProperties":
            path = child_path(path, next(k for k in error.instance if k not in error.schema["properties"]))
        if error.validator == "required":
            path = child_path(path, next(k for k in error.validator_value if k not in error.instance))
        raise ValueError(f"{path}: invalid or unsupported Responses setting ({error.validator}).")


def validate_responses(request: dict) -> None:
    """Check supported request fields and server-executed tools before inference."""
    _validate(request, _REQUEST, "/request")
    for i, tool in enumerate(request.get("tools", [])):
        path = f"/request/tools/{i}"
        schema = {"mcp": _MCP, "file_search": _FILE_SEARCH}.get(tool["type"], _WEB_SEARCH)
        _validate(tool, schema, path)
        if tool["type"] == "mcp":
            validate_endpoint_url(tool["server_url"], path + "/server_url")
