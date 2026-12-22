# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Offline validation shared by submission, experiment preparation, and replay."""

import math
import re
from typing import Any

from ai4rag.search_space.src.json_pointer import child_path, resolve, tokens
from ai4rag.search_space.src.responses_schema import validate_responses
from ai4rag.utils.network import is_credential_field, validate_endpoint_url

_TRANSPORT_FIELDS = {"extra_headers", "extra_body", "extra_query", "timeout", "max_retries", "base_url", "http_client"}


def validate_json(value: Any, path: str) -> None:
    """Check for finite JSON data, embedded credentials, and transport options."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path}: expected string object keys.")
            field = child_path(path, key)
            if is_credential_field(key) or key.lower() in {"headers", "extra_headers"}:
                raise ValueError(f"{field}: credentials and headers are forbidden.")
            if key in _TRANSPORT_FIELDS:
                raise ValueError(f"{field}: transport options are forbidden.")
            validate_json(item, field)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_json(item, child_path(path, index))
    elif isinstance(value, str):
        for url in re.findall(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s<>\"']+", value):
            validate_endpoint_url(url, path, https=False)
        if re.search(
            r"(?i)\bbearer\s+[a-z0-9_.+/=-]+|^basic\s+[a-z0-9+/]{6,}={0,2}$|-----BEGIN (?:\w+ )?PRIVATE KEY-----", value
        ):
            raise ValueError(f"{path}: embedded credentials are forbidden.")
    elif (
        value is not None
        and not isinstance(value, (bool, int))
        and not (isinstance(value, float) and math.isfinite(value))
    ):
        raise ValueError(f"{path}: expected a finite JSON value.")


def _fields(value: Any, path: str, allowed: set[str], required: set[str]) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected an object.")
    for key in required - value.keys():
        raise ValueError(f"{child_path(path, key)}: required field.")
    for key in value.keys() - allowed:
        raise ValueError(f"{child_path(path, key)}: unsupported field.")


def validate_endpoint_config(config: dict) -> None:
    """Validate one endpoint's fixed settings without creating a client."""
    _fields(config, "", {"protocol", "request", "name", "mapping"}, {"protocol", "request"})
    if "name" in config and not isinstance(config["name"], str):
        raise ValueError("/name: expected a string.")
    body = config["request"]
    if not isinstance(body, dict):
        raise ValueError("/request: expected an object.")
    validate_json(body, "/request")
    if config["protocol"] == "responses":
        if "mapping" in config:
            raise ValueError("/mapping: forbidden for responses.")
        validate_responses(body)
    elif config["protocol"] == "http_json":
        mapping = config.get("mapping")
        _fields(mapping, "/mapping", {"question", "answer", "contexts"}, {"question", "answer"})
        if not isinstance(resolve(body, mapping["question"]), str):
            raise ValueError("/mapping/question: expected a pointer to a string.")
        tokens(mapping["answer"])
        if "contexts" in mapping:
            contexts = mapping["contexts"]
            _fields(contexts, "/mapping/contexts", {"path", "text"}, {"path", "text"})
            tokens(contexts["path"])
            tokens(contexts["text"])
    else:
        raise ValueError("/protocol: expected responses or http_json.")


def validate_override(config: dict, pointer: str) -> None:
    """Reject changes to the question, tool identities, routing, permissions, or sources."""
    if config["protocol"] == "http_json":
        allowed = pointer != config["mapping"]["question"]
    else:
        parts = tokens(pointer)
        allowed = parts[0] not in {"tools", "tool_choice", "include"} if parts else False
        if len(parts) >= 3 and parts[0] == "tools":
            allowed = parts[2:] in (
                ["max_num_results"],
                ["ranking_options", "score_threshold"],
                ["search_context_size"],
                ["ranking_options", "hybrid_search", "embedding_weight"],
                ["ranking_options", "hybrid_search", "text_weight"],
            )
    if not allowed:
        raise ValueError(f"{pointer}: field is fixed for the run.")


def has_passages(config: dict) -> bool:
    """Return whether this protocol and fixed configuration can provide passage text."""
    if config["protocol"] == "http_json":
        return "contexts" in config["mapping"]
    body = config["request"]
    return "file_search_call.results" in body.get("include", []) and any(
        tool["type"] == "file_search" for tool in body.get("tools", [])
    )
