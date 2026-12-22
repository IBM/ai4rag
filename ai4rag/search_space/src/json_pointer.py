# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""RFC 6901 access to parsed JSON values."""

import re
from typing import Any


class MissingTarget(ValueError):
    """A valid pointer selected a missing member or array item."""


def tokens(pointer: str) -> list[str]:
    """Decode a JSON Pointer, including the empty root pointer."""
    if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")) or re.search(r"~(?![01])", pointer):
        raise ValueError("Expected an RFC 6901 JSON Pointer.")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]


def child_path(pointer: str, key: str | int) -> str:
    """Append an escaped member name to a pointer."""
    return pointer + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _key(container: Any, token: str, pointer: str) -> str | int:
    if isinstance(container, list):
        if not re.fullmatch("0|[1-9][0-9]*", token):
            raise ValueError(f"{pointer}: invalid array index.")
        return int(token)
    if not isinstance(container, dict):
        raise ValueError(f"{pointer}: expected an object or array.")
    return token


def resolve(document: Any, pointer: str) -> Any:
    """Read a value relative to the document root."""
    for token in tokens(pointer):
        try:
            document = document[_key(document, token, pointer)]
        except (KeyError, IndexError):
            raise MissingTarget(f"{pointer}: target is absent.") from None
    return document


def replace(document: dict, pointer: str, value: Any) -> None:
    """Replace an existing, previously validated non-root member in a private copy."""
    parent = resolve(document, pointer.rpartition("/")[0])
    parent[_key(parent, tokens(pointer)[-1], pointer)] = value
