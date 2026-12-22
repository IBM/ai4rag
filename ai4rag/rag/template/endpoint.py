# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Single-question inference against an existing RAG deployment."""

import logging
import re
from abc import ABC, abstractmethod
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
from openai import APIError, APIStatusError, Omit, OpenAI

from ai4rag.search_space.src.endpoint_config import (
    has_passages,
    validate_endpoint_config,
    validate_override,
)
from ai4rag.search_space.src.json_pointer import MissingTarget, child_path, replace, resolve
from ai4rag.utils.network import mounted_tls_context, validate_endpoint_url

# The SDK logs the full request options and response headers at DEBUG. Suppress
# those records only while this thread/task is submitting benchmark requests.
_endpoint_request = ContextVar("endpoint_request", default=False)
logging.getLogger("openai._base_client").addFilter(lambda _record: not _endpoint_request.get())


class EndpointError(Exception):
    """An endpoint attempt failed. Its message is safe to persist."""


class EndpointAuthorizationError(EndpointError):
    """The selected Connection cannot access the endpoint."""


@dataclass(frozen=True)
class EndpointResult:
    """Final answer and ordered passages. None means evidence was unavailable."""

    answer: str
    contexts: list[str] | None = None


def _check_status(status: int) -> None:
    if status in (401, 403):
        raise EndpointAuthorizationError(f"Endpoint authorization failed (HTTP {status}).") from None
    if status != 200:
        raise EndpointError(f"Expected HTTP 200, received HTTP {status}.") from None


def _check_candidate(config: dict, original: Any, selected: Any, path: str = "") -> None:
    """Only allow scalar replacements at tunable paths, including for direct callers."""
    if isinstance(original, dict) and isinstance(selected, dict) and original.keys() == selected.keys():
        for key, item in original.items():
            _check_candidate(config, item, selected[key], child_path(path, key))
    elif isinstance(original, list) and isinstance(selected, list) and len(original) == len(selected):
        for index, (left, right) in enumerate(zip(original, selected)):
            _check_candidate(config, left, right, child_path(path, index))
    elif type(original) is type(selected) and original == selected:
        return
    elif (type(original) in (int, float) and type(selected) in (int, float)) or (
        type(original) is type(selected) and isinstance(original, (str, bool))
    ):
        validate_override(config, path)
    else:
        raise ValueError(f"{path}: candidates must preserve request structure and JSON types.")


class EndpointTemplate(ABC):
    """Reusable, synchronous HTTPS client for evaluation and replay."""

    protocol: str

    def __init__(self, endpoint_config: dict, *, endpoint_url: str, api_key: str | None = None) -> None:
        validate_endpoint_config(endpoint_config)
        if endpoint_config["protocol"] != self.protocol:
            raise ValueError("/protocol: template protocol mismatch.")
        validate_endpoint_url(endpoint_url, "endpoint_url")
        if self.protocol == "responses" and urlsplit(endpoint_url).query:
            raise ValueError("endpoint_url: Responses base URLs cannot contain a query.")
        if api_key and (
            not isinstance(api_key, str)
            or not api_key.isascii()
            or not api_key.isprintable()
            or any(c.isspace() for c in api_key)
        ):
            raise ValueError("api_key: expected a raw bearer token.")
        self._config = deepcopy(endpoint_config)
        self._url = endpoint_url
        self._http = httpx.Client(
            timeout=60,
            follow_redirects=False,
            verify=mounted_tls_context() or True,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release pooled HTTPS connections."""
        self._http.close()

    def generate(self, question: str, *, request: dict | None = None) -> EndpointResult:
        """Generate a single answer with the base or selected candidate request.

        Parameters
        ----------
        question : str
            Nonblank question sent to the endpoint.
        request : dict | None
            Complete effective request before question injection.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a nonblank question.")
        base = self._config["request"]
        if request is not None:
            validate_endpoint_config(self._config | {"request": request})
            _check_candidate(self._config, base, request)
        body = deepcopy(base if request is None else request)
        token = _endpoint_request.set(True)
        try:
            return self._generate(question, body)
        except APIStatusError as exc:
            _check_status(exc.status_code)
            raise EndpointError("Invalid Responses payload.") from None
        except (httpx.HTTPError, APIError):
            raise EndpointError("Endpoint request failed.") from None
        except (ValueError, AttributeError, KeyError, IndexError, TypeError):
            raise EndpointError("Invalid endpoint response contract.") from None
        finally:
            # An endpoint must not carry session cookies into the next benchmark row.
            self._http.cookies.clear()
            _endpoint_request.reset(token)

    @abstractmethod
    def _generate(self, question: str, body: dict) -> EndpointResult:
        """Send a private copy of the effective request."""


def _invalid_json_constant(_value: str) -> None:
    raise EndpointError("Endpoint returned invalid JSON.")


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EndpointError(f"{path}: expected nonblank text.")
    return value


class CustomRAGTemplate(EndpointTemplate):
    """POST JSON to the configured operation and extract mapped answer and passages."""

    protocol = "http_json"

    def _generate(self, question: str, body: dict) -> EndpointResult:
        mapping = self._config["mapping"]
        replace(body, mapping["question"], question)
        response = self._http.post(self._url, json=body)
        _check_status(response.status_code)
        payload = response.json(parse_constant=_invalid_json_constant)
        answer = _text(_mapped(payload, mapping["answer"]), mapping["answer"])
        contexts = None
        if "contexts" in mapping:
            path = mapping["contexts"]["path"]
            try:
                items = resolve(payload, path)
            except MissingTarget:
                return EndpointResult(answer)
            except ValueError:
                raise EndpointError(f"{path}: invalid passage array path.") from None
            if not isinstance(items, list):
                raise EndpointError(f"{path}: expected a passage array.")
            text = mapping["contexts"]["text"]
            contexts = [_text(_mapped(item, text), path) for item in items]
        return EndpointResult(answer, contexts)


def _mapped(item: Any, path: str) -> Any:
    try:
        return resolve(item, path)
    except ValueError:
        raise EndpointError(f"{path}: response target unavailable.") from None


class _ConnectionClient(OpenAI):
    @property
    def default_headers(self) -> dict[str, str]:
        # OPENAI_CUSTOM_HEADERS, organization and project can all be ambient.
        return {"Accept": "application/json", "Content-Type": "application/json"}


class ResponsesRAGTemplate(EndpointTemplate):
    """Use synchronous Responses create with Connection-scoped authentication."""

    protocol = "responses"

    def __init__(self, endpoint_config: dict, *, endpoint_url: str, api_key: str | None = None) -> None:
        super().__init__(endpoint_config, endpoint_url=endpoint_url, api_key=api_key)
        base_url = endpoint_url.rstrip("/")
        if not re.search(r"/v[0-9]+$", base_url):
            base_url += "/v1"
        self._sdk = _ConnectionClient(
            api_key=api_key or "",
            admin_api_key="",
            base_url=base_url,
            http_client=self._http,
            max_retries=0,
            timeout=60,
        )
        self._headers = {} if api_key else {"Authorization": Omit()}

    def _generate(self, question: str, body: dict) -> EndpointResult:
        raw = self._sdk.responses.with_raw_response.create(
            input=question, stream=False, store=False, extra_headers=self._headers, extra_body=body
        )
        _check_status(raw.status_code)
        response = raw.parse()
        if response.object != "response" or response.status != "completed":
            raise EndpointError("Expected a completed Responses object.")
        messages = []
        passages = None
        for item in response.output:
            if item.type == "message":
                if item.role == "assistant":
                    messages.append(item)
            elif item.type == "file_search_call" and item.status == "completed":
                if has_passages(self._config) and item.results is not None:
                    if passages is None:
                        passages = []
                    passages.extend(hit.text for hit in item.results if isinstance(hit.text, str) and hit.text.strip())
            elif item.type == "reasoning":
                continue
            elif (
                item.type not in {"web_search_call", "mcp_call", "mcp_list_tools"}
                or getattr(item, "status", None) not in (None, "completed")
                or getattr(item, "error", None)
            ):
                raise EndpointError("Responses output requires client action or contains an unfinished tool call.")
        finals = [item for item in messages if item.phase == "final_answer"]
        if not messages:
            raise EndpointError("Missing final assistant message.")
        message = (finals or messages)[-1]
        if message.phase not in (None, "final_answer") or message.status != "completed":
            raise EndpointError("Missing completed final assistant message.")
        answer = "".join(block.text for block in message.content if block.type == "output_text")
        return EndpointResult(_text(answer, "output"), passages)


def create_endpoint_template(
    endpoint_config: dict, *, endpoint_url: str, api_key: str | None = None
) -> EndpointTemplate:
    """Open a reusable endpoint client for a benchmark or saved pattern.

    Parameters
    ----------
    endpoint_config : dict
        Protocol, saved request, and optional mapping and name.
    endpoint_url : str
        Selected Connection's HTTPS base URL or exact HTTP JSON operation.
    api_key : str | None
        Optional bearer credential from the same Connection.
    """
    if not isinstance(endpoint_config, dict):
        raise ValueError("endpoint_config: expected an object.")
    cls = ResponsesRAGTemplate if endpoint_config.get("protocol") == "responses" else CustomRAGTemplate
    return cls(endpoint_config, endpoint_url=endpoint_url, api_key=api_key)
