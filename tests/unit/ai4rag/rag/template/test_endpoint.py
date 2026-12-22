# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import json
import logging

import httpx
import pytest

from ai4rag.rag.template import create_endpoint_template
from ai4rag.rag.template.endpoint import EndpointAuthorizationError, EndpointError, EndpointResult


def message(text="answer", phase=None):
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": t} for t in [text, "!"]],
    }


def response(*items):
    return {"object": "response", "status": "completed", "output": items}


def file_call(hits):
    return {"type": "file_search_call", "status": "completed", "results": hits}


RESPONSES = {
    "protocol": "responses",
    "request": {
        "model": "secret-candidate",
        "tools": [{"type": "file_search", "vector_store_ids": ["docs"]}],
        "include": ["file_search_call.results"],
    },
}
MAPPED = {
    "protocol": "http_json",
    "request": {"q": "placeholder", "k": 1},
    "mapping": {"question": "/q", "answer": "/a", "contexts": {"path": "/result/p", "text": ""}},
}


@pytest.fixture
def serve(monkeypatch):
    calls = []

    def setup(content, status=200):
        def handle(request):
            calls.append(request)
            return httpx.Response(status, json=content, headers={"Location": "https://elsewhere.example/"})

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda self, url: transport)
        return calls

    return setup


@pytest.mark.parametrize("suffix,expected", [("", "/v1"), ("/v1/", "/v1"), ("/v2", "/v2")])
@pytest.mark.parametrize("key", [None, "connection-token"])
def test_responses_wire_and_final(serve, monkeypatch, caplog, suffix, expected, key):
    for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_PROJECT_ID", "OPENAI_ORG_ID"):
        monkeypatch.setenv(name, "ambient-secret")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "Authorization: Bearer ambient-secret\nX-Secret: ambient-secret\nHost: alternate.example",
    )
    base = "https://rag.example/gateway"
    calls = serve(
        response(
            message("intermediate"),
            file_call([{"text": "first"}, {"text": " "}]),
            message("comment", "commentary"),
            file_call([{"text": "second"}]),
            message("final", "final_answer"),
            message("comment", "commentary"),
        )
    )
    with (
        caplog.at_level(logging.DEBUG),
        create_endpoint_template(RESPONSES, endpoint_url=base + suffix, api_key=key) as client,
    ):
        result = client.generate("question")
    assert result == EndpointResult("final!", ["first", "second"])
    assert len(calls) == 1
    sent = calls[0]
    assert sent.method == "POST" and str(sent.url) == base + expected + "/responses"
    assert sent.headers.get("Authorization") == (f"Bearer {key}" if key else None)
    assert sent.headers["host"] == "rag.example"
    assert "X-Secret" not in sent.headers and "OpenAI-Project" not in sent.headers
    assert json.loads(sent.content) == RESPONSES["request"] | {"input": "question", "stream": False, "store": False}
    assert "ambient-secret" not in caplog.text and "secret-candidate" not in caplog.text


@pytest.mark.parametrize(
    "items,contexts",
    [
        ([message("answer")], None),
        ([file_call([]), message()], []),
        (
            [
                {
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "sources": [{"url": "https://source"}]},
                },
                message(),
            ],
            None,
        ),
        ([{"type": "mcp_call", "status": "completed"}, message()], None),
    ],
)
def test_responses_passage_availability(serve, items, contexts):
    serve(response(*items))
    with create_endpoint_template(RESPONSES, endpoint_url="https://rag") as client:
        assert client.generate("Q").contexts == contexts


@pytest.mark.parametrize(
    "payload",
    [
        response(message(phase="commentary")),
        response(message() | {"status": "incomplete"}),
        response(message(), {"type": "function_call"}),
        response({"type": "mcp_approval_request"}, message()),
        response(message() | {"content": [{"type": "refusal", "refusal": "denied"}]}),
        response(message()) | {"status": "incomplete"},
        response(message()) | {"object": "other"},
    ],
)
def test_invalid_responses(serve, payload):
    serve(payload)
    with create_endpoint_template(RESPONSES, endpoint_url="https://rag") as client, pytest.raises(EndpointError):
        client.generate("Q")


@pytest.mark.parametrize("config", [RESPONSES, MAPPED])
@pytest.mark.parametrize("status", [201, 204, 301, 401, 403, 429, 500])
def test_status_no_retries_or_redirects(serve, config, status):
    calls = serve({"message": "private provider body"}, status)
    error = EndpointAuthorizationError if status in (401, 403) else EndpointError
    with create_endpoint_template(config, endpoint_url="https://rag") as client, pytest.raises(error) as caught:
        client.generate("Q")
    assert len(calls) == 1 and str(status) in str(caught.value) and "private provider body" not in str(caught.value)


@pytest.mark.parametrize(
    "extra,contexts",
    [
        ({}, None),
        ({"result": {}}, None),
        ({"result": {"p": []}}, []),
        ({"result": {"p": ["two", "one"]}}, ["two", "one"]),
    ],
)
def test_mapped_candidate_and_replay(serve, extra, contexts):
    calls = serve({"a": "answer", **extra})
    with create_endpoint_template(MAPPED, endpoint_url="https://rag/predict?region=eu", api_key="selected") as client:
        assert client.generate("Q", request={"k": 3, "q": "placeholder"}) == EndpointResult("answer", contexts)
        assert client.generate("R").answer == "answer"
    assert [(str(r.url), r.headers["Authorization"]) for r in calls] == [
        ("https://rag/predict?region=eu", "Bearer selected")
    ] * 2
    assert [json.loads(r.content) for r in calls] == [{"k": 3, "q": "Q"}, {"k": 1, "q": "R"}]


@pytest.mark.parametrize(
    "payload",
    [{"a": " "}, {}, {"a": "ok", "result": {"p": None}}, {"a": "ok", "result": []}, {"a": "ok", "result": {"p": [{}]}}],
)
def test_malformed_mapped_payload(serve, payload):
    serve(payload)
    with create_endpoint_template(MAPPED, endpoint_url="https://rag") as client, pytest.raises(EndpointError):
        client.generate("Q")


@pytest.mark.parametrize(
    "url", ["http://rag.svc.cluster.local/search", "https://user:secret@rag", "https://rag/p?token=secret"]
)
def test_untrusted_url(url):
    with pytest.raises(ValueError) as exc:
        create_endpoint_template(MAPPED, endpoint_url=url)
    assert "secret" not in str(exc.value)


def test_candidate_cannot_change_frozen_fields(serve):
    calls = serve({})
    with create_endpoint_template(MAPPED, endpoint_url="https://rag") as client:
        for req in (
            {"q": "new", "k": 1},
            {"q": "placeholder", "k": False},
            {"q": "placeholder"},
            {"q": "", "api_key": None},
        ):
            with pytest.raises(ValueError):
                client.generate("Q", request=req)
    assert not calls


def test_final_commentary_cannot_promote_an_intermediate_answer(serve):
    serve(response(message("intermediate"), message("commentary", "commentary")))
    with create_endpoint_template(RESPONSES, endpoint_url="https://rag") as client, pytest.raises(EndpointError):
        client.generate("Q")


def test_reject_invalid_json_and_transport_failure(monkeypatch):
    for content in (b'{"a":"answer","extra":NaN}', b"private invalid body"):
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=content))
        monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda self, url: transport)
        with (
            create_endpoint_template(MAPPED, endpoint_url="https://rag") as client,
            pytest.raises(EndpointError) as exc,
        ):
            client.generate("Q")
        assert "private" not in str(exc.value)

    def fail(_):
        raise httpx.ConnectTimeout("private connection details")

    transport = httpx.MockTransport(fail)
    with create_endpoint_template(MAPPED, endpoint_url="https://rag") as client, pytest.raises(EndpointError) as exc:
        client.generate("Q")
    assert "private" not in str(exc.value)
