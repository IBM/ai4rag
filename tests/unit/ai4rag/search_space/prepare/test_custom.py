# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import json

import pytest

from ai4rag.search_space.prepare import prepare_custom_search_space, prepare_responses_search_space
from ai4rag.search_space.src.custom_search_space import CustomSearchSpace


@pytest.fixture
def config():
    return {
        "protocol": "http_json",
        "request": {"query": "", "a/b~": [1, True], "mode": "mixed"},
        "mapping": {"question": "/query", "answer": "/answer"},
    }


def test_grouped_candidates_report_and_isolation(config):
    ptr = "/a~1b~0/0"
    groups = [{ptr: {"min": 0.1, "max": 0.3, "step": 0.1}}, {"/mode": ["first", "mixed"]}, {}, {ptr: 0.2}]
    space = prepare_custom_search_space(config, {"candidate_sets": groups})
    restored = CustomSearchSpace.from_dict(json.loads(json.dumps(space.to_dict())))
    assert restored.combinations == [
        {ptr: 0.1, "/mode": "mixed"},
        {ptr: 0.2, "/mode": "mixed"},
        {ptr: 0.3, "/mode": "mixed"},
        {ptr: 1, "/mode": "first"},
        {ptr: 1, "/mode": "mixed"},
    ]
    assert restored.baseline == restored.combinations[-1]
    assert space.max_combinations == 5
    config["request"]["mode"] = "changed"
    groups.clear()
    restored.build_request(restored.baseline)["a/b~"].clear()
    assert space.build_request(space.baseline) == restored.endpoint_config["request"]
    assert prepare_custom_search_space(config, {"candidate_sets": [{}]}).combinations == [{}]


def test_eight_responses_candidates():
    request = {
        "model": "rag",
        "max_output_tokens": 800,
        "tools": [{"type": "file_search", "vector_store_ids": ["docs"], "max_num_results": 5}],
    }
    limit = "/max_output_tokens"
    count = "/tools/0/max_num_results"
    space = prepare_responses_search_space(
        {"request": request, "protocol": "responses"},
        {
            "candidate_sets": [
                {count: [3, 5], limit: 500},
                {count: {"min": 10, "max": 20, "step": 5}, limit: [1000, 2000]},
            ]
        },
    )
    assert [(row[limit], row[count]) for row in space.combinations] == [
        (500, 3),
        (500, 5),
        (1000, 10),
        (1000, 15),
        (1000, 20),
        (2000, 10),
        (2000, 15),
        (2000, 20),
    ]
    assert space.baseline is None


@pytest.mark.parametrize(
    "group",
    [
        {"/a~1b~0/0": True},
        {"/a~1b~0/1": 1},
        {"/mode": []},
        {"/mode": None},
        {"/query": "secret-value"},
        {"/a~1b~0/00": 1},
        {"/missing": 0},
        {"/a~2b": 2},
        {"/a~1b~0": 1},
        {"/mode": float("nan")},
        {"/a~1b~0/0": {"min": 2, "max": 1, "step": 1}},
        {"/a~1b~0/0": {"min": 0, "max": 1, "step": 0}},
        {"/a~1b~0/0": {"min": True, "max": 1, "step": 1}},
        {"/mode": ["https://user:secret-value@rag/path"]},
        {"/mode": "https://rag/path?X-Amz-Signature=secret-value"},
    ],
)
def test_invalid_overrides(config, group):
    with pytest.raises(ValueError) as exc:
        prepare_custom_search_space(config, {"candidate_sets": [group]})
    assert "secret-value" not in str(exc.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("authorization", None),
        ("headers", {}),
        ("server_url", "https://user:secret-value@rag"),
        ("extra_headers", {"k": "secret-value"}),
        ("require_approval", "always"),
    ],
)
def test_mcp_rejects_credentials_and_approval(field, value):
    tool = {"type": "mcp", "server_url": "https://rag/search", "require_approval": "never", "server_label": "rag"}
    config = {"protocol": "responses", "request": {"tools": [tool]}}
    assert prepare_responses_search_space(config, {"candidate_sets": [{}]}).max_combinations == 1
    tool[field] = value
    with pytest.raises(ValueError) as exc:
        prepare_responses_search_space(config, {"candidate_sets": [{}]})
    assert field in str(exc.value) and "secret-value" not in str(exc.value)


@pytest.mark.parametrize(
    "ptr", ["/tools/0/type", "/tools/0/vector_store_ids/0", "/tools/0/filters/value", "/tool_choice/type", "/include/0"]
)
def test_frozen_fields(ptr):
    config = {
        "protocol": "responses",
        "request": {
            "tools": [
                {
                    "type": "file_search",
                    "vector_store_ids": ["db"],
                    "filters": {"type": "eq", "key": "org", "value": "us"},
                }
            ],
            "tool_choice": {"type": "file_search"},
            "include": ["file_search_call.results"],
        },
    }
    with pytest.raises(ValueError, match="fixed"):
        prepare_responses_search_space(config, {"candidate_sets": [{ptr: "other"}]})


@pytest.mark.parametrize(
    "field",
    [
        "input",
        "stream",
        "store",
        "background",
        "previous_response_id",
        "conversation",
        "extra_query",
        "extra_body",
        "timeout",
    ],
)
def test_reserved_fields(field):
    with pytest.raises(ValueError, match=field):
        prepare_responses_search_space(
            {"protocol": "responses", "request": {field: "secret-value"}}, {"candidate_sets": [{}]}
        )


def test_protocol_and_group_requirements(config):
    for value in ([], [1], None, {}):
        with pytest.raises(ValueError):
            prepare_custom_search_space(config, {"candidate_sets": value})
    with pytest.raises(ValueError):
        prepare_responses_search_space(config, {})
    with pytest.raises(ValueError):
        prepare_custom_search_space(config | {"protocol": "responses"}, {})
    with pytest.raises(ValueError, match="mapping"):
        prepare_responses_search_space(config | {"protocol": "responses"}, {"candidate_sets": [{}]})
    with pytest.raises(ValueError, match="mapping"):
        prepare_custom_search_space({"protocol": "http_json", "request": {}}, {"candidate_sets": [{}]})


def test_baseline_does_not_mask_invalid_group_target(config):
    with pytest.raises(ValueError, match="target must be"):
        prepare_custom_search_space(config, {"candidate_sets": [{}, {"/a~1b~0": 1}]})
