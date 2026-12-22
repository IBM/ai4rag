# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import io
import json
from dataclasses import asdict
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest

from ai4rag.core.experiment.benchmark_data import BenchmarkData, BenchmarkDataValueError
from ai4rag.core.experiment.custom_experiment import CustomRAGExperiment
from ai4rag.core.hpo.gam_opt import GAMOptSettings
from ai4rag.evaluator.base_evaluator import BaseEvaluator
from ai4rag.evaluator.metric import Metrics
from ai4rag.evaluator.ragas_evaluator import RagasEvaluator
from ai4rag.rag.template import create_endpoint_template
from ai4rag.search_space.prepare import prepare_custom_search_space, prepare_responses_search_space
from ai4rag.utils.data.test_data_loader import TestDataLoaderError, load_test_data
from ai4rag.utils.event_handler import KFPEventHandler


class Evaluator(BaseEvaluator):
    EVALUATOR_TYPE = "unitxt"

    def __init__(self):
        self.batches = []

    def evaluate_metrics(self, evaluation_data, metrics):
        self.batches.append(([row.question_id for row in evaluation_data], list(metrics)))
        return {
            "metrics": [],
            "question_scores": [
                {
                    "question_id": row.question_id,
                    "metrics": [
                        {"name": m.name, "evaluator": m.evaluator, "value": float(row.answer)} for m in metrics
                    ],
                }
                for row in evaluation_data
            ],
        }


def benchmark(n=1):
    return pd.DataFrame(
        [
            {
                "question": "same question",
                "correct_answers": [f"reference {i}"],
                "correct_answer_document_keys": ["ignored"],
            }
            for i in range(n)
        ]
    )


MAPPED = {
    "protocol": "http_json",
    "name": "support_search",
    "request": {"query": "", "collection": "support-docs", "hybrid_search_params": {"top_k": 5, "alpha": 0.5}},
    "mapping": {
        "question": "/query",
        "answer": "/result/answer",
        "contexts": {"path": "/result/passages", "text": "/text"},
    },
}
K = "/hybrid_search_params/top_k"
URL = "https://gateway.example/endpoint"


def experiment(groups, *, n=1, objective="unitxt:answer_correctness", evaluator=None, **settings):
    space = prepare_custom_search_space(MAPPED, {"candidate_sets": groups})
    return CustomRAGExperiment(
        space,
        benchmark(n),
        endpoint_url=URL,
        optimization_metric=objective,
        optimizer_settings=GAMOptSettings(**settings),
        evaluators=[evaluator or Evaluator()],
        event_handler=KFPEventHandler(),
    )


@pytest.fixture
def endpoint(monkeypatch):
    calls = []

    def install(reply):
        def handle(request):
            body = json.loads(request.content)
            calls.append(body)
            return reply(body, len(calls))

        transport = httpx.MockTransport(handle)
        monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda self, url: transport)
        return calls

    return install


def answer(score, **fields):
    return httpx.Response(200, json={"result": {"answer": str(score), **fields}})


@pytest.mark.parametrize(
    "baseline_score,status,winner",
    [(1.0, "success", True), (0.1, "success", False), (None, "failed", False), (0.8, "success", True)],
)
def test_explicit_baseline_once_with_one_slot(endpoint, baseline_score, status, winner):
    def reply(body, _):
        if body["hybrid_search_params"]["top_k"] == 5:
            return answer(baseline_score) if baseline_score is not None else httpx.Response(500)
        return answer(0.8)

    calls = endpoint(reply)
    run = experiment([{K: [1, 2, 5]}, {}], max_iterations=1, max_evals=3)
    results = run.search()
    assert results.status == "success"
    baseline, *rest = results.attempts
    assert len(calls) == len(results.attempts) == 3
    assert baseline.baseline and baseline.status == status and baseline.attempt == 1
    assert all(not a.baseline for a in rest)
    assert all(a.phase == "warm_start" for a in results.attempts)
    assert (baseline.pattern_name == "PatternA") == winner
    assert baseline.rows == [] if baseline_score is None else baseline.rows[0]["answer"] == str(baseline_score)
    assert results.patterns[0]["iteration"] == 0
    assert len(run.event_handler.patterns) == 1


@pytest.mark.parametrize("budget,patterns", [(9, 5), (6, 3)])
def test_separate_evaluation_and_publication_budgets(endpoint, budget, patterns):
    calls = endpoint(lambda body, _: answer(body["hybrid_search_params"]["top_k"] / 20))
    run = experiment([{}, {K: list(range(1, 15))}], max_iterations=5, max_evals=budget)
    result = run.search()
    assert len(calls) == len(result.attempts) == min(budget, 8)
    assert len(result.patterns) == len(run.event_handler.patterns) == patterns
    assert [a.phase for a in result.attempts] == ["warm_start"] * 4 + ["gam"] * (len(calls) - 4)
    assert sum(bool(a.pattern_name) for a in result.attempts[:4]) == 1
    means = [
        next(m["scores"]["mean"] for m in p["evaluation"]["metrics"] if m.get("optimization_metric"))
        for p in result.patterns
    ]
    assert means == sorted(means, reverse=True)
    assert all(p["max_combinations"] == 14 for p in result.patterns)
    assert run.event_handler.patterns[0]["payload"]["name"] == "PatternA"


def test_failed_gam_attempt_replaced_within_ceiling(endpoint):
    calls = endpoint(lambda body, i: httpx.Response(502) if i == 5 else answer(1))
    run = experiment([{}, {K: list(range(12))}], max_evals=10, max_iterations=5)
    assert len(run.search().patterns) == 5
    assert run.results.attempts[4].status == "failed"
    assert len(calls) == 9
    assert [p["name"] for p in run.results.patterns] == ["PatternA", "PatternB", "PatternC", "PatternD", "PatternE"]


@pytest.mark.parametrize("status,count", [(500, 3), (403, 1)])
def test_failed_attempts_retain_partial_rows(endpoint, status, count):
    calls = endpoint(lambda _, n: answer(0.1) if n % 2 else httpx.Response(status, text="provider secret"))
    run = experiment([{}, {K: [1, 2]}], max_evals=5, n=2)
    result = run.search()
    assert result.status == "failed" and result.reason
    assert len(calls) == count * 2
    assert len(result.attempts) == count
    for attempt in result.attempts:
        assert attempt.status == "failed" and str(status) in attempt.reason
        assert len(attempt.rows) == 1 and "provider secret" not in str(asdict(attempt))


def test_zero_evidence_in_means_and_duplicate_question_ids(endpoint):
    def reply(_, i):
        if i <= 5:
            return answer(1, passages=[{"text": "second"}, {"text": "first"}])
        return answer(1, passages=[]) if i <= 7 else answer(1)

    calls = endpoint(reply)
    judge = Evaluator()
    run = experiment([{}], n=10, objective="custom:overall_score", max_evals=5, evaluator=judge)
    result = run.search()
    assert result.status == "success" and len(calls) == 10
    (attempt,) = result.attempts
    assert attempt.objective == 0.75
    scores = {m["name"]: m["scores"] for m in attempt.scores["metrics"]}
    assert scores["faithfulness"]["mean"] == 0.5
    assert scores["faithfulness"]["ci_low"] < 0.5 < scores["faithfulness"]["ci_high"]
    assert len(judge.batches) == 2 and [len(ids) for ids, _ in judge.batches] == [10, 5]
    for i, row in enumerate(attempt.rows):
        assert row["question_id"] == f"q{i}" and row["correct_answers"] == [f"reference {i}"]
        if i < 5:
            assert row["answer_contexts"] == [{"text": "second"}, {"text": "first"}]
        elif i < 7:
            assert row["answer_contexts"] == []
        else:
            assert "answer_contexts" not in row
        assert {m["name"]: m["score"] for m in row["metrics"]} == {
            "answer_correctness": 1,
            "faithfulness": int(i < 5),
            "overall_score": 1 if i < 5 else 0.5,
        }


@pytest.mark.parametrize("objective", ["answer_correctness", "ragas:faithfulness", "unitxt:context_correctness"])
def test_ineligible_singleton_never_calls_endpoint(endpoint, objective):
    calls = endpoint(lambda *_: answer(1))
    with pytest.raises(ValueError, match="eligible"):
        experiment([{}], objective=objective, max_evals=1)
    assert not calls


def test_evaluator_failure_has_separate_diagnostic(endpoint):
    endpoint(lambda *_: answer("nan", passages=[]))
    run = experiment([{}], max_evals=1)
    assert run.search().status == "failed"
    assert "unitxt:answer_correctness: missing finite score on q0" in run.results.attempts[0].reason


def test_full_custom_benchmark_from_s3():
    client = MagicMock()
    records = benchmark(30).to_dict("records")
    del records[0]["correct_answer_document_keys"]
    client.get_object.return_value = {"Body": io.BytesIO(json.dumps(records).encode())}
    result = load_test_data("bucket", "key", s3_client=client, mode="custom")
    assert not result.sampled and result.record_count == 30
    assert all(set(r) == {"question", "correct_answers"} for r in result.data)
    with pytest.raises(BenchmarkDataValueError):
        BenchmarkData(pd.DataFrame(result.data))
    assert len(BenchmarkData(pd.DataFrame(result.data), mode="custom").get_random_sample(2)) == 2


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"question": "?", "correct_answers": "bad"}],
        [{"question": "?", "correct_answers": []}],
        [{"question": " ", "correct_answers": ["ok"]}],
    ],
)
def test_invalid_custom_benchmark(records):
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(json.dumps(records).encode())}
    with pytest.raises(TestDataLoaderError):
        load_test_data("b", "k", s3_client=client, mode="custom")
    with pytest.raises(BenchmarkDataValueError):
        BenchmarkData(pd.DataFrame(records), mode="custom")


@pytest.mark.parametrize("protocol", ["responses", "http_json"])
def test_adr_pattern_event_and_replay(protocol, endpoint, monkeypatch):
    evaluators = [Evaluator()]
    if protocol == "responses":
        config = {
            "protocol": protocol,
            "name": "warranty_search",
            "request": {
                "model": "customer-rag",
                "max_output_tokens": 800,
                "tools": [
                    {
                        "type": "file_search",
                        "vector_store_ids": ["warranty-documents"],
                        "max_num_results": 10,
                        "ranking_options": {"score_threshold": 0.25},
                    }
                ],
                "tool_choice": {"type": "file_search"},
                "include": ["file_search_call.results"],
            },
        }
        prepare = prepare_responses_search_space
        groups = [
            {},
            {
                "/max_output_tokens": 500,
                "/tools/0/max_num_results": [5, 3],
                "/tools/0/ranking_options/score_threshold": 0.45,
            },
            {
                "/max_output_tokens": 1200,
                "/tools/0/max_num_results": [10, 20],
                "/tools/0/ranking_options/score_threshold": 0.1,
            },
        ]
        objective = "ragas:faithfulness"
        ragas = RagasEvaluator(MagicMock())
        evaluators.append(ragas)
        monkeypatch.setattr(ragas, "evaluate_metrics", Evaluator().evaluate_metrics)
        expected = {"ragas:faithfulness", "ragas:context_precision", "ragas:context_recall"}

        def reply(body, _):
            score = float(body["max_output_tokens"] == 500 and body["tools"][0]["max_num_results"] == 5)
            return httpx.Response(
                200,
                json={
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {"type": "file_search_call", "status": "completed", "results": [{"text": "warranty"}]},
                        {
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": str(score)}],
                        },
                    ],
                },
            )

    else:
        config = MAPPED
        prepare = prepare_custom_search_space
        groups = [{}, {K: 10, "/hybrid_search_params/alpha": 0.3}, {K: 20, "/hybrid_search_params/alpha": 0.7}]
        objective = "unitxt:faithfulness"
        expected = set()

        def reply(body, _):
            return answer(float(body["hybrid_search_params"]["top_k"] == 10), passages=[{"text": "warranty"}])

    expected.update({"unitxt:answer_correctness", "unitxt:faithfulness", "custom:overall_score"})
    calls = endpoint(reply)
    space = prepare(config, {"candidate_sets": groups})
    run = CustomRAGExperiment(
        space,
        benchmark(),
        endpoint_url=URL,
        evaluators=evaluators,
        optimization_metric=objective,
        optimizer_settings=GAMOptSettings(max_evals=5, max_iterations=1, n_random_nodes=5),
    )
    result = run.search()
    (pattern,) = result.patterns
    assert set(pattern) == {
        "name",
        "template_id",
        "iteration",
        "duration_seconds",
        "settings",
        "max_combinations",
        "evaluation",
    }
    assert pattern["settings"] == {"request": space.build_request(space.combinations[1])}
    assert pattern["max_combinations"] == (5 if protocol == "responses" else 3)
    assert pattern["template_id"] == "custom_rag" and pattern["name"] == "PatternA" and pattern["iteration"] == 0
    metrics = pattern["evaluation"]["metrics"]
    assert {f"{m['evaluator']}:{m['name']}" for m in metrics} == expected
    assert [f"{m['evaluator']}:{m['name']}" for m in metrics if m.get("optimization_metric")] == [objective]
    (event,) = run.event_handler.patterns
    (row,) = event["evaluation_results"]
    assert row["answer_contexts"] == [{"text": "warranty"}] and row["answer"] == "1.0"
    replay_config = config | {"request": pattern["settings"]["request"]}
    with create_endpoint_template(replay_config, endpoint_url=URL) as client:
        replay = client.generate("fresh")
    assert replay.answer == row["answer"] and replay.contexts == ["warranty"]
    question_key = "input" if protocol == "responses" else "query"
    assert calls[-1] | {question_key: "same question"} in calls[:-1]
