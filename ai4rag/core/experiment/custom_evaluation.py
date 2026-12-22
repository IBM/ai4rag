# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Metric eligibility and comparable, row-level scoring for deployed RAG endpoints."""

import math
from collections.abc import Sequence

from ai4rag.core.experiment.utils import evaluate_data, merge_evaluation_results
from ai4rag.evaluator.base_evaluator import (
    BaseEvaluator,
    EvaluationData,
    EvaluationMetricsResult,
    QuestionMetric,
    build_aggregate_metric,
)
from ai4rag.evaluator.llmaj_evaluator import compute_confidence_interval
from ai4rag.evaluator.metric import Metrics, RAGMetric
from ai4rag.search_space.src.endpoint_config import has_passages
from ai4rag.utils.event_handler import EvaluationRecord

_PASSAGE_METRICS = (
    Metrics.FAITHFULNESS,
    Metrics.RAGAS_FAITHFULNESS,
    Metrics.RAGAS_CONTEXT_PRECISION,
    Metrics.RAGAS_CONTEXT_RECALL,
)


class CustomEvaluationError(Exception):
    """Sanitized diagnostic for a failed evaluator or missing score."""


def eligible_custom_metrics(endpoint_config: dict, evaluators: Sequence[BaseEvaluator]) -> list[RAGMetric]:
    """Resolve eligible metrics from a validated endpoint and fixed evaluator models.

    Parameters
    ----------
    endpoint_config : dict
        Validated endpoint request and mappings.
    evaluators : Sequence[BaseEvaluator]
        Evaluator instances shared by every candidate.
    """
    metrics = []
    families = set()
    for evaluator in evaluators:
        family = evaluator.EVALUATOR_TYPE
        if family in families or family not in {"ragas", "unitxt"}:
            raise ValueError("Expected at most one evaluator for each of unitxt and ragas.")
        families.add(family)
        if family == "ragas" and getattr(evaluator, "model", None) is None:
            raise ValueError("Ragas requires an evaluation LLM.")
        supported = [Metrics.ANSWER_CORRECTNESS, Metrics.RAGAS_ANSWER_RELEVANCY, *_PASSAGE_METRICS]
        for metric in supported:
            if metric.evaluator != family or (metric in _PASSAGE_METRICS and not has_passages(endpoint_config)):
                continue
            if metric == Metrics.RAGAS_ANSWER_RELEVANCY and getattr(evaluator, "embedding_model", None) is None:
                continue
            metrics.append(metric)
    return [*metrics, Metrics.OVERALL_SCORE] if metrics else []


def score_rows(
    rows: list[EvaluationRecord], evaluators: Sequence[BaseEvaluator], metrics: Sequence[RAGMetric]
) -> EvaluationMetricsResult:
    """Score eligible rows and include zero-evidence rows before aggregating passage metrics."""
    data = [
        EvaluationData(
            question_id=row["question_id"],
            question=row["question"],
            answer=row["answer"],
            ground_truths=row["correct_answers"],
            contexts=[p["text"] for p in row.get("answer_contexts", [])],
        )
        for row in rows
    ]
    results = []
    for needs_passages in (False, True):
        selected = [m for m in metrics if m.evaluator != "custom" and (m in _PASSAGE_METRICS) == needs_passages]
        if not selected:
            continue
        subset = [row for row in data if not needs_passages or row.contexts]
        try:
            scores = evaluate_data(evaluators, subset, selected) if subset else {"metrics": [], "question_scores": []}
        except Exception:
            raise CustomEvaluationError("Evaluator failed while scoring benchmark rows.") from None
        by_id = {row["question_id"]: row["metrics"] for row in scores["question_scores"]}
        for metric in selected:
            results.append(_aggregate_rows(data, by_id, metric))
    return merge_evaluation_results(results)


def _aggregate_rows(
    data: list[EvaluationData], by_id: dict[str, list[QuestionMetric]], metric: RAGMetric
) -> EvaluationMetricsResult:
    values = []
    question_scores = []
    for row in data:
        value = next(
            (
                m["value"]
                for m in by_id.get(row.question_id, [])
                if (m["evaluator"], m["name"]) == (metric.evaluator, metric.name)
            ),
            None,
        )
        if metric in _PASSAGE_METRICS and not row.contexts:
            value = 0.0
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise CustomEvaluationError(f"{metric.evaluator}:{metric.name}: missing finite score on {row.question_id}.")
        values.append(value)
        question_scores.append(
            {
                "question_id": row.question_id,
                "metrics": [{"evaluator": metric.evaluator, "name": metric.name, "value": value}],
            }
        )
    aggregate = build_aggregate_metric(metric, compute_confidence_interval(values), values)
    return {"metrics": [aggregate], "question_scores": question_scores}
