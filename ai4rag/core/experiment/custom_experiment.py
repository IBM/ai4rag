# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Optimize the request settings of a deployed RAG endpoint."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from time import monotonic

import pandas as pd

from ai4rag.core.experiment.benchmark_data import BenchmarkData
from ai4rag.core.experiment.custom_evaluation import CustomEvaluationError, eligible_custom_metrics, score_rows
from ai4rag.core.experiment.pattern_payload import pattern_metadata, pattern_suffix
from ai4rag.core.experiment.utils import merge_evaluation_results
from ai4rag.core.hpo.base_optimizer import OptimizationError
from ai4rag.core.hpo.gam_opt import GAMOptimizer, GAMOptSettings
from ai4rag.evaluator.base_evaluator import BaseEvaluator, EvaluationMetricsResult
from ai4rag.evaluator.custom_metrics import apply_custom_metrics
from ai4rag.evaluator.metric import Metrics, RAGMetric
from ai4rag.rag.template.endpoint import (
    EndpointAuthorizationError,
    EndpointError,
    EndpointTemplate,
    create_endpoint_template,
)
from ai4rag.search_space.src.custom_search_space import CustomSearchSpace
from ai4rag.utils.event_handler import BaseEventHandler, EvaluationRecord, KFPEventHandler, LogLevel, PatternPayload


@dataclass
class CustomAttempt:  # pylint: disable=too-many-instance-attributes
    """One evaluated candidate, including partial rows from failed attempts."""

    attempt: int
    phase: str
    baseline: bool
    combination: dict
    request: dict
    rows: list[EvaluationRecord] = field(default_factory=list)
    scores: EvaluationMetricsResult = field(default_factory=lambda: {"metrics": [], "question_scores": []})
    objective: float | None = None
    duration_seconds: float = 0
    status: str = "running"
    reason: str | None = None
    pattern_name: str | None = None


@dataclass
class CustomExperimentResults:
    """Chronological attempts and published event payloads ranked by objective."""

    attempts: list[CustomAttempt] = field(default_factory=list)
    patterns: list[PatternPayload] = field(default_factory=list)
    status: str = "pending"
    reason: str | None = None


class CustomRAGExperiment:
    """Evaluate a finite grouped space against the full benchmark.

    Parameters
    ----------
    search_space : CustomSearchSpace
        Prepared candidate requests for one endpoint.
    benchmark_data : pandas.DataFrame
        Questions and lists of reference answers.
    endpoint_url : str
        Selected Connection's HTTPS URL.
    optimization_metric : str | RAGMetric
        Evaluator-qualified objective, for example `unitxt:answer_correctness`.
    optimizer_settings : GAMOptSettings
        Evaluation ceiling and publication budget.
    api_key : str | None
        Optional Connection bearer token.
    evaluators : Sequence[BaseEvaluator] | None
        Fixed evaluators. Defaults to Unitxt.
    event_handler : BaseEventHandler | None
        Destination for published pattern events.
    """

    def __init__(
        self,
        search_space: CustomSearchSpace,
        benchmark_data: pd.DataFrame,
        *,
        endpoint_url: str,
        optimization_metric: str | RAGMetric,
        optimizer_settings: GAMOptSettings,
        api_key: str | None = None,
        evaluators: Sequence[BaseEvaluator] | None = None,
        event_handler: BaseEventHandler | None = None,
    ) -> None:
        if (
            not isinstance(optimizer_settings, GAMOptSettings)
            or not isinstance(optimizer_settings.max_evals, int)
            or isinstance(optimizer_settings.max_evals, bool)
            or optimizer_settings.max_evals < 1
        ):
            raise ValueError("Expected GAMOptSettings with a positive evaluation ceiling.")
        self.search_space = search_space
        self.benchmark_data = BenchmarkData(benchmark_data, mode="custom")
        if evaluators is None:
            from ai4rag.evaluator.unitxt_evaluator import UnitxtEvaluator

            evaluators = [UnitxtEvaluator()]
        self.evaluators = tuple(evaluators)
        self.metrics = eligible_custom_metrics(search_space.endpoint_config, self.evaluators)
        if isinstance(optimization_metric, RAGMetric):
            optimization_metric = f"{optimization_metric.evaluator}:{optimization_metric.name}"
        self.optimization_metric = next(
            (m for m in self.metrics if optimization_metric == f"{m.evaluator}:{m.name}"), None
        )
        if self.optimization_metric is None:
            raise ValueError("optimization_metric must identify an eligible evaluator:metric pair.")
        self.event_handler = event_handler if event_handler is not None else KFPEventHandler()
        self.optimizer_settings = optimizer_settings
        self._connection = {"endpoint_url": endpoint_url, "api_key": api_key}
        self.results = CustomExperimentResults()

    def search(self) -> CustomExperimentResults:
        """Evaluate candidates, publish qualified patterns and return the run outcome."""
        self.results = CustomExperimentResults(status="running")
        try:
            with create_endpoint_template(self.search_space.endpoint_config, **self._connection) as template:
                if self.search_space.max_combinations == 1:
                    self._evaluate(template, self.search_space.combinations[0], "warm_start")
                else:
                    optimizer = GAMOptimizer(
                        lambda params: self._evaluate(template, params, optimizer.current_phase),
                        self.search_space,
                        self.optimizer_settings,
                        first_candidate=self.search_space.baseline,
                        replace_failed_outputs=True,
                    )
                    optimizer.search()
            self._publish()
        except (EndpointAuthorizationError, OptimizationError) as exc:
            self.results.reason = str(exc)
        except Exception:
            self.results.status = "failed"
            self.results.reason = "Experiment setup, optimization, or event publication failed."
            raise
        if self.results.patterns:
            self.results.status = "success"
        else:
            self.results.status = "failed"
            self.results.reason = self.results.reason or "No candidate qualified for publication."
            self.event_handler.on_status_change(LogLevel.ERROR, self.results.reason)
        return self.results

    def _evaluate(self, template: EndpointTemplate, params: dict, phase: str) -> float | None:
        started = monotonic()
        attempt = CustomAttempt(
            len(self.results.attempts) + 1,
            phase,
            params == self.search_space.baseline,
            params,
            self.search_space.build_request(params),
        )
        self.results.attempts.append(attempt)
        try:
            for qid, (question, references, _) in zip(self.benchmark_data.questions_ids, self.benchmark_data):
                response = template.generate(question, request=attempt.request)
                row = EvaluationRecord(
                    question_id=qid, question=question, correct_answers=references, answer=response.answer, metrics=[]
                )
                if response.contexts is not None:
                    row["answer_contexts"] = [{"text": text} for text in response.contexts]
                attempt.rows.append(row)
            metrics = (
                self.metrics
                if phase == "gam" or self.optimization_metric == Metrics.OVERALL_SCORE
                else [self.optimization_metric]
            )
            self._score(attempt, metrics)
            attempt.status = "success"
        except (EndpointError, CustomEvaluationError) as exc:
            attempt.status = "failed"
            attempt.reason = str(exc)
            if isinstance(exc, EndpointAuthorizationError):
                raise
        finally:
            attempt.duration_seconds = monotonic() - started
        return attempt.objective

    def _score(self, attempt: CustomAttempt, metrics: Sequence[RAGMetric]) -> None:
        scores = merge_evaluation_results([attempt.scores, score_rows(attempt.rows, self.evaluators, metrics)])
        apply_custom_metrics(scores, metrics)
        attempt.scores = scores
        objective = self.optimization_metric
        attempt.objective = next(
            m["scores"]["mean"]
            for m in scores["metrics"]
            if (m["name"], m["evaluator"]) == (objective.name, objective.evaluator)
        )
        by_id = {q["question_id"]: q["metrics"] for q in scores["question_scores"]}
        for row in attempt.rows:
            row["metrics"] = [
                {"evaluator": m["evaluator"], "name": m["name"], "score": m["value"]} for m in by_id[row["question_id"]]
            ]

    def _publish(self) -> None:
        warm = sorted(
            (a for a in self.results.attempts if a.phase == "warm_start" and a.status == "success"),
            key=lambda a: -a.objective,
        )
        selected = []
        for attempt in warm:
            if self.optimization_metric != Metrics.OVERALL_SCORE:
                started = monotonic()
                try:
                    self._score(attempt, [m for m in self.metrics if m != self.optimization_metric])
                except CustomEvaluationError as exc:
                    attempt.status, attempt.reason = "failed", str(exc)
                    continue
                finally:
                    attempt.duration_seconds += monotonic() - started
            selected.append(attempt)
            break
        selected.extend(a for a in self.results.attempts if a.phase == "gam" and a.status == "success")
        for index, attempt in enumerate(selected, 1):
            attempt.pattern_name = "Pattern" + pattern_suffix(index)
            payload = pattern_metadata(
                attempt.pattern_name,
                0 if attempt.phase == "warm_start" else attempt.attempt - 1,
                "custom_rag",
                self.search_space.max_combinations,
                attempt.duration_seconds,
                attempt.scores["metrics"],
                self.optimization_metric,
            )
            payload["settings"] = {"request": attempt.request}
            self.event_handler.on_pattern_creation(payload=payload, evaluation_results=attempt.rows)
            self.results.patterns.append(payload)
        by_name = {a.pattern_name: a for a in selected}
        self.results.patterns.sort(key=lambda p: (-by_name[p["name"]].objective, by_name[p["name"]].attempt))
