# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ai4rag.core.experiment.exception_handler import EvaluationError, IndexingError
from ai4rag.core.experiment.experiment import AI4RAGExperiment
from ai4rag.core.experiment.results import EvaluationResult
from ai4rag.core.experiment.utils import merge_evaluation_results
from ai4rag.core.hpo.gam_opt import GAMOptSettings
from ai4rag.evaluator.base_evaluator import (
    AggregateMetric,
    BaseEvaluator,
    ConfidenceInterval,
    EvaluationMetricsResult,
    QuestionMetric,
    QuestionScore,
)
from ai4rag.evaluator.llmaj_evaluator import LLMaJEvaluator
from ai4rag.evaluator.metric import Metrics, RAGMetric
from ai4rag.evaluator.unitxt_evaluator import UnitxtEvaluator
from ai4rag.rag.vector_store.config import MilvusLiteConfig
from ai4rag.rag.vector_store.neo4j import _KGExtractionDegradedError
from ai4rag.rag.vector_store.neo4j_schema import (
    DEFAULT_KG_NODE_LABELS,
    DEFAULT_KG_RELATIONSHIP_TYPES,
)
from ai4rag.rag.vector_store.neo4j_utils import (
    DEFAULT_KG_EXTRACTION_CONCURRENCY,
    DEFAULT_KG_LLM_MAX_RETRIES,
    DEFAULT_KG_LLM_RETRY_BASE_SECONDS,
    DEFAULT_KG_LLM_SDK_MAX_RETRIES,
    DEFAULT_KG_RATE_LIMIT_BREAKER_THRESHOLD,
)
from ai4rag.search_space.src.parameter import Parameter
from ai4rag.search_space.src.search_space import AI4RAGSearchSpace
from ai4rag.utils.constants import AI4RAGParamNames

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BENCHMARK_DF = pd.DataFrame(
    {
        "question": ["What is Python?"],
        "correct_answers": [["A programming language."]],
        "correct_answer_document_keys": [["doc1"]],
    }
)


def _make_result(
    metric_name: str,
    evaluator: str,
    mean: float,
    question_scores: dict[str, float],
) -> EvaluationMetricsResult:
    """Build a minimal EvaluationMetricsResult for testing."""
    return EvaluationMetricsResult(
        metrics=[
            AggregateMetric(
                name=metric_name,
                evaluator=evaluator,
                description="",
                scores=ConfidenceInterval(mean=mean, ci_low=None, ci_high=None),
            )
        ],
        question_scores=[
            QuestionScore(
                question_id=qid,
                metrics=[QuestionMetric(name=metric_name, evaluator=evaluator, value=val)],
            )
            for qid, val in question_scores.items()
        ],
    )


def _build_experiment(evaluators=None, optimization_metric=Metrics.FAITHFULNESS, metrics=None, **extra_kwargs):
    """Construct an AI4RAGExperiment with all heavy deps mocked out."""
    kwargs = {}
    if evaluators is not None:
        kwargs["evaluators"] = evaluators
    if metrics is not None:
        kwargs["metrics"] = metrics
    kwargs.update(extra_kwargs)
    return AI4RAGExperiment(
        documents=[],
        benchmark_data=_BENCHMARK_DF,
        search_space=MagicMock(),
        vector_store_config=MilvusLiteConfig(db_path="./ai4rag.db"),
        optimizer_settings=MagicMock(),
        event_handler=MagicMock(),
        client=MagicMock(),
        optimization_metric=optimization_metric,
        **kwargs,
    )


def _make_llmaj_evaluator():
    model = MagicMock()
    model.model_id = "judge-model"
    return LLMaJEvaluator(model=model)


class _StopBeforeIndexing(Exception):
    """Sentinel used to inspect evaluation settings before a store is created."""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEvaluatorType:
    def test_base_evaluator_has_empty_default(self):
        assert BaseEvaluator.EVALUATOR_TYPE == ""

    def test_unitxt_evaluator_type(self):
        assert UnitxtEvaluator.EVALUATOR_TYPE == "unitxt"

    def test_llmaj_evaluator_type(self):
        assert LLMaJEvaluator.EVALUATOR_TYPE == "judge"


class TestRAGTemplateSelection:
    def test_vector_backend_does_not_initialize_graph_retrieval_configuration(self):
        assert _build_experiment().graph_retrieval_config is None

    def test_template_selection_is_not_an_experiment_attribute(self):
        assert not hasattr(_build_experiment(), "rag_template")

    def test_preselection_does_not_receive_an_experiment_template(self, mocker):
        experiment = _build_experiment()
        selector_class = mocker.patch("ai4rag.core.experiment.mps.ModelsPreSelector")
        selector = selector_class.return_value
        selector.select_models.return_value = {"foundation_models": [], "embedding_models": []}

        experiment.run_pre_selection(foundation_models=[], embedding_models=[])

        assert "rag_template" not in selector_class.call_args.kwargs


class TestGraphCollectionReuse:
    def test_graph_indexing_key_includes_extraction_model_and_settings(self):
        experiment = _build_experiment()
        experiment.vector_store_config = MagicMock(provider="neo4j")
        foundation_model = MagicMock()
        foundation_model.model_id = "kg-extractor"
        foundation_model.params.temperature = 0.2
        foundation_model.params.max_completion_tokens = 512
        embedding_model = MagicMock()
        embedding_model.model_id = "embedding"
        embedding_model.params = {"embedding_dimension": 384}
        experiment.kg_extraction_config = {
            "mode": "free",
            "max_entities_per_chunk": 3,
            "max_relationships_per_chunk": 4,
        }

        captured: dict = {}

        def stop_before_indexing(indexing_params):
            captured.update(indexing_params)
            raise _StopBeforeIndexing

        experiment._get_reusable_collection_name = stop_before_indexing
        params = {
            "template_id": "agentic_graph_rag",
            AI4RAGParamNames.FOUNDATION_MODEL: foundation_model,
            AI4RAGParamNames.EMBEDDING_MODEL: embedding_model,
            AI4RAGParamNames.CHUNKING_METHOD: "recursive",
            AI4RAGParamNames.CHUNK_SIZE: 1024,
            AI4RAGParamNames.CHUNK_OVERLAP: 0,
            AI4RAGParamNames.RETRIEVAL_METHOD: "simple",
            AI4RAGParamNames.WINDOW_SIZE: 0,
            AI4RAGParamNames.NUMBER_OF_CHUNKS: 3,
            AI4RAGParamNames.SEARCH_MODE: "graph",
            AI4RAGParamNames.RANKER_STRATEGY: "",
            AI4RAGParamNames.RANKER_K: 0,
            AI4RAGParamNames.RANKER_ALPHA: 1,
        }

        with pytest.raises(_StopBeforeIndexing):
            experiment.run_single_evaluation(params)

        assert captured["knowledge_graph"] == {
            "model_id": "kg-extractor",
            "model_params": {"temperature": 0.2, "max_completion_tokens": 2048},
            "extraction_config": {
                "mode": "free",
                "max_completion_tokens": 2048,
                "response_format": "json_schema",
                "max_entities_per_chunk": 3,
                "max_relationships_per_chunk": 4,
            },
            "effective_extraction_config": {
                "mode": "free",
                "max_completion_tokens": 2048,
                "response_format": "json_schema",
                "max_skipped_chunks": 0,
                "partial_failure_policy": "raise",
                "max_retries": DEFAULT_KG_LLM_MAX_RETRIES,
                "retry_base_seconds": DEFAULT_KG_LLM_RETRY_BASE_SECONDS,
                "sdk_max_retries": DEFAULT_KG_LLM_SDK_MAX_RETRIES,
                "rate_limit_breaker_threshold": DEFAULT_KG_RATE_LIMIT_BREAKER_THRESHOLD,
                "max_concurrent": DEFAULT_KG_EXTRACTION_CONCURRENCY,
                "fail_on_empty_kg": True,
                "max_entities_per_chunk": 3,
                "max_relationships_per_chunk": 4,
            },
        }

    def test_reuse_key_excludes_execution_only_kg_settings(self):
        """Concurrency and retry knobs must not invalidate an identical graph."""
        experiment = _build_experiment()
        experiment.vector_store_config = MagicMock(provider="neo4j")
        foundation_model = MagicMock()
        foundation_model.model_id = "kg-extractor"
        foundation_model.params.temperature = 0.2
        foundation_model.params.max_completion_tokens = 512
        embedding_model = MagicMock()
        embedding_model.model_id = "embedding"
        embedding_model.params = {"embedding_dimension": 384}
        experiment.kg_extraction_config = {
            "mode": "constrained",
            "max_completion_tokens": 2048,
            "max_concurrent": 8,
            "max_retries": 9,
            "retry_base_seconds": 2.0,
            "sdk_max_retries": 1,
            "rate_limit_breaker_threshold": 3,
            "fail_on_empty_kg": False,
            "partial_failure_policy": "raise",
            "max_skipped_chunks": 5,
        }

        captured: dict = {}

        def stop_before_indexing(indexing_params):
            captured.update(indexing_params)
            raise _StopBeforeIndexing

        experiment._get_reusable_collection_name = stop_before_indexing
        params = {
            "template_id": "agentic_graph_rag",
            AI4RAGParamNames.FOUNDATION_MODEL: foundation_model,
            AI4RAGParamNames.EMBEDDING_MODEL: embedding_model,
            AI4RAGParamNames.CHUNKING_METHOD: "recursive",
            AI4RAGParamNames.CHUNK_SIZE: 1024,
            AI4RAGParamNames.CHUNK_OVERLAP: 0,
            AI4RAGParamNames.RETRIEVAL_METHOD: "simple",
            AI4RAGParamNames.WINDOW_SIZE: 0,
            AI4RAGParamNames.NUMBER_OF_CHUNKS: 3,
            AI4RAGParamNames.SEARCH_MODE: "graph",
            AI4RAGParamNames.RANKER_STRATEGY: "",
            AI4RAGParamNames.RANKER_K: 0,
            AI4RAGParamNames.RANKER_ALPHA: 1,
        }

        with pytest.raises(_StopBeforeIndexing):
            experiment.run_single_evaluation(params)

        assert captured["knowledge_graph"]["extraction_config"] == {
            "mode": "constrained",
            "max_completion_tokens": 2048,
            "response_format": "json_schema",
            "node_labels": DEFAULT_KG_NODE_LABELS,
            "relationship_types": DEFAULT_KG_RELATIONSHIP_TYPES,
        }

    def test_reuse_key_is_canonical_for_equivalent_kg_configs(self):
        """``None`` and an explicit-defaults dict must resolve to the same key."""
        captured_configs: list[dict] = []

        def capture(kg_extraction_config):
            experiment = _build_experiment()
            experiment.vector_store_config = MagicMock(provider="neo4j")
            experiment.kg_extraction_config = kg_extraction_config
            foundation_model = MagicMock()
            foundation_model.model_id = "kg-extractor"
            foundation_model.params.temperature = 0.2
            embedding_model = MagicMock()
            embedding_model.model_id = "embedding"
            embedding_model.params = {"embedding_dimension": 384}

            def stop_before_indexing(indexing_params):
                captured_configs.append(indexing_params["knowledge_graph"]["extraction_config"])
                raise _StopBeforeIndexing

            experiment._get_reusable_collection_name = stop_before_indexing
            params = {
                "template_id": "agentic_graph_rag",
                AI4RAGParamNames.FOUNDATION_MODEL: foundation_model,
                AI4RAGParamNames.EMBEDDING_MODEL: embedding_model,
                AI4RAGParamNames.CHUNKING_METHOD: "recursive",
                AI4RAGParamNames.CHUNK_SIZE: 1024,
                AI4RAGParamNames.CHUNK_OVERLAP: 0,
                AI4RAGParamNames.RETRIEVAL_METHOD: "simple",
                AI4RAGParamNames.WINDOW_SIZE: 0,
                AI4RAGParamNames.NUMBER_OF_CHUNKS: 3,
                AI4RAGParamNames.SEARCH_MODE: "graph",
                AI4RAGParamNames.RANKER_STRATEGY: "",
                AI4RAGParamNames.RANKER_K: 0,
                AI4RAGParamNames.RANKER_ALPHA: 1,
            }
            with pytest.raises(_StopBeforeIndexing):
                experiment.run_single_evaluation(params)

        capture(None)
        capture({"mode": "constrained"})
        capture(
            {
                "mode": "constrained",
                "max_completion_tokens": 2048,
                "response_format": "json_schema",
                "max_skipped_chunks": 0,
                "partial_failure_policy": "raise",
                "fail_on_empty_kg": True,
                "node_labels": list(DEFAULT_KG_NODE_LABELS),
                "relationship_types": list(DEFAULT_KG_RELATIONSHIP_TYPES),
            }
        )

        assert captured_configs[0] == captured_configs[1] == captured_configs[2]

    def test_vector_mode_key_omits_graph_extraction_settings(self):
        """A chunk-only Neo4j collection must never satisfy a graph candidate's lookup."""
        experiment = _build_experiment()
        experiment.vector_store_config = MagicMock(provider="neo4j")
        experiment.kg_extraction_config = {"mode": "constrained"}
        foundation_model = MagicMock()
        foundation_model.model_id = "kg-extractor"
        foundation_model.params.temperature = 0.2
        foundation_model.params.max_completion_tokens = 512
        embedding_model = MagicMock()
        embedding_model.model_id = "embedding"
        embedding_model.params = {"embedding_dimension": 384}

        captured: dict = {}

        def stop_before_indexing(indexing_params):
            captured.update(indexing_params)
            raise _StopBeforeIndexing

        experiment._get_reusable_collection_name = stop_before_indexing
        params = {
            "template_id": "sequential_rag",
            AI4RAGParamNames.FOUNDATION_MODEL: foundation_model,
            AI4RAGParamNames.EMBEDDING_MODEL: embedding_model,
            AI4RAGParamNames.CHUNKING_METHOD: "recursive",
            AI4RAGParamNames.CHUNK_SIZE: 1024,
            AI4RAGParamNames.CHUNK_OVERLAP: 0,
            AI4RAGParamNames.RETRIEVAL_METHOD: "simple",
            AI4RAGParamNames.WINDOW_SIZE: 0,
            AI4RAGParamNames.NUMBER_OF_CHUNKS: 3,
            AI4RAGParamNames.SEARCH_MODE: "vector",
            AI4RAGParamNames.RANKER_STRATEGY: "",
            AI4RAGParamNames.RANKER_K: 0,
            AI4RAGParamNames.RANKER_ALPHA: 1,
        }

        with pytest.raises(_StopBeforeIndexing):
            experiment.run_single_evaluation(params)

        assert "knowledge_graph" not in captured

    def test_pattern_omits_graph_extraction_settings_for_non_neo4j_store(self):
        experiment = _build_experiment()
        result = EvaluationResult(
            pattern_name="Pattern1",
            collection="ai4rag_test",
            indexing_params={
                "chunking": {
                    "chunking_method": "recursive",
                    "chunk_size": 1024,
                    "chunk_overlap": 64,
                    "include_metadata": False,
                },
                "embedding": {"model_id": "embedding", "embedding_params": {"embedding_dimension": 384}},
                "knowledge_graph": {"extraction_config": {"mode": "constrained"}},
            },
            rag_params={
                "template_id": "sequential_rag",
                "retrieval": {
                    "retrieval_method": "simple",
                    "number_of_chunks": 5,
                    "search_mode": "vector",
                    "window_size": 0,
                },
                "generation": {"model_id": "generator"},
            },
            scores={"metrics": []},
            execution_time=1.0,
            final_score=0.5,
        )

        experiment._stream_finished_pattern(result, evaluation_results_json=[], iteration=0)

        payload = experiment.event_handler.on_pattern_creation.call_args.kwargs["payload"]
        assert payload["template_id"] == "sequential_rag"
        assert "graph_extraction" not in payload["settings"]
        assert "knowledge_graph" not in payload["settings"]
        assert "conversations" not in experiment.event_handler.on_pattern_creation.call_args.kwargs

    def test_pattern_publication_supports_legacy_event_handler_without_conversations(self):
        """Non-agentic publication does not require handlers to accept the new keyword."""

        class LegacyEventHandler:
            def on_pattern_creation(self, payload, evaluation_results):
                self.payload = payload
                self.evaluation_results = evaluation_results

        experiment = _build_experiment()
        experiment.event_handler = LegacyEventHandler()
        result = EvaluationResult(
            pattern_name="Pattern1",
            collection="ai4rag_test",
            indexing_params={
                "chunking": {
                    "chunking_method": "recursive",
                    "chunk_size": 1024,
                    "chunk_overlap": 64,
                    "include_metadata": False,
                },
                "embedding": {"model_id": "embedding", "embedding_params": {"embedding_dimension": 384}},
            },
            rag_params={
                "template_id": "sequential_rag",
                "retrieval": {
                    "retrieval_method": "simple",
                    "number_of_chunks": 5,
                    "search_mode": "vector",
                    "window_size": 0,
                },
                "generation": {"model_id": "generator"},
            },
            scores={"metrics": []},
            execution_time=1.0,
            final_score=0.5,
        )

        experiment._stream_finished_pattern(result, evaluation_results_json=[], iteration=0)

        assert experiment.event_handler.payload["name"] == "Pattern1"
        assert experiment.event_handler.evaluation_results == []

    def test_pattern_publication_reads_conversations_from_evaluation_result(self):
        """Agent trajectories are published from the result object, not experiment state."""
        experiment = _build_experiment()
        result = EvaluationResult(
            pattern_name="Pattern1",
            collection="ai4rag_test",
            indexing_params={
                "chunking": {
                    "chunking_method": "recursive",
                    "chunk_size": 1024,
                    "chunk_overlap": 64,
                    "include_metadata": False,
                },
                "embedding": {"model_id": "embedding", "embedding_params": {"embedding_dimension": 384}},
            },
            rag_params={
                "template_id": "sequential_rag",
                "retrieval": {
                    "retrieval_method": "simple",
                    "number_of_chunks": 5,
                    "search_mode": "vector",
                    "window_size": 0,
                },
                "generation": {"model_id": "generator"},
            },
            scores={"metrics": []},
            execution_time=1.0,
            final_score=0.5,
            conversations=[{"conversation_id": "case-0000", "messages": []}],
        )

        experiment._stream_finished_pattern(result, evaluation_results_json=[], iteration=0)

        assert experiment.event_handler.on_pattern_creation.call_args.kwargs["conversations"] == result.conversations

    def test_pattern_emits_graph_extraction_policy_and_graph_retrieval_settings(self):
        experiment = _build_experiment()
        experiment.vector_store_config = MagicMock(provider="neo4j")
        graph_extraction = {
            "mode": "free",
            "max_entities_per_chunk": 3,
            "max_relationships_per_chunk": 4,
        }
        result = EvaluationResult(
            pattern_name="Pattern1",
            collection="ai4rag_graph_test",
            indexing_params={
                "chunking": {
                    "chunking_method": "recursive",
                    "chunk_size": 1024,
                    "chunk_overlap": 64,
                    "include_metadata": False,
                },
                "embedding": {"model_id": "embedding", "embedding_params": {"embedding_dimension": 384}},
                "knowledge_graph": {
                    "model_id": "kg-extractor",
                    "model_params": {"temperature": 0.2, "max_completion_tokens": 512},
                    "extraction_config": graph_extraction,
                    "effective_extraction_config": graph_extraction,
                },
            },
            rag_params={
                "template_id": "sequential_rag",
                "retrieval": {
                    "retrieval_method": "simple",
                    "number_of_chunks": 5,
                    "search_mode": "graph",
                    "window_size": 0,
                    "entity_pivot_limit": 3,
                    "entity_relationship_hops": 2,
                    "relationship_neighbor_limit": 5,
                },
                "generation": {"model_id": "kg-extractor", "temperature": 0.2, "max_completion_tokens": 512},
            },
            scores={"metrics": []},
            execution_time=1.0,
            final_score=0.5,
        )

        experiment._stream_finished_pattern(result, evaluation_results_json=[], iteration=0)

        payload = experiment.event_handler.on_pattern_creation.call_args.kwargs["payload"]
        assert payload["template_id"] == "sequential_rag"
        assert payload["settings"]["graph_extraction"] == graph_extraction
        assert "knowledge_graph" not in payload["settings"]
        assert payload["settings"]["retrieval"]["entity_pivot_limit"] == 3
        assert payload["settings"]["retrieval"]["entity_relationship_hops"] == 2
        assert payload["settings"]["retrieval"]["relationship_neighbor_limit"] == 5


class TestIndexRegistrationBeforeGeneration:
    @staticmethod
    def _params() -> dict:
        foundation_model = MagicMock()
        foundation_model.model_id = "model"
        foundation_model.params.temperature = 0.2
        foundation_model.params.max_completion_tokens = 512
        embedding_model = MagicMock()
        embedding_model.model_id = "embedding"
        embedding_model.params = {"embedding_dimension": 384}
        return {
            "template_id": "agentic_graph_rag",
            AI4RAGParamNames.FOUNDATION_MODEL: foundation_model,
            AI4RAGParamNames.EMBEDDING_MODEL: embedding_model,
            AI4RAGParamNames.CHUNKING_METHOD: "recursive",
            AI4RAGParamNames.CHUNK_SIZE: 1024,
            AI4RAGParamNames.CHUNK_OVERLAP: 64,
            AI4RAGParamNames.RETRIEVAL_METHOD: "simple",
            AI4RAGParamNames.WINDOW_SIZE: 0,
            AI4RAGParamNames.NUMBER_OF_CHUNKS: 3,
            AI4RAGParamNames.SEARCH_MODE: "vector",
            AI4RAGParamNames.RANKER_STRATEGY: "",
            AI4RAGParamNames.RANKER_K: 0,
            AI4RAGParamNames.RANKER_ALPHA: 1,
        }

    def test_failed_generation_keeps_built_index_reusable(self, mocker):
        """A failure after indexing must not force the next candidate to rebuild."""
        experiment = _build_experiment()
        store = MagicMock()
        store.collection_name = "ai4rag_built"
        store.__enter__.return_value = store
        mocker.patch("ai4rag.core.experiment.experiment.get_vector_store", return_value=store)
        chunker = mocker.patch("ai4rag.core.experiment.experiment.LangChainChunker").return_value
        chunker.split_documents.return_value = []
        mocker.patch("ai4rag.core.experiment.experiment.Retriever")
        template_spec = mocker.patch("ai4rag.core.experiment.experiment.get_template_spec").return_value
        template_spec.template_class.return_value = MagicMock()
        mocker.patch(
            "ai4rag.core.experiment.experiment.query_rag",
            side_effect=RuntimeError("generation failed"),
        )

        params = self._params()
        with pytest.raises(RuntimeError, match="generation failed"):
            experiment.run_single_evaluation(params)

        store.add_documents.assert_called_once()
        assert experiment.results.collection_names == ["ai4rag_built"]

        store.add_documents.reset_mock()
        with pytest.raises(RuntimeError, match="generation failed"):
            experiment.run_single_evaluation(params)

        store.add_documents.assert_not_called()
        reused = [
            call.kwargs["message"]
            for call in experiment.event_handler.on_status_change.call_args_list
            if "Using index" in call.kwargs.get("message", "")
        ]
        assert reused == ["Using index ai4rag_built."]

    def test_degraded_kg_indexing_is_not_reused(self, mocker):
        """A degraded KG extraction persists nothing, so the next pattern rebuilds."""
        experiment = _build_experiment()
        store = MagicMock()
        store.collection_name = "ai4rag_partial"
        store.__enter__.return_value = store
        mocker.patch("ai4rag.core.experiment.experiment.get_vector_store", return_value=store)
        mocker.patch.object(
            experiment,
            "_ensure_index",
            side_effect=IndexingError(_KGExtractionDegradedError("kg degraded"), "ai4rag_partial", "embedding"),
        )

        with pytest.raises(IndexingError):
            experiment.run_single_evaluation(self._params())

        assert experiment.results.collection_names == []

    def test_failed_indexing_before_chunks_persisted_is_not_reused(self, mocker):
        """A non-KG indexing failure must not advertise a possibly empty collection."""
        experiment = _build_experiment()
        store = MagicMock()
        store.collection_name = "ai4rag_empty"
        store.__enter__.return_value = store
        mocker.patch("ai4rag.core.experiment.experiment.get_vector_store", return_value=store)
        mocker.patch.object(
            experiment,
            "_ensure_index",
            side_effect=IndexingError(RuntimeError("embedding failed"), "ai4rag_empty", "embedding"),
        )

        with pytest.raises(IndexingError):
            experiment.run_single_evaluation(self._params())

        assert experiment.results.collection_names == []


class TestEvaluatorsSetter:
    def test_default_evaluators_is_unitxt_only(self):
        exp = _build_experiment()
        assert len(exp.evaluators) == 1
        assert isinstance(exp.evaluators[0], UnitxtEvaluator)

    def test_explicit_evaluators_are_stored(self):
        evals = [UnitxtEvaluator(), _make_llmaj_evaluator()]
        exp = _build_experiment(evaluators=evals)
        assert len(exp.evaluators) == 2
        assert isinstance(exp.evaluators[0], UnitxtEvaluator)
        assert isinstance(exp.evaluators[1], LLMaJEvaluator)

    def test_setter_rejects_non_evaluator_instances(self):
        with pytest.raises(ValueError, match="BaseEvaluator"):
            _build_experiment(evaluators=[UnitxtEvaluator(), "not_an_evaluator"])


class TestDefaultMetrics:
    def test_unitxt_only_defaults(self):
        exp = _build_experiment()
        names = [m.name for m in exp.metrics]
        assert "answer_correctness" in names
        assert "faithfulness" in names
        assert "context_correctness" in names
        assert "overall_score" in names
        assert "answer_relevance" not in names

    def test_with_judge_evaluator_includes_answer_relevance(self):
        evals = [UnitxtEvaluator(), _make_llmaj_evaluator()]
        exp = _build_experiment(evaluators=evals)
        names = [m.name for m in exp.metrics]
        assert "answer_relevance" in names
        assert "overall_score" in names

    def test_explicit_metrics_override_defaults(self):
        exp = _build_experiment(metrics=(Metrics.FAITHFULNESS,))
        assert len(exp.metrics) == 1
        assert exp.metrics[0].name == "faithfulness"

    def test_metrics_ragmetric_instances(self):
        exp = _build_experiment(metrics=[Metrics.FAITHFULNESS, Metrics.ANSWER_CORRECTNESS])
        assert len(exp.metrics) == 2
        assert all(isinstance(m, RAGMetric) for m in exp.metrics)
        assert [m.name for m in exp.metrics] == ["faithfulness", "answer_correctness"]

    def test_metrics_string_raises(self):
        with pytest.raises(TypeError, match="RAGMetric instance selected from Metrics"):
            _build_experiment(metrics=["faithfulness"])

    def test_metrics_unknown_ragmetric_raises(self):
        unknown = RAGMetric(name="nonexistent", evaluator="unitxt", description="")
        with pytest.raises(ValueError, match="Unknown RAGMetric 'nonexistent'"):
            _build_experiment(metrics=[unknown])

    def test_metrics_wrong_type_element_raises(self):
        with pytest.raises(TypeError, match="RAGMetric instance selected from Metrics"):
            _build_experiment(metrics=[42])

    def test_metrics_empty_list_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _build_experiment(metrics=[])


class TestMetricEvaluatorValidation:
    def test_unitxt_metric_with_unitxt_evaluator_passes(self):
        _build_experiment(optimization_metric=Metrics.FAITHFULNESS)

    def test_custom_metric_always_passes(self):
        _build_experiment(optimization_metric=Metrics.OVERALL_SCORE)

    def test_judge_metric_without_judge_evaluator_raises(self):
        with pytest.raises(ValueError, match="requires a 'judge' evaluator"):
            _build_experiment(optimization_metric=Metrics.JUDGE_ANSWER_RELEVANCE)

    def test_judge_metric_with_judge_evaluator_passes(self):
        evals = [UnitxtEvaluator(), _make_llmaj_evaluator()]
        _build_experiment(evaluators=evals, optimization_metric=Metrics.JUDGE_ANSWER_RELEVANCE)


class TestGAMPatternPublication:
    """Final GAM reporting publishes only the selected warm-start result."""

    def test_publishes_best_experiment_results_in_score_order(self, mocker, caplog):
        experiment = _build_experiment()
        for index, (name, score) in enumerate(
            (
                ("PatternA-warm-start", 0.7),
                ("PatternB-warm-start", 0.9),
                ("PatternB", 0.2),
                ("PatternC", 0.8),
            )
        ):
            experiment.results.add_evaluation(
                [],
                EvaluationResult(
                    pattern_name=name,
                    collection="collection",
                    indexing_params={},
                    rag_params={},
                    scores={"metrics": [], "question_scores": []},
                    execution_time=0.0,
                    final_score=score,
                ),
            )
        publish = mocker.patch.object(experiment, "_stream_finished_pattern")

        with caplog.at_level(logging.INFO, logger="ai4rag"):
            experiment._publish_best_warm_start_pattern()

        assert [call.kwargs["evaluation_result"].final_score for call in publish.call_args_list] == [0.9]
        assert publish.call_args_list[0].kwargs["pattern_name"] == "PatternA"
        assert [call.kwargs["iteration"] for call in publish.call_args_list] == [0]
        assert "Publishing best warm-start pattern 'PatternB-warm-start' as 'PatternA' (score=0.9)." in caplog.text
        published_patterns = pd.DataFrame(
            [
                {
                    "source_pattern": call.kwargs["evaluation_result"].pattern_name,
                    "published_pattern": call.kwargs.get("pattern_name")
                    or call.kwargs["evaluation_result"].pattern_name,
                    "score": call.kwargs["evaluation_result"].final_score,
                }
                for call in publish.call_args_list
            ]
        )
        print(f"\nPublished patterns:\n{published_patterns.to_string(index=False)}")

    def test_does_not_publish_an_unscored_warm_start_candidate(self, mocker):
        """A failed warm-start candidate cannot become final PatternA."""
        experiment = _build_experiment()
        for name, score in (
            ("PatternA-warm-start", None),
            ("PatternB", 0.8),
        ):
            experiment.results.add_evaluation(
                [],
                EvaluationResult(
                    pattern_name=name,
                    collection="collection",
                    indexing_params={},
                    rag_params={},
                    scores={"metrics": [], "question_scores": []},
                    execution_time=0.0,
                    final_score=score,
                ),
            )

        publish = mocker.patch.object(experiment, "_stream_finished_pattern")
        experiment._publish_best_warm_start_pattern()

        publish.assert_not_called()

    def test_marks_warm_start_pattern_names(self):
        """Warm-start candidate names retain their phase in final artifacts."""
        experiment = _build_experiment()

        experiment._optimization_phase = "warm_start"
        assert experiment._create_pattern_name() == "PatternA-warm-start"
        experiment._optimization_phase = "gam"
        assert experiment._create_pattern_name() == "PatternA"

        experiment.results.add_evaluation(
            [],
            EvaluationResult(
                pattern_name="PatternA-warm-start",
                collection="collection",
                indexing_params={},
                rag_params={},
                scores={"metrics": [], "question_scores": []},
                execution_time=0.0,
                final_score=0.5,
            ),
        )
        assert experiment._create_pattern_name() == "PatternB"

    @pytest.mark.parametrize(
        ("index", "suffix"),
        [(1, "A"), (26, "Z"), (27, "AA"), (30, "AD"), (52, "AZ"), (53, "BA")],
    )
    def test_pattern_suffix_uses_spreadsheet_style_letters(self, index, suffix):
        """Pattern suffixes continue with doubled letters after Z."""
        assert AI4RAGExperiment._pattern_suffix(index) == suffix


class TestMultiModelGAMExperiment:
    """GAM experiment coverage for multiple foundation and embedding models."""

    def test_runs_with_three_embedding_models_and_two_foundation_models(self, mocker):
        """A failed model does not prevent balanced warm-start coverage of responding models."""
        from ai4rag.core.experiment.exception_handler import GenerationError

        foundation_models = [MagicMock(model_id=f"llm-{index}") for index in range(2)]
        embedding_models = [MagicMock(model_id=f"embedding-{index}", params={}) for index in range(3)]
        search_space = AI4RAGSearchSpace(
            params=[
                Parameter(name=AI4RAGParamNames.FOUNDATION_MODEL, values=foundation_models),
                Parameter(name=AI4RAGParamNames.EMBEDDING_MODEL, values=embedding_models),
            ]
        )
        experiment = AI4RAGExperiment(
            documents=[],
            benchmark_data=_BENCHMARK_DF,
            search_space=search_space,
            vector_store_config=MilvusLiteConfig(db_path="./ai4rag.db"),
            optimizer_settings=GAMOptSettings(
                max_evals=15,
                max_iterations=7,
                n_random_nodes=6,
                warm_start_strategy="balanced",
                fields_to_balance=[
                    AI4RAGParamNames.FOUNDATION_MODEL,
                    AI4RAGParamNames.EMBEDDING_MODEL,
                ],
            ),
            event_handler=MagicMock(),
            n_mps_foundation_models=2,
            n_mps_embedding_models=3,
        )
        mock_gam = MagicMock()
        mock_gam.predict.side_effect = lambda values: [0.5] * len(values)
        mocker.patch("ai4rag.core.hpo.gam_opt.LinearGAM", return_value=mock_gam)
        failed_models = []
        evaluated_phases = []

        def evaluate_pattern(params, **_):
            evaluated_phases.append(experiment._optimization_phase)
            foundation_model = params[AI4RAGParamNames.FOUNDATION_MODEL]
            if foundation_model.model_id == "llm-0":
                failed_models.append(foundation_model.model_id)
                raise GenerationError(ConnectionError("model is unavailable"), foundation_model.model_id)
            return 0.5

        evaluate = mocker.patch.object(experiment, "run_single_evaluation", side_effect=evaluate_pattern)

        experiment.search()

        assert evaluate.call_count == 15
        evaluated_pairs = {
            (
                call.args[0][AI4RAGParamNames.FOUNDATION_MODEL].model_id,
                call.args[0][AI4RAGParamNames.EMBEDDING_MODEL].model_id,
            )
            for call in evaluate.call_args_list[:6]
        }
        assert evaluated_pairs == {
            (foundation_model.model_id, embedding_model.model_id)
            for foundation_model in foundation_models
            for embedding_model in embedding_models
        }
        assert failed_models
        assert set(failed_models) == {"llm-0"}
        assert any(
            call.args[0][AI4RAGParamNames.FOUNDATION_MODEL].model_id == "llm-1" for call in evaluate.call_args_list
        )
        pattern_rows = []
        warm_start_count = 0
        gam_count = 0
        for call, phase in zip(evaluate.call_args_list, evaluated_phases):
            if phase == "warm_start":
                warm_start_count += 1
                pattern_name = f"Pattern{warm_start_count}-warm-start"
            else:
                gam_count += 1
                pattern_name = f"Pattern{gam_count + 1}"
            pattern_rows.append(
                {
                    "pattern_name": pattern_name,
                    "foundation_model": call.args[0][AI4RAGParamNames.FOUNDATION_MODEL].model_id,
                    "embedding_model": call.args[0][AI4RAGParamNames.EMBEDDING_MODEL].model_id,
                    "score": (None if call.args[0][AI4RAGParamNames.FOUNDATION_MODEL].model_id == "llm-0" else 0.5),
                }
            )
        patterns = pd.DataFrame(pattern_rows)
        print(f"\nEvaluated patterns:\n{patterns.to_string(index=False)}")


class TestResolveOptimizationScore:
    """Selecting the optimization metric's score from a pattern's results."""

    @staticmethod
    def _scores(*metrics) -> EvaluationMetricsResult:
        """Build a result-scores dict from ``(name, evaluator, mean)`` tuples."""
        return EvaluationMetricsResult(
            metrics=[
                AggregateMetric(
                    name=name,
                    evaluator=evaluator,
                    description="",
                    scores=ConfidenceInterval(mean=mean, ci_low=None, ci_high=None),
                )
                for name, evaluator, mean in metrics
            ],
            question_scores=[],
        )

    def test_returns_mean_of_matching_metric(self):
        experiment = _build_experiment(optimization_metric=Metrics.FAITHFULNESS)
        scores = self._scores(("faithfulness", "unitxt", 0.8))

        assert experiment._resolve_optimization_score(scores, "pattern_1") == 0.8

    def test_disambiguates_colliding_names_by_evaluator(self):
        """Both unitxt and ragas emit 'faithfulness'; the unitxt one must be chosen."""
        experiment = _build_experiment(optimization_metric=Metrics.FAITHFULNESS)
        scores = self._scores(("faithfulness", "ragas", 0.2), ("faithfulness", "unitxt", 0.9))

        assert experiment._resolve_optimization_score(scores, "pattern_1") == 0.9

    def test_none_mean_returns_none_not_error(self):
        """A produced-but-unscored metric is a failed iteration, not a fatal error."""
        experiment = _build_experiment(optimization_metric=Metrics.FAITHFULNESS)
        scores = self._scores(("faithfulness", "unitxt", None))

        assert experiment._resolve_optimization_score(scores, "pattern_1") is None

    def test_absent_metric_raises(self):
        """A metric that is not produced at all is a configuration error."""
        from ai4rag.core.experiment.utils import RAGExperimentError

        experiment = _build_experiment(optimization_metric=Metrics.FAITHFULNESS)
        scores = self._scores(("answer_correctness", "unitxt", 0.7))

        with pytest.raises(RAGExperimentError, match="not found in evaluation results"):
            experiment._resolve_optimization_score(scores, "pattern_1")

    def test_wrong_evaluator_only_raises(self):
        """A matching name under a different evaluator does not satisfy the target."""
        from ai4rag.core.experiment.utils import RAGExperimentError

        experiment = _build_experiment(optimization_metric=Metrics.FAITHFULNESS)
        scores = self._scores(("faithfulness", "ragas", 0.5))

        with pytest.raises(RAGExperimentError, match="not found in evaluation results"):
            experiment._resolve_optimization_score(scores, "pattern_1")


class TestWarmStartMetrics:
    @pytest.mark.parametrize(
        "optimization_metric, expected_metrics",
        [
            (Metrics.FAITHFULNESS, {"unitxt": [Metrics.FAITHFULNESS]}),
            (Metrics.RAGAS_FAITHFULNESS, {"ragas": [Metrics.RAGAS_FAITHFULNESS]}),
            (Metrics.RAGAS_CONTEXT_RECALL, {"ragas": [Metrics.RAGAS_CONTEXT_RECALL]}),
            (
                Metrics.OVERALL_SCORE,
                {
                    "unitxt": [Metrics.ANSWER_CORRECTNESS, Metrics.FAITHFULNESS, Metrics.CONTEXT_CORRECTNESS],
                    "ragas": [
                        Metrics.RAGAS_FAITHFULNESS,
                        Metrics.RAGAS_ANSWER_RELEVANCY,
                        Metrics.RAGAS_CONTEXT_PRECISION,
                        Metrics.RAGAS_CONTEXT_RECALL,
                    ],
                },
            ),
        ],
    )
    def test_only_objective_metrics_are_evaluated(self, mocker, optimization_metric, expected_metrics):
        evaluators = []
        for evaluator_type in ("unitxt", "ragas"):
            evaluator = MagicMock(spec=BaseEvaluator)
            evaluator.EVALUATOR_TYPE = evaluator_type
            evaluator.evaluate_metrics.side_effect = lambda evaluation_data, metrics: merge_evaluation_results(
                [
                    _make_result(
                        metric.name,
                        metric.evaluator,
                        0.2 if metric.evaluator == "ragas" else 0.8,
                        {"q1": 0.2 if metric.evaluator == "ragas" else 0.8},
                    )
                    for metric in metrics
                ]
            )
            evaluators.append(evaluator)

        experiment = _build_experiment(evaluators=evaluators, optimization_metric=optimization_metric)
        mocker.patch("ai4rag.core.experiment.experiment.build_evaluation_data", return_value=[])
        experiment._optimization_phase = "warm_start"

        scores, _ = experiment._evaluate_response([], "Pattern1-warm-start")

        for evaluator in evaluators:
            if evaluator.EVALUATOR_TYPE in expected_metrics:
                assert (
                    evaluator.evaluate_metrics.call_args.kwargs["metrics"] == expected_metrics[evaluator.EVALUATOR_TYPE]
                )
            else:
                evaluator.evaluate_metrics.assert_not_called()
        expected_score = (
            0.4571
            if optimization_metric == Metrics.OVERALL_SCORE
            else (0.2 if optimization_metric.evaluator == "ragas" else 0.8)
        )
        assert experiment._resolve_optimization_score(scores, "Pattern1-warm-start") == expected_score
        if optimization_metric == Metrics.OVERALL_SCORE:
            assert len(scores["metrics"]) == 8
            assert scores["question_scores"][0]["metrics"][-1]["value"] == expected_score
        else:
            assert [(metric["evaluator"], metric["name"]) for metric in scores["metrics"]] == [
                (optimization_metric.evaluator, optimization_metric.name)
            ]

        experiment._optimization_phase = "gam"
        experiment._evaluate_response([], "Pattern2")
        assert [len(evaluator.evaluate_metrics.call_args.kwargs["metrics"]) for evaluator in evaluators] == [3, 4]

    def test_published_best_warm_start_has_full_metrics(self, mocker):
        experiment = _build_experiment(metrics=[Metrics.FAITHFULNESS, Metrics.ANSWER_CORRECTNESS])
        evaluation_data = [MagicMock()]
        partial_scores = _make_result("faithfulness", "unitxt", 0.9, {"q1": 0.9})
        experiment.results.add_evaluation(
            evaluation_data,
            EvaluationResult(
                pattern_name="Pattern1-warm-start",
                collection="collection",
                indexing_params={},
                rag_params={},
                scores=partial_scores,
                execution_time=1.0,
                final_score=0.9,
            ),
        )
        remaining_scores = _make_result("answer_correctness", "unitxt", 0.5, {"q1": 0.5})
        evaluate = mocker.patch.object(experiment, "_evaluate_data", return_value=remaining_scores)
        publish = mocker.patch.object(experiment, "_stream_finished_pattern")

        experiment._publish_best_warm_start_pattern()

        evaluate.assert_called_once_with(evaluation_data, [Metrics.ANSWER_CORRECTNESS])
        assert [metric["name"] for metric in experiment.results.evaluations[0].scores["metrics"]] == [
            "faithfulness",
            "answer_correctness",
        ]
        assert experiment.results.evaluations[0].final_score == 0.9
        assert publish.call_args.kwargs["evaluation_result"].scores == experiment.results.evaluations[0].scores

    @pytest.mark.parametrize("error", [EvaluationError(RuntimeError("unavailable")), RuntimeError("unavailable")])
    def test_failed_completion_publishes_objective_score(self, mocker, caplog, error):
        experiment = _build_experiment(metrics=[Metrics.FAITHFULNESS, Metrics.RAGAS_FAITHFULNESS])
        partial_scores = _make_result("faithfulness", "unitxt", 0.9, {"q1": 0.9})
        result = EvaluationResult(
            pattern_name="PatternA-warm-start",
            collection="collection",
            indexing_params={},
            rag_params={},
            scores=partial_scores,
            execution_time=1.0,
            final_score=0.9,
        )
        experiment.results.add_evaluation([MagicMock()], result)
        evaluate = mocker.patch.object(experiment, "_evaluate_data", side_effect=error)
        publish = mocker.patch.object(experiment, "_stream_finished_pattern")

        experiment._publish_best_warm_start_pattern()

        evaluate.assert_called_once_with(experiment.results.evaluation_data[0], [Metrics.RAGAS_FAITHFULNESS])
        assert experiment.results.evaluations[0] is result
        assert result.scores is partial_scores
        assert result.final_score == 0.9
        assert publish.call_args.kwargs["evaluation_result"] is result
        assert publish.call_args.kwargs["pattern_name"] == "PatternA"
        assert "Unable to complete non-objective metrics" in caplog.text


class TestMergeEvaluationResults:
    def test_empty_list_returns_empty_result(self):
        merged = merge_evaluation_results([])
        assert merged["metrics"] == []
        assert merged["question_scores"] == []

    def test_single_result_returned_as_is(self):
        r = _make_result("faithfulness", "unitxt", 0.8, {"q1": 0.9, "q2": 0.7})
        merged = merge_evaluation_results([r])
        assert merged is r

    def test_two_results_merged(self):
        r1 = _make_result("faithfulness", "unitxt", 0.8, {"q1": 0.9, "q2": 0.7})
        r2 = _make_result("answer_relevance", "judge", 0.6, {"q1": 0.5, "q2": 0.7})
        merged = merge_evaluation_results([r1, r2])

        assert len(merged["metrics"]) == 2
        metric_names = {m["name"] for m in merged["metrics"]}
        assert metric_names == {"faithfulness", "answer_relevance"}

        q_scores = {qs["question_id"]: qs for qs in merged["question_scores"]}
        assert len(q_scores["q1"]["metrics"]) == 2
        assert len(q_scores["q2"]["metrics"]) == 2

    def test_question_ids_preserved(self):
        r1 = _make_result("f", "unitxt", 0.5, {"q1": 0.5, "q2": 0.5, "q3": 0.5})
        r2 = _make_result("a", "judge", 0.5, {"q1": 0.5, "q2": 0.5, "q3": 0.5})
        merged = merge_evaluation_results([r1, r2])
        qids = [qs["question_id"] for qs in merged["question_scores"]]
        assert qids == ["q1", "q2", "q3"]
